import cv2
import time
import math
from ultralytics import YOLO

# =========================
# SETTINGS
# =========================
CAMERA_INDEX = 1
REAL_DISTANCE = 10.0            # meters
STOP_PIXEL_THRESHOLD = 2        # pixels
STOP_FRAME_COUNT = 10           # frames to confirm stop

model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
if not cap.isOpened():
    print("Camera not opened")
    exit()

print("Camera opened")

entry_times = {}
vehicle_speeds = {}
prev_positions = {}
stop_counters = {}

# =========================
# MAIN LOOP
# =========================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    LINE_Y1 = int(h * 0.30)
    LINE_Y2 = int(h * 0.70)

    # Draw lines
    cv2.line(frame, (0, LINE_Y1), (w, LINE_Y1), (255, 0, 0), 2)
    cv2.line(frame, (0, LINE_Y2), (w, LINE_Y2), (0, 0, 255), 2)

    results = model(frame, stream=True)

    for result in results:
        for box in result.boxes:
            cls = int(box.cls[0])

            if cls in [2, 3, 5, 7]:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2

                vehicle_id = cx // 50

                # =========================
                # MOVEMENT ANALYSIS
                # =========================
                if vehicle_id in prev_positions:
                    px, py = prev_positions[vehicle_id]
                    movement = math.hypot(cx - px, cy - py)

                    if movement < STOP_PIXEL_THRESHOLD:
                        stop_counters[vehicle_id] = stop_counters.get(vehicle_id, 0) + 1
                    else:
                        stop_counters[vehicle_id] = 0
                else:
                    stop_counters[vehicle_id] = 0

                prev_positions[vehicle_id] = (cx, cy)

                # =========================
                # ENTRY / EXIT → SPEED
                # =========================
                if vehicle_id not in entry_times and abs(cy - LINE_Y1) < 20:
                    entry_times[vehicle_id] = time.time()

                if vehicle_id in entry_times and abs(cy - LINE_Y2) < 20:
                    elapsed = time.time() - entry_times[vehicle_id]
                    speed = int((REAL_DISTANCE / elapsed) * 3.6)
                    vehicle_speeds[vehicle_id] = speed
                    del entry_times[vehicle_id]

                # =========================
                # DECIDE DISPLAY SPEED
                # =========================
                display_speed = vehicle_speeds.get(vehicle_id, 0)

                if stop_counters.get(vehicle_id, 0) >= STOP_FRAME_COUNT:
                    display_speed = 0

                # =========================
                # DRAW VEHICLE
                # =========================
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.circle(frame, (cx, cy), 4, (0, 255, 255), -1)

                # =========================
                # SHOW SPEED ON TOP
                # =========================
                label = f"{display_speed} km/h"

                (tw, th), _ = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
                )

                text_x = cx - tw // 2
                text_y = y1 - 10

                cv2.rectangle(
                    frame,
                    (text_x - 6, text_y - th - 6),
                    (text_x + tw + 6, text_y + 4),
                    (0, 255, 0),
                    -1
                )

                cv2.putText(
                    frame,
                    label,
                    (text_x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 0),
                    2
                )

    cv2.imshow("Vehicle Speed Detection (STABLE)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
