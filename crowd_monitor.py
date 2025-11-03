import cv2
import numpy as np
from ultralytics import YOLO

# --- Configuration ---
# Load the YOLOv8 model. 'yolov8n.pt' is fast; use 'yolov8m.pt' for better accuracy.
model = YOLO('yolov8n.pt')

# !! IMPORTANT: REPLACE WITH YOUR CAMERA'S URL !!
VIDEO_URL = "YOUR_IP_CAMERA_URL_HERE"

# Set the number of people that triggers an "overcrowded" alert
CROWD_THRESHOLD = 15

# --- Main Application Logic ---
# Connect to the video stream
cap = cv2.VideoCapture(VIDEO_URL)

if not cap.isOpened():
    print("Error: Could not open video stream. Please check the URL and your network connection.")
    exit()

while True:
    # Read one frame from the video stream
    success, frame = cap.read()
    if not success:
        print("Error: Failed to grab frame from the stream.")
        break

    # --- Crowd Detection using YOLOv8 ---
    results = model(frame, classes=0, verbose=False)

    person_count = 0
    person_centers = []

    for r in results:
        boxes = r.boxes
        person_count = len(boxes)
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0]
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            person_centers.append((cx, cy))
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 2)

    # --- Heatmap Generation ---
    heatmap = np.zeros_like(frame, dtype=np.float32)

    for center in person_centers:
        cv2.circle(heatmap, center, radius=35, color=(0, 0, 1), thickness=-1)

    heatmap = cv2.GaussianBlur(heatmap, (51, 51), 0)

    alpha = 0.5
    superimposed_frame = cv2.addWeighted(heatmap.astype(np.uint8), alpha, frame, 1 - alpha, 0)

    # --- Alert and Display Logic ---
    status_text = f"People Count: {person_count}"
    status_color = (0, 255, 0) # Green for normal

    if person_count > CROWD_THRESHOLD:
        status_text += " - ALERT: OVERCROWDED!"
        status_color = (0, 0, 255) # Red for alert

    cv2.putText(superimposed_frame, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2)
    cv2.imshow("Crowd Detection with Heatmap", superimposed_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()