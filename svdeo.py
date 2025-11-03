import cv2
import numpy as np
from ultralytics import YOLO
import datetime
import os # NEW: Import os to check for file

# --- Configuration ---
model = YOLO('yolov8n.pt')

# MODIFIED: Change this to your saved video file's path
VIDEO_INPUT_PATH = "WhatsApp Video 2025-11-03 at 20.52.08_c23f228a.mp4" 

# NEW: Define the name for your output video
VIDEO_OUTPUT_PATH = "high_quality_output.mp4" 

CROWD_THRESHOLD = 15
HEATMAP_ALPHA = 0.5 

# --- New variables for simulation ---
alert_triggered = False
lidar_count_display = 0 

# --- Main Application Logic ---
# MODIFIED: Connect to the video file
if not os.path.exists(VIDEO_INPUT_PATH):
    print(f"Error: Video file not found at {VIDEO_INPUT_PATH}")
    exit()
    
cap = cv2.VideoCapture(VIDEO_INPUT_PATH)

if not cap.isOpened():
    print(f"Error: Could not open video file {VIDEO_INPUT_PATH}")
    exit()

# --- NEW: Setup the Video Writer ---
# Get video properties (width, height, fps) from the original video
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))

# Define the codec and create VideoWriter object
fourcc = cv2.VideoWriter_fourcc(*'mp4v') # 'mp4v' is a good codec for .mp4 files
out_writer = cv2.VideoWriter(VIDEO_OUTPUT_PATH, fourcc, fps, (frame_width, frame_height))

print(f"[INFO] Processing video: {VIDEO_INPUT_PATH}")
print(f"[INFO] Saving output to: {VIDEO_OUTPUT_PATH}")
# ---

while True:
    # MODIFIED: Read from the file
    success, frame = cap.read()
    if not success:
        # If no frame is read, it means we reached the end of the video
        print("[INFO] Reached end of video file.")
        break

    h, w, _ = frame.shape
    results = model(frame, classes=0, verbose=False)

    person_count = 0
    person_centers = []
    
    heatmap_gray = np.zeros((h, w), dtype=np.float32)

    for r in results:
        boxes = r.boxes
        person_count = len(boxes)
        
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            
            # --- 1. Enhanced Bounding Boxes ---
            label = f'Person: {conf:.2f}'
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
            (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame, (x1, y1 - text_h - baseline), (x1 + text_w, y1), (255, 0, 0), -1)
            cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            person_centers.append((cx, cy))

    # --- 2. Scientific Heatmap Generation ---
    for center in person_centers:
        cv2.circle(heatmap_gray, center, radius=35, color=1, thickness=-1)

    heatmap_gray = cv2.GaussianBlur(heatmap_gray, (51, 51), 0)
    heatmap_gray = cv2.normalize(heatmap_gray, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
    
    heatmap_color = cv2.applyColorMap(heatmap_gray, cv2.COLORMAP_JET)

    _, mask = cv2.threshold(heatmap_gray, 5, 255, cv2.THRESH_BINARY)
    mask = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    
    masked_heatmap = cv2.bitwise_and(heatmap_color, mask)
    
    superimposed_frame = cv2.addWeighted(frame, 1, masked_heatmap, HEATMAP_ALPHA, 0)
    
    # --- 3. Professional Info Panel ---
    overlay = superimposed_frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 50), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, superimposed_frame, 0.4, 0, superimposed_frame)

    # --- 4. Alert, Display, and Saving Logic ---
    status_text = f"Camera Count: {person_count} | Sensor Count: {lidar_count_display}"
    status_color = (0, 255, 0) # Green

    if person_count > CROWD_THRESHOLD:
        status_text += " - ALERT: OVERCROWDED!"
        status_color = (0, 0, 255) # Red

        if not alert_triggered:
            alert_triggered = True 
            now = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            filename = f"overcrowd_alert_{now}.png"
            cv2.imwrite(filename, superimposed_frame)
            print(f"🚨 [ALERT] Overcrowding detected! Saved snapshot to {filename}")
            lidar_count_display += 1 
            
    else:
        if alert_triggered:
            print("✅ [INFO] Crowd level back to normal.")
            alert_triggered = False

    cv2.putText(superimposed_frame, status_text, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2)
    
    # --- NEW: Write the processed frame to the output video file ---
    out_writer.write(superimposed_frame)
    
    # --- MODIFIED: Remove live display for faster processing ---
    # You can re-enable this if you want to watch it process
    # cv2.imshow("Processing Video", superimposed_frame)
    # if cv2.waitKey(1) & 0xFF == ord('q'):
    #     break

# --- MODIFIED: Release all resources ---
cap.release()
out_writer.release() # NEW: Release the video writer
cv2.destroyAllWindows()

print(f"[INFO] Successfully saved processed video to {VIDEO_OUTPUT_PATH}")