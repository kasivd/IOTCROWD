import cv2
import numpy as np
from ultralytics import YOLO

# --- Configuration ---
model = YOLO('yolov8n.pt')
VIDEO_URL = "http://100.101.24.252:8080/video" # !! IMPORTANT: REPLACE !!
CROWD_THRESHOLD = 15
HEATMAP_ALPHA = 0.5 # Transparency of the heatmap

# --- Main Application Logic ---
cap = cv2.VideoCapture(VIDEO_URL)

if not cap.isOpened():
    print("Error: Could not open video stream. Please check the URL.")
    exit()

while True:
    success, frame = cap.read()
    if not success:
        print("Error: Failed to grab frame from the stream.")
        break

    # --- Get frame dimensions ---
    h, w, _ = frame.shape

    # --- Crowd Detection using YOLOv8 ---
    results = model(frame, classes=0, verbose=False)

    person_count = 0
    person_centers = []
    
    # --- Create a single-channel grayscale heatmap ---
    # MODIFIED: Create a 2D grayscale heatmap instead of a 3D one
    heatmap_gray = np.zeros((h, w), dtype=np.float32)

    for r in results:
        boxes = r.boxes
        person_count = len(boxes)
        
        for box in boxes:
            # --- Get box coordinates, confidence, and class ---
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            
            # --- 1. Enhanced Bounding Boxes ---
            label = f'Person: {conf:.2f}'
            
            # --- Draw the bounding box ---
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2) # Blue box
            
            # --- Draw a filled background for the label ---
            # NEW: Calculate text size to create a neat background
            (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame, (x1, y1 - text_h - baseline), (x1 + text_w, y1), (255, 0, 0), -1) # Blue background
            
            # --- Draw the label text (white color) ---
            # NEW: Added confidence score
            cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            # --- Add to person_centers for heatmap ---
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            person_centers.append((cx, cy))

    # --- 2. Scientific Heatmap Generation ---
    for center in person_centers:
        # MODIFIED: Draw on the grayscale heatmap with a value of 1
        cv2.circle(heatmap_gray, center, radius=35, color=1, thickness=-1)

    # --- Apply Gaussian blur to spread the "heat" ---
    heatmap_gray = cv2.GaussianBlur(heatmap_gray, (51, 51), 0)

    # --- Normalize the heatmap to 0-255 ---
    # NEW: Normalize the float values to a 0-255 integer range
    heatmap_gray = cv2.normalize(heatmap_gray, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)

    # --- Apply a scientific colormap (JET) ---
    # NEW: This creates the classic blue-to-red heatmap
    heatmap_color = cv2.applyColorMap(heatmap_gray, cv2.COLORMAP_JET)

    # --- Superimpose the heatmap onto the original frame ---
    # MODIFIED: Use the new heatmap_color and alpha
    superimposed_frame = cv2.addWeighted(heatmap_color, HEATMAP_ALPHA, frame, 1 - HEATMAP_ALPHA, 0)
    
    # --- 3. Professional Info Panel ---
    # NEW: Create a semi-transparent black rectangle at the top
    overlay = superimposed_frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 50), (0, 0, 0), -1) # Black box, 50px high
    cv2.addWeighted(overlay, 0.6, superimposed_frame, 0.4, 0, superimposed_frame) # Apply transparency

    # --- Alert and Display Logic ---
    status_text = f"People Count: {person_count}"
    status_color = (0, 255, 0) # Green for Normal

    if person_count > CROWD_THRESHOLD:
        status_text += " - ALERT: OVERCROWDED!"
        status_color = (0, 0, 255) # Red for Alert

    # MODIFIED: Draw text on the info panel (white color, larger font)
    cv2.putText(superimposed_frame, status_text, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2)
    
    # --- Display the final output ---
    cv2.imshow("High-Quality Crowd Detection for IEEE Paper", superimposed_frame)

    # --- Key press 's' to save a high-quality figure ---
    key = cv2.waitKey(1)
    if key == ord('q'):
        break
    elif key == ord('s'):
        # NEW: Save the current frame as a high-resolution PNG
        filename = "ieee_paper_figure.png"
        cv2.imwrite(filename, superimposed_frame)
        print(f"[INFO] Saved high-quality output to {filename}")

cap.release()
cv2.destroyAllWindows()