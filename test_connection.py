import cv2
import os # Import the os library

# --- NEW: Set a timeout for the connection ---
# This tells OpenCV to give up if it can't connect within 5 seconds (5000 milliseconds).
# This prevents the script from hanging forever.
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "timeout;5000"
# ---

# Use the same URL that works in your browser
URL = "http://10.44.2.169:8080/video"

print("Attempting to connect to video stream (with a 5-second timeout)...")

# Attempt to capture the video
cap = cv2.VideoCapture(URL)

# Check if the connection was successful
if cap.isOpened():
    print("✅ Success! Connection to video stream is working.")
    ret, frame = cap.read()
    if ret:
        print("✅ Frame successfully received.")
    else:
        print("❌ Connection opened, but failed to receive frame.")
else:
    print("❌ Failed! Could not open video stream.")

# Release the connection
cap.release()
print("Script finished.")