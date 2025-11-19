from ultralytics import YOLO
import cv2
import os

# --- Configuration ---
VIDEO_FILE = 'test_videos/test_video_2.mp4' # Which video to process
MODEL_NAME = 'yolov8n.pt'                 # YOLO model (nano is fastest)
PERSON_CLASS_ID = 0                         # Class ID for 'person'
CONF_THRESHOLD = 0.5                      # Only show detections >= 50% confidence

# --- Initialization ---
print(f"Loading model '{MODEL_NAME}'...")
model = YOLO(MODEL_NAME)

print(f"Opening video file '{VIDEO_FILE}'...")
if not os.path.exists(VIDEO_FILE):
    print(f"Error: Video file not found at {VIDEO_FILE}")
    exit()

# Open the video file
cap = cv2.VideoCapture(VIDEO_FILE)

if not cap.isOpened():
    print(f"Error: Could not open video file {VIDEO_FILE}")
    exit()

print("\nProcessing video... Press 'q' to quit.")

# --- Main Processing Loop ---
while cap.isOpened():
    # Read one frame from the video
    success, frame = cap.read()

    if not success:
        # If we're at the end of the video, break the loop
        print("End of video reached.")
        break

    # Run YOLOv8 detection on the frame
    # We set 'classes=PERSON_CLASS_ID' to only detect people
    # We set 'conf=CONF_THRESHOLD' to filter out weak detections
    results = model(frame, classes=PERSON_CLASS_ID, conf=CONF_THRESHOLD)

    # Get the processed frame with bounding boxes
    annotated_frame = results[0].plot() # 'plot()' conveniently draws all boxes

    # Display the frame with detections
    cv2.imshow("YOLOv8 Person Detection", annotated_frame)

    # Check if the user pressed the 'q' key to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        print("Quitting...")
        break

# --- Cleanup ---
print("Releasing resources.")
cap.release()          # Release the video file handle
cv2.destroyAllWindows()  # Close all OpenCV windows

print("🎉 Video processing complete!")