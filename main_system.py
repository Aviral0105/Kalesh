import cv2
import numpy as np
import tensorflow as tf
from ultralytics import YOLO
import os

# ==========================================
# ⚙️ CONFIGURATION
# ==========================================
# Make sure this matches the name of the video you downloaded
VIDEO_PATH = 'test_videos/test_video_4.mp4' 

# Point to your "Simple" model
MODEL_PATH = 'models/emotion_model_simple.keras'

# YOLO Settings
CONFIDENCE_THRESHOLD = 0.45  # Lower is better for crowds

# Image Settings (Must match training)
IMG_SIZE = 48

# Emotion Labels (Must match your training order)
EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

# Heatmap Colors (BGR format for OpenCV)
COLORS = {
    'angry': (0, 0, 255),       # Red
    'disgust': (0, 100, 0),     # Dark Green
    'fear': (0, 0, 128),        # Dark Red
    'happy': (0, 255, 0),       # Bright Green
    'neutral': (200, 200, 200), # Gray
    'sad': (255, 0, 0),         # Blue
    'surprise': (0, 255, 255)   # Yellow
}

print("="*50)
print("🚀 Starting Crowd Emotion Detection System (Sensitivity Boosted)")
print("="*50)

# ==========================================
# 1. LOAD MODELS
# ==========================================
print(f"Loading YOLOv8...")
yolo_model = YOLO('yolov8n.pt')

print(f"Loading Emotion Model from {MODEL_PATH}...")
if not os.path.exists(MODEL_PATH):
    print(f"❌ Error: Model file not found at {MODEL_PATH}")
    exit()

try:
    emotion_model = tf.keras.models.load_model(MODEL_PATH)
    print("✅ Emotion model loaded successfully!")
except Exception as e:
    print(f"❌ Error loading emotion model: {e}")
    exit()

# ==========================================
# 2. HELPER FUNCTIONS
# ==========================================

def apply_mask_and_preprocess(face_img):
    """
    Preprocesses the face exactly how we trained the model:
    1. Elliptical Mask -> 2. Grayscale -> 3. Resize -> 4. Normalize
    """
    try:
        if face_img.size == 0: return None

        # Convert to BGR if not already
        if len(face_img.shape) == 2:
            face_img = cv2.cvtColor(face_img, cv2.COLOR_GRAY2BGR)

        h, w = face_img.shape[:2]
        
        # --- 1. Create Elliptical Mask ---
        mask = np.zeros((h, w), dtype=np.uint8)
        center = (w // 2, h // 2)
        # Use the exact same axes logic as your training script
        axes = (w // 2, int(h * 0.55))
        cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)

        # --- 2. Apply Mask ---
        masked_face = cv2.bitwise_and(face_img, face_img, mask=mask)

        # --- 3. Convert to Grayscale ---
        gray = cv2.cvtColor(masked_face, cv2.COLOR_BGR2GRAY)

        # --- 4. Resize to 48x48 ---
        resized = cv2.resize(gray, (IMG_SIZE, IMG_SIZE))

        # --- 5. Normalize (0-1) and Add Batch Dimension ---
        normalized = resized.astype('float32') / 255.0
        img_batch = np.expand_dims(normalized, axis=0) # Shape: (1, 48, 48)
        img_batch = np.expand_dims(img_batch, axis=-1) # Shape: (1, 48, 48, 1)
        
        return img_batch
    except Exception as e:
        return None

def draw_heatmap_overlay(frame, detections):
    """
    Draws transparent colored circles ("Glow") over detected people
    to visualize the mood of the crowd.
    """
    overlay = frame.copy()
    alpha = 0.4  # Transparency (0.0 = invisible, 1.0 = solid)

    for (x1, y1, x2, y2, emotion) in detections:
        color = COLORS.get(emotion, (255, 255, 255))
        
        center_x = int((x1 + x2) / 2)
        center_y = int((y1 + y2) / 2)
        
        # Radius depends on how close/big the person is
        radius = int((x2 - x1) * 1.2) 
        
        cv2.circle(overlay, (center_x, center_y), radius, color, -1)

    # Blend the overlay with the original frame
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    return frame

# ==========================================
# 3. MAIN VIDEO LOOP
# ==========================================

print(f"Opening video: {VIDEO_PATH}")
cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print(f"❌ Error: Could not open video file.")
    print(f"   Check if '{VIDEO_PATH}' exists.")
    exit()

print("\n🟢 Processing started! Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("End of video reached.")
        break
    
    # --- A. Run YOLO Detection ---
    # classes=0 ensures we only look for 'person'
    results = yolo_model(frame, classes=0, conf=CONFIDENCE_THRESHOLD, verbose=False)
    
    frame_detections = [] # To store info for the heatmap

    # --- B. Process Each Detected Person ---
    for result in results:
        boxes = result.boxes
        for box in boxes:
            # Get Coordinates
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            
            # Extract Face Area (Approximation)
            # Since YOLO detects the whole body, we assume face is the top 20%
            person_h = y2 - y1
            face_h = int(person_h * 0.20) 
            
            # Clamp coordinates to be within image
            face_y2 = min(y1 + face_h, frame.shape[0])
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(frame.shape[1], x2)
            
            face_crop = frame[y1:face_y2, x1:x2]

            if face_crop.size == 0: continue

            # --- C. Predict Emotion (WITH SENSITIVITY ADJUSTMENT) ---
            processed_face = apply_mask_and_preprocess(face_crop)
            
            if processed_face is not None:
                # Get raw probability scores
                predictions = emotion_model.predict(processed_face, verbose=0)[0]
                
                # 🛠️ SENSITIVITY HACK: Adjust weights to prevent "Neutral/Surprise" bias
                #                 Ang  Dis   Fea   Hap   Neu   Sad   Sur
                bias_weights = [1.4, 1.5,  1.4,  1.1,  0.5,  1.6,  0.5]
                
                # Multiply raw scores by our bias weights
                weighted_predictions = predictions * bias_weights
                
                # Pick the winner based on the WEIGHTED score
                emotion_index = np.argmax(weighted_predictions)
                emotion_label = EMOTIONS[emotion_index]
                
                # Get the original confidence for display accuracy
                confidence = predictions[emotion_index]

                # Save data for heatmap drawing
                frame_detections.append((x1, y1, x2, y2, emotion_label))

                # --- D. Draw Box and Label ---
                color = COLORS.get(emotion_label, (255, 255, 255))
                
                # Draw Box
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                
                # Draw Label
                label_text = f"{emotion_label} ({confidence*100:.0f}%)"
                cv2.putText(frame, label_text, (x1, y1 - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # --- E. Apply Heatmap Effect ---
    if frame_detections:
        frame = draw_heatmap_overlay(frame, frame_detections)

    # --- F. Display Frame ---
    cv2.imshow('Crowd Emotion Detection System', frame)

    # Quit on 'q' key press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
print("🎉 Execution finished.")