import cv2
import numpy as np
import os
import shutil

# --- CONFIGURATION ---
INPUT_DIR = 'data'            # Where your original folders are
OUTPUT_DIR = 'data_masked'    # Where we will save the new masked images
EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

def preprocess_for_training(image):
    """
    Your custom masking logic.
    Adapted slightly to return a 0-255 image so we can save it to disk.
    """
    # Convert to BGR if it's grayscale (needed for your masking logic)
    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    h, w = image.shape[:2]

    # --- Your Masking Code ---
    mask = np.zeros((h, w), dtype=np.uint8)
    center = (w // 2, h // 2)
    
    # Your specific axes logic: (w // 2, int(h * 0.55))
    axes = (w // 2, int(h * 0.55)) 

    cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)

    masked = cv2.bitwise_and(image, image, mask=mask)
    
    # Convert back to grayscale
    masked = cv2.cvtColor(masked, cv2.COLOR_BGR2GRAY)
    
    # Resize to 48x48 (Target size)
    masked = cv2.resize(masked, (48, 48))
    
    return masked

def process_dataset():
    print("="*50)
    print("🎭 Starting Data Preprocessing (Applying Elliptical Mask)")
    print("="*50)

    # Loop through both 'train' and 'test' sets
    for subset in ['train', 'test']:
        print(f"\nProcessing {subset} set...")
        
        for emotion in EMOTIONS:
            # Define input and output paths
            input_path = os.path.join(INPUT_DIR, subset, emotion)
            output_path = os.path.join(OUTPUT_DIR, subset, emotion)
            
            # Create output directory if it doesn't exist
            if not os.path.exists(output_path):
                os.makedirs(output_path)
            
            if not os.path.exists(input_path):
                print(f"  Warning: Folder not found {input_path}")
                continue

            # Process every image in the folder
            files = os.listdir(input_path)
            count = 0
            
            for file_name in files:
                try:
                    # Read image
                    img_path = os.path.join(input_path, file_name)
                    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                    
                    if img is None:
                        continue

                    # APPLY YOUR FUNCTION
                    processed_img = preprocess_for_training(img)

                    # Save the processed image
                    save_path = os.path.join(output_path, file_name)
                    cv2.imwrite(save_path, processed_img)
                    count += 1
                except Exception as e:
                    print(f"Error processing {file_name}: {e}")

            print(f"  --> Saved {count} masked images for '{emotion}'")

    print("\n" + "="*50)
    print("✅ Preprocessing Complete!")
    print(f"📂 New dataset is located at: {OUTPUT_DIR}")
    print("="*50)

if __name__ == "__main__":
    process_dataset()