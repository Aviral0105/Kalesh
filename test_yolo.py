from ultralytics import YOLO
import os

print("="*30)
print("🚀 Initializing YOLOv8 model...")
print("="*30)

# Load a pre-trained YOLOv8 'nano' model
# 'yolov8n.pt' is small and fast, perfect for starting
model = YOLO('yolov8n.pt')

# Define the path to your test image
image_path = 'test_image.jpeg'

# --- Run Detection ---
# We pass 'classes=0' because 'person' is class 0 in the
# COCO dataset that YOLO was trained on.
# This tells YOLO to ONLY detect people.
print(f"🕵️  Detecting people in '{image_path}'...")
results = model(image_path, classes=0)

# --- Process and Save Results ---
# The 'results' object contains all the detection info
# We'll just save the resulting image
output_dir = "outputs"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

save_path = os.path.join(output_dir, 'yolo_detection_result.jpg')

# 'results[0].save()' draws the boxes on the image and saves it
results[0].save(filename=save_path)

print("\n" + "="*30)
print("✅ Detection Complete!")
print(f"💾 Results saved to: {save_path}")
print("="*30)

# Optional: Display the image in a new window
# This might not work on all systems, but the file will still save
try:
    print("Opening image... (Close the image window to exit)")
    results[0].show()
except Exception as e:
    print(f"\nCould not display image automatically. Please open '{save_path}' manually.")

print("\n🎉 YOLO test complete!")