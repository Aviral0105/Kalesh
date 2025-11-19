import os
from PIL import Image
import matplotlib.pyplot as plt

# Path to your dataset
train_dir = 'data/train'
test_dir = 'data/test'

# Emotion categories
emotions = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

print("=" * 50)
print("FER2013 DATASET EXPLORATION")
print("=" * 50)

# Count images in each category
print("\n📊 TRAINING SET:")
train_counts = {}
for emotion in emotions:
    emotion_path = os.path.join(train_dir, emotion)
    if os.path.exists(emotion_path):
        count = len(os.listdir(emotion_path))
        train_counts[emotion] = count
        print(f"  {emotion.capitalize():<10}: {count:>5} images")
    else:
        print(f"  ⚠️  {emotion} folder not found!")

print("\n📊 TEST SET:")
test_counts = {}
for emotion in emotions:
    emotion_path = os.path.join(test_dir, emotion)
    if os.path.exists(emotion_path):
        count = len(os.listdir(emotion_path))
        test_counts[emotion] = count
        print(f"  {emotion.capitalize():<10}: {count:>5} images")

total_train = sum(train_counts.values())
total_test = sum(test_counts.values())
print("\n" + "=" * 50)
print(f"Total Training Images: {total_train}")
print(f"Total Test Images: {total_test}")
print("=" * 50)

# Display sample images from each emotion
print("\n🖼️  Loading sample images...")
fig, axes = plt.subplots(2, 4, figsize=(12, 6))
fig.suptitle('Sample Images from Each Emotion Category', fontsize=16)

for idx, emotion in enumerate(emotions):
    row = idx // 4
    col = idx % 4
    
    emotion_path = os.path.join(train_dir, emotion)
    if os.path.exists(emotion_path):
        # Get first image from this emotion
        images = os.listdir(emotion_path)
        if images:
            img_path = os.path.join(emotion_path, images[0])
            img = Image.open(img_path)
            
            axes[row, col].imshow(img, cmap='gray')
            axes[row, col].set_title(emotion.capitalize())
            axes[row, col].axis('off')

# Hide the last empty subplot
axes[1, 3].axis('off')

plt.tight_layout()
plt.savefig('outputs/dataset_samples.png')
print("✅ Sample images saved to: outputs/dataset_samples.png")
plt.show()

print("\n✅ Dataset exploration complete!")
