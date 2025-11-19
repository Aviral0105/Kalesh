import tensorflow as tf
import os
import numpy as np
from sklearn.metrics import classification_report

# --- CONFIGURATION ---
DATA_DIR = 'data_masked'   # We check against the MASKED test data
TEST_DIR = os.path.join(DATA_DIR, 'test')

# 🔴 KEY CHANGE: Pointing to the new PRO model
MODEL_PATH = 'models/emotion_model_simple.keras'

IMG_HEIGHT = 48
IMG_WIDTH = 48
BATCH_SIZE = 64

print("="*50)
print("📊 Evaluating PRO Model Accuracy")
print("="*50)

# 1. Load the Saved Model
if not os.path.exists(MODEL_PATH):
    print(f"❌ Error: Model file not found at {MODEL_PATH}")
    print("   Did the pro training script finish saving?")
    exit()

print(f"Loading model from: {MODEL_PATH}...")
try:
    model = tf.keras.models.load_model(MODEL_PATH)
except Exception as e:
    print(f"Error loading model: {e}")
    exit()

# 2. Load the Test Data
print(f"Loading test data from: {TEST_DIR}")
test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    color_mode='grayscale',
    shuffle=False  # Important: Don't shuffle so we can match labels
)

# 3. Run Evaluation
print("\nRunning evaluation...")
loss, accuracy = model.evaluate(test_ds, verbose=1)

print("\n" + "="*50)
print(f"✅ Final Test Accuracy: {accuracy * 100:.2f}%")
print("="*50)

# 4. Generate Detailed Report
print("\nGenerating detailed classification report...")
try:
    # Get true labels and predicted probabilities
    y_true = np.concatenate([y for x, y in test_ds], axis=0)
    y_pred_probs = model.predict(test_ds, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    class_names = test_ds.class_names
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=class_names))
except Exception as e:
    print(f"Could not generate detailed report: {e}")