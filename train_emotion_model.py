import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import os

# --- CONFIGURATION ---
DATA_DIR = 'data_masked'  # Using your pre-processed masked data
TRAIN_DIR = os.path.join(DATA_DIR, 'train')
TEST_DIR = os.path.join(DATA_DIR, 'test')

IMG_SIZE = 48
BATCH_SIZE = 64
EPOCHS = 30       # Enough time to learn
NUM_CLASSES = 7

print("="*50)
print("🧠 Training Simple Masked Model (No Weights)")
print("="*50)

# --- 1. Load Data ---
train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    seed=123,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    color_mode='grayscale',
    shuffle=True
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    seed=123,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    color_mode='grayscale',
    shuffle=False
)

# --- 2. Optimization ---
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
test_ds = test_ds.cache().prefetch(buffer_size=AUTOTUNE)

# --- 3. Define Model ---
# Using a standard, stable CNN architecture
model = keras.Sequential([
    layers.Input(shape=(IMG_SIZE, IMG_SIZE, 1)),
    
    # Normalization (0-255 -> 0-1)
    layers.Rescaling(1./255),
    
    # Augmentation (Helps it generalize)
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),

    # Block 1
    layers.Conv2D(32, (3, 3), padding='same', activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(pool_size=(2, 2)),
    layers.Dropout(0.25),

    # Block 2
    layers.Conv2D(64, (5, 5), padding='same', activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(pool_size=(2, 2)),
    layers.Dropout(0.25),

    # Block 3
    layers.Conv2D(128, (3, 3), padding='same', activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(pool_size=(2, 2)),
    layers.Dropout(0.25),

    # Block 4
    layers.Conv2D(256, (3, 3), padding='same', activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(pool_size=(2, 2)),
    layers.Dropout(0.25),

    layers.Flatten(),

    # Dense Layers
    layers.Dense(256, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.5),

    layers.Dense(NUM_CLASSES, activation='softmax')
])

# --- 4. Compile ---
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# --- 5. Train (NO CLASS WEIGHTS) ---
print("\n🔥 Starting training...")
history = model.fit(
    train_ds,
    validation_data=test_ds,
    epochs=EPOCHS
)

# --- 6. Save ---
SAVE_PATH = 'models/emotion_model_simple.keras'
if not os.path.exists('models'):
    os.makedirs('models')
    
model.save(SAVE_PATH)
print(f"\n💾 Model saved to: {SAVE_PATH}")