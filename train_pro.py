import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.utils import class_weight
import numpy as np
import os

# --- CONFIGURATION ---
DATA_DIR = 'data_masked'  # Use your masked data
TRAIN_DIR = os.path.join(DATA_DIR, 'train')
TEST_DIR = os.path.join(DATA_DIR, 'test')

IMG_SIZE = 48
BATCH_SIZE = 64
EPOCHS = 40  # More epochs needed for high accuracy
NUM_CLASSES = 7

print("="*50)
print("🚀 Starting PRO Training (Mini-Xception)")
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

# --- 2. Calculate Class Weights ---
# This fixes the imbalance problem (e.g., too many 'happy' images)
print("\n⚖️  Calculating class weights...")
y_train = np.concatenate([y for x, y in train_ds], axis=0)
classes = np.unique(y_train)

class_weights_array = class_weight.compute_class_weight(
    class_weight='balanced',
    classes=classes,
    y=y_train
)
class_weights = dict(zip(classes, class_weights_array))
print(f"Weights: {class_weights}")

# --- 3. Optimization ---
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
test_ds = test_ds.cache().prefetch(buffer_size=AUTOTUNE)

# --- 4. Data Augmentation ---
data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.15),
    layers.RandomZoom(0.1),
    layers.RandomTranslation(0.1, 0.1),
])

# --- 5. Mini-Xception Architecture (Advanced) ---
def make_model(input_shape, num_classes):
    inputs = keras.Input(shape=input_shape)
    x = layers.Rescaling(1./255)(inputs)
    x = data_augmentation(x)

    # Entry Block
    x = layers.Conv2D(32, 3, strides=2, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.Conv2D(64, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    # Residual Blocks (The secret sauce)
    for size in [128, 256, 512, 728]:
        residual = x

        x = layers.SeparableConv2D(size, 3, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)

        x = layers.SeparableConv2D(size, 3, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D(3, strides=2, padding="same")(x)

        # Adjust residual dimensions
        residual = layers.Conv2D(size, 1, strides=2, padding="same")(residual)
        
        x = layers.add([x, residual])

    # Exit Block
    x = layers.SeparableConv2D(1024, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.5)(x)
    
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs)

model = make_model(input_shape=(IMG_SIZE, IMG_SIZE, 1), num_classes=NUM_CLASSES)

# --- 6. Callbacks (Smart Training) ---
callbacks = [
    # Save the best model, not just the last one
    keras.callbacks.ModelCheckpoint(
        "models/emotion_model_pro.keras", save_best_only=True, monitor="val_accuracy"
    ),
    # Lower learning rate if accuracy gets stuck
    keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1
    ),
    # Stop if it stops improving to save time
    keras.callbacks.EarlyStopping(
        monitor="val_accuracy", patience=10, restore_best_weights=True
    )
]

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

# --- 7. Train ---
print("\n🔥 Starting PRO training...")
history = model.fit(
    train_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
    validation_data=test_ds,
    class_weight=class_weights # Apply the weights here
)

print("\n✅ Training Complete! Model saved as 'models/emotion_model_pro.keras'")