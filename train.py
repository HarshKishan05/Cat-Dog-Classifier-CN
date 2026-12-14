# ============================================================
# PROJECT: CAT-DOG CLASSIFIER USING CUSTOM CNN
# FILE: train.py
# ============================================================


# ============================================================
# STEP 01: IMPORT LIBRARIES
# ============================================================

import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np

from pathlib import Path


# ============================================================
# STEP 02: DEFINE PATHS AND PARAMETERS
# ============================================================

BASE_DIR = Path(
    r"C:\Users\BITPATNA\OneDrive\Desktop\DL\Cat-Dog-Classifier-CNN"
)

DATASET_DIR = BASE_DIR / "dataset"

TRAIN_DIR = DATASET_DIR / "train"
VAL_DIR = DATASET_DIR / "validation"

MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# Save to models/cat_dog_classifier_v2.keras so the baseline
# cat_dog_classifier.keras model stays preserved for comparison.
MODEL_PATH = MODELS_DIR / "cat_dog_classifier_v2.keras"

IMAGE_SIZE = (180, 180)
BATCH_SIZE = 32
EPOCHS = 30

SEED = 42

tf.keras.utils.set_random_seed(SEED)


# ============================================================
# STEP 03: LOAD TRAINING AND VALIDATION DATASET
# ============================================================

print("\nLoading dataset...")

train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    class_names=["cats", "dogs"],
    shuffle=True,
    seed=SEED
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    class_names=["cats", "dogs"],
    shuffle=False
)

print("\nClass names:", train_ds.class_names)


# ============================================================
# STEP 04: DATA AUGMENTATION
# ============================================================

# Random transformations are applied during training only.

data_augmentation = tf.keras.Sequential(
    [
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.08),
        tf.keras.layers.RandomZoom(0.10),
        tf.keras.layers.RandomContrast(0.10),
    ],
    name="data_augmentation"
)


# ============================================================
# STEP 05: INPUT PIPELINE OPTIMIZATION
# ============================================================

# Cache decoded images in memory so CPU epochs do not re-read JPEGs
# from disk repeatedly, then re-shuffle training samples every epoch.
# Pixel normalization (0-255 -> 0-1) lives inside the model in Step 06.

train_ds = (
    train_ds
    .cache()
    .shuffle(1000, seed=SEED)
    .prefetch(buffer_size=tf.data.AUTOTUNE)
)

val_ds = (
    val_ds
    .cache()
    .prefetch(buffer_size=tf.data.AUTOTUNE)
)


# ============================================================
# STEP 06: BUILD CUSTOM CNN ARCHITECTURE
# ============================================================

def conv_block(filters: int) -> list[tf.keras.layers.Layer]:
    """Conv2D -> BatchNormalization -> ReLU -> MaxPooling2D block."""
    # use_bias=False because BatchNormalization adds its own learned bias/shift.
    return [
        tf.keras.layers.Conv2D(
            filters=filters,
            kernel_size=(3, 3),
            padding="same",
            use_bias=False,
        ),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Activation("relu"),
        tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
    ]


model = tf.keras.Sequential(
    [
        # Input layer
        tf.keras.layers.Input(shape=(180, 180, 3)),

        # Apply augmentation during training only
        data_augmentation,

        # Normalize pixel values internally from 0-255 to 0-1
        tf.keras.layers.Rescaling(1.0 / 255),

        # Progressive feature extraction blocks (32 -> 64 -> 128 -> 256)
        *conv_block(32),
        *conv_block(64),
        *conv_block(128),
        *conv_block(256),

        # Convert feature maps into a vector
        tf.keras.layers.GlobalAveragePooling2D(),

        # Fully connected classifier head with BatchNorm + lighter Dropout
        tf.keras.layers.Dense(128, use_bias=False),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Activation("relu"),

        # Lighter dropout (0.3 instead of 0.4) to avoid underfitting
        tf.keras.layers.Dropout(0.3),

        # Binary classification output (0 = Cat, 1 = Dog)
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ],
    name="Cat_Dog_CNN_v2"
)


# ============================================================
# STEP 07: COMPILE MODEL
# ============================================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),

    loss="binary_crossentropy",

    metrics=["accuracy"]
)

print("\nModel Architecture:")

model.summary()


# ============================================================
# STEP 08: TRAIN MODEL WITH CALLBACKS
# ============================================================

callbacks = [
    # Save the best model checkpoint instead of only the final epoch
    tf.keras.callbacks.ModelCheckpoint(
        filepath=MODEL_PATH,
        monitor="val_loss",
        save_best_only=True,
        verbose=1,
    ),
    # Lower the learning rate when validation loss stops improving
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=1e-5,
        verbose=1,
    ),
    # Stop early if validation loss does not improve for 6 epochs
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=6,
        restore_best_weights=True,
        verbose=1,
    ),
]

print("\nStarting model training...")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
)


# ============================================================
# STEP 09: EVALUATE MODEL (OVERALL + PER-CLASS)
# ============================================================

print("\nEvaluating model...")

val_loss, val_accuracy = model.evaluate(
    val_ds,
    verbose=1
)

# Inspect per-class accuracy so class bias (e.g., predicting Dog too often)
# is immediately visible.
y_true = np.concatenate([labels.numpy() for _, labels in val_ds]).ravel()
y_prob = model.predict(val_ds, verbose=0).ravel()
y_pred = (y_prob >= 0.5).astype(int)

tn = int(((y_pred == 0) & (y_true == 0)).sum())
fp = int(((y_pred == 1) & (y_true == 0)).sum())
fn = int(((y_pred == 0) & (y_true == 1)).sum())
tp = int(((y_pred == 1) & (y_true == 1)).sum())

cat_recall = tn / max(tn + fp, 1) * 100
dog_recall = tp / max(tp + fn, 1) * 100

print("\n========== MODEL PERFORMANCE ==========")

print(f"Validation Loss: {val_loss:.4f}")

print(f"Validation Accuracy: {val_accuracy * 100:.2f}%")

print(f"Cat Accuracy (Recall): {cat_recall:.2f}% ({tn}/{tn + fp})")

print(f"Dog Accuracy (Recall): {dog_recall:.2f}% ({tp}/{tp + fn})")

print(f"Confusion Matrix -> TN={tn}, FP={fp}, FN={fn}, TP={tp}")

print("=======================================")


# ============================================================
# STEP 10: VISUALIZE TRAINING PERFORMANCE
# ============================================================

train_accuracy = history.history["accuracy"]

val_accuracy_history = history.history["val_accuracy"]

train_loss = history.history["loss"]

val_loss_history = history.history["val_loss"]


# Plot accuracy

plt.figure(figsize=(8, 5))

plt.plot(
    train_accuracy,
    label="Training Accuracy"
)

plt.plot(
    val_accuracy_history,
    label="Validation Accuracy"
)

plt.title("CNN Training vs Validation Accuracy")

plt.xlabel("Epoch")

plt.ylabel("Accuracy")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(OUTPUTS_DIR / "accuracy_curve_v2.png", dpi=150)

plt.show()


# Plot loss

plt.figure(figsize=(8, 5))

plt.plot(
    train_loss,
    label="Training Loss"
)

plt.plot(
    val_loss_history,
    label="Validation Loss"
)

plt.title("CNN Training vs Validation Loss")

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(OUTPUTS_DIR / "loss_curve_v2.png", dpi=150)

plt.show()


# ============================================================
# STEP 11: SAVE TRAINED MODEL
# ============================================================

model.save(MODEL_PATH)

print("\nModel saved successfully!")

print(f"Model location: {MODEL_PATH}")


# ============================================================
# STEP 12: PREDICT A NEW IMAGE
# ============================================================

def predict_image(image_path):

    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    # Load image and resize it.
    # Pixel values are still 0-255 here.

    image = tf.keras.utils.load_img(
        image_path,
        target_size=IMAGE_SIZE
    )

    # Convert image into a NumPy array.

    image_array = tf.keras.utils.img_to_array(
        image
    )

    # Add batch dimension.
    # Shape: (180, 180, 3) -> (1, 180, 180, 3)

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    # The trained model performs normalization internally.

    prediction = model.predict(
        image_array,
        verbose=0
    )[0][0]

    # Sigmoid output represents the predicted probability
    # of the positive class: dogs.

    if prediction >= 0.5:

        predicted_class = "Dog"

        confidence = prediction * 100

    else:

        predicted_class = "Cat"

        confidence = (1 - prediction) * 100

    print("\n========== PREDICTION ==========")

    print(f"Image: {image_path.name}")

    print(f"Predicted Class: {predicted_class}")

    print(f"Confidence: {confidence:.2f}%")

    print("================================")

    return predicted_class, confidence


# ============================================================
# STEP 13: OPTIONAL TEST IMAGE
# ============================================================

# To test a new image, uncomment the following lines
# and replace the path with your image's full path.

# test_image_path = r"C:\path\to\your\test_image.jpg"
# predict_image(test_image_path)


# ============================================================
# PROJECT COMPLETE
# ============================================================

print("\nTraining pipeline completed successfully!")