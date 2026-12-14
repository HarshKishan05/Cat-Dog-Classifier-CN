# ============================================================
# PROJECT: CAT-DOG CLASSIFIER USING CUSTOM CNN
# FILE: predict.py
# PURPOSE: Load the trained CNN model and predict whether a
#          user-provided image is a Cat or a Dog.
# ============================================================


# ============================================================
# STEP 01: IMPORT REQUIRED LIBRARIES
# ============================================================

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from PIL import UnidentifiedImageError


# ============================================================
# STEP 02: DEFINE MODEL PATH AND IMAGE PARAMETERS
# ============================================================

# Resolve the project directory dynamically from this script's location.
BASE_DIR = Path(__file__).resolve().parent

# Default improved model path, with automatic fallback to the v1 baseline.
V2_MODEL_PATH = BASE_DIR / "models" / "cat_dog_classifier_v2.keras"
V1_MODEL_PATH = BASE_DIR / "cat_dog_classifier.keras"

# Must match the image dimensions used during training in train.py.
IMAGE_SIZE = (180, 180)


# ============================================================
# STEP 03: LOAD THE TRAINED MODEL
# ============================================================

def resolve_model_path(cli_model: str | None = None) -> Path:
    """
    Pick which saved model to load:
    1. Explicit --model path if provided
    2. Improved models/cat_dog_classifier_v2.keras if trained
    3. Baseline cat_dog_classifier.keras fallback
    """
    if cli_model is not None:
        candidate = Path(cli_model.strip().strip('"').strip("'")).expanduser()
        if not candidate.is_absolute():
            candidate = BASE_DIR / candidate
        return candidate

    if V2_MODEL_PATH.is_file():
        return V2_MODEL_PATH
    return V1_MODEL_PATH


def load_trained_model(model_path: Path) -> tf.keras.Model:
    """Load the saved .keras model from disk for inference."""
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Trained model not found at: {model_path}\n"
            "Please run train.py first to generate the saved .keras model."
        )

    print(f"Loading model from: {model_path}")
    model = tf.keras.models.load_model(model_path)
    return model


# ============================================================
# STEP 04: ACCEPT AND VALIDATE IMAGE PATH FROM USER
# ============================================================

def get_image_path(cli_path: str | None = None) -> Path:
    """
    Get an image path from either a command-line argument or user input,
    strip accidental quotes, and verify that it points to an existing file.
    """
    if cli_path is None:
        raw_input_path = input(
            "Enter the path to a cat or dog image: "
        ).strip()
    else:
        raw_input_path = cli_path.strip()

    # Windows 'Copy as path' wraps paths in double quotes; remove them safely.
    cleaned_path = raw_input_path.strip('"').strip("'")

    if not cleaned_path:
        raise ValueError("No image path was provided.")

    image_path = Path(cleaned_path).expanduser()

    if not image_path.exists():
        raise FileNotFoundError(f"Image path does not exist: {image_path}")

    if not image_path.is_file():
        raise IsADirectoryError(
            f"Expected an image file, but got a folder: {image_path}"
        )

    return image_path


# ============================================================
# STEP 05: PREPROCESS IMAGE AND PREDICT CAT OR DOG
# ============================================================

def model_has_rescaling_layer(model: tf.keras.Model) -> bool:
    """
    Check whether the trained model already contains a Rescaling layer.
    In train.py, Rescaling(1.0 / 255) is built inside the model, so
    dividing by 255.0 again beforehand would scale pixels twice (0 to 1/255).
    """
    return any(
        isinstance(layer, tf.keras.layers.Rescaling)
        for layer in model.layers
    )


def preprocess_image(
    image_path: Path,
    apply_manual_rescaling: bool,
) -> tuple[object, np.ndarray]:
    """
    Load and resize the image to 180x180, convert it to a NumPy array,
    optionally divide by 255.0, and add the batch dimension.
    """
    try:
        # Load the image from disk and resize to 180x180 RGB pixels.
        pil_image = tf.keras.utils.load_img(
            image_path,
            target_size=IMAGE_SIZE,
        )
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(
            f"Could not open '{image_path}' as a valid image file."
        ) from exc

    # Convert the PIL image into a 3D NumPy array of shape (180, 180, 3).
    image_array = tf.keras.utils.img_to_array(pil_image)

    # Match the training preprocessing:
    # - Always divide by 255.0 when the model has no internal Rescaling layer.
    # - Skip dividing again if the model already normalizes internally.
    if apply_manual_rescaling:
        image_array = image_array / 255.0

    # CNNs expect a 4D batch tensor: (batch_size, height, width, channels).
    # Expanding along axis=0 turns (180, 180, 3) into (1, 180, 180, 3).
    image_batch = np.expand_dims(image_array, axis=0)

    return pil_image, image_batch


def predict_image(
    model: tf.keras.Model,
    image_path: Path,
    show_plot: bool = True,
) -> tuple[str, float]:
    """Run inference on one image, print the result, and display the image."""
    has_rescaling = model_has_rescaling_layer(model)
    pil_image, image_batch = preprocess_image(
        image_path=image_path,
        apply_manual_rescaling=not has_rescaling,
    )

    # The model outputs a single sigmoid value between 0.0 and 1.0.
    # During training, class_names=["cats", "dogs"] mapped:
    #   0.0 -> Cat
    #   1.0 -> Dog
    dog_probability = float(model.predict(image_batch, verbose=0)[0][0])

    if dog_probability >= 0.5:
        predicted_class = "Dog"
        confidence = dog_probability * 100.0
    else:
        predicted_class = "Cat"
        confidence = (1.0 - dog_probability) * 100.0

    # ========================================================
    # STEP 06: DISPLAY PREDICTION RESULTS
    # ========================================================
    print("\n========== PREDICTION RESULT ==========")
    print(f"Image           : {image_path.name}")
    print(f"Predicted Class : {predicted_class}")
    print(f"Confidence      : {confidence:.2f}%")
    print(f"Raw Dog Prob    : {dog_probability:.4f}")
    print("=======================================\n")

    # ========================================================
    # STEP 07: DISPLAY THE INPUT IMAGE USING MATPLOTLIB
    # ========================================================
    if show_plot:
        plt.figure(figsize=(5, 5))
        plt.imshow(pil_image)
        plt.title(f"Prediction: {predicted_class} ({confidence:.2f}%)")
        plt.axis("off")
        plt.tight_layout()
        plt.show()

    return predicted_class, confidence


# ============================================================
# STEP 08: ENTRY POINT
# ============================================================

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Predict whether an image is a Cat or a Dog."
    )
    parser.add_argument(
        "image_path",
        nargs="?",
        default=None,
        help="Optional path to a cat or dog image.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional path to a .keras model (defaults to v2 if available, else v1).",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Skip opening the Matplotlib window (useful for automated runs).",
    )
    args = parser.parse_args()

    try:
        model_path = resolve_model_path(args.model)
        model = load_trained_model(model_path)
        image_path = get_image_path(args.image_path)
        predict_image(model, image_path, show_plot=not args.no_show)
        return 0
    except (FileNotFoundError, IsADirectoryError, ValueError) as exc:
        print(f"\nError: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())

