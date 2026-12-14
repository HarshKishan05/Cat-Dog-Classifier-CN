# ============================================================
# PROJECT: CAT-DOG CLASSIFIER USING CUSTOM CNN
# FILE: app.py
# PURPOSE: Beginner-friendly Streamlit web app for classifying
#          uploaded Cat or Dog images using the improved CNN.
# ============================================================


# ============================================================
# STEP 01: IMPORT REQUIRED LIBRARIES
# ============================================================

from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, UnidentifiedImageError


# ============================================================
# STEP 02: PAGE CONFIGURATION & CONSTANTS
# ============================================================

st.set_page_config(
    page_title="Cat vs Dog Classifier",
    page_icon="🐱",
    layout="centered",
)

# Resolve project paths relative to this script.
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "cat_dog_classifier_v2.keras"

# Must match the (180, 180) resolution used when training in train.py.
IMAGE_SIZE = (180, 180)


# ============================================================
# STEP 03: LOAD & CACHE THE TRAINED MODEL
# ============================================================

# @st.cache_resource keeps the loaded TensorFlow/Keras model in memory
# across Streamlit reruns so clicking buttons or uploading new images
# does not reload the 5 MB model from disk every time.
@st.cache_resource
def load_classifier_model(model_path: str) -> tf.keras.Model:
    """Load the saved Keras CNN model once and cache it."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Saved model not found at: {path}\n"
            "Run train.py first to create models/cat_dog_classifier_v2.keras."
        )
    return tf.keras.models.load_model(path)


def model_has_rescaling_layer(model: tf.keras.Model) -> bool:
    """
    Check whether the loaded model already contains a Rescaling layer.

    In train.py, tf.keras.layers.Rescaling(1.0 / 255) is built inside the
    model, so it expects raw [0, 255] pixel values and scales them to [0, 1]
    internally. Dividing by 255.0 again beforehand would double-scale pixels.
    """
    return any(
        isinstance(layer, tf.keras.layers.Rescaling)
        for layer in model.layers
    )


# ============================================================
# STEP 04: IMAGE LOADING & PREPROCESSING HELPERS
# ============================================================

def open_uploaded_image(uploaded_file) -> Image.Image:
    """
    Safely open an uploaded image, verify its bytes, and convert to
    3-channel RGB (handles PNG alpha transparency and grayscale images).
    """
    uploaded_file.seek(0)
    image = Image.open(uploaded_file)
    image.load()  # Verify the image stream is complete and valid.
    return image.convert("RGB")


def preprocess_image(
    rgb_image: Image.Image,
    apply_manual_rescaling: bool,
) -> np.ndarray:
    """
    Resize the RGB image to 180x180, convert to a NumPy array,
    optionally divide by 255.0, and add the batch dimension.
    """
    # Use BILINEAR resizing to match tf.keras.utils.load_img() in train/predict.
    resized_image = rgb_image.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)

    # Convert PIL image -> float32 NumPy array of shape (180, 180, 3).
    image_array = tf.keras.utils.img_to_array(resized_image)

    # Match training preprocessing without double-normalizing.
    if apply_manual_rescaling:
        image_array = image_array / 255.0

    # CNN expects a 4D batch tensor: (batch_size, height, width, channels).
    return np.expand_dims(image_array, axis=0)


def predict_cat_or_dog(
    model: tf.keras.Model,
    rgb_image: Image.Image,
) -> tuple[str, float, float]:
    """Run model inference and return (label, confidence_pct, raw_dog_prob)."""
    has_internal_rescaling = model_has_rescaling_layer(model)
    image_batch = preprocess_image(
        rgb_image=rgb_image,
        apply_manual_rescaling=not has_internal_rescaling,
    )

    # Single sigmoid output in [0.0, 1.0]:
    #   class_names=["cats", "dogs"] during training -> 0 = Cat, 1 = Dog.
    raw_dog_prob = float(model.predict(image_batch, verbose=0)[0][0])

    if raw_dog_prob >= 0.5:
        predicted_class = "Dog"
        confidence = raw_dog_prob * 100.0
    else:
        predicted_class = "Cat"
        confidence = (1.0 - raw_dog_prob) * 100.0

    return predicted_class, confidence, raw_dog_prob


# ============================================================
# STEP 05: STREAMLIT USER INTERFACE
# ============================================================

def main() -> None:
    st.title("🐱 Cat vs Dog Classifier")
    st.write(
        "This web application uses a custom **Convolutional Neural Network (CNN)** "
        "deep learning model trained from scratch to classify uploaded **JPG**, "
        "**JPEG**, and **PNG** images as a **Cat** or a **Dog**."
    )

    with st.sidebar:
        st.header("Model Details")
        st.markdown(
            """
            - **Model:** `models/cat_dog_classifier_v2.keras`
            - **Architecture:** Custom 4-block CNN + BatchNorm
            - **Input Size:** `180 × 180` RGB
            - **Validation Accuracy:** `76.40%`
            - **Validation Loss:** `0.4942`
            """
        )
        st.caption(
            "Classes were trained as `0 = Cat` and `1 = Dog` using a "
            "sigmoid output neuron."
        )

    # Load and cache the model once; show a friendly error if missing.
    try:
        model = load_classifier_model(str(MODEL_PATH))
    except Exception as exc:
        st.error(f"Could not load the trained model.\n\nDetails: {exc}")
        st.stop()

    # Step 5.1: File uploader for JPG, JPEG, and PNG images.
    uploaded_file = st.file_uploader(
        "Upload a cat or dog image",
        type=["jpg", "jpeg", "png"],
    )

    if uploaded_file is None:
        st.info("Upload a JPG, JPEG, or PNG image above, then click **Predict Image**.")
        return

    # Step 5.2: Open and validate the uploaded image before displaying it.
    try:
        preview_image = open_uploaded_image(uploaded_file)
    except (UnidentifiedImageError, OSError, ValueError):
        st.error(
            "Invalid or corrupted image file. Please upload a valid "
            "JPG, JPEG, or PNG image."
        )
        return
    except Exception as exc:
        st.error(f"Unexpected error reading the image: {exc}")
        return

    # Step 5.3: Display the uploaded image and prediction controls side by side.
    img_col, result_col = st.columns([1, 1], gap="large")

    with img_col:
        st.image(
            preview_image,
            caption=f"Uploaded: {uploaded_file.name}",
            width="stretch",
        )

    with result_col:
        st.subheader("Run Classification")
        predict_clicked = st.button("Predict Image", type="primary", width="stretch")

        if not predict_clicked:
            st.info("Click **Predict Image** to classify this photo.")
            return

        # Step 5.4: When clicked, reload via Pillow, convert to RGB,
        # resize to 180x180, preprocess, and predict.
        try:
            with st.spinner("Analyzing image..."):
                rgb_image = open_uploaded_image(uploaded_file)
                predicted_class, confidence, raw_dog_prob = predict_cat_or_dog(
                    model, rgb_image
                )
        except (UnidentifiedImageError, OSError, ValueError):
            st.error(
                "Invalid or corrupted image file. Please upload a valid "
                "JPG, JPEG, or PNG image."
            )
            return
        except Exception as exc:
            st.error(f"Prediction failed due to an unexpected error: {exc}")
            return

        display_label = "🐶 Dog" if predicted_class == "Dog" else "🐱 Cat"
        st.success(f"**Prediction:** {display_label}")

        metric_col1, metric_col2 = st.columns(2)
        metric_col1.metric("Predicted Class", display_label)
        metric_col2.metric("Confidence", f"{confidence:.2f}%")

        st.progress(min(max(confidence / 100.0, 0.0), 1.0))
        st.caption(f"Raw sigmoid output (Dog probability): `{raw_dog_prob:.4f}`")

    # Disclaimer outside narrow column for easy reading.
    st.warning(
        "**Disclaimer:** A confidence score reflects how strongly the model's "
        "learned features match one class—it is **not** a guarantee of "
        "correctness. Because this CNN has ~76.40% validation accuracy and "
        "was trained only on cats and dogs, tricky angles, lighting, clutter, "
        "or unrelated objects can still produce confident mistakes."
    )


if __name__ == "__main__":
    main()

