"""Streamlit app: upload image, predict, show confidence."""

import sys
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import CLASS_NAMES, IMG_SIZE  # noqa: E402

MODEL_PATH = PROJECT_ROOT / "models" / "cancer_model.h5"

st.set_page_config(page_title="Cancer Detection CNN", page_icon="🔬", layout="centered")


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return tf.keras.models.load_model(MODEL_PATH)


def preprocess(image: Image.Image) -> np.ndarray:
    image = image.convert("RGB").resize(IMG_SIZE)
    arr = np.array(image, dtype=np.float32)
    arr = np.expand_dims(arr, axis=0) / 255.0
    return arr


def main():
    st.title("Cancer Detection Using CNN")
    st.markdown("Upload a histopathology image for **Benign** vs **Malignant** classification.")

    model = load_model()
    if model is None:
        st.error("Model not found. Train first: `python -m src.train`")
        st.stop()

    uploaded = st.file_uploader("Upload image", type=["jpg", "jpeg", "png", "bmp"])

    if uploaded:
        image = Image.open(uploaded)
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Uploaded Image")
            st.image(image, use_container_width=True)

        with col2:
            st.subheader("Prediction")
            with st.spinner("Analyzing..."):
                arr = preprocess(image)
                score = float(model.predict(arr, verbose=0)[0][0])

            malignant_prob = score
            benign_prob = 1.0 - score
            label = "Malignant" if malignant_prob >= 0.5 else "Benign"
            confidence = max(malignant_prob, benign_prob) * 100

            if label == "Malignant":
                st.error(f"**{label}** — {confidence:.1f}% confidence")
            else:
                st.success(f"**{label}** — {confidence:.1f}% confidence")

            st.progress(confidence / 100)
            st.metric("Benign probability", f"{benign_prob * 100:.1f}%")
            st.metric("Malignant probability", f"{malignant_prob * 100:.1f}%")

    st.divider()
    st.caption("For educational use only. Not a substitute for medical diagnosis.")


if __name__ == "__main__":
    main()
