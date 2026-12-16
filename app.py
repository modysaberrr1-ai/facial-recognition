"""Streamlit demo app for CNN Facial Recognition."""

from __future__ import annotations

import tempfile

import streamlit as st
from PIL import Image

from src.predict import FacePredictor


@st.cache_resource
def load_predictor(detector: str = "mtcnn") -> FacePredictor:
    """Cache the loaded PyTorch model across Streamlit reruns."""
    return FacePredictor(detector=detector)


st.title("CNN Face Recognition System")

threshold = st.slider(
    "Confidence Threshold",
    min_value=0.30,
    max_value=0.95,
    value=0.70,
    step=0.05,
)
detector = st.selectbox("Face Detector", options=["mtcnn", "haar"], index=0)

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image")

    if st.button("Recognize Face"):
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as temp:
            image.save(temp.name)
            image_path = temp.name

        try:
            predictor = load_predictor(detector=detector)
            predictor.threshold = threshold
            results, output_path = predictor.predict_face(image_path)

            st.subheader("Recognition Result")
            st.image(output_path)

            for idx, result in enumerate(results, start=1):
                conf = float(result["confidence"])
                st.write(f"Face {idx}: **{result['name']}** ({conf:.1%})")
                st.progress(min(1.0, max(0.0, conf)))
        except Exception as exc:
            st.error(str(exc))
