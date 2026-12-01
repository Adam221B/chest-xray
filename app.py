import os
import time
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from src.gradcam import generate_gradcam_overlay

TFLITE_PATH = "models/model_quant.tflite"
KERAS_PATH = "models/mobilenet_xray.keras"

st.set_page_config(
    page_title="Chest X-Ray Pneumonia Detection",
    page_icon="🫁",
    layout="wide",
)

st.title("🫁 Chest X-Ray Classification & Edge Inference Dashboard")
st.caption("TFLite Quantized MobileNetV2 • Real-time Latency & Grad-CAM Explainability")


@st.cache_resource
def load_tflite_interpreter(model_path: str):
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    return interpreter


@st.cache_resource
def load_keras_model(model_path: str):
    if os.path.exists(model_path):
        return tf.keras.models.load_model(model_path)
    return None


interpreter = load_tflite_interpreter(TFLITE_PATH)
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()
keras_model = load_keras_model(KERAS_PATH)

tflite_size_mb = os.path.getsize(TFLITE_PATH) / (1024 * 1024)

uploaded_file = st.file_uploader(
    "Upload a Chest X-Ray image (JPG / PNG)",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    resized = image.resize((224, 224))
    input_arr = np.expand_dims(np.array(resized, dtype=np.float32), axis=0)
    input_arr = preprocess_input(input_arr)

    # TFLite Inference & Latency Measurement
    t0 = time.perf_counter()
    interpreter.set_tensor(input_details[0]["index"], input_arr)
    interpreter.invoke()
    prob = float(interpreter.get_tensor(output_details[0]["index"])[0][0])
    latency_ms = (time.perf_counter() - t0) * 1000

    label = "PNEUMONIA" if prob >= 0.5 else "NORMAL"
    confidence = prob * 100 if label == "PNEUMONIA" else (1 - prob) * 100

    # Metrics Row
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Prediction", label)
    m2.metric("Confidence", f"{confidence:.2f}%")
    m3.metric("Inference Latency", f"{latency_ms:.2f} ms")
    m4.metric("TFLite Model Size", f"{tflite_size_mb:.2f} MB")

    st.divider()

    # Visual Comparison: Original vs Grad-CAM
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Uploaded Chest X-Ray")
        st.image(resized, use_container_width=True)

    with col2:
        st.subheader("Grad-CAM Attention Heatmap")
        if keras_model is not None:
            overlay = generate_gradcam_overlay(keras_model, image)
            st.image(overlay, use_container_width=True)
        else:
            st.info(
                "Grad-CAM heatmap requires `models/mobilenet_xray.keras` locally. "
                "Production container uses `model_quant.tflite` for fast edge inference."
            )

st.divider()
st.warning(
    "**Disclaimer:** This application is built for educational and MLOps demonstration purposes only. "
    "It is not a certified medical device and should not be used for clinical diagnosis."
)