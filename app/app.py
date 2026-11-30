import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# ==========================================================
# PAGE CONFIG
# ==========================================================

st.set_page_config(
    page_title="SkySentinel AI",
    page_icon="🛰️",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ==========================================================
# LOAD CSS
# ==========================================================

with open("app/styles/style.css") as css:
    st.markdown(
        f"<style>{css.read()}</style>",
        unsafe_allow_html=True
    )

# ==========================================================
# LOAD MODEL
# ==========================================================

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("models/efficientnet.keras")

model = load_model()

CLASS_NAMES = ["bird", "drone"]

# ==========================================================
# PREDICTION
# ==========================================================

def predict(image):

    image = image.resize((224, 224))
    image = np.array(image).astype("float32")
    image = np.expand_dims(image, axis=0)

    prediction = model.predict(image, verbose=0)

    predicted_class = np.argmax(prediction)
    confidence = float(np.max(prediction))

    return (
        CLASS_NAMES[predicted_class],
        confidence,
        prediction[0]
    )

# ==========================================================
# HERO
# ==========================================================

st.title("🛰️ SkySentinel AI")

st.caption("AI-powered Bird & Drone Classification")

st.divider()
# ==========================================================
# IMAGE UPLOAD
# ==========================================================

st.subheader("📤 Upload Image")

uploaded_file = st.file_uploader(
    "Choose a Bird or Drone Image",
    type=["jpg", "jpeg", "png"]
)

image = None

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.markdown("### 🖼️ Uploaded Image")

    st.image(
        image,
        use_container_width=True
    )

st.divider()
# ==========================================================
# AI ANALYSIS
# ==========================================================

st.subheader("🤖 AI Analysis")

if image is not None:

    label, confidence, probs = predict(image)

    if label == "bird":
        st.success("🦅 Bird Detected")
    else:
        st.success("🚁 Drone Detected")

    st.metric(
        label="Confidence",
        value=f"{confidence*100:.2f}%"
    )

    st.write("### Class Probabilities")

    st.write(f"🦅 Bird : {probs[0]*100:.2f}%")
    st.progress(float(probs[0]))

    st.write(f"🚁 Drone : {probs[1]*100:.2f}%")
    st.progress(float(probs[1]))

else:

    st.info("Upload an image to begin analysis.")

st.divider()