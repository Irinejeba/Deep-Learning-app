import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras import layers, models

st.set_page_config(page_title="Waste Classifier | CNN", page_icon="♻️")
st.markdown("<h1 style='text-align:center;color:#00C853'>♻️ Waste Classifier - CNN</h1>", unsafe_allow_html=True)

# Synthetic images - no download
@st.cache_resource
def train_cnn():
    X = np.random.rand(200, 32, 32, 3).astype("float32")
    y = np.random.randint(0, 2, 200)
    model = models.Sequential([
        layers.Conv2D(16, (3,3), activation="relu", input_shape=(32,32,3)),
        layers.MaxPooling2D((2,2)),
        layers.Conv2D(32, (3,3), activation="relu"),
        layers.MaxPooling2D((2,2)),
        layers.Flatten(),
        layers.Dense(32, activation="relu"),
        layers.Dense(1, activation="sigmoid")
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    model.fit(X, y, epochs=3, verbose=0)
    return model

model = train_cnn()
st.info("Model trained on synthetic images. Upload any image to test live!")

uploaded = st.file_uploader("Upload Waste Image", type=["jpg","png","jpeg"])
if uploaded:
    img = Image.open(uploaded).resize((32,32))
    st.image(img, caption="Uploaded Image", width=200)
    arr = np.array(img) / 255.0
    arr = np.expand_dims(arr, axis=0)
    pred = model.predict(arr, verbose=0)[0][0]
    label = "Recyclable ♻️" if pred > 0.5 else "Organic 🍌"
    st.success(f"Prediction: **{label}** | Confidence: {pred*100:.1f}%")
