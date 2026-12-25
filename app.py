import streamlit as st
import numpy as np
import pandas as pd
import re
from collections import Counter
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Deep Learning App", page_icon="🤖", layout="centered")
st.title("🤖 Deep Learning App")

choice = st.sidebar.selectbox("Choose Model", ["ANN - Placement Predictor", "CNN - Waste Classifier", "RNN - Rain Prediction", "NLP - Next Word Predictor"])
st.sidebar.write("---")
st.sidebar.write("Made with ❤️ using Synthetic Data - No Dataset Needed!")

# ================= 1. ANN =================
if choice == "ANN - Placement Predictor":
    st.markdown("<h1 style='text-align:center;color:#FF4B4B'>🎓 Placement Predictor - ANN</h1>", unsafe_allow_html=True)
    st.write("No dataset needed! Synthetic student data la train aagum model.")

    np.random.seed(42)
    n = 500
    cgpa = np.random.uniform(5, 10, n)
    aptitude = np.random.randint(40, 100, n)
    internship = np.random.randint(0, 2, n)
    placed = ((cgpa > 7.5) & (aptitude > 65)).astype(int)

    df = pd.DataFrame({"CGPA": cgpa, "Aptitude": aptitude, "Internship": internship, "Placed": placed})
    X_train, X_test, y_train, y_test = train_test_split(df[["CGPA","Aptitude","Internship"]], df["Placed"], test_size=0.2)

    model = MLPClassifier(hidden_layer_sizes=(32,16), max_iter=500, random_state=42)
    model.fit(X_train, y_train)
    st.success(f"Model Accuracy: {model.score(X_test, y_test)*100:.1f}%")

    st.subheader("Try Live Prediction 👇")
    cgpa_in = st.slider("CGPA", 5.0, 10.0, 8.0)
    apt_in = st.slider("Aptitude Score", 40, 100, 75)
    intern_in = st.selectbox("Internship Done?", ["Yes","No"])

    if st.button("Predict Placement", use_container_width=True):
        inp = [[cgpa_in, apt_in, 1 if intern_in=="Yes" else 0]]
        pred = model.predict(inp)[0]
        prob = model.predict_proba(inp)[0][1]
        if pred == 1:
            st.balloons()
            st.success(f"✅ Placed! Chance: {prob*100:.1f}%")
        else:
            st.warning(f"❌ Not Placed Yet. Chance: {prob*100:.1f}% - Improve Aptitude!")

# ================= 2. CNN =================
elif choice == "CNN - Waste Classifier":
    st.markdown("<h1 style='text-align:center;color:#00C853'>♻️ Waste Classifier - CNN</h1>", unsafe_allow_html=True)
    st.info("Model trained on synthetic images. Upload any image to test live!")
    from PIL import Image
    import tensorflow as tf
    from tensorflow.keras import layers, models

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
    uploaded = st.file_uploader("Upload Waste Image", type=["jpg","png","jpeg"])
    if uploaded:
        img = Image.open(uploaded).resize((32,32))
        st.image(img, caption="Uploaded Image", width=200)
        arr = np.array(img) / 255.0
        arr = np.expand_dims(arr, axis=0)
        pred = model.predict(arr, verbose=0)[0][0]
        label = "Recyclable ♻️" if pred > 0.5 else "Organic 🍌"
        st.success(f"Prediction: **{label}** | Confidence: {pred*100:.1f}%")

# ================= 3. RNN =================
elif choice == "RNN - Rain Prediction":
    st.markdown("<h1 style='text-align:center;color:#2196F3'>🌧️ Rain Prediction - LSTM</h1>", unsafe_allow_html=True)
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense

    np.random.seed(42)
    days = 100
    temp = 28 + 3*np.sin(np.linspace(0, 10, days)) + np.random.randn(days)
    humidity = 60 + 20*np.sin(np.linspace(0, 10, days)) + np.random.randn(days)*5
    st.line_chart({"Temperature": temp, "Humidity": humidity})

    X, y = [], []
    for i in range(90):
        X.append(np.column_stack([temp[i:i+10], humidity[i:i+10]]))
        y.append(humidity[i+10])
    X, y = np.array(X), np.array(y)

    @st.cache_resource
    def train_lstm():
        m = Sequential([LSTM(32, input_shape=(10,2)), Dense(1)])
        m.compile(optimizer="adam", loss="mse")
        m.fit(X, y, epochs=10, verbose=0)
        return m

    model = train_lstm()
    if st.button("Predict Tomorrow Rain", use_container_width=True):
        last_seq = np.expand_dims(np.column_stack([temp[-10:], humidity[-10:]]), axis=0)
        pred_hum = model.predict(last_seq, verbose=0)[0][0]
        rain_chance = min(95, max(5, pred_hum))
        st.metric("Tomorrow Humidity Prediction", f"{pred_hum:.1f}%")
        st.progress(int(rain_chance))
        if rain_chance > 70:
            st.success(f"🌧️ Rain Chance High: {rain_chance:.0f}% - Take Umbrella!")
        else:
            st.info(f"☀️ Rain Chance Low: {rain_chance:.0f}%")

# ================= 4. NLP =================
elif choice == "NLP - Next Word Predictor":
    st.markdown("<h1 style='text-align:center;color:#9C27B0'>💬 Next Word Predictor - NLP</h1>", unsafe_allow_html=True)
    corpus = """
    i love artificial intelligence and machine learning is amazing
    i love deep learning and neural networks are powerful
    machine learning is fun and artificial intelligence is future
    deep learning models can predict next word easily
    """
    words = re.findall(r"\w+", corpus.lower())
    pairs = Counter(zip(words[:-1], words[1:]))
    st.write("Type a word, model will predict next word! Try: `i`, `machine`, `deep`")
    user_input = st.text_input("Enter a word:", "i").lower().strip()
    if st.button("Predict Next Word", use_container_width=True):
        candidates = {w2: c for (w1, w2), c in pairs.items() if w1 == user_input}
        if candidates:
            best = max(candidates, key=candidates.get)
            st.success(f"Next word prediction: **{user_input} {best}** ✨")
            st.bar_chart(candidates)
        else:
            st.warning("Word not in corpus. Try: i, love, machine, deep, learning")
