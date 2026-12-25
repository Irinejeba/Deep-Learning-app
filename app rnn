import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

st.set_page_config(page_title="Rain Predictor | RNN", page_icon="🌧️")
st.markdown("<h1 style='text-align:center;color:#2196F3'>🌧️ Rain Prediction - LSTM</h1>", unsafe_allow_html=True)

# Synthetic weather sequence - no download
np.random.seed(42)
days = 100
temp = 28 + 3*np.sin(np.linspace(0, 10, days)) + np.random.randn(days)
humidity = 60 + 20*np.sin(np.linspace(0, 10, days)) + np.random.randn(days)*5

st.line_chart({"Temperature": temp, "Humidity": humidity})

# Prepare sequence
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
