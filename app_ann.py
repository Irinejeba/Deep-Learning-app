import streamlit as st
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Placement Predictor | ANN", page_icon="🎓", layout="centered")
st.markdown("<h1 style='text-align:center;color:#FF4B4B'>🎓 Placement Predictor - ANN</h1>", unsafe_allow_html=True)
st.write("No dataset needed! Synthetic student data la train aagum model.")

# Synthetic data - no download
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
