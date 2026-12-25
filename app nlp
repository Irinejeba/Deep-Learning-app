import streamlit as st
import numpy as np
from collections import Counter
import re

st.set_page_config(page_title="Next Word Predictor | NLP", page_icon="💬")
st.markdown("<h1 style='text-align:center;color:#9C27B0'>💬 Next Word Predictor - NLP</h1>", unsafe_allow_html=True)

# In-built corpus - no download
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
