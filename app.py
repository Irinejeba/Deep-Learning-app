import streamlit as st

st.title("Deep Learning App")

choice = st.sidebar.selectbox(
    "Choose Model",
    ["ANN", "RNN", "CNN"]
)

if choice == "ANN":
    st.header("ANN Model")
    # unga ANN code inga

elif choice == "RNN":
    st.header("RNN Model")
    # unga RNN code inga

elif choice == "CNN":
    st.header("CNN Model")
    # unga CNN code inga
