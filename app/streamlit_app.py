# streamlit_app.py
import streamlit as st
import requests
import numpy as np

st.title("🚦 STGGAN Traffic Speed Predictor")

st.write("Enter recent traffic speeds for each node (12 timesteps):")
num_nodes = 3
data = []

for t in range(12):
    row = []
    for n in range(num_nodes):
        val = st.number_input(f"Speed (t-{12-t}) node {n+1}", value=float(60 + 5*np.random.randn()))
        row.append(val)
    data.append(row)

if st.button("Predict next speeds"):
    response = requests.post("http://127.0.0.1:8000/predict", json={"data": data})
    st.json(response.json())
