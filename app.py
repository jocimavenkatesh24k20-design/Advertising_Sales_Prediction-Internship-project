import streamlit as st
import joblib
import numpy as np

# Load the trained model
model = joblib.load("sales_model.pkl")

# App Title
st.title("📊 Advertising Sales Prediction")

st.write("Enter the advertisement budget to predict Sales.")

# User Inputs
tv = st.number_input("TV Advertisement Budget", min_value=0.0)
radio = st.number_input("Radio Advertisement Budget", min_value=0.0)
newspaper = st.number_input("Newspaper Advertisement Budget", min_value=0.0)

# Prediction
if st.button("Predict Sales"):

    input_data = np.array([[tv, radio, newspaper]])

    prediction = model.predict(input_data)

    st.success(f"Predicted Sales: {prediction[0]:.2f}")