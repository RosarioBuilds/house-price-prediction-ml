import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("models/best_model.pkl")

# Load dataset for location options
df = pd.read_csv("data/cleaned_house_price.csv")

st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="centered"
)

st.title("🏠 House Price Prediction")
st.write(
    "Predict residential property prices "
    "using Machine Learning."
)

st.divider()

# User inputs
locations = sorted(df["Location"].dropna().unique())

location = st.selectbox(
    "Select Location",
    locations
)

bhk = st.selectbox(
    "Number of Bedrooms (BHK)",
    sorted(df["BHK"].dropna().unique())
)

area = st.number_input(
    "Total Area (sq.ft)",
    min_value=100,
    max_value=20000,
    value=1500
)

# Prediction
if st.button("Predict House Price"):

    input_data = pd.DataFrame({
        "Location": [location],
        "BHK": [bhk],
        "Total_Sq.ft": [area]
    })

    prediction = model.predict(input_data)[0]

    st.success(
        f"Estimated House Price: ₹{prediction:,.0f}"
    )

    st.info(
        "This is an estimated value based on "
        "the historical dataset, not an official valuation."
    )