import streamlit as st
import numpy as np
import pandas as pd
import pickle

st.title("Customer Churn Prediction Dashboard")

# Load model & preprocessor
model = xgb_model
preprocessor = preprocessor

st.sidebar.header("Customer Input")

tenure = st.sidebar.slider("Tenure (Months)", 0, 72, 12)
monthly_charges = st.sidebar.slider("Monthly Charges", 20, 150, 70)
contract = st.sidebar.selectbox("Contract Type",
                                 ["Month-to-month", "One year", "Two year"])
payment = st.sidebar.selectbox("Payment Method",
                               ["Electronic check", "Mailed check",
                                "Bank transfer (automatic)",
                                "Credit card (automatic)"])

age = st.sidebar.slider("Age", 18, 70, 30)
late_payments = st.sidebar.slider("Late Payments", 0, 5, 1)

if st.button("Predict Churn"):

    input_data = pd.DataFrame({
        "tenure": [tenure],
        "MonthlyCharges": [monthly_charges],
        "Contract": [contract],
        "PaymentMethod": [payment],
        "Age": [age],
        "LatePayments": [late_payments]
    })

    input_processed = preprocessor.transform(input_data)

    prob = model.predict_proba(input_processed)[0][1]

    st.subheader(f"Churn Probability: {round(prob*100,2)}%")

    if prob > 0.75:
        st.error("High Risk Customer")
    elif prob > 0.5:
        st.warning("Medium Risk Customer")
    else:
        st.success("Low Risk Customer")
