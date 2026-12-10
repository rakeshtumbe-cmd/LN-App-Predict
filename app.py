import joblib
import pandas as pd
import streamlit as st

# Load the saved Random Forest model

with open("loan_model.pkl", "rb") as file:
    model = pickle.load(file)

# App Title and Description

st.set_page_config(page_title="Loan Approval Predictor",)
st.title("Bank Loan Approval Prediction")
st.write("Enter the applicant's financial and employment details below to check loan eligibility.")

# Input fields for applicant details
income = st.number_input("Applicant Income (₹'000 / month)", min_value=10, max_value=500, value=50)
credit_score = st.number_input("Credit Score", min_value=300, max_value=900, value=720)
loan_amount = st.number_input("Loan Amount (₹'000)", min_value=50, max_value=2000, value=250)
employment_years = st.number_input("Employment Years", min_value=0, max_value=40, value=5)

# Predict button
if st.button("Check Loan Status"):
    # Format input into a DataFrame matching training columns
    input_data = pd.DataFrame({
        "Income": [income],
        "Credit_Score": [credit_score],
        "Loan_Amount": [loan_amount],
        "Employment_Years": [employment_years]
    })
    
    # Make prediction
    prediction = model.predict(input_data)[0]
    
    # Display result
    if prediction == "Approved":
        st.success("The loan application is **APPROVED**.")
    else:
        st.error("the loan application is **REJECTED**.")
