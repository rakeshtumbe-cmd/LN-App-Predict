import streamlit as st
import pandas as pd
import joblib

# Load the trained Random Forest model
model = joblib.load('loan_approval_rf_model.pkl')

# Page title and description
st.set_page_config(page_title="Loan Approval Predictor", page_icon=)
st.title("Bank Loan Approval Prediction System")
st.write("Enter the applicant's financial and employment details below to check loan eligibility.")

# Input fields for applicant details
income = st.number_input("Applicant Income (₹ '000 / month)", min_value=1, max_value=1000, value=50)
credit_score = st.number_input("Credit Score (300 - 900)", min_value=300, max_value=900, value=720)
loan_amount = st.number_input("Loan Amount Requested (₹ '000)", min_value=10, max_value=5000, value=250)
employment_years = st.number_input("Employment Experience (Years)", min_value=0, max_value=50, value=5)

# Prediction button
if st.button("Predict Loan Status"):
    # Create a DataFrame matching the training feature names
    input_data = pd.DataFrame({
        'Applicant_Income': [income],
        'Credit_Score': [credit_score],
        'Loan_Amount': [loan_amount],
        'Employment_Years': [employment_years]
    })
    
    # Make prediction
    prediction = model.predict(input_data)[0]
    
    # Display result
    if prediction == "Approved":
        st.success("Loan Status: APPROVED")
    else:
        st.error("Loan Status: REJECTED")
