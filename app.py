import joblib
import pandas as pd

# Load the pre-trained Random Forest model (no CSV required)
model = joblib.load("loan_approval_model.pkl")

def predict_loan(income, credit_score, loan_amount, employment_years):
    applicant_data = pd.DataFrame({
        'Applicant_Income': [income],
        'Credit_Score': [credit_score],
        'Loan_Amount': [loan_amount],
        'Employment_Years': [employment_years]
    })
    result = model.predict(applicant_data)[0]
    return result

if __name__ == "__main__":
    print("--- Bank Loan Approval Prediction System ---")
    income = float(input("Enter Applicant Income (₹'000/month): "))
    credit_score = int(input("Enter Credit Score: "))
    loan_amount = float(input("Enter Loan Amount (₹'000): "))
    employment_years = int(input("Enter Employment Years: "))

    status = predict_loan(income, credit_score, loan_amount, employment_years)
    print(f"\nLoan Application Status: {status}")
