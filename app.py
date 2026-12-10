import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import streamlit as st
 
# Dataset
data = {
    'Income': [45, 25, 60, 30, 75, 35, 55, 28, 80, 40, 65, 32, 70, 48, 27, 58],
    'CreditScore': [750, 580, 780, 620, 810, 590, 720, 560, 830, 650, 790, 610, 800, 690, 570, 760],
    'LoanAmount': [200, 300, 250, 350, 300, 250, 200, 400, 350, 220, 280, 330, 290, 240, 380, 260],
    'EmploymentYears': [5, 2, 8, 3, 10, 1, 6, 2, 12, 4, 9, 3, 11, 5, 2, 7],
    'LoanStatus': [
        'Approved', 'Rejected', 'Approved', 'Rejected',
        'Approved', 'Rejected', 'Approved', 'Rejected',
        'Approved', 'Approved', 'Approved', 'Rejected',
        'Approved', 'Approved', 'Rejected', 'Approved'
    ]
}
 
# Create DataFrame
df = pd.DataFrame(data)
 
# Encode target
df['LoanStatus'] = df['LoanStatus'].map({
    'Approved': 1,
    'Rejected': 0
})
 
# Features and target
X = df[['Income', 'CreditScore', 'LoanAmount', 'EmploymentYears']]
y = df['LoanStatus']
 
# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)
 
# Train model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)
 
model.fit(X_train, y_train)
 
# Evaluate
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
 
print(f"Model Accuracy: {accuracy:.2f}")
 
# Save model
with open("loan_approval_model.pkl", "wb") as file:
    pickle.dump(model, file)
 
print("Model saved as loan_approval_model.pkl")
 
# Test Prediction
new_applicant = [[50, 730, 250, 6]]
 
result = model.predict(new_applicant)
 
if result[0] == 1:
    print("Loan Approved")
else:
    print("Loan Rejected")
