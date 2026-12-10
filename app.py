import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# 1. Load the dataset using Pandas
df = pd.read_csv("loan_approval.csv")

# 2. Separate input features and target variable
X = df[["Applicant_Income", "Credit_Score", "Loan_Amount", "Employment_Years"]]
y = df["Loan_Status"]

# 3. Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# 4. Train a Random Forest Classifier
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 5. Predict loan approval for a new applicant
new_applicant = pd.DataFrame([[52, 740, 240, 6]], columns=X.columns)
print("New Applicant Prediction:", model.predict(new_applicant)[0])

# 6. Evaluate model performance using accuracy
y_pred = model.predict(X_test)
print(f"Model Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")

# 7. Save the trained model as a PKL file
joblib.dump(model, "loan_approval_model.pkl")
print("Saved model to loan_approval_model.pkl")
