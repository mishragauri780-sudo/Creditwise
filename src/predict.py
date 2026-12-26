import pandas as pd
import joblib

# Load saved models and preprocessing objects
artifacts = joblib.load("creditwise_models.pkl")

lr = artifacts["Logistic Regression"]
knn = artifacts["KNN"]
nb = artifacts["Naive Bayes"]

scaler = artifacts["scaler"]
feature_columns = artifacts["feature_columns"]
numerical_columns = artifacts["numerical_columns"]

# Read dataset to get valid category options
original_df = pd.read_csv("data/loan_approval.csv")

employment_options = original_df["Employment"].unique()
education_options = original_df["Education"].unique()

print("CREDITWISE LOAN PREDICTION SYSTEM")

# Take customer details
income = float(input("Enter monthly income: "))
credit_score = float(input("Enter credit score: "))
loan_amount = float(input("Enter loan amount: "))

print("\nEmployment options:", list(employment_options))
employment = input("Enter employment: ")

print("\nEducation options:", list(education_options))
education = input("Enter education: ")

# Validate categories
if employment not in employment_options:
    raise ValueError("Invalid employment option!")

if education not in education_options:
    raise ValueError("Invalid education option!")

# Create customer DataFrame
customer = pd.DataFrame([{
    "Income": income,
    "Credit_Score": credit_score,
    "Loan_Amount": loan_amount,
    "Employment": employment,
    "Education": education
}])

# Encode categorical columns
customer = pd.get_dummies(
    customer,
    columns=["Employment", "Education"],
    drop_first=True,
    dtype=int
)

# Match training feature columns
customer = customer.reindex(
    columns=feature_columns,
    fill_value=0
)

# Scale numerical columns
customer[numerical_columns] = scaler.transform(
    customer[numerical_columns]
)

# Predict using all three models
models = {
    "Logistic Regression": lr,
    "KNN": knn,
    "Naive Bayes": nb
}

print("\n--- LOAN PREDICTION RESULTS ---")

for name, model in models.items():
    prediction = model.predict(customer)[0]

    result = "Likely Approved" if prediction == 1 else "Likely Not Approved"

    print(f"{name}: {result}")