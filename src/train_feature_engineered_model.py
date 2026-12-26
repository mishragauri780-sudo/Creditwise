
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    roc_auc_score,
    recall_score
)

# Load dataset
df = pd.read_csv("data/train_u6lujuX_CVtuZ9i.csv")

# Remove ID and sensitive columns
X = df.drop(
    columns=["Loan_ID", "Loan_Status", "Gender", "Married"]
).copy()

y = df["Loan_Status"].map({"N": 0, "Y": 1})

# Feature Engineering
X["Total_Income"] = (
    X["ApplicantIncome"] + X["CoapplicantIncome"]
)

X["Loan_to_Income_Ratio"] = (
    X["LoanAmount"] / X["Total_Income"].replace(0, np.nan)
)

X["EMI"] = (
    X["LoanAmount"] /
    X["Loan_Amount_Term"].replace(0, np.nan)
)

print("\nNew Features Created:")
print([
    "Total_Income",
    "Loan_to_Income_Ratio",
    "EMI"
])

# Identify columns
numerical_cols = X.select_dtypes(
    include=["int64", "float64"]
).columns

categorical_cols = X.select_dtypes(
    include=["object"]
).columns

# Numerical preprocessing
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing
preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numerical_cols),
    ("cat", categorical_transformer, categorical_cols)
])

# Create model
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        C=0.01,
        max_iter=1000
    ))
])

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Train
model.fit(X_train, y_train)

# Predict probabilities
y_prob = model.predict_proba(X_test)[:, 1]

# Evaluate using threshold 0.60
y_pred = (y_prob >= 0.60).astype(int)

print("\n========== FEATURE ENGINEERED MODEL ==========")

print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Rejected", "Approved"]
))

print(
    "Rejected Recall:",
    recall_score(y_test, y_pred, pos_label=0)
)

print("ROC-AUC:", roc_auc_score(y_test, y_prob))

# Save model
Path("models").mkdir(exist_ok=True)

joblib.dump(
    model,
    "models/feature_engineered_pipeline.pkl"
)

print("\nFeature Engineered Model Saved Successfully!")
print("Location: models/feature_engineered_pipeline.pkl")
