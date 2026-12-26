
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# Load dataset
df = pd.read_csv("data/train_u6lujuX_CVtuZ9i.csv")

# Prepare original features
X = df.drop(
    columns=["Loan_ID", "Loan_Status", "Gender", "Married"]
).copy()

y = df["Loan_Status"].map({"N": 0, "Y": 1})

# Create engineered features
X_engineered = X.copy()

X_engineered["Total_Income"] = (
    X_engineered["ApplicantIncome"]
    + X_engineered["CoapplicantIncome"]
)

X_engineered["Loan_to_Income_Ratio"] = (
    X_engineered["LoanAmount"]
    / X_engineered["Total_Income"].replace(0, np.nan)
)

X_engineered["EMI"] = (
    X_engineered["LoanAmount"]
    / X_engineered["Loan_Amount_Term"].replace(0, np.nan)
)

# Same train-test split
indices = np.arange(len(X))

train_idx, test_idx = train_test_split(
    indices,
    test_size=0.20,
    random_state=42,
    stratify=y
)

X_test = X.iloc[test_idx]
X_engineered_test = X_engineered.iloc[test_idx]
y_test = y.iloc[test_idx]

# Load both saved models
reduced_model = joblib.load(
    "models/reduced_feature_pipeline.pkl"
)

engineered_model = joblib.load(
    "models/feature_engineered_pipeline.pkl"
)

# Get probabilities
reduced_prob = reduced_model.predict_proba(X_test)[:, 1]

engineered_prob = engineered_model.predict_proba(
    X_engineered_test
)[:, 1]

# Compare models at both thresholds
results = []

models = {
    "Reduced Model": reduced_prob,
    "Feature Engineered Model": engineered_prob
}

for model_name, probabilities in models.items():

    for threshold in [0.50, 0.60]:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        results.append({
            "Model": model_name,
            "Threshold": threshold,
            "Accuracy": accuracy_score(
                y_test, predictions
            ),
            "Macro_F1": f1_score(
                y_test, predictions, average="macro"
            ),
            "Rejected_Recall": recall_score(
                y_test, predictions, pos_label=0
            ),
            "Rejected_Precision": precision_score(
                y_test, predictions,
                pos_label=0, zero_division=0
            ),
            "Approved_Recall": recall_score(
                y_test, predictions, pos_label=1
            ),
            "ROC_AUC": roc_auc_score(
                y_test, probabilities
            )
        })

results_df = pd.DataFrame(results)

print("\n========== FINAL MODEL COMPARISON ==========")
print(results_df.round(4).to_string(index=False))

# Save report
results_df.to_csv(
    "reports/final_model_comparison.csv",
    index=False
)

print("\nComparison completed successfully!")
print("Report: reports/final_model_comparison.csv")
