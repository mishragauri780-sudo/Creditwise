
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    roc_auc_score
)

# Load dataset
df = pd.read_csv("data/train_u6lujuX_CVtuZ9i.csv")

# Prepare features and target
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

# Load models
reduced_model = joblib.load(
    "models/reduced_feature_pipeline.pkl"
)

engineered_model = joblib.load(
    "models/feature_engineered_pipeline.pkl"
)

# Create 5-fold cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

models = {
    "Reduced Model": (reduced_model, X),
    "Feature Engineered Model": (engineered_model, X_engineered)
}

results = []

for model_name, (model, features) in models.items():

    print(f"\nEvaluating: {model_name}")

    # Generate predictions for each validation fold
    probabilities = cross_val_predict(
        model,
        features,
        y,
        cv=cv,
        method="predict_proba",
        n_jobs=-1
    )[:, 1]

    for threshold in [0.50, 0.60]:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        results.append({
            "Model": model_name,
            "Threshold": threshold,
            "Accuracy": accuracy_score(y, predictions),
            "Macro_F1": f1_score(
                y, predictions, average="macro"
            ),
            "Rejected_Recall": recall_score(
                y, predictions, pos_label=0
            ),
            "Approved_Recall": recall_score(
                y, predictions, pos_label=1
            ),
            "ROC_AUC": roc_auc_score(y, probabilities)
        })

results_df = pd.DataFrame(results)

print("\n========== 5-FOLD CROSS-VALIDATION RESULTS ==========")
print(results_df.round(4).to_string(index=False))

# Save report
results_df.to_csv(
    "reports/cross_validation_results.csv",
    index=False
)

print("\nCross-validation completed successfully!")
print("Report: reports/cross_validation_results.csv")
