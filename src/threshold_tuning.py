
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score
)

# Load dataset
df = pd.read_csv("data/train_u6lujuX_CVtuZ9i.csv")

# Prepare features and target
X = df.drop(
    columns=["Loan_ID", "Loan_Status", "Gender", "Married"]
)

y = df["Loan_Status"].map({"N": 0, "Y": 1})

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Load reduced model
model = joblib.load("models/reduced_feature_pipeline.pkl")

# Get predicted probabilities
y_prob = model.predict_proba(X_test)[:, 1]

# Test different thresholds
thresholds = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]

results = []

for threshold in thresholds:

    y_pred = (y_prob >= threshold).astype(int)

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    tn, fp, fn, tp = cm.ravel()

    results.append({
        "Threshold": threshold,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Rejected_Recall": recall_score(
            y_test, y_pred, pos_label=0
        ),
        "Rejected_Precision": precision_score(
            y_test, y_pred, pos_label=0, zero_division=0
        ),
        "Approved_Recall": recall_score(
            y_test, y_pred, pos_label=1
        ),
        "Approved_Precision": precision_score(
            y_test, y_pred, pos_label=1, zero_division=0
        ),
        "False_Approvals": fn,
        "False_Rejections": fp
    })

results_df = pd.DataFrame(results)

print("\n========== THRESHOLD COMPARISON ==========")
print(results_df.round(3).to_string(index=False))

results_df.to_csv(
    "reports/threshold_comparison.csv",
    index=False
)

print("\nThreshold comparison saved!")
print("Location: reports/threshold_comparison.csv")

print("\nROC-AUC:", roc_auc_score(y_test, y_prob))
