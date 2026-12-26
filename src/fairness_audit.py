
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from pathlib import Path

# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv("data/train_u6lujuX_CVtuZ9i.csv")

df = df.drop(columns=["Loan_ID"])

X = df.drop(columns=["Loan_Status"])
y = df["Loan_Status"].map({"Y": 1, "N": 0})


# ==========================================
# 2. RECREATE TEST DATA
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# ==========================================
# 3. LOAD TRAINED MODEL
# ==========================================

model = joblib.load("models/tuned_logistic_model.pkl")

y_pred = model.predict(X_test)


# ==========================================
# 4. CREATE AUDIT DATAFRAME
# ==========================================

audit_df = X_test.copy()

audit_df["Actual"] = y_test
audit_df["Predicted"] = y_pred

print("\n========== GENDER FAIRNESS AUDIT ==========")


# ==========================================
# 5. CALCULATE GROUP METRICS
# ==========================================

results = []

for gender, group in audit_df.groupby("Gender"):

    total = len(group)

    approval_rate = (
        group["Predicted"] == 1
    ).mean()

    actual_approval_recall = (
        (group["Actual"] == 1) &
        (group["Predicted"] == 1)
    ).sum()

    total_actual_approved = (
        group["Actual"] == 1
    ).sum()

    recall = (
        actual_approval_recall / total_actual_approved
        if total_actual_approved > 0
        else None
    )

    results.append({
        "Gender": gender,
        "Total_Applicants": total,
        "Predicted_Approval_Rate": round(approval_rate, 4),
        "Approved_Recall": (
            round(recall, 4) if recall is not None else None
        )
    })


# ==========================================
# 6. DISPLAY RESULTS
# ==========================================

results_df = pd.DataFrame(results)

print("\nGender-wise Results:")

print(results_df.to_string(index=False))


# ==========================================
# 7. SAVE REPORT
# ==========================================

Path("reports").mkdir(exist_ok=True)

results_df.to_csv(
    "reports/gender_fairness_audit.csv",
    index=False
)

print("\nFairness audit saved successfully!")

print("Location: reports/gender_fairness_audit.csv")
