
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    recall_score
)


# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv("data/train_u6lujuX_CVtuZ9i.csv")

df = df.drop(columns=["Loan_ID"])

X = df.drop(columns=["Loan_Status"])
y = df["Loan_Status"].map({"Y": 1, "N": 0})


# Keep gender only for group-level auditing
gender_test_source = X["Gender"]


# ==========================================
# 2. TRAIN-TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

gender_test = X_test["Gender"].copy()


# ==========================================
# 3. FUNCTION TO CREATE MODEL
# ==========================================

def create_model(numerical_cols, categorical_cols):

    numerical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", numerical_pipeline, numerical_cols),
        ("cat", categorical_pipeline, categorical_cols)
    ])

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            C=0.01,
            max_iter=2000
        ))
    ])

    return model


# ==========================================
# 4. DEFINE FEATURES
# ==========================================

all_numerical = [
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History"
]

all_categorical = [
    "Gender",
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "Property_Area"
]

reduced_categorical = [
    "Dependents",
    "Education",
    "Self_Employed",
    "Property_Area"
]


# ==========================================
# 5. CREATE TWO MODELS
# ==========================================

full_model = create_model(
    all_numerical,
    all_categorical
)

reduced_model = create_model(
    all_numerical,
    reduced_categorical
)


# ==========================================
# 6. TRAIN BOTH MODELS
# ==========================================

full_model.fit(X_train, y_train)

reduced_model.fit(
    X_train.drop(columns=["Gender", "Married"]),
    y_train
)


# ==========================================
# 7. MAKE PREDICTIONS
# ==========================================

full_pred = full_model.predict(X_test)

full_prob = full_model.predict_proba(X_test)[:, 1]

reduced_pred = reduced_model.predict(
    X_test.drop(columns=["Gender", "Married"])
)

reduced_prob = reduced_model.predict_proba(
    X_test.drop(columns=["Gender", "Married"])
)[:, 1]


# ==========================================
# 8. COMPARE MODEL PERFORMANCE
# ==========================================

models = {
    "With Sensitive Features": (full_pred, full_prob),
    "Without Gender and Married": (reduced_pred, reduced_prob)
}

performance_results = []

for name, (pred, prob) in models.items():

    performance_results.append({

        "Model": name,

        "Accuracy": accuracy_score(y_test, pred),

        "Macro_F1": f1_score(
            y_test, pred, average="macro"
        ),

        "Rejected_Recall": recall_score(
            y_test, pred, pos_label=0
        ),

        "Approved_Recall": recall_score(
            y_test, pred, pos_label=1
        ),

        "ROC_AUC": roc_auc_score(y_test, prob)

    })


performance_df = pd.DataFrame(performance_results)

print("\n========== MODEL PERFORMANCE ==========")

print(performance_df.round(4).to_string(index=False))


# ==========================================
# 9. COMPARE GENDER GROUP PREDICTIONS
# ==========================================

audit_data = pd.DataFrame({
    "Gender": gender_test,
    "Full_Model_Prediction": full_pred,
    "Reduced_Model_Prediction": reduced_pred
})

print("\n========== GENDER GROUP COMPARISON ==========")

group_results = []

for gender, group in audit_data.groupby("Gender"):

    group_results.append({

        "Gender": gender,

        "Applicants": len(group),

        "Full_Model_Approval_Rate": (
            group["Full_Model_Prediction"] == 1
        ).mean(),

        "Reduced_Model_Approval_Rate": (
            group["Reduced_Model_Prediction"] == 1
        ).mean()

    })


group_df = pd.DataFrame(group_results)

print(group_df.round(4).to_string(index=False))


# ==========================================
# 10. SAVE REPORTS
# ==========================================

Path("reports").mkdir(exist_ok=True)

performance_df.to_csv(
    "reports/sensitive_feature_performance.csv",
    index=False
)

group_df.to_csv(
    "reports/sensitive_feature_group_comparison.csv",
    index=False
)

print("\nReports saved successfully!")
