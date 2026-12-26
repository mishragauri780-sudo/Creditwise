
import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate
)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    make_scorer,
    recall_score
)


# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv("data/train_u6lujuX_CVtuZ9i.csv")

print("Dataset shape:", df.shape)


# ==========================================
# 2. REMOVE UNNECESSARY COLUMN
# ==========================================

df = df.drop(columns=["Loan_ID"])


# ==========================================
# 3. SEPARATE FEATURES AND TARGET
# ==========================================

X = df.drop(columns=["Loan_Status"])
y = df["Loan_Status"].map({"Y": 1, "N": 0})


# ==========================================
# 4. IDENTIFY COLUMNS
# ==========================================

numerical_cols = [
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History"
]

categorical_cols = [
    "Gender",
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "Property_Area"
]


# ==========================================
# 5. NUMERICAL PREPROCESSING
# ==========================================

numerical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])


# ==========================================
# 6. CATEGORICAL PREPROCESSING
# ==========================================

categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])


# ==========================================
# 7. COMBINE PREPROCESSING
# ==========================================

preprocessor = ColumnTransformer(transformers=[
    ("num", numerical_pipeline, numerical_cols),
    ("cat", categorical_pipeline, categorical_cols)
])


# ==========================================
# 8. TRAIN-TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", X_train.shape[0])
print("Testing records:", X_test.shape[0])


# ==========================================
# 9. CREATE TWO MODELS
# ==========================================

original_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

balanced_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])


# ==========================================
# 10. STRATIFIED CROSS-VALIDATION
# ==========================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "accuracy": "accuracy",
    "roc_auc": "roc_auc",
    "macro_f1": "f1_macro",

    "rejected_recall": make_scorer(
        recall_score,
        pos_label=0
    ),

    "approved_recall": make_scorer(
        recall_score,
        pos_label=1
    )
}


# ==========================================
# 11. COMPARE BOTH MODELS
# ==========================================

models_to_compare = {
    "Original Logistic Regression": original_model,
    "Balanced Logistic Regression": balanced_model
}

print("\n========== CROSS VALIDATION ==========")

for name, current_model in models_to_compare.items():

    print("\n", "=" * 45)
    print(name)
    print("=" * 45)

    scores = cross_validate(
        current_model,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring
    )

    for metric in scoring:

        values = scores["test_" + metric]

        print(
            metric,
            "| Mean:", round(values.mean(), 4),
            "| Std:", round(values.std(), 4)
        )


# ==========================================
# 12. TRAIN BALANCED MODEL
# ==========================================

print("\n========== FINAL MODEL TRAINING ==========")

balanced_model.fit(X_train, y_train)

y_pred = balanced_model.predict(X_test)

y_prob = balanced_model.predict_proba(X_test)[:, 1]


# ==========================================
# 13. MODEL EVALUATION
# ==========================================

print("\n========== MODEL EVALUATION ==========")

print(
    "Accuracy:",
    accuracy_score(y_test, y_pred)
)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Rejected", "Approved"],
        zero_division=0
    )
)

print("\nConfusion Matrix:")

print(confusion_matrix(y_test, y_pred))

print(
    "\nROC-AUC:",
    roc_auc_score(y_test, y_prob)
)


# ==========================================
# 14. SAVE MODEL
# ==========================================

Path("models").mkdir(exist_ok=True)

joblib.dump(
    balanced_model,
    "models/loan_approval_pipeline.pkl"
)

print("\nBalanced model saved successfully!")

print("Location: models/loan_approval_pipeline.pkl")

# ==========================================
# 15. ERROR ANALYSIS
# ==========================================

print("\n========== ERROR ANALYSIS ==========")

# Create a copy of test data
results = X_test.copy()

# Add actual and predicted results
results["Actual_Status"] = y_test.map({
    0: "Rejected",
    1: "Approved"
})

results["Predicted_Status"] = pd.Series(
    y_pred,
    index=X_test.index
).map({
    0: "Rejected",
    1: "Approved"
})

# Add prediction probability
results["Approval_Probability"] = y_prob

# Identify incorrect predictions
results["Prediction_Correct"] = (
    results["Actual_Status"] ==
    results["Predicted_Status"]
)

# Separate incorrect predictions
errors = results[
    results["Prediction_Correct"] == False
]

# Create reports folder
Path("reports").mkdir(exist_ok=True)

# Save all test predictions
results.to_csv(
    "reports/test_predictions.csv",
    index=False
)

# Save only incorrect predictions
errors.to_csv(
    "reports/misclassified_cases.csv",
    index=False
)

# Display results
print("Total test records:", len(results))

print("Correct predictions:", results["Prediction_Correct"].sum())

print("Incorrect predictions:", len(errors))

print("\nIncorrect prediction details:")

print(errors[
    ["Actual_Status", "Predicted_Status", "Approval_Probability"]
])

print("\nError analysis reports saved successfully!")

