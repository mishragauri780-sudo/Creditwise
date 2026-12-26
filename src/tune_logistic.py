
import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)


# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv("data/train_u6lujuX_CVtuZ9i.csv")

df = df.drop(columns=["Loan_ID"])

X = df.drop(columns=["Loan_Status"])
y = df["Loan_Status"].map({"Y": 1, "N": 0})


# ==========================================
# 2. IDENTIFY COLUMNS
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
# 3. PREPROCESSING
# ==========================================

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


# ==========================================
# 4. TRAIN-TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# ==========================================
# 5. CREATE PIPELINE
# ==========================================

pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=2000))
])


# ==========================================
# 6. DEFINE PARAMETERS
# ==========================================

param_grid = {
    "classifier__C": [0.01, 0.1, 1, 10, 100],

    "classifier__class_weight": [
        None,
        "balanced"
    ]
}


# ==========================================
# 7. GRID SEARCH
# ==========================================

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=5,
    scoring="roc_auc",
    n_jobs=-1,
    verbose=1
)

print("\n========== HYPERPARAMETER TUNING ==========")

grid_search.fit(X_train, y_train)


# ==========================================
# 8. BEST PARAMETERS
# ==========================================

print("\nBest Parameters:")

print(grid_search.best_params_)

print("\nBest Cross-Validation ROC-AUC:")

print(round(grid_search.best_score_, 4))


# ==========================================
# 9. TEST BEST MODEL
# ==========================================

best_model = grid_search.best_estimator_

y_pred = best_model.predict(X_test)

y_prob = best_model.predict_proba(X_test)[:, 1]


# ==========================================
# 10. MODEL EVALUATION
# ==========================================

print("\n========== TUNED MODEL EVALUATION ==========")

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
# 11. SAVE TUNED MODEL
# ==========================================

Path("models").mkdir(exist_ok=True)

joblib.dump(
    best_model,
    "models/tuned_logistic_model.pkl"
)

print("\nTuned model saved successfully!")

print("Location: models/tuned_logistic_model.pkl")
