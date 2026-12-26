
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve,
    average_precision_score
)

st.set_page_config(
    page_title="CreditWise Model Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("📊 CreditWise - Model Evaluation Dashboard")
st.write("Performance analysis of the reduced-feature Logistic Regression model.")

# Load dataset
df = pd.read_csv("data/train_u6lujuX_CVtuZ9i.csv")

# Prepare data
X = df.drop(columns=["Loan_ID", "Loan_Status", "Gender", "Married"])
y = df["Loan_Status"].map({"N": 0, "Y": 1})

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Load model
model = joblib.load("models/reduced_feature_pipeline.pkl")

# Predictions
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# Metrics
accuracy = accuracy_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob)

st.subheader("Model Performance")

col1, col2 = st.columns(2)

col1.metric("Accuracy", f"{accuracy * 100:.2f}%")
col2.metric("ROC-AUC", f"{roc_auc:.4f}")

# Confusion matrix
st.subheader("Confusion Matrix")

cm = confusion_matrix(y_test, y_pred)

fig, ax = plt.subplots()
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Rejected", "Approved"],
    yticklabels=["Rejected", "Approved"],
    ax=ax
)

ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")

st.pyplot(fig)
plt.close(fig)

# Classification report
st.subheader("Classification Report")

report = classification_report(
    y_test,
    y_pred,
    target_names=["Rejected", "Approved"],
    output_dict=True
)

report_df = pd.DataFrame(report).transpose()

st.dataframe(report_df.round(3))

st.info(
    "Educational demonstration only. "
    "These metrics do not establish that the model is suitable "
    "or fair for real lending decisions."
)

# Precision-Recall Curve
st.subheader("Precision-Recall Curve")

precision, recall, pr_thresholds = precision_recall_curve(
    y_test,
    y_prob
)

average_precision = average_precision_score(
    y_test,
    y_prob
)

fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(
    recall,
    precision,
    label=f"Reduced Logistic Regression (AP = {average_precision:.3f})"
)

ax.axhline(
    y=(y_test == 1).mean(),
    linestyle="--",
    label="Positive Class Baseline"
)

ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("Precision-Recall Curve - CreditWise")
ax.legend()

st.pyplot(fig)
plt.close(fig)

st.metric(
    "Average Precision",
    f"{average_precision:.4f}"
)

# Rejected Class Evaluation

st.subheader("Rejected Class Performance")

# Make Rejected (class 0) the positive class
y_test_rejected = (y_test == 0).astype(int)
y_prob_rejected = 1 - y_prob

precision_rej, recall_rej, thresholds_rej = precision_recall_curve(
    y_test_rejected,
    y_prob_rejected
)

ap_rejected = average_precision_score(
    y_test_rejected,
    y_prob_rejected
)

fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(
    recall_rej,
    precision_rej,
    label=f"Rejected Class (AP = {ap_rejected:.3f})"
)

ax.axhline(
    y=y_test_rejected.mean(),
    linestyle="--",
    label="Rejected Class Baseline"
)

ax.set_xlabel("Rejected Recall")
ax.set_ylabel("Rejected Precision")
ax.set_title("Precision-Recall Curve - Rejected Applicants")
ax.legend()

st.pyplot(fig)
plt.close(fig)

st.metric(
    "Rejected Class Average Precision",
    f"{ap_rejected:.4f}"
)

