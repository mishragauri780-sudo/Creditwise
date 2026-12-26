
import streamlit as st
import pandas as pd
import joblib

# Load trained models
artifacts = joblib.load("creditwise_models.pkl")

lr = artifacts["Logistic Regression"]
knn = artifacts["KNN"]
nb = artifacts["Naive Bayes"]

scaler = artifacts["scaler"]
feature_columns = artifacts["feature_columns"]
numerical_columns = artifacts["numerical_columns"]

# Load dataset for category options
original_df = pd.read_csv("data/loan_approval.csv")

employment_options = original_df["Employment"].unique().tolist()
education_options = original_df["Education"].unique().tolist()

# Page configuration
st.set_page_config(
    page_title="CreditWise",
    page_icon="💳",
    layout="centered"
)

# Application heading
st.title("💳 CreditWise")
st.subheader("AI-Powered Loan Approval Prediction")
st.write("Enter customer details to generate model predictions.")

# Customer input form
with st.form("loan_form"):

    st.header("Customer Information")

    income = st.number_input(
        "Monthly Income",
        min_value=0.0,
        value=50000.0
    )

    credit_score = st.number_input(
        "Credit Score",
        min_value=0,
        max_value=900,
        value=750
    )

    loan_amount = st.number_input(
        "Loan Amount",
        min_value=0.0,
        value=200000.0
    )

    employment = st.selectbox(
        "Employment",
        employment_options
    )

    education = st.selectbox(
        "Education",
        education_options
    )

    submit = st.form_submit_button("Predict Loan Approval")



    
if submit:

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

    # Match training columns
    customer = customer.reindex(
        columns=feature_columns,
        fill_value=0
    )

    # Scale numerical columns
    customer[numerical_columns] = scaler.transform(
        customer[numerical_columns]
    )

    # Define models
    models = {
        "Logistic Regression": lr,
        "KNN": knn,
        "Naive Bayes": nb
    }

    # Prediction dashboard
    st.header("📊 Prediction Dashboard")

    results = {}

    for name, model in models.items():
        prediction = model.predict(customer)[0]

        results[name] = (
            "Likely Approved"
            if prediction == 1
            else "Likely Not Approved"
        )

    st.subheader("Model-wise Results")

    for name, result in results.items():
        st.write(f"**{name}:** {result}")

    # Majority voting
    approved_count = sum(
        result == "Likely Approved"
        for result in results.values()
    )

    total_models = len(results)

    st.metric(
        "Models predicting approval",
        f"{approved_count}/{total_models}"
    )

    if approved_count > total_models / 2:
        st.success("Majority Prediction: Likely Approved")
    else:
        st.error("Majority Prediction: Likely Not Approved")

    st.info(
        "Educational prediction only. "
        "Not an actual lending decision."
    )
