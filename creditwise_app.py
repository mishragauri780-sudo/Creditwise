
import streamlit as st
import pandas as pd
import joblib

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="CreditWise",
    page_icon="🏦",
    layout="wide"
)


# ==========================================
# 2. LOAD MACHINE LEARNING MODEL
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load(
        "models/reduced_feature_pipeline.pkl"
    )


model = load_model()


# ==========================================
# 3. SESSION STATE
# ==========================================

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

if "last_result" not in st.session_state:
    st.session_state.last_result = None


# ==========================================
# 4. SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("🏦 CreditWise")
st.sidebar.caption("AI Loan Prediction System")

page = st.sidebar.radio(
    "Navigation",
    ["Home", "Prediction", "History", "Analytics"]
)


# ==========================================
# 5. HOME PAGE
# ==========================================

if page == "Home":

    st.title("🏦 CreditWise Dashboard")
    st.subheader("AI-Based Loan Approval Prediction")

    st.info(
        "Educational ML demonstration only. "
        "Not suitable for real lending decisions."
    )

    total = len(
        st.session_state.prediction_history
    )

    approved = sum(
        x["Prediction"] == "Approved"
        for x in st.session_state.prediction_history
    )

    rejected = total - approved

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Predictions",
        total
    )

    col2.metric(
        "Approved Predictions",
        approved
    )

    col3.metric(
        "Rejected Predictions",
        rejected
    )

    st.divider()

    st.subheader("About This Project")

    st.write("""
    CreditWise is a machine learning project that demonstrates
    loan approval prediction using Logistic Regression.

    Project Features:

    - Data preprocessing
    - Machine learning model training
    - Model evaluation
    - Prediction probability
    - Prediction history
    - Basic prediction analytics
    """)


# ==========================================
# 6. PREDICTION PAGE
# ==========================================

elif page == "Prediction":

    st.title("📝 Loan Prediction")

    st.write(
        "Enter applicant information below."
    )

    # Applicant form
    with st.form("prediction_form"):

        dependents = st.selectbox(
            "Number of Dependents",
            ["0", "1", "2", "3+"]
        )

        education = st.selectbox(
            "Education",
            ["Graduate", "Not Graduate"]
        )

        self_employed = st.selectbox(
            "Self Employed",
            ["Yes", "No"]
        )

        applicant_income = st.number_input(
            "Applicant Income (dataset units)",
            min_value=0,
            value=5000
        )

        coapplicant_income = st.number_input(
            "Coapplicant Income (dataset units)",
            min_value=0,
            value=0
        )

        loan_amount = st.number_input(
            "Loan Amount (dataset units)",
            min_value=1,
            value=150
        )

        loan_term = st.selectbox(
            "Loan Term (months)",
            [360, 180, 240, 120, 60, 480]
        )

        credit_history = st.selectbox(
            "Credit History",
            [1.0, 0.0]
        )

        property_area = st.selectbox(
            "Property Area",
            ["Urban", "Semiurban", "Rural"]
        )

        submitted = st.form_submit_button(
            "Predict Loan Status"
        )

    # ======================================
    # 7. INPUT VALIDATION AND PREDICTION
    # ======================================

    if submitted:

        errors = []

        if applicant_income < 0:
            errors.append(
                "Applicant income cannot be negative."
            )

        if coapplicant_income < 0:
            errors.append(
                "Coapplicant income cannot be negative."
            )

        if loan_amount <= 0:
            errors.append(
                "Loan amount must be greater than zero."
            )

        if loan_term <= 0:
            errors.append(
                "Loan term must be greater than zero."
            )

        # Display validation errors
        if errors:

            for error in errors:
                st.error(error)

        else:

            # Prepare input data
            input_data = pd.DataFrame([{
                "Dependents": dependents,
                "Education": education,
                "Self_Employed": self_employed,
                "ApplicantIncome": applicant_income,
                "CoapplicantIncome": coapplicant_income,
                "LoanAmount": loan_amount,
                "Loan_Amount_Term": loan_term,
                "Credit_History": credit_history,
                "Property_Area": property_area
            }])

            # Generate prediction
            prediction = model.predict(
                input_data
            )[0]

            probabilities = model.predict_proba(
                input_data
            )[0]

            approval_probability = (
                probabilities[1] * 100
            )

            status = (
                "Approved"
                if prediction == 1
                else "Rejected"
            )

            # Save latest result
            st.session_state.last_result = {
                "Prediction": status,
                "Probability": round(
                    approval_probability, 2
                )
            }

            # Save prediction history
            st.session_state.prediction_history.append({
                "Date & Time": pd.Timestamp.now().strftime(
                    "%d-%m-%Y %H:%M:%S"
                ),
                "Applicant Income": applicant_income,
                "Loan Amount": loan_amount,
                "Credit History": credit_history,
                "Property Area": property_area,
                "Approval Probability (%)": round(
                    approval_probability, 2
                ),
                "Prediction": status
            })

    # ======================================
    # 8. DISPLAY PREDICTION RESULT
    # ======================================

    if st.session_state.last_result is not None:

        st.divider()

        st.subheader("Prediction Result")

        result = st.session_state.last_result

        st.metric(
            "Estimated Approval Probability",
            f"{result['Probability']:.2f}%"
        )

        if result["Prediction"] == "Approved":

            st.success(
                "Model Prediction: Approved"
            )

        else:

            st.error(
                "Model Prediction: Rejected"
            )

        st.caption(
            "Statistical model output only, not a bank decision "
            "or reliable estimate of loan eligibility."
        )


# ==========================================
# 9. HISTORY PAGE
# ==========================================

elif page == "History":

    st.title("📊 Prediction History")

    if st.session_state.prediction_history:

        history_df = pd.DataFrame(
            st.session_state.prediction_history
        )

        st.dataframe(
            history_df,
            use_container_width=True
        )

        st.metric(
            "Total Predictions",
            len(history_df)
        )

        # Download history
        st.download_button(
            label="Download History CSV",
            data=history_df.to_csv(index=False),
            file_name="creditwise_history.csv",
            mime="text/csv"
        )

        # Clear history
        if st.button("Clear History"):

            st.session_state.prediction_history = []

            st.session_state.last_result = None

            st.rerun()

    else:

        st.info(
            "No prediction history available."
        )


# ==========================================
# 10. ANALYTICS PAGE
# ==========================================

elif page == "Analytics":

    st.title("📈 Prediction Analytics")

    if st.session_state.prediction_history:

        history_df = pd.DataFrame(
            st.session_state.prediction_history
        )

        counts = (
            history_df["Prediction"]
            .value_counts()
            .reindex(
                ["Approved", "Rejected"],
                fill_value=0
            )
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Approved",
            int(counts["Approved"])
        )

        col2.metric(
            "Rejected",
            int(counts["Rejected"])
        )

        st.subheader(
            "Prediction Distribution"
        )

        chart_data = counts.rename_axis(
            "Prediction"
        ).reset_index(name="Count")

        st.bar_chart(
            chart_data,
            x="Prediction",
            y="Count"
        )

    else:

        st.info(
            "Make some predictions first to see analytics."
        )
