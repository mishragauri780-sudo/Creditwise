
import joblib
import pandas as pd
import numpy as np

# Load model
model = joblib.load(
    "models/reduced_feature_pipeline.pkl"
)

# Valid test applicant
valid_data = {
    "Dependents": "0",
    "Education": "Graduate",
    "Self_Employed": "No",
    "ApplicantIncome": 8000,
    "CoapplicantIncome": 2000,
    "LoanAmount": 120,
    "Loan_Amount_Term": 360,
    "Credit_History": 1.0,
    "Property_Area": "Urban"
}

# Test 1: Missing values
missing_data = valid_data.copy()
missing_data["ApplicantIncome"] = np.nan

missing_df = pd.DataFrame([missing_data])

try:
    result = model.predict(missing_df)
    assert len(result) == 1
    print("TEST 1 PASSED: Missing values handled.")
except Exception as e:
    print("TEST 1 FAILED:", e)


# Test 2: Unexpected category
unknown_data = valid_data.copy()
unknown_data["Property_Area"] = "Unknown"

unknown_df = pd.DataFrame([unknown_data])

try:
    result = model.predict(unknown_df)
    assert len(result) == 1
    print("TEST 2 PASSED: Unknown category handled.")
except Exception as e:
    print("TEST 2 FAILED:", e)


# Test 3: Zero income
zero_data = valid_data.copy()
zero_data["ApplicantIncome"] = 0
zero_data["CoapplicantIncome"] = 0

zero_df = pd.DataFrame([zero_data])

try:
    result = model.predict(zero_df)
    assert len(result) == 1
    print("TEST 3 PASSED: Zero income handled.")
except Exception as e:
    print("TEST 3 FAILED:", e)


# Test 4: Negative income
negative_data = valid_data.copy()
negative_data["ApplicantIncome"] = -5000

negative_df = pd.DataFrame([negative_data])

try:
    result = model.predict(negative_df)
    assert len(result) == 1
    print("TEST 4 COMPLETED: Model accepted negative income.")
    print("IMPORTANT: Application validation is required.")
except Exception as e:
    print("TEST 4 PASSED: Model rejected negative income.")


# Test 5: Prediction consistency
test_df = pd.DataFrame([valid_data])

prediction_1 = model.predict(test_df)
prediction_2 = model.predict(test_df)

assert np.array_equal(prediction_1, prediction_2)

print("TEST 5 PASSED: Predictions are consistent.")

print("\nADVANCED TESTING COMPLETED!")
