
import joblib
import pandas as pd

# Load trained model
model = joblib.load(
    "models/reduced_feature_pipeline.pkl"
)

# Test applicant data
test_data = pd.DataFrame([{
    "Dependents": "0",
    "Education": "Graduate",
    "Self_Employed": "No",
    "ApplicantIncome": 8000,
    "CoapplicantIncome": 2000,
    "LoanAmount": 120,
    "Loan_Amount_Term": 360,
    "Credit_History": 1.0,
    "Property_Area": "Urban"
}])

# Test 1: Prediction
prediction = model.predict(test_data)

assert len(prediction) == 1
assert prediction[0] in [0, 1]

print("TEST 1 PASSED: Model prediction works.")

# Test 2: Probability
probabilities = model.predict_proba(test_data)

assert probabilities.shape == (1, 2)
assert abs(probabilities.sum() - 1.0) < 1e-6

print("TEST 2 PASSED: Probability calculation works.")

# Test 3: Valid probability range
assert all(
    0 <= probability <= 1
    for probability in probabilities[0]
)

print("TEST 3 PASSED: Probability values are valid.")

# Test 4: No missing prediction
assert prediction[0] is not None

print("TEST 4 PASSED: Prediction is not missing.")

print("\nALL TESTS COMPLETED SUCCESSFULLY!")
