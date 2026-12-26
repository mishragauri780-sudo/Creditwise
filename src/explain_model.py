
import pandas as pd
import joblib

# ==========================================
# 1. LOAD TRAINED MODEL
# ==========================================

model = joblib.load("models/tuned_logistic_model.pkl")

print("\n========== MODEL EXPLAINABILITY ==========")


# ==========================================
# 2. GET PREPROCESSOR AND CLASSIFIER
# ==========================================

preprocessor = model.named_steps["preprocessor"]

classifier = model.named_steps["classifier"]


# ==========================================
# 3. GET FEATURE NAMES
# ==========================================

feature_names = preprocessor.get_feature_names_out()

coefficients = classifier.coef_[0]


# ==========================================
# 4. CREATE FEATURE IMPORTANCE TABLE
# ==========================================

importance_df = pd.DataFrame({

    "Feature": feature_names,

    "Coefficient": coefficients

})

importance_df["Absolute_Impact"] = (
    importance_df["Coefficient"].abs()
)


# ==========================================
# 5. SORT FEATURES
# ==========================================

importance_df = importance_df.sort_values(
    by="Absolute_Impact",
    ascending=False
)


# ==========================================
# 6. DISPLAY TOP 15 FEATURES
# ==========================================

print("\nTop 15 Features by Absolute Coefficient:")

print(
    importance_df.head(15).round(4).to_string(index=False)
)


# ==========================================
# 7. POSITIVE AND NEGATIVE FEATURES
# ==========================================

print("\nPositive Coefficients:")

print(
    importance_df[
        importance_df["Coefficient"] > 0
    ].head(10).to_string(index=False)
)


print("\nNegative Coefficients:")

print(
    importance_df[
        importance_df["Coefficient"] < 0
    ].head(10).to_string(index=False)
)


# ==========================================
# 8. SAVE REPORT
# ==========================================

importance_df.to_csv(
    "reports/feature_coefficients.csv",
    index=False
)

print("\nFeature analysis saved successfully!")

print("Location: reports/feature_coefficients.csv")
