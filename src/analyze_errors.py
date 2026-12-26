
import pandas as pd
from pathlib import Path

# 1. Load incorrect predictions
df = pd.read_csv("reports/misclassified_cases.csv")

print("\n========== ERROR PATTERN ANALYSIS ==========")

# 2. Total incorrect predictions
print("\nTotal incorrect predictions:", len(df))

# 3. Check actual vs predicted status
print("\nActual vs Predicted Status:")

print(pd.crosstab(
    df["Actual_Status"],
    df["Predicted_Status"]
))

# 4. Analyze numerical features
numerical_cols = [
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History"
]

print("\nNumerical Feature Summary:")

print(df[numerical_cols].describe().round(2))

# 5. Analyze categorical features
categorical_cols = [
    "Education",
    "Property_Area",
    "Self_Employed",
    "Married"
]

for column in categorical_cols:

    print("\nDistribution of", column)

    print(df[column].value_counts(dropna=False))

# 6. Save analysis report
Path("reports").mkdir(exist_ok=True)

with open("reports/error_analysis.txt", "w") as file:

    file.write("ERROR PATTERN ANALYSIS\n\n")

    file.write("Total incorrect predictions: ")
    file.write(str(len(df)))

    file.write("\n\nActual vs Predicted:\n")
    file.write(
        pd.crosstab(
            df["Actual_Status"],
            df["Predicted_Status"]
        ).to_string()
    )

    file.write("\n\nNumerical Feature Summary:\n")
    file.write(
        df[numerical_cols].describe().round(2).to_string()
    )

print("\nAnalysis saved to reports/error_analysis.txt")
