
import pandas as pd
from pathlib import Path

df = pd.read_csv("data/train_u6lujuX_CVtuZ9i.csv")

print("=" * 50)
print("CREDITWISE - REAL DATASET AUDIT")
print("=" * 50)

print("\n1. Dataset Shape:")
print(df.shape)

print("\n2. Column Names:")
print(df.columns.tolist())

print("\n3. First 5 Rows:")
print(df.head())

print("\n4. Missing Values:")
print(df.isnull().sum())

print("\n5. Duplicate Records:")
print(df.duplicated().sum())

print("\n6. Numerical Summary:")
print(df.describe())

print("\n7. Categorical Values:")
for column in df.select_dtypes(include="object").columns:
    print(f"\n{column}:")
    print(df[column].value_counts(dropna=False))

print("\n8. Target Distribution:")
print(df["Loan_Status"].value_counts(dropna=False))

Path("reports").mkdir(exist_ok=True)

with open("reports/real_dataset_audit.txt", "w") as f:
    f.write(f"Dataset Shape: {df.shape}\n")
    f.write("\nMissing Values:\n")
    f.write(df.isnull().sum().to_string())
    f.write("\n\nDuplicates:\n")
    f.write(str(df.duplicated().sum()))
    f.write("\n\nTarget Distribution:\n")
    f.write(df["Loan_Status"].value_counts().to_string())

print("\nAUDIT COMPLETED SUCCESSFULLY!")
