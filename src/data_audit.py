
import pandas as pd
from pathlib import Path

# Step 1: Load dataset
file_path = Path("data/loan_approval.csv")

df = pd.read_csv(file_path)

# Step 2: Create report folder
Path("reports").mkdir(exist_ok=True)

print("=" * 50)
print("CREDITWISE - DATASET QUALITY AUDIT")
print("=" * 50)

# Step 3: Dataset dimensions
print("\n1. DATASET SHAPE")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

# Step 4: Column information
print("\n2. COLUMN INFORMATION")
print(df.info())

# Step 5: Missing values
print("\n3. MISSING VALUES")
print(df.isnull().sum())

# Step 6: Duplicate records
print("\n4. DUPLICATE RECORDS")
print("Duplicates:", df.duplicated().sum())

# Step 7: Statistical summary
print("\n5. NUMERICAL SUMMARY")
print(df.describe())

# Step 8: Categorical values
print("\n6. CATEGORICAL VALUES")

for column in df.select_dtypes(
    include=["object", "category"]
).columns:

    print(f"\n{column}:")
    print(df[column].value_counts(dropna=False))

# Step 9: Target distribution
target = "Loan_Approved"

if target in df.columns:

    print("\n7. TARGET DISTRIBUTION")

    print(df[target].value_counts(dropna=False))

    print("\nTarget percentages:")

    print(
        df[target].value_counts(
            normalize=True,
            dropna=False
        ) * 100
    )

# Step 10: Save audit report
with open("reports/data_audit.txt", "w", encoding="utf-8") as file:

    file.write("CREDITWISE DATASET AUDIT\n")
    file.write("=" * 40 + "\n\n")

    file.write(f"Dataset shape: {df.shape}\n\n")

    file.write("Missing values:\n")
    file.write(df.isnull().sum().to_string())

    file.write("\n\nDuplicate records:\n")
    file.write(str(df.duplicated().sum()))

    file.write("\n\nStatistical summary:\n")
    file.write(df.describe().to_string())

    file.write("\n\nCategorical information:\n")

    for column in df.select_dtypes(
        include=["object", "category"]
    ).columns:

        file.write(f"\n{column}:\n")
        file.write(
            df[column].value_counts(dropna=False).to_string()
        )

print("\n" + "=" * 50)
print("AUDIT COMPLETED SUCCESSFULLY!")
print("Report saved at: reports/data_audit.txt")
print("=" * 50)
