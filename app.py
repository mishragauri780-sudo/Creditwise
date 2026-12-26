# Step 1: Import Libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Step 2: Load Dataset

df = pd.read_csv("data/loan_approval.csv")

# Step 3: Display Dataset

print("First 5 Rows:")
print(df.head())

# Step 4: Dataset Information

print("\nDataset Information:")
print(df.info())

# Step 5: Statistical Summary

print("\nStatistical Summary:")
print(df.describe())

# Step 6: Check Missing Values

print("\nMissing Values:")
print(df.isnull().sum())

# Step 7: Check Duplicate Values

print("\nDuplicate Rows:")
print(df.duplicated().sum())

# Step 8: Target Variable Distribution

print("\nLoan Approval Distribution:")
print(df["Loan_Approved"].value_counts())

# Step 9: Visualize Loan Approval

sns.countplot(data=df, x="Loan_Approved")
plt.title("Loan Approval Distribution")
plt.show()
# Step 13: Train Test Split

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)
# Step 14: Feature Scaling

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)

print("\nFeature Scaling Completed!")
# Step 15: Logistic Regression

from sklearn.linear_model import LogisticRegression

lr = LogisticRegression()

lr.fit(X_train_scaled, y_train)

y_pred_lr = lr.predict(X_test_scaled)

print("\nLogistic Regression Predictions:")
print(y_pred_lr)

print("\nActual Values:")
print(y_test.values)
# Step 16: Model Evaluation

from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

print("\nAccuracy:")
print(accuracy_score(y_test, y_pred_lr))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_lr))

print("\nClassification Report:")
print(classification_report(y_test, y_pred_lr, zero_division=0))