import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("data/loan_approval.csv")

# Display first 5 rows
print(df.head())

# Check dataset shape
print("Dataset Shape:", df.shape)

# Check column information
print(df.info())
# Identify numerical columns
numerical_cols = df.select_dtypes(include=np.number).columns

# Identify categorical columns
categorical_cols = df.select_dtypes(include="object").columns

print("Numerical Columns:", numerical_cols.tolist())

print("Categorical Columns:", categorical_cols.tolist())
# Check missing values
print("Missing Values:")
print(df.isnull().sum())
# Check duplicate records
print("Duplicate Rows:", df.duplicated().sum())

# Check unique values in categorical columns
for col in categorical_cols:
    print(f"\n{col}:")
    print(df[col].unique())

# Check target distribution
print("\nLoan Approval Distribution:")
print(df["Loan_Approved"].value_counts())
# Step 5: Encoding categorical variables

# Encode target variable
df["Loan_Approved"] = df["Loan_Approved"].map({
    "Yes": 1,
    "No": 0
})

# Encode input categorical columns
df = pd.get_dummies(
    df,
    columns=["Employment", "Education"],
    drop_first=True,
    dtype=int
)

# Display encoded dataset
print("\nEncoded Dataset:")
print(df.head())

print("\nFinal Columns:")
print(df.columns.tolist())
# Step 6: Separate X and y

# Input features
X = df.drop("Loan_Approved", axis=1)

# Target variable
y = df["Loan_Approved"]

# Display shapes
print("\nX Shape:", X.shape)
print("y Shape:", y.shape)

# Display first 5 rows
print("\nInput Features:")
print(X.head())

print("\nTarget Variable:")
print(y.head())
# Step 7: Train-Test Split

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Check shapes
print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

print("\nTraining Target Shape:", y_train.shape)
print("Testing Target Shape:", y_test.shape)
# Step 8: Feature Scaling

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

# Convert numerical columns into float
X_train[numerical_cols] = X_train[numerical_cols].astype(float)
X_test[numerical_cols] = X_test[numerical_cols].astype(float)

# Fit and transform training data
X_train[numerical_cols] = scaler.fit_transform(
    X_train[numerical_cols]
)

# Transform testing data
X_test[numerical_cols] = scaler.transform(
    X_test[numerical_cols]
)

print("\nFeature Scaling Completed!")
print(X_train.head())
# Step 9: Logistic Regression

from sklearn.linear_model import LogisticRegression

# Create model
lr = LogisticRegression()

# Train model
lr.fit(X_train, y_train)

print("\nLogistic Regression Model Trained Successfully!")

# Make predictions
y_pred = lr.predict(X_test)

print("\nActual Values:")
print(y_test.values)

print("\nPredicted Values:")
print(y_pred)
# Step 10: Model Evaluation

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
# Step 11: KNN Model

from sklearn.neighbors import KNeighborsClassifier

# Create KNN model
knn = KNeighborsClassifier(n_neighbors=3)

# Train model
knn.fit(X_train, y_train)

print("\nKNN Model Trained Successfully!")

# Make predictions
y_pred_knn = knn.predict(X_test)

print("\nActual Values:")
print(y_test.values)

print("\nKNN Predictions:")
print(y_pred_knn)
# Step 12: KNN Model Evaluation

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Calculate KNN accuracy
accuracy_knn = accuracy_score(y_test, y_pred_knn)

print("\nKNN Accuracy:", accuracy_knn)

# Confusion Matrix
cm_knn = confusion_matrix(y_test, y_pred_knn)

print("\nKNN Confusion Matrix:")
print(cm_knn)

# Classification Report
print("\nKNN Classification Report:")
print(classification_report(y_test, y_pred_knn, zero_division=0))
# Step 13: Naive Bayes Model

from sklearn.naive_bayes import GaussianNB

# Create model
nb = GaussianNB()

# Train model
nb.fit(X_train, y_train)

print("\nNaive Bayes Model Trained Successfully!")

# Make predictions
y_pred_nb = nb.predict(X_test)

print("\nActual Values:")
print(y_test.values)

print("\nNaive Bayes Predictions:")
print(y_pred_nb)
# Step 14: Naive Bayes Model Evaluation

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Calculate accuracy
accuracy_nb = accuracy_score(y_test, y_pred_nb)

print("\nNaive Bayes Accuracy:", accuracy_nb)

# Confusion Matrix
cm_nb = confusion_matrix(y_test, y_pred_nb)

print("\nNaive Bayes Confusion Matrix:")
print(cm_nb)

# Classification Report
print("\nNaive Bayes Classification Report:")
print(classification_report(y_test, y_pred_nb, zero_division=0))
# Step 15: Model Comparison

import pandas as pd

# Store model accuracy
results = {
    "Model": [
        "Logistic Regression",
        "KNN",
        "Naive Bayes"
    ],
    "Accuracy": [
        accuracy,
        accuracy_knn,
        accuracy_nb
    ]
}

# Create comparison DataFrame
comparison_df = pd.DataFrame(results)

# Display comparison
print("\nModel Comparison:")
print(comparison_df)

# Find best model
best_model = comparison_df.loc[
    comparison_df["Accuracy"].idxmax()
]

print("\nBest Model:")
print(best_model)
# Step 16: Save trained models

import joblib

model_artifacts = {
    "Logistic Regression": lr,
    "KNN": knn,
    "Naive Bayes": nb,
    "scaler": scaler,
    "feature_columns": X.columns.tolist(),
    "numerical_columns": numerical_cols.tolist()
}

joblib.dump(model_artifacts, "creditwise_models.pkl")

print("Models saved successfully!")

