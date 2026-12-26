
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Load feature coefficients
df = pd.read_csv("reports/feature_coefficients.csv")

# 2. Select top 15 features
top_features = df.head(15).copy()

# 3. Sort for visualization
top_features = top_features.sort_values(
    by="Absolute_Impact",
    ascending=True
)

# 4. Create chart
plt.figure(figsize=(12, 8))

plt.barh(
    top_features["Feature"],
    top_features["Coefficient"]
)

plt.axvline(x=0, linestyle="--")

plt.xlabel("Logistic Regression Coefficient")
plt.ylabel("Features")

plt.title("CreditWise - Top 15 Feature Coefficients")

plt.tight_layout()

# 5. Save chart
Path("reports").mkdir(exist_ok=True)

plt.savefig(
    "reports/feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

# 6. Display chart
plt.show()

print("Feature visualization saved successfully!")
print("Location: reports/feature_importance.png")
