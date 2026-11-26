"""CIE 2 - Activity 1: Multiple Linear Regression
Public dataset: Scikit-learn Diabetes dataset
Run in Google Colab or Jupyter Notebook.
"""

# 1. Import libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 2. Load dataset
dataset = load_diabetes(as_frame=True)
df = dataset.frame
print("Dataset shape:", df.shape)
print("\nFirst five rows:\n", df.head())

# 3. Select features and target
features = ["bmi", "bp", "s5", "s6"]
X = df[features]
y = df["target"]

# 4. Inspect/preprocess data
print("\nMissing values in selected features:\n", X.isna().sum())
print("\nDuplicate rows:", df.duplicated().sum())
# Mean imputation is included in the pipeline; this dataset normally has no missing values.

# 5. Train-test split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)
print("\nTraining set:", X_train.shape)
print("Testing set:", X_test.shape)

# 6. Create and fit Multiple Linear Regression model
model = Pipeline([
    ("imputer", SimpleImputer(strategy="mean")),
    ("regression", LinearRegression())
])
model.fit(X_train, y_train)

# 7. Predict on test set
y_pred = model.predict(X_test)

# 8. Evaluate model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n========== MODEL EVALUATION ==========")
print(f"MAE  : {mae:.3f}")
print(f"MSE  : {mse:.3f}")
print(f"RMSE : {rmse:.3f}")
print(f"R-squared: {r2:.3f}")

# 9. Regression equation coefficients
reg = model.named_steps["regression"]
print("\nIntercept:", round(reg.intercept_, 4))
print("Coefficients:")
for feature, coefficient in zip(features, reg.coef_):
    print(f"  {feature}: {coefficient:.4f}")

# 10. Actual vs predicted results table
results = pd.DataFrame({"Actual": y_test.values, "Predicted": y_pred})
print("\nFirst 10 actual vs predicted values:\n", results.head(10).round(2))

# 11. Visualization: Actual vs predicted
plt.figure(figsize=(7, 5))
plt.scatter(y_test, y_pred, alpha=0.7, edgecolor="black")
minimum = min(y_test.min(), y_pred.min())
maximum = max(y_test.max(), y_pred.max())
plt.plot([minimum, maximum], [minimum, maximum], "r--", label="Ideal prediction")
plt.xlabel("Actual target")
plt.ylabel("Predicted target")
plt.title("Activity 1 - Actual vs Predicted")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# 12. Visualization: Residual plot
residuals = y_test.values - y_pred
plt.figure(figsize=(7, 5))
plt.scatter(y_pred, residuals, alpha=0.7, edgecolor="black")
plt.axhline(0, color="red", linestyle="--")
plt.xlabel("Predicted target")
plt.ylabel("Residual (actual - predicted)")
plt.title("Activity 1 - Residual Plot")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# 13. Visualization: Correlation heatmap
plt.figure(figsize=(7, 5))
sns.heatmap(df[features + ["target"]].corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Activity 1 - Correlation Heatmap")
plt.tight_layout()
plt.show()

# 14. Visualization: Coefficient plot
plt.figure(figsize=(7, 5))
plt.bar(features, reg.coef_)
plt.xlabel("Input feature")
plt.ylabel("Coefficient")
plt.title("Activity 1 - Regression Coefficients")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()

# 15. Conclusion
print("\n========== CONCLUSION ==========")
print("Multiple Linear Regression was trained using four input features.")
print("The model was evaluated on unseen test data using MAE, MSE, RMSE and R-squared.")
print("Visualizations were generated to inspect predictions, residuals and correlations.")
print("Educational dataset only; this is not a clinical prediction tool.")
