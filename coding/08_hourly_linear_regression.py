# FILE PURPOSE (hourly model, baseline 1): trains and validates an ordinary least squares (OLS) linear regression
# that predicts next-hour Ottawa demand from the features built in 07_prepare_hourly_model.py.
# Training uses 2020-2023 and validation uses 2024.

# Standard library path handling, plus pandas and NumPy for numerical work.
from pathlib import Path
import pandas as pd
# scikit-learn: the machine-learning library. LinearRegression fits the model and the metrics module scores it.
from sklearn.linear_model import LinearRegression
# Error metrics: mean absolute error (MAE), mean squared error (MSE) and R-squared (R2).
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
# NumPy: vectorised arithmetic (used here for the square root that turns MSE into RMSE).
import numpy as np

# Section 1: load the training and validation tables produced by 07_prepare_hourly_model.py.
# ============================================================
# 1. Load datasets
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"

# Load the training rows (2020-2023).
train = pd.read_csv(DATA_DIR / "hourly_train.csv")
# Load the validation rows (2024). The validation set is used only for scoring, never for fitting.
validation = pd.read_csv(DATA_DIR / "hourly_validation.csv")

# Section 2: choose the inputs (X) and the target (y).
# ============================================================
# 2. Select features and target
# ============================================================

# Feature matrix X: nine columns of recent demand, temperature and calendar information.
features = [
    "Demand_t",
    "Demand_t_minus_1",
    "Demand_t_minus_24",
    "Demand_t_minus_168",
    "Temperature_C",
    "Target_Hour",
    "DayOfWeek",
    "Month",
    "IsWeekend"
]

# Target y: next-hour demand (MW). The model learns the mapping X -> y.
target = "Target_Next_Hour"

# X_train is a table of shape (n_train, 9). y_train is a vector of length n_train.
X_train = train[features]
y_train = train[target]

# Validation inputs and targets, built the same way.
X_validation = validation[features]
y_validation = validation[target]

# Section 3: fit the model.
# ============================================================
# 3. Train Linear Regression
# ============================================================

# Create an unfitted linear regression model.
model = LinearRegression()
# fit() solves the ordinary least squares problem: find the weights beta and intercept b that minimise
# the sum of squared errors, sum_i (y_i - (x_i . beta + b))^2. The solution is beta = (X^T X)^-1 X^T y
# (computed numerically with a stable method, not by explicit inversion).
model.fit(X_train, y_train)

# ============================================================
# Section 4: evaluate the model on unseen (validation) data.
# 4. Validate model
# ============================================================

# Prediction for each validation hour: y_hat = X beta + b.
predictions = model.predict(X_validation)

# MAE = (1/n) sum |y_i - y_hat_i|. Average absolute error in MW, which is easy to interpret.
mae = mean_absolute_error(y_validation, predictions)
# RMSE = sqrt((1/n) sum (y_i - y_hat_i)^2). Like MAE, but squared errors penalise large misses more heavily.
rmse = np.sqrt(mean_squared_error(y_validation, predictions))
# R2 = 1 - SS_res / SS_tot, where SS_res is the residual sum of squares and SS_tot is the variance of y
# around its mean. R2 = 1 is perfect; R2 = 0 means no better than always predicting the mean.
r2 = r2_score(y_validation, predictions)

# Report the metrics. The format {mae:.2f} rounds to two decimals; {r2:.4f} to four.
print("\nLINEAR REGRESSION — VALIDATION (2024)")
print("====================================")
print(f"MAE:  {mae:.2f} MW")
print(f"RMSE: {rmse:.2f} MW")
print(f"R²:   {r2:.4f}")

# Section 5: inspect the learned coefficients. For a linear model each coefficient is the change in predicted
# demand (MW) for a one-unit increase in that feature, holding the other features fixed.
# ============================================================
# 5. Inspect coefficients
# ============================================================

# Table pairing each feature name with its fitted coefficient (model.coef_ is an array in the same order).
coefficients = pd.DataFrame({
    "Feature": features,
    "Coefficient": model.coef_
})

# Print the coefficients.
print("\nModel coefficients:")
print(coefficients.to_string(index=False))

# Intercept: the predicted demand when all features are zero.
print(f"\nIntercept: {model.intercept_:.2f}")
