# FILE PURPOSE (daily model, baseline 1): trains a linear regression to predict next-day baseload from the daily
# features built in 13_prepare_daily_model.py, and evaluates it on the 2024 validation year.

# Standard library path handling, plus pandas and NumPy.
from pathlib import Path
import pandas as pd
import numpy as np

# scikit-learn: LinearRegression fits the model. The metrics functions score it.
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ============================================================
# Section 1: load the daily training and validation tables.
# 1. Load datasets
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"

train = pd.read_csv(DATA_DIR / "daily_train.csv")
validation = pd.read_csv(DATA_DIR / "daily_validation.csv")

# ============================================================
# Section 2: the feature matrix X (9 columns) and the target y (next-day baseload).
# 2. Select features and target
# ============================================================

features = [
    "Baseload_d",
    "Baseload_d_minus_1",
    "Baseload_d_minus_7",
    "Temperature_Mean_C",
    "Temperature_Min_C",
    "Temperature_Max_C",
    "DayOfWeek",
    "Month",
    "IsWeekend"
]

target = "Target_Next_Day_Baseload"

# X holds the inputs and y the target for training and validation. Each is a table or vector with one row per day.
X_train = train[features]
y_train = train[target]

X_val = validation[features]
y_val = validation[target]

# ============================================================
# Section 3: fit an ordinary least squares model. It finds the weights and intercept that minimise the sum of
# squared errors between predicted and actual baseload.
# 3. Train Linear Regression
# ============================================================

# Create the model.
model = LinearRegression()
# Solve the least squares problem on the training data (2020-2023).
model.fit(X_train, y_train)

# Predict the validation-year baseload: y_hat = X beta + b.
predictions = model.predict(X_val)

# ============================================================
# Section 4: evaluation on the validation year.
# 4. Evaluate
# ============================================================

# MAE: the mean of |actual - predicted| in MW.
mae = mean_absolute_error(y_val, predictions)
# RMSE: the square root of the mean squared error, in MW. It penalises large misses more than MAE.
rmse = np.sqrt(mean_squared_error(y_val, predictions))
# R2 = 1 - SS_residual / SS_total. Values near 1 mean the model explains most of the variance in baseload.
r2 = r2_score(y_val, predictions)

# Mean actual baseload on the validation year.
mean_baseload = y_val.mean()
# NMAE: MAE as a percentage of the mean actual value. It makes the error easy to compare across scales.
nmae = mae / mean_baseload * 100

# Report the results.
print("\nNEXT-DAY BASELOAD — LINEAR REGRESSION")
print("=" * 50)

print(f"Validation observations: {len(validation)}")
print(f"Mean actual baseload: {mean_baseload:.2f} MW")

print(f"\nMAE:  {mae:.2f} MW")
print(f"RMSE: {rmse:.2f} MW")
print(f"R²:   {r2:.4f}")
print(f"NMAE: {nmae:.2f}%")

# ============================================================
# Section 5: the fitted coefficients. Each one gives the change in next-day baseload (MW) for a one-unit change in
# that feature, holding the other features fixed.
# 5. Model coefficients
# ============================================================

print("\nMODEL COEFFICIENTS")
print("-" * 50)

# Pair each feature name with its coefficient.
for feature, coefficient in zip(
    features, model.coef_
):
    print(f"{feature:25s}: {coefficient:.6f}")

# The intercept is the predicted baseload when every feature is zero.
print(f"\nIntercept: {model.intercept_:.2f}")
