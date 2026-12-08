# FILE PURPOSE (hourly model, non-linear model): trains a Random Forest regressor for next-hour demand and
# compares it with a persistence baseline on the 2024 validation year. Training uses 2020-2023.

# Standard library path handling, plus pandas and NumPy.
from pathlib import Path
import pandas as pd
import numpy as np

# RandomForestRegressor: an ensemble of decision trees. Each tree is fitted to a random sample of the data, and the
# forest averages the trees' predictions. Averaging reduces the variance of individual trees. It can model
# non-linear effects and interactions without manual feature engineering.
from sklearn.ensemble import RandomForestRegressor
# Error metrics shared with the linear regression script.
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Section 1: load the training and validation data.
# ============================================================
# 1. Load datasets
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"

train = pd.read_csv(DATA_DIR / "hourly_train.csv")
validation = pd.read_csv(DATA_DIR / "hourly_validation.csv")

# Section 2: feature matrix and target (same definitions as the linear model).
# ============================================================
# 2. Select features and target
# ============================================================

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

target = "Target_Next_Hour"

X_train = train[features]
y_train = train[target]

X_validation = validation[features]
y_validation = validation[target]

# Section 3: create and train the random forest.
# ============================================================
# 3. Train Random Forest
# ============================================================

# Random forest hyperparameters (settings chosen before training, not learned from data):
#   n_estimators=100: build 100 trees and average them. More trees reduce variance, with diminishing returns.
#   max_depth=15: each tree may use at most 15 levels of splits. This limits model complexity and reduces overfitting.
#   min_samples_leaf=2: every leaf must hold at least two training rows, which smooths the predictions.
#   random_state=42: fixes the random seed so that the results can be reproduced.
#   n_jobs=-1: use all available CPU cores to build the trees in parallel.
model = RandomForestRegressor(
    n_estimators=100,
    max_depth=15,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

# Training: each tree is grown on a bootstrap sample (rows drawn with replacement), and at each split only a random
# subset of features is considered. Each split is chosen to minimise the mean squared error of the target
# within the two child nodes.
model.fit(X_train, y_train)

# ============================================================
# 4. Validate model
# ============================================================

# Prediction: each tree predicts a value for each row, and the forest returns the average of these predictions.
predictions = model.predict(X_validation)

# Validation metrics (MAE, RMSE and R2), as defined in the linear regression script.
mae = mean_absolute_error(y_validation, predictions)
rmse = np.sqrt(mean_squared_error(y_validation, predictions))
r2 = r2_score(y_validation, predictions)

# Report the validation results for the random forest.
print("\nRANDOM FOREST — VALIDATION (2024)")
print("=================================")
print(f"MAE:  {mae:.2f} MW")
print(f"RMSE: {rmse:.2f} MW")
print(f"R²:   {r2:.4f}")

# ============================================================
# Section 5: feature importance. For each feature, scikit-learn adds up the impurity reduction (variance reduction)
# it contributes across all splits in all trees, then normalises the totals so that they sum to 1. Higher values mean
# the feature is used more often and more usefully.
# 5. Feature importance
# ============================================================

# Table of features and their importance scores.
importance = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
})

# Rank the features from most to least important.
importance = importance.sort_values(
    "Importance",
    ascending=False
)

# Print the ranking.
print("\nFeature importance:")
print(importance.to_string(index=False))

# Section 6: persistence baseline. The naive forecast assumes that demand in the next hour equals demand in the
# current hour: y_hat(t+1) = y(t). It is the simplest possible forecast and a model must beat it to add value.
# ============================================================
# 6. Persistence baseline
# ============================================================

# Baseline predictions are the current-hour demand (Demand_t) for each validation row.
baseline_predictions = validation["Demand_t"]

# MAE of the naive forecast.
baseline_mae = mean_absolute_error(
    y_validation, baseline_predictions
)

# RMSE of the naive forecast.
baseline_rmse = np.sqrt(
    mean_squared_error(y_validation, baseline_predictions)
)

# R2 of the naive forecast.
baseline_r2 = r2_score(
    y_validation, baseline_predictions
)

# Report the persistence baseline results, for comparison with the random forest above.
print("\nPERSISTENCE BASELINE — VALIDATION (2024)")
print("========================================")
print(f"MAE:  {baseline_mae:.2f} MW")
print(f"RMSE: {baseline_rmse:.2f} MW")
print(f"R²:   {baseline_r2:.4f}")

