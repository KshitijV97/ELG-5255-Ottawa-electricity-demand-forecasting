# FILE PURPOSE (daily model, non-linear model): trains a random forest to predict next-day baseload, reports its
# feature importance, and compares it with a persistence baseline (tomorrow's baseload = today's baseload).

# Standard library path handling, plus pandas and NumPy.
from pathlib import Path
import pandas as pd
import numpy as np

# RandomForestRegressor: an ensemble of regression trees. Each tree is trained on a bootstrap sample of the rows,
# and the forest averages the predictions. It captures non-linear effects, such as the temperature response.
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ============================================================
# 1. Load datasets
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"

train = pd.read_csv(DATA_DIR / "daily_train.csv")
validation = pd.read_csv(DATA_DIR / "daily_validation.csv")

# ============================================================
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

X_train = train[features]
y_train = train[target]

X_val = validation[features]
y_val = validation[target]

# ============================================================
# Section 3: create and fit the random forest.
# 3. Train Random Forest
# ============================================================

# Hyperparameters (chosen before training):
#   n_estimators=100: 100 trees, averaged.
#   max_depth=15: limits how deep each tree can grow, to control overfitting.
#   min_samples_leaf=2: each leaf must hold at least two training days, which smooths the predictions.
#   random_state=42: fixes the random seed, so the result can be reproduced.
#   n_jobs=-1: build the trees on all CPU cores.
model = RandomForestRegressor(
    n_estimators=100,
    max_depth=15,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

# Each tree chooses splits that reduce the variance of the target within each node, using a random subset of
# features at each split.
model.fit(X_train, y_train)

# Prediction: the average of the 100 trees' predictions for each validation day.
predictions = model.predict(X_val)

# ============================================================
# Section 4: same metrics as the linear regression (MAE, RMSE, R2 and NMAE).
# 4. Evaluate Random Forest
# ============================================================

mae = mean_absolute_error(y_val, predictions)
rmse = np.sqrt(mean_squared_error(y_val, predictions))
r2 = r2_score(y_val, predictions)

# NMAE: MAE as a percentage of the mean actual baseload.
nmae = mae / y_val.mean() * 100

# Report the random forest results.
print("\nNEXT-DAY BASELOAD — RANDOM FOREST")
print("=" * 50)

print(f"Validation observations: {len(validation)}")
print(f"\nMAE:  {mae:.2f} MW")
print(f"RMSE: {rmse:.2f} MW")
print(f"R²:   {r2:.4f}")
print(f"NMAE: {nmae:.2f}%")

# ============================================================
# Section 5: impurity-based feature importance. Each feature's score is the total variance reduction it
# contributes across all splits, normalised to sum to 1.
# 5. Feature importance
# ============================================================

# Table of features and their importance scores, sorted from most to least important.
importance = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
}).sort_values("Importance", ascending=False)

print("\nFEATURE IMPORTANCE")
print("-" * 50)
print(importance.to_string(index=False))

# ============================================================
# Section 6: persistence baseline. It predicts tomorrow's baseload as today's baseload (Baseload_d), a simple
# benchmark that the models must beat.
# 6. Persistence baseline
# ============================================================

# The baseline's predictions for the validation days.
baseline_predictions = validation["Baseload_d"]

# MAE of the persistence baseline.
baseline_mae = mean_absolute_error(
    y_val, baseline_predictions
)

# RMSE of the persistence baseline.
baseline_rmse = np.sqrt(
    mean_squared_error(y_val, baseline_predictions)
)

# R2 of the persistence baseline.
baseline_r2 = r2_score(
    y_val, baseline_predictions
)

# NMAE of the persistence baseline, for comparison with the models.
baseline_nmae = baseline_mae / y_val.mean() * 100

print("\nPERSISTENCE BASELINE")
print("=" * 50)

print(f"MAE:  {baseline_mae:.2f} MW")
print(f"RMSE: {baseline_rmse:.2f} MW")
print(f"R²:   {baseline_r2:.4f}")
print(f"NMAE: {baseline_nmae:.2f}%")
