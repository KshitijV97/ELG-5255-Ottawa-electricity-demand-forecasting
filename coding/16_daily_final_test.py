# FILE PURPOSE (daily model, final test): retrains the linear regression and the random forest on 2020-2023 and scores
# them on the 2025 test year, together with the persistence baseline. Stores the results table.

# Standard library path handling, plus pandas and NumPy.
from pathlib import Path
import pandas as pd
import numpy as np

# The two candidate models and the metric functions.
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"

# Load the training set (2020-2023) and the held-out test set (2025). The validation year is not used here.
train = pd.read_csv(DATA_DIR / "daily_train.csv")
test = pd.read_csv(DATA_DIR / "daily_test.csv")

# Feature list, the same as in the earlier daily scripts.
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

X_test = test[features]
y_test = test[target]

# Fit both models on the training set only.
# Train models
# Ordinary least squares linear regression.
linear_model = LinearRegression()
linear_model.fit(X_train, y_train)

# Random forest with the same hyperparameters as in 15_daily_random_forest.py.
forest_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=15,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)
forest_model.fit(X_train, y_train)

# Collect the test-set predictions of all three methods in one dictionary:
#   Persistence:       today's baseload used as tomorrow's forecast
#   Linear Regression: fitted linear model
#   Random Forest:     averaged tree predictions
predictions = {
    "Persistence": test["Baseload_d"].to_numpy(),
    "Linear Regression": linear_model.predict(X_test),
    "Random Forest": forest_model.predict(X_test)
}

# Section 4: evaluate each method on the test set.
# Evaluate
# Empty list that collects one dictionary of metrics per method.
results = []

# Report the test-set header, the sample size and the mean actual baseload.
print("\nFINAL NEXT-DAY BASELOAD TEST — 2025")
print("=" * 55)
print(f"Test observations: {len(test)}")
print(f"Mean actual baseload: {y_test.mean():.2f} MW")

# Loop over the methods. For each method, compute the metrics on the same test targets, so the comparison is fair.
for name, predicted in predictions.items():
    # MAE of this method on the test set.
    mae = mean_absolute_error(y_test, predicted)
    # RMSE of this method on the test set.
    rmse = np.sqrt(mean_squared_error(y_test, predicted))
    # R2 of this method on the test set.
    r2 = r2_score(y_test, predicted)
    # NMAE: MAE as a percentage of the mean actual baseload.
    nmae = mae / y_test.mean() * 100

    # Store the metrics for this method as one row.
    results.append({
        "Model": name,
        "MAE_MW": mae,
        "RMSE_MW": rmse,
        "R2": r2,
        "NMAE_Percent": nmae
    })

    print(f"\n{name}")
    print(f"MAE:  {mae:.2f} MW")
    print(f"RMSE: {rmse:.2f} MW")
    print(f"R²:   {r2:.4f}")
    print(f"NMAE: {nmae:.2f}%")

# Convert the list of rows to a table.
results_df = pd.DataFrame(results)

# Save the results table for the report.
results_df.to_csv(
    DATA_DIR / "daily_final_test_results.csv",
    index=False
)

# Print the rounded comparison table.
print("\nComparison:")
print(results_df.round(4).to_string(index=False))

print("\nResults saved successfully.")
