# FILE PURPOSE (hourly model, final test): retrains the linear regression and the random forest on 2020-2023,
# then scores all three models (persistence baseline, linear regression and random forest) on the held-out 2025
# test year. It also contains alignment checks that verify the time-shifted features against the raw data.

# Standard library path handling, plus pandas and NumPy.
from pathlib import Path
import pandas as pd
import numpy as np

# Two candidate models and the shared metric functions.
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
# Section 1: load the training set (2020-2023) and the test set (2025). The validation year is not used here.

# ============================================================
# 1. Load datasets
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"

train = pd.read_csv(DATA_DIR / "hourly_train.csv")
test = pd.read_csv(DATA_DIR / "hourly_test.csv")

# Section 2: features and target (same definitions as in 08_hourly_linear_regression.py).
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

X_test = test[features]
y_test = test[target]

# Section 3: fit the linear regression on the training set, then predict on the test set.
# ============================================================
# 3. Train Linear Regression
# ============================================================

linear_model = LinearRegression()
linear_model.fit(X_train, y_train)

linear_predictions = linear_model.predict(X_test)

# Section 4: fit the random forest on the training set, then predict on the test set.
# ============================================================
# 4. Train Random Forest
# ============================================================

forest_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=15,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

forest_model.fit(X_train, y_train)

forest_predictions = forest_model.predict(X_test)

# Section 5: persistence baseline on the test set, using the current hour's demand as the forecast.
# ============================================================
# 5. Persistence baseline
# ============================================================

# to_numpy() extracts the column as a plain array, so the baseline is passed to the metrics as an array.
baseline_predictions = test["Demand_t"].to_numpy()

# ============================================================
# 6. Evaluate all models
# ============================================================
# Helper that computes MAE, RMSE and R2 for one model, prints them and returns them as a dictionary.
# The return value is used for the results table at the end.

def evaluate_model(name, actual, predicted):

    # Compute MAE. Only values in the test set are compared.
    mae = mean_absolute_error(actual, predicted)
    # Compute RMSE as the square root of the mean squared error.
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    # Compute R2.
    r2 = r2_score(actual, predicted)

    # Print a labelled block of results for this model.
    print(f"\n{name}")
    print("-" * 35)
    print(f"MAE:  {mae:.2f} MW")
    print(f"RMSE: {rmse:.2f} MW")
    print(f"R²:   {r2:.4f}")

    # Return the results as a dictionary, one entry per metric.
    return {
        "Model": name,
        "MAE_MW": mae,
        "RMSE_MW": rmse,
        "R2": r2
    }


print("\nFINAL TEST RESULTS — 2025")
print("=" * 45)

# Create an empty list that will collect one result per model.
results = []

# Evaluate the persistence baseline on the 2025 test set.
results.append(
    evaluate_model(
        "Persistence Baseline",
        y_test,
        baseline_predictions
    )
)

# Evaluate the linear regression on the 2025 test set.
results.append(
    evaluate_model(
        "Linear Regression",
        y_test,
        linear_predictions
    )
)

# Evaluate the random forest on the 2025 test set.
results.append(
    evaluate_model(
        "Random Forest",
        y_test,
        forest_predictions
    )
)

# Section 7: save the results.
# ============================================================
# 7. Save results
# ============================================================

# Put the three results rows into a table.
results_df = pd.DataFrame(results)

# Write the table to CSV for the report.
results_df.to_csv(
    DATA_DIR / "hourly_final_test_results.csv",
    index=False
)

# Show the comparison table, rounded to four decimals.
print("\nComparison:")
print(results_df.round(4).to_string(index=False))

print("\nFinal test results saved.")


# Mean actual demand on the test set. It is used to express the MAE as a percentage of typical demand.
mean_demand = y_test.mean()

print(f"\nMean actual demand: {mean_demand:.2f} MW")

# For each model, MAE as a percentage of mean demand: MAE / mean(y) x 100. This is a scale-free error, so the models
# can be compared with a common reference.
for result in results:
    percent_mae = result["MAE_MW"] / mean_demand * 100
    print(f"{result['Model']}: {percent_mae:.2f}%")

# Section 8: alignment checks. These print sample rows so that the time-shifted features can be checked by eye.
print("\nChecking next-hour target alignment")
print("-" * 50)

# Columns to compare: the current demand and the target.
columns = [
    "Demand_t",
    "Target_Next_Hour"
]

# The first ten rows: Target_Next_Hour in row t should equal Demand_t in row t+1.
print(test[columns].head(10).to_string(index=False))

# The same check, computed directly. Next_Row_Demand is the demand in the next row. If the target is correct,
# it equals Target_Next_Hour.
print("\nChecking target against next row's demand:")

# Copy the first ten rows, then add the next-row demand as a new column for comparison.
check = test[columns].head(10).copy()
# shift(-1) takes the demand from the next row, which is the value the target should contain.
check["Next_Row_Demand"] = test["Demand_t"].shift(-1).head(10)

print(check.to_string(index=False))

# Section 8b: check the hourly lag features. Each row should show the demand 1, 24 and 168 hours earlier.
print("\nChecking hourly feature alignment")
print("-" * 60)

# Columns to compare: the current demand, the three lags, the target hour and the target.
columns = [
    "Demand_t",
    "Demand_t_minus_1",
    "Demand_t_minus_24",
    "Demand_t_minus_168",
    "Target_Hour",
    "Target_Next_Hour"
]

print(test[columns].head(10).to_string(index=False))

# Check the midnight transition. When Target_Hour is 1, the predicted hour is the first hour of a new day, so the
# lag and target columns should still be aligned across the day boundary.
print("\nChecking midnight transitions:")
print(
    test.loc[
        test["Target_Hour"] == 1,
        columns
    ].head(10).to_string(index=False)
)

# Section 8c: check every lag value against the original merged data.
print("\nChecking all lag values against original data")
print("-" * 55)

# Reload the full merged dataset, which contains every hour (not just the test set).
original = pd.read_csv(
    DATA_DIR / "ieso_eccc_ottawa_merged.csv",
    low_memory=False
)

# Convert Date to datetime so that the time arithmetic is correct.
original["Date"] = pd.to_datetime(original["Date"])
# Build a full hourly timestamp for every row in the original data, as Date + Hour hours.
original["DateTime"] = (
    original["Date"]
    + pd.to_timedelta(original["Hour"], unit="h")
)

# Copy the test set and add a timestamp column, so each test row can be matched to the original data.
test_check = test.copy()
test_check["DateTime"] = pd.to_datetime(test_check["DateTime_EST"])

# A Series indexed by timestamp, so the demand at any time can be looked up.
original_demand = original.set_index("DateTime")["Ottawa"]

# For each lag (1, 24 and 168 hours):
for lag in [1, 24, 168]:
    # Build the expected lagged demand. For each test timestamp, look up the demand from `lag` hours earlier:
    # original_demand.shift(lag) moves the series down by lag rows (hours), and map() matches each test timestamp to its value.
    expected = test_check["DateTime"].map(
        original_demand.shift(lag)
    )

    # The lag feature that the model actually received.
    actual = test_check[f"Demand_t_minus_{lag}"]

    # Compare the expected and actual values. np.isclose checks equality with a small floating-point tolerance.
    # equal_nan=True counts two NaNs as equal, which is needed for the first rows that have no earlier data.
    matches = np.isclose(
        actual,
        expected,
        equal_nan=True
    )

    # Report how many lag values agree with the original data. A fully correct pipeline gives "N / N correct" for every lag.
    print(
        f"{lag}-hour lag: "
        f"{matches.sum()} / {len(matches)} correct"
    )