# FILE PURPOSE (population experiment, daily): the same population test as 18_hourly_population_comparison.py, but
# for the next-day baseload task. Compares the linear regression and random forest with and without Population on
# the 2024 validation year.

# Standard library path handling, plus pandas and NumPy.
from pathlib import Path
import pandas as pd
import numpy as np

# Candidate models and the metric functions.
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"

# Load the daily training set (2020-2023) and the validation set (2024), both with Population.
train = pd.read_csv(DATA_DIR / "daily_train_population.csv")
validation = pd.read_csv(DATA_DIR / "daily_validation_population.csv")

# The base daily feature set, without population.
base_features = [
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

# Target: next-day baseload (MW).
target = "Target_Next_Day_Baseload"

# Helper: fit on the training data, predict on the validation data and return the metrics.
def evaluate(name, model, features):
    # Fit on 2020-2023 only.
    model.fit(train[features], train[target])
    # Predict the 2024 validation days.
    predicted = model.predict(validation[features])
    actual = validation[target]

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2 = r2_score(actual, predicted)
    # NMAE: MAE as a percentage of the mean actual baseload.
    nmae = mae / actual.mean() * 100

    return {
        "Model": name,
        "MAE_MW": mae,
        "RMSE_MW": rmse,
        "R2": r2,
        "NMAE_Percent": nmae
    }

# Empty list for the four result rows.
results = []

# Pass 1 without Population, pass 2 with Population.
for use_population in [False, True]:

    # Copy the base feature list, so the base list is not changed.
    features = base_features.copy()

    # Add Population to the feature list for pass 2.
    if use_population:
        features.append("Population")

    # Human-readable label for the table.
    label = "With Population" if use_population else "Without Population"

    # Linear regression on this feature set.
    results.append(
        evaluate(
            f"Linear Regression — {label}",
            LinearRegression(),
            features
        )
    )

    results.append(
        evaluate(
            f"Random Forest — {label}",
            # Random forest on the same feature set.
            RandomForestRegressor(
                n_estimators=100,
                max_depth=15,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            ),
            features
        )
    )

# Combine the results into one table.
results_df = pd.DataFrame(results)

# Print the comparison table.
print("\n2024 DAILY BASELOAD — POPULATION COMPARISON")
print("=" * 65)
print(results_df.round(4).to_string(index=False))

# Save the table.
results_df.to_csv(
    DATA_DIR / "daily_population_comparison.csv",
    index=False
)

# As in the hourly script, Population has only a few distinct values in training, so its effect is limited to
# what the linear model can extrapolate and what the forest has seen.
print("\nResults saved successfully.")
