# FILE PURPOSE (population experiment, hourly): tests whether adding the annual Ottawa population as a feature
# improves the 2024 hourly validation of the linear regression and the random forest. Each model is run twice,
# without and with Population.

# Standard library path handling, plus pandas and NumPy.
from pathlib import Path
import pandas as pd
import numpy as np

# The two candidate model families and the metric functions.
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"

# Load the hourly training set (2020-2023) and the validation set (2024), both with the Population column.
train = pd.read_csv(DATA_DIR / "hourly_train_population.csv")
validation = pd.read_csv(DATA_DIR / "hourly_validation_population.csv")

# The base feature set, without population. The same nine features as in the earlier hourly models.
base_features = [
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

# Target: next-hour demand.
target = "Target_Next_Hour"

# Helper: fit the model on the training data with the given features, predict on the validation data and
# return the metrics as a dictionary. Using one helper for every model keeps the comparison consistent.
def evaluate(name, model, features):
    # Fit on 2020-2023 only.
    model.fit(train[features], train[target])
    # Predict the 2024 validation hours.
    predicted = model.predict(validation[features])
    actual = validation[target]

    # MAE, RMSE, R2 and NMAE, as defined in the earlier scripts.
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2 = r2_score(actual, predicted)
    nmae = mae / actual.mean() * 100

    # Return the metrics for this model and feature set.
    return {
        "Model": name,
        "MAE_MW": mae,
        "RMSE_MW": rmse,
        "R2": r2,
        "NMAE_Percent": nmae
    }

# Collect the results for all four combinations.
results = []

# Two passes: without population, then with population.
for use_population in [False, True]:

    # Copy the base feature list, so that adding Population does not change the base list for the next pass.
    features = base_features.copy()

    # In the second pass, add Population to the feature list.
    if use_population:
        features.append("Population")

    # Human-readable label for the results table.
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
            # Random forest on the same feature set, with the same hyperparameters as before.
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

# Put all results into one table.
results_df = pd.DataFrame(results)

# Print the comparison.
print("\n2024 HOURLY VALIDATION — POPULATION COMPARISON")
print("=" * 65)
print(results_df.round(4).to_string(index=False))

# Save the comparison for the report.
results_df.to_csv(
    DATA_DIR / "hourly_population_comparison.csv",
    index=False
)

# Note on the interpretation: Population is constant within each year and takes only four distinct values in the
# training years. A linear model can only extrapolate from them, and a random forest cannot predict values outside
# the range it saw, so 2024 is treated as the 2023 level by the forest.
print("\nResults saved successfully.")
