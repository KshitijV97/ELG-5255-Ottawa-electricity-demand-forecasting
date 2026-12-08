# FILE PURPOSE (model comparison, stage 1): one table that compares every model on both forecasting tasks, in
# two periods (2024 validation and 2025 test), with and without the Population feature. This script produces
# the 24 comparisons (2 tasks x 2 population options x 2 periods x 3 predictors).

# Standard library path handling, plus pandas and NumPy.
from pathlib import Path
import pandas as pd
import numpy as np

# The two learned models and the metric functions.
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ============================================================
# Section 1: task definitions. Each task has its own feature list, target column and baseline column.
# 1. Configuration
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"

# A dictionary of the two tasks, each with: features (inputs), target (value to predict) and baseline (the column
# that the persistence forecast copies: Demand_t for the hourly task, Baseload_d for the daily task).
TASKS = {
    "Hourly": {
        "features": [
            "Demand_t",
            "Demand_t_minus_1",
            "Demand_t_minus_24",
            "Demand_t_minus_168",
            "Temperature_C",
            "Target_Hour",
            "DayOfWeek",
            "Month",
            "IsWeekend"
        ],
        # Target for the hourly task: next-hour demand (MW).
        "target": "Target_Next_Hour",
        "baseline": "Demand_t"
    },

    "Daily": {
        "features": [
            "Baseload_d",
            "Baseload_d_minus_1",
            "Baseload_d_minus_7",
            "Temperature_Mean_C",
            "Temperature_Min_C",
            "Temperature_Max_C",
            "DayOfWeek",
            "Month",
            "IsWeekend"
        ],
        # Target for the daily task: next-day baseload (MW).
        "target": "Target_Next_Day_Baseload",
        "baseline": "Baseload_d"
    }
}

# ============================================================
# Section 2: the metric calculator, used for every model, so that all results are computed the same way.
# 2. Evaluation metrics
# ============================================================

# Compute MAE, RMSE, R2 and NMAE for one set of predictions.
def calculate_metrics(actual, predicted):

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )
    r2 = r2_score(actual, predicted)

    # NMAE: the MAE as a percentage of the mean actual value. Dividing by the mean makes the error comparable across
    # tasks whose values have different magnitudes (hourly demand in MW and daily baseload in MW).
    nmae = mae / np.mean(actual) * 100

    return {
        "MAE_MW": mae,
        "RMSE_MW": rmse,
        "R2": r2,
        "NMAE_Percent": nmae
    }

# ============================================================
# Section 3: train and evaluate every combination.
# 3. Evaluate models
# ============================================================

# Collect one row per (task, population option, period, model).
all_results = []

# Loop over the hourly and daily tasks.
for task_name, config in TASKS.items():

    # The file-name prefix: "hourly" or "daily".
    prefix = task_name.lower()

    # Load the train, validation and test splits that include the Population column.
    train = pd.read_csv(
        DATA_DIR / f"{prefix}_train_population.csv"
    )

    validation = pd.read_csv(
        DATA_DIR / f"{prefix}_validation_population.csv"
    )

    test = pd.read_csv(
        DATA_DIR / f"{prefix}_test_population.csv"
    )

    # Target column for this task.
    target = config["target"]

    # Two runs of the same models: without and with Population.
    for population_option in ["Without", "With"]:

        # Copy the base feature list, so the base list is not changed.
        features = config["features"].copy()

        # Add Population to the features only in the "With" run.
        if population_option == "With":
            features.append("Population")

        # Both models are fitted on the training years only. The validation and test years are never used for fitting.
        # Train models only on 2020-2023
        # Create the two models, with the same hyperparameters as the earlier scripts.
        models = {
            "Linear Regression": LinearRegression(),

            "Random Forest": RandomForestRegressor(
                n_estimators=100,
                max_depth=15,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            )
        }

        # Fit each model on the training data.
        for model in models.values():
            model.fit(train[features], train[target])

        # Each fitted model is scored on the validation year (2024) and the test year (2025).
        # Evaluate both 2024 and 2025
        # Loop over the two evaluation periods.
        for period_name, dataset in [
            ("2024 Validation", validation),
            ("2025 Test", test)
        ]:

            # Actual values for this period.
            actual = dataset[target]

            # Predictions of the three methods for this period: the persistence baseline (copy of the baseline column),
            # the linear regression and the random forest.
            predictions = {
                "Persistence Baseline":
                    dataset[config["baseline"]],

                "Linear Regression":
                    models["Linear Regression"].predict(
                        dataset[features]
                    ),

                "Random Forest":
                    models["Random Forest"].predict(
                        dataset[features]
                    )
            }

            # Compute the metrics for each method.
            for model_name, predicted in predictions.items():

                # Metrics for this method on this period.
                metrics = calculate_metrics(
                    actual,
                    predicted
                )

                # Store the result row, with the task, period, population option, model name and number of observations.
                # The ** unpacks the metric dictionary into the same row.
                all_results.append({
                    "Task": task_name,
                    "Period": period_name,
                    "Population": population_option,
                    "Model": model_name,
                    "Observations": len(dataset),
                    **metrics
                })

# ============================================================
# Section 4: print the results grouped by task and period.
# 4. Display results
# ============================================================

# Convert all results to one table.
results_df = pd.DataFrame(all_results)

# Print one block per task and period.
for task_name in TASKS:

    for period in ["2024 Validation", "2025 Test"]:

        print("\n" + "=" * 90)
        print(f"{task_name.upper()} — {period.upper()}")
        print("=" * 90)

        # Filter the rows for this task and period (boolean masks combined with & for AND).
        subset = results_df[
            (results_df["Task"] == task_name) &
            (results_df["Period"] == period)
        ]

        print(
            subset[
                [
                    "Population",
                    "Model",
                    "Observations",
                    "MAE_MW",
                    "RMSE_MW",
                    "R2",
                    "NMAE_Percent"
                ]
            ].round(4).to_string(index=False)
        )

# ============================================================
# Section 5: save the complete table.
# 5. Save all results
# ============================================================

output_file = DATA_DIR / "complete_model_comparison.csv"

# Write the results to CSV.
results_df.to_csv(output_file, index=False)

print("\n" + "=" * 90)
print("All 24 comparisons completed successfully.")
print(f"Results saved to: {output_file}")
