# FILE PURPOSE (model comparison, stage 2): runs an ablation study. Four configurations are compared for each task:
# Original, Population only, Holidays only and Population + Holidays. Each is evaluated with the linear regression
# and the random forest, on 2024 validation and 2025 test. The "best" table in section 5 is a summary, not a
# selection step (see the note there).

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
# Section 1: the two tasks and the four configurations.
# 1. Configuration
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"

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
        "target": "Target_Next_Day_Baseload",
        "baseline": "Baseload_d"
    }
}

# Each entry is (name, uses Population, uses IsHoliday). The four rows form a 2 x 2 factorial design, so the effect of
# each extra feature can be read off by comparing rows.
CONFIGURATIONS = [
    ("Original", False, False),
    ("Population only", True, False),
    ("Holidays only", False, True),
    ("Population + Holidays", True, True)
]

# ============================================================
# Section 2: the metric calculator (same as in 21_complete_model_comparison.py).
# 2. Evaluation metrics
# ============================================================

# Compute MAE, RMSE, R2 and NMAE for one set of predictions.
def calculate_metrics(actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(actual, predicted)

    # NMAE: MAE as a percentage of the mean actual value.
    nmae = mae / np.mean(actual) * 100

    return {
        "MAE_MW": mae,
        "RMSE_MW": rmse,
        "R2": r2,
        "NMAE_Percent": nmae
    }

# ============================================================
# Section 3: train and score every configuration.
# 3. Train and evaluate models
# ============================================================

# Collect one row per (task, configuration, period, model).
all_results = []

# Loop over the hourly and daily tasks.
for task_name, config in TASKS.items():

    # File-name prefix: "hourly" or "daily".
    prefix = task_name.lower()

    # Load the splits that already include Population and the holiday feature.
    train = pd.read_csv(
        DATA_DIR /
        f"{prefix}_train_population_holidays.csv"
    )

    validation = pd.read_csv(
        DATA_DIR /
        f"{prefix}_validation_population_holidays.csv"
    )

    test = pd.read_csv(
        DATA_DIR /
        f"{prefix}_test_population_holidays.csv"
    )

    # Target column for this task.
    target = config["target"]

    # Loop over the four configurations.
    for configuration, use_population, use_holidays in CONFIGURATIONS:

        # Start from the base features for this task.
        features = config["features"].copy()

        # Add Population if this configuration uses it.
        if use_population:
            features.append("Population")

        # Add IsHoliday if this configuration uses it.
        if use_holidays:
            features.append("IsHoliday")

        # Progress message for the run.
        print(f"\nTraining: {task_name} — {configuration}")

        # Create the two models with the same settings as before.
        # Initialize models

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

        # Fit each model on the training years only.
        # Train exclusively on 2020-2023

        for model in models.values():

            model.fit(
                train[features],
                train[target]
            )

        # Score each model on 2024 (validation) and 2025 (test).
        # Evaluate validation and test datasets

        # Loop over the two evaluation periods.
        for period_name, dataset in [
            ("2024 Validation", validation),
            ("2025 Test", test)
        ]:

            # Actual values for this period.
            actual = dataset[target]

            # Predictions of the persistence baseline, the linear regression and the random forest.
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

            # Compute the metrics for each method on this period.
            for model_name, predicted in predictions.items():

                metrics = calculate_metrics(
                    actual,
                    predicted
                )

                # Store one result row. Population and Holidays record which features were used.
                all_results.append({
                    "Task": task_name,
                    "Period": period_name,
                    "Configuration": configuration,
                    "Population": use_population,
                    "Holidays": use_holidays,
                    "Model": model_name,
                    "Observations": len(dataset),
                    **metrics
                })

# ============================================================
# Section 4: print the results grouped by task and period.
# 4. Display complete results
# ============================================================

# Convert the results to one table.
results_df = pd.DataFrame(all_results)

# One block per task and period.
for task_name in TASKS:

    for period in ["2024 Validation", "2025 Test"]:

        print("\n" + "=" * 100)

        print(
            f"{task_name.upper()} — {period.upper()}"
        )

        print("=" * 100)

        # Filter to the rows for this task and period.
        subset = results_df[
            (results_df["Task"] == task_name) &
            (results_df["Period"] == period)
        ]

        print(
            subset[
                [
                    "Configuration",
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
# Section 5: for each task and period, find the row with the lowest MAE.
# Note: this is a summary of the results that were already computed. Choosing the best configuration on the 2025
# test year would be test-set selection, which inflates the reported performance. Model choice should use the 2024
# validation rows only.
# 5. Display best configurations by MAE
# ============================================================

print("\n" + "=" * 100)
print("BEST CONFIGURATIONS BY MAE")
print("=" * 100)

# Group the rows by task and period, and take the index of the minimum MAE in each group (idxmin).
best_indices = results_df.groupby(
    ["Task", "Period"]
)["MAE_MW"].idxmin()

# Select those rows.
best_results = results_df.loc[best_indices]

print(
    best_results[
        [
            "Task",
            "Period",
            "Configuration",
            "Model",
            "MAE_MW",
            "RMSE_MW",
            "R2",
            "NMAE_Percent"
        ]
    ].round(4).to_string(index=False)
)

# ============================================================
# Section 6: save the complete table.
# 6. Save results
# ============================================================

# Output file name.
output_file = (
    DATA_DIR /
    "complete_model_comparison_holidays.csv"
)

# Write the results to CSV.
results_df.to_csv(output_file, index=False)

print("\n" + "=" * 100)
print(f"All {len(results_df)} comparisons completed successfully.")
print(f"Results saved to: {output_file}")
