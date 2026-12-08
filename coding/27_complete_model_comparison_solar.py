# FILE PURPOSE (model comparison with solar): the full experiment with solar irradiance. It runs eight feature
# configurations, a 2 x 2 x 2 design over Population, Holidays and Solar, for both tasks, with the linear regression
# and the random forest, on the 2024 validation year and the 2025 test year. It then measures how much solar
# features change the error, and reports the random-forest feature importance.

# Standard library path handling.
from pathlib import Path
# Imported for combining options. (The script uses explicit lists, so the import is not needed by the logic.)
from itertools import product

import pandas as pd
# NumPy for the square root and the mean.
import numpy as np

# The two learned models.
from sklearn.linear_model import LinearRegression
# Random forest: an ensemble of regression trees.
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ============================================================
# Section 1: the two tasks and the eight configurations.
# 1. Configuration
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"

# A dictionary with one entry per task. Each has: base features, solar features, target and baseline.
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

        # Hourly solar features: irradiance at the observation hour and at lags 1, 24 and 168 hours.
        "solar_features": [
            "Solar_Radiation_t_minus_1",
            "Solar_Radiation_t_minus_24",
            "Solar_Radiation_t_minus_168"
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

        # Daily solar features: the maximum and total of the observation day's hourly irradiance.
        "solar_features": [
            "Solar_Radiation_Max",
            "Solar_Radiation_Total"
        ],

        "target": "Target_Next_Day_Baseload",

        "baseline": "Baseload_d"
    }
}

# Each entry is (name, uses Population, uses Holidays, uses Solar). The eight rows cover every combination, so each
# feature's effect can be measured with or without the others.
CONFIGURATIONS = [
    ("Original", False, False, False),
    ("Population only", True, False, False),
    ("Holidays only", False, True, False),
    ("Solar only", False, False, True),
    ("Population + Holidays", True, True, False),
    ("Population + Solar", True, False, True),
    ("Holidays + Solar", False, True, True),
    ("All features", True, True, True)
]

# ============================================================
# Section 2: the metric calculator used for every model (same definitions as in the earlier scripts).
# 2. Evaluation metrics
# ============================================================

def calculate_metrics(actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(actual, predicted)

    nmae = mae / np.mean(actual) * 100

    return {
        "MAE_MW": mae,
        "RMSE_MW": rmse,
        "R2": r2,
        "NMAE_Percent": nmae
    }

# ============================================================
# Section 3: fit each model for each configuration and record the predictions, the metrics and the feature importances.
# 3. Train and evaluate
# ============================================================

all_results = []
# Collect the random-forest feature importances for every configuration.
all_importances = []

# Loop over the hourly and daily tasks.
for task_name, config in TASKS.items():

    prefix = task_name.lower()

    # Load the training, validation and test splits that already include all extra features.
    train = pd.read_csv(
        DATA_DIR /
        f"{prefix}_train_population_holidays_solar.csv"
    )

    validation = pd.read_csv(
        DATA_DIR /
        f"{prefix}_validation_population_holidays_solar.csv"
    )

    test = pd.read_csv(
        DATA_DIR /
        f"{prefix}_test_population_holidays_solar.csv"
    )

    target = config["target"]

    # Loop over the eight feature configurations. The tuple unpacking gives the name and the three flags.
    for (
        configuration,
        use_population,
        use_holidays,
        use_solar
    ) in CONFIGURATIONS:

        features = config["features"].copy()

        if use_population:
            features.append("Population")

        if use_holidays:
            features.append("IsHoliday")

        # Add the solar features to the list if this configuration uses them.
        if use_solar:
            features.extend(config["solar_features"])

        print(
            f"\nTraining: {task_name} — "
            f"{configuration}"
        )

        # Print the number of features used in this run.
        print(f"Number of features: {len(features)}")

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

        # Train exclusively on 2020-2023

        for model in models.values():

            model.fit(
                train[features],
                train[target]
            )

        # The random forest reports how much each feature contributes to its splits. These values are saved for each
        # configuration, so that the contribution of solar features can be inspected.
        # Save Random Forest feature importance

        # The fitted random forest.
        rf = models["Random Forest"]

        # Pair each feature name with its importance score.
        for feature, importance in zip(
            features,
            rf.feature_importances_
        ):

            # Store one importance row: task, configuration, feature name and score.
            all_importances.append({
                "Task": task_name,
                "Configuration": configuration,
                "Feature": feature,
                "Importance": importance
            })

        # Score the three methods on the 2024 validation year and the 2025 test year.
        # Evaluate validation and test datasets

        for period_name, dataset in [
            ("2024 Validation", validation),
            ("2025 Test", test)
        ]:

            actual = dataset[target]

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

            for model_name, predicted in predictions.items():

                metrics = calculate_metrics(
                    actual,
                    predicted
                )

                all_results.append({
                    "Task": task_name,
                    "Period": period_name,
                    "Configuration": configuration,
                    "Population": use_population,
                    "Holidays": use_holidays,
                    "Solar": use_solar,
                    "Model": model_name,
                    # The persistence baseline uses one value (the lagged baseload) and has no fitted features. The learned models
                    # use all features in the list.
                    "Number_of_Features": (
                        1 if model_name == "Persistence Baseline"
                        else len(features)
                    ),
                    "Observations": len(dataset),
                    **metrics
                })

# ============================================================
# Section 4: print the results for each task and period.
# 4. Complete results
# ============================================================

# Convert all result rows to a table.
results_df = pd.DataFrame(all_results)

for task_name in TASKS:

    for period in ["2024 Validation", "2025 Test"]:

        print("\n" + "=" * 100)

        print(
            f"{task_name.upper()} — {period.upper()}"
        )

        print("=" * 100)

        # Filter to one task and one period.
        subset = results_df[
            (results_df["Task"] == task_name) &
            (results_df["Period"] == period)
        ]

        print(
            subset[
                [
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
# Section 5: the lowest-MAE row in each task and period.
# Note: as in 23_complete_model_comparison_holidays.py, selecting "best" rows on the 2025 test year is a summary of
# results, not a valid model choice. Model selection should use the 2024 validation rows.
# 5. Best configurations by MAE
# ============================================================

print("\n" + "=" * 100)
print("BEST CONFIGURATIONS BY MAE")
print("=" * 100)

# Index of the minimum MAE in each (task, period) group.
best_indices = results_df.groupby(
    ["Task", "Period"]
)["MAE_MW"].idxmin()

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
# Section 6: measure the effect of the solar features. Each row pairs the same model and feature set with and
# without Solar, so the two runs differ only in the solar features.
# 6. Isolate the effect of solar radiation
# ============================================================

print("\n" + "=" * 100)
print("SOLAR FEATURE IMPACT")
print("=" * 100)

# The columns that must match for a pair: task, period, Population, Holidays and model.
comparison_keys = [
    "Task",
    "Period",
    "Population",
    "Holidays",
    "Model"
]

# Rows without solar, excluding the persistence baseline (which uses no features).
without_solar = results_df[
    (results_df["Solar"] == False) &
    (results_df["Model"] != "Persistence Baseline")
].copy()

# Rows with solar, excluding the persistence baseline.
with_solar = results_df[
    (results_df["Solar"] == True) &
    (results_df["Model"] != "Persistence Baseline")
].copy()

# Pair the two sets of rows on the comparison keys. validate="one_to_one" checks that every key appears exactly once
# on each side. The suffixes label the two MAE columns.
solar_comparison = without_solar.merge(
    with_solar,
    on=comparison_keys,
    suffixes=("_Without_Solar", "_With_Solar"),
    validate="one_to_one"
)

# Relative improvement in MAE: (MAE_without - MAE_with) / MAE_without x 100.
# A positive value means the solar features reduced the error. For example, 5 means the MAE fell by 5 percent.
solar_comparison["MAE_Improvement_Percent"] = (

    (
        solar_comparison["MAE_MW_Without_Solar"]
        - solar_comparison["MAE_MW_With_Solar"]
    )

    / solar_comparison["MAE_MW_Without_Solar"]

    * 100
)

# Print the paired comparison.
print(
    solar_comparison[
        [
            "Task",
            "Period",
            "Model",
            "Population",
            "Holidays",
            "MAE_MW_Without_Solar",
            "MAE_MW_With_Solar",
            "MAE_Improvement_Percent"
        ]
    ].round(4).to_string(index=False)
)

# ============================================================
# Section 7: print the random-forest importance of every feature in the full model.
# 7. Feature importance
# ============================================================

# Convert the importance records to a table.
importance_df = pd.DataFrame(all_importances)

print("\n" + "=" * 100)
print("RANDOM FOREST FEATURE IMPORTANCE — ALL FEATURES")
print("=" * 100)

for task_name in TASKS:

    print(f"\n{task_name.upper()}")

    # Select the rows for one task in the "All features" configuration.
    subset = importance_df[
        (importance_df["Task"] == task_name) &
        (importance_df["Configuration"] == "All features")
    # Sort by importance, highest first.
    ].sort_values(
        "Importance",
        ascending=False
    )

    print(
        subset[
            ["Feature", "Importance"]
        ].round(6).to_string(index=False)
    )

# ============================================================
# Section 8: save the three result tables for the report.
# 8. Save results
# ============================================================

# Full results table.
results_df.to_csv(
    DATA_DIR / "complete_model_comparison_solar.csv",
    index=False
)

# Paired solar-impact table.
solar_comparison.to_csv(
    DATA_DIR / "solar_feature_impact.csv",
    index=False
)

# Feature-importance table for every configuration.
importance_df.to_csv(
    DATA_DIR / "solar_model_feature_importance.csv",
    index=False
)

print("\n" + "=" * 100)

print(
    f"All {len(results_df)} comparisons "
    "completed successfully."
)

print("All result files saved successfully.")
