# FILE PURPOSE (model comparison with heating/cooling features): the largest factorial experiment so far. It builds
# all 16 combinations of four optional feature groups (Population, Holidays, Solar, Heating/Cooling degrees), trains a
# linear regression and a random forest on each combination, for the hourly and daily tasks, and evaluates them on
# 2024 (validation) and 2025 (test). It then reports the effect of the heating/cooling features and the random-forest
# feature importances.

# Standard library path handling.
from pathlib import Path
# product() generates every combination of True/False values, which is how the 16 configurations are built.
from itertools import product

import pandas as pd
# NumPy for the square root and the mean.
import numpy as np

# The linear regression model.
from sklearn.linear_model import LinearRegression
# The random forest model.
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ============================================================
# Section 1: for each task, the base features and the names of the optional feature groups.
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

        "solar_features": [
            "Solar_Radiation_t_minus_1",
            "Solar_Radiation_t_minus_24",
            "Solar_Radiation_t_minus_168"
        ],

        # Heating and cooling features for the hourly task: HDH (heating degree hours) and CDH (cooling degree hours).
        "hc_features": [
            "HDH",
            "CDH"
        ],

        # Name of the raw temperature feature. It is removed from the linear model when HDH and CDH are used (see section 4).
        "temperature_to_replace": "Temperature_C",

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

        "solar_features": [
            "Solar_Radiation_Max",
            "Solar_Radiation_Total"
        ],

        # Heating and cooling features for the daily task: HDD and CDD (daily degree-days).
        "hc_features": [
            "HDD",
            "CDD"
        ],

        "temperature_to_replace": "Temperature_Mean_C",

        "target": "Target_Next_Day_Baseload",

        "baseline": "Baseload_d"
    }
}

# ============================================================
# Section 2: enumerate the 2^4 = 16 combinations of the four feature groups.
# 2. Generate all 16 feature configurations
# ============================================================

# List to hold the (name, flags) tuples.
CONFIGURATIONS = []

# product([False, True], repeat=4) yields the 16 tuples (population, holidays, solar, hc), each either True or False.
for flags in product([False, True], repeat=4):

    # Unpack the four flags of this combination.
    population, holidays, solar, hc = flags

    # Build a human-readable name for the configuration from the active groups.
    names = []

    if population:
        names.append("Population")

    if holidays:
        names.append("Holidays")

    if solar:
        names.append("Solar")

    if hc:
        names.append("HC")

    if len(names) == 0:

        # No optional group: the base model.
        name = "Original"

    elif len(names) == 4:

        # All four groups active.
        name = "All features"

    else:

        # Join the active group names, for example "Population + Solar".
        name = " + ".join(names)

    # Store the configuration name and the four flags.
    CONFIGURATIONS.append(
        (name, population, holidays, solar, hc)
    )

# Sort the configurations by how many groups they use (the sum of the four booleans, where True counts as 1), so the
# results appear from the simplest to the most complete model. The sort is stable, so ties keep their order.
CONFIGURATIONS.sort(
    key=lambda item: sum(item[1:])
)

# ============================================================
# Section 3: the metric calculator used for every model.
# 3. Evaluation metrics
# ============================================================

# Compute MAE, RMSE, R2 and NMAE.
def calculate_metrics(actual, predicted):

    mae = mean_absolute_error(
        actual, predicted
    )

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(
        actual, predicted
    )

    nmae = mae / np.mean(actual) * 100

    return {
        "MAE_MW": mae,
        "RMSE_MW": rmse,
        "R2": r2,
        "NMAE_Percent": nmae
    }

# ============================================================
# Section 4: fit both models for every configuration, then record predictions, metrics and importances.
# 4. Train and evaluate models
# ============================================================

all_results = []
# Collect the random-forest feature importances for every configuration.
all_importances = []

# Loop over the hourly and daily tasks.
for task_name, config in TASKS.items():

    prefix = task_name.lower()

    # Load the training, validation and test splits that include all candidate features.
    train = pd.read_csv(
        DATA_DIR /
        f"{prefix}_train_population_holidays_solar_hc.csv"
    )

    validation = pd.read_csv(
        DATA_DIR /
        f"{prefix}_validation_population_holidays_solar_hc.csv"
    )

    test = pd.read_csv(
        DATA_DIR /
        f"{prefix}_test_population_holidays_solar_hc.csv"
    )

    target = config["target"]

    # Loop over the 16 configurations. The tuple unpacking gives the name and the four flags.
    for (
        configuration,
        use_population,
        use_holidays,
        use_solar,
        use_hc
    ) in CONFIGURATIONS:

        features = config["features"].copy()

        if use_population:
            features.append("Population")

        if use_holidays:
            features.append("IsHoliday")

        if use_solar:
            features.extend(
                config["solar_features"]
            )

        # Add the heating and cooling features when this configuration uses them.
        if use_hc:
            features.extend(
                config["hc_features"]
            )

        # The random forest can handle correlated inputs, so it uses every selected feature.
        # Random Forest retains all selected features

        # Feature list for the random forest.
        rf_features = features.copy()

        # Linear Regression removes redundant temperature
        # when both heating and cooling features are used

        # Feature list for the linear regression, starting from the same features.
        lr_features = features.copy()

        if use_hc:

            # When heating and cooling degrees are used, the raw temperature is removed from the linear model. The identity
            # T = 18 - HDH + CDH (or the daily equivalent) means the temperature is an exact linear combination of the
            # heating feature, the cooling feature and the intercept. Keeping it would make the design matrix perfectly
            # collinear, and the least-squares coefficients would no longer be uniquely determined.
            lr_features.remove(
                config["temperature_to_replace"]
            )

        print(
            f"\nTraining: {task_name} — "
            f"{configuration}"
        )

        print(
            f"Linear Regression features: "
            f"{len(lr_features)}"
        )

        print(
            f"Random Forest features: "
            f"{len(rf_features)}"
        )

        # ====================================================
        # Linear Regression
        # ====================================================

        # The linear regression model for this configuration.
        lr = LinearRegression()

        # Fit the linear regression on the training data (2020-2023) using its feature list.
        lr.fit(
            train[lr_features],
            train[target]
        )

        # ====================================================
        # Random Forest
        # ====================================================

        # Random forest with the standard settings (100 trees, depth 15, minimum leaf size 2, fixed seed 42).
        rf = RandomForestRegressor(
            n_estimators=100,
            max_depth=15,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )

        # Fit the random forest on the training data using its feature list.
        rf.fit(
            train[rf_features],
            train[target]
        )

        # ====================================================
        # Store the impurity-based importance of each feature for this configuration.
        # Save Random Forest feature importance
        # ====================================================

        # Pair each feature with its importance score.
        for feature, importance in zip(
            rf_features,
            rf.feature_importances_
        ):

            all_importances.append({
                "Task": task_name,
                "Configuration": configuration,
                "Feature": feature,
                "Importance": importance
            })

        # ====================================================
        # Score the models on the validation year and the test year.
        # Evaluate 2024 and 2025
        # ====================================================

        for period_name, dataset in [

            ("2024 Validation", validation),
            ("2025 Test", test)

        ]:

            actual = dataset[target]

            predictions = {

                # Each entry is (predictions, number of features). The persistence baseline uses one value and no fitted features.
                "Persistence Baseline": (
                    dataset[config["baseline"]],
                    1
                ),

                # Predictions of the linear model, using its own feature list.
                "Linear Regression": (
                    lr.predict(dataset[lr_features]),
                    len(lr_features)
                ),

                # Predictions of the random forest, using its own feature list.
                "Random Forest": (
                    rf.predict(dataset[rf_features]),
                    len(rf_features)
                )
            }

            # Loop over the methods and unpack each (predictions, feature count) pair.
            for model_name, (
                predicted,
                number_of_features
            ) in predictions.items():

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
                    "HC": use_hc,

                    "Model": model_name,

                    # Record how many features the model used, for the report.
                    "Number_of_Features":
                        number_of_features,

                    "Observations": len(dataset),

                    **metrics
                })

# ============================================================
# Section 5: print the results for each task and period.
# 5. Complete results
# ============================================================

# Convert the result rows to one table.
results_df = pd.DataFrame(all_results)

for task_name in TASKS:

    for period in [
        "2024 Validation",
        "2025 Test"
    ]:

        print("\n" + "=" * 100)

        print(
            f"{task_name.upper()} — "
            f"{period.upper()}"
        )

        print("=" * 100)

        # Filter to one task and period.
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
# Section 6: the lowest-MAE row in each task and period.
# Note: this summarises the results on the 2025 test year. It is not a valid model choice. Section 9 shows the
# validation-based choice.
# 6. Best observed configurations
# ============================================================

print("\n" + "=" * 100)
print("BEST CONFIGURATIONS BY MAE")
print("=" * 100)

# Index of the minimum MAE for each (task, period) group.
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
# Section 7: the effect of the heating/cooling features. Each row pairs a model with and without the features, with
# the other groups held fixed.
# 7. Isolate heating and cooling feature impact
# ============================================================

# Columns that must match for a pair.
comparison_keys = [
    "Task",
    "Period",
    "Population",
    "Holidays",
    "Solar",
    "Model"
]

# Rows without heating/cooling, excluding the persistence baseline.
without_hc = results_df[
    (results_df["HC"] == False) &
    (results_df["Model"] != "Persistence Baseline")
].copy()

# Rows with heating/cooling, excluding the persistence baseline.
with_hc = results_df[
    (results_df["HC"] == True) &
    (results_df["Model"] != "Persistence Baseline")
].copy()

# Pair the two sets on the comparison keys. validate="one_to_one" checks that each key appears once on each side.
hc_comparison = without_hc.merge(

    with_hc,

    on=comparison_keys,

    suffixes=(
        "_Without_HC",
        "_With_HC"
    ),

    validate="one_to_one"
)

# Relative MAE improvement: (MAE_without - MAE_with) / MAE_without x 100. A positive number means the heating/cooling
# features reduced the error.
hc_comparison["MAE_Improvement_Percent"] = (

    (
        hc_comparison["MAE_MW_Without_HC"]
        - hc_comparison["MAE_MW_With_HC"]
    )

    / hc_comparison["MAE_MW_Without_HC"]

    * 100
)

print("\n" + "=" * 100)
print("HEATING AND COOLING FEATURE IMPACT")
print("=" * 100)

print(
    hc_comparison[
        [
            "Task",
            "Period",
            "Model",
            "Population",
            "Holidays",
            "Solar",
            "MAE_MW_Without_HC",
            "MAE_MW_With_HC",
            "MAE_Improvement_Percent"
        ]
    ].round(4).to_string(index=False)
)

# ============================================================
# Section 8: print the feature importances for the full model (all features).
# 8. Random Forest feature importance
# ============================================================

# Convert the importance records to a table.
importance_df = pd.DataFrame(
    all_importances
)

print("\n" + "=" * 100)
print("RANDOM FOREST FEATURE IMPORTANCE")
print("=" * 100)

for task_name in TASKS:

    print(f"\n{task_name.upper()} — ALL FEATURES")

    # Select the rows for the "All features" configuration of one task.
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
# Section 9: the valid selection procedure. For each task and model, pick the configuration with the lowest MAE on the
# 2024 validation year. Then report that configuration's result on the 2025 test year, which was not used for the
# choice.
# 9. Validation-selected models evaluated on 2025
# ============================================================

# Keep the 2024 validation rows of the learned models only (persistence has no configuration to choose).
validation_results = results_df[
    (results_df["Period"] == "2024 Validation") &
    (results_df["Model"] != "Persistence Baseline")
]

# For each (task, model) pair, the index of the row with the lowest validation MAE.
selected_indices = validation_results.groupby(
    ["Task", "Model"]
)["MAE_MW"].idxmin()

# The chosen (task, model, configuration) combinations.
selected_models = validation_results.loc[
    selected_indices,
    ["Task", "Model", "Configuration"]
]

# Look up the 2025 test rows for the chosen configurations. validate="one_to_one" confirms there is one test row per
# chosen configuration.
selected_test_results = selected_models.merge(

    results_df[
        results_df["Period"] == "2025 Test"
    ],

    on=[
        "Task",
        "Model",
        "Configuration"
    ],

    validate="one_to_one"
)

print("\n" + "=" * 100)
print("VALIDATION-SELECTED MODELS — 2025 RESULTS")
print("=" * 100)

print(
    selected_test_results[
        [
            "Task",
            "Model",
            "Configuration",
            "MAE_MW",
            "RMSE_MW",
            "R2",
            "NMAE_Percent"
        ]
    ].round(4).to_string(index=False)
)

# ============================================================
# Section 10: save the tables for the report.
# 10. Save all results
# ============================================================

# All results.
results_df.to_csv(
    DATA_DIR / "complete_model_comparison_hc.csv",
    index=False
)

# Paired heating/cooling impact.
hc_comparison.to_csv(
    DATA_DIR / "hc_feature_impact.csv",
    index=False
)

# Feature importances for every configuration.
importance_df.to_csv(
    DATA_DIR / "hc_model_feature_importance.csv",
    index=False
)

# Test results for the validation-selected models.
selected_test_results.to_csv(
    DATA_DIR / "hc_validation_selected_test_results.csv",
    index=False
)

# Print the number of comparisons and of impact rows as a final check.
print("\n" + "=" * 100)

print(
    f"All {len(results_df)} comparisons "
    "completed successfully."
)

print(
    f"Heating/cooling impact comparisons: "
    f"{len(hc_comparison)}"
)

print("All result files saved successfully.")
