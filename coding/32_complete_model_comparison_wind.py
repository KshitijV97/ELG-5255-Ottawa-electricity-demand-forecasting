# FILE PURPOSE (model comparison with wind, stage 63): the full experiment with wind speed added. It covers 32 feature
# configurations (all combinations of five optional groups: Population, Holidays, Solar, Heating/Cooling and Wind),
# for both tasks, with a linear regression and a random forest, evaluated on 2024 validation and 2025 test. It
# measures the effect of wind on each matched pair of models and selects models using the validation year.
# Total: 2 tasks x 32 configurations x 2 models = 128 trained models; 384 result rows, including the persistence baseline.
# Standard library path handling.
from pathlib import Path
# product() enumerates all True/False combinations of the five group flags.
from itertools import product

import pandas as pd
# NumPy for square roots, means and array operations.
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

# ==================================================
# 1. FILE PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"

SUFFIX = "_population_holidays_solar_hc_wind"

# ==================================================
# Section 2: the two tasks. For each: the base features, the optional feature groups, the target and the baseline.
# 2. DEFINE FORECASTING TASKS
# ==================================================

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

        "hc_features": [
            "HDH",
            "CDH"
        ],

        # Hourly wind features: wind speed at the observation hour and 24 and 168 hours earlier.
        "wind_features": [
            "Wind_Speed_t",
            "Wind_Speed_t_minus_24",
            "Wind_Speed_t_minus_168"
        ],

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

        "hc_features": [
            "HDD",
            "CDD"
        ],

        # Daily wind features: mean, minimum and maximum wind speed of the observation day.
        "wind_features": [
            "Wind_Speed_Mean",
            "Wind_Speed_Min",
            "Wind_Speed_Max"
        ],

        "temperature_to_replace": "Temperature_Mean_C",

        "target": "Target_Next_Day_Baseload",

        "baseline": "Baseload_d"
    }
}

# ==================================================
# Section 3: enumerate the 2^5 = 32 configurations.
# 3. GENERATE ALL FEATURE CONFIGURATIONS
# ==================================================

# The names of the five optional groups, in the same order as the flags.
GROUP_NAMES = [
    "Population",
    "Holidays",
    "Solar",
    "HC",
    "Wind"
]

configurations = []

# product([False, True], repeat=5) gives the 32 tuples of five flags.
for flags in product([False, True], repeat=5):

    # The names of the groups that are switched on in this tuple.
    active_groups = [
        name
        for name, enabled in zip(GROUP_NAMES, flags)
        if enabled
    ]

    if not active_groups:

        name = "Original"

    # Every group is on.
    elif all(flags):

        name = "All features"

    else:

        name = " + ".join(active_groups)

    # A configuration is a dictionary: its display name plus one True/False entry per group.
    config = {
        "Configuration": name
    }

    # Add the five flags, paired with their group names.
    config.update(dict(zip(GROUP_NAMES, flags)))

    configurations.append(config)

# Sort by the number of groups in use, then by name, so the order is deterministic and simplest first.
configurations.sort(
    key=lambda c: (
        sum(c[group] for group in GROUP_NAMES),
        c["Configuration"]
    )
)

print("===== FEATURE CONFIGURATIONS =====")

print("Total configurations:", len(configurations))

# Print the numbered list of configurations.
for i, config in enumerate(configurations, start=1):

    print(i, config["Configuration"])

# ==================================================
# Section 4: the metric calculator. NMAE = 100 x MAE / mean(actual).
# 4. EVALUATION FUNCTION
# ==================================================

# Compute MAE, RMSE, R2 and NMAE for one set of predictions.
def calculate_metrics(y_true, y_pred):

    mae = mean_absolute_error(y_true, y_pred)

    rmse = np.sqrt(
        mean_squared_error(y_true, y_pred)
    )

    r2 = r2_score(y_true, y_pred)

    nmae = (
        100 * mae / np.mean(y_true)
    )

    return {
        "MAE_MW": mae,
        "RMSE_MW": rmse,
        "R2": r2,
        "NMAE_Percent": nmae
    }

# ==================================================
# Section 5: build the feature list for one configuration and one model.
# 5. FEATURE SELECTION FUNCTION
# ==================================================

# Starts from the base features and appends each active group.
def get_features(task_info, config, model_name):

    features = task_info["features"].copy()

    if config["Population"]:

        features.append("Population")

    if config["Holidays"]:

        features.append("IsHoliday")

    if config["Solar"]:

        features.extend(
            task_info["solar_features"]
        )

    if config["HC"]:

        # Avoid perfect multicollinearity
        # in Linear Regression.

        if model_name == "Linear Regression":

            # When heating/cooling features are used with the linear model, the raw temperature is removed. The identity
            # T = 18 - HDH + CDH makes the temperature an exact linear combination of the other inputs, so keeping it would make
            # the least-squares problem singular (perfect multicollinearity).
            features.remove(
                task_info["temperature_to_replace"]
            )

        # Add the heating/cooling features. The random forest keeps the temperature, because trees do not need linearly
        # independent inputs.
        features.extend(
            task_info["hc_features"]
        )

    # Add the wind features when this configuration uses them.
    if config["Wind"]:

        features.extend(
            task_info["wind_features"]
        )

    return features

# ==================================================
# Section 6: create a new, unfitted model with fixed settings. A new object is created for every configuration, so no
# fitted state is carried over between runs.
# 6. MODEL FACTORY
# ==================================================

# Return a fresh model object of the requested type.
def create_model(model_name):

    if model_name == "Linear Regression":

        return LinearRegression()

    if model_name == "Random Forest":

        # The random-forest settings are the same as in the earlier scripts (100 trees, depth 15, minimum leaf size 2, seed 42).
        return RandomForestRegressor(
            n_estimators=100,
            max_depth=15,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )

    # Stop if an unknown model name is requested.
    raise ValueError("Unknown model")

# ==================================================
# Section 7: fit and evaluate every model.
# 7. TRAIN AND EVALUATE ALL MODELS
# ==================================================

all_results = []

# Random-forest feature importances for every configuration.
all_importances = []

# Running count of models trained, checked against 128 at the end.
model_counter = 0

# Total number of models expected, used in the progress messages.
total_models = (
    len(TASKS) * len(configurations) * 2
)

# Loop over the tasks.
for task_name, task_info in TASKS.items():

    prefix = task_name.lower()

    train = pd.read_csv(
        PROCESSED_DIR /
        f"{prefix}_train{SUFFIX}.csv",
        low_memory=False
    )

    validation = pd.read_csv(
        PROCESSED_DIR /
        f"{prefix}_validation{SUFFIX}.csv",
        low_memory=False
    )

    test = pd.read_csv(
        PROCESSED_DIR /
        f"{prefix}_test{SUFFIX}.csv",
        low_memory=False
    )

    target = task_info["target"]

    baseline = task_info["baseline"]

    evaluation_sets = {
        "Validation 2024": validation,
        "Test 2025": test
    }

    print(f"\n===== {task_name.upper()} TASK =====")

    print("Training observations:", len(train))
    print("Validation observations:", len(validation))
    print("Testing observations:", len(test))

    # Each split must cover the right target years. This prevents accidental mixing of years.
    # Verify chronological target-year splits.

    for dataset, years in [
        (train, [2020, 2021, 2022, 2023]),
        (validation, [2024]),
        (test, [2025])
    ]:

        target_years = pd.to_datetime(
            dataset["Target_Date"]
        ).dt.year

        # Assertion: every row's target year is in its allowed years.
        assert target_years.isin(years).all()

    # The persistence baseline does not depend on the configuration, so it is computed once per period.
    # Calculate persistence once per period.

    baseline_metrics = {}

    for period_name, dataset in evaluation_sets.items():

        # Store the baseline metrics for this period.
        baseline_metrics[period_name] = (
            calculate_metrics(
                dataset[target],
                dataset[baseline]
            )
        )

    # Loop over the 32 configurations.
    for config in configurations:

        config_name = config["Configuration"]

        # ------------------------------------------
        # Persistence is recorded once for each configuration, so every configuration's table has a baseline row.
        # Persistence baseline
        # ------------------------------------------

        for period_name, dataset in evaluation_sets.items():

            result = {
                "Task": task_name,
                "Period": period_name,
                **config,
                "Model": "Persistence",
                # Persistence uses one value (the lagged baseload or demand).
                "Number_of_Features": 1,
                "Observations": len(dataset)
            }

            # Add the stored metrics to the result row.
            result.update(
                baseline_metrics[period_name]
            )

            all_results.append(result)

        # ------------------------------------------
        # The two learned models are fitted for each configuration.
        # Linear Regression and Random Forest
        # ------------------------------------------

        for model_name in [
            "Linear Regression",
            "Random Forest"
        ]:

            # Build the feature list for this configuration and model.
            features = get_features(
                task_info,
                config,
                model_name
            )

            for dataset in [
                train,
                validation,
                test
            ]:

                # Assertion: the features and target have no missing values in any split.
                assert not dataset[
                    features + [target]
                ].isna().any().any()

            # Create a fresh model.
            model = create_model(model_name)

            # Increment the model counter.
            model_counter += 1

            print(
                f"[{model_counter}/{total_models}] "
                f"{task_name} | "
                f"{config_name} | "
                f"{model_name} | "
                f"{len(features)} features",
                flush=True
            )

            # Fit on the training years only.
            # Train using 2020-2023 only.

            model.fit(
                train[features],
                train[target]
            )

            # The same fitted model is scored separately on 2024 and 2025, so the two periods are not mixed.
            # Evaluate the same fitted model
            # separately on 2024 and 2025.

            for period_name, dataset in evaluation_sets.items():

                # Predictions for this period.
                predictions = model.predict(
                    dataset[features]
                )

                metrics = calculate_metrics(
                    dataset[target],
                    predictions
                )

                result = {
                    "Task": task_name,
                    "Period": period_name,
                    **config,
                    "Model": model_name,
                    "Number_of_Features": len(features),
                    "Observations": len(dataset)
                }

                # Add the metrics.
                result.update(metrics)

                all_results.append(result)

            # Keep the importance of each feature for the random forest.
            # Save Random Forest feature importance.

            if model_name == "Random Forest":

                for feature, importance in zip(
                    features,
                    model.feature_importances_
                ):

                    # Record the configuration, feature and importance.
                    all_importances.append({
                        "Task": task_name,
                        **config,
                        "Feature": feature,
                        "Importance": importance
                    })

# ==================================================
# Section 8: save the results and check the counts.
# 8. SAVE COMPLETE RESULTS
# ==================================================

results = pd.DataFrame(all_results)

importances = pd.DataFrame(all_importances)

# Assertion: 2 tasks x 32 configurations x 2 models = 128 models were trained.
assert model_counter == 128

# Assertion: 2 tasks x 32 configurations x 2 periods x 3 methods = 384 rows.
assert len(results) == 384

results.to_csv(
    PROCESSED_DIR /
    "complete_model_comparison_wind.csv",
    index=False
)

importances.to_csv(
    PROCESSED_DIR /
    "wind_model_feature_importance.csv",
    index=False
)

# ==================================================
# Section 9: print the results for each task and period, sorted by MAE.
# 9. PRINT COMPLETE MODEL COMPARISON
# ==================================================

display_columns = [
    "Configuration",
    "Model",
    "Number_of_Features",
    "Observations",
    "MAE_MW",
    "RMSE_MW",
    "R2",
    "NMAE_Percent"
]

for task_name in TASKS:

    for period_name in [
        "Validation 2024",
        "Test 2025"
    ]:

        # Select the rows for one task and period.
        subset = results[
            (results["Task"] == task_name)
            & (results["Period"] == period_name)
        ].copy()

        # Persistence is identical across configurations, so only the "Original" row is printed.
        # Display persistence only once.

        subset = subset[
            (subset["Model"] != "Persistence")
            | (subset["Configuration"] == "Original")
        ]

        # Sort by MAE, best first.
        subset = subset.sort_values("MAE_MW")

        print(
            f"\n===== {task_name.upper()} "
            f"{period_name.upper()} ====="
        )

        print(
            subset[display_columns]
            .round(4)
            .to_string(index=False)
        )

# ==================================================
# Section 10: measure the effect of wind. Each row pairs a model with and without wind, with the other four groups held
# fixed.
# 10. ISOLATE THE CONTRIBUTION OF WIND SPEED
# ==================================================

# Keep the learned models only (persistence is excluded from the pairing).
ml_results = results[
    results["Model"] != "Persistence"
].copy()

# Rows without wind.
without_wind = ml_results[
    ml_results["Wind"] == False
].copy()

# Rows with wind.
with_wind = ml_results[
    ml_results["Wind"] == True
].copy()

matching_columns = [
    "Task",
    "Period",
    "Population",
    "Holidays",
    "Solar",
    "HC",
    "Model"
]

# Pair each row without wind with the matching row with wind. validate="one_to_one" checks that each pair exists exactly once.
wind_impact = without_wind.merge(
    with_wind,
    on=matching_columns,
    suffixes=("_Without_Wind", "_With_Wind"),
    validate="one_to_one"
)

# Assertion: 128 matched pairs. There are 16 configurations without wind x 2 models x 2 tasks x 2 periods = 128,
# and each one is paired with its counterpart that includes wind.
assert len(wind_impact) == 128

# Assertion: both sides of each pair used the same evaluation set, so the number of observations is the same.
assert (
    wind_impact["Observations_Without_Wind"]
    == wind_impact["Observations_With_Wind"]
).all()

# Positive improvement means wind helped.

# Reduction in MAE in MW: MAE_without - MAE_with. Positive values mean that wind helped.
wind_impact["MAE_Improvement_MW"] = (
    wind_impact["MAE_MW_Without_Wind"]
    - wind_impact["MAE_MW_With_Wind"]
)

# The same reduction as a percentage of the MAE without wind.
wind_impact["MAE_Improvement_Percent"] = (
    100
    * wind_impact["MAE_Improvement_MW"]
    / wind_impact["MAE_MW_Without_Wind"]
)

# Percentage reduction in RMSE, computed in the same way.
wind_impact["RMSE_Improvement_Percent"] = (
    100
    * (
        wind_impact["RMSE_MW_Without_Wind"]
        - wind_impact["RMSE_MW_With_Wind"]
    )
    / wind_impact["RMSE_MW_Without_Wind"]
)

# Change in R2 (with minus without). Positive values mean wind explained more of the variance.
wind_impact["R2_Change"] = (
    wind_impact["R2_With_Wind"]
    - wind_impact["R2_Without_Wind"]
)

wind_impact.to_csv(
    PROCESSED_DIR /
    "wind_feature_impact.csv",
    index=False
)

print("\n===== MATCHED WIND FEATURE COMPARISONS =====")

impact_columns = [
    "Task",
    "Period",
    "Model",
    "Configuration_Without_Wind",
    "Configuration_With_Wind",
    "MAE_MW_Without_Wind",
    "MAE_MW_With_Wind",
    "MAE_Improvement_Percent"
]

print(
    wind_impact[impact_columns]
    .round(4)
    .to_string(index=False)
)

# ==================================================
# Section 11: count how often wind improved the model and summarise the size of the improvements.
# 11. SUMMARIZE WIND FEATURE IMPACT
# ==================================================

# Flag each pair where the MAE improved (the percentage is above zero).
wind_impact["Wind_Improved_MAE"] = (
    wind_impact["MAE_Improvement_Percent"] > 0
)

# Group the pairs by task, period and model.
impact_summary = wind_impact.groupby(
    ["Task", "Period", "Model"]
).agg(

    # Number of pairs in the group.
    Comparisons=(
        "MAE_Improvement_Percent",
        "count"
    ),

    # Number of pairs where wind reduced the MAE (the sum of the True flags).
    Improved=(
        "Wind_Improved_MAE",
        "sum"
    ),

    # Mean improvement across the pairs.
    Average_Improvement_Percent=(
        "MAE_Improvement_Percent",
        "mean"
    ),

    # Largest improvement.
    Best_Improvement_Percent=(
        "MAE_Improvement_Percent",
        "max"
    ),

    # Smallest improvement. A negative value means that wind made the model worse in at least one configuration.
    Worst_Improvement_Percent=(
        "MAE_Improvement_Percent",
        "min"
    )

).reset_index()

# Share of the pairs where wind improved the MAE, as a percentage.
impact_summary["Improved_Percent"] = (
    100
    * impact_summary["Improved"]
    / impact_summary["Comparisons"]
)

impact_summary.to_csv(
    PROCESSED_DIR /
    "wind_feature_impact_summary.csv",
    index=False
)

print("\n===== WIND IMPACT SUMMARY =====")

print(
    impact_summary
    .round(4)
    .to_string(index=False)
)

# ==================================================
# Section 12: the lowest-MAE row for each task and period.
# Note: this is a summary of results on the evaluation years, including the 2025 test year. It is not a valid model
# choice. Section 13 uses the validation year only.
# 12. BEST OBSERVED MODELS
# ==================================================

# Index of the minimum MAE in each (task, period) group.
best_indices = results.groupby(
    ["Task", "Period"]
)["MAE_MW"].idxmin()

best_models = results.loc[best_indices]

print("\n===== BEST OBSERVED MODELS BY MAE =====")

print(
    best_models[
        ["Task", "Period", "Wind"] + display_columns
    ]
    .round(4)
    .to_string(index=False)
)

# ==================================================
# Section 13: the valid selection procedure. For each task and model, choose the configuration with the lowest MAE
# on the 2024 validation year, then report its result on the 2025 test year.
# 13. VALIDATION-BASED MODEL SELECTION
# ==================================================

# The 2024 validation rows of the learned models.
validation_results = ml_results[
    ml_results["Period"] == "Validation 2024"
].copy()

# For each (task, model) pair, the index of the row with the lowest validation MAE.
best_validation_indices = (
    validation_results.groupby(
        ["Task", "Model"]
    )["MAE_MW"].idxmin()
)

# The selected rows: one per task and model.
selected_models = validation_results.loc[
    best_validation_indices
].copy()

# The 2025 test rows of the learned models.
test_results = ml_results[
    ml_results["Period"] == "Test 2025"
].copy()

# Look up the test results of the selected configurations. The keys include every feature group, so exactly one test
# row is matched to each selected configuration. validate="one_to_one" checks this.
selected_test = selected_models.merge(
    test_results,
    on=[
        "Task",
        "Model",
        "Configuration",
        "Population",
        "Holidays",
        "Solar",
        "HC",
        "Wind"
    ],
    suffixes=("_Validation", "_Test"),
    validate="one_to_one"
)

selected_test.to_csv(
    PROCESSED_DIR /
    "wind_validation_selected_test_results.csv",
    index=False
)

print("\n===== VALIDATION-SELECTED MODELS =====")

print(
    selected_test[[
        "Task",
        "Model",
        "Configuration",
        "Wind",
        "MAE_MW_Validation",
        "MAE_MW_Test",
        "RMSE_MW_Test",
        "R2_Test",
        "NMAE_Percent_Test"
    ]]
    .round(4)
    .to_string(index=False)
)

# ==================================================
# Section 14: print the importance of each feature in the full model, for each task.
# 14. ALL-FEATURES RANDOM FOREST IMPORTANCE
# ==================================================

for task_name in TASKS:

    # Rows for the "All features" configuration of one task.
    subset = importances[
        (importances["Task"] == task_name)
        & (importances["Configuration"] == "All features")
    # Sort by importance, highest first.
    ].sort_values(
        "Importance",
        ascending=False
    )

    print(
        f"\n===== {task_name.upper()} "
        "ALL-FEATURES RANDOM FOREST IMPORTANCE ====="
    )

    print(
        subset[["Feature", "Importance"]]
        .round(6)
        .to_string(index=False)
    )

# ==================================================
# Section 15: print the counts and the list of output files.
# 15. FINAL SUMMARY
# ==================================================

print("\n===== FINAL EXPERIMENT SUMMARY =====")

print("Feature configurations:", len(configurations))

# Should be 128.
print("Models trained:", model_counter)

print("Evaluation results:", len(results))

# Should be 128.
print("Matched wind comparisons:", len(wind_impact))

print("\nOutput files:")

for filename in [
    "complete_model_comparison_wind.csv",
    "wind_model_feature_importance.csv",
    "wind_feature_impact.csv",
    "wind_feature_impact_summary.csv",
    "wind_validation_selected_test_results.csv"
]:

    print(filename)

# Completion message.
print("\nSTEP 63 COMPLETED")