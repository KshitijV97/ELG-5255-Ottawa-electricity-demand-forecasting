from pathlib import Path
from itertools import product

import pandas as pd
import numpy as np

from sklearn.linear_model import LinearRegression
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
# 3. GENERATE ALL FEATURE CONFIGURATIONS
# ==================================================

GROUP_NAMES = [
    "Population",
    "Holidays",
    "Solar",
    "HC",
    "Wind"
]

configurations = []

for flags in product([False, True], repeat=5):

    active_groups = [
        name
        for name, enabled in zip(GROUP_NAMES, flags)
        if enabled
    ]

    if not active_groups:

        name = "Original"

    elif all(flags):

        name = "All features"

    else:

        name = " + ".join(active_groups)

    config = {
        "Configuration": name
    }

    config.update(dict(zip(GROUP_NAMES, flags)))

    configurations.append(config)

configurations.sort(
    key=lambda c: (
        sum(c[group] for group in GROUP_NAMES),
        c["Configuration"]
    )
)

print("===== FEATURE CONFIGURATIONS =====")

print("Total configurations:", len(configurations))

for i, config in enumerate(configurations, start=1):

    print(i, config["Configuration"])

# ==================================================
# 4. EVALUATION FUNCTION
# ==================================================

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
# 5. FEATURE SELECTION FUNCTION
# ==================================================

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

            features.remove(
                task_info["temperature_to_replace"]
            )

        features.extend(
            task_info["hc_features"]
        )

    if config["Wind"]:

        features.extend(
            task_info["wind_features"]
        )

    return features

# ==================================================
# 6. MODEL FACTORY
# ==================================================

def create_model(model_name):

    if model_name == "Linear Regression":

        return LinearRegression()

    if model_name == "Random Forest":

        return RandomForestRegressor(
            n_estimators=100,
            max_depth=15,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )

    raise ValueError("Unknown model")

# ==================================================
# 7. TRAIN AND EVALUATE ALL MODELS
# ==================================================

all_results = []

all_importances = []

model_counter = 0

total_models = (
    len(TASKS) * len(configurations) * 2
)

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

    # Verify chronological target-year splits.

    for dataset, years in [
        (train, [2020, 2021, 2022, 2023]),
        (validation, [2024]),
        (test, [2025])
    ]:

        target_years = pd.to_datetime(
            dataset["Target_Date"]
        ).dt.year

        assert target_years.isin(years).all()

    # Calculate persistence once per period.

    baseline_metrics = {}

    for period_name, dataset in evaluation_sets.items():

        baseline_metrics[period_name] = (
            calculate_metrics(
                dataset[target],
                dataset[baseline]
            )
        )

    for config in configurations:

        config_name = config["Configuration"]

        # ------------------------------------------
        # Persistence baseline
        # ------------------------------------------

        for period_name, dataset in evaluation_sets.items():

            result = {
                "Task": task_name,
                "Period": period_name,
                **config,
                "Model": "Persistence",
                "Number_of_Features": 1,
                "Observations": len(dataset)
            }

            result.update(
                baseline_metrics[period_name]
            )

            all_results.append(result)

        # ------------------------------------------
        # Linear Regression and Random Forest
        # ------------------------------------------

        for model_name in [
            "Linear Regression",
            "Random Forest"
        ]:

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

                assert not dataset[
                    features + [target]
                ].isna().any().any()

            model = create_model(model_name)

            model_counter += 1

            print(
                f"[{model_counter}/{total_models}] "
                f"{task_name} | "
                f"{config_name} | "
                f"{model_name} | "
                f"{len(features)} features",
                flush=True
            )

            # Train using 2020-2023 only.

            model.fit(
                train[features],
                train[target]
            )

            # Evaluate the same fitted model
            # separately on 2024 and 2025.

            for period_name, dataset in evaluation_sets.items():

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

                result.update(metrics)

                all_results.append(result)

            # Save Random Forest feature importance.

            if model_name == "Random Forest":

                for feature, importance in zip(
                    features,
                    model.feature_importances_
                ):

                    all_importances.append({
                        "Task": task_name,
                        **config,
                        "Feature": feature,
                        "Importance": importance
                    })

# ==================================================
# 8. SAVE COMPLETE RESULTS
# ==================================================

results = pd.DataFrame(all_results)

importances = pd.DataFrame(all_importances)

assert model_counter == 128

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

        subset = results[
            (results["Task"] == task_name)
            & (results["Period"] == period_name)
        ].copy()

        # Display persistence only once.

        subset = subset[
            (subset["Model"] != "Persistence")
            | (subset["Configuration"] == "Original")
        ]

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
# 10. ISOLATE THE CONTRIBUTION OF WIND SPEED
# ==================================================

ml_results = results[
    results["Model"] != "Persistence"
].copy()

without_wind = ml_results[
    ml_results["Wind"] == False
].copy()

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

wind_impact = without_wind.merge(
    with_wind,
    on=matching_columns,
    suffixes=("_Without_Wind", "_With_Wind"),
    validate="one_to_one"
)

assert len(wind_impact) == 128

assert (
    wind_impact["Observations_Without_Wind"]
    == wind_impact["Observations_With_Wind"]
).all()

# Positive improvement means wind helped.

wind_impact["MAE_Improvement_MW"] = (
    wind_impact["MAE_MW_Without_Wind"]
    - wind_impact["MAE_MW_With_Wind"]
)

wind_impact["MAE_Improvement_Percent"] = (
    100
    * wind_impact["MAE_Improvement_MW"]
    / wind_impact["MAE_MW_Without_Wind"]
)

wind_impact["RMSE_Improvement_Percent"] = (
    100
    * (
        wind_impact["RMSE_MW_Without_Wind"]
        - wind_impact["RMSE_MW_With_Wind"]
    )
    / wind_impact["RMSE_MW_Without_Wind"]
)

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
# 11. SUMMARIZE WIND FEATURE IMPACT
# ==================================================

wind_impact["Wind_Improved_MAE"] = (
    wind_impact["MAE_Improvement_Percent"] > 0
)

impact_summary = wind_impact.groupby(
    ["Task", "Period", "Model"]
).agg(

    Comparisons=(
        "MAE_Improvement_Percent",
        "count"
    ),

    Improved=(
        "Wind_Improved_MAE",
        "sum"
    ),

    Average_Improvement_Percent=(
        "MAE_Improvement_Percent",
        "mean"
    ),

    Best_Improvement_Percent=(
        "MAE_Improvement_Percent",
        "max"
    ),

    Worst_Improvement_Percent=(
        "MAE_Improvement_Percent",
        "min"
    )

).reset_index()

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
# 12. BEST OBSERVED MODELS
# ==================================================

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
# 13. VALIDATION-BASED MODEL SELECTION
# ==================================================

validation_results = ml_results[
    ml_results["Period"] == "Validation 2024"
].copy()

best_validation_indices = (
    validation_results.groupby(
        ["Task", "Model"]
    )["MAE_MW"].idxmin()
)

selected_models = validation_results.loc[
    best_validation_indices
].copy()

test_results = ml_results[
    ml_results["Period"] == "Test 2025"
].copy()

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
# 14. ALL-FEATURES RANDOM FOREST IMPORTANCE
# ==================================================

for task_name in TASKS:

    subset = importances[
        (importances["Task"] == task_name)
        & (importances["Configuration"] == "All features")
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
# 15. FINAL SUMMARY
# ==================================================

print("\n===== FINAL EXPERIMENT SUMMARY =====")

print("Feature configurations:", len(configurations))

print("Models trained:", model_counter)

print("Evaluation results:", len(results))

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

print("\nSTEP 63 COMPLETED")