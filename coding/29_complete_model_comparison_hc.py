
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

# ============================================================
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

        "hc_features": [
            "HDH",
            "CDH"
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

        "temperature_to_replace": "Temperature_Mean_C",

        "target": "Target_Next_Day_Baseload",

        "baseline": "Baseload_d"
    }
}

# ============================================================
# 2. Generate all 16 feature configurations
# ============================================================

CONFIGURATIONS = []

for flags in product([False, True], repeat=4):

    population, holidays, solar, hc = flags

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

        name = "Original"

    elif len(names) == 4:

        name = "All features"

    else:

        name = " + ".join(names)

    CONFIGURATIONS.append(
        (name, population, holidays, solar, hc)
    )

CONFIGURATIONS.sort(
    key=lambda item: sum(item[1:])
)

# ============================================================
# 3. Evaluation metrics
# ============================================================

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
# 4. Train and evaluate models
# ============================================================

all_results = []
all_importances = []

for task_name, config in TASKS.items():

    prefix = task_name.lower()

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

        if use_hc:
            features.extend(
                config["hc_features"]
            )

        # Random Forest retains all selected features

        rf_features = features.copy()

        # Linear Regression removes redundant temperature
        # when both heating and cooling features are used

        lr_features = features.copy()

        if use_hc:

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

        lr = LinearRegression()

        lr.fit(
            train[lr_features],
            train[target]
        )

        # ====================================================
        # Random Forest
        # ====================================================

        rf = RandomForestRegressor(
            n_estimators=100,
            max_depth=15,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )

        rf.fit(
            train[rf_features],
            train[target]
        )

        # ====================================================
        # Save Random Forest feature importance
        # ====================================================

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
        # Evaluate 2024 and 2025
        # ====================================================

        for period_name, dataset in [

            ("2024 Validation", validation),
            ("2025 Test", test)

        ]:

            actual = dataset[target]

            predictions = {

                "Persistence Baseline": (
                    dataset[config["baseline"]],
                    1
                ),

                "Linear Regression": (
                    lr.predict(dataset[lr_features]),
                    len(lr_features)
                ),

                "Random Forest": (
                    rf.predict(dataset[rf_features]),
                    len(rf_features)
                )
            }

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

                    "Number_of_Features":
                        number_of_features,

                    "Observations": len(dataset),

                    **metrics
                })

# ============================================================
# 5. Complete results
# ============================================================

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
# 6. Best observed configurations
# ============================================================

print("\n" + "=" * 100)
print("BEST CONFIGURATIONS BY MAE")
print("=" * 100)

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
# 7. Isolate heating and cooling feature impact
# ============================================================

comparison_keys = [
    "Task",
    "Period",
    "Population",
    "Holidays",
    "Solar",
    "Model"
]

without_hc = results_df[
    (results_df["HC"] == False) &
    (results_df["Model"] != "Persistence Baseline")
].copy()

with_hc = results_df[
    (results_df["HC"] == True) &
    (results_df["Model"] != "Persistence Baseline")
].copy()

hc_comparison = without_hc.merge(

    with_hc,

    on=comparison_keys,

    suffixes=(
        "_Without_HC",
        "_With_HC"
    ),

    validate="one_to_one"
)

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
# 8. Random Forest feature importance
# ============================================================

importance_df = pd.DataFrame(
    all_importances
)

print("\n" + "=" * 100)
print("RANDOM FOREST FEATURE IMPORTANCE")
print("=" * 100)

for task_name in TASKS:

    print(f"\n{task_name.upper()} — ALL FEATURES")

    subset = importance_df[
        (importance_df["Task"] == task_name) &
        (importance_df["Configuration"] == "All features")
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
# 9. Validation-selected models evaluated on 2025
# ============================================================

validation_results = results_df[
    (results_df["Period"] == "2024 Validation") &
    (results_df["Model"] != "Persistence Baseline")
]

selected_indices = validation_results.groupby(
    ["Task", "Model"]
)["MAE_MW"].idxmin()

selected_models = validation_results.loc[
    selected_indices,
    ["Task", "Model", "Configuration"]
]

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
# 10. Save all results
# ============================================================

results_df.to_csv(
    DATA_DIR / "complete_model_comparison_hc.csv",
    index=False
)

hc_comparison.to_csv(
    DATA_DIR / "hc_feature_impact.csv",
    index=False
)

importance_df.to_csv(
    DATA_DIR / "hc_model_feature_importance.csv",
    index=False
)

selected_test_results.to_csv(
    DATA_DIR / "hc_validation_selected_test_results.csv",
    index=False
)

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
