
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

        "target": "Target_Next_Day_Baseload",

        "baseline": "Baseload_d"
    }
}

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
# 3. Train and evaluate
# ============================================================

all_results = []
all_importances = []

for task_name, config in TASKS.items():

    prefix = task_name.lower()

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

        if use_solar:
            features.extend(config["solar_features"])

        print(
            f"\nTraining: {task_name} — "
            f"{configuration}"
        )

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

        # Save Random Forest feature importance

        rf = models["Random Forest"]

        for feature, importance in zip(
            features,
            rf.feature_importances_
        ):

            all_importances.append({
                "Task": task_name,
                "Configuration": configuration,
                "Feature": feature,
                "Importance": importance
            })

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
                    "Number_of_Features": (
                        1 if model_name == "Persistence Baseline"
                        else len(features)
                    ),
                    "Observations": len(dataset),
                    **metrics
                })

# ============================================================
# 4. Complete results
# ============================================================

results_df = pd.DataFrame(all_results)

for task_name in TASKS:

    for period in ["2024 Validation", "2025 Test"]:

        print("\n" + "=" * 100)

        print(
            f"{task_name.upper()} — {period.upper()}"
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
# 5. Best configurations by MAE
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
# 6. Isolate the effect of solar radiation
# ============================================================

print("\n" + "=" * 100)
print("SOLAR FEATURE IMPACT")
print("=" * 100)

comparison_keys = [
    "Task",
    "Period",
    "Population",
    "Holidays",
    "Model"
]

without_solar = results_df[
    (results_df["Solar"] == False) &
    (results_df["Model"] != "Persistence Baseline")
].copy()

with_solar = results_df[
    (results_df["Solar"] == True) &
    (results_df["Model"] != "Persistence Baseline")
].copy()

solar_comparison = without_solar.merge(
    with_solar,
    on=comparison_keys,
    suffixes=("_Without_Solar", "_With_Solar"),
    validate="one_to_one"
)

solar_comparison["MAE_Improvement_Percent"] = (

    (
        solar_comparison["MAE_MW_Without_Solar"]
        - solar_comparison["MAE_MW_With_Solar"]
    )

    / solar_comparison["MAE_MW_Without_Solar"]

    * 100
)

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
# 7. Feature importance
# ============================================================

importance_df = pd.DataFrame(all_importances)

print("\n" + "=" * 100)
print("RANDOM FOREST FEATURE IMPORTANCE — ALL FEATURES")
print("=" * 100)

for task_name in TASKS:

    print(f"\n{task_name.upper()}")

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
# 8. Save results
# ============================================================

results_df.to_csv(
    DATA_DIR / "complete_model_comparison_solar.csv",
    index=False
)

solar_comparison.to_csv(
    DATA_DIR / "solar_feature_impact.csv",
    index=False
)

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
