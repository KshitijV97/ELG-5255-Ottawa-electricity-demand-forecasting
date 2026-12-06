
from pathlib import Path
from itertools import product
from time import perf_counter
import json

import pandas as pd
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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

OPTIMIZATION_DIR = (
    PROCESSED_DIR / "hyperparameter_optimization"
)

OUTPUT_DIR = PROCESSED_DIR / "rf_feature_selection"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SUFFIX = "_population_holidays_solar_hc_wind"

PARAMETERS_FILE = (
    OPTIMIZATION_DIR /
    "rf_best_simultaneous_hyperparameters.csv"
)


# ==================================================
# 2. LOAD OPTIMIZED BASELINE HYPERPARAMETERS
# ==================================================

best_parameters = pd.read_csv(PARAMETERS_FILE)

RF_PARAMETERS = {}

for task in ["Hourly", "Daily"]:

    row = best_parameters.loc[
        best_parameters["Task"] == task
    ].iloc[0]

    RF_PARAMETERS[task] = {

        "n_estimators": int(row["n_estimators"]),

        "max_depth": int(row["max_depth"]),

        "min_samples_leaf":
            int(row["min_samples_leaf"]),

        "max_features":
            int(row["max_features"]),

        "min_samples_split":
            int(row["min_samples_split"]),

        "random_state": 42,

        "n_jobs": -1
    }

    print(f"\n{task} optimized hyperparameters:")

    print(RF_PARAMETERS[task])


# ==================================================
# 3. DEFINE FEATURE GROUPS
# ==================================================

TASKS = {

    "Hourly": {

        "target": "Target_Next_Hour",

        "baseline": "Demand_t",

        "mandatory": [
            "Demand_t",
            "Demand_t_minus_1",
            "Demand_t_minus_24",
            "Demand_t_minus_168"
        ],

        "groups": {

            "Temperature": [
                "Temperature_C"
            ],

            "Calendar": [
                "Target_Hour",
                "DayOfWeek",
                "Month",
                "IsWeekend"
            ],

            "Population": [
                "Population"
            ],

            "Holidays": [
                "IsHoliday"
            ],

            "Solar": [
                "Solar_Radiation_t_minus_1",
                "Solar_Radiation_t_minus_24",
                "Solar_Radiation_t_minus_168"
            ],

            "Heating_Cooling": [
                "HDH",
                "CDH"
            ],

            "Wind": [
                "Wind_Speed_t",
                "Wind_Speed_t_minus_24",
                "Wind_Speed_t_minus_168"
            ]
        }
    },

    "Daily": {

        "target": "Target_Next_Day_Baseload",

        "baseline": "Baseload_d",

        "mandatory": [
            "Baseload_d",
            "Baseload_d_minus_1",
            "Baseload_d_minus_7"
        ],

        "groups": {

            "Temperature": [
                "Temperature_Mean_C",
                "Temperature_Min_C",
                "Temperature_Max_C"
            ],

            "Calendar": [
                "DayOfWeek",
                "Month",
                "IsWeekend"
            ],

            "Population": [
                "Population"
            ],

            "Holidays": [
                "IsHoliday"
            ],

            "Solar": [
                "Solar_Radiation_Max",
                "Solar_Radiation_Total"
            ],

            "Heating_Cooling": [
                "HDD",
                "CDD"
            ],

            "Wind": [
                "Wind_Speed_Mean",
                "Wind_Speed_Min",
                "Wind_Speed_Max"
            ]
        }
    }
}


# ==================================================
# 4. EVALUATION METRICS
# ==================================================

def calculate_metrics(y_true, y_pred):

    mae = mean_absolute_error(y_true, y_pred)

    rmse = np.sqrt(
        mean_squared_error(y_true, y_pred)
    )

    r2 = r2_score(y_true, y_pred)

    nmae = 100 * mae / np.mean(y_true)

    return {

        "MAE_MW": mae,

        "RMSE_MW": rmse,

        "R2": r2,

        "NMAE_Percent": nmae
    }


# ==================================================
# 5. INITIALIZE EXPERIMENT
# ==================================================

experiment_start = perf_counter()

all_results = []

best_results = []

all_importances = []

baseline_results = []

total_fits = 0


# ==================================================
# 6. FEATURE SELECTION
# ==================================================

for task_name, task_info in TASKS.items():

    prefix = task_name.lower()

    print(f"\n===== {task_name.upper()} TASK =====")

    # ----------------------------------------------
    # Load training and validation datasets
    # ----------------------------------------------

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

    target = task_info["target"]

    mandatory = task_info["mandatory"]

    groups = task_info["groups"]

    group_names = list(groups.keys())

    params = RF_PARAMETERS[task_name]

    y_train = train[target]

    y_validation = validation[target]

    # ----------------------------------------------
    # Verify chronological split
    # ----------------------------------------------

    assert pd.to_datetime(
        train["Target_Date"]
    ).dt.year.isin(
        [2020, 2021, 2022, 2023]
    ).all()

    assert pd.to_datetime(
        validation["Target_Date"]
    ).dt.year.eq(2024).all()

    # ----------------------------------------------
    # Verify required columns
    # ----------------------------------------------

    required_features = mandatory.copy()

    for columns in groups.values():

        required_features.extend(columns)

    required_columns = required_features + [target]

    for dataset in [train, validation]:

        missing_columns = [
            col for col in required_columns
            if col not in dataset.columns
        ]

        if missing_columns:

            raise ValueError(
                f"Missing columns: {missing_columns}"
            )

        assert not dataset[
            required_columns
        ].isna().any().any()

    print("Training observations:", len(train))

    print(
        "Validation observations:",
        len(validation)
    )

    print(
        "Available features:",
        len(required_features)
    )

    print("Optional groups:", len(group_names))

    # ----------------------------------------------
    # Persistence baseline
    # ----------------------------------------------

    persistence_metrics = calculate_metrics(

        y_validation,

        validation[task_info["baseline"]]
    )

    baseline_results.append({

        "Task": task_name,

        "Model": "Persistence",

        **persistence_metrics
    })

    # ----------------------------------------------
    # Generate every feature-group combination
    # ----------------------------------------------

    combinations = list(

        product(
            [False, True],
            repeat=len(group_names)
        )
    )

    print(
        "Feature configurations:",
        len(combinations)
    )

    task_results = []

    baseline_mae = None

    best_mae = float("inf")

    best_model = None

    best_features = None

    best_configuration = None

    # ----------------------------------------------
    # Evaluate every feature configuration
    # ----------------------------------------------

    for trial, flags in enumerate(
        combinations,
        start=1
    ):

        selected_groups = [

            name

            for name, enabled in zip(
                group_names, flags
            )

            if enabled
        ]

        features = mandatory.copy()

        for group in selected_groups:

            features.extend(groups[group])

        if selected_groups:

            configuration = (
                "Energy + " +
                " + ".join(selected_groups)
            )

        else:

            configuration = "Energy only"

        X_train = train[features]

        X_validation = validation[features]

        model = RandomForestRegressor(
            **params
        )

        start_time = perf_counter()

        model.fit(X_train, y_train)

        training_time = (
            perf_counter() - start_time
        )

        total_fits += 1

        predictions = model.predict(
            X_validation
        )

        metrics = calculate_metrics(
            y_validation,
            predictions
        )

        # Energy-only configuration is first

        if not selected_groups:

            baseline_mae = metrics["MAE_MW"]

            baseline_results.append({

                "Task": task_name,

                "Model": "Optimized Energy-Only RF",

                **metrics
            })

            expected_mae = best_parameters.loc[
                best_parameters["Task"] == task_name,
                "MAE_MW"
            ].iloc[0]

            if not np.isclose(
                baseline_mae,
                expected_mae,
                atol=0.0001,
                rtol=0
            ):

                raise ValueError(
                    "Energy-only baseline does not "
                    "match Step 65."
                )

        improvement = (

            100 *

            (baseline_mae - metrics["MAE_MW"])

            / baseline_mae
        )

        result = {

            "Task": task_name,

            "Trial": trial,

            "Configuration": configuration,

            "Number_of_Features": len(features),

            "Features": json.dumps(features),

            **dict(zip(group_names, flags)),

            **metrics,

            "MAE_Improvement_Percent": improvement,

            "Training_Time_Seconds": training_time
        }

        task_results.append(result)

        all_results.append(result)

        # ------------------------------------------
        # Save progress
        # ------------------------------------------

        pd.DataFrame(all_results).to_csv(

            OUTPUT_DIR /
            "rf_feature_selection_results.csv",

            index=False
        )

        # ------------------------------------------
        # Record best model
        # ------------------------------------------

        if metrics["MAE_MW"] < best_mae:

            best_mae = metrics["MAE_MW"]

            best_model = model

            best_features = features.copy()

            best_configuration = configuration

            print(f"\nNEW BEST {task_name.upper()}")

            print(
                f"Trial: {trial}/{len(combinations)}"
            )

            print("Configuration:", configuration)

            print("Features:", len(features))

            print(f"MAE: {best_mae:.4f} MW")

            print(
                f"Improvement: {improvement:.4f}%",
                flush=True
            )

        if trial % 10 == 0 or trial == len(combinations):

            print(

                f"{task_name} progress: "
                f"{trial}/{len(combinations)}"

                f" | Best MAE: {best_mae:.4f}"

                f" | Elapsed: "
                f"{(perf_counter() - experiment_start)/60:.2f}"
                " min",

                flush=True
            )

    # ==============================================
    # 7. IDENTIFY BEST FEATURE CONFIGURATION
    # ==============================================

    task_df = pd.DataFrame(task_results)

    task_df = task_df.sort_values(

        ["MAE_MW", "Trial"]
    )

    best = task_df.iloc[0]

    best_results.append(best.to_dict())

    print(
        f"\n===== BEST {task_name.upper()} CONFIGURATION ====="
    )

    print(best.to_string())

    print("\nSelected features:")

    for feature in best_features:

        print(feature)

    task_df.head(20).to_csv(

        OUTPUT_DIR /
        f"rf_{prefix}_top_20_feature_configurations.csv",

        index=False
    )

    # ==============================================
    # 8. FEATURE IMPORTANCE
    # ==============================================

    importance_df = pd.DataFrame({

        "Task": task_name,

        "Feature": best_features,

        "Importance":
            best_model.feature_importances_
    })

    importance_df = importance_df.sort_values(

        "Importance",
        ascending=False
    )

    all_importances.append(importance_df)

    print("\n===== FEATURE IMPORTANCE =====")

    print(
        importance_df.round(6).to_string(
            index=False
        )
    )

    # ----------------------------------------------
    # Feature importance plot
    # ----------------------------------------------

    plot_df = importance_df.sort_values(
        "Importance"
    )

    plt.figure(figsize=(10, 7))

    plt.barh(
        plot_df["Feature"],
        plot_df["Importance"]
    )

    plt.xlabel("Impurity-based feature importance")

    plt.title(
        f"{task_name} - Best RF Feature Configuration"
    )

    plt.tight_layout()

    plt.savefig(

        OUTPUT_DIR /
        f"rf_{prefix}_feature_importance.png",

        dpi=300
    )

    plt.close()

    # ----------------------------------------------
    # Top 20 feature configurations plot
    # ----------------------------------------------

    top20 = task_df.head(20)

    plt.figure(figsize=(10, 9))

    plt.barh(

        top20["Configuration"][::-1],

        top20["MAE_MW"][::-1]
    )

    plt.axvline(

        baseline_mae,

        linestyle="--",

        label="Optimized energy-only RF"
    )

    plt.xlabel("Validation MAE (MW)")

    plt.title(
        f"{task_name} - Top 20 Feature Configurations"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(

        OUTPUT_DIR /
        f"rf_{prefix}_top_20_features.png",

        dpi=300
    )

    plt.close()


# ==================================================
# 9. SAVE BEST FEATURE CONFIGURATIONS
# ==================================================

results_df = pd.DataFrame(all_results)

best_df = pd.DataFrame(best_results)

best_df.to_csv(

    OUTPUT_DIR /
    "rf_best_feature_configurations.csv",

    index=False
)

pd.concat(
    all_importances,
    ignore_index=True
).to_csv(

    OUTPUT_DIR /
    "rf_selected_feature_importance.csv",

    index=False
)


# ==================================================
# 10. MATCHED FEATURE-GROUP COMPARISONS
# ==================================================

impact_results = []

for task_name, task_info in TASKS.items():

    group_names = list(
        task_info["groups"].keys()
    )

    task_df = results_df.loc[

        results_df["Task"] == task_name
    ]

    for group in group_names:

        other_groups = [

            name for name in group_names

            if name != group
        ]

        without_group = task_df.loc[

            task_df[group] == False
        ]

        with_group = task_df.loc[

            task_df[group] == True
        ]

        matched = without_group.merge(

            with_group,

            on=other_groups,

            suffixes=("_Without", "_With"),

            validate="one_to_one"
        )

        for _, row in matched.iterrows():

            mae_without = row["MAE_MW_Without"]

            mae_with = row["MAE_MW_With"]

            improvement = (

                100 *

                (mae_without - mae_with)

                / mae_without
            )

            impact_results.append({

                "Task": task_name,

                "Feature_Group": group,

                "Configuration_Without":
                    row["Configuration_Without"],

                "Configuration_With":
                    row["Configuration_With"],

                "MAE_Without": mae_without,

                "MAE_With": mae_with,

                "MAE_Improvement_Percent":
                    improvement,

                "Improved": improvement > 0
            })

impact_df = pd.DataFrame(impact_results)

impact_df.to_csv(

    OUTPUT_DIR /
    "rf_feature_group_impact.csv",

    index=False
)

impact_summary = impact_df.groupby(

    ["Task", "Feature_Group"]

).agg(

    Comparisons=(
        "Improved", "count"
    ),

    Improved=(
        "Improved", "sum"
    ),

    Average_Improvement_Percent=(
        "MAE_Improvement_Percent", "mean"
    ),

    Best_Improvement_Percent=(
        "MAE_Improvement_Percent", "max"
    ),

    Worst_Improvement_Percent=(
        "MAE_Improvement_Percent", "min"
    )

).reset_index()

impact_summary.to_csv(

    OUTPUT_DIR /
    "rf_feature_group_impact_summary.csv",

    index=False
)


# ==================================================
# 11. FINAL VALIDATION COMPARISON
# ==================================================

comparison = pd.DataFrame(baseline_results)

for _, row in best_df.iterrows():

    comparison = pd.concat([

        comparison,

        pd.DataFrame([{

            "Task": row["Task"],

            "Model": "RF With Selected Features",

            "MAE_MW": row["MAE_MW"],

            "RMSE_MW": row["RMSE_MW"],

            "R2": row["R2"],

            "NMAE_Percent":
                row["NMAE_Percent"]
        }])

    ], ignore_index=True)

comparison = comparison.sort_values(

    ["Task", "MAE_MW"]
)

comparison.to_csv(

    OUTPUT_DIR /
    "rf_feature_selection_comparison.csv",

    index=False
)


# ==================================================
# 12. PRINT FINAL RESULTS
# ==================================================

print("\n===== BEST FEATURE CONFIGURATIONS =====")

print(

    best_df[[

        "Task",

        "Configuration",

        "Number_of_Features",

        "MAE_MW",

        "RMSE_MW",

        "R2",

        "NMAE_Percent",

        "MAE_Improvement_Percent"

    ]].round(4).to_string(index=False)
)

print("\n===== FEATURE GROUP IMPACT SUMMARY =====")

print(

    impact_summary.round(4).to_string(
        index=False
    )
)

print("\n===== FINAL VALIDATION COMPARISON =====")

print(

    comparison.round(4).to_string(
        index=False
    )
)

print("\n===== EXPERIMENT SUMMARY =====")

print("Random Forest fits:", total_fits)

print("Feature configurations:", len(results_df))

print("Matched feature comparisons:", len(impact_df))

print(

    "Total model training time:",

    round(
        results_df["Training_Time_Seconds"].sum()/60,
        2
    ),

    "minutes"
)

print(

    "Total experiment duration:",

    round(
        (perf_counter() - experiment_start)/60,
        2
    ),

    "minutes"
)

print("Results directory:", OUTPUT_DIR)

print("\nSTEP 66 COMPLETED")
