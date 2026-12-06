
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

PREVIOUS_SELECTION_DIR = (
    PROCESSED_DIR / "rf_feature_selection"
)

REOPTIMIZATION_DIR = (
    PROCESSED_DIR / "rf_selected_features_optimization"
)

OUTPUT_DIR = (
    PROCESSED_DIR / "rf_final_feature_selection"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SUFFIX = "_population_holidays_solar_hc_wind"

PARAMETERS_FILE = (
    REOPTIMIZATION_DIR /
    "rf_best_reoptimized_hyperparameters.csv"
)

PREVIOUS_RESULTS_FILE = (
    PREVIOUS_SELECTION_DIR /
    "rf_feature_selection_results.csv"
)


# ==================================================
# 2. LOAD REOPTIMIZED HYPERPARAMETERS
# ==================================================

best_parameters = pd.read_csv(PARAMETERS_FILE)

previous_results = pd.read_csv(
    PREVIOUS_RESULTS_FILE
)

RF_PARAMETERS = {}

for task in ["Hourly", "Daily"]:

    row = best_parameters.loc[
        best_parameters["Task"] == task
    ].iloc[0]

    # CSV stores Python None as NaN.
    # Convert it back to None for scikit-learn.

    max_depth = (

        None

        if pd.isna(row["max_depth"])

        else int(row["max_depth"])
    )

    RF_PARAMETERS[task] = {

        "n_estimators":
            int(row["n_estimators"]),

        "max_depth": max_depth,

        "min_samples_leaf":
            int(row["min_samples_leaf"]),

        "max_features":
            int(row["max_features"]),

        "min_samples_split":
            int(row["min_samples_split"]),

        "random_state": 42,

        "n_jobs": -1
    }

    print(f"\n{task} reoptimized parameters:")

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

comparison_results = []

total_fits = 0

capped_configurations = 0


# ==================================================
# 6. FINAL FEATURE SELECTION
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

    base_params = RF_PARAMETERS[task_name]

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

    # ----------------------------------------------
    # Retrieve Step 67 reference configuration
    # ----------------------------------------------

    previous_best = best_parameters.loc[

        best_parameters["Task"] == task_name

    ].iloc[0]

    reference_features = json.loads(
        previous_best["Features"]
    )

    reference_configuration = (
        previous_best["Configuration"]
    )

    reference_mae = float(
        previous_best["MAE_MW"]
    )

    print(
        "Step 67 reference configuration:",
        reference_configuration
    )

    print(
        "Step 67 reference MAE:",
        round(reference_mae, 4)
    )

    reference_verified = False

    # ----------------------------------------------
    # Persistence baseline
    # ----------------------------------------------

    persistence_metrics = calculate_metrics(

        y_validation,

        validation[task_info["baseline"]]
    )

    comparison_results.append({

        "Task": task_name,

        "Model": "Persistence",

        **persistence_metrics
    })

    # ----------------------------------------------
    # Generate all feature-group combinations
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

    energy_only_mae = None

    best_mae = float("inf")

    best_model = None

    best_features = None

    # ----------------------------------------------
    # Evaluate every configuration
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

        # ------------------------------------------
        # Keep reoptimized parameters fixed
        # ------------------------------------------

        params = base_params.copy()

        params["max_features"] = min(

            base_params["max_features"],

            len(features)
        )

        max_features_capped = (

            params["max_features"]

            != base_params["max_features"]
        )

        if max_features_capped:

            capped_configurations += 1

            print(

                f"max_features capped at "
                f"{params['max_features']} "
                f"for {configuration}"
            )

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

        # ------------------------------------------
        # Record energy-only model
        # ------------------------------------------

        if not selected_groups:

            energy_only_mae = metrics["MAE_MW"]

            comparison_results.append({

                "Task": task_name,

                "Model":
                    "Energy Only - Reoptimized Parameters",

                **metrics
            })

        # ------------------------------------------
        # Reproduce Step 67 reference model
        # ------------------------------------------

        if features == reference_features:

            if not np.isclose(

                metrics["MAE_MW"],

                reference_mae,

                atol=0.0001,

                rtol=0
            ):

                raise ValueError(

                    f"{task_name}: Step 67 reference "
                    "model could not be reproduced."
                )

            reference_verified = True

            print(

                f"\nStep 67 reference reproduced: "
                f"{metrics['MAE_MW']:.4f} MW"
            )

            comparison_results.append({

                "Task": task_name,

                "Model": "RF Step 3 - Reoptimization",

                **metrics
            })

        # ------------------------------------------
        # Calculate improvements
        # ------------------------------------------

        improvement_energy = (

            100 *

            (energy_only_mae - metrics["MAE_MW"])

            / energy_only_mae
        )

        improvement_reference = (

            100 *

            (reference_mae - metrics["MAE_MW"])

            / reference_mae
        )

        result = {

            "Task": task_name,

            "Trial": trial,

            "Configuration": configuration,

            "Number_of_Features": len(features),

            "Features": json.dumps(features),

            **dict(zip(group_names, flags)),

            **params,

            "Max_Features_Capped":
                max_features_capped,

            **metrics,

            "MAE_Improvement_vs_Energy_Percent":
                improvement_energy,

            "MAE_Improvement_vs_Step67_Percent":
                improvement_reference,

            "Training_Time_Seconds":
                training_time
        }

        task_results.append(result)

        all_results.append(result)

        # ------------------------------------------
        # Save progress
        # ------------------------------------------

        pd.DataFrame(all_results).to_csv(

            OUTPUT_DIR /
            "rf_final_feature_selection_results.csv",

            index=False
        )

        # ------------------------------------------
        # Record best model
        # ------------------------------------------

        if metrics["MAE_MW"] < best_mae:

            best_mae = metrics["MAE_MW"]

            best_model = model

            best_features = features.copy()

            print(f"\nNEW BEST {task_name.upper()}")

            print(
                f"Trial: {trial}/{len(combinations)}"
            )

            print("Configuration:", configuration)

            print("Features:", len(features))

            print(f"MAE: {best_mae:.4f} MW")

            print(

                f"Improvement over Step 67: "
                f"{improvement_reference:.4f}%",

                flush=True
            )

        if (

            trial % 10 == 0

            or trial == len(combinations)
        ):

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
    # 7. IDENTIFY FINAL FEATURE CONFIGURATION
    # ==============================================

    assert reference_verified

    assert len(task_results) == len(combinations)

    task_df = pd.DataFrame(task_results)

    task_df = task_df.sort_values(

        ["MAE_MW", "Trial"]
    )

    best = task_df.iloc[0]

    # The Step 67 reference is included in the search.

    assert best["MAE_MW"] <= reference_mae + 0.0001

    best_results.append(best.to_dict())

    print(

        f"\n===== FINAL BEST {task_name.upper()} "
        "CONFIGURATION ====="
    )

    print(best.to_string())

    print("\nSelected features:")

    for feature in best_features:

        print(feature)

    comparison_results.append({

        "Task": task_name,

        "Model": "RF Step 4 - Final Feature Selection",

        "MAE_MW": best["MAE_MW"],

        "RMSE_MW": best["RMSE_MW"],

        "R2": best["R2"],

        "NMAE_Percent": best["NMAE_Percent"]
    })

    task_df.head(20).to_csv(

        OUTPUT_DIR /
        f"rf_{prefix}_final_top_20_features.csv",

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

    print("\n===== FINAL FEATURE IMPORTANCE =====")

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

        f"{task_name} - Final RF Feature Importance"
    )

    plt.tight_layout()

    plt.savefig(

        OUTPUT_DIR /
        f"rf_{prefix}_final_feature_importance.png",

        dpi=300
    )

    plt.close()

    # ----------------------------------------------
    # Top 20 configurations plot
    # ----------------------------------------------

    top20 = task_df.head(20)

    plt.figure(figsize=(13, 9))

    plt.barh(

        top20["Configuration"][::-1],

        top20["MAE_MW"][::-1]
    )

    plt.axvline(

        reference_mae,

        linestyle="--",

        label="Step 67 reference model"
    )

    plt.xlabel("Validation MAE (MW)")

    plt.title(

        f"{task_name} - Final Top 20 Configurations"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(

        OUTPUT_DIR /
        f"rf_{prefix}_final_top_20_features.png",

        dpi=300
    )

    plt.close()


# ==================================================
# 9. SAVE FINAL FEATURE CONFIGURATIONS
# ==================================================

results_df = pd.DataFrame(all_results)

best_df = pd.DataFrame(best_results)

best_df.to_csv(

    OUTPUT_DIR /
    "rf_final_best_feature_configurations.csv",

    index=False
)

pd.concat(

    all_importances,

    ignore_index=True

).to_csv(

    OUTPUT_DIR /
    "rf_final_selected_feature_importance.csv",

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

                "Max_Features_Without":
                    row["max_features_Without"],

                "Max_Features_With":
                    row["max_features_With"],

                "Identical_Max_Features": (

                    row["max_features_Without"]

                    == row["max_features_With"]
                ),

                "MAE_Improvement_Percent":
                    improvement,

                "Improved": improvement > 0
            })

impact_df = pd.DataFrame(impact_results)

impact_df.to_csv(

    OUTPUT_DIR /
    "rf_final_feature_group_impact.csv",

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

    Identical_Max_Features_Comparisons=(
        "Identical_Max_Features", "sum"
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
    "rf_final_feature_group_impact_summary.csv",

    index=False
)


# ==================================================
# 11. COMPARE STEP 66 AND STEP 68
# ==================================================

# Match identical feature configurations before
# and after hyperparameter reoptimization.

before_after = previous_results.merge(

    results_df,

    on=["Task", "Configuration"],

    suffixes=("_Step66", "_Step68"),

    validate="one_to_one"
)

assert len(before_after) == len(results_df)

assert (

    before_after["Features_Step66"]

    == before_after["Features_Step68"]

).all()

before_after["MAE_Improvement_Percent"] = (

    100 *

    (

        before_after["MAE_MW_Step66"]

        - before_after["MAE_MW_Step68"]
    )

    / before_after["MAE_MW_Step66"]
)

before_after["Improved"] = (

    before_after["MAE_Improvement_Percent"] > 0
)

before_after.to_csv(

    OUTPUT_DIR /
    "rf_feature_selection_before_after_reoptimization.csv",

    index=False
)

reoptimization_summary = before_after.groupby(

    "Task"

).agg(

    Configurations=(
        "Improved", "count"
    ),

    Improved_Configurations=(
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

reoptimization_summary.to_csv(

    OUTPUT_DIR /
    "rf_feature_reoptimization_summary.csv",

    index=False
)


# ==================================================
# 12. FINAL VALIDATION COMPARISON
# ==================================================

comparison = pd.DataFrame(comparison_results)

comparison = comparison.sort_values(

    ["Task", "MAE_MW"]
)

comparison.to_csv(

    OUTPUT_DIR /
    "rf_final_validation_comparison.csv",

    index=False
)


# ==================================================
# 13. OVERALL RANDOM FOREST PROGRESS
# ==================================================

step65 = pd.read_csv(

    PROCESSED_DIR /

    "hyperparameter_optimization" /

    "rf_optimization_final_comparison.csv"
)

step66 = pd.read_csv(

    PREVIOUS_SELECTION_DIR /

    "rf_best_feature_configurations.csv"
)

progress_results = []

for task_name in TASKS:

    original = step65.loc[

        (step65["Task"] == task_name)

        &

        (step65["Model"] == "Original Random Forest")

    ].iloc[0]

    optimized_energy = step65.loc[

        (step65["Task"] == task_name)

        &

        (
            step65["Model"]
            == "Simultaneously Optimized RF"
        )

    ].iloc[0]

    persistence = step65.loc[

        (step65["Task"] == task_name)

        &

        (step65["Model"] == "Persistence")

    ].iloc[0]

    selected = step66.loc[

        step66["Task"] == task_name

    ].iloc[0]

    reoptimized = best_parameters.loc[

        best_parameters["Task"] == task_name

    ].iloc[0]

    final = best_df.loc[

        best_df["Task"] == task_name

    ].iloc[0]

    stages = [

        ("Persistence", persistence),

        ("Original Energy-Only RF", original),

        ("RF Step 1 - Baseline Optimization",
         optimized_energy),

        ("RF Step 2 - Feature Selection",
         selected),

        ("RF Step 3 - Reoptimization",
         reoptimized),

        ("RF Step 4 - Final Feature Selection",
         final)
    ]

    for stage_name, row in stages:

        progress_results.append({

            "Task": task_name,

            "Stage": stage_name,

            "MAE_MW": row["MAE_MW"],

            "RMSE_MW": row["RMSE_MW"],

            "R2": row["R2"],

            "NMAE_Percent": row["NMAE_Percent"],

            "Improvement_vs_Persistence_Percent": (

                100 *

                (persistence["MAE_MW"] - row["MAE_MW"])

                / persistence["MAE_MW"]
            )
        })

    # ----------------------------------------------
    # Plot complete optimization progress
    # ----------------------------------------------

    labels = [

        "Persistence",

        "Original RF",

        "RF Step 1",

        "RF Step 2",

        "RF Step 3",

        "RF Step 4"
    ]

    values = [

        row["MAE_MW"]

        for _, row in stages
    ]

    plt.figure(figsize=(10, 5))

    bars = plt.bar(labels, values)

    plt.bar_label(

        bars,

        fmt="%.2f",

        padding=3
    )

    plt.ylabel("Validation MAE (MW)")

    plt.title(

        f"{task_name} - Complete RF Optimization"
    )

    plt.ylim(0, max(values) * 1.15)

    plt.xticks(rotation=20)

    plt.tight_layout()

    plt.savefig(

        OUTPUT_DIR /
        f"rf_{task_name.lower()}_complete_progress.png",

        dpi=300
    )

    plt.close()

progress_df = pd.DataFrame(progress_results)

progress_df.to_csv(

    OUTPUT_DIR /
    "rf_complete_optimization_progress.csv",

    index=False
)


# ==================================================
# 14. PRINT FINAL RESULTS
# ==================================================

print("\n===== FINAL BEST FEATURE CONFIGURATIONS =====")

print(

    best_df[[

        "Task",

        "Configuration",

        "Number_of_Features",

        "MAE_MW",

        "RMSE_MW",

        "R2",

        "NMAE_Percent",

        "MAE_Improvement_vs_Step67_Percent"

    ]].round(4).to_string(index=False)
)

print("\n===== FINAL FEATURE GROUP IMPACT =====")

print(

    impact_summary.round(4).to_string(

        index=False
    )
)

print("\n===== REOPTIMIZATION IMPACT =====")

print(

    reoptimization_summary.round(4).to_string(

        index=False
    )
)

print("\n===== FINAL VALIDATION COMPARISON =====")

print(

    comparison.round(4).to_string(

        index=False
    )
)

print("\n===== COMPLETE RF OPTIMIZATION PROGRESS =====")

print(

    progress_df.round(4).to_string(

        index=False
    )
)


# ==================================================
# 15. EXPERIMENT SUMMARY
# ==================================================

print("\n===== EXPERIMENT SUMMARY =====")

print("Random Forest fits:", total_fits)

print("Feature configurations:", len(results_df))

print("Matched feature comparisons:", len(impact_df))

print(

    "Before/after reoptimization comparisons:",

    len(before_after)
)

print(

    "Configurations with capped max_features:",

    capped_configurations
)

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

print("\nSTEP 68 COMPLETED")
