
from pathlib import Path
from itertools import product
from time import perf_counter
import csv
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

FEATURE_SELECTION_DIR = (
    PROCESSED_DIR / "rf_feature_selection"
)

OUTPUT_DIR = (
    PROCESSED_DIR / "rf_selected_features_optimization"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SUFFIX = "_population_holidays_solar_hc_wind"

RESULTS_FILE = (
    OUTPUT_DIR / "rf_selected_features_grid_results.csv"
)


# ==================================================
# 2. LOAD PREVIOUS EXPERIMENT RESULTS
# ==================================================

selected_features_df = pd.read_csv(

    FEATURE_SELECTION_DIR /
    "rf_best_feature_configurations.csv"
)

baseline_parameters_df = pd.read_csv(

    OPTIMIZATION_DIR /
    "rf_best_simultaneous_hyperparameters.csv"
)


# ==================================================
# 3. HYPERPARAMETER SEARCH SPACES
# ==================================================

TASKS = {

    "Hourly": {

        "target": "Target_Next_Hour",

        "baseline": "Demand_t",

        "grid": {

            "n_estimators": [300],

            "max_depth": [
                8, 12, 15, 20, 30, None
            ],

            "min_samples_leaf": [
                1, 2, 4, 8, 16
            ],

            "max_features": [
                3, 5, 7, 9
            ],

            "min_samples_split": [
                2, 10, 20, 40, 80
            ]
        }
    },

    "Daily": {

        "target": "Target_Next_Day_Baseload",

        "baseline": "Baseload_d",

        "grid": {

            "n_estimators": [300],

            "max_depth": [
                3, 4, 6, 10, 15, None
            ],

            "min_samples_leaf": [
                1, 2, 4, 8, 16, 32
            ],

            "max_features": [
                3, 5, 7, 9, 11, 13
            ],

            "min_samples_split": [
                2, 10, 20, 40, 80, 120
            ]
        }
    }
}


# ==================================================
# 4. LOAD SELECTED FEATURES AND BASELINE PARAMETERS
# ==================================================

for task_name, task_info in TASKS.items():

    selected = selected_features_df.loc[
        selected_features_df["Task"] == task_name
    ].iloc[0]

    previous = baseline_parameters_df.loc[
        baseline_parameters_df["Task"] == task_name
    ].iloc[0]

    task_info["features"] = json.loads(
        selected["Features"]
    )

    task_info["configuration"] = (
        selected["Configuration"]
    )

    task_info["expected_mae"] = float(
        selected["MAE_MW"]
    )

    task_info["previous_parameters"] = {

        "n_estimators":
            int(previous["n_estimators"]),

        "max_depth":
            int(previous["max_depth"]),

        "min_samples_leaf":
            int(previous["min_samples_leaf"]),

        "max_features":
            int(previous["max_features"]),

        "min_samples_split":
            int(previous["min_samples_split"])
    }

    assert max(
        task_info["grid"]["max_features"]
    ) <= len(task_info["features"])

    print(f"\n===== {task_name.upper()} FEATURES =====")

    print(
        "Configuration:",
        task_info["configuration"]
    )

    print(
        "Number of features:",
        len(task_info["features"])
    )

    for feature in task_info["features"]:

        print(feature)


# ==================================================
# 5. EVALUATION METRICS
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
# 6. GENERATE NON-REDUNDANT COMBINATIONS
# ==================================================

def generate_combinations(grid):

    names = list(grid.keys())

    combinations = []

    seen = set()

    original_count = 0

    for values in product(*grid.values()):

        original_count += 1

        params = dict(zip(names, values))

        effective_split = max(

            params["min_samples_split"],

            2 * params["min_samples_leaf"]
        )

        key = (

            params["n_estimators"],

            params["max_depth"],

            params["min_samples_leaf"],

            params["max_features"],

            effective_split
        )

        if key in seen:

            continue

        seen.add(key)

        combinations.append(params)

    return combinations, original_count


# ==================================================
# 7. CHECKPOINT IDENTIFIERS
# ==================================================

def trial_identifier(task_name, features, params):

    return json.dumps({

        "Task": task_name,

        "Features": features,

        "Parameters": params

    }, sort_keys=True)


# ==================================================
# 8. CALCULATE EXPERIMENT SIZE
# ==================================================

total_original = 0

total_unique = 0

valid_trial_ids = set()

for task_name, task_info in TASKS.items():

    combinations, original_count = (
        generate_combinations(task_info["grid"])
    )

    task_info["combinations"] = combinations

    total_original += original_count

    total_unique += len(combinations)

    for params in combinations:

        valid_trial_ids.add(

            trial_identifier(

                task_name,

                task_info["features"],

                params
            )
        )

    print(f"\n{task_name} search space")

    print("Original combinations:", original_count)

    print(
        "Non-redundant combinations:",
        len(combinations)
    )

    print(
        "Redundant combinations removed:",
        original_count - len(combinations)
    )

print("\n===== TOTAL EXPERIMENT SIZE =====")

print("Original combinations:", total_original)

print("Unique combinations:", total_unique)

print(
    "Redundant combinations removed:",
    total_original - total_unique
)


# ==================================================
# 9. LOAD CHECKPOINT
# ==================================================

completed_trials = set()

if (
    RESULTS_FILE.exists()
    and RESULTS_FILE.stat().st_size > 0
):

    previous_results = pd.read_csv(RESULTS_FILE)

    completed_trials = set(
        previous_results["Trial_ID"]
    )

    unexpected_trials = (
        completed_trials - valid_trial_ids
    )

    if unexpected_trials:

        raise ValueError(

            "Checkpoint contains trials from a "
            "different experiment. Rename or delete "
            "the checkpoint before continuing."
        )

    print("\nResuming previous experiment.")

    print(
        "Previously completed trials:",
        len(completed_trials)
    )

else:

    print("\nStarting new experiment.")


# ==================================================
# 10. SAVE EACH TRIAL IMMEDIATELY
# ==================================================

def save_trial(result):

    write_header = (

        not RESULTS_FILE.exists()

        or RESULTS_FILE.stat().st_size == 0
    )

    with open(

        RESULTS_FILE,

        "a",

        newline="",

        encoding="utf-8"

    ) as file:

        writer = csv.DictWriter(

            file,

            fieldnames=list(result.keys())
        )

        if write_header:

            writer.writeheader()

        writer.writerow(result)


# ==================================================
# 11. INITIALIZE EXPERIMENT
# ==================================================

experiment_start = perf_counter()

new_trials = 0

comparison_results = []

best_results = []


# ==================================================
# 12. SIMULTANEOUS HYPERPARAMETER REOPTIMIZATION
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

    features = task_info["features"]

    target = task_info["target"]

    X_train = train[features]

    y_train = train[target]

    X_validation = validation[features]

    y_validation = validation[target]

    # ----------------------------------------------
    # Verify data
    # ----------------------------------------------

    assert not X_train.isna().any().any()

    assert not X_validation.isna().any().any()

    assert not y_train.isna().any()

    assert not y_validation.isna().any()

    assert pd.to_datetime(

        train["Target_Date"]

    ).dt.year.isin(

        [2020, 2021, 2022, 2023]

    ).all()

    assert pd.to_datetime(

        validation["Target_Date"]

    ).dt.year.eq(2024).all()

    print("Training observations:", len(train))

    print(
        "Validation observations:",
        len(validation)
    )

    print("Selected features:", len(features))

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
    # Reproduce Step 66 model
    # ----------------------------------------------

    previous_model = RandomForestRegressor(

        **task_info["previous_parameters"],

        random_state=42,

        n_jobs=-1
    )

    previous_model.fit(X_train, y_train)

    previous_predictions = previous_model.predict(
        X_validation
    )

    previous_metrics = calculate_metrics(

        y_validation,

        previous_predictions
    )

    previous_mae = previous_metrics["MAE_MW"]

    if not np.isclose(

        previous_mae,

        task_info["expected_mae"],

        atol=0.0001,

        rtol=0
    ):

        raise ValueError(

            f"{task_name}: Step 66 baseline "
            "could not be reproduced."
        )

    print(
        "Step 66 baseline reproduced:",
        round(previous_mae, 4)
    )

    comparison_results.append({

        "Task": task_name,

        "Model": "RF Before Reoptimization",

        **previous_metrics
    })

    # ----------------------------------------------
    # Initialize grid search
    # ----------------------------------------------

    combinations = task_info["combinations"]

    total_trials = len(combinations)

    best_mae = float("inf")

    if completed_trials:

        existing = pd.read_csv(RESULTS_FILE)

        existing = existing.loc[
            existing["Task"] == task_name
        ]

        if not existing.empty:

            best_mae = existing["MAE_MW"].min()

    # ----------------------------------------------
    # Evaluate hyperparameter combinations
    # ----------------------------------------------

    for trial_number, params in enumerate(

        combinations,

        start=1
    ):

        trial_id = trial_identifier(

            task_name,

            features,

            params
        )

        if trial_id in completed_trials:

            continue

        model = RandomForestRegressor(

            **params,

            random_state=42,

            n_jobs=-1
        )

        start_time = perf_counter()

        model.fit(X_train, y_train)

        training_time = (

            perf_counter() - start_time
        )

        predictions = model.predict(
            X_validation
        )

        metrics = calculate_metrics(

            y_validation,

            predictions
        )

        improvement = (

            100 *

            (previous_mae - metrics["MAE_MW"])

            / previous_mae
        )

        result = {

            "Trial_ID": trial_id,

            "Task": task_name,

            "Trial": trial_number,

            "Configuration":
                task_info["configuration"],

            "Number_of_Features": len(features),

            "Features": json.dumps(features),

            **params,

            "Effective_Min_Samples_Split": max(

                params["min_samples_split"],

                2 * params["min_samples_leaf"]
            ),

            "Training_Observations": len(train),

            "Validation_Observations":
                len(validation),

            **metrics,

            "MAE_Improvement_Percent":
                improvement,

            "Training_Time_Seconds":
                training_time
        }

        save_trial(result)

        completed_trials.add(trial_id)

        new_trials += 1

        # ------------------------------------------
        # Print new best model
        # ------------------------------------------

        if metrics["MAE_MW"] < best_mae:

            best_mae = metrics["MAE_MW"]

            print(f"\nNEW BEST {task_name.upper()}")

            print(
                f"Trial: {trial_number}/{total_trials}"
            )

            print("Parameters:", params)

            print(f"MAE: {best_mae:.4f} MW")

            print(

                f"Improvement over Step 66: "
                f"{improvement:.4f}%",

                flush=True
            )

        # ------------------------------------------
        # Progress reporting
        # ------------------------------------------

        if (

            trial_number % 25 == 0

            or trial_number == total_trials
        ):

            elapsed = (
                perf_counter() - experiment_start
            )

            average_time = elapsed / new_trials

            remaining = max(

                0,

                total_unique - len(completed_trials)
            )

            estimated_remaining = (

                average_time * remaining
            )

            print(

                f"{task_name} progress: "
                f"{trial_number}/{total_trials}"

                f" | Best MAE: {best_mae:.4f}"

                f" | Elapsed: {elapsed/60:.2f} min"

                f" | Approx. remaining: "
                f"{estimated_remaining/60:.2f} min",

                flush=True
            )

    # ==============================================
    # 13. SELECT BEST HYPERPARAMETERS
    # ==============================================

    all_results = pd.read_csv(RESULTS_FILE)

    task_results = all_results.loc[

        all_results["Task"] == task_name

    ].copy()

    assert len(task_results) == total_trials

    task_results = task_results.sort_values(

        ["MAE_MW", "RMSE_MW", "Trial"]
    )

    best = task_results.iloc[0]

    # Previous configuration is included in the grid.

    assert best["MAE_MW"] <= previous_mae + 0.0001

    best_results.append(best.to_dict())

    print(
        f"\n===== BEST {task_name.upper()} MODEL ====="
    )

    print(
        best.drop("Trial_ID").to_string()
    )

    comparison_results.append({

        "Task": task_name,

        "Model": "RF After Reoptimization",

        "MAE_MW": best["MAE_MW"],

        "RMSE_MW": best["RMSE_MW"],

        "R2": best["R2"],

        "NMAE_Percent": best["NMAE_Percent"]
    })

    # ----------------------------------------------
    # Save top 20 configurations
    # ----------------------------------------------

    task_results.head(20).to_csv(

        OUTPUT_DIR /
        f"rf_{prefix}_reoptimized_top_20.csv",

        index=False
    )

    # ----------------------------------------------
    # Plot top 20 configurations
    # ----------------------------------------------

    top20 = task_results.head(20)

    plt.figure(figsize=(10, 5))

    plt.plot(

        range(1, len(top20) + 1),

        top20["MAE_MW"],

        marker="o",

        label="Reoptimized configurations"
    )

    plt.axhline(

        previous_mae,

        linestyle="--",

        label="Step 66 Random Forest"
    )

    plt.xlabel("Configuration rank")

    plt.ylabel("Validation MAE (MW)")

    plt.title(
        f"{task_name} - Top 20 Reoptimized Models"
    )

    plt.grid(alpha=0.3)

    plt.legend()

    plt.tight_layout()

    plt.savefig(

        OUTPUT_DIR /
        f"rf_{prefix}_reoptimized_top_20.png",

        dpi=300
    )

    plt.close()

    # ----------------------------------------------
    # Plot grid search convergence
    # ----------------------------------------------

    chronological = task_results.sort_values(
        "Trial"
    )

    plt.figure(figsize=(10, 5))

    plt.plot(

        chronological["Trial"],

        chronological["MAE_MW"].cummin(),

        linewidth=2,

        label="Best MAE found"
    )

    plt.axhline(

        previous_mae,

        linestyle="--",

        label="Step 66 Random Forest"
    )

    plt.xlabel("Grid search trial")

    plt.ylabel("Best validation MAE (MW)")

    plt.title(
        f"{task_name} - Reoptimization Convergence"
    )

    plt.grid(alpha=0.3)

    plt.legend()

    plt.tight_layout()

    plt.savefig(

        OUTPUT_DIR /
        f"rf_{prefix}_reoptimization_convergence.png",

        dpi=300
    )

    plt.close()

    # ----------------------------------------------
    # Plot individual hyperparameter profiles
    # ----------------------------------------------

    parameters_to_plot = [

        "max_depth",

        "min_samples_leaf",

        "max_features",

        "min_samples_split"
    ]

    for parameter in parameters_to_plot:

        plot_data = task_results.copy()

        if parameter == "max_depth":

            plot_data[parameter] = (
                plot_data[parameter].fillna(np.inf)
            )

        profile = plot_data.groupby(

            parameter

        )["MAE_MW"].min().sort_index()

        labels = [

            "None" if np.isinf(value)

            else str(int(value))

            for value in profile.index
        ]

        plt.figure(figsize=(8, 5))

        plt.plot(

            labels,

            profile.values,

            marker="o"
        )

        plt.axhline(

            previous_mae,

            linestyle="--",

            label="Step 66 Random Forest"
        )

        plt.xlabel(parameter)

        plt.ylabel("Minimum validation MAE (MW)")

        plt.title(
            f"{task_name} - {parameter} Profile"
        )

        plt.grid(alpha=0.3)

        plt.legend()

        plt.tight_layout()

        plt.savefig(

            OUTPUT_DIR /
            f"rf_{prefix}_{parameter}_profile.png",

            dpi=300
        )

        plt.close()


# ==================================================
# 14. SAVE BEST REOPTIMIZED PARAMETERS
# ==================================================

best_df = pd.DataFrame(best_results)

best_df.to_csv(

    OUTPUT_DIR /
    "rf_best_reoptimized_hyperparameters.csv",

    index=False
)


# ==================================================
# 15. FINAL MODEL COMPARISON
# ==================================================

comparison = pd.DataFrame(comparison_results)

comparison = comparison.sort_values(

    ["Task", "MAE_MW"]
)

comparison.to_csv(

    OUTPUT_DIR /
    "rf_reoptimization_final_comparison.csv",

    index=False
)


# ==================================================
# 16. PRINT FINAL RESULTS
# ==================================================

print("\n===== BEST REOPTIMIZED PARAMETERS =====")

print(

    best_df[[

        "Task",

        "Number_of_Features",

        "n_estimators",

        "max_depth",

        "min_samples_leaf",

        "max_features",

        "min_samples_split",

        "MAE_MW",

        "RMSE_MW",

        "R2",

        "NMAE_Percent",

        "MAE_Improvement_Percent"

    ]].round(4).to_string(index=False)
)

print("\n===== FINAL VALIDATION COMPARISON =====")

print(

    comparison.round(4).to_string(index=False)
)


# ==================================================
# 17. EXPERIMENT SUMMARY
# ==================================================

all_results = pd.read_csv(RESULTS_FILE)

elapsed = perf_counter() - experiment_start

print("\n===== EXPERIMENT SUMMARY =====")

print("Original search space:", total_original)

print("Non-redundant search space:", total_unique)

print("Completed trials:", len(all_results))

print("New trials this session:", new_trials)

print(

    "Total recorded model training time:",

    round(

        all_results["Training_Time_Seconds"].sum()
        / 60,

        2
    ),

    "minutes"
)

print(

    "Current session duration:",

    round(elapsed / 60, 2),

    "minutes"
)

print("Results directory:", OUTPUT_DIR)

print("\nSTEP 67 COMPLETED")
