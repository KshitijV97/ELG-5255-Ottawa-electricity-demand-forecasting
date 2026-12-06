
from pathlib import Path
from time import perf_counter
from itertools import product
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

OUTPUT_DIR = (
    PROCESSED_DIR / "hyperparameter_optimization"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SUFFIX = "_population_holidays_solar_hc_wind"

RESULTS_FILE = (
    OUTPUT_DIR / "rf_simultaneous_grid_results.csv"
)

# ==================================================
# 2. ENERGY-ONLY FEATURES AND SEARCH SPACE
# ==================================================

TASKS = {

    "Hourly": {

        "features": [
            "Demand_t",
            "Demand_t_minus_1",
            "Demand_t_minus_24",
            "Demand_t_minus_168"
        ],

        "target": "Target_Next_Hour",

        "baseline": "Demand_t",

        "grid": {

            "n_estimators": [ 300 ],

            "max_depth": [
                6, 8, 10, 12, 15
            ],

            "min_samples_leaf": [
                4, 8, 12, 16, 24, 32
            ],

            "max_features": [
                2, 3, 4
            ],

            "min_samples_split": [
                2, 20, 40, 60, 80
            ]
        }
    },

    "Daily": {

        "features": [
            "Baseload_d",
            "Baseload_d_minus_1",
            "Baseload_d_minus_7"
        ],

        "target": "Target_Next_Day_Baseload",

        "baseline": "Baseload_d",

        "grid": {

"n_estimators": [300],

            "max_depth": [
                2, 3, 4, 5, 6
            ],

            "min_samples_leaf": [
                8, 16, 32, 48, 64
            ],

            "max_features": [
                1, 2, 3
            ],

            "min_samples_split": [
                2, 20, 40, 60, 80
            ]
        }
    }
}

# ==================================================
# 3. ORIGINAL RANDOM FOREST PARAMETERS
# ==================================================

BASE_PARAMETERS = {

    "n_estimators": 100,

    "max_depth": 15,

    "min_samples_leaf": 2,

    "min_samples_split": 2,

    "max_features": 1.0,

    "random_state": 42,

    "n_jobs": -1
}

# ==================================================
# 4. METRICS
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
# 5. GENERATE NON-REDUNDANT COMBINATIONS
# ==================================================

def generate_combinations(grid):

    names = list(grid.keys())

    combinations = []

    seen = set()

    original_count = 0

    for values in product(*grid.values()):

        original_count += 1

        params = dict(zip(names, values))

        # A split must produce two valid leaves.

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
# 6. CHECKPOINT IDENTIFIER
# ==================================================

def trial_identifier(task_name, params):

    return (
        task_name + "_" +
        json.dumps(params, sort_keys=True)
    )

# ==================================================
# 7. LOAD PREVIOUS RESULTS
# ==================================================

if RESULTS_FILE.exists():

    previous_results = pd.read_csv(RESULTS_FILE)

    completed_trials = set(
        previous_results["Trial_ID"]
    )

    print(
        "Resuming previous experiment."
    )

    print(
        "Previously completed trials:",
        len(completed_trials)
    )

else:

    completed_trials = set()

    print("Starting new experiment.")

# ==================================================
# 8. SAVE EACH TRIAL IMMEDIATELY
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
# 9. CALCULATE EXPERIMENT SIZE
# ==================================================

total_original = 0
total_unique = 0

for task_name, task_info in TASKS.items():

    combinations, original_count = (
        generate_combinations(
            task_info["grid"]
        )
    )

    total_original += original_count

    total_unique += len(combinations)

    print(f"\n{task_name} search space")

    print(
        "Original combinations:",
        original_count
    )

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
# 10. INITIALIZE EXPERIMENT
# ==================================================

experiment_start = perf_counter()

new_trials = 0

baseline_results = []

best_results = []

# ==================================================
# 11. SIMULTANEOUS OPTIMIZATION
# ==================================================

for task_name, task_info in TASKS.items():

    prefix = task_name.lower()

    print(
        f"\n===== {task_name.upper()} TASK ====="
    )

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

    print("Features:", features)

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
    # Original Random Forest baseline
    # ----------------------------------------------

    original_model = RandomForestRegressor(
        **BASE_PARAMETERS
    )

    original_model.fit(X_train, y_train)

    original_predictions = original_model.predict(
        X_validation
    )

    original_metrics = calculate_metrics(
        y_validation,
        original_predictions
    )

    original_mae = original_metrics["MAE_MW"]

    baseline_results.append({

        "Task": task_name,

        "Model": "Original Random Forest",

        **original_metrics
    })

    print(
        "Persistence MAE:",
        round(persistence_metrics["MAE_MW"], 4)
    )

    print(
        "Original RF MAE:",
        round(original_mae, 4)
    )

    # ----------------------------------------------
    # Generate simultaneous combinations
    # ----------------------------------------------

    combinations, original_count = (
        generate_combinations(
            task_info["grid"]
        )
    )

    total_trials = len(combinations)

    best_mae = float("inf")

    if RESULTS_FILE.exists():

        existing = pd.read_csv(RESULTS_FILE)

        existing = existing[
            existing["Task"] == task_name
        ]

        if not existing.empty:

            best_mae = existing["MAE_MW"].min()

    # ----------------------------------------------
    # Grid Search
    # ----------------------------------------------

    for trial_number, params in enumerate(
        combinations,
        start=1
    ):

        trial_id = trial_identifier(
            task_name,
            params
        )

        # Skip previously completed trials

        if trial_id in completed_trials:
            continue

        model_parameters = {

            **params,

            "random_state": 42,

            "n_jobs": -1
        }

        model = RandomForestRegressor(
            **model_parameters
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
            100
            * (original_mae - metrics["MAE_MW"])
            / original_mae
        )

        result = {

            "Trial_ID": trial_id,

            "Task": task_name,

            "Trial": trial_number,

            **params,

            "Effective_Min_Samples_Split": max(
                params["min_samples_split"],
                2 * params["min_samples_leaf"]
            ),

            "Training_Observations": len(train),

            "Validation_Observations": len(validation),

            **metrics,

            "MAE_Improvement_Percent": improvement,

            "Training_Time_Seconds": training_time
        }

        # Save immediately

        save_trial(result)

        completed_trials.add(trial_id)

        new_trials += 1

        # ------------------------------------------
        # Print whenever a new best model is found
        # ------------------------------------------

        if metrics["MAE_MW"] < best_mae:

            best_mae = metrics["MAE_MW"]

            print(
                f"\nNEW BEST {task_name.upper()} MODEL",
                flush=True
            )

            print(
                f"Trial: {trial_number}/{total_trials}"
            )

            print("Parameters:", params)

            print(
                f"MAE: {best_mae:.4f} MW"
            )

            print(
                f"Improvement: {improvement:.4f}%",
                flush=True
            )

        # ------------------------------------------
        # Progress update every 25 trials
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
                f"\n{task_name} progress: "
                f"{trial_number}/{total_trials}"
                f" | Best MAE: {best_mae:.4f}"
                f" | Elapsed: {elapsed / 60:.2f} min"
                f" | Approx. remaining: "
                f"{estimated_remaining / 60:.2f} min",
                flush=True
            )

    # ==============================================
    # 12. IDENTIFY BEST SIMULTANEOUS PARAMETERS
    # ==============================================

    all_results = pd.read_csv(RESULTS_FILE)

    task_results = all_results[
        all_results["Task"] == task_name
    ].copy()

    task_results = task_results.sort_values(
        ["MAE_MW", "RMSE_MW", "Trial"]
    )

    best = task_results.iloc[0]

    best_results.append(best.to_dict())

    print(
        f"\n===== BEST {task_name.upper()} MODEL ====="
    )

    print(
        best.drop("Trial_ID").to_string()
    )

    # ----------------------------------------------
    # Save top 20 configurations
    # ----------------------------------------------

    task_results.head(20).to_csv(

        OUTPUT_DIR /
        f"rf_{prefix}_top_20_configurations.csv",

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
        label="Optimized configurations"
    )

    plt.axhline(
        original_mae,
        linestyle="--",
        label="Original Random Forest"
    )

    plt.xlabel("Configuration rank")

    plt.ylabel("Validation MAE (MW)")

    plt.title(
        f"{task_name} - Top 20 RF Configurations"
    )

    plt.grid(alpha=0.3)

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR /
        f"rf_{prefix}_top_20_configurations.png",
        dpi=300
    )

    plt.close()

    # ----------------------------------------------
    # Plot optimization convergence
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
        original_mae,
        linestyle="--",
        label="Original Random Forest"
    )

    plt.xlabel("Grid Search trial")

    plt.ylabel("Best validation MAE (MW)")

    plt.title(
        f"{task_name} - Grid Search Convergence"
    )

    plt.grid(alpha=0.3)

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR /
        f"rf_{prefix}_optimization_convergence.png",
        dpi=300
    )

    plt.close()

# ==================================================
# 13. SAVE BEST PARAMETERS
# ==================================================

best_df = pd.DataFrame(best_results)

best_df.to_csv(

    OUTPUT_DIR /
    "rf_best_simultaneous_hyperparameters.csv",

    index=False
)

# ==================================================
# 14. FINAL MODEL COMPARISON
# ==================================================

comparison = pd.DataFrame(baseline_results)

# Load individual optimization results from Step 64

individual_file = (
    OUTPUT_DIR /
    "rf_best_individual_hyperparameters.csv"
)

if individual_file.exists():

    individual_df = pd.read_csv(
        individual_file
    )

    for task_name in TASKS:

        subset = individual_df[
            individual_df["Task"] == task_name
        ]

        best_individual = subset.loc[
            subset["MAE_MW"].idxmin()
        ]

        comparison = pd.concat([

            comparison,

            pd.DataFrame([{

                "Task": task_name,

                "Model": "Individually Optimized RF",

                "MAE_MW": best_individual["MAE_MW"],

                "RMSE_MW": best_individual["RMSE_MW"],

                "R2": best_individual["R2"],

                "NMAE_Percent":
                    best_individual["NMAE_Percent"]
            }])

        ], ignore_index=True)

# Add simultaneously optimized models

for _, best in best_df.iterrows():

    comparison = pd.concat([

        comparison,

        pd.DataFrame([{

            "Task": best["Task"],

            "Model": "Simultaneously Optimized RF",

            "MAE_MW": best["MAE_MW"],

            "RMSE_MW": best["RMSE_MW"],

            "R2": best["R2"],

            "NMAE_Percent": best["NMAE_Percent"]
        }])

    ], ignore_index=True)

comparison = comparison.sort_values(
    ["Task", "MAE_MW"]
)

comparison.to_csv(

    OUTPUT_DIR /
    "rf_optimization_final_comparison.csv",

    index=False
)

# ==================================================
# 15. PRINT FINAL RESULTS
# ==================================================

print("\n===== BEST SIMULTANEOUS PARAMETERS =====")

print(

    best_df[[

        "Task",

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
# 16. EXPERIMENT SUMMARY
# ==================================================

elapsed = perf_counter() - experiment_start

all_results = pd.read_csv(RESULTS_FILE)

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

print("\nSTEP 65 COMPLETED")
