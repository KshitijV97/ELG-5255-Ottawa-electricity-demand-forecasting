# FILE PURPOSE (stage 65, simultaneous hyperparameter search): unlike script 33, which changes one hyperparameter at a
# time, this script searches the combinations of several hyperparameters together (a grid search). It is resumable:
# each trial is written to a CSV file as soon as it finishes, so an interrupted run continues where it stopped.
# Model selection uses the 2024 validation year.

from pathlib import Path
from time import perf_counter
# product() builds the Cartesian product of the candidate values, that is every combination of settings.
from itertools import product
# Writes each trial result as one row of a CSV file.
import csv
# Converts a parameter dictionary to a stable text key (used to identify trials).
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
# Section 1: folders and the results file for this search.
# 1. FILE PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"

# Output folder for the search results.
OUTPUT_DIR = (
    PROCESSED_DIR / "hyperparameter_optimization"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SUFFIX = "_population_holidays_solar_hc_wind"

# The CSV file that stores one row per completed trial. It is the checkpoint used for resuming.
RESULTS_FILE = (
    OUTPUT_DIR / "rf_simultaneous_grid_results.csv"
)

# ==================================================
# Section 2: the features and the grid for each task.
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

        # The grid of candidate hyperparameter values for the hourly task. Each task has its own grid, because the two tasks
        # differ in noise and in the amount of training data.
        "grid": {

            # Fixed at 300 trees. More trees reduce variance, so the search holds this fixed and tunes the other settings.
            "n_estimators": [ 300 ],

            # Candidate tree depths, 6 to 15 for the hourly task.
            "max_depth": [
                6, 8, 10, 12, 15
            ],

            # Candidate minimum leaf sizes. Larger leaves give smoother predictions and less overfitting.
            "min_samples_leaf": [
                4, 8, 12, 16, 24, 32
            ],

            # Number of features tried at each split. A smaller number adds randomness and reduces the correlation between trees.
            "max_features": [
                2, 3, 4
            ],

            # Minimum number of samples a node needs before it can be split.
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

        # The grid for the daily task.
        "grid": {

# Fixed at 300 trees for the daily task.
"n_estimators": [300],

            # Shallower trees for the daily task (2 to 6), because the daily training set is much smaller.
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
# Section 3: the default settings, used as the reference.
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
# Section 4: metric calculator, as in script 33.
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
# Section 5: build the grid and remove duplicate settings.
# 5. GENERATE NON-REDUNDANT COMBINATIONS
# ==================================================

# Build the list of unique parameter combinations for one grid.
def generate_combinations(grid):

    # Hyperparameter names, in a fixed order.
    names = list(grid.keys())

    combinations = []

    seen = set()

    original_count = 0

    # Visit every combination of the candidate values.
    for values in product(*grid.values()):

        original_count += 1

        # Pair each name with its value for this combination.
        params = dict(zip(names, values))

        # In scikit-learn a split must leave at least min_samples_leaf rows in each child. A node therefore can only be split if
        # it has at least 2 x min_samples_leaf rows. The effective split threshold is the larger of min_samples_split and
        # 2 x min_samples_leaf.
        # A split must produce two valid leaves.

        # Compute the effective split threshold.
        effective_split = max(
            params["min_samples_split"],
            2 * params["min_samples_leaf"]
        )

        # Key that identifies the behaviour of a setting. Two settings with the same key build the same trees, so only one is
        # kept. The key uses the effective split value rather than the raw min_samples_split.
        key = (
            params["n_estimators"],
            params["max_depth"],
            params["min_samples_leaf"],
            params["max_features"],
            effective_split
        )

        # Skip a combination that behaves the same as one already kept.
        if key in seen:
            continue

        # Record the key.
        seen.add(key)

        # Keep the combination.
        combinations.append(params)

    # Return the unique combinations and the original count, so the number of removed duplicates can be reported.
    return combinations, original_count

# ==================================================
# Section 6: each trial has an identifier made from the task name and its settings.
# 6. CHECKPOINT IDENTIFIER
# ==================================================

# Build the identifier string.
def trial_identifier(task_name, params):

    return (
        task_name + "_" +
        # Serialise the settings with sorted keys, so the same settings always give the same string.
        json.dumps(params, sort_keys=True)
    )

# ==================================================
# Section 7: resume from an earlier run if a results file exists.
# 7. LOAD PREVIOUS RESULTS
# ==================================================

# If the results file already exists, the run resumes.
if RESULTS_FILE.exists():

    previous_results = pd.read_csv(RESULTS_FILE)

    # The identifiers of trials already completed.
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

    # A new run has no completed trials.
    completed_trials = set()

    print("Starting new experiment.")

# ==================================================
# Section 8: append each finished trial to the results file.
# 8. SAVE EACH TRIAL IMMEDIATELY
# ==================================================

# Write one result row to the CSV file.
def save_trial(result):

    # Write the header only once, when the file is new or empty.
    write_header = (
        not RESULTS_FILE.exists()
        or RESULTS_FILE.stat().st_size == 0
    )

    # Open in append mode, so earlier rows are kept.
    with open(
        RESULTS_FILE,
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        # Writer that maps dictionary keys to columns.
        writer = csv.DictWriter(
            file,
            fieldnames=list(result.keys())
        )

        if write_header:
            writer.writeheader()

        # Write the row.
        writer.writerow(result)

# ==================================================
# Section 9: count the trials before running them.
# 9. CALCULATE EXPERIMENT SIZE
# ==================================================

# Total combinations before removing duplicates.
total_original = 0
# Total combinations after removing duplicates.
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

# Totals across both tasks: the original count, the unique count and the number of duplicates removed.
# Duplicates removed in total.
print("\n===== TOTAL EXPERIMENT SIZE =====")

print("Original combinations:", total_original)

print("Unique combinations:", total_unique)

print(
    "Redundant combinations removed:",
    total_original - total_unique
)

# ==================================================
# Section 10: timers and counters.
# 10. INITIALIZE EXPERIMENT
# ==================================================

# Start the timer for the whole experiment.
experiment_start = perf_counter()

# Count of the trials run in this session (not the resumed ones).
new_trials = 0

baseline_results = []

best_results = []

# ==================================================
# Section 11: the grid search, one task at a time.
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
    # The persistence and original-model rows are computed as in script 33.
    # Persistence baseline
    # ----------------------------------------------

    persistence_metrics = calculate_metrics(
        y_validation,
        validation[task_info["baseline"]]
    )

    baseline_results.append({

        "Task": task_name,

        # Label for the persistence row.
        "Model": "Persistence",

        **persistence_metrics
    })

    # ----------------------------------------------
    # The default random forest, the reference for the grid.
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
    # Build the combinations for this task.
    # Generate simultaneous combinations
    # ----------------------------------------------

    combinations, original_count = (
        generate_combinations(
            task_info["grid"]
        )
    )

    # Number of trials for this task.
    total_trials = len(combinations)

    # Start the best-so-far MAE at infinity, so the first trial becomes the best.
    best_mae = float("inf")

    # Look for any completed trials of this task in the results file.
    if RESULTS_FILE.exists():

        # Read the existing results.
        existing = pd.read_csv(RESULTS_FILE)

        # Keep only the rows for this task.
        existing = existing[
            existing["Task"] == task_name
        ]

        # If earlier runs already completed trials for this task, start the best-so-far value from the best of them, so that the
        # "new best" messages are correct after a resume.
        if not existing.empty:

            # Lowest validation MAE recorded so far for this task.
            best_mae = existing["MAE_MW"].min()

    # Section 11 (continued): the grid search. Trials are visited in order. Each trial is trained, scored, saved, and
    # then the loop moves on, so a crash loses at most one trial.
    # ----------------------------------------------
    # Grid Search
    # ----------------------------------------------

    # Loop over the unique combinations. enumerate with start=1 numbers the trials from 1.
    for trial_number, params in enumerate(
        combinations,
        start=1
    ):

        # Identifier of this trial, used to check whether it was already completed.
        trial_id = trial_identifier(
            task_name,
            params
        )

        # Skip previously completed trials

        # If the trial already has a row in the results file, skip it. This is what makes the search resumable.
        if trial_id in completed_trials:
            continue

        # The settings for this trial: the grid values plus the fixed random seed and the use of all CPU cores.
        model_parameters = {

            **params,

            "random_state": 42,

            "n_jobs": -1
        }

        # Build and fit the forest with this combination of settings.
        model = RandomForestRegressor(
            **model_parameters
        )

        start_time = perf_counter()

        model.fit(X_train, y_train)

        # Training time of this trial in seconds.
        training_time = (
            perf_counter() - start_time
        )

        # Predictions on the 2024 validation year.
        predictions = model.predict(
            X_validation
        )

        metrics = calculate_metrics(
            y_validation,
            predictions
        )

        # Improvement over the original (default) random forest, in percent. Positive means better than the default.
        improvement = (
            100
            * (original_mae - metrics["MAE_MW"])
            / original_mae
        )

        # Record of this trial, including the settings, the effective split threshold, the metrics and the timing.
        result = {

            "Trial_ID": trial_id,

            "Task": task_name,

            "Trial": trial_number,

            **params,

            # Store the effective minimum split threshold, so that it is clear which of the duplicate-prone settings was actually
            # used.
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

        # Write the trial to the CSV file now, before moving on.
        # Save immediately

        # Append the row to the results file.
        save_trial(result)

        # Mark the trial as completed in memory, so it is not repeated in this session.
        completed_trials.add(trial_id)

        # Count this trial as new in this session.
        new_trials += 1

        # ------------------------------------------
        # Report every time the best validation MAE improves, so the progress of the search is visible.
        # Print whenever a new best model is found
        # ------------------------------------------

        # Compare with the best validation MAE so far.
        if metrics["MAE_MW"] < best_mae:

            # Update the best-so-far value.
            best_mae = metrics["MAE_MW"]

            print(
                # Print a header for the new best model.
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
        # Every 25 trials, and at the last trial, print a progress line with the best MAE so far and a time estimate.
        # Progress update every 25 trials
        # ------------------------------------------

        if (
            # The remainder operator: true when the trial number is a multiple of 25.
            trial_number % 25 == 0
            or trial_number == total_trials
        ):

            # Time spent in this session so far.
            elapsed = (
                perf_counter() - experiment_start
            )

            # Average time per trial in this session. It is used to estimate how long the remaining trials will take.
            average_time = elapsed / new_trials

            # Number of unique trials that are still not completed (never below zero).
            remaining = max(
                0,
                total_unique - len(completed_trials)
            )

            # Estimated remaining time: average time per trial x remaining trials. It is an estimate, because trial times vary.
            estimated_remaining = (
                average_time * remaining
            )

            print(
                # Print the progress line.
                f"\n{task_name} progress: "
                f"{trial_number}/{total_trials}"
                f" | Best MAE: {best_mae:.4f}"
                f" | Elapsed: {elapsed / 60:.2f} min"
                f" | Approx. remaining: "
                f"{estimated_remaining / 60:.2f} min",
                flush=True
            )

    # ==============================================
    # Section 12: select the best configuration for this task from the results file. The results file is read again, so
    # that trials from earlier runs are included.
    # 12. IDENTIFY BEST SIMULTANEOUS PARAMETERS
    # ==============================================

    # Load all completed trials for all tasks.
    all_results = pd.read_csv(RESULTS_FILE)

    # Keep the trials of this task.
    task_results = all_results[
        all_results["Task"] == task_name
    ].copy()

    # Sort by validation MAE. Ties are broken by RMSE and then by the trial number, so the choice is deterministic.
    task_results = task_results.sort_values(
        ["MAE_MW", "RMSE_MW", "Trial"]
    )

    # The first row after sorting is the best trial.
    best = task_results.iloc[0]

    # Store it for the final comparison.
    best_results.append(best.to_dict())

    print(
        # Print the header for the best model.
        f"\n===== BEST {task_name.upper()} MODEL ====="
    )

    print(
        # Print the best configuration and its results (without the identifier).
        best.drop("Trial_ID").to_string()
    )

    # ----------------------------------------------
    # Save top 20 configurations
    # ----------------------------------------------

    # Save the top 20 configurations for this task.
    task_results.head(20).to_csv(

        OUTPUT_DIR /
        f"rf_{prefix}_top_20_configurations.csv",

        index=False
    )

    # ----------------------------------------------
    # Section 12b: plot the MAE of the top 20 configurations, ranked from best to worst. The dashed line is the default model.
    # Plot top 20 configurations
    # ----------------------------------------------

    # The top 20 rows.
    top20 = task_results.head(20)

    # Create the figure.
    plt.figure(figsize=(10, 5))

    # Validation MAE of each of the 20 configurations, by rank.
    plt.plot(
        range(1, len(top20) + 1),
        top20["MAE_MW"],
        marker="o",
        label="Optimized configurations"
    )

    # Reference line for the default model.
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

    # Save the top-20 figure.
    plt.savefig(
        OUTPUT_DIR /
        f"rf_{prefix}_top_20_configurations.png",
        dpi=300
    )

    plt.close()

    # ----------------------------------------------
    # Section 12c: a convergence plot. It shows the best validation MAE found so far as the search proceeds, in the order the
    # trials were run.
    # Plot optimization convergence
    # ----------------------------------------------

    # Sort the trials by trial number (the order in which they were run).
    chronological = task_results.sort_values(
        "Trial"
    )

    plt.figure(figsize=(10, 5))

    # The convergence curve. chronological["MAE_MW"].cummin() gives the running minimum: the best MAE found up to each
    # trial. The curve can only go down, and a flat section means that no better configuration was found for a while.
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

    # Save the convergence figure.
    plt.savefig(
        OUTPUT_DIR /
        f"rf_{prefix}_optimization_convergence.png",
        dpi=300
    )

    plt.close()

# ==================================================
# Section 13: save the best configuration of each task.
# 13. SAVE BEST PARAMETERS
# ==================================================

# Convert the best rows to a table.
best_df = pd.DataFrame(best_results)

# Write the table to CSV.
best_df.to_csv(

    OUTPUT_DIR /
    "rf_best_simultaneous_hyperparameters.csv",

    index=False
)

# ==================================================
# Section 14: compare the four models for each task on the validation year: the persistence baseline, the default
# forest, the best individually optimised forest (script 33) and the best simultaneously optimised forest (this script).
# 14. FINAL MODEL COMPARISON
# ==================================================

# Start the table with the persistence and default-forest rows.
comparison = pd.DataFrame(baseline_results)

# Load the one-at-a-time results from script 33 (stored in the same output folder).
# Load individual optimization results from Step 64

# Path of the one-at-a-time best-parameters file.
individual_file = (
    OUTPUT_DIR /
    "rf_best_individual_hyperparameters.csv"
)

# Only add the one-at-a-time rows if that file exists.
if individual_file.exists():

    individual_df = pd.read_csv(
        individual_file
    )

    for task_name in TASKS:

        subset = individual_df[
            individual_df["Task"] == task_name
        ]

        # Row with the lowest validation MAE among the individually tuned settings for this task.
        best_individual = subset.loc[
            subset["MAE_MW"].idxmin()
        ]

        # Append the individually optimised row. pd.concat stacks the rows; ignore_index renumbers them.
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

# Append the simultaneously optimised row for each task.
# Add simultaneously optimized models

# Loop over the best rows (one per task). The underscore discards the index.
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

# Sort the comparison by task and then by MAE.
comparison = comparison.sort_values(
    ["Task", "MAE_MW"]
)

# Save the comparison.
comparison.to_csv(

    OUTPUT_DIR /
    "rf_optimization_final_comparison.csv",

    index=False
)

# ==================================================
# Section 15: print the final results.
# 15. PRINT FINAL RESULTS
# ==================================================

# Header for the best settings.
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

# Header for the final comparison.
print("\n===== FINAL VALIDATION COMPARISON =====")

print(
    comparison.round(4).to_string(index=False)
)

# ==================================================
# Section 16: timing and counts. Note that the training time is the sum of the individual fit times, not the wall-clock
# time of the search.
# 16. EXPERIMENT SUMMARY
# ==================================================

# Total wall-clock time of this session.
elapsed = perf_counter() - experiment_start

# Reload the results to count every completed trial, including ones from earlier sessions.
all_results = pd.read_csv(RESULTS_FILE)

# Header for the summary.
print("\n===== EXPERIMENT SUMMARY =====")

# Number of combinations before removing duplicates.
print("Original search space:", total_original)

# Number of unique combinations.
print("Non-redundant search space:", total_unique)

# Total number of completed trials recorded in the file.
print("Completed trials:", len(all_results))

# Number of trials run in this session.
print("New trials this session:", new_trials)

print(
    # Sum of the recorded fit times, in minutes.
    "Total recorded model training time:",
    round(
        all_results["Training_Time_Seconds"].sum()
        / 60,
        2
    ),
    "minutes"
)

print(
    # Wall-clock time of this session, in minutes.
    "Current session duration:",
    round(elapsed / 60, 2),
    "minutes"
)

# Where the outputs are saved.
print("Results directory:", OUTPUT_DIR)

# Completion message.
print("\nSTEP 65 COMPLETED")
