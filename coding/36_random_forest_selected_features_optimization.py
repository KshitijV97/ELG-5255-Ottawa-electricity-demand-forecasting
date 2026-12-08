# FILE PURPOSE (stage 67, hyperparameter reoptimisation on the selected features): after script 35 chose the feature set
# for each task, this script searches the random-forest hyperparameters again for that feature set only. It uses a full
# grid, removes duplicate settings, and saves every trial to a checkpoint so that an interrupted run can resume. The
# selection is by validation MAE (2024). The test year is not used.
# Standard library: Path for file paths, product() to build the Cartesian product of the grid, perf_counter for timing,
# csv for the checkpoint file and json for storing lists as text.

from pathlib import Path
# product() produces every combination of the grid values, the Cartesian product of the lists.
from itertools import product
from time import perf_counter
# Used to append one row at a time to the checkpoint file.
import csv
import json

import pandas as pd
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
# Regression metrics: MAE, mean squared error (for RMSE) and R2.
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ==================================================
# Section 1: folders and the output file. The folder is created if it does not exist.
# 1. FILE PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"

# Folder with the hyperparameters from script 34 (the baseline settings).
OPTIMIZATION_DIR = (
    PROCESSED_DIR / "hyperparameter_optimization"
)

# Folder with the selected feature sets from script 35.
FEATURE_SELECTION_DIR = (
    PROCESSED_DIR / "rf_feature_selection"
)

# Output folder for this step.
OUTPUT_DIR = (
    PROCESSED_DIR / "rf_selected_features_optimization"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Suffix of the processed data files. It identifies the version of the data that contains the selected feature groups.
SUFFIX = "_population_holidays_solar_hc_wind"

# Checkpoint CSV: one row per completed trial.
RESULTS_FILE = (
    OUTPUT_DIR / "rf_selected_features_grid_results.csv"
)


# ==================================================
# Section 2: read the feature sets and the baseline settings.
# 2. LOAD PREVIOUS EXPERIMENT RESULTS
# ==================================================

# Table of the selected features per task, written by script 35.
selected_features_df = pd.read_csv(

    FEATURE_SELECTION_DIR /
    "rf_best_feature_configurations.csv"
)

# Table of the settings from script 34, the starting point of this step.
baseline_parameters_df = pd.read_csv(

    OPTIMIZATION_DIR /
    "rf_best_simultaneous_hyperparameters.csv"
)


# ==================================================
# Section 3: the grid for each task. A grid is the set of all combinations of the listed values. For the hourly task the grid
# has 1 x 6 x 5 x 4 x 5 = 600 combinations before duplicates are removed. For the daily task it has 1 x 6 x 6 x 6 x 6 = 1296.
# 3. HYPERPARAMETER SEARCH SPACES
# ==================================================

# Dictionary of the two tasks. Each one has a target, the persistence baseline column and a grid.
TASKS = {

    "Hourly": {

        # The hourly target: demand in the next hour.
        "target": "Target_Next_Hour",

        # The persistence forecast: the current demand, used as the next hour's forecast.
        "baseline": "Demand_t",

        "grid": {

            # The number of trees is fixed at 300. Only the structure parameters are searched.
            "n_estimators": [300],

            # Maximum depth of each tree. None means no limit, so the tree grows until its leaves are pure or reach the minimum size.
            "max_depth": [
                8, 12, 15, 20, 30, None
            ],

            # Minimum number of samples in a leaf. Larger values smooth the model.
            "min_samples_leaf": [
                1, 2, 4, 8, 16
            ],

            # Number of features considered at each split. A smaller number makes the trees more different from one another.
            "max_features": [
                3, 5, 7, 9
            ],

            # Minimum number of samples needed for a node to be split.
            "min_samples_split": [
                2, 10, 20, 40, 80
            ]
        }
    },

    "Daily": {

        # The daily target: the next day's baseload.
        "target": "Target_Next_Day_Baseload",

        # Persistence for the daily task: today's baseload is the forecast for tomorrow.
        "baseline": "Baseload_d",

        "grid": {

            "n_estimators": [300],

            # Depth values for the daily task (shallower, because there are fewer daily observations).
            "max_depth": [
                3, 4, 6, 10, 15, None
            ],

            # Leaf sizes for the daily task. Up to 32 is used, because the daily training set is smaller.
            "min_samples_leaf": [
                1, 2, 4, 8, 16, 32
            ],

            # Feature counts for the daily task, up to 13.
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
# Section 4: attach the feature list, the settings from script 34 and the expected MAE to each task.
# 4. LOAD SELECTED FEATURES AND BASELINE PARAMETERS
# ==================================================

for task_name, task_info in TASKS.items():

    # The row for this task in the selected-feature table.
    selected = selected_features_df.loc[
        selected_features_df["Task"] == task_name
    ].iloc[0]

    # The row for this task in the baseline settings table.
    previous = baseline_parameters_df.loc[
        baseline_parameters_df["Task"] == task_name
    ].iloc[0]

    # The feature list was stored as JSON text, so it is converted back to a Python list.
    task_info["features"] = json.loads(
        selected["Features"]
    )

    task_info["configuration"] = (
        selected["Configuration"]
    )

    # The validation MAE recorded in script 35. It is compared with the re-fitted model later.
    task_info["expected_mae"] = float(
        selected["MAE_MW"]
    )

    # The baseline settings from script 34. The integer conversion is needed because the CSV stores numbers as floats.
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

    # Check that the largest max_features value in the grid does not exceed the number of features. A value larger than the
    # feature count would be invalid.
    assert max(
        task_info["grid"]["max_features"]
    ) <= len(task_info["features"])

    # Header with the feature list of this task.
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
# Section 5: metric calculator (MAE, RMSE, R2 and NMAE), as in earlier scripts.
# 5. EVALUATION METRICS
# ==================================================

# Compute the metrics for one set of predictions.
def calculate_metrics(y_true, y_pred):

    # MAE = (1/n) x sum of |y - y_hat|, in MW.
    mae = mean_absolute_error(y_true, y_pred)

    # RMSE = square root of the mean squared error. It penalises large errors more than MAE does.
    rmse = np.sqrt(
        mean_squared_error(y_true, y_pred)
    )

    # R2 = 1 - SS_residual / SS_total. It is the share of the variance explained by the model.
    r2 = r2_score(y_true, y_pred)

    # NMAE: MAE as a percentage of the average demand, so that the error can be compared across tasks.
    nmae = 100 * mae / np.mean(y_true)

    return {

        "MAE_MW": mae,

        "RMSE_MW": rmse,

        "R2": r2,

        "NMAE_Percent": nmae
    }


# ==================================================
# Section 6: remove grid points that give the same tree structure.
# 6. GENERATE NON-REDUNDANT COMBINATIONS
# ==================================================

# Builds the list of distinct settings and counts how many grid points there were before removal.
def generate_combinations(grid):

    names = list(grid.keys())

    combinations = []

    seen = set()

    original_count = 0

    # Loop over every combination of the grid values.
    for values in product(*grid.values()):

        original_count += 1

        # Pair each value with its parameter name.
        params = dict(zip(names, values))

        # The effective split threshold. A node with fewer than 2 x min_samples_leaf samples cannot produce two leaves that both
        # meet the leaf minimum, so the split is never made. A min_samples_split value below that bound behaves exactly like the bound.
        effective_split = max(

            params["min_samples_split"],

            2 * params["min_samples_leaf"]
        )

        # The key that defines the tree structure. Two settings with the same key build the same forest, so only one is kept.
        key = (

            params["n_estimators"],

            params["max_depth"],

            params["min_samples_leaf"],

            params["max_features"],

            effective_split
        )

        # Skip a combination if its key was already seen.
        if key in seen:

            continue

        # Record the key.
        seen.add(key)

        combinations.append(params)

    # Return the distinct settings and the number of grid points before removal.
    return combinations, original_count


# ==================================================
# Section 7: a unique text identifier for each trial, used for the checkpoint.
# 7. CHECKPOINT IDENTIFIERS
# ==================================================

# Builds the identifier from the task, the feature list and the parameters.
def trial_identifier(task_name, features, params):

    # The JSON text is written with sorted keys, so that the same trial always gives the same string.
    return json.dumps({

        "Task": task_name,

        "Features": features,

        "Parameters": params

    }, sort_keys=True)


# ==================================================
# Section 8: count the trials and build the set of valid identifiers, which is used to check the checkpoint.
# 8. CALCULATE EXPERIMENT SIZE
# ==================================================

# Total grid points over both tasks.
total_original = 0

# Total distinct settings over both tasks.
total_unique = 0

# Identifiers of every trial that this experiment would run.
valid_trial_ids = set()

for task_name, task_info in TASKS.items():

    # Generate the distinct settings for this task.
    combinations, original_count = (
        generate_combinations(task_info["grid"])
    )

    # Store them with the task.
    task_info["combinations"] = combinations

    total_original += original_count

    total_unique += len(combinations)

    for params in combinations:

        valid_trial_ids.add(

            # Add the identifier of each trial to the valid set.
            trial_identifier(

                task_name,

                task_info["features"],

                params
            )
        )

    # Report the size of this task's search.
    print(f"\n{task_name} search space")

    print("Original combinations:", original_count)

    print(
        "Non-redundant combinations:",
        len(combinations)
    )

    print(
        # Number of grid points removed as duplicates.
        "Redundant combinations removed:",
        original_count - len(combinations)
    )

# Header for the total.
print("\n===== TOTAL EXPERIMENT SIZE =====")

print("Original combinations:", total_original)

print("Unique combinations:", total_unique)

print(
    "Redundant combinations removed:",
    total_original - total_unique
)


# ==================================================
# Section 9: if a checkpoint exists, read the completed trials so that they are not repeated.
# 9. LOAD CHECKPOINT
# ==================================================

# Identifiers of the trials already done.
completed_trials = set()

if (
    RESULTS_FILE.exists()
    and RESULTS_FILE.stat().st_size > 0
):

    # Read the checkpoint.
    previous_results = pd.read_csv(RESULTS_FILE)

    # The trial identifiers already in the checkpoint.
    completed_trials = set(
        previous_results["Trial_ID"]
    )

    # Trials in the checkpoint that do not belong to this experiment, for example from an earlier feature set. The set
    # difference is used for this check.
    unexpected_trials = (
        completed_trials - valid_trial_ids
    )

    if unexpected_trials:

        # Stop if the checkpoint has unexpected trials. This prevents results from two different experiments being mixed.
        raise ValueError(

            "Checkpoint contains trials from a "
            "different experiment. Rename or delete "
            "the checkpoint before continuing."
        )

    # Message when the checkpoint is used.
    print("\nResuming previous experiment.")

    print(
        "Previously completed trials:",
        len(completed_trials)
    )

else:

    # Message when the experiment starts from zero.
    print("\nStarting new experiment.")


# ==================================================
# Section 10: write one row per trial. A crash therefore loses at most one trial.
# 10. SAVE EACH TRIAL IMMEDIATELY
# ==================================================

# Appends one trial to the checkpoint.
def save_trial(result):

    # The header row is written only once, when the file is new or empty.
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

        # Writer that maps each dictionary key to its column.
        writer = csv.DictWriter(

            file,

            fieldnames=list(result.keys())
        )

        if write_header:

            writer.writeheader()

        # Write the trial.
        writer.writerow(result)


# ==================================================
# Section 11: counters and containers.
# 11. INITIALIZE EXPERIMENT
# ==================================================

# Start the timer for this session.
experiment_start = perf_counter()

# Trials run in this session (not counting those from the checkpoint).
new_trials = 0

# Rows for the final comparison table.
comparison_results = []

# Best configuration per task.
best_results = []


# ==================================================
# Section 12: for each task, load the data, then search the grid.
# 12. SIMULTANEOUS HYPERPARAMETER REOPTIMIZATION
# ==================================================

for task_name, task_info in TASKS.items():

    # Lower-case name used in file names.
    prefix = task_name.lower()

    print(f"\n===== {task_name.upper()} TASK =====")

    # ----------------------------------------------
    # Load training and validation datasets
    # ----------------------------------------------

    # Training split (2020-2023).
    train = pd.read_csv(

        PROCESSED_DIR /
        f"{prefix}_train{SUFFIX}.csv",

        low_memory=False
    )

    # Validation split (2024).
    validation = pd.read_csv(

        PROCESSED_DIR /
        f"{prefix}_validation{SUFFIX}.csv",

        low_memory=False
    )

    features = task_info["features"]

    target = task_info["target"]

    # Inputs for the selected features.
    X_train = train[features]

    # The target for the training split.
    y_train = train[target]

    X_validation = validation[features]

    y_validation = validation[target]

    # ----------------------------------------------
    # Verify data
    # ----------------------------------------------

    # Check that the inputs have no missing values, because the random forest does not accept them.
    assert not X_train.isna().any().any()

    assert not X_validation.isna().any().any()

    assert not y_train.isna().any()

    assert not y_validation.isna().any()

    # Check the date ranges of the splits: 2020-2023 for training, 2024 for validation. This is the chronological split.
    assert pd.to_datetime(

        train["Target_Date"]

    ).dt.year.isin(

        [2020, 2021, 2022, 2023]

    ).all()

    assert pd.to_datetime(

        validation["Target_Date"]

    ).dt.year.eq(2024).all()

    # Report the sizes of the splits.
    print("Training observations:", len(train))

    print(
        "Validation observations:",
        len(validation)
    )

    print("Selected features:", len(features))

    # ----------------------------------------------
    # Persistence baseline
    # ----------------------------------------------

    # Metrics of the persistence forecast on the validation year.
    persistence_metrics = calculate_metrics(

        y_validation,

        validation[task_info["baseline"]]
    )

    comparison_results.append({

        "Task": task_name,

        # Label for the persistence row.
        "Model": "Persistence",

        **persistence_metrics
    })

    # ----------------------------------------------
    # Reproduce Step 66 model
    # ----------------------------------------------

    # The model from script 35 with the baseline settings. random_state=42 makes the forest reproducible.
    previous_model = RandomForestRegressor(

        **task_info["previous_parameters"],

        random_state=42,

        n_jobs=-1
    )

    # Fit the baseline model on the training data.
    previous_model.fit(X_train, y_train)

    # Predict the validation year.
    previous_predictions = previous_model.predict(
        X_validation
    )

    previous_metrics = calculate_metrics(

        y_validation,

        previous_predictions
    )

    # The baseline MAE, which every trial is compared with.
    previous_mae = previous_metrics["MAE_MW"]

    # Check that the baseline is reproduced to within 0.0001 MW. If not, the data or the environment have changed and the
    # script stops.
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

    # Report the reproduced MAE.
    print(
        "Step 66 baseline reproduced:",
        round(previous_mae, 4)
    )

    comparison_results.append({

        "Task": task_name,

        # Label for the baseline row.
        "Model": "RF Before Reoptimization",

        **previous_metrics
    })

    # ----------------------------------------------
    # Set up the search for this task.
    # Initialize grid search
    # ----------------------------------------------

    # The distinct settings for this task.
    combinations = task_info["combinations"]

    # Number of trials for this task.
    total_trials = len(combinations)

    # Start with an infinite best MAE, so that the first trial becomes the best.
    best_mae = float("inf")

    if completed_trials:

        # Read the checkpoint again, to find the best MAE from earlier sessions.
        existing = pd.read_csv(RESULTS_FILE)

        existing = existing.loc[
            existing["Task"] == task_name
        ]

        if not existing.empty:

            # Start the best MAE from the best trial already recorded, so that the "NEW BEST" messages are correct after a resume.
            best_mae = existing["MAE_MW"].min()

    # ----------------------------------------------
    # Fit and score each setting.
    # Evaluate hyperparameter combinations
    # ----------------------------------------------

    # Loop over the settings, numbered from 1.
    for trial_number, params in enumerate(

        combinations,

        start=1
    ):

        # Build the identifier of this trial.
        trial_id = trial_identifier(

            task_name,

            features,

            params
        )

        # Skip a trial that is already in the checkpoint.
        if trial_id in completed_trials:

            continue

        # A forest with the parameters of this trial. The number of trees is 300.
        model = RandomForestRegressor(

            **params,

            random_state=42,

            n_jobs=-1
        )

        # Start the fit timer.
        start_time = perf_counter()

        # Fit the forest. Each tree is grown on a bootstrap sample of the training rows, and at each split a random subset of features is considered.
        model.fit(X_train, y_train)

        # Time taken to fit, in seconds.
        training_time = (

            perf_counter() - start_time
        )

        # Predict the validation year. The forest's prediction is the average of the trees' predictions.
        predictions = model.predict(
            X_validation
        )

        # Validation metrics for this trial.
        metrics = calculate_metrics(

            y_validation,

            predictions
        )

        # Percentage improvement over the baseline: 100 x (baseline - trial) / baseline. Positive means better.
        improvement = (

            100 *

            (previous_mae - metrics["MAE_MW"])

            / previous_mae
        )

        # The full record of this trial.
        result = {

            # Unique identifier, used for the checkpoint.
            "Trial_ID": trial_id,

            "Task": task_name,

            "Trial": trial_number,

            "Configuration":
                task_info["configuration"],

            "Number_of_Features": len(features),

            # The feature list as JSON text.
            "Features": json.dumps(features),

            # Add the parameters of this trial as columns.
            **params,

            # The effective split threshold, stored so that duplicates can be checked afterwards.
            "Effective_Min_Samples_Split": max(

                params["min_samples_split"],

                2 * params["min_samples_leaf"]
            ),

            "Training_Observations": len(train),

            "Validation_Observations":
                len(validation),

            **metrics,

            # Improvement over the baseline, in percent.
            "MAE_Improvement_Percent":
                improvement,

            # Training time of this trial.
            "Training_Time_Seconds":
                training_time
        }

        # Write the trial to the checkpoint immediately.
        save_trial(result)

        # Mark the trial as done in memory.
        completed_trials.add(trial_id)

        # Count the trial in this session.
        new_trials += 1

        # ------------------------------------------
        # Report every new best trial.
        # Print new best model
        # ------------------------------------------

        # Compare with the best validation MAE so far.
        if metrics["MAE_MW"] < best_mae:

            # Update the best MAE.
            best_mae = metrics["MAE_MW"]

            print(f"\nNEW BEST {task_name.upper()}")

            print(
                # Position of this trial in the grid.
                f"Trial: {trial_number}/{total_trials}"
            )

            # Settings of the new best trial.
            print("Parameters:", params)

            print(f"MAE: {best_mae:.4f} MW")

            print(

                # Improvement over the baseline, as a percentage.
                f"Improvement over Step 66: "
                f"{improvement:.4f}%",

                flush=True
            )

        # ------------------------------------------
        # Print progress every 25 trials and at the end.
        # Progress reporting
        # ------------------------------------------

        # Condition for printing progress.
        if (

            trial_number % 25 == 0

            or trial_number == total_trials
        ):

            # Time elapsed in this session.
            elapsed = (
                perf_counter() - experiment_start
            )

            # Average time per new trial in this session.
            average_time = elapsed / new_trials

            # Number of trials not yet completed.
            remaining = max(

                0,

                total_unique - len(completed_trials)
            )

            # Estimate of the remaining time: average time per trial x trials remaining.
            estimated_remaining = (

                average_time * remaining
            )

            print(

                # Progress line: trial number, best MAE, elapsed time and estimated remaining time.
                f"{task_name} progress: "
                f"{trial_number}/{total_trials}"

                f" | Best MAE: {best_mae:.4f}"

                f" | Elapsed: {elapsed/60:.2f} min"

                f" | Approx. remaining: "
                f"{estimated_remaining/60:.2f} min",

                flush=True
            )

    # ==============================================
    # Section 13: choose the best trial for this task from the full checkpoint.
    # 13. SELECT BEST HYPERPARAMETERS
    # ==============================================

    # Read the full checkpoint (all tasks).
    all_results = pd.read_csv(RESULTS_FILE)

    # Keep this task's trials.
    task_results = all_results.loc[

        all_results["Task"] == task_name

    ].copy()

    # Check that every grid trial for this task is in the checkpoint.
    assert len(task_results) == total_trials

    # Sort by validation MAE. Ties are broken by RMSE and then by trial number, so the choice is deterministic.
    task_results = task_results.sort_values(

        ["MAE_MW", "RMSE_MW", "Trial"]
    )

    # The best trial.
    best = task_results.iloc[0]

    # Previous configuration is included in the grid.

    # The baseline is inside the grid, so the best trial cannot be worse than it (up to the tolerance).
    assert best["MAE_MW"] <= previous_mae + 0.0001

    # Store the best settings.
    best_results.append(best.to_dict())

    print(
        f"\n===== BEST {task_name.upper()} MODEL ====="
    )

    print(
        # Print the full row of the best trial.
        best.drop("Trial_ID").to_string()
    )

    comparison_results.append({

        "Task": task_name,

        # Label for the reoptimised model.
        "Model": "RF After Reoptimization",

        "MAE_MW": best["MAE_MW"],

        "RMSE_MW": best["RMSE_MW"],

        "R2": best["R2"],

        "NMAE_Percent": best["NMAE_Percent"]
    })

    # ----------------------------------------------
    # Section 13b: save the 20 best trials.
    # Save top 20 configurations
    # ----------------------------------------------

    # Save the table.
    task_results.head(20).to_csv(

        OUTPUT_DIR /
        f"rf_{prefix}_reoptimized_top_20.csv",

        index=False
    )

    # ----------------------------------------------
    # Bar or line chart of the validation MAE for the 20 best trials, with the baseline as a dashed line.
    # Plot top 20 configurations
    # ----------------------------------------------

    # The top 20 trials.
    top20 = task_results.head(20)

    plt.figure(figsize=(10, 5))

    # Line plot of MAE against rank.
    plt.plot(

        range(1, len(top20) + 1),

        top20["MAE_MW"],

        marker="o",

        label="Reoptimized configurations"
    )

    # Horizontal dashed line at the baseline MAE.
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
    # Plot of the best MAE found so far against the trial number.
    # Plot grid search convergence
    # ----------------------------------------------

    # Sort by trial order.
    chronological = task_results.sort_values(
        "Trial"
    )

    plt.figure(figsize=(10, 5))

    plt.plot(

        chronological["Trial"],

        # The running minimum: at each trial, the best MAE seen so far. The curve can only fall or stay flat.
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
    # For each parameter, plot the best MAE for each of its values, with the other parameters free. This shows which values matter.
    # Plot individual hyperparameter profiles
    # ----------------------------------------------

    # The four parameters that are searched.
    parameters_to_plot = [

        "max_depth",

        "min_samples_leaf",

        "max_features",

        "min_samples_split"
    ]

    for parameter in parameters_to_plot:

        # Copy the trials so that the data can be changed for plotting.
        plot_data = task_results.copy()

        if parameter == "max_depth":

            plot_data[parameter] = (
                # Replace None (no depth limit) with infinity, so that it can be sorted and placed last on the axis.
                plot_data[parameter].fillna(np.inf)
            )

        # Group the trials by the parameter value.
        profile = plot_data.groupby(

            parameter

        # For each value, the minimum MAE among the trials that use it, sorted by the value.
        )["MAE_MW"].min().sort_index()

        # Axis labels: "None" for infinity, otherwise the integer value.
        labels = [

            "None" if np.isinf(value)

            else str(int(value))

            for value in profile.index
        ]

        plt.figure(figsize=(8, 5))

        # Plot the profile.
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
# Section 14: save the best settings for both tasks.
# 14. SAVE BEST REOPTIMIZED PARAMETERS
# ==================================================

# Table with one row per task.
best_df = pd.DataFrame(best_results)

best_df.to_csv(

    OUTPUT_DIR /
    # Name of the output file, used by the final test scripts.
    "rf_best_reoptimized_hyperparameters.csv",

    index=False
)


# ==================================================
# Section 15: combine the persistence, baseline and reoptimised rows.
# 15. FINAL MODEL COMPARISON
# ==================================================

# Table of all the rows.
comparison = pd.DataFrame(comparison_results)

# Sort by task, then by MAE.
comparison = comparison.sort_values(

    ["Task", "MAE_MW"]
)

comparison.to_csv(

    OUTPUT_DIR /
    # Name of the final comparison file.
    "rf_reoptimization_final_comparison.csv",

    index=False
)


# ==================================================
# Section 16: print the results.
# 16. PRINT FINAL RESULTS
# ==================================================

# Header for the best settings.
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

# Header for the final comparison.
print("\n===== FINAL VALIDATION COMPARISON =====")

print(

    comparison.round(4).to_string(index=False)
)


# ==================================================
# Section 17: totals for the session and for the checkpoint.
# 17. EXPERIMENT SUMMARY
# ==================================================

# Read the checkpoint again, for the summary.
all_results = pd.read_csv(RESULTS_FILE)

# Total time for this session.
elapsed = perf_counter() - experiment_start

# Header for the summary.
print("\n===== EXPERIMENT SUMMARY =====")

# Grid points before duplicates were removed.
print("Original search space:", total_original)

# Distinct settings.
print("Non-redundant search space:", total_unique)

# Trials in the checkpoint.
print("Completed trials:", len(all_results))

# Trials run in this session.
print("New trials this session:", new_trials)

print(

    # Sum of the training times in the checkpoint, in minutes.
    "Total recorded model training time:",

    round(

        all_results["Training_Time_Seconds"].sum()
        / 60,

        2
    ),

    "minutes"
)

print(

    # Time for this session, in minutes.
    "Current session duration:",

    round(elapsed / 60, 2),

    "minutes"
)

print("Results directory:", OUTPUT_DIR)

# Completion message.
print("\nSTEP 67 COMPLETED")
