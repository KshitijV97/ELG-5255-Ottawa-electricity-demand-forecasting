# FILE PURPOSE (stage 64, hyperparameter sensitivity): tunes the random forest one hyperparameter at a time, using
# only the energy (demand) lag features. The search is one-factor-at-a-time: each hyperparameter is varied while the
# others stay at their base values, and the best value for each is recorded. The selection uses the 2024 validation
# year only. The energy-only result is the baseline that the weather features are later compared against.
# Standard library path handling and timing.
from pathlib import Path
# Timer for the training time of each model.
from time import perf_counter

import pandas as pd
import numpy as np
# Plotting library. The "Agg" backend (set below) writes images without a display.
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

# The random forest model.
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==================================================
# Section 1: folders. Results go into a "hyperparameter_optimization" subfolder.
# 1. FILE PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"

# Output folder for CSV tables and plots.
OUTPUT_DIR = PROCESSED_DIR / "hyperparameter_optimization"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Suffix of the split files (all features). The features used here are a subset, selected by name.
SUFFIX = "_population_holidays_solar_hc_wind"

# ==================================================
# Section 2: the energy-only features. Hourly: four demand values (now and 1, 24 and 168 hours earlier). Daily: three
# baseload values (today and 1 and 7 days earlier). No weather or calendar features are used, so the result measures
# what the demand history alone can deliver.
# 2. ENERGY-ONLY BASELINE FEATURES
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

        # The persistence baseline for the hourly task: the current demand.
        "baseline": "Demand_t"
    },

    "Daily": {

        "features": [
            "Baseload_d",
            "Baseload_d_minus_1",
            "Baseload_d_minus_7"
        ],

        "target": "Target_Next_Day_Baseload",

        # The persistence baseline for the daily task: today's baseload.
        "baseline": "Baseload_d"
    }
}

# ==================================================
# Section 3: the default settings of the random forest, used as the reference for all comparisons.
# 3. ORIGINAL RANDOM FOREST HYPERPARAMETERS
# ==================================================

# Settings: 100 trees, maximum depth 15, minimum 2 samples per leaf, minimum 2 samples to split a node, and
# max_features=1.0. In scikit-learn a float max_features is a fraction of the features, so 1.0 means all features are
# considered at each split. The random seed is fixed for reproducibility.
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
# Section 4: metric calculator (MAE, RMSE, R2 and NMAE).
# 4. EVALUATION FUNCTION
# ==================================================

# Compute the metrics for one set of predictions.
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
# Section 5: containers for the results of each stage.
# 5. INITIALIZE RESULTS
# ==================================================

# One row per hyperparameter trial.
all_results = []

# Rows for the persistence baseline and the original random forest.
baseline_results = []

# The best value found for each hyperparameter.
best_parameters = []

# ==================================================
# Section 6: loop over the two tasks.
# 6. INDIVIDUAL HYPERPARAMETER OPTIMIZATION
# ==================================================

# Loop over the hourly and daily tasks.
for task_name, task_info in TASKS.items():

    prefix = task_name.lower()

    # Load the training split (2020-2023) and the validation split (2024).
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

    # Energy-only feature list for this task.
    features = task_info["features"]

    target = task_info["target"]

    baseline = task_info["baseline"]

    # Feature matrices and target vectors for training and validation.
    X_train = train[features]
    y_train = train[target]

    X_validation = validation[features]
    y_validation = validation[target]

    # Assertions: no missing values in the inputs or targets.
    assert not X_train.isna().any().any()
    assert not X_validation.isna().any().any()
    assert not y_train.isna().any()
    assert not y_validation.isna().any()

    # Assertions: the training rows are from 2020-2023 and the validation rows are from 2024. This prevents leakage between
    # the training and validation periods.
    assert pd.to_datetime(
        train["Target_Date"]
    ).dt.year.isin([2020, 2021, 2022, 2023]).all()

    assert pd.to_datetime(
        validation["Target_Date"]
    ).dt.year.eq(2024).all()

    print(f"\n===== {task_name.upper()} TASK =====")

    print("Training observations:", len(train))
    print("Validation observations:", len(validation))

    print("\nFeatures:")

    for feature in features:
        print(feature)

    # ==============================================
    # Section 7: the persistence forecast on the validation year.
    # 7. PERSISTENCE BASELINE
    # ==============================================

    # Metrics of the forecast that uses the current value.
    persistence_metrics = calculate_metrics(
        y_validation,
        validation[baseline]
    )

    baseline_results.append({
        "Task": task_name,
        "Model": "Persistence",
        **persistence_metrics
    })

    # ==============================================
    # Section 8: the random forest with the default settings. Its MAE is the reference for the improvement percentages.
    # 8. ORIGINAL RANDOM FOREST BASELINE
    # ==============================================

    # Create the reference model with BASE_PARAMETERS.
    original_model = RandomForestRegressor(
        **BASE_PARAMETERS
    )

    # Fit it on the training data.
    original_model.fit(X_train, y_train)

    original_predictions = original_model.predict(
        X_validation
    )

    original_metrics = calculate_metrics(
        y_validation,
        original_predictions
    )

    # The reference MAE in MW.
    original_mae = original_metrics["MAE_MW"]

    baseline_results.append({
        "Task": task_name,
        "Model": "Original Random Forest",
        **original_metrics
    })

    print("\n===== BASELINE RESULTS =====")

    print(
        "Persistence MAE:",
        round(persistence_metrics["MAE_MW"], 4)
    )

    print(
        "Original Random Forest MAE:",
        round(original_mae, 4)
    )

    # ==============================================
    # Section 9: the values to test for each hyperparameter.
    # 9. HYPERPARAMETER SEARCH SPACE
    # ==============================================

    # The grid. n_estimators is fixed at 300 (more trees, lower variance), and the other settings are varied one at a time.
    PARAMETER_GRID = {

        "n_estimators": [300],

        "max_depth": [
            3, 5, 10, 15, 20, 30, None
        ],

        "min_samples_leaf": [
            1, 2, 4, 8, 16, 32
        ],

        # Integers from 1 to the number of features: the number of features to consider at each split.
        "max_features": list(
            range(1, len(features) + 1)
        ),

        "min_samples_split": [
            2, 5, 10, 20, 40
        ]
    }

    # ==============================================
    # Section 10: one-factor-at-a-time search. The other hyperparameters stay at BASE_PARAMETERS.
    # 10. TEST ONE PARAMETER AT A TIME
    # ==============================================

    # Loop over the hyperparameters.
    for parameter_name, values in PARAMETER_GRID.items():

        print(
            f"\n===== OPTIMIZING "
            f"{parameter_name.upper()} ====="
        )

        # Results for the values of this one hyperparameter.
        parameter_results = []

        # Loop over the candidate values.
        for value in values:

            # Copy the base settings, so that the base dictionary is not changed.
            parameters = BASE_PARAMETERS.copy()

            # Change only this hyperparameter.
            parameters[parameter_name] = value

            model = RandomForestRegressor(
                **parameters
            )

            # Start the timer.
            start_time = perf_counter()

            model.fit(X_train, y_train)

            # Training time in seconds.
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

            # Percentage improvement over the original model: 100 x (MAE_original - MAE_trial) / MAE_original. A positive value
            # means the trial is better than the default.
            improvement = (
                100
                * (original_mae - metrics["MAE_MW"])
                / original_mae
            )

            # Store the result. Each row records the task, the hyperparameter, its value, the sizes of the two splits, the metrics,
            # the improvement and the training time.
            result = {

                "Task": task_name,

                "Hyperparameter": parameter_name,

                "Value": str(value),

                "Training_Observations": len(train),

                "Validation_Observations": len(validation),

                **metrics,

                "MAE_Improvement_Percent": improvement,

                "Training_Time_Seconds": training_time
            }

            # Add to the full results list.
            all_results.append(result)

            # Add to the list for this hyperparameter.
            parameter_results.append(result)

            print(
                f"{parameter_name} = {str(value):>5}"
                f" | MAE = {metrics['MAE_MW']:.4f}"
                f" | RMSE = {metrics['RMSE_MW']:.4f}"
                f" | R2 = {metrics['R2']:.4f}"
                f" | Improvement = {improvement:.4f}%"
                f" | Time = {training_time:.2f}s",
                flush=True
            )

        # ==========================================
        # Section 11: pick the best value for this hyperparameter, by validation MAE.
        # 11. IDENTIFY BEST INDIVIDUAL VALUE
        # ==========================================

        # Table of the trials for this hyperparameter.
        parameter_df = pd.DataFrame(
            parameter_results
        )

        # Index of the lowest validation MAE.
        best_index = parameter_df["MAE_MW"].idxmin()

        # The row for the best value.
        best = parameter_df.loc[best_index]

        best_parameters.append(
            best.to_dict()
        )

        print("\nBest individual value:", best["Value"])

        print(
            "Best validation MAE:",
            round(best["MAE_MW"], 4)
        )

        # ==========================================
        # Section 12: a sensitivity plot shows how the validation MAE changes with the hyperparameter. The dashed line is the
        # default model, and the marker shows the best value.
        # 12. GENERATE SENSITIVITY PLOT
        # ==========================================

        # Create the figure.
        plt.figure(figsize=(9, 5))

        # Validation MAE for each value of the hyperparameter.
        plt.plot(
            parameter_df["Value"],
            parameter_df["MAE_MW"],
            marker="o",
            linewidth=2,
            label="Validation MAE"
        )

        # Horizontal reference line at the default model's MAE.
        plt.axhline(
            y=original_mae,
            linestyle="--",
            label="Original Random Forest"
        )

        # Marker at the best value.
        plt.scatter(
            best["Value"],
            best["MAE_MW"],
            s=100,
            zorder=5,
            label="Best value"
        )

        plt.xlabel(parameter_name)

        plt.ylabel("MAE (MW)")

        plt.title(
            f"{task_name} Forecasting - "
            f"{parameter_name} Sensitivity"
        )

        plt.grid(alpha=0.3)

        plt.legend()

        plt.tight_layout()

        # Save the plot at 300 dpi.
        plt.savefig(
            OUTPUT_DIR /
            f"{prefix}_{parameter_name}_sensitivity.png",
            dpi=300
        )

        # Close the figure to free memory.
        plt.close()

# ==================================================
# Section 13: save the tables.
# 13. SAVE ALL RESULTS
# ==================================================

# Convert the trial results to a table.
results_df = pd.DataFrame(all_results)

baseline_df = pd.DataFrame(baseline_results)

best_df = pd.DataFrame(best_parameters)

# All trial results.
results_df.to_csv(
    OUTPUT_DIR /
    "rf_baseline_hyperparameter_sensitivity.csv",
    index=False
)

# Baseline results.
baseline_df.to_csv(
    OUTPUT_DIR /
    "rf_energy_only_baseline_results.csv",
    index=False
)

# Best value found for each hyperparameter.
best_df.to_csv(
    OUTPUT_DIR /
    "rf_best_individual_hyperparameters.csv",
    index=False
)

# ==================================================
# Section 14: print the summary tables.
# 14. PRINT FINAL RESULTS
# ==================================================

print("\n===== ENERGY-ONLY BASELINE RESULTS =====")

print(
    baseline_df
    .round(4)
    .to_string(index=False)
)

print("\n===== BEST INDIVIDUAL HYPERPARAMETERS =====")

print(
    best_df[[
        "Task",
        "Hyperparameter",
        "Value",
        "MAE_MW",
        "RMSE_MW",
        "R2",
        "NMAE_Percent",
        "MAE_Improvement_Percent",
        "Training_Time_Seconds"
    ]]
    .round(4)
    .to_string(index=False)
)

# Print the counts of trials and fits.
print("\n===== EXPERIMENT SUMMARY =====")

print("Hyperparameter trials:", len(results_df))

# Two default-model fits (one per task).
print("Original Random Forest fits:", 2)

# Total number of fits: the trials plus the two defaults.
print("Total Random Forest fits:", len(results_df) + 2)

print("Sensitivity plots:", len(best_df))

print("Results directory:", OUTPUT_DIR)

# Completion message.
print("\nSTEP 64 COMPLETED")