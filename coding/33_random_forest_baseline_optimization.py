from pathlib import Path
from time import perf_counter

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

OUTPUT_DIR = PROCESSED_DIR / "hyperparameter_optimization"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SUFFIX = "_population_holidays_solar_hc_wind"

# ==================================================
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

        "baseline": "Demand_t"
    },

    "Daily": {

        "features": [
            "Baseload_d",
            "Baseload_d_minus_1",
            "Baseload_d_minus_7"
        ],

        "target": "Target_Next_Day_Baseload",

        "baseline": "Baseload_d"
    }
}

# ==================================================
# 3. ORIGINAL RANDOM FOREST HYPERPARAMETERS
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
# 4. EVALUATION FUNCTION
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
# 5. INITIALIZE RESULTS
# ==================================================

all_results = []

baseline_results = []

best_parameters = []

# ==================================================
# 6. INDIVIDUAL HYPERPARAMETER OPTIMIZATION
# ==================================================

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

    features = task_info["features"]

    target = task_info["target"]

    baseline = task_info["baseline"]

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
    # 7. PERSISTENCE BASELINE
    # ==============================================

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
    # 8. ORIGINAL RANDOM FOREST BASELINE
    # ==============================================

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
    # 9. HYPERPARAMETER SEARCH SPACE
    # ==============================================

    PARAMETER_GRID = {

        "n_estimators": [300],

        "max_depth": [
            3, 5, 10, 15, 20, 30, None
        ],

        "min_samples_leaf": [
            1, 2, 4, 8, 16, 32
        ],

        "max_features": list(
            range(1, len(features) + 1)
        ),

        "min_samples_split": [
            2, 5, 10, 20, 40
        ]
    }

    # ==============================================
    # 10. TEST ONE PARAMETER AT A TIME
    # ==============================================

    for parameter_name, values in PARAMETER_GRID.items():

        print(
            f"\n===== OPTIMIZING "
            f"{parameter_name.upper()} ====="
        )

        parameter_results = []

        for value in values:

            parameters = BASE_PARAMETERS.copy()

            parameters[parameter_name] = value

            model = RandomForestRegressor(
                **parameters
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

                "Task": task_name,

                "Hyperparameter": parameter_name,

                "Value": str(value),

                "Training_Observations": len(train),

                "Validation_Observations": len(validation),

                **metrics,

                "MAE_Improvement_Percent": improvement,

                "Training_Time_Seconds": training_time
            }

            all_results.append(result)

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
        # 11. IDENTIFY BEST INDIVIDUAL VALUE
        # ==========================================

        parameter_df = pd.DataFrame(
            parameter_results
        )

        best_index = parameter_df["MAE_MW"].idxmin()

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
        # 12. GENERATE SENSITIVITY PLOT
        # ==========================================

        plt.figure(figsize=(9, 5))

        plt.plot(
            parameter_df["Value"],
            parameter_df["MAE_MW"],
            marker="o",
            linewidth=2,
            label="Validation MAE"
        )

        plt.axhline(
            y=original_mae,
            linestyle="--",
            label="Original Random Forest"
        )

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

        plt.savefig(
            OUTPUT_DIR /
            f"{prefix}_{parameter_name}_sensitivity.png",
            dpi=300
        )

        plt.close()

# ==================================================
# 13. SAVE ALL RESULTS
# ==================================================

results_df = pd.DataFrame(all_results)

baseline_df = pd.DataFrame(baseline_results)

best_df = pd.DataFrame(best_parameters)

results_df.to_csv(
    OUTPUT_DIR /
    "rf_baseline_hyperparameter_sensitivity.csv",
    index=False
)

baseline_df.to_csv(
    OUTPUT_DIR /
    "rf_energy_only_baseline_results.csv",
    index=False
)

best_df.to_csv(
    OUTPUT_DIR /
    "rf_best_individual_hyperparameters.csv",
    index=False
)

# ==================================================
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

print("\n===== EXPERIMENT SUMMARY =====")

print("Hyperparameter trials:", len(results_df))

print("Original Random Forest fits:", 2)

print("Total Random Forest fits:", len(results_df) + 2)

print("Sensitivity plots:", len(best_df))

print("Results directory:", OUTPUT_DIR)

print("\nSTEP 64 COMPLETED")