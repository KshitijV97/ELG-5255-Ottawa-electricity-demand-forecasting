
from pathlib import Path
from time import perf_counter
import json

import pandas as pd
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

import joblib


# ==================================================
# 1. FILE PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"

RF_DIR = PROCESSED_DIR / "rf_final_feature_selection"

LR_DIR = PROCESSED_DIR / "lr_feature_selection"

OUTPUT_DIR = PROCESSED_DIR / "final_model_evaluation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODELS_DIR = OUTPUT_DIR / "models"

MODELS_DIR.mkdir(parents=True, exist_ok=True)

SUFFIX = "_population_holidays_solar_hc_wind"


# ==================================================
# 2. LOAD FROZEN MODEL CONFIGURATIONS
# ==================================================

rf_best = pd.read_csv(

    RF_DIR /
    "rf_final_best_feature_configurations.csv"
)

lr_best = pd.read_csv(

    LR_DIR /
    "lr_best_feature_configurations.csv"
)

TASKS = {

    "Hourly": {

        "target": "Target_Next_Hour",

        "persistence": "Demand_t",

        "expected_counts": {

            "train": 34834,

            "validation": 8775,

            "test": 8746
        }
    },

    "Daily": {

        "target": "Target_Next_Day_Baseload",

        "persistence": "Baseload_d",

        "expected_counts": {

            "train": 1437,

            "validation": 363,

            "test": 359
        }
    }
}

MODEL_NAMES = [

    "Persistence",

    "Linear Regression",

    "Random Forest"
]


# ==================================================
# 3. EVALUATION METRICS
# ==================================================

def calculate_metrics(y_true, y_pred):

    mae = mean_absolute_error(
        y_true, y_pred
    )

    rmse = np.sqrt(

        mean_squared_error(y_true, y_pred)
    )

    r2 = r2_score(
        y_true, y_pred
    )

    nmae = 100 * mae / np.mean(y_true)

    # Positive bias = overprediction
    # Negative bias = underprediction

    bias = np.mean(

        np.asarray(y_pred)
        - np.asarray(y_true)
    )

    return {

        "MAE_MW": mae,

        "RMSE_MW": rmse,

        "R2": r2,

        "NMAE_Percent": nmae,

        "Mean_Bias_MW": bias
    }


# ==================================================
# 4. DATASET VALIDATION
# ==================================================

def validate_dataset(
    dataset,
    required_columns,
    allowed_years,
    expected_count
):

    missing_columns = [

        col for col in required_columns

        if col not in dataset.columns
    ]

    if missing_columns:

        raise ValueError(

            f"Missing columns: {missing_columns}"
        )

    assert np.isfinite(

        dataset[required_columns].to_numpy(
            dtype=float
        )

    ).all()

    assert pd.to_datetime(

        dataset["Target_Date"]

    ).dt.year.isin(allowed_years).all()

    assert len(dataset) == expected_count, (

        f"Unexpected observation count: "
        f"{len(dataset)} instead of "
        f"{expected_count}"
    )


# ==================================================
# 5. VERIFY PREVIOUS VALIDATION RESULTS
# ==================================================

def verify_validation(
    task,
    model_name,
    calculated_mae,
    expected_mae
):

    if not np.isclose(

        calculated_mae,

        expected_mae,

        atol=0.0001,

        rtol=0
    ):

        raise ValueError(

            f"{task} {model_name}: "
            f"validation MAE could not be reproduced.\n"

            f"Expected: {expected_mae}\n"

            f"Calculated: {calculated_mae}"
        )

    print(

        f"{task} {model_name}: "
        f"validation reproduced successfully "
        f"({calculated_mae:.4f} MW)"
    )


# ==================================================
# 6. INITIALIZE EXPERIMENT
# ==================================================

experiment_start = perf_counter()

all_results = []

all_predictions = []

all_monthly_results = []

all_training_times = []

all_configurations = []

fitted_models = {}

validation_datasets = {}

task_features = {}

total_fits = 0


# ==================================================
# 7. TRAIN FINAL MODELS AND VERIFY VALIDATION
# ==================================================

for task, info in TASKS.items():

    prefix = task.lower()

    print(f"\n===== {task.upper()} TRAINING =====")

    target = info["target"]

    persistence_feature = info["persistence"]

    rf_row = rf_best.loc[

        rf_best["Task"] == task

    ].iloc[0]

    lr_row = lr_best.loc[

        lr_best["Task"] == task

    ].iloc[0]

    rf_features = json.loads(
        rf_row["Features"]
    )

    lr_features = json.loads(
        lr_row["Features"]
    )

    required_columns = list(dict.fromkeys(

        rf_features
        + lr_features
        + [target, persistence_feature]
    ))

    task_features[task] = {

        "Random Forest": rf_features,

        "Linear Regression": lr_features,

        "required_columns": required_columns
    }

    # ----------------------------------------------
    # Load training and validation only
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

    validate_dataset(

        train,

        required_columns,

        [2020, 2021, 2022, 2023],

        info["expected_counts"]["train"]
    )

    validate_dataset(

        validation,

        required_columns,

        [2024],

        info["expected_counts"]["validation"]
    )

    validation_datasets[task] = validation

    print("Training observations:", len(train))

    print(
        "Validation observations:",
        len(validation)
    )

    print("RF predictors:", len(rf_features))

    print("LR predictors:", len(lr_features))

    # ----------------------------------------------
    # Frozen Random Forest parameters
    # ----------------------------------------------

    rf_parameters = {

        "n_estimators":
            int(rf_row["n_estimators"]),

        "max_depth": (

            None

            if pd.isna(rf_row["max_depth"])

            else int(rf_row["max_depth"])
        ),

        "min_samples_leaf":
            int(rf_row["min_samples_leaf"]),

        "max_features":
            int(rf_row["max_features"]),

        "min_samples_split":
            int(rf_row["min_samples_split"]),

        "random_state": 42,

        "n_jobs": -1
    }

    print("\nFrozen RF parameters:")

    print(rf_parameters)

    # ----------------------------------------------
    # Train Linear Regression
    # ----------------------------------------------

    lr_model = LinearRegression(

        fit_intercept=True
    )

    start = perf_counter()

    lr_model.fit(

        train[lr_features],

        train[target]
    )

    lr_training_time = perf_counter() - start

    total_fits += 1

    assert lr_model.rank_ == len(lr_features)

    # ----------------------------------------------
    # Train Random Forest
    # ----------------------------------------------

    rf_model = RandomForestRegressor(

        **rf_parameters
    )

    start = perf_counter()

    rf_model.fit(

        train[rf_features],

        train[target]
    )

    rf_training_time = perf_counter() - start

    total_fits += 1

    # ----------------------------------------------
    # Store fitted models
    # ----------------------------------------------

    fitted_models[task] = {

        "Linear Regression": lr_model,

        "Random Forest": rf_model
    }

    # ----------------------------------------------
    # Verify 2024 validation MAE
    # ----------------------------------------------

    lr_validation_predictions = lr_model.predict(

        validation[lr_features]
    )

    rf_validation_predictions = rf_model.predict(

        validation[rf_features]
    )

    verify_validation(

        task,

        "Linear Regression",

        mean_absolute_error(

            validation[target],

            lr_validation_predictions
        ),

        float(lr_row["MAE_MW"])
    )

    verify_validation(

        task,

        "Random Forest",

        mean_absolute_error(

            validation[target],

            rf_validation_predictions
        ),

        float(rf_row["MAE_MW"])
    )

    # ----------------------------------------------
    # Record training times
    # ----------------------------------------------

    all_training_times.extend([

        {

            "Task": task,

            "Model": "Linear Regression",

            "Training_Time_Seconds":
                lr_training_time
        },

        {

            "Task": task,

            "Model": "Random Forest",

            "Training_Time_Seconds":
                rf_training_time
        }
    ])

    # ----------------------------------------------
    # Record frozen configurations
    # ----------------------------------------------

    all_configurations.extend([

        {

            "Task": task,

            "Model": "Persistence",

            "Number_of_Features": 1,

            "Features":
                json.dumps([persistence_feature]),

            "Parameters": "{}"
        },

        {

            "Task": task,

            "Model": "Linear Regression",

            "Number_of_Features": len(lr_features),

            "Features": json.dumps(lr_features),

            "Parameters": json.dumps({

                "fit_intercept": True
            })
        },

        {

            "Task": task,

            "Model": "Random Forest",

            "Number_of_Features": len(rf_features),

            "Features": json.dumps(rf_features),

            "Parameters": json.dumps(rf_parameters)
        }
    ])

    # ----------------------------------------------
    # Save trained models and feature order
    # ----------------------------------------------

    joblib.dump(

        {

            "model": lr_model,

            "features": lr_features,

            "target": target
        },

        MODELS_DIR /
        f"{prefix}_linear_regression.joblib"
    )

    joblib.dump(

        {

            "model": rf_model,

            "features": rf_features,

            "target": target
        },

        MODELS_DIR /
        f"{prefix}_random_forest.joblib"
    )


print("\nALL VALIDATION MODELS VERIFIED")

print("Proceeding to final 2025 evaluation.")


# ==================================================
# 8. EVALUATE 2024 AND 2025
# ==================================================

for task, info in TASKS.items():

    prefix = task.lower()

    target = info["target"]

    features = task_features[task]

    # ----------------------------------------------
    # Load 2025 only after validation verification
    # ----------------------------------------------

    test = pd.read_csv(

        PROCESSED_DIR /
        f"{prefix}_test{SUFFIX}.csv",

        low_memory=False
    )

    validate_dataset(

        test,

        features["required_columns"],

        [2025],

        info["expected_counts"]["test"]
    )

    datasets = {

        "Validation_2024":
            validation_datasets[task],

        "Test_2025":
            test
    }

    for period, dataset in datasets.items():

        print(

            f"\n===== {task.upper()} "
            f"{period.upper()} ====="
        )

        print("Observations:", len(dataset))

        y_true = dataset[target].to_numpy()

        # ------------------------------------------
        # Generate target timestamps
        # ------------------------------------------

        target_dates = pd.to_datetime(

            dataset["Target_Date"]
        ).dt.normalize()

        if task == "Hourly":

            timestamps = target_dates + pd.to_timedelta(

                dataset["Target_Hour"],

                unit="h"
            )

        else:

            timestamps = target_dates

        # ------------------------------------------
        # Predictions from all three models
        # ------------------------------------------

        predictions = {

            "Persistence":

                dataset[
                    info["persistence"]
                ].to_numpy(),

            "Linear Regression":

                fitted_models[task][
                    "Linear Regression"
                ].predict(

                    dataset[
                        features["Linear Regression"]
                    ]
                ),

            "Random Forest":

                fitted_models[task][
                    "Random Forest"
                ].predict(

                    dataset[
                        features["Random Forest"]
                    ]
                )
        }

        persistence_mae = mean_absolute_error(

            y_true,

            predictions["Persistence"]
        )

        # ------------------------------------------
        # Store actual and predicted values
        # ------------------------------------------

        prediction_df = pd.DataFrame({

            "Task": task,

            "Period": period,

            "Target_Date": target_dates,

            "Target_Timestamp": timestamps,

            "Actual_MW": y_true
        })

        # ------------------------------------------
        # Calculate model metrics
        # ------------------------------------------

        for model_name, y_pred in predictions.items():

            metrics = calculate_metrics(

                y_true,

                y_pred
            )

            improvement = (

                100 *

                (
                    persistence_mae
                    - metrics["MAE_MW"]
                )

                / persistence_mae
            )

            all_results.append({

                "Task": task,

                "Period": period,

                "Model": model_name,

                "Observations": len(dataset),

                "Mean_Actual_Demand_MW":
                    np.mean(y_true),

                **metrics,

                "Improvement_vs_Persistence_Percent":
                    improvement
            })

            column_name = model_name.replace(

                " ", "_"
            )

            prediction_df[
                f"{column_name}_MW"
            ] = y_pred

            prediction_df[
                f"{column_name}_Residual_MW"
            ] = y_true - y_pred

            print(

                f"{model_name}: "

                f"MAE = {metrics['MAE_MW']:.4f} MW"

                f" | RMSE = {metrics['RMSE_MW']:.4f}"

                f" | R2 = {metrics['R2']:.4f}"

                f" | NMAE = "
                f"{metrics['NMAE_Percent']:.4f}%"
            )

        # ------------------------------------------
        # Save individual predictions
        # ------------------------------------------

        prediction_df = prediction_df.sort_values(

            "Target_Timestamp"
        )

        prediction_df.to_csv(

            OUTPUT_DIR /
            f"{prefix}_{period.lower()}_predictions.csv",

            index=False
        )

        all_predictions.append(prediction_df)

        # ------------------------------------------
        # Monthly performance
        # ------------------------------------------

        prediction_df["Month"] = (

            prediction_df["Target_Date"]

            .dt.month
        )

        for month, monthly_df in prediction_df.groupby(

            "Month"
        ):

            for model_name in MODEL_NAMES:

                column_name = model_name.replace(

                    " ", "_"
                )

                metrics = calculate_metrics(

                    monthly_df["Actual_MW"],

                    monthly_df[f"{column_name}_MW"]
                )

                all_monthly_results.append({

                    "Task": task,

                    "Period": period,

                    "Month": month,

                    "Model": model_name,

                    "Observations": len(monthly_df),

                    **metrics
                })


# ==================================================
# 9. SAVE FINAL EVALUATION TABLES
# ==================================================

results_df = pd.DataFrame(all_results)

results_df = results_df.sort_values(

    ["Task", "Period", "MAE_MW"]
)

results_df.to_csv(

    OUTPUT_DIR /
    "final_model_evaluation_results.csv",

    index=False
)

predictions_df = pd.concat(

    all_predictions,

    ignore_index=True
)

predictions_df.to_csv(

    OUTPUT_DIR /
    "all_final_predictions.csv",

    index=False
)

monthly_results = pd.DataFrame(

    all_monthly_results
)

monthly_results.to_csv(

    OUTPUT_DIR /
    "monthly_model_performance.csv",

    index=False
)

training_times = pd.DataFrame(

    all_training_times
)

training_times.to_csv(

    OUTPUT_DIR /
    "final_model_training_times.csv",

    index=False
)

pd.DataFrame(all_configurations).to_csv(

    OUTPUT_DIR /
    "final_frozen_model_configurations.csv",

    index=False
)


# ==================================================
# 10. COMPARE 2024 AND 2025 GENERALIZATION
# ==================================================

validation_results = results_df.loc[

    results_df["Period"] == "Validation_2024"
]

test_results = results_df.loc[

    results_df["Period"] == "Test_2025"
]

generalization = validation_results.merge(

    test_results,

    on=["Task", "Model"],

    suffixes=("_2024", "_2025"),

    validate="one_to_one"
)

generalization["MAE_Change_Percent"] = (

    100 *

    (

        generalization["MAE_MW_2025"]

        - generalization["MAE_MW_2024"]
    )

    / generalization["MAE_MW_2024"]
)

generalization["NMAE_Change_Percentage_Points"] = (

    generalization["NMAE_Percent_2025"]

    - generalization["NMAE_Percent_2024"]
)

generalization.to_csv(

    OUTPUT_DIR /
    "validation_test_generalization.csv",

    index=False
)


# ==================================================
# 11. RF VS LR PERFORMANCE IMPROVEMENT
# ==================================================

rf_lr_comparison = []

for task in TASKS:

    for period in [

        "Validation_2024",

        "Test_2025"
    ]:

        subset = results_df.loc[

            (results_df["Task"] == task)

            &

            (results_df["Period"] == period)
        ]

        lr_mae = subset.loc[

            subset["Model"] == "Linear Regression",

            "MAE_MW"

        ].iloc[0]

        rf_mae = subset.loc[

            subset["Model"] == "Random Forest",

            "MAE_MW"

        ].iloc[0]

        rf_lr_comparison.append({

            "Task": task,

            "Period": period,

            "LR_MAE_MW": lr_mae,

            "RF_MAE_MW": rf_mae,

            "RF_Improvement_vs_LR_Percent": (

                100 * (lr_mae - rf_mae) / lr_mae
            )
        })

rf_lr_df = pd.DataFrame(rf_lr_comparison)

rf_lr_df.to_csv(

    OUTPUT_DIR /
    "random_forest_vs_linear_regression.csv",

    index=False
)


# ==================================================
# 12. GENERATE FINAL GRAPHS
# ==================================================

for task in TASKS:

    prefix = task.lower()

    # ----------------------------------------------
    # Graph 1: Validation vs test MAE
    # ----------------------------------------------

    plot_df = results_df.loc[

        results_df["Task"] == task
    ]

    pivot = plot_df.pivot(

        index="Model",

        columns="Period",

        values="MAE_MW"

    ).reindex(MODEL_NAMES)

    ax = pivot.plot(

        kind="bar",

        figsize=(10, 6),

        rot=0
    )

    for container in ax.containers:

        ax.bar_label(

            container,

            fmt="%.2f",

            padding=3
        )

    ax.set_ylabel("MAE (MW)")

    ax.set_title(

        f"{task} - Validation vs Final Evaluation"
    )

    ax.set_ylim(

        0,

        pivot.to_numpy().max() * 1.18
    )

    plt.tight_layout()

    plt.savefig(

        OUTPUT_DIR /
        f"{prefix}_validation_test_mae.png",

        dpi=300
    )

    plt.close()

    # ----------------------------------------------
    # Retrieve 2025 predictions
    # ----------------------------------------------

    test_df = predictions_df.loc[

        (predictions_df["Task"] == task)

        &

        (predictions_df["Period"] == "Test_2025")

    ].sort_values("Target_Timestamp")

    # ----------------------------------------------
    # Graph 2: Actual vs predicted - full year
    # ----------------------------------------------

    plt.figure(figsize=(16, 6))

    plt.plot(

        test_df["Target_Timestamp"],

        test_df["Actual_MW"],

        label="Actual",

        linewidth=1
    )

    for model_name in MODEL_NAMES:

        column_name = model_name.replace(

            " ", "_"
        )

        plt.plot(

            test_df["Target_Timestamp"],

            test_df[f"{column_name}_MW"],

            label=model_name,

            linewidth=0.7,

            alpha=0.75
        )

    plt.ylabel("Electricity demand (MW)")

    plt.title(

        f"{task} - Actual vs Predicted, 2025"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(

        OUTPUT_DIR /
        f"{prefix}_actual_vs_predicted_2025.png",

        dpi=300
    )

    plt.close()

    # ----------------------------------------------
    # Graph 3: Detailed forecasting interval
    # ----------------------------------------------

    # First seven calendar days for hourly.
    # First 30 calendar days for daily.
    # Fixed intervals, not selected by performance.

    start_date = test_df["Target_Date"].min()

    number_of_days = (

        7 if task == "Hourly" else 30
    )

    end_date = start_date + pd.Timedelta(

        days=number_of_days
    )

    detail_df = test_df.loc[

        test_df["Target_Date"] < end_date
    ]

    plt.figure(figsize=(15, 6))

    plt.plot(

        detail_df["Target_Timestamp"],

        detail_df["Actual_MW"],

        label="Actual",

        linewidth=2
    )

    for model_name in MODEL_NAMES:

        column_name = model_name.replace(

            " ", "_"
        )

        plt.plot(

            detail_df["Target_Timestamp"],

            detail_df[f"{column_name}_MW"],

            label=model_name,

            linewidth=1.3
        )

    plt.ylabel("Electricity demand (MW)")

    plt.title(

        f"{task} - First {number_of_days} "
        "Calendar Days of 2025 Evaluation"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(

        OUTPUT_DIR /
        f"{prefix}_detailed_predictions_2025.png",

        dpi=300
    )

    plt.close()

    # ----------------------------------------------
    # Graph 4: Actual vs predicted scatter plots
    # ----------------------------------------------

    for model_name in MODEL_NAMES:

        column_name = model_name.replace(

            " ", "_"
        )

        actual = test_df["Actual_MW"]

        predicted = test_df[f"{column_name}_MW"]

        lower = min(

            actual.min(),

            predicted.min()
        )

        upper = max(

            actual.max(),

            predicted.max()
        )

        plt.figure(figsize=(7, 7))

        plt.scatter(

            actual,

            predicted,

            alpha=0.25,

            s=10
        )

        plt.plot(

            [lower, upper],

            [lower, upper],

            linestyle="--",

            label="Perfect prediction"
        )

        plt.xlabel("Actual demand (MW)")

        plt.ylabel("Predicted demand (MW)")

        plt.xlim(lower, upper)

        plt.ylim(lower, upper)

        plt.gca().set_aspect(

            "equal",

            adjustable="box"
        )

        plt.title(

            f"{task} - {model_name}, 2025"
        )

        plt.legend()

        plt.tight_layout()

        plt.savefig(

            OUTPUT_DIR /
            f"{prefix}_{column_name.lower()}_scatter.png",

            dpi=300
        )

        plt.close()

    # ----------------------------------------------
    # Graph 5: Residual distributions
    # ----------------------------------------------

    residual_columns = [

        f"{name.replace(' ', '_')}_Residual_MW"

        for name in MODEL_NAMES
    ]

    residual_values = test_df[

        residual_columns

    ].to_numpy()

    bins = np.linspace(

        residual_values.min(),

        residual_values.max(),

        61
    )

    plt.figure(figsize=(11, 6))

    for model_name in MODEL_NAMES:

        column_name = model_name.replace(

            " ", "_"
        )

        plt.hist(

            test_df[
                f"{column_name}_Residual_MW"
            ],

            bins=bins,

            density=True,

            alpha=0.45,

            label=model_name
        )

    plt.axvline(

        0,

        linestyle="--",

        color="black"
    )

    plt.xlabel("Residual: Actual - Predicted (MW)")

    plt.ylabel("Probability density")

    plt.title(

        f"{task} - Residual Distributions, 2025"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(

        OUTPUT_DIR /
        f"{prefix}_residual_distributions_2025.png",

        dpi=300
    )

    plt.close()

    # ----------------------------------------------
    # Graph 6: Monthly MAE
    # ----------------------------------------------

    monthly_df = monthly_results.loc[

        (monthly_results["Task"] == task)

        &

        (monthly_results["Period"] == "Test_2025")
    ]

    plt.figure(figsize=(12, 6))

    for model_name in MODEL_NAMES:

        model_df = monthly_df.loc[

            monthly_df["Model"] == model_name

        ].sort_values("Month")

        plt.plot(

            model_df["Month"],

            model_df["MAE_MW"],

            marker="o",

            label=model_name
        )

    plt.xticks(

        range(1, 13),

        [

            "Jan", "Feb", "Mar", "Apr",

            "May", "Jun", "Jul", "Aug",

            "Sep", "Oct", "Nov", "Dec"
        ]
    )

    plt.ylabel("MAE (MW)")

    plt.title(

        f"{task} - Monthly Forecasting MAE, 2025"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(

        OUTPUT_DIR /
        f"{prefix}_monthly_mae_2025.png",

        dpi=300
    )

    plt.close()


# ==================================================
# 13. PRINT FINAL VALIDATION RESULTS
# ==================================================

display_columns = [

    "Task",

    "Model",

    "Observations",

    "MAE_MW",

    "RMSE_MW",

    "R2",

    "NMAE_Percent",

    "Mean_Bias_MW",

    "Improvement_vs_Persistence_Percent"
]

print("\n===== FINAL 2024 VALIDATION RESULTS =====")

print(

    validation_results[display_columns]

    .round(4)

    .to_string(index=False)
)


# ==================================================
# 14. PRINT FINAL 2025 RESULTS
# ==================================================

print("\n===== FINAL 2025 EVALUATION RESULTS =====")

print(

    test_results[display_columns]

    .round(4)

    .to_string(index=False)
)


# ==================================================
# 15. PRINT GENERALIZATION COMPARISON
# ==================================================

print("\n===== 2024 VS 2025 GENERALIZATION =====")

print(

    generalization[[

        "Task",

        "Model",

        "MAE_MW_2024",

        "MAE_MW_2025",

        "MAE_Change_Percent",

        "NMAE_Percent_2024",

        "NMAE_Percent_2025",

        "NMAE_Change_Percentage_Points"

    ]].round(4).to_string(index=False)
)


# ==================================================
# 16. PRINT RF VS LR COMPARISON
# ==================================================

print("\n===== RANDOM FOREST VS LINEAR REGRESSION =====")

print(

    rf_lr_df.round(4).to_string(index=False)
)


# ==================================================
# 17. PRINT MONTHLY TEST RESULTS
# ==================================================

print("\n===== MONTHLY 2025 MAE =====")

for task in TASKS:

    monthly_table = monthly_results.loc[

        (monthly_results["Task"] == task)

        &

        (monthly_results["Period"] == "Test_2025")

    ].pivot(

        index="Month",

        columns="Model",

        values="MAE_MW"
    )

    print(f"\n{task}:")

    print(

        monthly_table.round(4).to_string()
    )


# ==================================================
# 18. PRINT TRAINING TIMES
# ==================================================

print("\n===== FINAL MODEL TRAINING TIMES =====")

print(

    training_times.round(4).to_string(

        index=False
    )
)


# ==================================================
# 19. EXPERIMENT VERIFICATION
# ==================================================

assert total_fits == 4

assert len(results_df) == 12

assert len(generalization) == 6

assert len(rf_lr_df) == 4

assert len(monthly_results) == 144

print("\n===== EXPERIMENT SUMMARY =====")

print("Trained ML models:", total_fits)

print("Forecasting tasks:", len(TASKS))

print("Evaluation results:", len(results_df))

print(

    "Monthly evaluation results:",

    len(monthly_results)
)

print(

    "Total prediction observations:",

    len(predictions_df)
)

print(

    "Total model training time:",

    round(

        training_times[
            "Training_Time_Seconds"
        ].sum(),

        4
    ),

    "seconds"
)

print(

    "Total experiment duration:",

    round(

        perf_counter() - experiment_start,

        2
    ),

    "seconds"
)

print("Saved trained models:", total_fits)

print("Results directory:", OUTPUT_DIR)

print("\nSTEP 70 COMPLETED")

print("FINAL MODEL EVALUATION COMPLETED")
