# FILE PURPOSE (stage 70, final evaluation): this script trains the final linear regression and random forest models on
# 2020-2023 with the frozen configurations from scripts 37 and 38, then checks that their 2024 validation MAE matches the
# recorded values. Only after that check does it load the 2025 test year, which is evaluated once. The script also
# compares the models with the persistence forecast, measures how well the 2024 results generalise to 2025, and saves the
# models and predictions. No choice is made on the test year.
# Model fits, tables, graphs and checks all live here. The test year is loaded only after the validation check has passed.

from pathlib import Path
from time import perf_counter
# Used to read and write the feature lists and parameters as JSON text.
import json

import pandas as pd
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# The random forest model.
from sklearn.ensemble import RandomForestRegressor
# The linear regression model.
from sklearn.linear_model import LinearRegression

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# joblib saves Python objects, such as fitted scikit-learn models, to files and loads them again.
import joblib


# ==================================================
# Section 1: input and output folders. The models get their own sub-folder.
# 1. FILE PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"

# Folder with the final random forest configuration (script 37).
RF_DIR = PROCESSED_DIR / "rf_final_feature_selection"

# Folder with the final linear regression configuration (script 38).
LR_DIR = PROCESSED_DIR / "lr_feature_selection"

# Output folder for this step.
OUTPUT_DIR = PROCESSED_DIR / "final_model_evaluation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Folder for the saved models.
MODELS_DIR = OUTPUT_DIR / "models"

MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Suffix of the processed data files.
SUFFIX = "_population_holidays_solar_hc_wind"


# ==================================================
# Section 2: the configurations are frozen. They were chosen on 2024 in scripts 37 and 38, and they are not changed here.
# 2. LOAD FROZEN MODEL CONFIGURATIONS
# ==================================================

# The final random forest configuration per task.
rf_best = pd.read_csv(

    RF_DIR /
    "rf_final_best_feature_configurations.csv"
)

# The final linear regression configuration per task.
lr_best = pd.read_csv(

    LR_DIR /
    "lr_best_feature_configurations.csv"
)

# Dictionary of the two tasks.
TASKS = {

    "Hourly": {

        # The hourly target: demand in the next hour.
        "target": "Target_Next_Hour",

        # Persistence forecast for the hourly task: the current demand.
        "persistence": "Demand_t",

        # Expected numbers of rows in each split. The script stops if the data files have a different size.
        "expected_counts": {

            # Expected training rows for the hourly task (2020-2023).
            "train": 34834,

            "validation": 8775,

            "test": 8746
        }
    },

    "Daily": {

        # The daily target: the next day's baseload.
        "target": "Target_Next_Day_Baseload",

        # Persistence forecast for the daily task: today's baseload.
        "persistence": "Baseload_d",

        "expected_counts": {

            # Expected training rows for the daily task.
            "train": 1437,

            "validation": 363,

            "test": 359
        }
    }
}

# The three models in the order used for tables and plots.
MODEL_NAMES = [

    "Persistence",

    "Linear Regression",

    "Random Forest"
]


# ==================================================
# Section 3: metric calculator. The bias is added to the MAE, RMSE, R2 and NMAE of the earlier scripts.
# 3. EVALUATION METRICS
# ==================================================

# Compute the metrics for one set of predictions.
def calculate_metrics(y_true, y_pred):

    # MAE = (1/n) x sum of |y - y_hat|, in MW.
    mae = mean_absolute_error(
        y_true, y_pred
    )

    # RMSE = square root of the mean squared error.
    rmse = np.sqrt(

        mean_squared_error(y_true, y_pred)
    )

    # R2 = 1 - SS_residual / SS_total.
    r2 = r2_score(
        y_true, y_pred
    )

    # NMAE: MAE as a percentage of the average demand.
    nmae = 100 * mae / np.mean(y_true)

    # Sign convention for the bias.
    # Positive bias = overprediction
    # Negative bias = underprediction

    # Mean bias: the average of (predicted - actual). It shows whether the model is systematically high or low, which the MAE does not show.
    bias = np.mean(

        np.asarray(y_pred)
        - np.asarray(y_true)
    )

    return {

        "MAE_MW": mae,

        "RMSE_MW": rmse,

        "R2": r2,

        "NMAE_Percent": nmae,

        # The bias is stored with the other metrics.
        "Mean_Bias_MW": bias
    }


# ==================================================
# Section 4: checks on every dataset before it is used.
# 4. DATASET VALIDATION
# ==================================================

# Checks that the dataset has the right columns, values and size.
def validate_dataset(
    dataset,
    required_columns,
    allowed_years,
    expected_count
):

    # Columns that are absent.
    missing_columns = [

        col for col in required_columns

        if col not in dataset.columns
    ]

    if missing_columns:

        # Stop if columns are missing.
        raise ValueError(

            f"Missing columns: {missing_columns}"
        )

    # Check that every value is finite, so that no missing or infinite values reach the models.
    assert np.isfinite(

        dataset[required_columns].to_numpy(
            dtype=float
        )

    ).all()

    # Check that the target dates fall in the expected years (2020-2023, 2024 or 2025).
    assert pd.to_datetime(

        dataset["Target_Date"]

    ).dt.year.isin(allowed_years).all()

    # Check that the row count matches the expected count. A different count means the data have changed.
    assert len(dataset) == expected_count, (

        f"Unexpected observation count: "
        f"{len(dataset)} instead of "
        f"{expected_count}"
    )


# ==================================================
# Section 5: check that the frozen models reproduce the 2024 validation MAE recorded in scripts 37 and 38.
# 5. VERIFY PREVIOUS VALIDATION RESULTS
# ==================================================

# Compares a re-computed MAE with the recorded value.
def verify_validation(
    task,
    model_name,
    calculated_mae,
    expected_mae
):

    # Tolerance of 0.0001 MW.
    if not np.isclose(

        calculated_mae,

        expected_mae,

        atol=0.0001,

        rtol=0
    ):

        raise ValueError(

            # Error message if the MAE does not match: the expected and calculated values are printed.
            f"{task} {model_name}: "
            f"validation MAE could not be reproduced.\n"

            f"Expected: {expected_mae}\n"

            f"Calculated: {calculated_mae}"
        )

    print(

        f"{task} {model_name}: "
        # Success message with the reproduced MAE.
        f"validation reproduced successfully "
        f"({calculated_mae:.4f} MW)"
    )


# ==================================================
# Section 6: containers for the results of all tasks.
# 6. INITIALIZE EXPERIMENT
# ==================================================

# Start the timer for the whole experiment.
experiment_start = perf_counter()

# Metrics for every model, task and period.
all_results = []

# Prediction tables for every task and period.
all_predictions = []

# Metrics per calendar month.
all_monthly_results = []

# Training time of each model.
all_training_times = []

# The frozen configuration of each model, for the record.
all_configurations = []

# Fitted models per task.
fitted_models = {}

# Validation data per task, kept for the 2024 evaluation.
validation_datasets = {}

# Feature lists per task.
task_features = {}

# Count of all model fits.
total_fits = 0


# ==================================================
# Section 7: train both models on 2020-2023 and verify their 2024 results. The test year is not touched in this section.
# 7. TRAIN FINAL MODELS AND VERIFY VALIDATION
# ==================================================

# Loop over the hourly and daily tasks.
for task, info in TASKS.items():

    # Lower-case name used in file names.
    prefix = task.lower()

    # Header for the task.
    print(f"\n===== {task.upper()} TRAINING =====")

    # Name of the target column.
    target = info["target"]

    # Column that holds the persistence forecast.
    persistence_feature = info["persistence"]

    # The frozen random forest row for this task.
    rf_row = rf_best.loc[

        rf_best["Task"] == task

    ].iloc[0]

    # The frozen linear regression row for this task.
    lr_row = lr_best.loc[

        lr_best["Task"] == task

    ].iloc[0]

    # Feature list of the random forest, from JSON text.
    rf_features = json.loads(
        rf_row["Features"]
    )

    # Feature list of the linear regression.
    lr_features = json.loads(
        lr_row["Features"]
    )

    # All columns the task needs: both feature lists, the target and the persistence column. dict.fromkeys removes duplicates
    # and keeps the order.
    required_columns = list(dict.fromkeys(

        rf_features
        + lr_features
        + [target, persistence_feature]
    ))

    # Store the feature lists and the required columns.
    task_features[task] = {

        "Random Forest": rf_features,

        "Linear Regression": lr_features,

        "required_columns": required_columns
    }

    # ----------------------------------------------
    # Load training and validation only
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

    # Check the training split: columns, finite values, the 2020-2023 years and the expected row count.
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

    # Keep the validation data for section 8.
    validation_datasets[task] = validation

    # Report the sizes of the splits.
    print("Training observations:", len(train))

    print(
        # Number of validation rows.
        "Validation observations:",
        len(validation)
    )

    # Number of random forest predictors.
    print("RF predictors:", len(rf_features))

    # Number of linear regression predictors.
    print("LR predictors:", len(lr_features))

    # ----------------------------------------------
    # Frozen Random Forest parameters
    # ----------------------------------------------

    # The frozen random forest settings. max_depth is converted from NaN back to None.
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

    # Header for the frozen settings.
    print("\nFrozen RF parameters:")

    print(rf_parameters)

    # ----------------------------------------------
    # Train Linear Regression
    # ----------------------------------------------

    # Ordinary least squares with an intercept.
    lr_model = LinearRegression(

        fit_intercept=True
    )

    # Start the fit timer.
    start = perf_counter()

    # Fit the linear model on the training data: the coefficients minimise the sum of squared errors.
    lr_model.fit(

        train[lr_features],

        train[target]
    )

    # Time taken to fit the linear model, in seconds.
    lr_training_time = perf_counter() - start

    # Count the fit.
    total_fits += 1

    # Check that the input matrix has full rank, so that the coefficients are unique.
    assert lr_model.rank_ == len(lr_features)

    # ----------------------------------------------
    # Train Random Forest
    # ----------------------------------------------

    # Random forest with the frozen settings.
    rf_model = RandomForestRegressor(

        **rf_parameters
    )

    start = perf_counter()

    # Fit the forest on the training data: each tree uses a bootstrap sample and random feature subsets at each split.
    rf_model.fit(

        train[rf_features],

        train[target]
    )

    # Time taken to fit the random forest, in seconds.
    rf_training_time = perf_counter() - start

    # Count the second fit.
    total_fits += 1

    # ----------------------------------------------
    # Store fitted models
    # ----------------------------------------------

    # Store the fitted models for this task.
    fitted_models[task] = {

        "Linear Regression": lr_model,

        "Random Forest": rf_model
    }

    # ----------------------------------------------
    # Verify 2024 validation MAE
    # ----------------------------------------------

    # Predictions of the linear model on the 2024 validation year.
    lr_validation_predictions = lr_model.predict(

        validation[lr_features]
    )

    # Predictions of the random forest on the 2024 validation year.
    rf_validation_predictions = rf_model.predict(

        validation[rf_features]
    )

    # Check the validation MAE of the linear model against the value recorded in script 38.
    verify_validation(

        task,

        # Model name in the check message.
        "Linear Regression",

        mean_absolute_error(

            validation[target],

            lr_validation_predictions
        ),

        float(lr_row["MAE_MW"])
    )

    verify_validation(

        task,

        # Model name in the check message for the random forest, which is checked against script 37.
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

    # Record the training times.
    all_training_times.extend([

        {

            "Task": task,

            "Model": "Linear Regression",

            # Training time of each model.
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

    # Record the frozen configuration of each model.
    all_configurations.extend([

        {

            "Task": task,

            "Model": "Persistence",

            "Number_of_Features": 1,

            "Features":
                json.dumps([persistence_feature]),

            # The persistence forecast has no parameters.
            "Parameters": "{}"
        },

        {

            "Task": task,

            "Model": "Linear Regression",

            "Number_of_Features": len(lr_features),

            "Features": json.dumps(lr_features),

            # Linear regression parameters: fit_intercept is True.
            "Parameters": json.dumps({

                "fit_intercept": True
            })
        },

        {

            "Task": task,

            "Model": "Random Forest",

            "Number_of_Features": len(rf_features),

            "Features": json.dumps(rf_features),

            # Random forest parameters, as JSON text.
            "Parameters": json.dumps(rf_parameters)
        }
    ])

    # ----------------------------------------------
    # Save trained models and feature order
    # ----------------------------------------------

    # Save the linear regression model, its feature order and its target. The feature order is needed to use the model later.
    joblib.dump(

        {

            "model": lr_model,

            "features": lr_features,

            "target": target
        },

        MODELS_DIR /
        # File name of the linear model.
        f"{prefix}_linear_regression.joblib"
    )

    joblib.dump(

        {

            "model": rf_model,

            "features": rf_features,

            "target": target
        },

        MODELS_DIR /
        # File name of the random forest.
        f"{prefix}_random_forest.joblib"
    )


# Message when both tasks have passed the validation check.
print("\nALL VALIDATION MODELS VERIFIED")

# Message before the test year is loaded.
print("Proceeding to final 2025 evaluation.")


# ==================================================
# Section 8: evaluate both models on the validation year and on the test year (2025). The 2025 data are loaded here, after
# the check in section 7.
# 8. EVALUATE 2024 AND 2025
# ==================================================

# Loop over the tasks again, this time for the evaluation.
for task, info in TASKS.items():

    prefix = task.lower()

    target = info["target"]

    # Feature lists for this task.
    features = task_features[task]

    # ----------------------------------------------
    # Comment on the order: the test data are loaded only after the validation check.
    # Load 2025 only after validation verification
    # ----------------------------------------------

    # The test split (2025). It is evaluated once, after the model choice is frozen.
    test = pd.read_csv(

        PROCESSED_DIR /
        f"{prefix}_test{SUFFIX}.csv",

        low_memory=False
    )

    # Check the test split: columns, finite values, the 2025 year and the expected row count.
    validate_dataset(

        test,

        features["required_columns"],

        [2025],

        info["expected_counts"]["test"]
    )

    # The two periods to evaluate.
    datasets = {

        # The 2024 validation period.
        "Validation_2024":
            validation_datasets[task],

        "Test_2025":
            test
    }

    # Loop over the two periods.
    for period, dataset in datasets.items():

        print(

            # Header for the period.
            f"\n===== {task.upper()} "
            f"{period.upper()} ====="
        )

        # Number of rows in the period.
        print("Observations:", len(dataset))

        # Actual demand for every row.
        y_true = dataset[target].to_numpy()

        # ------------------------------------------
        # Generate target timestamps
        # ------------------------------------------

        # Target date of each row, normalised to midnight.
        target_dates = pd.to_datetime(

            dataset["Target_Date"]
        ).dt.normalize()

        # The hourly task needs an exact timestamp. The daily task uses the date only.
        if task == "Hourly":

            # Timestamp of each hourly target: the date plus the hour of the day, in hours.
            timestamps = target_dates + pd.to_timedelta(

                dataset["Target_Hour"],

                unit="h"
            )

        else:

            # For the daily task, the timestamp is the date.
            timestamps = target_dates

        # ------------------------------------------
        # Predictions from all three models
        # ------------------------------------------

        # Predictions of the three models for this period.
        predictions = {

            # Persistence: the current demand (hourly) or today's baseload (daily) is the forecast.
            "Persistence":

                dataset[
                    info["persistence"]
                ].to_numpy(),

            # Predictions of the linear model.
            "Linear Regression":

                fitted_models[task][
                    "Linear Regression"
                ].predict(

                    dataset[
                        features["Linear Regression"]
                    ]
                ),

            # Predictions of the random forest.
            "Random Forest":

                fitted_models[task][
                    "Random Forest"
                ].predict(

                    dataset[
                        features["Random Forest"]
                    ]
                )
        }

        # MAE of the persistence forecast. It is the reference for the improvement percentages.
        persistence_mae = mean_absolute_error(

            y_true,

            predictions["Persistence"]
        )

        # ------------------------------------------
        # Store actual and predicted values
        # ------------------------------------------

        # Table of the actual and predicted values for this period.
        prediction_df = pd.DataFrame({

            "Task": task,

            "Period": period,

            "Target_Date": target_dates,

            # Timestamp of each target.
            "Target_Timestamp": timestamps,

            # Actual demand.
            "Actual_MW": y_true
        })

        # ------------------------------------------
        # Calculate model metrics
        # ------------------------------------------

        # Loop over the three models.
        for model_name, y_pred in predictions.items():

            # Metrics of this model for this period.
            metrics = calculate_metrics(

                y_true,

                y_pred
            )

            # Improvement over persistence: 100 x (persistence MAE - model MAE) / persistence MAE. Positive means the model is better.
            improvement = (

                100 *

                (
                    persistence_mae
                    - metrics["MAE_MW"]
                )

                / persistence_mae
            )

            # Store the metrics.
            all_results.append({

                "Task": task,

                "Period": period,

                "Model": model_name,

                "Observations": len(dataset),

                # Average actual demand, so that the MAE can be interpreted in context.
                "Mean_Actual_Demand_MW":
                    np.mean(y_true),

                **metrics,

                # Improvement over persistence, in percent.
                "Improvement_vs_Persistence_Percent":
                    improvement
            })

            # Column name for this model, with spaces replaced by underscores.
            column_name = model_name.replace(

                " ", "_"
            )

            # Add the predictions of this model as a column.
            prediction_df[
                f"{column_name}_MW"
            ] = y_pred

            prediction_df[
                # Add the residuals (actual - predicted) of this model. A positive residual means under-prediction.
                f"{column_name}_Residual_MW"
            ] = y_true - y_pred

            print(

                # Print the metrics of this model.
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

        # Sort the predictions by time.
        prediction_df = prediction_df.sort_values(

            "Target_Timestamp"
        )

        prediction_df.to_csv(

            OUTPUT_DIR /
            # Save the predictions of this period.
            f"{prefix}_{period.lower()}_predictions.csv",

            index=False
        )

        # Store the predictions for the combined file.
        all_predictions.append(prediction_df)

        # ------------------------------------------
        # Monthly performance
        # ------------------------------------------

        # Month of each target date, used for the monthly metrics.
        prediction_df["Month"] = (

            prediction_df["Target_Date"]

            .dt.month
        )

        # Loop over the months.
        for month, monthly_df in prediction_df.groupby(

            "Month"
        ):

            # Loop over the models for this month.
            for model_name in MODEL_NAMES:

                column_name = model_name.replace(

                    " ", "_"
                )

                # Metrics for this model in this month.
                metrics = calculate_metrics(

                    monthly_df["Actual_MW"],

                    monthly_df[f"{column_name}_MW"]
                )

                # Store the monthly metrics.
                all_monthly_results.append({

                    "Task": task,

                    "Period": period,

                    "Month": month,

                    "Model": model_name,

                    # Number of rows in the month.
                    "Observations": len(monthly_df),

                    **metrics
                })


# ==================================================
# Section 9: save all tables.
# 9. SAVE FINAL EVALUATION TABLES
# ==================================================

# All metrics, both tasks and both periods.
results_df = pd.DataFrame(all_results)

# Sort by task, period and MAE.
results_df = results_df.sort_values(

    ["Task", "Period", "MAE_MW"]
)

results_df.to_csv(

    OUTPUT_DIR /
    # Save the main results.
    "final_model_evaluation_results.csv",

    index=False
)

# Stack the predictions of all periods.
predictions_df = pd.concat(

    all_predictions,

    ignore_index=True
)

predictions_df.to_csv(

    OUTPUT_DIR /
    # Save all predictions.
    "all_final_predictions.csv",

    index=False
)

# Monthly metrics table.
monthly_results = pd.DataFrame(

    all_monthly_results
)

monthly_results.to_csv(

    OUTPUT_DIR /
    # Save the monthly metrics.
    "monthly_model_performance.csv",

    index=False
)

# Training time table.
training_times = pd.DataFrame(

    all_training_times
)

training_times.to_csv(

    OUTPUT_DIR /
    # Save the training times.
    "final_model_training_times.csv",

    index=False
)

# Save the frozen configurations.
pd.DataFrame(all_configurations).to_csv(

    OUTPUT_DIR /
    # Name of the output file.
    "final_frozen_model_configurations.csv",

    index=False
)


# ==================================================
# Section 10: how the results change from 2024 to 2025. Generalisation is judged on the change in the MAE and the NMAE.
# 10. COMPARE 2024 AND 2025 GENERALIZATION
# ==================================================

# Rows for the 2024 validation period.
validation_results = results_df.loc[

    results_df["Period"] == "Validation_2024"
]

# Rows for the 2025 test period.
test_results = results_df.loc[

    results_df["Period"] == "Test_2025"
]

# Join the two periods on the task and the model. validate="one_to_one" checks that each pair appears once.
generalization = validation_results.merge(

    test_results,

    on=["Task", "Model"],

    suffixes=("_2024", "_2025"),

    validate="one_to_one"
)

# Change in MAE from 2024 to 2025, in percent: 100 x (MAE_2025 - MAE_2024) / MAE_2024. Positive means worse in 2025.
generalization["MAE_Change_Percent"] = (

    100 *

    (

        generalization["MAE_MW_2025"]

        - generalization["MAE_MW_2024"]
    )

    / generalization["MAE_MW_2024"]
)

# Change in NMAE, in percentage points, because NMAE is already a percentage.
generalization["NMAE_Change_Percentage_Points"] = (

    generalization["NMAE_Percent_2025"]

    - generalization["NMAE_Percent_2024"]
)

generalization.to_csv(

    OUTPUT_DIR /
    # Save the generalisation table.
    "validation_test_generalization.csv",

    index=False
)


# ==================================================
# Section 11: how much better the random forest is than the linear regression, in each task and period.
# 11. RF VS LR PERFORMANCE IMPROVEMENT
# ==================================================

# Rows of the comparison.
rf_lr_comparison = []

# Loop over the tasks.
for task in TASKS:

    # Loop over the two periods.
    for period in [

        "Validation_2024",

        "Test_2025"
    ]:

        # The rows for this task and period.
        subset = results_df.loc[

            (results_df["Task"] == task)

            &

            (results_df["Period"] == period)
        ]

        # MAE of the linear regression.
        lr_mae = subset.loc[

            subset["Model"] == "Linear Regression",

            "MAE_MW"

        ].iloc[0]

        # MAE of the random forest.
        rf_mae = subset.loc[

            subset["Model"] == "Random Forest",

            "MAE_MW"

        ].iloc[0]

        # Store the comparison.
        rf_lr_comparison.append({

            "Task": task,

            "Period": period,

            "LR_MAE_MW": lr_mae,

            "RF_MAE_MW": rf_mae,

            # Improvement of the random forest over the linear regression: 100 x (LR MAE - RF MAE) / LR MAE. Positive means the forest is better.
            "RF_Improvement_vs_LR_Percent": (

                100 * (lr_mae - rf_mae) / lr_mae
            )
        })

# Table of the comparison.
rf_lr_df = pd.DataFrame(rf_lr_comparison)

rf_lr_df.to_csv(

    OUTPUT_DIR /
    # Save the comparison.
    "random_forest_vs_linear_regression.csv",

    index=False
)


# ==================================================
# Section 12: the graphs for each task. There are six types: MAE by period, the 2025 time series, a short detailed window,
# scatter plots, residual distributions and monthly MAE.
# 12. GENERATE FINAL GRAPHS
# ==================================================

# Loop over the tasks for the graphs.
for task in TASKS:

    prefix = task.lower()

    # ----------------------------------------------
    # Graph 1: grouped bar chart of the MAE for each model, with 2024 and 2025 side by side.
    # Graph 1: Validation vs test MAE
    # ----------------------------------------------

    # Rows of this task.
    plot_df = results_df.loc[

        results_df["Task"] == task
    ]

    # Table with models as rows and periods as columns.
    pivot = plot_df.pivot(

        index="Model",

        columns="Period",

        values="MAE_MW"

    # Put the rows in the fixed model order.
    ).reindex(MODEL_NAMES)

    # Grouped bar chart.
    ax = pivot.plot(

        kind="bar",

        figsize=(10, 6),

        rot=0
    )

    # Loop over the bar groups.
    for container in ax.containers:

        ax.bar_label(

            container,

            fmt="%.2f",

            padding=3
        )

    # Axis label.
    ax.set_ylabel("MAE (MW)")

    ax.set_title(

        # Title of the chart.
        f"{task} - Validation vs Final Evaluation"
    )

    # Set the vertical range, leaving room for the labels.
    ax.set_ylim(

        0,

        pivot.to_numpy().max() * 1.18
    )

    plt.tight_layout()

    plt.savefig(

        OUTPUT_DIR /
        # Save the chart.
        f"{prefix}_validation_test_mae.png",

        dpi=300
    )

    plt.close()

    # ----------------------------------------------
    # Get the 2025 predictions, sorted by time, for the time-series graphs.
    # Retrieve 2025 predictions
    # ----------------------------------------------

    # Predictions of this task for 2025.
    test_df = predictions_df.loc[

        (predictions_df["Task"] == task)

        &

        (predictions_df["Period"] == "Test_2025")

    ].sort_values("Target_Timestamp")

    # ----------------------------------------------
    # Graph 2: the actual demand and the predictions of all three models over the whole of 2025.
    # Graph 2: Actual vs predicted - full year
    # ----------------------------------------------

    # Create the figure.
    plt.figure(figsize=(16, 6))

    # Line of the actual demand.
    plt.plot(

        test_df["Target_Timestamp"],

        test_df["Actual_MW"],

        # Label for the actual demand.
        label="Actual",

        linewidth=1
    )

    # Loop over the models for the lines.
    for model_name in MODEL_NAMES:

        column_name = model_name.replace(

            " ", "_"
        )

        # Line of the predictions of one model, drawn thinner and semi-transparent so that the lines can be compared.
        plt.plot(

            test_df["Target_Timestamp"],

            test_df[f"{column_name}_MW"],

            label=model_name,

            linewidth=0.7,

            alpha=0.75
        )

    # Axis label.
    plt.ylabel("Electricity demand (MW)")

    plt.title(

        # Title of the figure.
        f"{task} - Actual vs Predicted, 2025"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(

        OUTPUT_DIR /
        # Save the figure.
        f"{prefix}_actual_vs_predicted_2025.png",

        dpi=300
    )

    plt.close()

    # ----------------------------------------------
    # Graph 3: a short window at the start of 2025, so that the individual predictions can be seen. The window is fixed in
    # advance (not chosen by performance).
    # Graph 3: Detailed forecasting interval
    # ----------------------------------------------

    # The hourly window is seven days.
    # First seven calendar days for hourly.
    # First 30 calendar days for daily.
    # Fixed intervals, not selected by performance.

    # First date of 2025.
    start_date = test_df["Target_Date"].min()

    # Length of the window: 7 days for the hourly task and 30 for the daily task.
    number_of_days = (

        7 if task == "Hourly" else 30
    )

    # End of the window.
    end_date = start_date + pd.Timedelta(

        days=number_of_days
    )

    # Rows in the window.
    detail_df = test_df.loc[

        test_df["Target_Date"] < end_date
    ]

    # Create the figure.
    plt.figure(figsize=(15, 6))

    # Line of the actual demand in the window.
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

    # Axis label.
    plt.ylabel("Electricity demand (MW)")

    plt.title(

        # Title of the window.
        f"{task} - First {number_of_days} "
        "Calendar Days of 2025 Evaluation"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(

        OUTPUT_DIR /
        # Save the figure.
        f"{prefix}_detailed_predictions_2025.png",

        dpi=300
    )

    plt.close()

    # ----------------------------------------------
    # Graph 4: a scatter plot of actual against predicted demand for each model. Points on the dashed diagonal are perfect
    # predictions.
    # Graph 4: Actual vs predicted scatter plots
    # ----------------------------------------------

    # Loop over the models for the scatter plots.
    for model_name in MODEL_NAMES:

        column_name = model_name.replace(

            " ", "_"
        )

        # Actual demand for the 2025 rows.
        actual = test_df["Actual_MW"]

        predicted = test_df[f"{column_name}_MW"]

        # Lower end of both axes.
        lower = min(

            actual.min(),

            predicted.min()
        )

        # Upper end of both axes.
        upper = max(

            actual.max(),

            predicted.max()
        )

        # Square figure.
        plt.figure(figsize=(7, 7))

        # Points: one per hour (or day), with transparency.
        plt.scatter(

            actual,

            predicted,

            alpha=0.25,

            # Point size.
            s=10
        )

        # Dashed diagonal line: the perfect-prediction line.
        plt.plot(

            [lower, upper],

            [lower, upper],

            linestyle="--",

            # Label for the diagonal.
            label="Perfect prediction"
        )

        plt.xlabel("Actual demand (MW)")

        plt.ylabel("Predicted demand (MW)")

        # Same range on both axes, so that the diagonal is at 45 degrees.
        plt.xlim(lower, upper)

        plt.ylim(lower, upper)

        # Equal aspect ratio, so that the diagonal really is at 45 degrees.
        plt.gca().set_aspect(

            "equal",

            adjustable="box"
        )

        plt.title(

            # Title of the scatter plot.
            f"{task} - {model_name}, 2025"
        )

        plt.legend()

        plt.tight_layout()

        plt.savefig(

            OUTPUT_DIR /
            # Save the scatter plot.
            f"{prefix}_{column_name.lower()}_scatter.png",

            dpi=300
        )

        plt.close()

    # ----------------------------------------------
    # Graph 5: histogram of the residuals (actual - predicted) for each model. A centre at zero means no systematic bias.
    # Graph 5: Residual distributions
    # ----------------------------------------------

    # Names of the residual columns.
    residual_columns = [

        f"{name.replace(' ', '_')}_Residual_MW"

        for name in MODEL_NAMES
    ]

    # Residuals for every model, used to set the common bins.
    residual_values = test_df[

        residual_columns

    ].to_numpy()

    # Sixty bins of equal width, from the smallest to the largest residual. The same bins are used for all models.
    bins = np.linspace(

        residual_values.min(),

        residual_values.max(),

        61
    )

    # Create the figure.
    plt.figure(figsize=(11, 6))

    for model_name in MODEL_NAMES:

        column_name = model_name.replace(

            " ", "_"
        )

        # Histogram of the residuals of one model, normalised to a density so that the models can be compared.
        plt.hist(

            test_df[
                f"{column_name}_Residual_MW"
            ],

            bins=bins,

            # Normalise the histogram so that the total area is one.
            density=True,

            alpha=0.45,

            label=model_name
        )

    # Vertical line at zero residual.
    plt.axvline(

        0,

        linestyle="--",

        color="black"
    )

    # Axis label.
    plt.xlabel("Residual: Actual - Predicted (MW)")

    plt.ylabel("Probability density")

    plt.title(

        # Title of the figure.
        f"{task} - Residual Distributions, 2025"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(

        OUTPUT_DIR /
        # Save the figure.
        f"{prefix}_residual_distributions_2025.png",

        dpi=300
    )

    plt.close()

    # ----------------------------------------------
    # Graph 6: MAE of each model for each month of 2025.
    # Graph 6: Monthly MAE
    # ----------------------------------------------

    # Monthly metrics for this task in 2025.
    monthly_df = monthly_results.loc[

        (monthly_results["Task"] == task)

        &

        (monthly_results["Period"] == "Test_2025")
    ]

    # Create the figure.
    plt.figure(figsize=(12, 6))

    for model_name in MODEL_NAMES:

        # Monthly metrics of one model.
        model_df = monthly_df.loc[

            monthly_df["Model"] == model_name

        ].sort_values("Month")

        # Line of the monthly MAE of one model.
        plt.plot(

            model_df["Month"],

            model_df["MAE_MW"],

            marker="o",

            label=model_name
        )

    # Month names on the horizontal axis.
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

        # Title of the figure.
        f"{task} - Monthly Forecasting MAE, 2025"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(

        OUTPUT_DIR /
        # Save the figure.
        f"{prefix}_monthly_mae_2025.png",

        dpi=300
    )

    plt.close()


# ==================================================
# Section 13: print the results.
# 13. PRINT FINAL VALIDATION RESULTS
# ==================================================

# Columns shown in the tables.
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

# Header for the 2024 results.
print("\n===== FINAL 2024 VALIDATION RESULTS =====")

print(

    # Print the 2024 results.
    validation_results[display_columns]

    .round(4)

    .to_string(index=False)
)


# ==================================================
# Section 14: print the 2025 results.
# 14. PRINT FINAL 2025 RESULTS
# ==================================================

# Header for the 2025 results.
print("\n===== FINAL 2025 EVALUATION RESULTS =====")

print(

    # Print the 2025 results.
    test_results[display_columns]

    .round(4)

    .to_string(index=False)
)


# ==================================================
# Section 15: print the 2024 to 2025 comparison.
# 15. PRINT GENERALIZATION COMPARISON
# ==================================================

# Header for the comparison.
print("\n===== 2024 VS 2025 GENERALIZATION =====")

print(

    # Print the key columns of the comparison.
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
# Section 16: print the random forest against the linear regression.
# 16. PRINT RF VS LR COMPARISON
# ==================================================

# Header.
print("\n===== RANDOM FOREST VS LINEAR REGRESSION =====")

print(

    # Print the table, rounded to four decimals.
    rf_lr_df.round(4).to_string(index=False)
)


# ==================================================
# Section 17: print the monthly MAE for 2025, one table per task.
# 17. PRINT MONTHLY TEST RESULTS
# ==================================================

# Header.
print("\n===== MONTHLY 2025 MAE =====")

# Loop over the tasks.
for task in TASKS:

    # Monthly metrics of this task in 2025.
    monthly_table = monthly_results.loc[

        (monthly_results["Task"] == task)

        &

        (monthly_results["Period"] == "Test_2025")

    ].pivot(

        index="Month",

        columns="Model",

        values="MAE_MW"
    )

    # Task name above the table.
    print(f"\n{task}:")

    print(

        # Print the table: months as rows and models as columns.
        monthly_table.round(4).to_string()
    )


# ==================================================
# Section 18: print the training times.
# 18. PRINT TRAINING TIMES
# ==================================================

# Header.
print("\n===== FINAL MODEL TRAINING TIMES =====")

print(

    # Print the training times.
    training_times.round(4).to_string(

        index=False
    )
)


# ==================================================
# Section 19: checks on the sizes of the results. If one fails, the script stops, so the outputs are never silently wrong.
# 19. EXPERIMENT VERIFICATION
# ==================================================

# Two tasks, two models each: four fits.
assert total_fits == 4

# Two tasks, three models, two periods: twelve rows.
assert len(results_df) == 12

# Two tasks, three models: six generalisation rows.
assert len(generalization) == 6

# Two tasks, two periods: four comparisons.
assert len(rf_lr_df) == 4

# Two tasks, two periods, twelve months, three models: 144 rows. This assumes that every month is present in both periods.
assert len(monthly_results) == 144

# Header for the summary.
print("\n===== EXPERIMENT SUMMARY =====")

# Number of fitted models.
print("Trained ML models:", total_fits)

# Number of tasks.
print("Forecasting tasks:", len(TASKS))

# Number of metric rows.
print("Evaluation results:", len(results_df))

print(

    # Number of monthly metric rows.
    "Monthly evaluation results:",

    len(monthly_results)
)

print(

    # Number of rows in the combined predictions table.
    "Total prediction observations:",

    len(predictions_df)
)

print(

    # Sum of the fit times, in seconds.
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

    # Wall-clock time, in seconds.
    "Total experiment duration:",

    round(

        perf_counter() - experiment_start,

        2
    ),

    "seconds"
)

# Number of saved models.
print("Saved trained models:", total_fits)

# Where the outputs are saved.
print("Results directory:", OUTPUT_DIR)

# Completion message for the stage.
print("\nSTEP 70 COMPLETED")

# Final message.
print("FINAL MODEL EVALUATION COMPLETED")
