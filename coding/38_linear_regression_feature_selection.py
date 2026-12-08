# FILE PURPOSE (stage 69, linear regression feature selection): the same feature-group search as scripts 35 and 37, but
# with ordinary least-squares linear regression instead of a random forest. For each task it fits all 2^k on/off
# combinations of the groups (128 for hourly, k = 7), and it also compares the result with the best random forest. The
# best configuration is chosen by 2024 validation MAE. The test year is not used. The purpose is to show what a simple,
# interpretable model can and cannot do with the same inputs.
# Linear regression models the target as y = b0 + b1 x1 + ... + bp xp. The coefficients b are the values that minimise the
# sum of squared errors on the training data. The solution is b = (X'X)^-1 X'y when X has full rank.

from pathlib import Path
from itertools import product
from time import perf_counter
# Used to store feature lists as JSON text.
import json

import pandas as pd
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Ordinary least-squares linear regression.
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ==================================================
# Section 1: input and output folders. RF_DIR holds the best random forest from script 37, which is used for comparison.
# 1. FILE PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"

# Folder of the random forest results.
RF_DIR = PROCESSED_DIR / "rf_final_feature_selection"

# Output folder for this step.
OUTPUT_DIR = PROCESSED_DIR / "lr_feature_selection"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Suffix of the processed data files.
SUFFIX = "_population_holidays_solar_hc_wind"

# Best random forest configuration per task (script 37).
RF_RESULTS_FILE = (
    RF_DIR / "rf_final_best_feature_configurations.csv"
)

# Load the best random forest results, which are compared with the linear models in section 8.
rf_best = pd.read_csv(RF_RESULTS_FILE)


# ==================================================
# Section 2: the features of each task. The groups are the same as in script 37.
# 2. DEFINE FEATURE GROUPS
# ==================================================

# Dictionary of the two tasks.
TASKS = {

    "Hourly": {

        # The hourly target: demand in the next hour.
        "target": "Target_Next_Hour",

        "baseline": "Demand_t",

        # Energy-only features of the hourly task: demand now and 1, 24 and 168 hours earlier.
        "mandatory": [
            "Demand_t",
            "Demand_t_minus_1",
            "Demand_t_minus_24",
            "Demand_t_minus_168"
        ],

        # The temperature column that is removed when the Heating_Cooling group is also used. Section 5 explains why.
        "redundant_temperature": "Temperature_C",

        "groups": {

            # Temperature at the hour.
            "Temperature": [
                "Temperature_C"
            ],

            # Calendar features: hour, day of the week, month and weekend flag.
            "Calendar": [
                "Target_Hour",
                "DayOfWeek",
                "Month",
                "IsWeekend"
            ],

            # Population of the city.
            "Population": [
                "Population"
            ],

            # Holiday flag.
            "Holidays": [
                "IsHoliday"
            ],

            # Solar irradiance at the lags 1, 24 and 168 hours.
            "Solar": [
                "Solar_Radiation_t_minus_1",
                "Solar_Radiation_t_minus_24",
                "Solar_Radiation_t_minus_168"
            ],

            # Heating and cooling degree hours. HDH = max(0, 18 - T) and CDH = max(0, T - 18).
            "Heating_Cooling": [
                "HDH",
                "CDH"
            ],

            # Wind speed at the hour and at the lags 24 and 168 hours.
            "Wind": [
                "Wind_Speed_t",
                "Wind_Speed_t_minus_24",
                "Wind_Speed_t_minus_168"
            ]
        }
    },

    "Daily": {

        # The daily target: the next day's baseload.
        "target": "Target_Next_Day_Baseload",

        "baseline": "Baseload_d",

        # Energy-only features of the daily task: baseload today and 1 and 7 days earlier.
        "mandatory": [
            "Baseload_d",
            "Baseload_d_minus_1",
            "Baseload_d_minus_7"
        ],

        # Daily mean temperature, removed in the same way as the hourly temperature when heating and cooling degree days are used.
        "redundant_temperature": "Temperature_Mean_C",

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

            # Heating and cooling degree days, built from the daily mean: HDD = max(0, 18 - T_mean) and CDD = max(0, T_mean - 18).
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
# Section 3: metric calculator (MAE, RMSE, R2 and NMAE), as in the earlier scripts.
# 3. EVALUATION METRICS
# ==================================================

# Compute the metrics for one set of predictions.
def calculate_metrics(y_true, y_pred):

    # MAE = (1/n) x sum of |y - y_hat|, in MW.
    mae = mean_absolute_error(y_true, y_pred)

    # RMSE = square root of the mean squared error.
    rmse = np.sqrt(
        mean_squared_error(y_true, y_pred)
    )

    # R2 = 1 - SS_residual / SS_total.
    r2 = r2_score(y_true, y_pred)

    # NMAE: MAE as a percentage of the average demand.
    nmae = 100 * mae / np.mean(y_true)

    return {

        "MAE_MW": mae,

        "RMSE_MW": rmse,

        "R2": r2,

        "NMAE_Percent": nmae
    }


# ==================================================
# Section 4: containers and counters.
# 4. INITIALIZE EXPERIMENT
# ==================================================

# Start the timer for the whole experiment.
experiment_start = perf_counter()

# Results of every trial.
all_results = []

# Best configuration per task.
best_results = []

# Coefficient tables, one per task.
all_coefficients = []

# Rows for the final comparison.
comparison_results = []

# Count of all linear-regression fits.
total_fits = 0

# Count of configurations where the temperature column was removed.
adjusted_configurations = 0

# Count of configurations whose matrix still lacks full rank after the adjustment.
rank_deficient_configurations = 0


# ==================================================
# Section 5: the search over feature groups, one task at a time.
# 5. LINEAR REGRESSION FEATURE SELECTION
# ==================================================

for task_name, task_info in TASKS.items():

    # Lower-case name used in file names.
    prefix = task_name.lower()

    # Header for the task.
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

    # Name of the target column.
    target = task_info["target"]

    # Always-included features.
    mandatory = task_info["mandatory"]

    # The optional groups.
    groups = task_info["groups"]

    # Names of the groups, in a fixed order.
    group_names = list(groups.keys())

    # Training target.
    y_train = train[target]

    # Validation target.
    y_validation = validation[target]

    # ----------------------------------------------
    # Check that the training rows are from 2020-2023 and the validation rows are from 2024.
    # Verify chronological split
    # ----------------------------------------------

    # Assertions on the years of the splits.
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

    # Start the list of every feature that can be used.
    required_features = mandatory.copy()

    # Add the features of every group.
    for columns in groups.values():

        required_features.extend(columns)

    # All columns that must be present, including the target.
    required_columns = required_features + [target]

    for dataset in [train, validation]:

        # Columns that are absent from the dataset.
        missing_columns = [

            col for col in required_columns

            if col not in dataset.columns
        ]

        if missing_columns:

            # Stop if columns are missing.
            raise ValueError(
                f"Missing columns: {missing_columns}"
            )

        # Check that every required value is finite. Linear regression cannot handle NaN or infinite values.
        assert np.isfinite(

            dataset[required_columns].to_numpy(
                dtype=float
            )

        ).all()

    # Report the sizes of the splits.
    print("Training observations:", len(train))

    print(
        "Validation observations:",
        len(validation)
    )

    print(
        # Number of distinct features that can be used.
        "Available features:",
        len(required_features)
    )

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
    # Generate feature-group combinations
    # ----------------------------------------------

    # All on/off patterns for the groups: 2^k of them.
    combinations = list(

        product(

            [False, True],

            repeat=len(group_names)
        )
    )

    print(
        # Number of combinations.
        "Feature configurations:",
        len(combinations)
    )

    # Results for this task.
    task_results = []

    # Validation MAE of the energy-only model, set when that trial is reached.
    energy_only_mae = None

    # Start the best MAE at infinity.
    best_mae = float("inf")

    # Best fitted model so far, kept for its coefficients.
    best_model = None

    # Feature list of the best model so far.
    best_features = None

    # ----------------------------------------------
    # Fit and score every combination.
    # Evaluate all feature configurations
    # ----------------------------------------------

    # Loop over the combinations, numbered from 1.
    for trial, flags in enumerate(

        combinations,

        start=1
    ):

        # Names of the groups that are switched on.
        selected_groups = [

            name

            for name, enabled in zip(
                group_names, flags
            )

            if enabled
        ]

        # Start from the mandatory features.
        features = mandatory.copy()

        # Add the features of each active group.
        for group in selected_groups:

            features.extend(groups[group])

        if selected_groups:

            # Name of the combination, for example "Energy + Wind".
            configuration = (

                "Energy + " +

                " + ".join(selected_groups)
            )

        else:

            # Name of the combination with no optional groups.
            configuration = "Energy only"

        # ------------------------------------------
        # Remove perfect temperature collinearity
        # ------------------------------------------

        # Features removed by the adjustment below.
        removed_features = []

        # Check whether the adjustment applies.
        if (

            # The adjustment applies when both the temperature group and the heating and cooling group are on.
            "Temperature" in selected_groups

            and

            "Heating_Cooling" in selected_groups
        ):

            # The redundant temperature column for this task.
            redundant_feature = (
                task_info["redundant_temperature"]
            )

            # Remove the column from the predictors. The adjustment is needed because the identity T = 18 - HDH + CDH holds for every
            # row (and T_mean = 18 - HDD + CDD for the daily data). So the temperature column is an exact linear combination of the two
            # degree columns, and the design matrix would not have full rank. Without the adjustment, the coefficients would not be
            # uniquely defined. The model with the degree columns keeps all the temperature information.
            features.remove(redundant_feature)

            removed_features.append(
                redundant_feature
            )

            # Count the adjusted configurations.
            adjusted_configurations += 1

        # Training inputs for this configuration.
        X_train = train[features]

        # Validation inputs for this configuration.
        X_validation = validation[features]

        # ------------------------------------------
        # Train ordinary Linear Regression
        # ------------------------------------------

        # Ordinary least squares with an intercept term b0.
        model = LinearRegression(
            fit_intercept=True
        )

        # Start the fit timer.
        start_time = perf_counter()

        # Fit the model: the coefficients minimise the sum of squared errors on the training data. When the matrix is rank-deficient,
        # scikit-learn returns the minimum-norm least-squares solution.
        model.fit(X_train, y_train)

        # Time taken to fit, in seconds.
        training_time = (

            perf_counter() - start_time
        )

        # Count the fit.
        total_fits += 1

        # Predict the validation year: y_hat = b0 + X b.
        predictions = model.predict(
            X_validation
        )

        # Validation metrics for this configuration.
        metrics = calculate_metrics(

            y_validation,

            predictions
        )

        # ------------------------------------------
        # Check matrix rank
        # ------------------------------------------

        # Numerical rank of the input matrix, as found by the least-squares solver.
        matrix_rank = int(model.rank_)

        # True when the rank is lower than the number of predictors. This means some predictors are still linearly dependent.
        rank_deficient = (

            matrix_rank < len(features)
        )

        if rank_deficient:

            rank_deficient_configurations += 1

            print(

                # Warning for a rank-deficient configuration.
                f"WARNING: {task_name}, trial {trial}: "

                f"rank {matrix_rank} / "
                f"{len(features)}"
            )

        # ------------------------------------------
        # Record energy-only LR baseline
        # ------------------------------------------

        # The energy-only model has no optional groups.
        if not selected_groups:

            # Store its MAE as the reference for the improvement percentages.
            energy_only_mae = metrics["MAE_MW"]

            comparison_results.append({

                "Task": task_name,

                # Label for the energy-only model in the comparison table.
                "Model": "Energy-Only Linear Regression",

                **metrics
            })

        # Improvement over the energy-only model: 100 x (energy-only MAE - trial MAE) / energy-only MAE.
        improvement = (

            100 *

            (energy_only_mae - metrics["MAE_MW"])

            / energy_only_mae
        )

        # Full record of this trial.
        result = {

            "Task": task_name,

            # Trial number within the task.
            "Trial": trial,

            "Configuration": configuration,

            "Number_of_Features": len(features),

            "Features": json.dumps(features),

            # Features removed by the adjustment, as JSON text.
            "Removed_Features":
                json.dumps(removed_features),

            # One column per group, True or False.
            **dict(zip(group_names, flags)),

            # Rank of the input matrix.
            "Matrix_Rank": matrix_rank,

            # Whether the rank is lower than the number of predictors.
            "Rank_Deficient": rank_deficient,

            # The fitted intercept b0.
            "Intercept": model.intercept_,

            **metrics,

            "MAE_Improvement_Percent": improvement,

            "Training_Time_Seconds": training_time
        }

        # Add the trial to this task's results.
        task_results.append(result)

        # Add the trial to the results of all tasks.
        all_results.append(result)

        # ------------------------------------------
        # Record best configuration
        # ------------------------------------------

        # Compare with the best validation MAE so far.
        if metrics["MAE_MW"] < best_mae:

            best_mae = metrics["MAE_MW"]

            # Keep the fitted model.
            best_model = model

            # Keep a copy of its feature list.
            best_features = features.copy()

            # Report the new best trial.
            print(f"\nNEW BEST {task_name.upper()} LR")

            print(
                # Position of the trial in the search.
                f"Trial: {trial}/{len(combinations)}"
            )

            # Name of the new best configuration.
            print("Configuration:", configuration)

            # Number of features in the new best configuration.
            print("Features:", len(features))

            # Its validation MAE.
            print(f"MAE: {best_mae:.4f} MW")

            print(

                # Improvement over the energy-only model.
                f"Improvement: {improvement:.4f}%",

                flush=True
            )

        if (

            trial % 10 == 0

            or trial == len(combinations)
        ):

            print(

                # Progress line for this task.
                f"{task_name} progress: "
                f"{trial}/{len(combinations)}"

                f" | Best MAE: {best_mae:.4f}"

                f" | Elapsed: "
                f"{perf_counter() - experiment_start:.2f}"
                " sec",

                flush=True
            )

    # ==============================================
    # Section 6: choose the best configuration for this task, by validation MAE (ties broken by trial number).
    # 6. IDENTIFY BEST FEATURE CONFIGURATION
    # ==============================================

    # Table of this task's trials.
    task_df = pd.DataFrame(task_results)

    # Sort by validation MAE, then by trial number.
    task_df = task_df.sort_values(

        ["MAE_MW", "Trial"]
    )

    # The best trial.
    best = task_df.iloc[0]

    # Store the best configuration.
    best_results.append(best.to_dict())

    print(

        # Header for the best configuration.
        f"\n===== BEST {task_name.upper()} LR "
        "CONFIGURATION ====="
    )

    # Print the full row of the best trial.
    print(best.to_string())

    # Header for the selected feature list.
    print("\nSelected features:")

    # Print each selected feature.
    for feature in best_features:

        print(feature)

    task_df.head(20).to_csv(

        OUTPUT_DIR /
        # Save the top 20 configurations.
        f"lr_{prefix}_top_20_configurations.csv",

        index=False
    )

    comparison_results.append({

        "Task": task_name,

        # Label for the selected linear model in the comparison table.
        "Model": "Selected Linear Regression",

        "MAE_MW": best["MAE_MW"],

        "RMSE_MW": best["RMSE_MW"],

        "R2": best["R2"],

        "NMAE_Percent": best["NMAE_Percent"]
    })

    # ==============================================
    # Section 7: the coefficients of the selected model. The coefficient b_j is the change in the target for a one-unit change
    # in x_j, with the other predictors held fixed. Its units depend on the scale of x_j, so it cannot be compared across
    # features directly.
    # 7. EXTRACT REGRESSION COEFFICIENTS
    # ==============================================

    # Table of the selected features and their coefficients.
    coefficients = pd.DataFrame({

        "Task": task_name,

        "Feature": best_features,

        # The fitted coefficients b1 ... bp, one per feature, in the order of the feature list.
        "Coefficient": best_model.coef_,

        # Standard deviation of each feature in the training data, with ddof=0 (divide by n).
        "Feature_Std": train[
            best_features
        ].std(ddof=0).to_numpy()
    })

    # Standardised coefficient: b_j x sd(X_j) / sd(y). It is the change in the target, in standard deviations, for a one-standard-deviation change in x_j. It makes the coefficients comparable across features.
    # Standardized coefficient:
    # beta_j * std(X_j) / std(y)

    # Compute the standardised coefficient for each feature.
    coefficients["Standardized_Coefficient"] = (

        coefficients["Coefficient"]

        * coefficients["Feature_Std"]

        / y_train.std(ddof=0)
    )

    # Absolute value, used to rank the features by their size regardless of sign.
    coefficients["Absolute_Standardized_Coefficient"] = (

        coefficients[
            "Standardized_Coefficient"
        ].abs()
    )

    # Sort from the largest to the smallest effect.
    coefficients = coefficients.sort_values(

        "Absolute_Standardized_Coefficient",

        ascending=False
    )

    # Store the table.
    all_coefficients.append(coefficients)

    # Header for the coefficients.
    print("\n===== REGRESSION COEFFICIENTS =====")

    print(
        # The fitted intercept b0: the predicted target when every predictor is zero.
        "Intercept:",
        best_model.intercept_
    )

    print(

        # Print the coefficient table.
        coefficients.round(6).to_string(
            index=False
        )
    )

    # ----------------------------------------------
    # Horizontal bar chart of the standardised coefficients. A bar that crosses zero means the feature has a negative effect.
    # Standardized coefficient plot
    # ----------------------------------------------

    # Sort by absolute size, so that the largest effect is at the top.
    plot_df = coefficients.sort_values(

        "Absolute_Standardized_Coefficient"
    )

    # Create the figure.
    plt.figure(figsize=(10, 7))

    # Bars of the standardised coefficients.
    plt.barh(

        plot_df["Feature"],

        plot_df["Standardized_Coefficient"]
    )

    # Vertical line at zero: the reference for the sign of each effect.
    plt.axvline(0, color="black", linewidth=0.8)

    # Axis label.
    plt.xlabel("Standardized regression coefficient")

    plt.title(
        f"{task_name} - Selected Linear Regression"
    )

    plt.tight_layout()

    plt.savefig(

        OUTPUT_DIR /
        f"lr_{prefix}_standardized_coefficients.png",

        dpi=300
    )

    plt.close()

    # ----------------------------------------------
    # Bar chart of the validation MAE of the top 20 configurations, with the energy-only model as a dashed line.
    # Top 20 feature configurations
    # ----------------------------------------------

    # The top 20 trials.
    top20 = task_df.head(20)

    # Create the figure.
    plt.figure(figsize=(13, 9))

    # Bars of the MAE of each configuration, reversed so that the best is at the top.
    plt.barh(

        top20["Configuration"][::-1],

        top20["MAE_MW"][::-1]
    )

    # Vertical line at the energy-only MAE.
    plt.axvline(

        energy_only_mae,

        linestyle="--",

        label="Energy-only LR"
    )

    # Axis label.
    plt.xlabel("Validation MAE (MW)")

    plt.title(
        f"{task_name} - Top 20 LR Configurations"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(

        OUTPUT_DIR /
        f"lr_{prefix}_top_20_features.png",

        dpi=300
    )

    plt.close()

    # ==============================================
    # Section 8: add the best random forest from script 37 to the comparison table, for a direct comparison.
    # 8. ADD FINAL RANDOM FOREST RESULTS
    # ==============================================

    # The row of the best random forest for this task.
    rf_row = rf_best.loc[

        rf_best["Task"] == task_name

    ].iloc[0]

    comparison_results.append({

        "Task": task_name,

        # Label for the random forest in the comparison table.
        "Model": "Optimized Random Forest",

        "MAE_MW": rf_row["MAE_MW"],

        "RMSE_MW": rf_row["RMSE_MW"],

        "R2": rf_row["R2"],

        "NMAE_Percent": rf_row["NMAE_Percent"]
    })


# ==================================================
# Section 9: save the tables.
# 9. SAVE LINEAR REGRESSION RESULTS
# ==================================================

# All trials, both tasks.
results_df = pd.DataFrame(all_results)

# Best configuration per task.
best_df = pd.DataFrame(best_results)

results_df.to_csv(

    OUTPUT_DIR /
    # Save every trial.
    "lr_feature_selection_results.csv",

    index=False
)

best_df.to_csv(

    OUTPUT_DIR /
    # Save the best configurations.
    "lr_best_feature_configurations.csv",

    index=False
)

# Stack the coefficient tables of both tasks and save them.
pd.concat(

    all_coefficients,

    ignore_index=True

).to_csv(

    OUTPUT_DIR /
    # Name of the coefficient file.
    "lr_selected_coefficients.csv",

    index=False
)


# ==================================================
# Section 10: the effect of each group. Two configurations are matched when they differ only in that group.
# 10. MATCHED FEATURE-GROUP COMPARISONS
# ==================================================

# Collect the matched comparisons.
impact_results = []

for task_name, task_info in TASKS.items():

    # The optional groups of this task.
    group_names = list(
        task_info["groups"].keys()
    )

    # Trials of this task.
    task_df = results_df.loc[

        results_df["Task"] == task_name
    ]

    # Analyse each group in turn.
    for group in group_names:

        # The other groups, which are the matching keys.
        other_groups = [

            name for name in group_names

            if name != group
        ]

        # Trials where the group is off.
        without_group = task_df.loc[

            task_df[group] == False
        ]

        # Trials where the group is on.
        with_group = task_df.loc[

            task_df[group] == True
        ]

        # Pair the trials that have the same settings for all other groups. validate="one_to_one" checks that each pair is unique.
        matched = without_group.merge(

            with_group,

            on=other_groups,

            suffixes=("_Without", "_With"),

            validate="one_to_one"
        )

        # Loop over the pairs.
        for _, row in matched.iterrows():

            # MAE without the group.
            mae_without = row["MAE_MW_Without"]

            mae_with = row["MAE_MW_With"]

            # Improvement from adding the group: 100 x (MAE_without - MAE_with) / MAE_without.
            improvement = (

                100 *

                (mae_without - mae_with)

                / mae_without
            )

            # True when the two configurations have the same predictor set after the temperature adjustment. The comparison is then
            # about the group alone.
            same_predictors = (

                set(json.loads(row["Features_Without"]))

                ==

                set(json.loads(row["Features_With"]))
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

                # Stored as a column.
                "Identical_Predictors": same_predictors,

                # True when the temperature adjustment differs between the two configurations. The effect of the group then also includes
                # the change in the adjustment.
                "Temperature_Adjustment_Changed": (

                    row["Removed_Features_Without"]

                    != row["Removed_Features_With"]
                ),

                # Improvement from adding the group, in percent.
                "MAE_Improvement_Percent":
                    improvement,

                # True when the MAE drops by more than 1e-8 MW. The tolerance avoids counting floating-point noise as an improvement.
                "Improved": improvement > 1e-8
            })

# Table of all matched comparisons.
impact_df = pd.DataFrame(impact_results)

impact_df.to_csv(

    OUTPUT_DIR /
    # Save the matched comparisons.
    "lr_feature_group_impact.csv",

    index=False
)

# Summarise each group: number of comparisons, number that improved, number with identical predictors, and the average,
# best and worst improvement.
impact_summary = impact_df.groupby(

    ["Task", "Feature_Group"]

).agg(

    # Number of matched pairs for the group.
    Comparisons=(
        "Improved", "count"
    ),

    Improved=(
        "Improved", "sum"
    ),

    Identical_Predictor_Comparisons=(
        "Identical_Predictors", "sum"
    ),

    # Mean improvement over all matched pairs for the group.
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
    # Save the summary.
    "lr_feature_group_impact_summary.csv",

    index=False
)


# ==================================================
# Section 11: put the persistence, linear and random forest models in one table, with the improvement over persistence.
# 11. COMPARE FINAL RF, LR AND PERSISTENCE
# ==================================================

# Table of all the rows.
comparison = pd.DataFrame(comparison_results)

for task_name in TASKS:

    # The persistence MAE for this task.
    persistence_mae = comparison.loc[

        (comparison["Task"] == task_name)

        &

        (comparison["Model"] == "Persistence"),

        "MAE_MW"

    ].iloc[0]

    # True for the rows of this task.
    mask = comparison["Task"] == task_name

    # Set the improvement over persistence for every row of the task: 100 x (persistence MAE - MAE) / persistence MAE.
    comparison.loc[

        mask,

        "Improvement_vs_Persistence_Percent"

    ] = (

        100 *

        (
            persistence_mae

            - comparison.loc[mask, "MAE_MW"]
        )

        / persistence_mae
    )

# Sort by task, then by MAE.
comparison = comparison.sort_values(

    ["Task", "MAE_MW"]
)

comparison.to_csv(

    OUTPUT_DIR /
    # Save the comparison.
    "lr_rf_validation_comparison.csv",

    index=False
)


# ==================================================
# Section 12: bar chart of the validation MAE of each model, for each task.
# 12. PLOT MODEL COMPARISON
# ==================================================

for task_name in TASKS:

    # The rows of this task, sorted from the largest to the smallest MAE.
    plot_df = comparison.loc[

        comparison["Task"] == task_name

    ].sort_values(

        "MAE_MW",

        ascending=False
    )

    plt.figure(figsize=(10, 5))

    # Horizontal bars: one bar per model.
    bars = plt.barh(

        plot_df["Model"],

        plot_df["MAE_MW"]
    )

    # Write the MAE above each bar.
    plt.bar_label(

        bars,

        fmt="%.2f",

        padding=3
    )

    # Start the axis at zero, leaving room for the labels.
    plt.xlim(

        0,

        plot_df["MAE_MW"].max() * 1.15
    )

    plt.xlabel("Validation MAE (MW)")

    plt.title(

        # Title of the figure.
        f"{task_name} - RF vs LR vs Persistence"
    )

    plt.tight_layout()

    plt.savefig(

        OUTPUT_DIR /
        # Name of the output figure.
        f"{task_name.lower()}_model_comparison.png",

        dpi=300
    )

    plt.close()


# ==================================================
# Section 13: print the results.
# 13. PRINT FINAL RESULTS
# ==================================================

# Header for the best configurations.
print("\n===== BEST LR FEATURE CONFIGURATIONS =====")

print(

    best_df[[

        "Task",

        "Configuration",

        "Number_of_Features",

        "Matrix_Rank",

        "MAE_MW",

        "RMSE_MW",

        "R2",

        "NMAE_Percent",

        "MAE_Improvement_Percent"

    ]].round(4).to_string(index=False)
)

# Header for the group impact summary.
print("\n===== LR FEATURE GROUP IMPACT =====")

print(

    impact_summary.round(4).to_string(
        index=False
    )
)

# Header for the final comparison.
print("\n===== RF VS LR VS PERSISTENCE =====")

print(

    comparison.round(4).to_string(
        index=False
    )
)


# ==================================================
# Section 14: totals for this experiment.
# 14. EXPERIMENT SUMMARY
# ==================================================

# Header for the summary.
print("\n===== EXPERIMENT SUMMARY =====")

# Total number of linear-regression fits.
print("Linear Regression fits:", total_fits)

# Number of trials across both tasks.
print("Feature configurations:", len(results_df))

print(

    # Number of distinct predictor sets. Several group combinations can give the same set after the temperature adjustment.
    "Unique effective predictor sets:",

    results_df.drop_duplicates(
        ["Task", "Features"]
    ).shape[0]
)

# Number of matched pairs.
print("Matched feature comparisons:", len(impact_df))

print(

    # Number of matched pairs with identical predictor sets.
    "Identical-predictor comparisons:",

    impact_df["Identical_Predictors"].sum()
)

print(

    # Number of configurations where the temperature column was removed.
    "Configurations adjusted for multicollinearity:",

    adjusted_configurations
)

print(

    # Number of configurations that are still rank-deficient after the adjustment.
    "Remaining rank-deficient configurations:",

    rank_deficient_configurations
)

print(

    # Sum of the fit times, in seconds.
    "Total model training time:",

    round(

        results_df["Training_Time_Seconds"].sum(),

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

# Where the outputs are saved.
print("Results directory:", OUTPUT_DIR)

# Completion message.
print("\nSTEP 69 COMPLETED")
