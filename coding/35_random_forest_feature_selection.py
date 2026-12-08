# FILE PURPOSE (stage 66, feature-group selection): starting from the energy-only features and the optimised hyperparameters
# from 34_random_forest_simultaneous_optimization.py, this script switches on or off each of seven optional feature groups
# (Temperature, Calendar, Population, Holidays, Solar, Heating/Cooling, Wind). That gives 2^7 = 128 combinations per task,
# each fitted with a random forest. The best combination is chosen by 2024 validation MAE. Matched pairs show the effect of
# each group. The test year is not used for any choice.
# Standard library: Path for file paths, product() for enumerating the on/off combinations, perf_counter for timing and
# json for storing the feature list as text.

from pathlib import Path
from itertools import product
from time import perf_counter
# Used to save each configuration's feature list as a JSON string in the results table.
import json

import pandas as pd
import numpy as np

# Plotting. The "Agg" backend writes the images without a display.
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
# Section 1: folders and the file with the optimised hyperparameters from script 34.
# 1. FILE PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"

# Folder of the hyperparameter results (written by script 34).
OPTIMIZATION_DIR = (
    PROCESSED_DIR / "hyperparameter_optimization"
)

# Output folder for this step.
OUTPUT_DIR = PROCESSED_DIR / "rf_feature_selection"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SUFFIX = "_population_holidays_solar_hc_wind"

# The best simultaneous hyperparameters for each task.
PARAMETERS_FILE = (
    OPTIMIZATION_DIR /
    "rf_best_simultaneous_hyperparameters.csv"
)


# ==================================================
# Section 2: read the optimised settings. These fix the random-forest structure, so that the only thing that changes
# between runs is the set of features.
# 2. LOAD OPTIMIZED BASELINE HYPERPARAMETERS
# ==================================================

# Load the table of best settings.
best_parameters = pd.read_csv(PARAMETERS_FILE)

# Dictionary of settings per task.
RF_PARAMETERS = {}

# Build the settings for each task.
for task in ["Hourly", "Daily"]:

    # The row for this task.
    row = best_parameters.loc[
        best_parameters["Task"] == task
    ].iloc[0]

    # Settings for this task. The values are converted with int(), because the CSV stores them as floats.
    RF_PARAMETERS[task] = {

        "n_estimators": int(row["n_estimators"]),

        "max_depth": int(row["max_depth"]),

        "min_samples_leaf":
            int(row["min_samples_leaf"]),

        "max_features":
            int(row["max_features"]),

        "min_samples_split":
            int(row["min_samples_split"]),

        "random_state": 42,

        "n_jobs": -1
    }

    # Print the settings, for the record.
    print(f"\n{task} optimized hyperparameters:")

    print(RF_PARAMETERS[task])


# ==================================================
# Section 3: the features of each task. "mandatory" features are always included (the energy lags). Each "group" is an
# optional set of features that is switched on or off as a unit.
# 3. DEFINE FEATURE GROUPS
# ==================================================

# Dictionary of the two tasks.
TASKS = {

    "Hourly": {

        "target": "Target_Next_Hour",

        "baseline": "Demand_t",

        # Energy-only features (hourly demand lags) that are always present.
        "mandatory": [
            "Demand_t",
            "Demand_t_minus_1",
            "Demand_t_minus_24",
            "Demand_t_minus_168"
        ],

        # The seven optional groups for the hourly task.
        "groups": {

            # Temperature at the hour.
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

            # Heating and cooling degree hours.
            "Heating_Cooling": [
                "HDH",
                "CDH"
            ],

            # Wind speed at the hour and its lags.
            "Wind": [
                "Wind_Speed_t",
                "Wind_Speed_t_minus_24",
                "Wind_Speed_t_minus_168"
            ]
        }
    },

    # The daily task, with its own mandatory features and groups.
    "Daily": {

        "target": "Target_Next_Day_Baseload",

        "baseline": "Baseload_d",

        # Energy-only features for the daily task (baseload lags).
        "mandatory": [
            "Baseload_d",
            "Baseload_d_minus_1",
            "Baseload_d_minus_7"
        ],

        "groups": {

            # Daily temperature summaries (mean, minimum and maximum).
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

            # Daily wind summaries.
            "Wind": [
                "Wind_Speed_Mean",
                "Wind_Speed_Min",
                "Wind_Speed_Max"
            ]
        }
    }
}


# ==================================================
# Section 4: metric calculator (MAE, RMSE, R2 and NMAE), as in earlier scripts.
# 4. EVALUATION METRICS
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
# Section 5: containers and timers for the results.
# 5. INITIALIZE EXPERIMENT
# ==================================================

# Start the timer for the whole experiment.
experiment_start = perf_counter()

all_results = []

best_results = []

all_importances = []

baseline_results = []

# Count of all random-forest fits.
total_fits = 0


# ==================================================
# Section 6: the search over feature groups, one task at a time.
# 6. FEATURE SELECTION
# ==================================================

# Loop over the hourly and daily tasks.
for task_name, task_info in TASKS.items():

    prefix = task_name.lower()

    # Header for the task.
    print(f"\n===== {task_name.upper()} TASK =====")

    # ----------------------------------------------
    # Load training and validation datasets
    # ----------------------------------------------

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

    target = task_info["target"]

    # Always-included features.
    mandatory = task_info["mandatory"]

    groups = task_info["groups"]

    # The names of the optional groups, in a fixed order.
    group_names = list(groups.keys())

    # Optimised settings for this task.
    params = RF_PARAMETERS[task_name]

    y_train = train[target]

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

    # Start the list of all features that can appear in any configuration.
    required_features = mandatory.copy()

    # Add the features of every group.
    for columns in groups.values():

        required_features.extend(columns)

    # All columns that must be present, including the target.
    required_columns = required_features + [target]

    # Check both splits.
    for dataset in [train, validation]:

        # Columns that are absent from the dataset.
        missing_columns = [
            col for col in required_columns
            if col not in dataset.columns
        ]

        if missing_columns:

            raise ValueError(
                f"Missing columns: {missing_columns}"
            )

        # Assertion: no missing values in the required columns.
        assert not dataset[
            required_columns
        ].isna().any().any()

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

    print("Optional groups:", len(group_names))

    # ----------------------------------------------
    # The persistence forecast on the validation year.
    # Persistence baseline
    # ----------------------------------------------

    # Metrics of the persistence forecast.
    persistence_metrics = calculate_metrics(

        y_validation,

        validation[task_info["baseline"]]
    )

    # Store the persistence row.
    baseline_results.append({

        "Task": task_name,

        "Model": "Persistence",

        **persistence_metrics
    })

    # ----------------------------------------------
    # Each optional group is either off (False) or on (True), so the list has 2^7 = 128 entries.
    # Generate every feature-group combination
    # ----------------------------------------------

    # All on/off combinations of the groups.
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

    # Results for this task.
    task_results = []

    baseline_mae = None

    best_mae = float("inf")

    # The best fitted model so far (kept to compute its feature importance).
    best_model = None

    best_features = None

    best_configuration = None

    # ----------------------------------------------
    # Fit and score every combination.
    # Evaluate every feature configuration
    # ----------------------------------------------

    # Loop over the combinations, numbered from 1.
    for trial, flags in enumerate(
        combinations,
        start=1
    ):

        # The names of the groups that are switched on in this combination.
        selected_groups = [

            name

            for name, enabled in zip(
                group_names, flags
            )

            if enabled
        ]

        # Start from the mandatory features and add the features of each active group.
        features = mandatory.copy()

        # Add the features of each active group.
        for group in selected_groups:

            features.extend(groups[group])

        if selected_groups:

            # Human-readable name, for example "Energy + Wind".
            configuration = (
                "Energy + " +
                " + ".join(selected_groups)
            )

        else:

            # Name of the combination with no optional groups.
            configuration = "Energy only"

        # Inputs for this configuration.
        X_train = train[features]

        X_validation = validation[features]

        # A random forest with the optimised settings. The only difference between configurations is the feature list.
        model = RandomForestRegressor(
            **params
        )

        start_time = perf_counter()

        model.fit(X_train, y_train)

        # Training time in seconds.
        training_time = (
            perf_counter() - start_time
        )

        # Count the fit.
        total_fits += 1

        # Predictions on the validation year.
        predictions = model.predict(
            X_validation
        )

        # Validation metrics of this configuration.
        metrics = calculate_metrics(
            y_validation,
            predictions
        )

        # The energy-only configuration is the first trial. Its MAE is the reference for all improvement percentages.
        # Energy-only configuration is first

        if not selected_groups:

            # Reference MAE for this task.
            baseline_mae = metrics["MAE_MW"]

            # Store the energy-only model as the optimised energy-only baseline.
            baseline_results.append({

                "Task": task_name,

                "Model": "Optimized Energy-Only RF",

                **metrics
            })

            # The MAE recorded for this task in script 34.
            expected_mae = best_parameters.loc[
                best_parameters["Task"] == task_name,
                "MAE_MW"
            ].iloc[0]

            # Check that re-fitting the energy-only model reproduces the MAE from script 34 (within 0.0001 MW). A mismatch means
            # the environment or data have changed, and the script stops.
            if not np.isclose(
                baseline_mae,
                expected_mae,
                atol=0.0001,
                rtol=0
            ):

                raise ValueError(
                    "Energy-only baseline does not "
                    "match Step 65."
                )

        # Percentage improvement over the energy-only baseline: 100 x (baseline - trial) / baseline.
        improvement = (

            100 *

            (baseline_mae - metrics["MAE_MW"])

            / baseline_mae
        )

        # Record of this trial: the configuration, the number of features, the feature list (as JSON), the on/off flags, the
        # metrics, the improvement and the training time.
        result = {

            "Task": task_name,

            "Trial": trial,

            "Configuration": configuration,

            "Number_of_Features": len(features),

            "Features": json.dumps(features),

            **dict(zip(group_names, flags)),

            **metrics,

            "MAE_Improvement_Percent": improvement,

            "Training_Time_Seconds": training_time
        }

        # Add to the results for this task.
        task_results.append(result)

        # Add to the results for all tasks.
        all_results.append(result)

        # ------------------------------------------
        # Write the cumulative results after every trial, so that progress is not lost.
        # Save progress
        # ------------------------------------------

        # Save the results so far.
        pd.DataFrame(all_results).to_csv(

            OUTPUT_DIR /
            "rf_feature_selection_results.csv",

            index=False
        )

        # ------------------------------------------
        # Keep the best model by validation MAE.
        # Record best model
        # ------------------------------------------

        # Compare with the best validation MAE so far.
        if metrics["MAE_MW"] < best_mae:

            best_mae = metrics["MAE_MW"]

            # Keep a reference to the best fitted model.
            best_model = model

            # Keep a copy of its feature list.
            best_features = features.copy()

            # Keep its name.
            best_configuration = configuration

            # Report the new best configuration.
            print(f"\nNEW BEST {task_name.upper()}")

            print(
                f"Trial: {trial}/{len(combinations)}"
            )

            print("Configuration:", configuration)

            # Number of features in the new best configuration.
            print("Features:", len(features))

            print(f"MAE: {best_mae:.4f} MW")

            print(
                f"Improvement: {improvement:.4f}%",
                flush=True
            )

        # Print a progress line every 10 trials and at the end.
        if trial % 10 == 0 or trial == len(combinations):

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
    # Section 7: choose the best configuration for this task, by validation MAE (ties broken by trial number).
    # 7. IDENTIFY BEST FEATURE CONFIGURATION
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
        f"\n===== BEST {task_name.upper()} CONFIGURATION ====="
    )

    # Print the best configuration and its results.
    print(best.to_string())

    # Header for the selected feature list.
    print("\nSelected features:")

    for feature in best_features:

        print(feature)

    # Save the top 20 configurations.
    task_df.head(20).to_csv(

        OUTPUT_DIR /
        f"rf_{prefix}_top_20_feature_configurations.csv",

        index=False
    )

    # ==============================================
    # Section 8: the random forest's impurity importance for the selected features.
    # 8. FEATURE IMPORTANCE
    # ==============================================

    # Table of the selected features and their importance. The importance is the total impurity reduction that each feature
    # gives across the forest, normalised to sum to 1.
    importance_df = pd.DataFrame({

        "Task": task_name,

        "Feature": best_features,

        "Importance":
            best_model.feature_importances_
    })

    # Sort from the most to the least important feature.
    importance_df = importance_df.sort_values(

        "Importance",
        ascending=False
    )

    # Store the table.
    all_importances.append(importance_df)

    # Header for the importance table.
    print("\n===== FEATURE IMPORTANCE =====")

    print(
        importance_df.round(6).to_string(
            index=False
        )
    )

    # ----------------------------------------------
    # Horizontal bar chart of the importance of each selected feature.
    # Feature importance plot
    # ----------------------------------------------

    # Sort in ascending order, so the most important feature is at the top of the bar chart.
    plot_df = importance_df.sort_values(
        "Importance"
    )

    # Create the figure.
    plt.figure(figsize=(10, 7))

    # Horizontal bars: one bar per feature.
    plt.barh(
        plot_df["Feature"],
        plot_df["Importance"]
    )

    # Axis label.
    plt.xlabel("Impurity-based feature importance")

    plt.title(
        f"{task_name} - Best RF Feature Configuration"
    )

    plt.tight_layout()

    plt.savefig(

        OUTPUT_DIR /
        f"rf_{prefix}_feature_importance.png",

        dpi=300
    )

    plt.close()

    # ----------------------------------------------
    # Section 8b: bar chart comparing the MAE of the top 20 configurations with the energy-only baseline (dashed line).
    # Top 20 feature configurations plot
    # ----------------------------------------------

    # The top 20 configurations.
    top20 = task_df.head(20)

    # Create the figure.
    plt.figure(figsize=(10, 9))

    # Bars of the top 20 configurations, reversed so that the best is at the top.
    plt.barh(

        top20["Configuration"][::-1],

        top20["MAE_MW"][::-1]
    )

    # Vertical line at the energy-only baseline MAE.
    plt.axvline(

        baseline_mae,

        linestyle="--",

        label="Optimized energy-only RF"
    )

    # Axis label.
    plt.xlabel("Validation MAE (MW)")

    plt.title(
        f"{task_name} - Top 20 Feature Configurations"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(

        OUTPUT_DIR /
        f"rf_{prefix}_top_20_features.png",

        dpi=300
    )

    plt.close()


# ==================================================
# Section 9: save the tables.
# 9. SAVE BEST FEATURE CONFIGURATIONS
# ==================================================

# All trials, both tasks.
results_df = pd.DataFrame(all_results)

# Best configuration per task.
best_df = pd.DataFrame(best_results)

# Save the best configurations.
best_df.to_csv(

    OUTPUT_DIR /
    "rf_best_feature_configurations.csv",

    index=False
)

# Stack the importance tables of both tasks and save them.
pd.concat(
    all_importances,
    ignore_index=True
).to_csv(

    OUTPUT_DIR /
    "rf_selected_feature_importance.csv",

    index=False
)


# ==================================================
# Section 10: the effect of each group. Two configurations are matched when they differ only in that group, so that the
# other groups are held fixed.
# 10. MATCHED FEATURE-GROUP COMPARISONS
# ==================================================

# Collect the matched comparisons.
impact_results = []

# Loop over the tasks.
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

        # Pair the trials that have the same settings for all other groups. There are 64 pairs per group. validate="one_to_one"
        # checks that each pair is unique.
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

            # Improvement from adding the group: 100 x (MAE_without - MAE_with) / MAE_without. Positive means the group helped.
            improvement = (

                100 *

                (mae_without - mae_with)

                / mae_without
            )

            # Store the comparison.
            impact_results.append({

                "Task": task_name,

                "Feature_Group": group,

                "Configuration_Without":
                    row["Configuration_Without"],

                "Configuration_With":
                    row["Configuration_With"],

                "MAE_Without": mae_without,

                "MAE_With": mae_with,

                "MAE_Improvement_Percent":
                    improvement,

                "Improved": improvement > 0
            })

# Table of all matched comparisons.
impact_df = pd.DataFrame(impact_results)

# Save the matched comparisons.
impact_df.to_csv(

    OUTPUT_DIR /
    "rf_feature_group_impact.csv",

    index=False
)

# Summarise each group: how many comparisons, how many improved, and the average, best and worst improvement.
impact_summary = impact_df.groupby(

    ["Task", "Feature_Group"]

).agg(

    Comparisons=(
        "Improved", "count"
    ),

    Improved=(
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

# Save the summary.
impact_summary.to_csv(

    OUTPUT_DIR /
    "rf_feature_group_impact_summary.csv",

    index=False
)


# ==================================================
# Section 11: compare the energy-only baseline with the selected feature set, using validation MAE.
# 11. FINAL VALIDATION COMPARISON
# ==================================================

# Start with the persistence and energy-only rows.
comparison = pd.DataFrame(baseline_results)

# Add the selected configuration for each task.
for _, row in best_df.iterrows():

    comparison = pd.concat([

        comparison,

        pd.DataFrame([{

            "Task": row["Task"],

            # Label for the selected configuration.
            "Model": "RF With Selected Features",

            "MAE_MW": row["MAE_MW"],

            "RMSE_MW": row["RMSE_MW"],

            "R2": row["R2"],

            "NMAE_Percent":
                row["NMAE_Percent"]
        }])

    ], ignore_index=True)

# Sort by task and MAE.
comparison = comparison.sort_values(

    ["Task", "MAE_MW"]
)

# Save the final comparison.
comparison.to_csv(

    OUTPUT_DIR /
    "rf_feature_selection_comparison.csv",

    index=False
)


# ==================================================
# Section 12: print the results.
# 12. PRINT FINAL RESULTS
# ==================================================

# Header for the best configurations.
print("\n===== BEST FEATURE CONFIGURATIONS =====")

print(

    best_df[[

        "Task",

        "Configuration",

        "Number_of_Features",

        "MAE_MW",

        "RMSE_MW",

        "R2",

        "NMAE_Percent",

        "MAE_Improvement_Percent"

    ]].round(4).to_string(index=False)
)

# Header for the group impact summary.
print("\n===== FEATURE GROUP IMPACT SUMMARY =====")

print(

    impact_summary.round(4).to_string(
        index=False
    )
)

# Header for the final comparison.
print("\n===== FINAL VALIDATION COMPARISON =====")

print(

    comparison.round(4).to_string(
        index=False
    )
)

# Header for the summary.
print("\n===== EXPERIMENT SUMMARY =====")

# Total number of random-forest fits.
print("Random Forest fits:", total_fits)

print("Feature configurations:", len(results_df))

# Number of matched pairs.
print("Matched feature comparisons:", len(impact_df))

print(

    # Sum of the fit times, in minutes.
    "Total model training time:",

    round(
        results_df["Training_Time_Seconds"].sum()/60,
        2
    ),

    "minutes"
)

print(

    # Wall-clock time, in minutes.
    "Total experiment duration:",

    round(
        (perf_counter() - experiment_start)/60,
        2
    ),

    "minutes"
)

# Where the outputs are saved.
print("Results directory:", OUTPUT_DIR)

# Completion message.
print("\nSTEP 66 COMPLETED")
