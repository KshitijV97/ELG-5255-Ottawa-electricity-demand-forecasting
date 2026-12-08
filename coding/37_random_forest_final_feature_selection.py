# FILE PURPOSE (stage 68, final feature selection): with the reoptimised hyperparameters from script 36 fixed, this script
# tests every on/off combination of the feature groups again (2^k per task). Hyperparameters do not change between runs,
# so the only variable is the feature set. The best configuration is chosen by validation MAE (2024). The script then
# compares the results with the previous stages, and prints the full optimisation history. The test year is not used.
# The printed messages use stage numbers that differ from the script numbers: "Step 66" is script 35, "Step 67" is
# script 36 and "Step 68" is this script.

from pathlib import Path
# product() gives the Cartesian product of the group flags: [False, True] repeated once per group.
from itertools import product
from time import perf_counter
# Used to store feature lists as JSON text, so that the lists can be compared and reloaded.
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
# Section 1: folders and file names for the inputs (scripts 35 and 36) and the outputs of this step.
# 1. FILE PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"

# Folder with the feature selection results from script 35.
PREVIOUS_SELECTION_DIR = (
    PROCESSED_DIR / "rf_feature_selection"
)

# Folder with the reoptimised hyperparameters from script 36.
REOPTIMIZATION_DIR = (
    PROCESSED_DIR / "rf_selected_features_optimization"
)

# Output folder for this step.
OUTPUT_DIR = (
    PROCESSED_DIR / "rf_final_feature_selection"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Suffix of the processed data files, as in the earlier scripts.
SUFFIX = "_population_holidays_solar_hc_wind"

# Reoptimised hyperparameters for each task.
PARAMETERS_FILE = (
    REOPTIMIZATION_DIR /
    "rf_best_reoptimized_hyperparameters.csv"
)

# Results of the feature selection in script 35, used for the before-and-after comparison.
PREVIOUS_RESULTS_FILE = (
    PREVIOUS_SELECTION_DIR /
    "rf_feature_selection_results.csv"
)


# ==================================================
# Section 2: read the reoptimised settings and convert them to the types scikit-learn expects.
# 2. LOAD REOPTIMIZED HYPERPARAMETERS
# ==================================================

# Table of the reoptimised settings.
best_parameters = pd.read_csv(PARAMETERS_FILE)

# Table of the feature selection results from script 35.
previous_results = pd.read_csv(
    PREVIOUS_RESULTS_FILE
)

# Dictionary of settings per task.
RF_PARAMETERS = {}

# Build the settings for each task.
for task in ["Hourly", "Daily"]:

    # The row for this task.
    row = best_parameters.loc[
        best_parameters["Task"] == task
    ].iloc[0]

    # The CSV file has no way to store None, so an unlimited depth is saved as NaN.
    # CSV stores Python None as NaN.
    # Convert it back to None for scikit-learn.

    max_depth = (

        None

        # If the value is NaN, the depth is unlimited (None). Otherwise it is converted to an integer.
        if pd.isna(row["max_depth"])

        else int(row["max_depth"])
    )

    # Settings for this task. The integers are converted from the float values in the CSV.
    RF_PARAMETERS[task] = {

        "n_estimators":
            int(row["n_estimators"]),

        "max_depth": max_depth,

        "min_samples_leaf":
            int(row["min_samples_leaf"]),

        "max_features":
            int(row["max_features"]),

        "min_samples_split":
            int(row["min_samples_split"]),

        # Fixed seed, so that the forests are reproducible.
        "random_state": 42,

        "n_jobs": -1
    }

    # Print the settings for the record.
    print(f"\n{task} reoptimized parameters:")

    print(RF_PARAMETERS[task])


# ==================================================
# Section 3: the features of each task. "mandatory" features are always included (the energy lags). Each group is an
# optional set of features that is switched on or off as a unit. The groups are the same as in script 35.
# 3. DEFINE FEATURE GROUPS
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

        "groups": {

            # Temperature at the hour.
            "Temperature": [
                "Temperature_C"
            ],

            # Calendar features: hour of the day, day of the week, month and weekend flag.
            "Calendar": [
                "Target_Hour",
                "DayOfWeek",
                "Month",
                "IsWeekend"
            ],

            # Population of the city, which changes slowly over the years.
            "Population": [
                "Population"
            ],

            # Flag for statutory holidays in Ontario.
            "Holidays": [
                "IsHoliday"
            ],

            # Solar irradiance at the lags 1, 24 and 168 hours.
            "Solar": [
                "Solar_Radiation_t_minus_1",
                "Solar_Radiation_t_minus_24",
                "Solar_Radiation_t_minus_168"
            ],

            # Heating and cooling degree hours. They are hinge functions of the temperature.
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

        "groups": {

            # Daily summaries of temperature: mean, minimum and maximum.
            "Temperature": [
                "Temperature_Mean_C",
                "Temperature_Min_C",
                "Temperature_Max_C"
            ],

            # Calendar features at the daily level: day of the week, month and weekend flag.
            "Calendar": [
                "DayOfWeek",
                "Month",
                "IsWeekend"
            ],

            # Population for the daily task.
            "Population": [
                "Population"
            ],

            # Holiday flag for the daily task.
            "Holidays": [
                "IsHoliday"
            ],

            # Daily summaries of solar irradiance: maximum and total.
            "Solar": [
                "Solar_Radiation_Max",
                "Solar_Radiation_Total"
            ],

            # Daily heating and cooling degree days.
            "Heating_Cooling": [
                "HDD",
                "CDD"
            ],

            # Daily summaries of wind speed: mean, minimum and maximum.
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

    # MAE = (1/n) x sum of |y - y_hat|, in MW.
    mae = mean_absolute_error(y_true, y_pred)

    # RMSE = square root of the mean squared error.
    rmse = np.sqrt(
        mean_squared_error(y_true, y_pred)
    )

    # R2 = 1 - SS_residual / SS_total: the share of the variance explained by the model.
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
# Section 5: containers and counters.
# 5. INITIALIZE EXPERIMENT
# ==================================================

# Start the timer for the whole experiment.
experiment_start = perf_counter()

# Results of every trial, both tasks.
all_results = []

# Best configuration per task.
best_results = []

# Feature importance tables, one per task.
all_importances = []

# Rows for the final comparison table.
comparison_results = []

# Count of all random-forest fits.
total_fits = 0

# Count of configurations where max_features had to be reduced (see section 6).
capped_configurations = 0


# ==================================================
# Section 6: the search over feature groups, one task at a time.
# 6. FINAL FEATURE SELECTION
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

    # Name of the target column.
    target = task_info["target"]

    # Always-included features.
    mandatory = task_info["mandatory"]

    # The optional groups.
    groups = task_info["groups"]

    # Names of the groups, in a fixed order.
    group_names = list(groups.keys())

    # Reoptimised settings, held fixed for every configuration in this task.
    base_params = RF_PARAMETERS[task_name]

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

            # Stop if columns are missing: the data files do not match the feature list.
            raise ValueError(
                f"Missing columns: {missing_columns}"
            )

        # Check that there are no missing values in the required columns, because the forest cannot handle them.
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

    # ----------------------------------------------
    # The reference is the model selected in script 36 for this task.
    # Retrieve Step 67 reference configuration
    # ----------------------------------------------

    # The row for this task in the reoptimised settings table.
    previous_best = best_parameters.loc[

        best_parameters["Task"] == task_name

    ].iloc[0]

    # Feature list of the reference model, from JSON text.
    reference_features = json.loads(
        previous_best["Features"]
    )

    # Name of the reference configuration.
    reference_configuration = (
        previous_best["Configuration"]
    )

    # Validation MAE of the reference model. Every trial is compared with it.
    reference_mae = float(
        previous_best["MAE_MW"]
    )

    print(
        # Print the reference configuration.
        "Step 67 reference configuration:",
        reference_configuration
    )

    print(
        "Step 67 reference MAE:",
        round(reference_mae, 4)
    )

    # Becomes True once the reference model has been re-fitted and reproduced.
    reference_verified = False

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
    # Generate all feature-group combinations
    # ----------------------------------------------

    # All on/off patterns for the groups.
    combinations = list(

        product(
            [False, True],
            repeat=len(group_names)
        )
    )

    print(
        # Number of combinations: 2^k, where k is the number of groups. For the hourly task k = 7, so 128.
        "Feature configurations:",
        len(combinations)
    )

    # Results for this task.
    task_results = []

    # Validation MAE of the energy-only model, set when that trial is reached.
    energy_only_mae = None

    # Start the best MAE at infinity, so that the first trial becomes the best.
    best_mae = float("inf")

    # Best fitted model so far, kept for its feature importance.
    best_model = None

    # Feature list of the best model so far.
    best_features = None

    # ----------------------------------------------
    # Fit and score every combination.
    # Evaluate every configuration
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

        # Start from the mandatory features.
        features = mandatory.copy()

        # Add the features of each active group.
        for group in selected_groups:

            features.extend(groups[group])

        if selected_groups:

            # Name of the combination, for example "Energy + Wind + Solar".
            configuration = (

                "Energy + " +

                " + ".join(selected_groups)
            )

        else:

            # Name of the combination with no optional groups.
            configuration = "Energy only"

        # ------------------------------------------
        # Keep reoptimized parameters fixed
        # ------------------------------------------

        # Copy the reoptimised settings for this trial.
        params = base_params.copy()

        # Cap max_features at the number of features. scikit-learn cannot use more features per split than the model has. With
        # fewer features, the cap changes the setting, so it is recorded.
        params["max_features"] = min(

            base_params["max_features"],

            len(features)
        )

        # True when the cap was applied to this trial.
        max_features_capped = (

            params["max_features"]

            != base_params["max_features"]
        )

        if max_features_capped:

            # Count the capped trials.
            capped_configurations += 1

            print(

                # Message for a capped trial.
                f"max_features capped at "
                f"{params['max_features']} "
                f"for {configuration}"
            )

        # Inputs for this configuration.
        X_train = train[features]

        # Validation inputs for this configuration.
        X_validation = validation[features]

        # Forest with the reoptimised settings and this feature list.
        model = RandomForestRegressor(
            **params
        )

        # Start the fit timer.
        start_time = perf_counter()

        # Fit the forest on the training data.
        model.fit(X_train, y_train)

        # Time taken to fit, in seconds.
        training_time = (
            perf_counter() - start_time
        )

        # Count the fit.
        total_fits += 1

        # Predict the validation year.
        predictions = model.predict(
            X_validation
        )

        # Validation metrics for this configuration.
        metrics = calculate_metrics(

            y_validation,

            predictions
        )

        # ------------------------------------------
        # Record energy-only model
        # ------------------------------------------

        # The configuration with no optional groups is the energy-only model.
        if not selected_groups:

            # Store its MAE as the reference for the energy-only improvement.
            energy_only_mae = metrics["MAE_MW"]

            comparison_results.append({

                "Task": task_name,

                # Label for the energy-only model in the comparison table.
                "Model":
                    "Energy Only - Reoptimized Parameters",

                **metrics
            })

        # ------------------------------------------
        # Reproduce Step 67 reference model
        # ------------------------------------------

        # Find the trial that matches the reference feature list.
        if features == reference_features:

            # Check that the reference model gives the same MAE as in script 36 (within 0.0001 MW). If not, the script stops.
            if not np.isclose(

                metrics["MAE_MW"],

                reference_mae,

                atol=0.0001,

                rtol=0
            ):

                raise ValueError(

                    f"{task_name}: Step 67 reference "
                    "model could not be reproduced."
                )

            # Mark the reference as reproduced.
            reference_verified = True

            print(

                # Print the reproduced MAE.
                f"\nStep 67 reference reproduced: "
                f"{metrics['MAE_MW']:.4f} MW"
            )

            comparison_results.append({

                "Task": task_name,

                # Label for the reference model in the comparison table.
                "Model": "RF Step 3 - Reoptimization",

                **metrics
            })

        # ------------------------------------------
        # Calculate improvements
        # ------------------------------------------

        # Percentage improvement over the energy-only model: 100 x (energy-only MAE - trial MAE) / energy-only MAE.
        improvement_energy = (

            100 *

            (energy_only_mae - metrics["MAE_MW"])

            / energy_only_mae
        )

        # Percentage improvement over the reference model: 100 x (reference MAE - trial MAE) / reference MAE.
        improvement_reference = (

            100 *

            (reference_mae - metrics["MAE_MW"])

            / reference_mae
        )

        # Full record of this trial.
        result = {

            "Task": task_name,

            # Trial number within the task.
            "Trial": trial,

            # Name of the combination.
            "Configuration": configuration,

            "Number_of_Features": len(features),

            "Features": json.dumps(features),

            # One column per group, True or False.
            **dict(zip(group_names, flags)),

            # The reoptimised settings are stored as columns.
            **params,

            # Whether the cap was applied.
            "Max_Features_Capped":
                max_features_capped,

            **metrics,

            # Improvement over the energy-only model.
            "MAE_Improvement_vs_Energy_Percent":
                improvement_energy,

            "MAE_Improvement_vs_Step67_Percent":
                improvement_reference,

            # Training time of this trial.
            "Training_Time_Seconds":
                training_time
        }

        # Add the trial to this task's results.
        task_results.append(result)

        # Add the trial to the results of all tasks.
        all_results.append(result)

        # ------------------------------------------
        # Write the cumulative results after every trial, so that a crash does not lose the work.
        # Save progress
        # ------------------------------------------

        # Save the results so far.
        pd.DataFrame(all_results).to_csv(

            OUTPUT_DIR /
            "rf_final_feature_selection_results.csv",

            index=False
        )

        # ------------------------------------------
        # Keep the best model by validation MAE.
        # Record best model
        # ------------------------------------------

        # Compare with the best validation MAE so far.
        if metrics["MAE_MW"] < best_mae:

            best_mae = metrics["MAE_MW"]

            # Keep the fitted model.
            best_model = model

            # Keep a copy of its feature list.
            best_features = features.copy()

            # Report the new best trial.
            print(f"\nNEW BEST {task_name.upper()}")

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

                # Improvement over the reference, in percent.
                f"Improvement over Step 67: "
                f"{improvement_reference:.4f}%",

                flush=True
            )

        # Print progress every 10 trials and at the end.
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
                f"{(perf_counter() - experiment_start)/60:.2f}"
                " min",

                flush=True
            )

    # ==============================================
    # Section 7: choose the best configuration for this task, by validation MAE.
    # 7. IDENTIFY FINAL FEATURE CONFIGURATION
    # ==============================================

    # Check that the reference model was reached in the search.
    assert reference_verified

    # Check that every combination was evaluated.
    assert len(task_results) == len(combinations)

    # Table of this task's trials.
    task_df = pd.DataFrame(task_results)

    # Sort by validation MAE, then by trial number.
    task_df = task_df.sort_values(

        ["MAE_MW", "Trial"]
    )

    # The best trial.
    best = task_df.iloc[0]

    # The Step 67 reference is included in the search.

    # The reference is in the search, so the best trial cannot be worse than it (up to the tolerance).
    assert best["MAE_MW"] <= reference_mae + 0.0001

    # Store the best configuration.
    best_results.append(best.to_dict())

    print(

        # Header for the final best configuration.
        f"\n===== FINAL BEST {task_name.upper()} "
        "CONFIGURATION ====="
    )

    # Print the full row of the best trial.
    print(best.to_string())

    # Header for the selected feature list.
    print("\nSelected features:")

    # Print each selected feature.
    for feature in best_features:

        print(feature)

    comparison_results.append({

        "Task": task_name,

        # Label for the final model in the comparison table.
        "Model": "RF Step 4 - Final Feature Selection",

        "MAE_MW": best["MAE_MW"],

        "RMSE_MW": best["RMSE_MW"],

        "R2": best["R2"],

        "NMAE_Percent": best["NMAE_Percent"]
    })

    # Save the top 20 configurations.
    task_df.head(20).to_csv(

        OUTPUT_DIR /
        f"rf_{prefix}_final_top_20_features.csv",

        index=False
    )

    # ==============================================
    # Section 8: impurity importance of the selected features, from the best model.
    # 8. FEATURE IMPORTANCE
    # ==============================================

    # Table of the selected features and their importance. The importance is the total impurity reduction that each feature
    # gives across the forest, normalised to sum to 1.
    importance_df = pd.DataFrame({

        "Task": task_name,

        "Feature": best_features,

        "Importance":
            # Importance values of the best model.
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
    print("\n===== FINAL FEATURE IMPORTANCE =====")

    print(

        # Print the importance table, rounded to six decimals.
        importance_df.round(6).to_string(

            index=False
        )
    )

    # ----------------------------------------------
    # Horizontal bar chart of the importance of each selected feature.
    # Feature importance plot
    # ----------------------------------------------

    # Sort in ascending order, so the most important feature is at the top of the chart.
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

        f"{task_name} - Final RF Feature Importance"
    )

    plt.tight_layout()

    plt.savefig(

        OUTPUT_DIR /
        f"rf_{prefix}_final_feature_importance.png",

        dpi=300
    )

    plt.close()

    # ----------------------------------------------
    # Section 8b: bar chart of the validation MAE of the top 20 configurations, with the reference as a dashed line.
    # Top 20 configurations plot
    # ----------------------------------------------

    # The top 20 trials.
    top20 = task_df.head(20)

    # Create the figure.
    plt.figure(figsize=(13, 9))

    plt.barh(

        # Labels of the bars, reversed so that the best is at the top.
        top20["Configuration"][::-1],

        top20["MAE_MW"][::-1]
    )

    # Vertical line at the reference MAE.
    plt.axvline(

        reference_mae,

        linestyle="--",

        label="Step 67 reference model"
    )

    # Axis label.
    plt.xlabel("Validation MAE (MW)")

    plt.title(

        f"{task_name} - Final Top 20 Configurations"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(

        OUTPUT_DIR /
        f"rf_{prefix}_final_top_20_features.png",

        dpi=300
    )

    plt.close()


# ==================================================
# Section 9: save the tables.
# 9. SAVE FINAL FEATURE CONFIGURATIONS
# ==================================================

# All trials, both tasks.
results_df = pd.DataFrame(all_results)

# Best configuration per task.
best_df = pd.DataFrame(best_results)

best_df.to_csv(

    OUTPUT_DIR /
    # Name of the output file.
    "rf_final_best_feature_configurations.csv",

    index=False
)

# Stack the importance tables of both tasks and save them.
pd.concat(

    all_importances,

    ignore_index=True

).to_csv(

    OUTPUT_DIR /
    "rf_final_selected_feature_importance.csv",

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

                "Max_Features_Without":
                    row["max_features_Without"],

                "Max_Features_With":
                    row["max_features_With"],

                # True when the two configurations have the same max_features. If not, the difference may come from the cap and not from
                # the group.
                "Identical_Max_Features": (

                    row["max_features_Without"]

                    == row["max_features_With"]
                ),

                "MAE_Improvement_Percent":
                    improvement,

                # True when adding the group reduced the MAE.
                "Improved": improvement > 0
            })

# Table of all matched comparisons.
impact_df = pd.DataFrame(impact_results)

impact_df.to_csv(

    OUTPUT_DIR /
    # Save the matched comparisons.
    "rf_final_feature_group_impact.csv",

    index=False
)

# Summarise each group: number of comparisons, number that improved, the average, best and worst improvement.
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

    Identical_Max_Features_Comparisons=(
        "Identical_Max_Features", "sum"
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
    "rf_final_feature_group_impact_summary.csv",

    index=False
)


# ==================================================
# 11. COMPARE STEP 66 AND STEP 68
# ==================================================

# Section 11: match each configuration from script 35 with the same configuration after reoptimisation (script 37).
# Match identical feature configurations before
# and after hyperparameter reoptimization.

# Join the two tables on the task and the configuration name. validate="one_to_one" checks that each name appears once.
before_after = previous_results.merge(

    results_df,

    on=["Task", "Configuration"],

    suffixes=("_Step66", "_Step68"),

    validate="one_to_one"
)

# Check that every configuration was matched.
assert len(before_after) == len(results_df)

# Check that the feature lists are identical, so that only the hyperparameters differ.
assert (

    before_after["Features_Step66"]

    == before_after["Features_Step68"]

).all()

# Improvement from reoptimisation: 100 x (MAE before - MAE after) / MAE before.
before_after["MAE_Improvement_Percent"] = (

    100 *

    (

        before_after["MAE_MW_Step66"]

        - before_after["MAE_MW_Step68"]
    )

    / before_after["MAE_MW_Step66"]
)

# True when the reoptimised model is better.
before_after["Improved"] = (

    before_after["MAE_Improvement_Percent"] > 0
)

before_after.to_csv(

    OUTPUT_DIR /
    # Save the before-and-after table.
    "rf_feature_selection_before_after_reoptimization.csv",

    index=False
)

# Summarise the reoptimisation by task.
reoptimization_summary = before_after.groupby(

    "Task"

).agg(

    Configurations=(
        "Improved", "count"
    ),

    Improved_Configurations=(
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

reoptimization_summary.to_csv(

    OUTPUT_DIR /
    # Save the summary.
    "rf_feature_reoptimization_summary.csv",

    index=False
)


# ==================================================
# Section 12: combine the rows of the comparison table.
# 12. FINAL VALIDATION COMPARISON
# ==================================================

# Table of all the rows.
comparison = pd.DataFrame(comparison_results)

# Sort by task, then by MAE.
comparison = comparison.sort_values(

    ["Task", "MAE_MW"]
)

comparison.to_csv(

    OUTPUT_DIR /
    # Save the comparison.
    "rf_final_validation_comparison.csv",

    index=False
)


# ==================================================
# Section 13: join all stages of the study into one table, from the persistence forecast to this step.
# 13. OVERALL RANDOM FOREST PROGRESS
# ==================================================

# Results of the hyperparameter optimisation (script 34), which contains the persistence and original models.
step65 = pd.read_csv(

    PROCESSED_DIR /

    "hyperparameter_optimization" /

    "rf_optimization_final_comparison.csv"
)

# Results of the feature selection (script 35).
step66 = pd.read_csv(

    PREVIOUS_SELECTION_DIR /

    "rf_best_feature_configurations.csv"
)

# Rows of the progress table.
progress_results = []

for task_name in TASKS:

    # The original random forest, before any optimisation.
    original = step65.loc[

        (step65["Task"] == task_name)

        &

        (step65["Model"] == "Original Random Forest")

    ].iloc[0]

    # The random forest with optimised hyperparameters and energy-only features.
    optimized_energy = step65.loc[

        (step65["Task"] == task_name)

        &

        (
            step65["Model"]
            == "Simultaneously Optimized RF"
        )

    ].iloc[0]

    # The persistence forecast.
    persistence = step65.loc[

        (step65["Task"] == task_name)

        &

        (step65["Model"] == "Persistence")

    ].iloc[0]

    # The model with the features selected in script 35.
    selected = step66.loc[

        step66["Task"] == task_name

    ].iloc[0]

    # The model with the reoptimised hyperparameters.
    reoptimized = best_parameters.loc[

        best_parameters["Task"] == task_name

    ].iloc[0]

    # The final model from this script.
    final = best_df.loc[

        best_df["Task"] == task_name

    ].iloc[0]

    # The six stages in order, from the persistence forecast to the final model.
    stages = [

        ("Persistence", persistence),

        ("Original Energy-Only RF", original),

        ("RF Step 1 - Baseline Optimization",
         optimized_energy),

        ("RF Step 2 - Feature Selection",
         selected),

        ("RF Step 3 - Reoptimization",
         reoptimized),

        ("RF Step 4 - Final Feature Selection",
         final)
    ]

    # Loop over the stages.
    for stage_name, row in stages:

        progress_results.append({

            "Task": task_name,

            "Stage": stage_name,

            "MAE_MW": row["MAE_MW"],

            "RMSE_MW": row["RMSE_MW"],

            "R2": row["R2"],

            "NMAE_Percent": row["NMAE_Percent"],

            # Improvement over persistence for this stage: 100 x (persistence MAE - stage MAE) / persistence MAE.
            "Improvement_vs_Persistence_Percent": (

                100 *

                (persistence["MAE_MW"] - row["MAE_MW"])

                / persistence["MAE_MW"]
            )
        })

    # ----------------------------------------------
    # Plot complete optimization progress
    # ----------------------------------------------

    # Labels of the bars in the plot.
    labels = [

        "Persistence",

        "Original RF",

        "RF Step 1",

        "RF Step 2",

        "RF Step 3",

        "RF Step 4"
    ]

    # MAE of each stage, for the bar heights.
    values = [

        row["MAE_MW"]

        for _, row in stages
    ]

    plt.figure(figsize=(10, 5))

    # Vertical bars: one bar per stage.
    bars = plt.bar(labels, values)

    # Write the MAE value above each bar.
    plt.bar_label(

        bars,

        fmt="%.2f",

        padding=3
    )

    plt.ylabel("Validation MAE (MW)")

    plt.title(

        f"{task_name} - Complete RF Optimization"
    )

    # Set the vertical range, leaving room for the labels.
    plt.ylim(0, max(values) * 1.15)

    plt.xticks(rotation=20)

    plt.tight_layout()

    plt.savefig(

        OUTPUT_DIR /
        # Name of the output figure.
        f"rf_{task_name.lower()}_complete_progress.png",

        dpi=300
    )

    plt.close()

# Table of all stages for both tasks.
progress_df = pd.DataFrame(progress_results)

progress_df.to_csv(

    OUTPUT_DIR /
    # Save the progress table.
    "rf_complete_optimization_progress.csv",

    index=False
)


# ==================================================
# Section 14: print the results.
# 14. PRINT FINAL RESULTS
# ==================================================

# Header for the best configurations.
print("\n===== FINAL BEST FEATURE CONFIGURATIONS =====")

print(

    best_df[[

        "Task",

        "Configuration",

        "Number_of_Features",

        "MAE_MW",

        "RMSE_MW",

        "R2",

        "NMAE_Percent",

        "MAE_Improvement_vs_Step67_Percent"

    ]].round(4).to_string(index=False)
)

# Header for the group impact summary.
print("\n===== FINAL FEATURE GROUP IMPACT =====")

print(

    impact_summary.round(4).to_string(

        index=False
    )
)

# Header for the reoptimisation summary.
print("\n===== REOPTIMIZATION IMPACT =====")

print(

    reoptimization_summary.round(4).to_string(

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

# Header for the progress table.
print("\n===== COMPLETE RF OPTIMIZATION PROGRESS =====")

print(

    progress_df.round(4).to_string(

        index=False
    )
)


# ==================================================
# Section 15: totals for this experiment.
# 15. EXPERIMENT SUMMARY
# ==================================================

# Header for the summary.
print("\n===== EXPERIMENT SUMMARY =====")

# Total number of random-forest fits.
print("Random Forest fits:", total_fits)

# Number of trials across both tasks.
print("Feature configurations:", len(results_df))

# Number of matched pairs.
print("Matched feature comparisons:", len(impact_df))

print(

    # Number of configurations compared before and after reoptimisation.
    "Before/after reoptimization comparisons:",

    len(before_after)
)

print(

    # Number of configurations where max_features was reduced.
    "Configurations with capped max_features:",

    capped_configurations
)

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
print("\nSTEP 68 COMPLETED")
