# FILE PURPOSE (stage 71, final scientific error analysis): this script does not train any model. It reads the 2025
# test predictions saved by script 39, checks them, and analyses where and when the three models make errors. It covers
# error statistics and percentiles, grouped errors (temperature, season, weekday, holiday, demand level and change),
# residual autocorrelation, and paired moving-block bootstrap tests between the models, with a Holm correction for the
# primary comparisons. The analysis is on the 2025 test year, after the models were frozen.
# Statistical terms used below: the MAE difference between two models is a paired statistic, because both models predict
# the same hours. The bootstrap resamples the paired differences, not the two models separately.

from pathlib import Path
from time import perf_counter
# Imported but not used in this script. It is kept from an earlier version and has no effect on the results.
from itertools import combinations

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ==================================================
# Section 1: folders, the models analysed, the tasks and the bootstrap settings.
# 1. FILE PATHS AND SETTINGS
# ==================================================

# Folder of this script. The data folder is found relative to it.
BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"

# Folder with the predictions from script 39.
INPUT_DIR = PROCESSED_DIR / "final_model_evaluation"

# Output folder for this step.
OUTPUT_DIR = PROCESSED_DIR / "final_scientific_error_analysis"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Suffix of the processed data files.
SUFFIX = "_population_holidays_solar_hc_wind"

# The three models analysed.
MODELS = [
    "Persistence",
    "Linear Regression",
    "Random Forest"
]

# Maps each model name to its prediction column, for example "Random_Forest_MW".
MODEL_COLUMNS = {
    model: model.replace(" ", "_") + "_MW"
    for model in MODELS
}

# Settings for the two tasks.
TASKS = {
    "Hourly": {
        "target": "Target_Next_Hour",
        "temperature": "Temperature_C",
        "previous_demand": "Demand_t",
        # Expected number of hourly test rows (2025). The script stops if the count is different.
        "expected_count": 8746,
        # Hourly block lengths for the bootstrap, in hours: one day, three days and one week. The one-day block is the primary setting.
        "block_lengths": [24, 72, 168],
        # Largest autocorrelation lag for the hourly task: one week.
        "max_acf_lag": 168
    },
    "Daily": {
        "target": "Target_Next_Day_Baseload",
        "temperature": "Temperature_Mean_C",
        "previous_demand": "Baseload_d",
        "expected_count": 359,
        # Daily block lengths, in days: one week, two weeks and four weeks. The one-week block is the primary setting.
        "block_lengths": [7, 14, 28],
        # Largest autocorrelation lag for the daily task: thirty days.
        "max_acf_lag": 30
    }
}

# Number of bootstrap resamples for each comparison.
N_BOOTSTRAP = 5000

# Fixed seed, so that the bootstrap results can be reproduced.
RANDOM_STATE = 42

# Random number generator used by the bootstrap.
rng = np.random.default_rng(RANDOM_STATE)

# Start the timer for the whole experiment.
experiment_start = perf_counter()

# Results of the grouped analyses, collected for all tasks.
all_group_results = []
# Error statistics per task and model.
all_error_statistics = []
# The largest individual errors.
all_largest_errors = []
# Autocorrelation results.
all_acf_results = []
# Bootstrap results.
all_bootstrap_results = []
# The best model per month.
all_monthly_winners = []


# ==================================================
# Section 2: the error statistics of one model. They extend the metrics of the earlier scripts with percentiles and the largest error.
# 2. ERROR METRICS
# ==================================================

# Compute the error statistics for one set of predictions.
def calculate_error_metrics(actual, predicted):

    # Convert the actual values to floats.
    actual = np.asarray(actual, dtype=float)

    # Convert the predictions to floats.
    predicted = np.asarray(predicted, dtype=float)

    # Residual: actual minus predicted. A positive residual means under-prediction.
    residual = actual - predicted

    # Absolute error of each row.
    absolute_error = np.abs(residual)

    # MAE = (1/n) x sum of |residual|, in MW.
    mae = np.mean(absolute_error)

    # RMSE: the square root of the mean squared residual. It gives more weight to large errors.
    rmse = np.sqrt(np.mean(residual ** 2))

    # Total sum of squares: sum of (actual - mean of actual)^2.
    denominator = np.sum(
        (actual - actual.mean()) ** 2
    )

    # R2 = 1 - SS_residual / SS_total. The value is undefined when the actual values are constant, so NaN is returned.
    r2 = (
        1 - np.sum(residual ** 2) / denominator
        if denominator > 0
        else np.nan
    )

    return {
        # Number of rows.
        "Observations": len(actual),

        "Mean_Actual_MW": actual.mean(),

        "MAE_MW": mae,

        "RMSE_MW": rmse,

        "R2": r2,

        # NMAE: MAE as a percentage of the mean actual demand.
        "NMAE_Percent":
            100 * mae / actual.mean(),

        # Mean bias: the average of (predicted - actual). A positive value means over-prediction.
        "Mean_Bias_MW":
            np.mean(predicted - actual),

        # Median absolute error. It is robust to large errors, unlike the mean.
        "Median_Absolute_Error_MW":
            np.median(absolute_error),

        # 90th percentile of the absolute error: 10% of the errors are larger than this value.
        "P90_Absolute_Error_MW":
            np.percentile(absolute_error, 90),

        # 95th percentile of the absolute error.
        "P95_Absolute_Error_MW":
            np.percentile(absolute_error, 95),

        # 99th percentile of the absolute error: the size of the rare, large errors.
        "P99_Absolute_Error_MW":
            np.percentile(absolute_error, 99),

        # The largest absolute error in the period.
        "Maximum_Absolute_Error_MW":
            absolute_error.max()
    }


# ==================================================
# Section 3: map each month to a meteorological season (three full months each). This is a fixed rule, not a fitted one.
# 3. SEASON CLASSIFICATION
# ==================================================

# Return the season name of a month number.
def get_season(month):

    # December, January and February are winter.
    if month in [12, 1, 2]:
        return "Winter"

    if month in [3, 4, 5]:
        return "Spring"

    if month in [6, 7, 8]:
        return "Summer"

    return "Autumn"


# ==================================================
# Section 4: compute the error statistics for each group of rows, for example each season. Each group is compared with the
# persistence forecast.
# 4. GROUPED ERROR ANALYSIS
# ==================================================

# Compute the statistics of every model for every group of a column.
def analyze_groups(
    dataset,
    task,
    analysis_name,
    group_column
):

    # List of the result rows.
    results = []

    # Loop over the groups of the column.
    for group, subset in dataset.groupby(
        group_column,
        observed=True,
        sort=True
    ):

        # Skip empty groups.
        if len(subset) == 0:
            continue

        # MAE of the persistence forecast within this group. It is the reference for the improvement.
        persistence_mae = np.mean(
            np.abs(
                subset["Actual_MW"]
                - subset["Persistence_MW"]
            )
        )

        # Loop over the models.
        for model in MODELS:

            # Error statistics of this model within this group.
            metrics = calculate_error_metrics(
                subset["Actual_MW"],
                subset[MODEL_COLUMNS[model]]
            )

            # Improvement over persistence within the group: 100 x (persistence MAE - model MAE) / persistence MAE.
            improvement = (
                100
                * (persistence_mae - metrics["MAE_MW"])
                / persistence_mae
                if persistence_mae > 0
                else np.nan
            )

            # Store the row.
            results.append({
                "Task": task,

                "Analysis": analysis_name,

                "Group": str(group),

                "Model": model,

                **metrics,

                "Improvement_vs_Persistence_Percent":
                    improvement,

                # Flag for groups with fewer than 20 rows. The statistics of a small group are unreliable.
                "Small_Sample":
                    len(subset) < 20
            })

    # Return the table of all groups.
    return pd.DataFrame(results)


# ==================================================
# Section 5: bar charts of the MAE of each model for each group.
# 5. GROUPED ERROR PLOTS
# ==================================================

# Draw the bar chart for one grouped analysis.
def plot_group_analysis(
    results,
    task,
    analysis_name,
    group_order=None
):

    # Table with groups as rows and models as columns.
    pivot = results.pivot(
        index="Group",
        columns="Model",
        values="MAE_MW"
    )

    # Put the models in the fixed order.
    pivot = pivot.reindex(columns=MODELS)

    if group_order is not None:

        # Keep the groups in the requested order, and only those that are present.
        available = [
            group for group in group_order
            if group in pivot.index
        ]

        # Apply the order.
        pivot = pivot.reindex(available)

    # Grouped bar chart: one group of bars per category.
    ax = pivot.plot(
        kind="bar",
        figsize=(13, 6),
        rot=30
    )

    # Axis label.
    ax.set_ylabel("MAE (MW)")

    ax.set_xlabel(analysis_name)

    # Title with the task and the name of the analysis.
    ax.set_title(
        f"{task} - {analysis_name}, 2025"
    )

    # Legend for the models.
    ax.legend()

    plt.tight_layout()

    # File name made from the analysis name: lower case, with spaces and slashes replaced by underscores.
    filename = (
        analysis_name.lower()
        .replace(" ", "_")
        .replace("/", "_")
    )

    # Save the chart.
    plt.savefig(
        OUTPUT_DIR /
        f"{task.lower()}_{filename}.png",
        dpi=300
    )

    plt.close()


# ==================================================
# Section 6: the autocorrelation of the residuals at each lag. A large autocorrelation at a lag means that the model's
# errors are not independent over time, so the model misses part of the time structure.
# 6. TIME-AWARE RESIDUAL AUTOCORRELATION
# ==================================================

# Compute the residual autocorrelation of each model at lags 0 to max_lag.
def calculate_acf(dataset, task, max_lag):

    results = []

    # Time unit of the lags: hours or days.
    unit = "h" if task == "Hourly" else "D"

    # Timestamps of the rows.
    timestamps = pd.DatetimeIndex(
        dataset["Target_Timestamp"]
    )

    # Check that there are no duplicate timestamps. A duplicate would make the time shifts ambiguous.
    assert timestamps.is_unique

    # Loop over the models.
    for model in MODELS:

        # Residuals of this model, indexed by time.
        residuals = pd.Series(
            (
                dataset["Actual_MW"]
                - dataset[MODEL_COLUMNS[model]]
            ).to_numpy(),

            index=timestamps
        ).sort_index()

        # Loop over the lags. Lag 0 gives the autocorrelation of 1.
        for lag in range(max_lag + 1):

            # Copy the residuals so that the time index can be shifted.
            shifted = residuals.copy()

            # Move each residual forward by the lag, so that it lines up with the residual at that later time.
            shifted.index = (
                shifted.index
                + pd.to_timedelta(lag, unit=unit)
            )

            # Pair each residual with the residual at the later time. join="inner" keeps only the times present in both series.
            matched = pd.concat(
                [
                    residuals.rename("Current"),
                    shifted.rename("Lagged")
                ],
                axis=1,
                join="inner"
            ).dropna()

            # Pearson correlation between the current residual and the lagged residual. It is computed only when there are at least three pairs.
            correlation = (
                matched["Current"].corr(
                    matched["Lagged"]
                )
                if len(matched) >= 3
                else np.nan
            )

            # Store the row.
            results.append({
                "Task": task,
                "Model": model,
                "Lag": lag,
                # Unit of the lag.
                "Lag_Unit":
                    "Hours" if task == "Hourly"
                    else "Days",
                # Number of pairs used for the correlation.
                "Matched_Observations": len(matched),
                # Correlation at this lag.
                "Autocorrelation": correlation
            })

    # Return the table of all lags and models.
    return pd.DataFrame(results)


# ==================================================
# Section 7: a block bootstrap for the mean difference in absolute error between two models.
# 7. MOVING-BLOCK BOOTSTRAP
# ==================================================

# Test whether the MAE difference between two models is different from zero, allowing for dependence over time.
def moving_block_bootstrap(
    loss_difference,
    timestamps,
    block_length,
    task
):

    # The paired differences in absolute error for each row (reference error minus candidate error).
    loss_difference = np.asarray(
        loss_difference,
        dtype=float
    )

    # Timestamps of the rows.
    timestamps = pd.DatetimeIndex(timestamps)

    # Number of rows.
    n = len(loss_difference)

    # Time between two consecutive rows: one hour or one day.
    expected_interval = (
        pd.Timedelta(hours=1)
        if task == "Hourly"
        else pd.Timedelta(days=1)
    )

    # Blocks must not cross a gap in the data, because the time order would be broken inside the block.
    # Identify gaps so that bootstrap blocks
    # do not cross missing observations.

    # True where the time between two rows is not the expected interval.
    breaks = np.asarray(
        (timestamps[1:] - timestamps[:-1])
        != expected_interval
    )

    # Running count of the gaps, so that the number of gaps inside any window can be read off at once.
    cumulative_breaks = np.concatenate([
        [0],
        np.cumsum(breaks)
    ])

    # Possible start positions of a block of length block_length.
    starts = np.arange(
        n - block_length + 1
    )

    # Last position of each candidate block.
    ends = starts + block_length - 1

    # Keep the start positions whose blocks contain no gap: the gap count at the end equals the gap count at the start.
    valid_starts = starts[
        cumulative_breaks[ends]
        == cumulative_breaks[starts]
    ]

    if len(valid_starts) == 0:

        # Stop if no contiguous block of the requested length exists.
        raise ValueError(
            f"No contiguous blocks of length "
            f"{block_length} for {task}"
        )

    # Number of blocks per bootstrap sample: ceil(n / block_length), so that the sample is at least as long as the data.
    blocks_per_sample = int(
        np.ceil(n / block_length)
    )

    # Offsets within a block: 0, 1, ..., block_length - 1.
    offsets = np.arange(block_length)

    # Array of the bootstrap means.
    bootstrap_means = np.empty(N_BOOTSTRAP)

    # Observed mean difference: the MAE difference between the two models.
    observed_mean = loss_difference.mean()

    # Loop over the resamples.
    for iteration in range(N_BOOTSTRAP):

        # Draw the blocks at random, with replacement, from the valid start positions.
        selected_starts = rng.choice(
            valid_starts,
            size=blocks_per_sample,
            replace=True
        )

        # Expand each block into its row numbers: start + offset. The result is trimmed to n rows.
        indices = (
            selected_starts[:, None] + offsets
        ).ravel()[:n]

        # Mean difference of this resample.
        bootstrap_means[iteration] = (
            loss_difference[indices].mean()
        )

    # Centre the bootstrap distribution at zero. The bootstrap distribution is centred on the observed mean, so the centred
    # version approximates the distribution of the mean under the hypothesis that the two models have equal MAE.
    # Center the bootstrap distribution to
    # approximate the null distribution.

    # The bootstrap means minus their average.
    centered_distribution = (
        bootstrap_means - bootstrap_means.mean()
    )

    # Two-sided approximate p-value: the share of centred resamples at least as far from zero as the observed mean. The +1 in
    # the numerator and denominator means the p-value is never exactly zero.
    p_value = (
        1 + np.sum(
            np.abs(centered_distribution)
            >= abs(observed_mean)
        )
    ) / (N_BOOTSTRAP + 1)

    # The basic bootstrap interval reflects the bootstrap distribution around the observed mean.
    # Basic bootstrap confidence interval.

    # Lower limit of the 95% interval: 2 x observed mean - the 97.5th percentile of the bootstrap means.
    lower = (
        2 * observed_mean
        - np.percentile(bootstrap_means, 97.5)
    )

    # Upper limit of the 95% interval: 2 x observed mean - the 2.5th percentile of the bootstrap means.
    upper = (
        2 * observed_mean
        - np.percentile(bootstrap_means, 2.5)
    )

    # Return the statistics of this comparison.
    return {
        "Observations": n,

        "Block_Length": block_length,

        # Number of start positions whose blocks are contiguous. It is a check on the amount of data available for the block length.
        "Available_Contiguous_Blocks":
            len(valid_starts),

        "Bootstrap_Repetitions":
            N_BOOTSTRAP,

        # Observed MAE difference: reference MAE minus candidate MAE. A positive value means the candidate is better.
        "MAE_Difference_MW":
            observed_mean,

        "CI_95_Lower_MW": lower,

        "CI_95_Upper_MW": upper,

        # Approximate two-sided p-value.
        "Approximate_P_Value": p_value
    }


# ==================================================
# Section 8: load the saved 2025 predictions and check them against the original test data.
# 8. LOAD SAVED PREDICTIONS AND ORIGINAL FEATURES
# ==================================================

# Loop over the tasks.
for task, info in TASKS.items():

    # Lower-case name used in file names.
    prefix = task.lower()

    # Header for the task.
    print(f"\n===== {task.upper()} ERROR ANALYSIS =====")

    # Predictions of the three models for 2025, from script 39.
    predictions = pd.read_csv(
        INPUT_DIR /
        f"{prefix}_test_2025_predictions.csv"
    )

    # Original 2025 test data, for the features that are not in the predictions file.
    original = pd.read_csv(
        PROCESSED_DIR /
        f"{prefix}_test{SUFFIX}.csv",
        low_memory=False
    )

    # Convert the target date to a date (midnight).
    predictions["Target_Date"] = pd.to_datetime(
        predictions["Target_Date"]
    ).dt.normalize()

    # Convert the target timestamp to a datetime.
    predictions["Target_Timestamp"] = pd.to_datetime(
        predictions["Target_Timestamp"]
    )

    # Convert the original target date in the same way.
    original["Target_Date"] = pd.to_datetime(
        original["Target_Date"]
    ).dt.normalize()

    # For the hourly task, the timestamp is the date plus the hour.
    if task == "Hourly":

        # Build the timestamp from the date and the hour, as in script 39.
        original["Target_Timestamp"] = (
            original["Target_Date"]
            + pd.to_timedelta(
                original["Target_Hour"],
                unit="h"
            )
        )

    else:

        original["Target_Timestamp"] = (
            original["Target_Date"]
        )

    # Columns taken from the original test data: the target, the temperature, the previous demand and the calendar flags.
    original_columns = [
        "Target_Timestamp",
        info["target"],
        info["temperature"],
        info["previous_demand"],
        "DayOfWeek",
        "IsWeekend",
        "IsHoliday"
    ]

    if task == "Hourly":

        # The hour is needed for the hourly timestamp.
        original_columns.append("Target_Hour")

    # Join the predictions to the original data on the timestamp. validate="one_to_one" checks that each timestamp appears once on each side.
    dataset = predictions.merge(
        original[original_columns],
        on="Target_Timestamp",
        how="inner",
        validate="one_to_one"
    )

    # Sort by time.
    dataset = dataset.sort_values(
        "Target_Timestamp"
    ).reset_index(drop=True)

    # Check the number of predictions.
    assert len(predictions) == info["expected_count"]

    # Check the number of original rows.
    assert len(original) == info["expected_count"]

    # Check that the join did not lose any rows.
    assert len(dataset) == info["expected_count"]

    # Check that the actual values in the predictions file match the target column of the original data.
    assert np.allclose(
        dataset["Actual_MW"],
        dataset[info["target"]],
        atol=1e-8,
        rtol=0
    )

    # Check that the persistence forecast matches the previous-demand column. Both checks confirm that the two files are aligned.
    assert np.allclose(
        dataset["Persistence_MW"],
        dataset[info["previous_demand"]],
        atol=1e-8,
        rtol=0
    )

    # Check that every row is from 2025.
    assert dataset["Target_Date"].dt.year.eq(2025).all()

    # Report the number of verified rows.
    print("Verified observations:", len(dataset))

    # ==============================================
    # Section 9: re-compute the MAE of each model and check it against the values reported in script 39. The constants below
    # are copied from that output. They make sure that this analysis describes the same models.
    # 9. REPRODUCE FINAL MAE
    # ==============================================

    # Expected 2025 MAE of each model for each task, in MW.
    expected_mae = {
        "Hourly": {
            "Persistence": 36.1721,
            "Linear Regression": 20.0972,
            "Random Forest": 13.4681
        },
        "Daily": {
            "Persistence": 39.6546,
            "Linear Regression": 33.8251,
            "Random Forest": 28.6685
        }
    }

    # Loop over the models.
    for model in MODELS:

        metrics = calculate_error_metrics(
            dataset["Actual_MW"],
            dataset[MODEL_COLUMNS[model]]
        )

        # Check the MAE against the expected value, within 0.0001 MW.
        assert np.isclose(
            metrics["MAE_MW"],
            expected_mae[task][model],
            atol=0.0001,
            rtol=0
        )

        # Store the full error statistics for this model.
        all_error_statistics.append({
            "Task": task,
            "Model": model,
            **metrics
        })

        print(
            # Print the reproduced MAE.
            f"{model}: "
            f"MAE reproduced = "
            f"{metrics['MAE_MW']:.4f} MW"
        )

    # ==============================================
    # Section 10: add columns to the dataset that define the groups used in the analyses.
    # 10. CREATE ANALYSIS GROUPS
    # ==============================================

    # Calendar month of each row.
    dataset["Month"] = (
        dataset["Target_Date"].dt.month
    )

    # Season of each row, from the month.
    dataset["Season"] = (
        dataset["Month"].map(get_season)
    )

    # Names of the days of the week. The day numbers come from the calendar: 0 is Monday.
    day_names = {
        0: "Monday",
        1: "Tuesday",
        2: "Wednesday",
        3: "Thursday",
        4: "Friday",
        5: "Saturday",
        6: "Sunday"
    }

    # Name of the weekday of each row.
    dataset["Day_Name"] = (
        dataset["DayOfWeek"].map(day_names)
    )

    # Weekday or weekend.
    dataset["Day_Type"] = np.where(
        dataset["IsWeekend"] == 1,
        "Weekend",
        "Weekday"
    )

    # Holiday or regular day.
    dataset["Holiday_Type"] = np.where(
        dataset["IsHoliday"] == 1,
        "Holiday",
        "Regular day"
    )

    # ----------------------------------------------
    # Temperature ranges are fixed bands of 10 degrees Celsius, with narrower bands at the edges. The bands are fixed in advance.
    # Temperature ranges
    # ----------------------------------------------

    # Edges of the temperature bands. The lower edge is included and the upper edge is excluded (right=False below).
    temperature_bins = [
        -np.inf, -20, -10, 0, 10, 18, 25, 30,
        np.inf
    ]

    # Labels of the bands.
    temperature_labels = [
        "Below -20 C",
        "-20 to -10 C",
        "-10 to 0 C",
        "0 to 10 C",
        "10 to 18 C",
        "18 to 25 C",
        "25 to 30 C",
        "30 C and above"
    ]

    # Assign each row to its temperature band.
    dataset["Temperature_Range"] = pd.cut(
        dataset[info["temperature"]],
        bins=temperature_bins,
        labels=temperature_labels,
        right=False
    )

    # ----------------------------------------------
    # Quartiles: four groups of about the same size, from the lowest to the highest actual demand.
    # Actual demand quartiles
    # ----------------------------------------------

    # Labels of the four demand quartiles.
    demand_labels = [
        "Q1 - Lowest",
        "Q2 - Lower middle",
        "Q3 - Upper middle",
        "Q4 - Highest"
    ]

    # Split the rows into four groups of equal count by actual demand. retbins=True also returns the boundaries.
    dataset["Demand_Range"], demand_edges = pd.qcut(
        dataset["Actual_MW"],
        q=4,
        labels=demand_labels,
        retbins=True
    )

    # Header for the boundaries.
    print("\nActual demand quartile boundaries:")

    # Print the boundaries.
    print(np.round(demand_edges, 4))

    # ----------------------------------------------
    # Demand change: how much the demand moves from the forecast origin (the persistence value) to the target. The persistence
    # forecast assumes no change, so large changes are where the persistence forecast fails most.
    # Demand change from forecast origin
    # ----------------------------------------------

    # Actual demand minus the previous demand: the change that has to be forecast.
    dataset["Demand_Change_MW"] = (
        dataset["Actual_MW"]
        - dataset[info["previous_demand"]]
    )

    # Size of the change, ignoring the direction.
    dataset["Absolute_Demand_Change_MW"] = (
        dataset["Demand_Change_MW"].abs()
    )

    # Direction of the change: increasing, decreasing or unchanged.
    dataset["Demand_Change_Direction"] = np.select(
        [
            dataset["Demand_Change_MW"] < 0,
            dataset["Demand_Change_MW"] > 0
        ],
        [
            "Decreasing",
            "Increasing"
        ],
        default="Unchanged"
    )

    # Labels of the four quartiles of the absolute change.
    change_labels = [
        "Q1 - Smallest change",
        "Q2 - Moderate change",
        "Q3 - Large change",
        "Q4 - Largest change"
    ]

    # Split the rows into four groups of equal count by the size of the change.
    dataset["Demand_Change_Range"], change_edges = (
        pd.qcut(
            dataset["Absolute_Demand_Change_MW"],
            q=4,
            labels=change_labels,
            retbins=True
        )
    )

    # Header for the boundaries.
    print("\nAbsolute demand change boundaries:")

    # Print the boundaries.
    print(np.round(change_edges, 4))

    # Save the boundaries, so that the groups can be reproduced.
    # Save the numerical quartile definitions.

    # Table of the boundaries.
    pd.DataFrame({
        # Percentile of each boundary.
        "Boundary": [0, 25, 50, 75, 100],

        "Actual_Demand_MW": demand_edges,

        "Absolute_Demand_Change_MW": change_edges

    }).to_csv(
        OUTPUT_DIR /
        # Save the boundaries.
        f"{prefix}_quartile_boundaries.csv",
        index=False
    )

    # ==============================================
    # Section 11: run the grouped analyses. Each analysis is a list of groups; the group order is used for the tables and charts.
    # 11. RUN GROUPED ANALYSES
    # ==============================================

    # List of the analyses: name, column and group order.
    analyses = [
        (
            # Analysis by temperature band.
            "Temperature ranges",
            "Temperature_Range",
            temperature_labels
        ),
        (
            # Analysis by season.
            "Season",
            "Season",
            ["Winter", "Spring", "Summer", "Autumn"]
        ),
        (
            # Analysis by weekday.
            "Day of week",
            "Day_Name",
            list(day_names.values())
        ),
        (
            # Analysis by day type.
            "Weekday vs weekend",
            "Day_Type",
            ["Weekday", "Weekend"]
        ),
        (
            # Analysis by holiday status.
            "Holiday analysis",
            "Holiday_Type",
            ["Regular day", "Holiday"]
        ),
        (
            # Analysis by demand quartile.
            "Actual demand ranges",
            "Demand_Range",
            demand_labels
        ),
        (
            # Analysis by the size of the demand change.
            "Demand change magnitude",
            "Demand_Change_Range",
            change_labels
        ),
        (
            # Analysis by the direction of the change.
            "Demand change direction",
            "Demand_Change_Direction",
            ["Decreasing", "Unchanged", "Increasing"]
        )
    ]

    # The hour of the day is only used for the hourly task.
    if task == "Hourly":

        # Add the hour-of-day analysis: 24 groups, labelled 1 to 24.
        analyses.append((
            "Hour of day",
            "Target_Hour",
            [str(hour) for hour in range(1, 25)]
        ))

    # Loop over the analyses.
    for analysis_name, group_column, group_order in analyses:

        # Compute the grouped statistics.
        results = analyze_groups(
            dataset,
            task,
            analysis_name,
            group_column
        )

        # Store the results.
        all_group_results.append(results)

        # Draw the chart of the grouped results.
        plot_group_analysis(
            results,
            task,
            analysis_name,
            group_order
        )

        # Header for the table.
        print(f"\n===== {analysis_name.upper()} =====")

        # Table of the MAE of each model per group.
        display = results.pivot(
            index="Group",
            columns="Model",
            values="MAE_MW"
        )

        # Keep the groups in the requested order.
        display = display.reindex([
            group for group in group_order
            if group in display.index
        ])

        # Number of rows per group.
        counts = results.loc[
            results["Model"] == "Persistence"
        ].set_index("Group")["Observations"]

        # Add the number of rows as the first column.
        display.insert(
            0,
            "Observations",
            counts.reindex(display.index)
        )

        # Print the table.
        print(display.round(4).to_string())

    # ==============================================
    # Section 12: the model with the lowest MAE in each month.
    # 12. MONTHLY WINNING MODELS
    # ==============================================

    # Statistics per calendar month.
    monthly = analyze_groups(
        dataset,
        task,
        "Month",
        "Month"
    )

    # Keep the row with the lowest MAE in each month. idxmin returns the first row in case of a tie.
    winners = monthly.loc[
        monthly.groupby("Group")["MAE_MW"].idxmin()
    ].copy()

    # Convert the month label to an integer.
    winners["Month"] = winners["Group"].astype(int)

    winners = winners.sort_values("Month")

    # Store the winners.
    all_monthly_winners.append(winners)

    # Header for the table.
    print("\n===== MONTHLY WINNING MODELS =====")

    print(
        winners[
            ["Month", "Model", "MAE_MW"]
        ].round(4).to_string(index=False)
    )

    # ==============================================
    # Section 13: the 20 largest errors of each model, with the context of each error.
    # 13. LARGEST FORECASTING ERRORS
    # ==============================================

    # Loop over the models.
    for model in MODELS:

        # Copy the dataset so that the model-specific columns do not affect the others.
        model_data = dataset.copy()

        model_data["Model"] = model

        # Predictions of this model.
        model_data["Predicted_MW"] = (
            model_data[MODEL_COLUMNS[model]]
        )

        # Residual of this model.
        model_data["Residual_MW"] = (
            model_data["Actual_MW"]
            - model_data["Predicted_MW"]
        )

        # Absolute error of this model.
        model_data["Absolute_Error_MW"] = (
            model_data["Residual_MW"].abs()
        )

        # The 20 rows with the largest absolute errors.
        largest = model_data.nlargest(
            20,
            "Absolute_Error_MW"
        )

        # Columns kept in the table: the time, the actual and predicted values, the error, and the context (temperature, demand change, season and holiday).
        columns = [
            "Task",
            "Model",
            "Target_Timestamp",
            "Actual_MW",
            "Predicted_MW",
            "Residual_MW",
            "Absolute_Error_MW",
            info["temperature"],
            "Demand_Change_MW",
            "Season",
            "IsHoliday"
        ]

        # Keep only those columns.
        largest = largest[columns]

        # Store the table.
        all_largest_errors.append(largest)

        # Header for the five largest errors.
        print(f"\n===== TOP 5 ERRORS: {model} =====")

        print(
            # Print the five largest errors.
            largest.head(5).to_string(
                index=False,
                float_format=lambda x: f"{x:.4f}"
            )
        )

    # ==============================================
    # Section 14: the residual autocorrelation of each model, plotted and printed at selected lags.
    # 14. RESIDUAL AUTOCORRELATION
    # ==============================================

    # Compute the autocorrelation table for this task.
    acf = calculate_acf(
        dataset,
        task,
        info["max_acf_lag"]
    )

    # Store the table.
    all_acf_results.append(acf)

    # Create the figure.
    plt.figure(figsize=(13, 6))

    for model in MODELS:

        # Autocorrelation of one model.
        subset = acf.loc[acf["Model"] == model]

        # Line of the autocorrelation against the lag.
        plt.plot(
            subset["Lag"],
            subset["Autocorrelation"],
            label=model
        )

    # Horizontal line at zero: the value for independent residuals.
    plt.axhline(
        0,
        color="black",
        linewidth=0.8
    )

    plt.xlabel(
        # Axis label for the hourly task.
        "Lag (hours)"
        if task == "Hourly"
        else "Lag (days)"
    )

    # Axis label.
    plt.ylabel("Residual autocorrelation")

    plt.title(
        # Title of the figure.
        f"{task} - Residual Autocorrelation, 2025"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR /
        # Save the figure.
        f"{prefix}_residual_autocorrelation.png",
        dpi=300
    )

    plt.close()

    # Lags shown in the printed table: several short lags, one day, and one week for the hourly task. For the daily task: one
    # week and one month.
    selected_lags = (
        [1, 2, 3, 6, 12, 24, 48, 72, 168]
        if task == "Hourly"
        else [1, 2, 3, 7, 14, 28, 30]
    )

    # Header for the table.
    print("\n===== RESIDUAL AUTOCORRELATION =====")

    print(
        # Table of the autocorrelation at the selected lags, with lags as rows and models as columns.
        acf.loc[
            acf["Lag"].isin(selected_lags)
        ].pivot(
            index="Lag",
            columns="Model",
            values="Autocorrelation"
        ).round(4).to_string()
    )

    # ==============================================
    # Section 15: the empirical cumulative distribution of the absolute errors. At each error size, it shows the share of
    # rows with a smaller error.
    # 15. ABSOLUTE ERROR DISTRIBUTIONS
    # ==============================================

    # Create the figure.
    plt.figure(figsize=(11, 6))

    for model in MODELS:

        # Absolute errors of one model, sorted from the smallest to the largest.
        absolute_errors = np.sort(
            np.abs(
                dataset["Actual_MW"]
                - dataset[MODEL_COLUMNS[model]]
            )
        )

        # Position in the sorted list divided by n: the empirical cumulative probability.
        cumulative_probability = (
            np.arange(1, len(absolute_errors) + 1)
            / len(absolute_errors)
        )

        # Curve of the cumulative probability. A curve further to the left is better.
        plt.plot(
            absolute_errors,
            cumulative_probability,
            label=model
        )

    # Horizontal line at 0.95: the 95th percentile.
    plt.axhline(
        0.95,
        linestyle="--",
        color="black",
        label="95th percentile"
    )

    # Axis label.
    plt.xlabel("Absolute forecasting error (MW)")

    plt.ylabel("Cumulative probability")

    plt.title(
        # Title of the figure.
        f"{task} - Absolute Error Distribution, 2025"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR /
        # Save the figure.
        f"{prefix}_absolute_error_distribution.png",
        dpi=300
    )

    plt.close()

    # ==============================================
    # Section 16: paired comparisons of the models with the block bootstrap of section 7. The three pairs are linear regression
    # against random forest, persistence against random forest, and persistence against linear regression.
    # 16. PAIRED MOVING-BLOCK BOOTSTRAP
    # ==============================================

    # List of the pairs: (reference, candidate).
    model_pairs = [
        ("Linear Regression", "Random Forest"),
        ("Persistence", "Random Forest"),
        ("Persistence", "Linear Regression")
    ]

    # Loop over the pairs.
    for reference_model, candidate_model in model_pairs:

        # Absolute error of the reference model.
        reference_error = np.abs(
            dataset["Actual_MW"]
            - dataset[MODEL_COLUMNS[reference_model]]
        )

        # Absolute error of the candidate model.
        candidate_error = np.abs(
            dataset["Actual_MW"]
            - dataset[MODEL_COLUMNS[candidate_model]]
        )

        # Sign convention: a positive difference means that the candidate has the lower MAE.
        # Positive difference means the
        # candidate model has lower MAE.

        # Reference error minus candidate error for each row. The mean of this is the MAE difference.
        loss_difference = (
            reference_error - candidate_error
        )

        # Loop over the block lengths, for the sensitivity analysis.
        for block_length in info["block_lengths"]:

            print(
                # Header for the comparison.
                f"\nBootstrap: {task} | "
                f"{candidate_model} vs "
                f"{reference_model} | "
                f"Block length = {block_length}",
                flush=True
            )

            # Run the block bootstrap for this comparison and block length.
            result = moving_block_bootstrap(
                loss_difference,
                dataset["Target_Timestamp"],
                block_length,
                task
            )

            # Store the result with the names of the models.
            all_bootstrap_results.append({
                "Task": task,

                "Reference_Model": reference_model,

                "Candidate_Model": candidate_model,

                # Unit of the block length.
                "Block_Unit":
                    "Hours" if task == "Hourly"
                    else "Days",

                # Add the bootstrap statistics.
                **result
            })

            print(
                # Print the MAE difference.
                f"MAE improvement: "
                f"{result['MAE_Difference_MW']:.4f} MW"
            )

            print(
                # Print the 95% interval.
                f"95% CI: "
                f"[{result['CI_95_Lower_MW']:.4f}, "
                f"{result['CI_95_Upper_MW']:.4f}] MW"
            )

            print(
                # Print the approximate p-value.
                f"Approximate p-value: "
                f"{result['Approximate_P_Value']:.6f}"
            )


# ==================================================
# Section 17: combine the tables of all tasks and save them.
# 17. SAVE ALL ANALYSIS RESULTS
# ==================================================

# Grouped results of both tasks.
group_results = pd.concat(
    all_group_results,
    ignore_index=True
)

# Error statistics of both tasks.
error_statistics = pd.DataFrame(
    all_error_statistics
)

# Largest errors of both tasks.
largest_errors = pd.concat(
    all_largest_errors,
    ignore_index=True
)

# Autocorrelation of both tasks.
acf_results = pd.concat(
    all_acf_results,
    ignore_index=True
)

# Bootstrap results of both tasks.
bootstrap_results = pd.DataFrame(
    all_bootstrap_results
)

# Monthly winners of both tasks.
monthly_winners = pd.concat(
    all_monthly_winners,
    ignore_index=True
)

# Save the grouped results.
group_results.to_csv(
    OUTPUT_DIR / "grouped_error_analysis.csv",
    index=False
)

# Save the error statistics.
error_statistics.to_csv(
    OUTPUT_DIR / "absolute_error_statistics.csv",
    index=False
)

# Save the largest errors.
largest_errors.to_csv(
    OUTPUT_DIR / "largest_forecasting_errors.csv",
    index=False
)

# Save the autocorrelation results.
acf_results.to_csv(
    OUTPUT_DIR / "residual_autocorrelation.csv",
    index=False
)

# Save the monthly winners.
monthly_winners.to_csv(
    OUTPUT_DIR / "monthly_winning_models.csv",
    index=False
)


# ==================================================
# Section 18: the Holm correction. When many tests are run at the same time, some will look significant by chance. The
# Holm method controls the chance of at least one false positive across the primary tests.
# 18. MULTIPLE-COMPARISON CORRECTION
# ==================================================

# Six primary tests: three model pairs for each of two tasks.
# Holm correction for the six primary comparisons:
# three model pairs across two forecasting tasks.
#
# The primary block length is the one-day block for hourly and the one-week block for daily.
# Primary block lengths:
# Hourly = 24 hours
# Daily = 7 days
#
# The longer block lengths are reported, but they are not corrected for multiple comparisons.
# Longer blocks are sensitivity analyses.

# Flag the primary rows: hourly with a 24-hour block, or daily with a 7-day block.
bootstrap_results["Primary_Comparison"] = (
    (
        (bootstrap_results["Task"] == "Hourly")
        & (bootstrap_results["Block_Length"] == 24)
    )
    |
    (
        (bootstrap_results["Task"] == "Daily")
        & (bootstrap_results["Block_Length"] == 7)
    )
)

# Create the column. It is filled only for the primary rows.
bootstrap_results["Holm_Adjusted_P_Value"] = np.nan

# Primary rows, sorted from the smallest to the largest p-value.
primary = bootstrap_results.loc[
    bootstrap_results["Primary_Comparison"]
].sort_values("Approximate_P_Value")

# Number of primary tests: six.
m = len(primary)

# Holm adjustment. For the i-th smallest p-value, the adjusted value is the largest of (m - j + 1) x p_(j) for j up to i. The
# cumulative maximum keeps the adjusted values in order.
adjusted = np.maximum.accumulate(
    primary["Approximate_P_Value"].to_numpy()
    * np.arange(m, 0, -1)
)

# Cap the adjusted values at one.
adjusted = np.minimum(adjusted, 1.0)

# Store the adjusted p-values for the primary rows.
bootstrap_results.loc[
    primary.index,
    "Holm_Adjusted_P_Value"
] = adjusted

# True when the 95% interval does not contain zero, which means the difference is significant at about the 5% level for that comparison (before correction).
bootstrap_results["CI_Excludes_Zero"] = (
    (bootstrap_results["CI_95_Lower_MW"] > 0)
    |
    (bootstrap_results["CI_95_Upper_MW"] < 0)
)

# Save the bootstrap results.
bootstrap_results.to_csv(
    OUTPUT_DIR / "bootstrap_model_comparisons.csv",
    index=False
)


# ==================================================
# Section 19: plot the 95% interval of each primary comparison. An interval that does not cross the dashed zero line is
# evidence of a difference in MAE.
# 19. BOOTSTRAP CONFIDENCE INTERVAL PLOTS
# ==================================================

# Loop over the tasks.
for task in TASKS:

    # Primary comparisons of this task.
    subset = bootstrap_results.loc[
        (bootstrap_results["Task"] == task)
        & bootstrap_results["Primary_Comparison"]
    ].copy()

    # Label of each comparison: candidate versus reference.
    labels = (
        subset["Candidate_Model"]
        + " vs "
        + subset["Reference_Model"]
    )

    # Mean MAE difference: the point estimate.
    means = subset["MAE_Difference_MW"].to_numpy()

    # Lower limit of the interval.
    lower = subset["CI_95_Lower_MW"].to_numpy()

    # Upper limit of the interval.
    upper = subset["CI_95_Upper_MW"].to_numpy()

    # Vertical position of each comparison.
    positions = np.arange(len(subset))

    # Create the figure.
    plt.figure(figsize=(12, 5))

    # Horizontal line for each interval.
    plt.hlines(
        positions,
        lower,
        upper,
        linewidth=2
    )

    # Dot for the point estimate.
    plt.scatter(
        means,
        positions,
        s=50
    )

    # Label each row with its comparison.
    plt.yticks(positions, labels)

    # Dashed line at zero: no difference in MAE.
    plt.axvline(
        0,
        color="black",
        linestyle="--"
    )

    # Axis label: the MAE reduction, with the 95% interval.
    plt.xlabel(
        "MAE reduction (MW) with 95% bootstrap CI"
    )

    plt.title(
        # Title of the figure.
        f"{task} - Paired Model Comparison, 2025"
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR /
        # Save the figure.
        f"{task.lower()}_bootstrap_confidence_intervals.png",
        dpi=300
    )

    plt.close()


# ==================================================
# Section 20: print the error statistics of both tasks.
# 20. PRINT FINAL ERROR STATISTICS
# ==================================================

# Header for the table.
print("\n===== FINAL ABSOLUTE ERROR STATISTICS =====")

# Columns shown in the table.
display_columns = [
    "Task",
    "Model",
    "Observations",
    "MAE_MW",
    "Median_Absolute_Error_MW",
    "P90_Absolute_Error_MW",
    "P95_Absolute_Error_MW",
    "P99_Absolute_Error_MW",
    "Maximum_Absolute_Error_MW",
    "Mean_Bias_MW"
]

print(
    error_statistics[display_columns]
    .round(4)
    .to_string(index=False)
)


# ==================================================
# Section 21: print the primary comparisons and the sensitivity analysis.
# 21. PRINT STATISTICAL COMPARISONS
# ==================================================

# Header for the primary comparisons.
print("\n===== PRIMARY STATISTICAL COMPARISONS =====")

# Columns shown in the table.
bootstrap_columns = [
    "Task",
    "Reference_Model",
    "Candidate_Model",
    "Block_Length",
    "MAE_Difference_MW",
    "CI_95_Lower_MW",
    "CI_95_Upper_MW",
    "Approximate_P_Value",
    "Holm_Adjusted_P_Value"
]

print(
    # Print the primary comparisons, rounded to six decimals.
    bootstrap_results.loc[
        bootstrap_results["Primary_Comparison"],
        bootstrap_columns
    ].round(6).to_string(index=False)
)

# Header for the sensitivity analysis.
print("\n===== BLOCK LENGTH SENSITIVITY =====")

print(
    # Print every comparison and block length, including the sensitivity analyses.
    bootstrap_results[[
        "Task",
        "Reference_Model",
        "Candidate_Model",
        "Block_Length",
        "Available_Contiguous_Blocks",
        "MAE_Difference_MW",
        "CI_95_Lower_MW",
        "CI_95_Upper_MW",
        "Approximate_P_Value"
    ]].round(6).to_string(index=False)
)


# ==================================================
# Section 22: checks on the sizes of the results. If one fails, the script stops.
# 22. EXPERIMENT VERIFICATION
# ==================================================

# Two tasks, three models: six error-statistics rows.
assert len(error_statistics) == 6

# Two tasks, three models, twenty largest errors each: 120 rows.
assert len(largest_errors) == 120

# Two tasks, three pairs, three block lengths: 18 comparisons.
assert len(bootstrap_results) == 18

# Six primary comparisons.
assert bootstrap_results[
    "Primary_Comparison"
].sum() == 6

# Two tasks, twelve months: 24 monthly winners.
assert len(monthly_winners) == 24

# Header for the summary.
print("\n===== EXPERIMENT SUMMARY =====")

# This line is fixed text, not a computed value. It records that no model is trained in this script.
print("Models retrained: 0")

# Fixed text, as above: no hyperparameter is changed here.
print("Hyperparameters modified: 0")

# Fixed text, as above: no feature set is changed here.
print("Feature configurations modified: 0")

# Fixed text that repeats the expected count of the hourly test set.
print("Hourly observations: 8746")

# Fixed text that repeats the expected count of the daily test set.
print("Daily observations: 359")

# Number of error-statistics rows.
print("Error statistics:", len(error_statistics))

# Number of grouped rows.
print("Grouped error results:", len(group_results))

# Number of largest-error rows.
print("Largest errors recorded:", len(largest_errors))

# Number of autocorrelation rows.
print("Autocorrelation results:", len(acf_results))

# Number of bootstrap comparisons.
print("Bootstrap comparisons:", len(bootstrap_results))

print(
    # Total number of resamples: comparisons x 5000.
    "Total bootstrap repetitions:",
    len(bootstrap_results) * N_BOOTSTRAP
)

print(
    # Number of primary comparisons (six).
    "Primary statistical comparisons:",
    bootstrap_results["Primary_Comparison"].sum()
)

print(
    # Number of grouped rows with fewer than 20 observations.
    "Small-sample group results:",
    group_results["Small_Sample"].sum()
)

print(
    # Wall-clock time, in seconds.
    "Total experiment duration:",
    round(perf_counter() - experiment_start, 2),
    "seconds"
)

# Where the outputs are saved.
print("Results directory:", OUTPUT_DIR)

# Completion message for the stage.
print("\nSTEP 71 COMPLETED")

# Final message.
print("FINAL SCIENTIFIC ERROR ANALYSIS COMPLETED")


