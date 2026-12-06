
from pathlib import Path
from time import perf_counter
from itertools import combinations

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ==================================================
# 1. FILE PATHS AND SETTINGS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"

INPUT_DIR = PROCESSED_DIR / "final_model_evaluation"

OUTPUT_DIR = PROCESSED_DIR / "final_scientific_error_analysis"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SUFFIX = "_population_holidays_solar_hc_wind"

MODELS = [
    "Persistence",
    "Linear Regression",
    "Random Forest"
]

MODEL_COLUMNS = {
    model: model.replace(" ", "_") + "_MW"
    for model in MODELS
}

TASKS = {
    "Hourly": {
        "target": "Target_Next_Hour",
        "temperature": "Temperature_C",
        "previous_demand": "Demand_t",
        "expected_count": 8746,
        "block_lengths": [24, 72, 168],
        "max_acf_lag": 168
    },
    "Daily": {
        "target": "Target_Next_Day_Baseload",
        "temperature": "Temperature_Mean_C",
        "previous_demand": "Baseload_d",
        "expected_count": 359,
        "block_lengths": [7, 14, 28],
        "max_acf_lag": 30
    }
}

N_BOOTSTRAP = 5000

RANDOM_STATE = 42

rng = np.random.default_rng(RANDOM_STATE)

experiment_start = perf_counter()

all_group_results = []
all_error_statistics = []
all_largest_errors = []
all_acf_results = []
all_bootstrap_results = []
all_monthly_winners = []


# ==================================================
# 2. ERROR METRICS
# ==================================================

def calculate_error_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)

    predicted = np.asarray(predicted, dtype=float)

    residual = actual - predicted

    absolute_error = np.abs(residual)

    mae = np.mean(absolute_error)

    rmse = np.sqrt(np.mean(residual ** 2))

    denominator = np.sum(
        (actual - actual.mean()) ** 2
    )

    r2 = (
        1 - np.sum(residual ** 2) / denominator
        if denominator > 0
        else np.nan
    )

    return {
        "Observations": len(actual),

        "Mean_Actual_MW": actual.mean(),

        "MAE_MW": mae,

        "RMSE_MW": rmse,

        "R2": r2,

        "NMAE_Percent":
            100 * mae / actual.mean(),

        "Mean_Bias_MW":
            np.mean(predicted - actual),

        "Median_Absolute_Error_MW":
            np.median(absolute_error),

        "P90_Absolute_Error_MW":
            np.percentile(absolute_error, 90),

        "P95_Absolute_Error_MW":
            np.percentile(absolute_error, 95),

        "P99_Absolute_Error_MW":
            np.percentile(absolute_error, 99),

        "Maximum_Absolute_Error_MW":
            absolute_error.max()
    }


# ==================================================
# 3. SEASON CLASSIFICATION
# ==================================================

def get_season(month):

    if month in [12, 1, 2]:
        return "Winter"

    if month in [3, 4, 5]:
        return "Spring"

    if month in [6, 7, 8]:
        return "Summer"

    return "Autumn"


# ==================================================
# 4. GROUPED ERROR ANALYSIS
# ==================================================

def analyze_groups(
    dataset,
    task,
    analysis_name,
    group_column
):

    results = []

    for group, subset in dataset.groupby(
        group_column,
        observed=True,
        sort=True
    ):

        if len(subset) == 0:
            continue

        persistence_mae = np.mean(
            np.abs(
                subset["Actual_MW"]
                - subset["Persistence_MW"]
            )
        )

        for model in MODELS:

            metrics = calculate_error_metrics(
                subset["Actual_MW"],
                subset[MODEL_COLUMNS[model]]
            )

            improvement = (
                100
                * (persistence_mae - metrics["MAE_MW"])
                / persistence_mae
                if persistence_mae > 0
                else np.nan
            )

            results.append({
                "Task": task,

                "Analysis": analysis_name,

                "Group": str(group),

                "Model": model,

                **metrics,

                "Improvement_vs_Persistence_Percent":
                    improvement,

                "Small_Sample":
                    len(subset) < 20
            })

    return pd.DataFrame(results)


# ==================================================
# 5. GROUPED ERROR PLOTS
# ==================================================

def plot_group_analysis(
    results,
    task,
    analysis_name,
    group_order=None
):

    pivot = results.pivot(
        index="Group",
        columns="Model",
        values="MAE_MW"
    )

    pivot = pivot.reindex(columns=MODELS)

    if group_order is not None:

        available = [
            group for group in group_order
            if group in pivot.index
        ]

        pivot = pivot.reindex(available)

    ax = pivot.plot(
        kind="bar",
        figsize=(13, 6),
        rot=30
    )

    ax.set_ylabel("MAE (MW)")

    ax.set_xlabel(analysis_name)

    ax.set_title(
        f"{task} - {analysis_name}, 2025"
    )

    ax.legend()

    plt.tight_layout()

    filename = (
        analysis_name.lower()
        .replace(" ", "_")
        .replace("/", "_")
    )

    plt.savefig(
        OUTPUT_DIR /
        f"{task.lower()}_{filename}.png",
        dpi=300
    )

    plt.close()


# ==================================================
# 6. TIME-AWARE RESIDUAL AUTOCORRELATION
# ==================================================

def calculate_acf(dataset, task, max_lag):

    results = []

    unit = "h" if task == "Hourly" else "D"

    timestamps = pd.DatetimeIndex(
        dataset["Target_Timestamp"]
    )

    assert timestamps.is_unique

    for model in MODELS:

        residuals = pd.Series(
            (
                dataset["Actual_MW"]
                - dataset[MODEL_COLUMNS[model]]
            ).to_numpy(),

            index=timestamps
        ).sort_index()

        for lag in range(max_lag + 1):

            shifted = residuals.copy()

            shifted.index = (
                shifted.index
                + pd.to_timedelta(lag, unit=unit)
            )

            matched = pd.concat(
                [
                    residuals.rename("Current"),
                    shifted.rename("Lagged")
                ],
                axis=1,
                join="inner"
            ).dropna()

            correlation = (
                matched["Current"].corr(
                    matched["Lagged"]
                )
                if len(matched) >= 3
                else np.nan
            )

            results.append({
                "Task": task,
                "Model": model,
                "Lag": lag,
                "Lag_Unit":
                    "Hours" if task == "Hourly"
                    else "Days",
                "Matched_Observations": len(matched),
                "Autocorrelation": correlation
            })

    return pd.DataFrame(results)


# ==================================================
# 7. MOVING-BLOCK BOOTSTRAP
# ==================================================

def moving_block_bootstrap(
    loss_difference,
    timestamps,
    block_length,
    task
):

    loss_difference = np.asarray(
        loss_difference,
        dtype=float
    )

    timestamps = pd.DatetimeIndex(timestamps)

    n = len(loss_difference)

    expected_interval = (
        pd.Timedelta(hours=1)
        if task == "Hourly"
        else pd.Timedelta(days=1)
    )

    # Identify gaps so that bootstrap blocks
    # do not cross missing observations.

    breaks = np.asarray(
        (timestamps[1:] - timestamps[:-1])
        != expected_interval
    )

    cumulative_breaks = np.concatenate([
        [0],
        np.cumsum(breaks)
    ])

    starts = np.arange(
        n - block_length + 1
    )

    ends = starts + block_length - 1

    valid_starts = starts[
        cumulative_breaks[ends]
        == cumulative_breaks[starts]
    ]

    if len(valid_starts) == 0:

        raise ValueError(
            f"No contiguous blocks of length "
            f"{block_length} for {task}"
        )

    blocks_per_sample = int(
        np.ceil(n / block_length)
    )

    offsets = np.arange(block_length)

    bootstrap_means = np.empty(N_BOOTSTRAP)

    observed_mean = loss_difference.mean()

    for iteration in range(N_BOOTSTRAP):

        selected_starts = rng.choice(
            valid_starts,
            size=blocks_per_sample,
            replace=True
        )

        indices = (
            selected_starts[:, None] + offsets
        ).ravel()[:n]

        bootstrap_means[iteration] = (
            loss_difference[indices].mean()
        )

    # Center the bootstrap distribution to
    # approximate the null distribution.

    centered_distribution = (
        bootstrap_means - bootstrap_means.mean()
    )

    p_value = (
        1 + np.sum(
            np.abs(centered_distribution)
            >= abs(observed_mean)
        )
    ) / (N_BOOTSTRAP + 1)

    # Basic bootstrap confidence interval.

    lower = (
        2 * observed_mean
        - np.percentile(bootstrap_means, 97.5)
    )

    upper = (
        2 * observed_mean
        - np.percentile(bootstrap_means, 2.5)
    )

    return {
        "Observations": n,

        "Block_Length": block_length,

        "Available_Contiguous_Blocks":
            len(valid_starts),

        "Bootstrap_Repetitions":
            N_BOOTSTRAP,

        "MAE_Difference_MW":
            observed_mean,

        "CI_95_Lower_MW": lower,

        "CI_95_Upper_MW": upper,

        "Approximate_P_Value": p_value
    }


# ==================================================
# 8. LOAD SAVED PREDICTIONS AND ORIGINAL FEATURES
# ==================================================

for task, info in TASKS.items():

    prefix = task.lower()

    print(f"\n===== {task.upper()} ERROR ANALYSIS =====")

    predictions = pd.read_csv(
        INPUT_DIR /
        f"{prefix}_test_2025_predictions.csv"
    )

    original = pd.read_csv(
        PROCESSED_DIR /
        f"{prefix}_test{SUFFIX}.csv",
        low_memory=False
    )

    predictions["Target_Date"] = pd.to_datetime(
        predictions["Target_Date"]
    ).dt.normalize()

    predictions["Target_Timestamp"] = pd.to_datetime(
        predictions["Target_Timestamp"]
    )

    original["Target_Date"] = pd.to_datetime(
        original["Target_Date"]
    ).dt.normalize()

    if task == "Hourly":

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

        original_columns.append("Target_Hour")

    dataset = predictions.merge(
        original[original_columns],
        on="Target_Timestamp",
        how="inner",
        validate="one_to_one"
    )

    dataset = dataset.sort_values(
        "Target_Timestamp"
    ).reset_index(drop=True)

    assert len(predictions) == info["expected_count"]

    assert len(original) == info["expected_count"]

    assert len(dataset) == info["expected_count"]

    assert np.allclose(
        dataset["Actual_MW"],
        dataset[info["target"]],
        atol=1e-8,
        rtol=0
    )

    assert np.allclose(
        dataset["Persistence_MW"],
        dataset[info["previous_demand"]],
        atol=1e-8,
        rtol=0
    )

    assert dataset["Target_Date"].dt.year.eq(2025).all()

    print("Verified observations:", len(dataset))

    # ==============================================
    # 9. REPRODUCE FINAL MAE
    # ==============================================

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

    for model in MODELS:

        metrics = calculate_error_metrics(
            dataset["Actual_MW"],
            dataset[MODEL_COLUMNS[model]]
        )

        assert np.isclose(
            metrics["MAE_MW"],
            expected_mae[task][model],
            atol=0.0001,
            rtol=0
        )

        all_error_statistics.append({
            "Task": task,
            "Model": model,
            **metrics
        })

        print(
            f"{model}: "
            f"MAE reproduced = "
            f"{metrics['MAE_MW']:.4f} MW"
        )

    # ==============================================
    # 10. CREATE ANALYSIS GROUPS
    # ==============================================

    dataset["Month"] = (
        dataset["Target_Date"].dt.month
    )

    dataset["Season"] = (
        dataset["Month"].map(get_season)
    )

    day_names = {
        0: "Monday",
        1: "Tuesday",
        2: "Wednesday",
        3: "Thursday",
        4: "Friday",
        5: "Saturday",
        6: "Sunday"
    }

    dataset["Day_Name"] = (
        dataset["DayOfWeek"].map(day_names)
    )

    dataset["Day_Type"] = np.where(
        dataset["IsWeekend"] == 1,
        "Weekend",
        "Weekday"
    )

    dataset["Holiday_Type"] = np.where(
        dataset["IsHoliday"] == 1,
        "Holiday",
        "Regular day"
    )

    # ----------------------------------------------
    # Temperature ranges
    # ----------------------------------------------

    temperature_bins = [
        -np.inf, -20, -10, 0, 10, 18, 25, 30,
        np.inf
    ]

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

    dataset["Temperature_Range"] = pd.cut(
        dataset[info["temperature"]],
        bins=temperature_bins,
        labels=temperature_labels,
        right=False
    )

    # ----------------------------------------------
    # Actual demand quartiles
    # ----------------------------------------------

    demand_labels = [
        "Q1 - Lowest",
        "Q2 - Lower middle",
        "Q3 - Upper middle",
        "Q4 - Highest"
    ]

    dataset["Demand_Range"], demand_edges = pd.qcut(
        dataset["Actual_MW"],
        q=4,
        labels=demand_labels,
        retbins=True
    )

    print("\nActual demand quartile boundaries:")

    print(np.round(demand_edges, 4))

    # ----------------------------------------------
    # Demand change from forecast origin
    # ----------------------------------------------

    dataset["Demand_Change_MW"] = (
        dataset["Actual_MW"]
        - dataset[info["previous_demand"]]
    )

    dataset["Absolute_Demand_Change_MW"] = (
        dataset["Demand_Change_MW"].abs()
    )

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

    change_labels = [
        "Q1 - Smallest change",
        "Q2 - Moderate change",
        "Q3 - Large change",
        "Q4 - Largest change"
    ]

    dataset["Demand_Change_Range"], change_edges = (
        pd.qcut(
            dataset["Absolute_Demand_Change_MW"],
            q=4,
            labels=change_labels,
            retbins=True
        )
    )

    print("\nAbsolute demand change boundaries:")

    print(np.round(change_edges, 4))

    # Save the numerical quartile definitions.

    pd.DataFrame({
        "Boundary": [0, 25, 50, 75, 100],

        "Actual_Demand_MW": demand_edges,

        "Absolute_Demand_Change_MW": change_edges

    }).to_csv(
        OUTPUT_DIR /
        f"{prefix}_quartile_boundaries.csv",
        index=False
    )

    # ==============================================
    # 11. RUN GROUPED ANALYSES
    # ==============================================

    analyses = [
        (
            "Temperature ranges",
            "Temperature_Range",
            temperature_labels
        ),
        (
            "Season",
            "Season",
            ["Winter", "Spring", "Summer", "Autumn"]
        ),
        (
            "Day of week",
            "Day_Name",
            list(day_names.values())
        ),
        (
            "Weekday vs weekend",
            "Day_Type",
            ["Weekday", "Weekend"]
        ),
        (
            "Holiday analysis",
            "Holiday_Type",
            ["Regular day", "Holiday"]
        ),
        (
            "Actual demand ranges",
            "Demand_Range",
            demand_labels
        ),
        (
            "Demand change magnitude",
            "Demand_Change_Range",
            change_labels
        ),
        (
            "Demand change direction",
            "Demand_Change_Direction",
            ["Decreasing", "Unchanged", "Increasing"]
        )
    ]

    if task == "Hourly":

        analyses.append((
            "Hour of day",
            "Target_Hour",
            [str(hour) for hour in range(1, 25)]
        ))

    for analysis_name, group_column, group_order in analyses:

        results = analyze_groups(
            dataset,
            task,
            analysis_name,
            group_column
        )

        all_group_results.append(results)

        plot_group_analysis(
            results,
            task,
            analysis_name,
            group_order
        )

        print(f"\n===== {analysis_name.upper()} =====")

        display = results.pivot(
            index="Group",
            columns="Model",
            values="MAE_MW"
        )

        display = display.reindex([
            group for group in group_order
            if group in display.index
        ])

        counts = results.loc[
            results["Model"] == "Persistence"
        ].set_index("Group")["Observations"]

        display.insert(
            0,
            "Observations",
            counts.reindex(display.index)
        )

        print(display.round(4).to_string())

    # ==============================================
    # 12. MONTHLY WINNING MODELS
    # ==============================================

    monthly = analyze_groups(
        dataset,
        task,
        "Month",
        "Month"
    )

    winners = monthly.loc[
        monthly.groupby("Group")["MAE_MW"].idxmin()
    ].copy()

    winners["Month"] = winners["Group"].astype(int)

    winners = winners.sort_values("Month")

    all_monthly_winners.append(winners)

    print("\n===== MONTHLY WINNING MODELS =====")

    print(
        winners[
            ["Month", "Model", "MAE_MW"]
        ].round(4).to_string(index=False)
    )

    # ==============================================
    # 13. LARGEST FORECASTING ERRORS
    # ==============================================

    for model in MODELS:

        model_data = dataset.copy()

        model_data["Model"] = model

        model_data["Predicted_MW"] = (
            model_data[MODEL_COLUMNS[model]]
        )

        model_data["Residual_MW"] = (
            model_data["Actual_MW"]
            - model_data["Predicted_MW"]
        )

        model_data["Absolute_Error_MW"] = (
            model_data["Residual_MW"].abs()
        )

        largest = model_data.nlargest(
            20,
            "Absolute_Error_MW"
        )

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

        largest = largest[columns]

        all_largest_errors.append(largest)

        print(f"\n===== TOP 5 ERRORS: {model} =====")

        print(
            largest.head(5).to_string(
                index=False,
                float_format=lambda x: f"{x:.4f}"
            )
        )

    # ==============================================
    # 14. RESIDUAL AUTOCORRELATION
    # ==============================================

    acf = calculate_acf(
        dataset,
        task,
        info["max_acf_lag"]
    )

    all_acf_results.append(acf)

    plt.figure(figsize=(13, 6))

    for model in MODELS:

        subset = acf.loc[acf["Model"] == model]

        plt.plot(
            subset["Lag"],
            subset["Autocorrelation"],
            label=model
        )

    plt.axhline(
        0,
        color="black",
        linewidth=0.8
    )

    plt.xlabel(
        "Lag (hours)"
        if task == "Hourly"
        else "Lag (days)"
    )

    plt.ylabel("Residual autocorrelation")

    plt.title(
        f"{task} - Residual Autocorrelation, 2025"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR /
        f"{prefix}_residual_autocorrelation.png",
        dpi=300
    )

    plt.close()

    selected_lags = (
        [1, 2, 3, 6, 12, 24, 48, 72, 168]
        if task == "Hourly"
        else [1, 2, 3, 7, 14, 28, 30]
    )

    print("\n===== RESIDUAL AUTOCORRELATION =====")

    print(
        acf.loc[
            acf["Lag"].isin(selected_lags)
        ].pivot(
            index="Lag",
            columns="Model",
            values="Autocorrelation"
        ).round(4).to_string()
    )

    # ==============================================
    # 15. ABSOLUTE ERROR DISTRIBUTIONS
    # ==============================================

    plt.figure(figsize=(11, 6))

    for model in MODELS:

        absolute_errors = np.sort(
            np.abs(
                dataset["Actual_MW"]
                - dataset[MODEL_COLUMNS[model]]
            )
        )

        cumulative_probability = (
            np.arange(1, len(absolute_errors) + 1)
            / len(absolute_errors)
        )

        plt.plot(
            absolute_errors,
            cumulative_probability,
            label=model
        )

    plt.axhline(
        0.95,
        linestyle="--",
        color="black",
        label="95th percentile"
    )

    plt.xlabel("Absolute forecasting error (MW)")

    plt.ylabel("Cumulative probability")

    plt.title(
        f"{task} - Absolute Error Distribution, 2025"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR /
        f"{prefix}_absolute_error_distribution.png",
        dpi=300
    )

    plt.close()

    # ==============================================
    # 16. PAIRED MOVING-BLOCK BOOTSTRAP
    # ==============================================

    model_pairs = [
        ("Linear Regression", "Random Forest"),
        ("Persistence", "Random Forest"),
        ("Persistence", "Linear Regression")
    ]

    for reference_model, candidate_model in model_pairs:

        reference_error = np.abs(
            dataset["Actual_MW"]
            - dataset[MODEL_COLUMNS[reference_model]]
        )

        candidate_error = np.abs(
            dataset["Actual_MW"]
            - dataset[MODEL_COLUMNS[candidate_model]]
        )

        # Positive difference means the
        # candidate model has lower MAE.

        loss_difference = (
            reference_error - candidate_error
        )

        for block_length in info["block_lengths"]:

            print(
                f"\nBootstrap: {task} | "
                f"{candidate_model} vs "
                f"{reference_model} | "
                f"Block length = {block_length}",
                flush=True
            )

            result = moving_block_bootstrap(
                loss_difference,
                dataset["Target_Timestamp"],
                block_length,
                task
            )

            all_bootstrap_results.append({
                "Task": task,

                "Reference_Model": reference_model,

                "Candidate_Model": candidate_model,

                "Block_Unit":
                    "Hours" if task == "Hourly"
                    else "Days",

                **result
            })

            print(
                f"MAE improvement: "
                f"{result['MAE_Difference_MW']:.4f} MW"
            )

            print(
                f"95% CI: "
                f"[{result['CI_95_Lower_MW']:.4f}, "
                f"{result['CI_95_Upper_MW']:.4f}] MW"
            )

            print(
                f"Approximate p-value: "
                f"{result['Approximate_P_Value']:.6f}"
            )


# ==================================================
# 17. SAVE ALL ANALYSIS RESULTS
# ==================================================

group_results = pd.concat(
    all_group_results,
    ignore_index=True
)

error_statistics = pd.DataFrame(
    all_error_statistics
)

largest_errors = pd.concat(
    all_largest_errors,
    ignore_index=True
)

acf_results = pd.concat(
    all_acf_results,
    ignore_index=True
)

bootstrap_results = pd.DataFrame(
    all_bootstrap_results
)

monthly_winners = pd.concat(
    all_monthly_winners,
    ignore_index=True
)

group_results.to_csv(
    OUTPUT_DIR / "grouped_error_analysis.csv",
    index=False
)

error_statistics.to_csv(
    OUTPUT_DIR / "absolute_error_statistics.csv",
    index=False
)

largest_errors.to_csv(
    OUTPUT_DIR / "largest_forecasting_errors.csv",
    index=False
)

acf_results.to_csv(
    OUTPUT_DIR / "residual_autocorrelation.csv",
    index=False
)

monthly_winners.to_csv(
    OUTPUT_DIR / "monthly_winning_models.csv",
    index=False
)


# ==================================================
# 18. MULTIPLE-COMPARISON CORRECTION
# ==================================================

# Holm correction for the six primary comparisons:
# three model pairs across two forecasting tasks.
#
# Primary block lengths:
# Hourly = 24 hours
# Daily = 7 days
#
# Longer blocks are sensitivity analyses.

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

bootstrap_results["Holm_Adjusted_P_Value"] = np.nan

primary = bootstrap_results.loc[
    bootstrap_results["Primary_Comparison"]
].sort_values("Approximate_P_Value")

m = len(primary)

adjusted = np.maximum.accumulate(
    primary["Approximate_P_Value"].to_numpy()
    * np.arange(m, 0, -1)
)

adjusted = np.minimum(adjusted, 1.0)

bootstrap_results.loc[
    primary.index,
    "Holm_Adjusted_P_Value"
] = adjusted

bootstrap_results["CI_Excludes_Zero"] = (
    (bootstrap_results["CI_95_Lower_MW"] > 0)
    |
    (bootstrap_results["CI_95_Upper_MW"] < 0)
)

bootstrap_results.to_csv(
    OUTPUT_DIR / "bootstrap_model_comparisons.csv",
    index=False
)


# ==================================================
# 19. BOOTSTRAP CONFIDENCE INTERVAL PLOTS
# ==================================================

for task in TASKS:

    subset = bootstrap_results.loc[
        (bootstrap_results["Task"] == task)
        & bootstrap_results["Primary_Comparison"]
    ].copy()

    labels = (
        subset["Candidate_Model"]
        + " vs "
        + subset["Reference_Model"]
    )

    means = subset["MAE_Difference_MW"].to_numpy()

    lower = subset["CI_95_Lower_MW"].to_numpy()

    upper = subset["CI_95_Upper_MW"].to_numpy()

    positions = np.arange(len(subset))

    plt.figure(figsize=(12, 5))

    plt.hlines(
        positions,
        lower,
        upper,
        linewidth=2
    )

    plt.scatter(
        means,
        positions,
        s=50
    )

    plt.yticks(positions, labels)

    plt.axvline(
        0,
        color="black",
        linestyle="--"
    )

    plt.xlabel(
        "MAE reduction (MW) with 95% bootstrap CI"
    )

    plt.title(
        f"{task} - Paired Model Comparison, 2025"
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR /
        f"{task.lower()}_bootstrap_confidence_intervals.png",
        dpi=300
    )

    plt.close()


# ==================================================
# 20. PRINT FINAL ERROR STATISTICS
# ==================================================

print("\n===== FINAL ABSOLUTE ERROR STATISTICS =====")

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
# 21. PRINT STATISTICAL COMPARISONS
# ==================================================

print("\n===== PRIMARY STATISTICAL COMPARISONS =====")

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
    bootstrap_results.loc[
        bootstrap_results["Primary_Comparison"],
        bootstrap_columns
    ].round(6).to_string(index=False)
)

print("\n===== BLOCK LENGTH SENSITIVITY =====")

print(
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
# 22. EXPERIMENT VERIFICATION
# ==================================================

assert len(error_statistics) == 6

assert len(largest_errors) == 120

assert len(bootstrap_results) == 18

assert bootstrap_results[
    "Primary_Comparison"
].sum() == 6

assert len(monthly_winners) == 24

print("\n===== EXPERIMENT SUMMARY =====")

print("Models retrained: 0")

print("Hyperparameters modified: 0")

print("Feature configurations modified: 0")

print("Hourly observations: 8746")

print("Daily observations: 359")

print("Error statistics:", len(error_statistics))

print("Grouped error results:", len(group_results))

print("Largest errors recorded:", len(largest_errors))

print("Autocorrelation results:", len(acf_results))

print("Bootstrap comparisons:", len(bootstrap_results))

print(
    "Total bootstrap repetitions:",
    len(bootstrap_results) * N_BOOTSTRAP
)

print(
    "Primary statistical comparisons:",
    bootstrap_results["Primary_Comparison"].sum()
)

print(
    "Small-sample group results:",
    group_results["Small_Sample"].sum()
)

print(
    "Total experiment duration:",
    round(perf_counter() - experiment_start, 2),
    "seconds"
)

print("Results directory:", OUTPUT_DIR)

print("\nSTEP 71 COMPLETED")

print("FINAL SCIENTIFIC ERROR ANALYSIS COMPLETED")


