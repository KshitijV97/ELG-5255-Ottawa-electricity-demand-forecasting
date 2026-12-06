
from pathlib import Path
from itertools import product
from time import perf_counter
import json

import pandas as pd
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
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

RF_DIR = PROCESSED_DIR / "rf_final_feature_selection"

OUTPUT_DIR = PROCESSED_DIR / "lr_feature_selection"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SUFFIX = "_population_holidays_solar_hc_wind"

RF_RESULTS_FILE = (
    RF_DIR / "rf_final_best_feature_configurations.csv"
)

rf_best = pd.read_csv(RF_RESULTS_FILE)


# ==================================================
# 2. DEFINE FEATURE GROUPS
# ==================================================

TASKS = {

    "Hourly": {

        "target": "Target_Next_Hour",

        "baseline": "Demand_t",

        "mandatory": [
            "Demand_t",
            "Demand_t_minus_1",
            "Demand_t_minus_24",
            "Demand_t_minus_168"
        ],

        "redundant_temperature": "Temperature_C",

        "groups": {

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

            "Heating_Cooling": [
                "HDH",
                "CDH"
            ],

            "Wind": [
                "Wind_Speed_t",
                "Wind_Speed_t_minus_24",
                "Wind_Speed_t_minus_168"
            ]
        }
    },

    "Daily": {

        "target": "Target_Next_Day_Baseload",

        "baseline": "Baseload_d",

        "mandatory": [
            "Baseload_d",
            "Baseload_d_minus_1",
            "Baseload_d_minus_7"
        ],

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
# 3. EVALUATION METRICS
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
# 4. INITIALIZE EXPERIMENT
# ==================================================

experiment_start = perf_counter()

all_results = []

best_results = []

all_coefficients = []

comparison_results = []

total_fits = 0

adjusted_configurations = 0

rank_deficient_configurations = 0


# ==================================================
# 5. LINEAR REGRESSION FEATURE SELECTION
# ==================================================

for task_name, task_info in TASKS.items():

    prefix = task_name.lower()

    print(f"\n===== {task_name.upper()} TASK =====")

    # ----------------------------------------------
    # Load training and validation datasets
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

    target = task_info["target"]

    mandatory = task_info["mandatory"]

    groups = task_info["groups"]

    group_names = list(groups.keys())

    y_train = train[target]

    y_validation = validation[target]

    # ----------------------------------------------
    # Verify chronological split
    # ----------------------------------------------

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

    required_features = mandatory.copy()

    for columns in groups.values():

        required_features.extend(columns)

    required_columns = required_features + [target]

    for dataset in [train, validation]:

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

    print("Training observations:", len(train))

    print(
        "Validation observations:",
        len(validation)
    )

    print(
        "Available features:",
        len(required_features)
    )

    # ----------------------------------------------
    # Persistence baseline
    # ----------------------------------------------

    persistence_metrics = calculate_metrics(

        y_validation,

        validation[task_info["baseline"]]
    )

    comparison_results.append({

        "Task": task_name,

        "Model": "Persistence",

        **persistence_metrics
    })

    # ----------------------------------------------
    # Generate feature-group combinations
    # ----------------------------------------------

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

    task_results = []

    energy_only_mae = None

    best_mae = float("inf")

    best_model = None

    best_features = None

    # ----------------------------------------------
    # Evaluate all feature configurations
    # ----------------------------------------------

    for trial, flags in enumerate(

        combinations,

        start=1
    ):

        selected_groups = [

            name

            for name, enabled in zip(
                group_names, flags
            )

            if enabled
        ]

        features = mandatory.copy()

        for group in selected_groups:

            features.extend(groups[group])

        if selected_groups:

            configuration = (

                "Energy + " +

                " + ".join(selected_groups)
            )

        else:

            configuration = "Energy only"

        # ------------------------------------------
        # Remove perfect temperature collinearity
        # ------------------------------------------

        removed_features = []

        if (

            "Temperature" in selected_groups

            and

            "Heating_Cooling" in selected_groups
        ):

            redundant_feature = (
                task_info["redundant_temperature"]
            )

            features.remove(redundant_feature)

            removed_features.append(
                redundant_feature
            )

            adjusted_configurations += 1

        X_train = train[features]

        X_validation = validation[features]

        # ------------------------------------------
        # Train ordinary Linear Regression
        # ------------------------------------------

        model = LinearRegression(
            fit_intercept=True
        )

        start_time = perf_counter()

        model.fit(X_train, y_train)

        training_time = (

            perf_counter() - start_time
        )

        total_fits += 1

        predictions = model.predict(
            X_validation
        )

        metrics = calculate_metrics(

            y_validation,

            predictions
        )

        # ------------------------------------------
        # Check matrix rank
        # ------------------------------------------

        matrix_rank = int(model.rank_)

        rank_deficient = (

            matrix_rank < len(features)
        )

        if rank_deficient:

            rank_deficient_configurations += 1

            print(

                f"WARNING: {task_name}, trial {trial}: "

                f"rank {matrix_rank} / "
                f"{len(features)}"
            )

        # ------------------------------------------
        # Record energy-only LR baseline
        # ------------------------------------------

        if not selected_groups:

            energy_only_mae = metrics["MAE_MW"]

            comparison_results.append({

                "Task": task_name,

                "Model": "Energy-Only Linear Regression",

                **metrics
            })

        improvement = (

            100 *

            (energy_only_mae - metrics["MAE_MW"])

            / energy_only_mae
        )

        result = {

            "Task": task_name,

            "Trial": trial,

            "Configuration": configuration,

            "Number_of_Features": len(features),

            "Features": json.dumps(features),

            "Removed_Features":
                json.dumps(removed_features),

            **dict(zip(group_names, flags)),

            "Matrix_Rank": matrix_rank,

            "Rank_Deficient": rank_deficient,

            "Intercept": model.intercept_,

            **metrics,

            "MAE_Improvement_Percent": improvement,

            "Training_Time_Seconds": training_time
        }

        task_results.append(result)

        all_results.append(result)

        # ------------------------------------------
        # Record best configuration
        # ------------------------------------------

        if metrics["MAE_MW"] < best_mae:

            best_mae = metrics["MAE_MW"]

            best_model = model

            best_features = features.copy()

            print(f"\nNEW BEST {task_name.upper()} LR")

            print(
                f"Trial: {trial}/{len(combinations)}"
            )

            print("Configuration:", configuration)

            print("Features:", len(features))

            print(f"MAE: {best_mae:.4f} MW")

            print(

                f"Improvement: {improvement:.4f}%",

                flush=True
            )

        if (

            trial % 10 == 0

            or trial == len(combinations)
        ):

            print(

                f"{task_name} progress: "
                f"{trial}/{len(combinations)}"

                f" | Best MAE: {best_mae:.4f}"

                f" | Elapsed: "
                f"{perf_counter() - experiment_start:.2f}"
                " sec",

                flush=True
            )

    # ==============================================
    # 6. IDENTIFY BEST FEATURE CONFIGURATION
    # ==============================================

    task_df = pd.DataFrame(task_results)

    task_df = task_df.sort_values(

        ["MAE_MW", "Trial"]
    )

    best = task_df.iloc[0]

    best_results.append(best.to_dict())

    print(

        f"\n===== BEST {task_name.upper()} LR "
        "CONFIGURATION ====="
    )

    print(best.to_string())

    print("\nSelected features:")

    for feature in best_features:

        print(feature)

    task_df.head(20).to_csv(

        OUTPUT_DIR /
        f"lr_{prefix}_top_20_configurations.csv",

        index=False
    )

    comparison_results.append({

        "Task": task_name,

        "Model": "Selected Linear Regression",

        "MAE_MW": best["MAE_MW"],

        "RMSE_MW": best["RMSE_MW"],

        "R2": best["R2"],

        "NMAE_Percent": best["NMAE_Percent"]
    })

    # ==============================================
    # 7. EXTRACT REGRESSION COEFFICIENTS
    # ==============================================

    coefficients = pd.DataFrame({

        "Task": task_name,

        "Feature": best_features,

        "Coefficient": best_model.coef_,

        "Feature_Std": train[
            best_features
        ].std(ddof=0).to_numpy()
    })

    # Standardized coefficient:
    # beta_j * std(X_j) / std(y)

    coefficients["Standardized_Coefficient"] = (

        coefficients["Coefficient"]

        * coefficients["Feature_Std"]

        / y_train.std(ddof=0)
    )

    coefficients["Absolute_Standardized_Coefficient"] = (

        coefficients[
            "Standardized_Coefficient"
        ].abs()
    )

    coefficients = coefficients.sort_values(

        "Absolute_Standardized_Coefficient",

        ascending=False
    )

    all_coefficients.append(coefficients)

    print("\n===== REGRESSION COEFFICIENTS =====")

    print(
        "Intercept:",
        best_model.intercept_
    )

    print(

        coefficients.round(6).to_string(
            index=False
        )
    )

    # ----------------------------------------------
    # Standardized coefficient plot
    # ----------------------------------------------

    plot_df = coefficients.sort_values(

        "Absolute_Standardized_Coefficient"
    )

    plt.figure(figsize=(10, 7))

    plt.barh(

        plot_df["Feature"],

        plot_df["Standardized_Coefficient"]
    )

    plt.axvline(0, color="black", linewidth=0.8)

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
    # Top 20 feature configurations
    # ----------------------------------------------

    top20 = task_df.head(20)

    plt.figure(figsize=(13, 9))

    plt.barh(

        top20["Configuration"][::-1],

        top20["MAE_MW"][::-1]
    )

    plt.axvline(

        energy_only_mae,

        linestyle="--",

        label="Energy-only LR"
    )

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
    # 8. ADD FINAL RANDOM FOREST RESULTS
    # ==============================================

    rf_row = rf_best.loc[

        rf_best["Task"] == task_name

    ].iloc[0]

    comparison_results.append({

        "Task": task_name,

        "Model": "Optimized Random Forest",

        "MAE_MW": rf_row["MAE_MW"],

        "RMSE_MW": rf_row["RMSE_MW"],

        "R2": rf_row["R2"],

        "NMAE_Percent": rf_row["NMAE_Percent"]
    })


# ==================================================
# 9. SAVE LINEAR REGRESSION RESULTS
# ==================================================

results_df = pd.DataFrame(all_results)

best_df = pd.DataFrame(best_results)

results_df.to_csv(

    OUTPUT_DIR /
    "lr_feature_selection_results.csv",

    index=False
)

best_df.to_csv(

    OUTPUT_DIR /
    "lr_best_feature_configurations.csv",

    index=False
)

pd.concat(

    all_coefficients,

    ignore_index=True

).to_csv(

    OUTPUT_DIR /
    "lr_selected_coefficients.csv",

    index=False
)


# ==================================================
# 10. MATCHED FEATURE-GROUP COMPARISONS
# ==================================================

impact_results = []

for task_name, task_info in TASKS.items():

    group_names = list(
        task_info["groups"].keys()
    )

    task_df = results_df.loc[

        results_df["Task"] == task_name
    ]

    for group in group_names:

        other_groups = [

            name for name in group_names

            if name != group
        ]

        without_group = task_df.loc[

            task_df[group] == False
        ]

        with_group = task_df.loc[

            task_df[group] == True
        ]

        matched = without_group.merge(

            with_group,

            on=other_groups,

            suffixes=("_Without", "_With"),

            validate="one_to_one"
        )

        for _, row in matched.iterrows():

            mae_without = row["MAE_MW_Without"]

            mae_with = row["MAE_MW_With"]

            improvement = (

                100 *

                (mae_without - mae_with)

                / mae_without
            )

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

                "Identical_Predictors": same_predictors,

                "Temperature_Adjustment_Changed": (

                    row["Removed_Features_Without"]

                    != row["Removed_Features_With"]
                ),

                "MAE_Improvement_Percent":
                    improvement,

                "Improved": improvement > 1e-8
            })

impact_df = pd.DataFrame(impact_results)

impact_df.to_csv(

    OUTPUT_DIR /
    "lr_feature_group_impact.csv",

    index=False
)

impact_summary = impact_df.groupby(

    ["Task", "Feature_Group"]

).agg(

    Comparisons=(
        "Improved", "count"
    ),

    Improved=(
        "Improved", "sum"
    ),

    Identical_Predictor_Comparisons=(
        "Identical_Predictors", "sum"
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

impact_summary.to_csv(

    OUTPUT_DIR /
    "lr_feature_group_impact_summary.csv",

    index=False
)


# ==================================================
# 11. COMPARE FINAL RF, LR AND PERSISTENCE
# ==================================================

comparison = pd.DataFrame(comparison_results)

for task_name in TASKS:

    persistence_mae = comparison.loc[

        (comparison["Task"] == task_name)

        &

        (comparison["Model"] == "Persistence"),

        "MAE_MW"

    ].iloc[0]

    mask = comparison["Task"] == task_name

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

comparison = comparison.sort_values(

    ["Task", "MAE_MW"]
)

comparison.to_csv(

    OUTPUT_DIR /
    "lr_rf_validation_comparison.csv",

    index=False
)


# ==================================================
# 12. PLOT MODEL COMPARISON
# ==================================================

for task_name in TASKS:

    plot_df = comparison.loc[

        comparison["Task"] == task_name

    ].sort_values(

        "MAE_MW",

        ascending=False
    )

    plt.figure(figsize=(10, 5))

    bars = plt.barh(

        plot_df["Model"],

        plot_df["MAE_MW"]
    )

    plt.bar_label(

        bars,

        fmt="%.2f",

        padding=3
    )

    plt.xlim(

        0,

        plot_df["MAE_MW"].max() * 1.15
    )

    plt.xlabel("Validation MAE (MW)")

    plt.title(

        f"{task_name} - RF vs LR vs Persistence"
    )

    plt.tight_layout()

    plt.savefig(

        OUTPUT_DIR /
        f"{task_name.lower()}_model_comparison.png",

        dpi=300
    )

    plt.close()


# ==================================================
# 13. PRINT FINAL RESULTS
# ==================================================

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

print("\n===== LR FEATURE GROUP IMPACT =====")

print(

    impact_summary.round(4).to_string(
        index=False
    )
)

print("\n===== RF VS LR VS PERSISTENCE =====")

print(

    comparison.round(4).to_string(
        index=False
    )
)


# ==================================================
# 14. EXPERIMENT SUMMARY
# ==================================================

print("\n===== EXPERIMENT SUMMARY =====")

print("Linear Regression fits:", total_fits)

print("Feature configurations:", len(results_df))

print(

    "Unique effective predictor sets:",

    results_df.drop_duplicates(
        ["Task", "Features"]
    ).shape[0]
)

print("Matched feature comparisons:", len(impact_df))

print(

    "Identical-predictor comparisons:",

    impact_df["Identical_Predictors"].sum()
)

print(

    "Configurations adjusted for multicollinearity:",

    adjusted_configurations
)

print(

    "Remaining rank-deficient configurations:",

    rank_deficient_configurations
)

print(

    "Total model training time:",

    round(

        results_df["Training_Time_Seconds"].sum(),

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

print("Results directory:", OUTPUT_DIR)

print("\nSTEP 69 COMPLETED")
