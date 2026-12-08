# FILE PURPOSE (population experiment, final test): repeats the with/without Population comparison on the 2025
# held-out test year, for both the hourly and the daily tasks. Models are trained on 2020-2023 only. This is the
# final, unseen-data check of whether Population helps.

# Standard library path handling, plus pandas and NumPy.
from pathlib import Path
import pandas as pd
import numpy as np

# Candidate models and the metric functions.
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Folder paths.
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"

# Hourly feature list, without population. The base features for the next-hour task.
hourly_features = [
    "Demand_t", "Demand_t_minus_1",
    "Demand_t_minus_24", "Demand_t_minus_168",
    "Temperature_C", "Target_Hour",
    "DayOfWeek", "Month", "IsWeekend"
]

# Daily feature list, without population. The base features for the next-day task.
daily_features = [
    "Baseload_d", "Baseload_d_minus_1",
    "Baseload_d_minus_7", "Temperature_Mean_C",
    "Temperature_Min_C", "Temperature_Max_C",
    "DayOfWeek", "Month", "IsWeekend"
]

# Run the full experiment for one task (hourly or daily) and return a list of result rows.
def evaluate_dataset(name, features, target):

    # Load the population-augmented training and test splits for this task.
    train = pd.read_csv(
        DATA_DIR / f"{name}_train_population.csv"
    )
    test = pd.read_csv(
        DATA_DIR / f"{name}_test_population.csv"
    )

    # Collect the result rows for this task.
    results = []

    # Pass 1 without Population, pass 2 with Population.
    for use_population in [False, True]:

        # Copy the feature list so that adding Population does not change the base list.
        selected = features.copy()

        # Add the Population column in the second pass.
        if use_population:
            selected.append("Population")

        # Two models per pass: linear regression and random forest (same settings as before).
        for model_name, model in [
            ("Linear Regression", LinearRegression()),
            ("Random Forest", RandomForestRegressor(
                n_estimators=100,
                max_depth=15,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            ))
        ]:

            # Fit on the 2020-2023 training data only.
            model.fit(train[selected], train[target])
            # Predict the 2025 test rows.
            predicted = model.predict(test[selected])
            # Actual values, used for all metrics.
            actual = test[target]

            # MAE on the test set.
            mae = mean_absolute_error(actual, predicted)
            # RMSE on the test set.
            rmse = np.sqrt(
                mean_squared_error(actual, predicted)
            )

            # Store one result row. The "Population" column records whether the feature was used.
            results.append({
                "Task": name,
                "Model": model_name,
                "Population": (
                    "With" if use_population else "Without"
                ),
                "MAE_MW": mae,
                "RMSE_MW": rmse,
                # R2 on the test set.
                "R2": r2_score(actual, predicted),
                # NMAE: MAE as a percentage of the mean actual value on the test set.
                "NMAE_Percent": mae / actual.mean() * 100
            })

    # Return all result rows for this task.
    return results


# Combine the hourly and daily results into one list.
results = []

# Run the hourly task (next-hour demand).
results += evaluate_dataset(
    "hourly",
    hourly_features,
    "Target_Next_Hour"
)

# Run the daily task (next-day baseload).
results += evaluate_dataset(
    "daily",
    daily_features,
    "Target_Next_Day_Baseload"
)

# Convert the combined results to a table.
results_df = pd.DataFrame(results)

# Print the results for each task separately.
for task in ["hourly", "daily"]:
    print(f"\n2025 {task.upper()} FINAL TEST")
    print("=" * 75)
    print(
        results_df[results_df["Task"] == task]
        .round(4)
        .to_string(index=False)
    )

# Save all final-test results for the report.
results_df.to_csv(
    DATA_DIR / "population_final_test_results.csv",
    index=False
)

print("\nResults saved successfully.")
