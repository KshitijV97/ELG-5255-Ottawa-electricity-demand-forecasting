# FILE PURPOSE (daily model, stage 3): builds the DAILY supervised dataset. Each row is one day, with features
# from the day itself and the days before it, and the target is the next day's baseload. The rows are split
# into train, validation and test sets by the year of the target date.

# Standard library path handling, and pandas.
from pathlib import Path
import pandas as pd

# ============================================================
# 1. File paths
# ============================================================

# Folder paths.
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"

# input_file: the merged daily baseload and weather table from 12_merge_daily_baseload_weather.py.
input_file = DATA_DIR / "daily_baseload_weather_merged.csv"

# ============================================================
# Section 2: load the table and make sure the dates are datetimes and rows are sorted by date.
# 2. Load and sort
# ============================================================

# Read the daily table.
df = pd.read_csv(input_file)

df["Date"] = pd.to_datetime(df["Date"])
df["Target_Date"] = pd.to_datetime(df["Target_Date"])

# Sort by date so that shift() moves between consecutive days.
df = df.sort_values("Date").reset_index(drop=True)

# ============================================================
# Section 3: the model inputs.
# Baseload_d, Baseload_d_minus_1 and Baseload_d_minus_7: today's and past baseload (lag features).
# Temperature_Mean_C, Temperature_Min_C and Temperature_Max_C: the day's temperature summary.
# DayOfWeek, Month and IsWeekend: calendar features of the day being predicted.
# 3. Select model features
# ============================================================

features = [
    "Baseload_d",
    "Baseload_d_minus_1",
    "Baseload_d_minus_7",
    "Temperature_Mean_C",
    "Temperature_Min_C",
    "Temperature_Max_C",
    "DayOfWeek",
    "Month",
    "IsWeekend"
]

# Target: tomorrow's baseload (MW). The model learns f(today's features) -> tomorrow's baseload.
target = "Target_Next_Day_Baseload"

# ============================================================
# Section 4: remove days whose data depend on imputed values, as in the hourly model.
# 4. Exclude imputed observations
# ============================================================

# The imputation flag was saved in the CSV as text ("True"/"False"). It is converted to lower-case text and
# compared with "true", giving a clean True/False column. Missing values become "nan", which is False.
df["Was_Imputed"] = (
    df["Was_Imputed"]
    .astype(str)
    .str.lower()
    .eq("true")
)

# The flags of the current day, the day 1 and 7 days earlier, and the next day (the target) are combined with OR.
# A positive shift looks back in time, and shift(-1) looks at the target day.
# Exclude current, lagged, and target days with imputed demand
# Build the combined flag. Each term moves the flag from another day onto the current row.
demand_affected = (
    df["Was_Imputed"]
    | df["Was_Imputed"].shift(1, fill_value=False)
    | df["Was_Imputed"].shift(7, fill_value=False)
    | df["Was_Imputed"].shift(-1, fill_value=False)
)

# A day is excluded if any hour of that day had an interpolated temperature (Imputed_Hours > 0).
# Exclude days with interpolated weather
# Boolean mask: True for days with at least one interpolated hour.
weather_affected = df["Imputed_Hours"] > 0

# Keep only the days that are not affected (~ is logical NOT of the OR of both masks).
df = df.loc[
    ~(demand_affected | weather_affected)
].copy()

# ============================================================
# Section 5: drop any row with a missing feature or target. This removes the first rows (no 7-day lag) and the last row
# (no next-day target).
# 5. Remove rows missing required values
# ============================================================

df = df.dropna(subset=features + [target])

# ============================================================
# Section 6: chronological split. Training uses targets in 2020-2023, validation uses 2024 and test uses 2025.
# Splitting by time avoids leakage of future information into training.
# 6. Chronological split by target date
# ============================================================

# Training set: target years up to and including 2023.
train = df[df["Target_Date"].dt.year <= 2023].copy()
# Validation set: target year 2024.
validation = df[df["Target_Date"].dt.year == 2024].copy()
# Test set: target year 2025.
test = df[df["Target_Date"].dt.year == 2025].copy()

# ============================================================
# Section 7: save the three daily datasets for the model scripts.
# 7. Save datasets
# ============================================================

train.to_csv(
    DATA_DIR / "daily_train.csv",
    index=False
)

validation.to_csv(
    DATA_DIR / "daily_validation.csv",
    index=False
)

test.to_csv(
    DATA_DIR / "daily_test.csv",
    index=False
)

# ============================================================
# Section 8: print a summary of the splits, the date ranges and the features used.
# 8. Summary
# ============================================================

print("\nDAILY BASELOAD DATASET SUMMARY")
print("=" * 50)

# Number of rows in each split.
print(f"Training rows:   {len(train)}")
print(f"Validation rows: {len(validation)}")
print(f"Test rows:       {len(test)}")

print("\nTarget date ranges:")

# Print the first and last target date of each split, to confirm that the splits do not overlap.
for name, data in [
    ("Training", train),
    ("Validation", validation),
    ("Test", test)
]:
    print(
        f"{name}: "
        f"{data['Target_Date'].min().date()} to "
        f"{data['Target_Date'].max().date()}"
    )

print("\nFeatures:")
for feature in features:
    print("-", feature)

print("\nDatasets saved successfully.")
