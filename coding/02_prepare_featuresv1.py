# FILE PURPOSE (stage 2): builds the supervised-learning table for the HOURLY demand model.
# Each row is one hour t. The features describe the past (lagged demand), and the target is the demand
# in the following hour, t+1. Time-series models need this framing, because a model cannot see the future.
# Calendar features describe the hour being predicted.
from pathlib import Path
# Standard library path handling, plus pandas for tabular work.
import pandas as pd

# BASE_DIR is the folder containing this script; the data paths are built from it.
BASE_DIR = Path(__file__).resolve().parent
# INPUT_FILE is the cleaned, gap-filled hourly series produced by 01_load_ieso.py.
INPUT_FILE = BASE_DIR / "data" / "processed" / "ieso_ottawa_2020_2025_clean.csv"

# Load the file and parse the Date column as datetime, so that date arithmetic works later.
df = pd.read_csv(INPUT_FILE, parse_dates=["Date"])

# Ensure chronological order
# Sort by date and hour, then renumber the rows. Lagged features (shift) assume the rows are
# in strictly chronological order with no gaps.
df = df.sort_values(["Date", "Hour"]).reset_index(drop=True)

# Create the target: electricity demand in the next hour
# Supervised target: y_t+1 = demand at the next row. shift(-1) moves each value up one row, so
# row t receives the value from row t+1. The last row has no successor, so it becomes NaN.
df["Target_Next_Hour"] = df["Ottawa"].shift(-1)

# Preview: show the first rows of the observed demand next to the target, to confirm the alignment
# is one hour ahead.
print(df[["Date", "Hour", "Ottawa", "Target_Next_Hour"]].head(10))

print("\nMissing target values:")
# The target's NaNs are the rows at the end of the series, which cannot be used for training.
print(df["Target_Next_Hour"].isna().sum())

# Lag features: past demand values used as inputs. shift(k) gives the value from k rows earlier
# (k hours earlier, because the rows are hourly and contiguous). Demand_t is the current value.
# Create lagged electricity-demand features
# Demand_t: the demand at the current hour (the value observed at time t).
df["Demand_t"] = df["Ottawa"]
# Demand_t_minus_1: demand one hour ago. Captures short-term persistence (load changes smoothly).
df["Demand_t_minus_1"] = df["Ottawa"].shift(1)
# Demand_t_minus_24: demand at the same hour yesterday. Captures the daily cycle (24 h periodicity).
df["Demand_t_minus_24"] = df["Ottawa"].shift(24)
# Demand_t_minus_168: demand at the same hour last week. 168 = 7 days x 24 hours; captures the weekly cycle.
df["Demand_t_minus_168"] = df["Ottawa"].shift(168)

# Display results
# Preview of the lag features for rows 168-177. Early rows have NaN lags, so the first 168 rows are skipped here.
print("\nLagged demand features:")
print(
    df[
        [
            "Date",
            "Hour",
            "Demand_t",
            "Demand_t_minus_1",
            "Demand_t_minus_24",
            "Demand_t_minus_168",
            "Target_Next_Hour"
        ]
    ].iloc[168:178].to_string(index=False)
)

# Count the missing values in the feature and target columns. The first 168 rows have no full lag history,
# and the last row has no target, so some NaNs are expected.
print("\nMissing values:")
print(
    df[
        [
            "Demand_t",
            "Demand_t_minus_1",
            "Demand_t_minus_24",
            "Demand_t_minus_168",
            "Target_Next_Hour"
        ]
    ].isna().sum()
)




# Calendar features section. Demand has daily and weekly patterns, so the model needs the time of day,
# the day of week and the month as inputs.
# Calendar features for the next-hour forecast

# IESO hours are numbered 1-24, where 24 is the last hour of the day. The next hour after 24 is 1 of the
# next day.
# Hour is numbered 1–24 in the IESO dataset
# Target_Hour: the hour number of the predicted (next) hour. Modular arithmetic, (h % 24) + 1, maps
# h = 1..23 to h+1 and h = 24 to 1 (the day wraps around).
df["Target_Hour"] = (df["Hour"] % 24) + 1

# Target_Date: the calendar date of the predicted hour.
# Date corresponding to the predicted hour
# Add one day to the date when the current hour is 24, because the next hour then falls on the following day.
# The boolean is cast to int (True -> 1, False -> 0), so the expression adds 0 or 1 day for each row.
df["Target_Date"] = df["Date"] + pd.to_timedelta(
    (df["Hour"] == 24).astype(int),
    unit="D"
)

# Calendar features of the predicted hour.
# Calendar features of the hour being predicted
# DayOfWeek: 0 = Monday ... 6 = Sunday.
df["DayOfWeek"] = df["Target_Date"].dt.dayofweek
# Month: 1-12. Gives a seasonal signal for heating and cooling load.
df["Month"] = df["Target_Date"].dt.month
# IsWeekend: 1 for Saturday or Sunday (DayOfWeek >= 5), else 0. Weekend load patterns differ from weekdays.
df["IsWeekend"] = (df["DayOfWeek"] >= 5).astype(int)

print("\nCalendar features:")
print(
    df[
        [
            "Date",
            "Hour",
            "Target_Date",
            "Target_Hour",
            "DayOfWeek",
            "Month",
            "IsWeekend"
        ]
    ].head(26).to_string(index=False)
)

# Create the output folder if it does not exist, then save the feature table.
OUTPUT_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Output file for the hourly model's feature table.
output_file = OUTPUT_DIR / "ieso_ottawa_hourly_features.csv"

# Write the table to CSV without the pandas index column.
df.to_csv(output_file, index=False)

print(f"\nHourly dataset saved: {output_file}")