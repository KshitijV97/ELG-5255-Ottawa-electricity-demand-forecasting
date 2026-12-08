# FILE PURPOSE (stage 3): converts the hourly series into one row per day and creates the DAILY
# BASELOAD dataset. Baseload is the lowest demand in a day, which is a proxy for the "always-on" part of
# the load. The target is the next day's baseload.
from pathlib import Path
# Standard library path handling, plus pandas.
import pandas as pd

# BASE_DIR is the folder containing this script; all paths are built from it.
BASE_DIR = Path(__file__).resolve().parent

# Input: the cleaned hourly demand file from 01_load_ieso.py.
INPUT_FILE = (
    BASE_DIR / "data" / "processed" /
    "ieso_ottawa_2020_2025_clean.csv"
)

df = pd.read_csv(INPUT_FILE, parse_dates=["Date"])

# Aggregate the 24 hourly values of each day into daily statistics. The groupby(Date) splits the table
# by day, and agg() applies one function per output column:
#   Baseload        = minimum hourly demand that day (the base load)
#   Average_Demand  = mean hourly demand that day
#   Maximum_Demand  = peak hourly demand that day
#   Was_Imputed     = True if any hour that day was interpolated (max of booleans = logical OR)
# The chained reset_index() gives a plain integer index, and the sort by date makes one row equal one consecutive day.
# Aggregate hourly demand into daily statistics
daily = (
    df.groupby("Date")
    .agg(
        Baseload=("Ottawa", "min"),
        Average_Demand=("Ottawa", "mean"),
        Maximum_Demand=("Ottawa", "max"),
        Was_Imputed=("Was_Imputed", "max")
    )
    .reset_index()
    .sort_values("Date")
    .reset_index(drop=True)
)

# Supervised target: the baseload of the NEXT day. shift(-1) moves the next row up to the current row.
# This assumes the daily rows are consecutive (no missing days), which 01_load_ieso.py guarantees.
# Create next-day baseload prediction target
daily["Target_Next_Day_Baseload"] = daily["Baseload"].shift(-1)

# Historical baseload features (lags) for the model, all known before the prediction is made.
# Create historical baseload features
# Baseload_d: today's baseload (the value observed on day d).
daily["Baseload_d"] = daily["Baseload"]
# Baseload_d_minus_1: yesterday's baseload. Captures day-to-day persistence.
daily["Baseload_d_minus_1"] = daily["Baseload"].shift(1)
# Baseload_d_minus_7: the baseload seven days ago. Captures the weekly cycle (same weekday last week).
daily["Baseload_d_minus_7"] = daily["Baseload"].shift(7)

# Preview the daily table before going further.
print("\nDaily baseload dataset:")
print(daily.head(10).to_string(index=False))

print("\nDataset shape:", daily.shape)

# Count the missing values. The first 7 rows have no 7-day lag, and the last row has no target.
print("\nMissing values:")
print(daily.isna().sum())

# Target_Date: the date being predicted, one day after the observation date (matches the shift(-1) above).
# Calendar date of the prediction target
daily["Target_Date"] = daily["Date"] + pd.Timedelta(days=1)

# Calendar features of the predicted day.
# Next-day calendar features
# DayOfWeek: 0 = Monday ... 6 = Sunday.
daily["DayOfWeek"] = daily["Target_Date"].dt.dayofweek
# Month: 1-12, for seasonal effects.
daily["Month"] = daily["Target_Date"].dt.month
# IsWeekend: 1 for Saturday or Sunday, else 0. Weekend baseload differs from weekday baseload.
daily["IsWeekend"] = (daily["DayOfWeek"] >= 5).astype(int)

# Preview of the next-day calendar table.
# Display results
print("\nNext-day calendar features:")
print(
    daily[
        [
            "Date",
            "Baseload",
            "Target_Date",
            "Target_Next_Day_Baseload",
            "DayOfWeek",
            "Month",
            "IsWeekend"
        ]
    ].head(10).to_string(index=False)
)


# Create the output folder if needed and save the daily baseload table.

OUTPUT_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Output file name for the daily baseload dataset.
output_file = OUTPUT_DIR / "ieso_ottawa_daily_baseload.csv"

# Write the table to CSV without the pandas index column.
daily.to_csv(output_file, index=False)

print(f"\nDaily baseload dataset saved: {output_file}")