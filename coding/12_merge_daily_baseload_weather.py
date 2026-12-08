# FILE PURPOSE (daily model, data stage 2): joins the daily baseload table (lowest demand per day) with the
# daily temperature summary. Each row is one day and carries both the day's baseload and the day's weather.
# Output: daily_baseload_weather_merged.csv.

# Standard library path handling, and pandas.
from pathlib import Path
import pandas as pd

# ============================================================
# 1. File paths
# ============================================================

# Folder paths.
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"

# baseload_file: the daily baseload dataset from 03_prepare_baseloadv1.py.
baseload_file = DATA_DIR / "ieso_ottawa_daily_baseload.csv"
# weather_file: the daily temperature summary from 11_prepare_daily_weather.py.
weather_file = DATA_DIR / "eccc_ottawa_daily_2020_2025.csv"

# output_file: the merged daily dataset.
output_file = DATA_DIR / "daily_baseload_weather_merged.csv"

# ============================================================
# Section 2: load both daily tables.
# 2. Load datasets
# ============================================================

baseload = pd.read_csv(baseload_file)
weather = pd.read_csv(weather_file)

# Print the column names of each table, to confirm the names before merging.
print("\nBASELOAD COLUMNS:")
print(baseload.columns.tolist())

print("\nWEATHER COLUMNS:")
print(weather.columns.tolist())

# Section 3: convert the Date columns to datetime, so that the join keys match by type.
# ============================================================
# 3. Convert dates
# ============================================================

# Parse the baseload date text as datetime.
baseload["Date"] = pd.to_datetime(baseload["Date"])
# Parse the weather date text as datetime.
weather["Date"] = pd.to_datetime(weather["Date"])

# Section 4: merge on the date. Each day appears once in each table.
# ============================================================
# 4. Merge on the current day's date
# ============================================================

# Left join: keep every baseload day and attach that day's weather summary.
merged = baseload.merge(
    # Only the weather columns needed for modelling are carried into the join.
    weather[
        [
            "Date",
            "Temperature_Mean_C",
            "Temperature_Min_C",
            "Temperature_Max_C",
            "Hourly_Observations",
            "Imputed_Hours"
        ]
    ],
    # Join key: the calendar date.
    on="Date",
    # how="left" keeps every baseload day, even if the weather for that day is missing.
    how="left",
    # validate="one_to_one" raises an error if a date appears more than once on either side, so no rows are duplicated.
    validate="one_to_one"
)

# Section 5: validate the join.
# ============================================================
# 5. Validate
# ============================================================

print("\nMERGE SUMMARY")
print("=" * 50)

# Row counts before and after the merge. They should match.
print(f"Baseload rows: {len(baseload)}")
print(f"Merged rows:   {len(merged)}")

# Count the days without a temperature value. A non-zero count means a day has no weather record.
print(
    "Missing daily temperatures:",
    merged["Temperature_Mean_C"].isna().sum()
)

# Preview the first five merged rows.
print("\nFirst 5 rows:")
print(merged.head().to_string(index=False))

# Preview the last five merged rows.
print("\nLast 5 rows:")
print(merged.tail().to_string(index=False))

# ============================================================
# 6. Save
# ============================================================
# Section 6: save the merged daily dataset.

merged.to_csv(output_file, index=False)

print("\nSaved to:")
print(output_file)
