# FILE PURPOSE (wind stage 1): loads the hourly ECCC wind speed observations for Ottawa (2020-2025), cleans them, checks
# that the hourly series is complete, and saves the table with a flag for missing values. Wind speed is in km/h.
# Output: eccc_ottawa_hourly_wind_2020_2025.csv.
# Standard library path handling, plus pandas and NumPy.
from pathlib import Path
import pandas as pd
import numpy as np

# ==================================================
# 1. FILE PATHS
# ==================================================

# Folder containing this script. Paths are built from it.
BASE_DIR = Path(__file__).resolve().parent

# Folder holding the monthly ECCC CSV files (the same downloads used for temperature).
ECCC_DIR = BASE_DIR / "data" / "ECCC"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

# Create the output folder if needed.
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = (
    PROCESSED_DIR /
    "eccc_ottawa_hourly_wind_2020_2025.csv"
)

# ==================================================
# Section 2: read every monthly ECCC file that contains wind data.
# 2. LOAD ORIGINAL ECCC FILES
# ==================================================

# Recursively find all CSV files under the ECCC folder, sorted by name (which is chronological).
files = sorted(ECCC_DIR.rglob("*.csv"))

print("===== ECCC WIND SPEED DATA =====")
print("CSV files found:", len(files))

# Stop with an error if no files were found.
if not files:
    raise FileNotFoundError("No ECCC CSV files found.")

frames = []

for file in files:

    # Read one file. low_memory=False makes pandas parse the whole file at once.
    df = pd.read_csv(file, low_memory=False)

    # The two columns needed: the local timestamp and the wind speed.
    required_columns = [
        "Date/Time (LST)",
        "Wind Spd (km/h)"
    ]

    # List comprehension: the required columns that are absent from this file.
    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    # Stop if a file lacks a required column, rather than silently mixing incompatible files.
    if missing_columns:
        raise ValueError(
            f"{file.name}: Missing columns {missing_columns}"
        )

    # Keep only the required columns, as an independent table.
    df = df[required_columns].copy()

    # Rename the columns to short names used in the rest of the pipeline.
    df = df.rename(columns={
        "Date/Time (LST)": "DateTime_LST",
        "Wind Spd (km/h)": "Wind_Speed_kmh"
    })

    # Collect the cleaned frame.
    frames.append(df)

# Stack all months into one table.
wind = pd.concat(frames, ignore_index=True)

# ==================================================
# Section 3: convert the types and restrict the period.
# 3. CLEAN TIMESTAMPS AND WIND SPEED
# ==================================================

# Parse the local timestamps. errors="raise" stops on any unreadable timestamp.
wind["DateTime_LST"] = pd.to_datetime(
    wind["DateTime_LST"],
    errors="raise"
)

# Convert the wind speed to numbers. errors="coerce" turns unreadable entries into NaN.
wind["Wind_Speed_kmh"] = pd.to_numeric(
    wind["Wind_Speed_kmh"],
    errors="coerce"
)

# Sort by time, then renumber the rows.
wind = wind.sort_values(
    "DateTime_LST"
).reset_index(drop=True)

# Keep the rows from 1 January 2020 up to, but excluding, 1 January 2026. The string dates are compared as timestamps.
wind = wind[
    (wind["DateTime_LST"] >= "2020-01-01") &
    (wind["DateTime_LST"] < "2026-01-01")
].copy()

# Physical limits: wind speed cannot be negative, and it must be a finite number.
# Negative or non-finite wind speeds are invalid

# Boolean mask of invalid values: below zero, or infinite.
invalid = (
    (wind["Wind_Speed_kmh"] < 0) |
    np.isinf(wind["Wind_Speed_kmh"])
)

# Report how many values are invalid.
print("\nInvalid wind speed values:", invalid.sum())

# Replace invalid values with NaN, so that they are treated as missing.
wind.loc[invalid, "Wind_Speed_kmh"] = np.nan

# Flag the rows whose wind speed is missing, for later use in interpolation and checks.
wind["Wind_Was_Missing"] = (
    wind["Wind_Speed_kmh"].isna()
)

# ==================================================
# Section 4: check that every hour of 2020 to 2025 is present exactly once.
# 4. CHECK TIMESTAMP COMPLETENESS
# ==================================================

# The full hourly sequence from 00:00 on 1 January 2020 to 23:00 on 31 December 2025 (52,608 hours).
expected_timestamps = pd.date_range(
    start="2020-01-01 00:00:00",
    end="2025-12-31 23:00:00",
    freq="h"
)

# The timestamps that are actually in the data.
actual_timestamps = pd.DatetimeIndex(
    wind["DateTime_LST"]
)

# Count repeated timestamps.
duplicates = wind["DateTime_LST"].duplicated().sum()

# Set difference: the expected hours that have no record.
missing_timestamps = expected_timestamps.difference(
    actual_timestamps
)

print("\n===== TIMESTAMP VERIFICATION =====")

# Report the expected and actual counts, the first and last timestamps, and the duplicate and missing counts.
print("Expected observations:", len(expected_timestamps))
print("Actual observations:", len(wind))
print("First timestamp:", wind["DateTime_LST"].min())
print("Last timestamp:", wind["DateTime_LST"].max())
print("Duplicate timestamps:", duplicates)
print("Missing timestamps:", len(missing_timestamps))

# ==================================================
# Section 5: summarise how complete the wind values are.
# 5. CHECK WIND SPEED COMPLETENESS
# ==================================================

# Number of missing wind values.
missing_wind = wind["Wind_Speed_kmh"].isna().sum()

# Number of calm hours (zero wind speed). Zeros are valid, so they are reported but not removed.
zero_wind = (wind["Wind_Speed_kmh"] == 0).sum()

print("\n===== WIND SPEED VERIFICATION =====")

print("Missing wind speed values:", missing_wind)

print(
    "Missing percentage:",
    round(100 * missing_wind / len(wind), 4),
    "%"
)

print("Zero wind speed values:", zero_wind)

print("\n===== WIND SPEED STATISTICS (km/h) =====")

# Summary statistics (count, mean, standard deviation, quartiles) of the wind speed.
print(wind["Wind_Speed_kmh"].describe())

# ==================================================
# Section 6: yearly summary, using the grouped aggregation of pandas.
# 6. ANNUAL STATISTICS
# ==================================================

# Year label for each row.
wind["Year"] = wind["DateTime_LST"].dt.year

# Group by year and compute: the number of rows (size), the number of valid values (count, which skips NaN), the number
# of missing values, the mean, minimum, maximum and standard deviation.
annual = wind.groupby("Year").agg(
    Observations=("DateTime_LST", "size"),
    Valid=("Wind_Speed_kmh", "count"),
    Missing=("Wind_Was_Missing", "sum"),
    Mean=("Wind_Speed_kmh", "mean"),
    Minimum=("Wind_Speed_kmh", "min"),
    Maximum=("Wind_Speed_kmh", "max"),
    Std_Dev=("Wind_Speed_kmh", "std")
)

print("\n===== ANNUAL WIND SPEED STATISTICS =====")

print(annual.round(2).to_string())

# ==================================================
# Section 7: the length of each run of consecutive missing hours.
# 7. ANALYZE CONSECUTIVE MISSING VALUES
# ==================================================

# Boolean series of missing flags.
missing = wind["Wind_Was_Missing"]

# A new run starts whenever the flag changes (ne compares with the previous row). cumsum() gives each run a unique ID.
groups = missing.ne(missing.shift()).cumsum()

# Count the rows in each run of missing values. The result is the length in hours of each gap.
gap_lengths = (
    wind.loc[missing]
    .groupby(groups[missing])
    .size()
)

print("\n===== MISSING WIND SPEED GAPS =====")

# Number of separate gaps.
print("Number of missing gaps:", len(gap_lengths))

if len(gap_lengths) > 0:

    # Length of the longest gap.
    print("Longest missing gap:", gap_lengths.max(), "hours")

    print("\nGap length distribution:")

    # Histogram of gap lengths: how many gaps are 1 hour long, 2 hours long and so on.
    print(gap_lengths.value_counts().sort_index())

else:

    print("No missing wind speed values.")

# ==================================================
# Section 8: save only if the timestamps are complete and unique.
# 8. SAVE PROCESSED DATA
# ==================================================

# Stop without saving if the timestamps have duplicates or gaps.
if duplicates > 0 or len(missing_timestamps) > 0:
    raise ValueError(
        "Timestamp verification failed."
    )

# Save the cleaned hourly wind table.
wind.to_csv(OUTPUT_FILE, index=False)

print("\n===== OUTPUT =====")

print("Saved to:", OUTPUT_FILE)

print("\nFirst 10 observations:")

# Preview the first ten rows.
print(wind.head(10).to_string(index=False))

print("\nSTEP 61 COMPLETED")