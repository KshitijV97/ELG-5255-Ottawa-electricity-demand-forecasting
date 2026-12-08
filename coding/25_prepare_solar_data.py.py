# FILE PURPOSE (solar stage 2): turns the raw NASA POWER solar JSON files into one clean hourly table of solar
# irradiance for Ottawa, 2020 to 1 January 2026, on the same local-time (EST) basis as the electricity data.
# Invalid values are set to missing and the timestamps are checked for duplicates and gaps.
# Output: nasa_ottawa_hourly_solar_2020_2025.csv.

# Standard library path handling.
from pathlib import Path
import pandas as pd
import numpy as np
# Standard library JSON reader for the NASA files.
import json

# ============================================================
# Section 1: folders and the variable name.
# 1. Configuration
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

# Input folder: the annual JSON files written by 24_download_solar_data.py.
RAW_DIR = BASE_DIR / "data" / "NASA_POWER"
# Output folder for the processed data.
OUTPUT_DIR = BASE_DIR / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# The NASA variable: all-sky surface shortwave downward irradiance.
PARAMETER = "ALLSKY_SFC_SW_DWN"

# ============================================================
# Section 2: read each year's file and collect the observations as a list of records.
# 2. Read annual JSON files
# ============================================================

# One record per hour: a UTC timestamp string and the radiation value.
records = []

# Read 2020 to 2026 (the 2026 file contains only 1 January 2026, see 24_download_solar_data.py).
for year in range(2020, 2027):

    file_path = (
        RAW_DIR / f"NASA_POWER_Ottawa_{year}.json"
    )

    # Load the JSON file.
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # The hourly values, stored as a dictionary of {timestamp: value}.
    values = data["properties"]["parameter"][PARAMETER]

    # Turn each dictionary entry into one record.
    for timestamp, radiation in values.items():

        records.append({
            "DateTime_UTC": timestamp,
            "Solar_Radiation_Wh_m2": radiation
        })

    print(f"{year}: {len(values)} observations loaded")

# Build one table from all records.
df = pd.DataFrame(records)

# ============================================================
# Section 3: convert timestamps to datetimes and shift them to the local time used in the rest of the pipeline.
# 3. Convert timestamps
# ============================================================

# Parse the timestamp strings, which have the format YYYYMMDDHH (year, month, day, hour in UTC).
df["DateTime_UTC"] = pd.to_datetime(
    df["DateTime_UTC"],
    format="%Y%m%d%H"
)

# Eastern Standard Time is UTC minus 5 hours all year. Daylight saving time is not applied, which matches the
# standard-time convention of the IESO and ECCC data used elsewhere in the project.
# Fixed Eastern Standard Time, not daylight saving time

# Subtract 5 hours from the UTC timestamp to get the EST timestamp.
df["DateTime_EST"] = (
    df["DateTime_UTC"] - pd.Timedelta(hours=5)
)

# Sort chronologically and renumber the rows.
df = df.sort_values("DateTime_EST").reset_index(drop=True)

# ============================================================
# Section 4: identify and remove invalid values. Solar irradiance cannot be negative or missing. Values that are
# not numbers, infinite, or negative (including the API's fill values) are treated as invalid.
# 4. Identify invalid solar values
# ============================================================

# Shorthand for the value column.
column = "Solar_Radiation_Wh_m2"

# Convert the values to numbers. errors="coerce" turns unreadable entries into NaN.
df[column] = pd.to_numeric(
    df[column],
    errors="coerce"
)

# Flag each row that is invalid. The three conditions are combined with OR: missing, not finite, or below zero.
df["Solar_Was_Invalid"] = (
    df[column].isna()
    | ~np.isfinite(df[column])
    | (df[column] < 0)
)

# Count the invalid rows, to report in the verification step.
invalid_count = df["Solar_Was_Invalid"].sum()

# Set the invalid values to NaN, so that later steps treat them as missing rather than as real measurements.
df.loc[df["Solar_Was_Invalid"], column] = np.nan

# ============================================================
# Section 5: keep the period from 1 January 2020 to 1 January 2026, both ends inclusive.
# 5. Retain required EST timestamps
# ============================================================

# Start of the analysis period.
start = pd.Timestamp("2020-01-01 00:00:00")
# End of the period. The final row is kept so that the last hours of 2025 can be aligned in later steps.
end = pd.Timestamp("2026-01-01 00:00:00")

# Boolean mask on the EST timestamp, then copy the result.
df = df[
    (df["DateTime_EST"] >= start)
    & (df["DateTime_EST"] <= end)
].copy()

# ============================================================
# Section 6: check that the series has one row per hour with no duplicates or gaps.
# 6. Verify timestamps
# ============================================================

# Count repeated timestamps (should be zero).
duplicates = df["DateTime_EST"].duplicated().sum()

# The complete list of hourly timestamps in the period, with frequency "h" (hourly).
expected = pd.date_range(
    start=start,
    end=end,
    freq="h"
)

# Set difference: the expected hours that do not appear in the data.
missing_timestamps = expected.difference(
    pd.DatetimeIndex(df["DateTime_EST"])
)

# ============================================================
# Section 7: print a summary of the checks and the statistics.
# 7. Print verification results
# ============================================================

print("\nSOLAR DATA VERIFICATION")
print("=" * 60)

print(f"Total observations: {len(df)}")
print(f"First EST timestamp: {df['DateTime_EST'].min()}")
print(f"Last EST timestamp: {df['DateTime_EST'].max()}")
print(f"Duplicate timestamps: {duplicates}")
# Number of expected hours with no record.
print(f"Missing timestamps: {len(missing_timestamps)}")
# Number of raw values that were set to missing.
print(f"Invalid raw solar values: {invalid_count}")
print(f"Missing retained solar values: {df[column].isna().sum()}")
# Night-time hours have zero irradiance, so a large count of zeros is expected.
print(f"Zero solar values: {(df[column] == 0).sum()}")

if len(missing_timestamps) > 0:

    print("\nMissing timestamps:")
    print(missing_timestamps)

print("\nSOLAR RADIATION STATISTICS")
print("=" * 60)

# Summary statistics (count, mean, standard deviation, quartiles) of irradiance.
print(df[column].describe())

# ============================================================
# Section 8: yearly summary of the irradiance series.
# 8. Annual statistics
# ============================================================

# Year label for grouping.
df["Year"] = df["DateTime_EST"].dt.year

print("\nANNUAL SOLAR STATISTICS")
print("=" * 60)

print(
    # Group the values by year.
    df.groupby("Year")[column]
    # For each year: the number of valid values, the mean, the minimum, the maximum and the sum of the hourly values.
    .agg(["count", "mean", "min", "max", "sum"])
    .round(2)
)

# ============================================================
# Section 9: save the cleaned hourly solar table.
# 9. Save processed data
# ============================================================

output_file = (
    OUTPUT_DIR / "nasa_ottawa_hourly_solar_2020_2025.csv"
)

# Write the table without the pandas index column.
df.to_csv(output_file, index=False)

print(f"\nSaved to: {output_file}")
