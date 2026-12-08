# FILE PURPOSE (stage 1 of the forecasting pipeline)
# Loads the raw annual IESO zonal electricity-demand CSV files, keeps only the Ottawa zone,
# builds a complete hourly time index for 2020-2025 and repairs isolated missing hours.
# Demand is electrical load in megawatts (MW) for the Ottawa zone.
# Output: data/processed/ieso_ottawa_2020_2025_clean.csv, read by the feature-building scripts.
from pathlib import Path
# pandas is used for CSV input, datetime handling, grouping and reindexing.
import pandas as pd

# Paths: BASE_DIR is the folder that contains this script. Every data path is built from it,
# so the script works no matter which folder it is launched from.
# Project directories
BASE_DIR = Path(__file__).resolve().parent
# Folder holding the raw IESO zonal CSVs (data/IESO next to this script).
IESO_DIR = BASE_DIR / "data" / "IESO"

# Find all annual IESO CSV files
# Find every annual IESO file that matches the naming pattern. sorted() puts them in year order,
# because the year is part of each file name.
files = sorted(IESO_DIR.glob("PUB_DemandZonal_*.csv"))

# Guard clause: stop with a clear message if no input files exist, instead of failing later on an empty table.
if not files:
    raise FileNotFoundError(f"No IESO CSV files found in {IESO_DIR}")

# Read each annual file into its own DataFrame and keep them in a list. Joining once at the end is
# much faster than growing one DataFrame row by row.
# Load each file
dataframes = []

for file in files:
    # skiprows=3: the IESO export has three metadata lines above the real column header.
    df = pd.read_csv(file, skiprows=3)

    # Print the row count per file as a quick check that every year loaded completely.
    print(f"{file.name}: {len(df)} rows")

    dataframes.append(df)

# Combine all years
# Stack the years vertically into one long table. ignore_index=True renumbers the rows 0..N-1.
ieso = pd.concat(dataframes, ignore_index=True)

# Keep the columns needed for Ottawa forecasting
# Keep only the columns used later: the date, the hour index (1-24) and the Ottawa demand.
# .copy() makes an independent table, which avoids pandas' chained-assignment warning.
ieso = ieso[["Date", "Hour", "Ottawa"]].copy()

# Convert data types
# Convert text to proper types: dates to datetime64, hour and demand to numbers.
ieso["Date"] = pd.to_datetime(ieso["Date"])
ieso["Hour"] = pd.to_numeric(ieso["Hour"])
ieso["Ottawa"] = pd.to_numeric(ieso["Ottawa"])

# Sort chronologically
# Sort by date and then hour, so each day's hourly rows are consecutive and in time order.
# reset_index(drop=True) discards the old, shuffled row labels.
ieso = ieso.sort_values(["Date", "Hour"]).reset_index(drop=True)

# Diagnostics: print sample rows and summary counts to check the data before any repair.
# These prints do not change the data.
# Display results
print("\nCombined dataset:")
print(ieso.head())

print("\nLast observations:")
print(ieso.tail())

# Shape of the combined table as (rows, columns).
print("\nDataset shape:", ieso.shape)

# Count of missing (NaN) values per column. isna() gives True/False; sum() counts the Trues.
print("\nMissing values:")
print(ieso.isna().sum())

# Duplicate check: duplicated() flags a row whose (Date, Hour) pair already appeared earlier.
# A clean hourly series has none.
print("\nDuplicate date-hour records:",
      ieso.duplicated(subset=["Date", "Hour"]).sum())

# Completeness check: count the observations on each day. A complete day has 24 hourly values.
# Check expected hours for each day
daily_counts = (
    ieso.groupby("Date")["Hour"]
    .count()
    .reset_index(name="Hours")
)

# Print only the days that break the 24-observation rule (boolean-mask filtering).
print("\nDays without exactly 24 observations:")
print(daily_counts[daily_counts["Hours"] != 24])

# Identify missing date-hour combinations
# Expected index: every calendar day from 2020-01-01 to 2025-12-31 crossed with hours 1-24
# (a Cartesian product, built as a pandas MultiIndex). Comparing the data with this index shows
# which timestamps are absent.
expected = pd.MultiIndex.from_product(
    [
        pd.date_range("2020-01-01", "2025-12-31", freq="D"),
        range(1, 25)
    ],
    names=["Date", "Hour"]
)

# Actual index: the (Date, Hour) pairs that are present in the data.
actual = pd.MultiIndex.from_frame(ieso[["Date", "Hour"]])

# Spot check on one day (2025-05-01) to see the gap pattern up close.
date = pd.Timestamp("2025-05-01")

# Set of hour numbers observed on that day.
existing_hours = set(
    ieso.loc[ieso["Date"] == date, "Hour"]
)

# Missing hours = {1..24} minus the observed hours: a set difference, sorted for readable output.
missing_hours = sorted(set(range(1, 25)) - existing_hours)

print("Missing hours:", missing_hours)

print("\nAvailable observations:")
print(ieso.loc[ieso["Date"] == date].to_string(index=False))

# Rebuild the full expected index so that it can be used for reindexing below.
# Create the complete expected date-hour index
expected = pd.MultiIndex.from_product(
    [
        pd.date_range("2020-01-01", "2025-12-31", freq="D"),
        range(1, 25)
    ],
    names=["Date", "Hour"]
)

# Reindex: align the table to the complete index. Absent timestamps become new rows with NaN demand.
# reset_index() turns the (Date, Hour) index back into ordinary columns.
# Reindex to restore missing rows
ieso = (
    ieso.set_index(["Date", "Hour"])
    .reindex(expected)
    .reset_index()
)

# Imputation flag: store, before any filling, which rows were originally missing. Later models and
# error analysis can then separate measured values from filled values.
# Mark observations that were missing in the original data
ieso["Was_Imputed"] = ieso["Ottawa"].isna()

# Gap filling by linear interpolation. For a single missing hour between observed values y_prev and
# y_next, the estimate is the midpoint y_prev + (y_next - y_prev) / 2.
# limit=1 fills only one consecutive missing value at a time, so longer outages stay NaN instead of being
# invented.
# Interpolate missing electricity demand
ieso["Ottawa"] = ieso["Ottawa"].interpolate(
    method="linear",
    limit=1
)

# Verification: the row count should now equal (number of days in 2020-2025) x 24.
# Verify
print("\nDataset shape:", ieso.shape)

print("\nImputed observations:")
print(ieso[ieso["Was_Imputed"]])

# Count the values that are still missing after interpolation (gaps longer than one hour).
print("\nRemaining missing values:")
print(ieso.isna().sum())

# Create the processed-data folder if it does not exist yet.
# Create a folder for processed datasets
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Save the cleaned series. index=False stops pandas from writing an extra index column.
# Save the cleaned dataset
output_file = PROCESSED_DIR / "ieso_ottawa_2020_2025_clean.csv"

ieso.to_csv(output_file, index=False)

print(f"\nCleaned dataset saved to: {output_file}")