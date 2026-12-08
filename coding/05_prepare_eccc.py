# FILE PURPOSE (weather stage 2): combines the 72 monthly ECCC hourly files into one continuous
# Ottawa temperature series for 2020-2025, checks the quality, and fills missing temperatures.
# Temperature is in degrees Celsius.

# Standard library path handling, and pandas.
from pathlib import Path
import pandas as pd

# ============================================================
# 1. Directories
# ============================================================

# Folder paths. ECCC_DIR holds the raw monthly downloads; OUTPUT_DIR holds the processed data.
BASE_DIR = Path(__file__).resolve().parent
ECCC_DIR = BASE_DIR / "data" / "ECCC"
OUTPUT_DIR = BASE_DIR / "data" / "processed"

# Create the output folder if needed.
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# 2. Find all monthly weather files
# ============================================================

# Collect all monthly files for station 6106001. sorted() orders them by name, which is chronological.
files = sorted(
    ECCC_DIR.glob("en_climate_hourly_ON_6106001_*.csv")
)

# Show how many files were found.
print(f"Files found: {len(files)}")

# Sanity check: 72 files = 6 years x 12 months. Anything else means a download is missing or extra.
if len(files) != 72:
    raise ValueError("Expected 72 monthly weather files.")

# ============================================================
# 3. Combine monthly datasets
# ============================================================

# List that will hold one DataFrame per monthly file.
dataframes = []

for file in files:
    # Read each monthly CSV. low_memory=False makes pandas parse the whole file at once, so column types are
    # inferred consistently.
    df = pd.read_csv(file, low_memory=False)

    dataframes.append(df)

# Stack all months into one long table. ignore_index=True renumbers the rows.
weather = pd.concat(dataframes, ignore_index=True)

# ============================================================
# 4. Keep required columns
# ============================================================

# Keep only the two needed columns: the local timestamp and the air temperature. .copy() makes an independent table.
weather = weather[
    [
        "Date/Time (LST)",
        "Temp (°C)"
    ]
].copy()

# Rename the columns to short, code-friendly names without spaces or special characters.
weather = weather.rename(
    columns={
        "Date/Time (LST)": "DateTime_LST",
        "Temp (°C)": "Temperature_C"
    }
)

# Convert data types
# Parse the timestamp text into datetime values.
weather["DateTime_LST"] = pd.to_datetime(
    weather["DateTime_LST"]
)

# Convert temperature to a number. errors="coerce" turns unreadable entries (such as blank or flagged
# values) into NaN instead of raising an error.
weather["Temperature_C"] = pd.to_numeric(
    weather["Temperature_C"],
    errors="coerce"
)

# Sort chronologically
# Sort by time and renumber, so the series is in chronological order.
weather = weather.sort_values(
    "DateTime_LST"
).reset_index(drop=True)

# ============================================================
# 5. Check data quality
# ============================================================

# Data quality report: shape, date range, missing values, duplicate timestamps and summary statistics
# (mean, standard deviation, quartiles).
print("\nDataset shape:")
print(weather.shape)

print("\nDate range:")
print(weather["DateTime_LST"].min())
print(weather["DateTime_LST"].max())

print("\nMissing values:")
print(weather.isna().sum())

# Duplicate timestamps would mean two readings for one hour; the count should be zero.
print("\nDuplicate timestamps:")
print(weather.duplicated("DateTime_LST").sum())

# describe() gives count, mean, standard deviation, min, quartiles and max of the temperature.
print("\nTemperature statistics:")
print(weather["Temperature_C"].describe())

# Save the combined series for the merge step. This file is written before any imputation.
# ============================================================
# 6. Save combined weather dataset
# ============================================================

output_file = OUTPUT_DIR / "eccc_ottawa_hourly_2020_2025.csv"

weather.to_csv(output_file, index=False)

print(f"\nCombined weather dataset saved: {output_file}")

# Section 6b: look at the gaps in the temperature series.
# ============================================================
# 6. Investigate missing temperature readings
# ============================================================

# Rows where the temperature is missing.
missing = weather[weather["Temperature_C"].isna()]

print("\nMissing temperature observations:")
print(missing.to_string(index=False))

# Check consecutive missing readings
# Find runs of consecutive missing hours. The trick: comparing each value with the previous one
# (missing_groups != missing_groups.shift()) marks where a run starts. cumsum() then gives each run a
# unique integer ID.
missing_groups = weather["Temperature_C"].isna()

# group_ids assigns a run number to every row, so the rows of one gap share a number.
group_ids = (
    missing_groups != missing_groups.shift()
).cumsum()

# For each run of missing hours: the first and last timestamp and the length of the run (the number of hours).
missing_runs = (
    weather[missing_groups]
    .groupby(group_ids[missing_groups])
    .agg(
        Start=("DateTime_LST", "min"),
        End=("DateTime_LST", "max"),
        Hours=("DateTime_LST", "count")
    )
)

# Print the list of gaps, so the length of each outage can be judged before interpolation.
print("\nConsecutive missing-temperature periods:")
print(missing_runs.to_string(index=False))

# ============================================================
# 7. Fill missing temperature observations
# ============================================================

# Preserve the imputation flag: True for rows whose temperature was originally missing. The merge step
# uses it to mark affected rows.
# Preserve information about original missing values
weather["Was_Imputed"] = weather["Temperature_C"].isna()

# Linear interpolation: each missing value is estimated from the surrounding observations on a straight line.
# limit_direction="both" lets the fill work forwards and backwards, so a gap at the very start is filled too.
# No limit is set here, so gaps of any length are filled (unlike the electricity series, which allows only one hour).
# Interpolate using surrounding hourly observations
weather["Temperature_C"] = weather["Temperature_C"].interpolate(
    method="linear",
    limit_direction="both"
)

# Verify results
# Number of temperatures imputed.
print("\nTemperature observations imputed:")
print(weather["Was_Imputed"].sum())

# Number of missing temperatures that remain. Should be zero; a non-zero value means the series has
# an unfilled gap at the very edge of the data.
print("\nRemaining missing temperatures:")
print(weather["Temperature_C"].isna().sum())

# Show the rows that were imputed, for review.
print("\nImputed temperature observations:")
print(
    weather.loc[
        weather["Was_Imputed"],
        ["DateTime_LST", "Temperature_C", "Was_Imputed"]
    ].to_string(index=False)
)

# Section 7b: save the imputed weather series. The file name is the same as the earlier save, so this
# version overwrites the raw one.
# ============================================================
# Save cleaned weather dataset
# ============================================================

# Output path of the cleaned weather series.
output_file = OUTPUT_DIR / "eccc_ottawa_hourly_2020_2025.csv"

weather.to_csv(output_file, index=False)

# Print the column names that were saved, to confirm the file layout.
print("\nColumns saved:")
print(weather.columns.tolist())

print(f"\nSaved: {output_file}")