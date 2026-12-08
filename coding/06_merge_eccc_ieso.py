# FILE PURPOSE (weather stage 3): joins the hourly Ottawa temperature with the hourly electricity demand, so
# each demand row carries the temperature at the same time. Output: ieso_eccc_ottawa_merged.csv.
# A join matches rows by a key, here the timestamp, in the same way as a SQL inner or left join.

# Standard library path handling, and pandas.
from pathlib import Path
import pandas as pd

# ============================================================
# 1. Directories
# ============================================================

# Folder paths.
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"

# ============================================================
# Section 2: load the two prepared datasets.
# 2. Load prepared datasets
# ============================================================

# Demand features from 02_prepare_featuresv1.py. Date and Target_Date are parsed as datetimes.
ieso = pd.read_csv(
    DATA_DIR / "ieso_ottawa_hourly_features.csv",
    parse_dates=["Date", "Target_Date"]
)

# Cleaned, imputed temperature series from 05_prepare_eccc.py.
weather = pd.read_csv(
    DATA_DIR / "eccc_ottawa_hourly_2020_2025.csv",
    parse_dates=["DateTime_LST"]
)

# ============================================================
# 3. Construct IESO hour-ending timestamps
# ============================================================
# Section 3: build a full timestamp for each IESO row.

# DateTime_EST = the date at midnight plus Hour hours. Hour 24 lands on midnight of the next day,
# so each hourly observation gets one timestamp. This is the key used for matching.
ieso["DateTime_EST"] = (
    ieso["Date"]
    + pd.to_timedelta(ieso["Hour"], unit="h")
)

# ============================================================
# Section 4: merge demand and temperature.
# 4. Merge weather with electricity demand
# ============================================================

# Left join: keep every demand row (how="left") and attach the matching weather row, if one exists.
merged = ieso.merge(
    # Only the three needed weather columns are carried into the join.
    weather[
        [
            "DateTime_LST",
            "Temperature_C",
            "Was_Imputed"
        ]
    # Rename the weather flag to Weather_Was_Imputed, so it does not clash with the demand flag Was_Imputed.
    ].rename(columns={
        "Was_Imputed": "Weather_Was_Imputed"
    }),
    # Join key on the demand side: the constructed timestamp.
    left_on="DateTime_EST",
    # Join key on the weather side: the ECCC timestamp.
    right_on="DateTime_LST",
    how="left",
    # validate="one_to_one" makes pandas raise an error if either side has duplicate keys, so each demand
    # hour gets at most one temperature.
    validate="one_to_one"
)

# ============================================================
# 5. Check merge quality
# ============================================================
# Section 5: check the quality of the join.

print("\nMerged dataset shape:")
# Shape after the merge. The number of rows should equal the number of demand rows.
print(merged.shape)

print("\nMissing temperatures after merge:")
# Demand hours with no matching temperature. A non-zero count means the timestamps are misaligned or the
# weather data are incomplete.
print(merged["Temperature_C"].isna().sum())

print("\nFirst observations:")
# Preview the first ten merged rows, to compare the demand and temperature for the same time.
print(
    merged[
        [
            "Date",
            "Hour",
            "DateTime_EST",
            "Ottawa",
            "Temperature_C"
        ]
    ].head(10).to_string(index=False)
)

print("\nLast observations:")
# Preview the last five merged rows.
print(
    merged[
        [
            "Date",
            "Hour",
            "DateTime_EST",
            "Ottawa",
            "Temperature_C"
        ]
    ].tail(5).to_string(index=False)
)

# Section 6: save the merged dataset for the next stage.
# ============================================================
# 6. Save merged dataset
# ============================================================

# Output path of the merged file.
output_file = DATA_DIR / "ieso_eccc_ottawa_merged.csv"

merged.to_csv(output_file, index=False)

print(f"\nMerged dataset saved: {output_file}")

# Section 7: re-open the saved file to check it independently of this run.

# ============================================================
# 7. Check merged dataset
# ============================================================

# Repeat imports. This block runs as a self-contained check.
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent

# Build the path to the merged file.
file_path = (
    BASE_DIR
    / "data"
    / "processed"
    / "ieso_eccc_ottawa_merged.csv"
)

# Load the merged file. low_memory=False avoids mixed-type warnings.
df = pd.read_csv(file_path, low_memory=False)

# Convert the saved boolean flag back to pandas' nullable boolean type. Missing values stay as NA, instead
# of being turned into True or False.
df["Weather_Was_Imputed"] = (
    df["Weather_Was_Imputed"]
    .astype("boolean")
)

# Shape of the saved table.
print("Dataset shape:")
print(df.shape)

# Column list, to confirm what the downstream scripts will receive.
print("\nColumns:")
print(df.columns.tolist())

# Missing-value count per column.
print("\nMissing values:")
print(df.isna().sum())

# Duplicate (Date, Hour) pairs. Should be zero.
print("\nDuplicate IESO timestamps:")
print(df.duplicated(["Date", "Hour"]).sum())

# Summary statistics of demand (count, mean, standard deviation, quartiles).
print("\nDemand statistics:")
print(df["Ottawa"].describe())

# Summary statistics of temperature.
print("\nTemperature statistics:")
print(df["Temperature_C"].describe())