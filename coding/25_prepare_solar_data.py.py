
from pathlib import Path
import pandas as pd
import numpy as np
import json

# ============================================================
# 1. Configuration
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

RAW_DIR = BASE_DIR / "data" / "NASA_POWER"
OUTPUT_DIR = BASE_DIR / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PARAMETER = "ALLSKY_SFC_SW_DWN"

# ============================================================
# 2. Read annual JSON files
# ============================================================

records = []

for year in range(2020, 2027):

    file_path = (
        RAW_DIR / f"NASA_POWER_Ottawa_{year}.json"
    )

    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    values = data["properties"]["parameter"][PARAMETER]

    for timestamp, radiation in values.items():

        records.append({
            "DateTime_UTC": timestamp,
            "Solar_Radiation_Wh_m2": radiation
        })

    print(f"{year}: {len(values)} observations loaded")

df = pd.DataFrame(records)

# ============================================================
# 3. Convert timestamps
# ============================================================

df["DateTime_UTC"] = pd.to_datetime(
    df["DateTime_UTC"],
    format="%Y%m%d%H"
)

# Fixed Eastern Standard Time, not daylight saving time

df["DateTime_EST"] = (
    df["DateTime_UTC"] - pd.Timedelta(hours=5)
)

df = df.sort_values("DateTime_EST").reset_index(drop=True)

# ============================================================
# 4. Identify invalid solar values
# ============================================================

column = "Solar_Radiation_Wh_m2"

df[column] = pd.to_numeric(
    df[column],
    errors="coerce"
)

df["Solar_Was_Invalid"] = (
    df[column].isna()
    | ~np.isfinite(df[column])
    | (df[column] < 0)
)

invalid_count = df["Solar_Was_Invalid"].sum()

df.loc[df["Solar_Was_Invalid"], column] = np.nan

# ============================================================
# 5. Retain required EST timestamps
# ============================================================

start = pd.Timestamp("2020-01-01 00:00:00")
end = pd.Timestamp("2026-01-01 00:00:00")

df = df[
    (df["DateTime_EST"] >= start)
    & (df["DateTime_EST"] <= end)
].copy()

# ============================================================
# 6. Verify timestamps
# ============================================================

duplicates = df["DateTime_EST"].duplicated().sum()

expected = pd.date_range(
    start=start,
    end=end,
    freq="h"
)

missing_timestamps = expected.difference(
    pd.DatetimeIndex(df["DateTime_EST"])
)

# ============================================================
# 7. Print verification results
# ============================================================

print("\nSOLAR DATA VERIFICATION")
print("=" * 60)

print(f"Total observations: {len(df)}")
print(f"First EST timestamp: {df['DateTime_EST'].min()}")
print(f"Last EST timestamp: {df['DateTime_EST'].max()}")
print(f"Duplicate timestamps: {duplicates}")
print(f"Missing timestamps: {len(missing_timestamps)}")
print(f"Invalid raw solar values: {invalid_count}")
print(f"Missing retained solar values: {df[column].isna().sum()}")
print(f"Zero solar values: {(df[column] == 0).sum()}")

if len(missing_timestamps) > 0:

    print("\nMissing timestamps:")
    print(missing_timestamps)

print("\nSOLAR RADIATION STATISTICS")
print("=" * 60)

print(df[column].describe())

# ============================================================
# 8. Annual statistics
# ============================================================

df["Year"] = df["DateTime_EST"].dt.year

print("\nANNUAL SOLAR STATISTICS")
print("=" * 60)

print(
    df.groupby("Year")[column]
    .agg(["count", "mean", "min", "max", "sum"])
    .round(2)
)

# ============================================================
# 9. Save processed data
# ============================================================

output_file = (
    OUTPUT_DIR / "nasa_ottawa_hourly_solar_2020_2025.csv"
)

df.to_csv(output_file, index=False)

print(f"\nSaved to: {output_file}")
