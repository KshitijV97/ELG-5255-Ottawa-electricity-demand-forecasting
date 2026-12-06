from pathlib import Path
import pandas as pd
import numpy as np

# ==================================================
# 1. FILE PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

ECCC_DIR = BASE_DIR / "data" / "ECCC"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = (
    PROCESSED_DIR /
    "eccc_ottawa_hourly_wind_2020_2025.csv"
)

# ==================================================
# 2. LOAD ORIGINAL ECCC FILES
# ==================================================

files = sorted(ECCC_DIR.rglob("*.csv"))

print("===== ECCC WIND SPEED DATA =====")
print("CSV files found:", len(files))

if not files:
    raise FileNotFoundError("No ECCC CSV files found.")

frames = []

for file in files:

    df = pd.read_csv(file, low_memory=False)

    required_columns = [
        "Date/Time (LST)",
        "Wind Spd (km/h)"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{file.name}: Missing columns {missing_columns}"
        )

    df = df[required_columns].copy()

    df = df.rename(columns={
        "Date/Time (LST)": "DateTime_LST",
        "Wind Spd (km/h)": "Wind_Speed_kmh"
    })

    frames.append(df)

wind = pd.concat(frames, ignore_index=True)

# ==================================================
# 3. CLEAN TIMESTAMPS AND WIND SPEED
# ==================================================

wind["DateTime_LST"] = pd.to_datetime(
    wind["DateTime_LST"],
    errors="raise"
)

wind["Wind_Speed_kmh"] = pd.to_numeric(
    wind["Wind_Speed_kmh"],
    errors="coerce"
)

wind = wind.sort_values(
    "DateTime_LST"
).reset_index(drop=True)

wind = wind[
    (wind["DateTime_LST"] >= "2020-01-01") &
    (wind["DateTime_LST"] < "2026-01-01")
].copy()

# Negative or non-finite wind speeds are invalid

invalid = (
    (wind["Wind_Speed_kmh"] < 0) |
    np.isinf(wind["Wind_Speed_kmh"])
)

print("\nInvalid wind speed values:", invalid.sum())

wind.loc[invalid, "Wind_Speed_kmh"] = np.nan

wind["Wind_Was_Missing"] = (
    wind["Wind_Speed_kmh"].isna()
)

# ==================================================
# 4. CHECK TIMESTAMP COMPLETENESS
# ==================================================

expected_timestamps = pd.date_range(
    start="2020-01-01 00:00:00",
    end="2025-12-31 23:00:00",
    freq="h"
)

actual_timestamps = pd.DatetimeIndex(
    wind["DateTime_LST"]
)

duplicates = wind["DateTime_LST"].duplicated().sum()

missing_timestamps = expected_timestamps.difference(
    actual_timestamps
)

print("\n===== TIMESTAMP VERIFICATION =====")

print("Expected observations:", len(expected_timestamps))
print("Actual observations:", len(wind))
print("First timestamp:", wind["DateTime_LST"].min())
print("Last timestamp:", wind["DateTime_LST"].max())
print("Duplicate timestamps:", duplicates)
print("Missing timestamps:", len(missing_timestamps))

# ==================================================
# 5. CHECK WIND SPEED COMPLETENESS
# ==================================================

missing_wind = wind["Wind_Speed_kmh"].isna().sum()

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

print(wind["Wind_Speed_kmh"].describe())

# ==================================================
# 6. ANNUAL STATISTICS
# ==================================================

wind["Year"] = wind["DateTime_LST"].dt.year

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
# 7. ANALYZE CONSECUTIVE MISSING VALUES
# ==================================================

missing = wind["Wind_Was_Missing"]

groups = missing.ne(missing.shift()).cumsum()

gap_lengths = (
    wind.loc[missing]
    .groupby(groups[missing])
    .size()
)

print("\n===== MISSING WIND SPEED GAPS =====")

print("Number of missing gaps:", len(gap_lengths))

if len(gap_lengths) > 0:

    print("Longest missing gap:", gap_lengths.max(), "hours")

    print("\nGap length distribution:")

    print(gap_lengths.value_counts().sort_index())

else:

    print("No missing wind speed values.")

# ==================================================
# 8. SAVE PROCESSED DATA
# ==================================================

if duplicates > 0 or len(missing_timestamps) > 0:
    raise ValueError(
        "Timestamp verification failed."
    )

wind.to_csv(OUTPUT_FILE, index=False)

print("\n===== OUTPUT =====")

print("Saved to:", OUTPUT_FILE)

print("\nFirst 10 observations:")

print(wind.head(10).to_string(index=False))

print("\nSTEP 61 COMPLETED")