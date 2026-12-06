from pathlib import Path
import pandas as pd
import numpy as np

# ==================================================
# 1. FILE PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"

WIND_FILE = (
    PROCESSED_DIR /
    "eccc_ottawa_hourly_wind_2020_2025.csv"
)

INPUT_SUFFIX = "_population_holidays_solar_hc"

OUTPUT_SUFFIX = "_population_holidays_solar_hc_wind"

PERIODS = ["train", "validation", "test"]

# ==================================================
# 2. LOAD WIND SPEED DATA
# ==================================================

wind = pd.read_csv(WIND_FILE)

wind["DateTime_LST"] = pd.to_datetime(
    wind["DateTime_LST"]
)

wind = wind.sort_values(
    "DateTime_LST"
).reset_index(drop=True)

assert len(wind) == 52608
assert not wind["DateTime_LST"].duplicated().any()

wind["Wind_Was_Imputed"] = (
    wind["Wind_Speed_kmh"].isna()
)

missing_before = wind["Wind_Speed_kmh"].isna().sum()

# ==================================================
# 3. INTERPOLATE MISSING WIND SPEED
# ==================================================

wind["Wind_Speed_kmh"] = (
    wind["Wind_Speed_kmh"]
    .interpolate(method="linear", limit_area="inside")
)

missing_after = wind["Wind_Speed_kmh"].isna().sum()

print("===== WIND SPEED CLEANING =====")

print("Total observations:", len(wind))
print("Missing before interpolation:", missing_before)
print("Missing after interpolation:", missing_after)

print(
    "Imputed observations:",
    wind["Wind_Was_Imputed"].sum()
)

assert missing_after == 0
assert (wind["Wind_Speed_kmh"] >= 0).all()

wind.to_csv(
    PROCESSED_DIR /
    "eccc_ottawa_hourly_wind_clean_2020_2025.csv",
    index=False
)

# ==================================================
# 4. PREPARE HOURLY WIND LOOKUP
# ==================================================

wind_lookup = wind.set_index("DateTime_LST")

wind_speed_lookup = wind_lookup["Wind_Speed_kmh"]

wind_imputed_lookup = wind_lookup["Wind_Was_Imputed"]

HOURLY_WIND_FEATURES = {
    "Wind_Speed_t": 0,
    "Wind_Speed_t_minus_24": 24,
    "Wind_Speed_t_minus_168": 168
}

# ==================================================
# 5. PREPARE DAILY WIND SPEED
# ==================================================

wind["Date"] = wind["DateTime_LST"].dt.normalize()

daily_wind = wind.groupby("Date").agg(
    Wind_Speed_Mean=("Wind_Speed_kmh", "mean"),
    Wind_Speed_Min=("Wind_Speed_kmh", "min"),
    Wind_Speed_Max=("Wind_Speed_kmh", "max"),
    Wind_Hourly_Observations=("Wind_Speed_kmh", "count"),
    Wind_Imputed_Hours=("Wind_Was_Imputed", "sum")
).reset_index()

assert len(daily_wind) == 2192

assert (
    daily_wind["Wind_Hourly_Observations"] == 24
).all()

assert (
    daily_wind["Wind_Speed_Min"]
    <= daily_wind["Wind_Speed_Mean"]
).all()

assert (
    daily_wind["Wind_Speed_Mean"]
    <= daily_wind["Wind_Speed_Max"]
).all()

daily_wind.to_csv(
    PROCESSED_DIR /
    "eccc_ottawa_daily_wind_2020_2025.csv",
    index=False
)

print("\n===== DAILY WIND SPEED =====")

print("Total days:", len(daily_wind))

print(
    "Days containing imputed wind speed:",
    (daily_wind["Wind_Imputed_Hours"] > 0).sum()
)

print("\nFirst five days:")

print(daily_wind.head().to_string(index=False))

# ==================================================
# 6. MERGE HOURLY WIND FEATURES
# ==================================================

summary = []

for period in PERIODS:

    input_file = (
        PROCESSED_DIR /
        f"hourly_{period}{INPUT_SUFFIX}.csv"
    )

    output_file = (
        PROCESSED_DIR /
        f"hourly_{period}{OUTPUT_SUFFIX}.csv"
    )

    df = pd.read_csv(input_file, low_memory=False)

    original_rows = len(df)

    # IESO uses hour-ending timestamps (1 to 24).

    target_datetime = (
        pd.to_datetime(df["Target_Date"]).dt.normalize()
        + pd.to_timedelta(df["Target_Hour"], unit="h")
    )

    current_datetime = (
        target_datetime - pd.Timedelta(hours=1)
    )

    affected = pd.Series(False, index=df.index)

    for feature, lag in HOURLY_WIND_FEATURES.items():

        lookup_datetime = (
            current_datetime
            - pd.Timedelta(hours=lag)
        )

        df[feature] = lookup_datetime.map(
            wind_speed_lookup
        )

        imputed = lookup_datetime.map(
            wind_imputed_lookup
        )

        affected = (
            affected
            | imputed.eq(True)
            | imputed.isna()
            | df[feature].isna()
        )

    # Remove observations affected by unavailable
    # or interpolated wind measurements.

    df = df.loc[~affected].copy()

    df = df.reset_index(drop=True)

    assert not df[
        list(HOURLY_WIND_FEATURES)
    ].isna().any().any()

    df.to_csv(output_file, index=False)

    print(f"\n===== HOURLY {period.upper()} =====")

    print("Original observations:", original_rows)
    print("Removed observations:", affected.sum())
    print("Final observations:", len(df))

    print("\nWind feature statistics:")

    print(
        df[list(HOURLY_WIND_FEATURES)]
        .describe()
        .round(2)
        .to_string()
    )

    print("\nSaved:", output_file.name)

    summary.append({
        "Task": "Hourly",
        "Period": period,
        "Original_Rows": original_rows,
        "Removed_Rows": original_rows - len(df),
        "Final_Rows": len(df)
    })

# ==================================================
# 7. MERGE DAILY WIND FEATURES
# ==================================================

DAILY_WIND_FEATURES = [
    "Wind_Speed_Mean",
    "Wind_Speed_Min",
    "Wind_Speed_Max"
]

for period in PERIODS:

    input_file = (
        PROCESSED_DIR /
        f"daily_{period}{INPUT_SUFFIX}.csv"
    )

    output_file = (
        PROCESSED_DIR /
        f"daily_{period}{OUTPUT_SUFFIX}.csv"
    )

    df = pd.read_csv(input_file, low_memory=False)

    original_rows = len(df)

    # Use wind speed from the current completed day,
    # not from the future target day.

    df["Wind_Date"] = (
        pd.to_datetime(df["Target_Date"]).dt.normalize()
        - pd.Timedelta(days=1)
    )

    df = df.merge(
        daily_wind,
        left_on="Wind_Date",
        right_on="Date",
        how="left",
        validate="many_to_one",
        suffixes=("", "_Wind")
    )

    assert len(df) == original_rows

    affected = (
        df["Wind_Imputed_Hours"].isna()
        | (df["Wind_Imputed_Hours"] > 0)
        | df[DAILY_WIND_FEATURES].isna().any(axis=1)
    )

    df = df.loc[~affected].copy()

    df = df.drop(columns=[
        "Wind_Date",
        "Wind_Hourly_Observations",
        "Wind_Imputed_Hours"
    ])

    # Remove the temporary date column created by
    # the wind data merge, preserving original dates.

    if "Date_Wind" in df.columns:
        df = df.drop(columns=["Date_Wind"])
    else:
        df = df.drop(columns=["Date"])

    df = df.reset_index(drop=True)

    assert not df[
        DAILY_WIND_FEATURES
    ].isna().any().any()

    df.to_csv(output_file, index=False)

    print(f"\n===== DAILY {period.upper()} =====")

    print("Original observations:", original_rows)
    print("Removed observations:", affected.sum())
    print("Final observations:", len(df))

    print("\nWind feature statistics:")

    print(
        df[DAILY_WIND_FEATURES]
        .describe()
        .round(2)
        .to_string()
    )

    print("\nSaved:", output_file.name)

    summary.append({
        "Task": "Daily",
        "Period": period,
        "Original_Rows": original_rows,
        "Removed_Rows": original_rows - len(df),
        "Final_Rows": len(df)
    })

# ==================================================
# 8. FINAL SUMMARY
# ==================================================

summary_df = pd.DataFrame(summary)

print("\n===== FINAL DATASET SUMMARY =====")

print(summary_df.to_string(index=False))

print("\nTotal original observations:",
      summary_df["Original_Rows"].sum())

print("Total removed observations:",
      summary_df["Removed_Rows"].sum())

print("Total retained observations:",
      summary_df["Final_Rows"].sum())

summary_df.to_csv(
    PROCESSED_DIR / "wind_preprocessing_summary.csv",
    index=False
)

print("\nSTEP 62 COMPLETED")