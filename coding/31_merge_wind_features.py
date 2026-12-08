# FILE PURPOSE (wind stage 2): interpolates the remaining short wind gaps, builds the hourly and daily wind features,
# and merges them into the existing hourly and daily splits. Rows whose wind inputs are imputed, missing or unavailable
# are removed, so every retained row has measured wind data. The wind features are the hourly speed at the observation
# hour and its 24- and 168-hour lags, and the daily mean, minimum and maximum speed of the observation day.
# Standard library path handling.
from pathlib import Path
import pandas as pd
import numpy as np

# ==================================================
# 1. FILE PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"

# The cleaned hourly wind file produced by 30_prepare_wind_data.py.
WIND_FILE = (
    PROCESSED_DIR /
    "eccc_ottawa_hourly_wind_2020_2025.csv"
)

# Suffix of the splits to extend (from 28 and 29: population, holidays, solar and heating/cooling features).
INPUT_SUFFIX = "_population_holidays_solar_hc"

# Suffix of the new splits, with wind features added.
OUTPUT_SUFFIX = "_population_holidays_solar_hc_wind"

# The three splits to process.
PERIODS = ["train", "validation", "test"]

# ==================================================
# Section 2: load the wind table and check its size and uniqueness.
# 2. LOAD WIND SPEED DATA
# ==================================================

# Read the hourly wind file.
wind = pd.read_csv(WIND_FILE)

wind["DateTime_LST"] = pd.to_datetime(
    wind["DateTime_LST"]
)

wind = wind.sort_values(
    "DateTime_LST"
).reset_index(drop=True)

# Assertion: the table has exactly 2,192 days x 24 hours = 52,608 rows.
assert len(wind) == 52608
# Assertion: no repeated timestamps.
assert not wind["DateTime_LST"].duplicated().any()

# Store a flag for the rows that were missing before this step. The next section fills them.
wind["Wind_Was_Imputed"] = (
    wind["Wind_Speed_kmh"].isna()
)

# Count the missing values before interpolation.
missing_before = wind["Wind_Speed_kmh"].isna().sum()

# ==================================================
# Section 3: fill the missing wind values by linear interpolation along time.
# 3. INTERPOLATE MISSING WIND SPEED
# ==================================================

# For each gap, the missing values are placed on the straight line between the last valid value before the gap and the
# first valid value after it.
wind["Wind_Speed_kmh"] = (
    wind["Wind_Speed_kmh"]
    # method="linear" spaces the values evenly in time. limit_area="inside" fills only gaps that have valid values on both
    # sides, so a gap at the start or end of the series stays missing (and then fails the assertion below). No length
    # limit is set, so gaps of any length are filled.
    .interpolate(method="linear", limit_area="inside")
)

# Count the values still missing after interpolation.
missing_after = wind["Wind_Speed_kmh"].isna().sum()

print("===== WIND SPEED CLEANING =====")

print("Total observations:", len(wind))
print("Missing before interpolation:", missing_before)
print("Missing after interpolation:", missing_after)

print(
    "Imputed observations:",
    wind["Wind_Was_Imputed"].sum()
)

# Assertion: the series is complete.
assert missing_after == 0
# Assertion: interpolation between non-negative values cannot produce a negative speed, so this confirms that.
assert (wind["Wind_Speed_kmh"] >= 0).all()

# Save the clean, complete hourly wind series (with the imputation flag) for reference.
wind.to_csv(
    PROCESSED_DIR /
    "eccc_ottawa_hourly_wind_clean_2020_2025.csv",
    index=False
)

# ==================================================
# Section 4: build lookup tables indexed by timestamp, so each model row can find its wind values by time.
# 4. PREPARE HOURLY WIND LOOKUP
# ==================================================

# Table indexed by the local timestamp.
wind_lookup = wind.set_index("DateTime_LST")

# Series of wind speed by timestamp.
wind_speed_lookup = wind_lookup["Wind_Speed_kmh"]

# Series of the imputation flag by timestamp.
wind_imputed_lookup = wind_lookup["Wind_Was_Imputed"]

# Maps each new feature name to its lag in hours: 0 for the observation hour, 24 for the same hour yesterday and 168
# for the same hour last week.
HOURLY_WIND_FEATURES = {
    "Wind_Speed_t": 0,
    "Wind_Speed_t_minus_24": 24,
    "Wind_Speed_t_minus_168": 168
}

# ==================================================
# Section 5: summarise the hourly wind into one row per day.
# 5. PREPARE DAILY WIND SPEED
# ==================================================

# Date label for each hour (time set to 00:00).
wind["Date"] = wind["DateTime_LST"].dt.normalize()

# Group the hours by day and compute the mean, minimum and maximum wind speed, the number of hours, and the number of
# imputed hours.
daily_wind = wind.groupby("Date").agg(
    Wind_Speed_Mean=("Wind_Speed_kmh", "mean"),
    Wind_Speed_Min=("Wind_Speed_kmh", "min"),
    Wind_Speed_Max=("Wind_Speed_kmh", "max"),
    Wind_Hourly_Observations=("Wind_Speed_kmh", "count"),
    Wind_Imputed_Hours=("Wind_Was_Imputed", "sum")
).reset_index()

# Assertion: 2,192 days (2020 to 2025).
assert len(daily_wind) == 2192

# Assertion: every day has 24 hourly values.
assert (
    daily_wind["Wind_Hourly_Observations"] == 24
).all()

# Assertion: the daily minimum is not above the mean.
assert (
    daily_wind["Wind_Speed_Min"]
    <= daily_wind["Wind_Speed_Mean"]
).all()

# Assertion: the daily mean is not above the maximum. Together with the previous check, this confirms the summaries are
# ordered correctly (min <= mean <= max).
assert (
    daily_wind["Wind_Speed_Mean"]
    <= daily_wind["Wind_Speed_Max"]
).all()

# Save the daily wind table.
daily_wind.to_csv(
    PROCESSED_DIR /
    "eccc_ottawa_daily_wind_2020_2025.csv",
    index=False
)

print("\n===== DAILY WIND SPEED =====")

print("Total days:", len(daily_wind))

# Report how many days had at least one interpolated hour.
print(
    "Days containing imputed wind speed:",
    (daily_wind["Wind_Imputed_Hours"] > 0).sum()
)

print("\nFirst five days:")

print(daily_wind.head().to_string(index=False))

# ==================================================
# Section 6: add the hourly wind features to each hourly split and remove unreliable rows.
# 6. MERGE HOURLY WIND FEATURES
# ==================================================

# Collect one summary row for each split.
summary = []

# Process the train, validation and test splits.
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

    # The predicted hour is hour-ending, so the observation hour is one hour before it, as in the solar script.
    # IESO uses hour-ending timestamps (1 to 24).

    # Full timestamp of the predicted hour: target date plus Target_Hour hours.
    target_datetime = (
        pd.to_datetime(df["Target_Date"]).dt.normalize()
        + pd.to_timedelta(df["Target_Hour"], unit="h")
    )

    # Observation time: one hour before the predicted hour.
    current_datetime = (
        target_datetime - pd.Timedelta(hours=1)
    )

    # Start with no rows flagged. Flags are added for each feature below.
    affected = pd.Series(False, index=df.index)

    # For each wind feature, look up the value at (observation time - lag).
    for feature, lag in HOURLY_WIND_FEATURES.items():

        # The timestamp of the value being looked up.
        lookup_datetime = (
            current_datetime
            - pd.Timedelta(hours=lag)
        )

        # Look up the wind speed at each timestamp. Rows with no matching timestamp receive NaN.
        df[feature] = lookup_datetime.map(
            wind_speed_lookup
        )

        # Look up whether that wind value was interpolated.
        imputed = lookup_datetime.map(
            wind_imputed_lookup
        )

        # A row is affected if the wind value was imputed, its flag is unknown, or the feature itself is missing (OR across features).
        affected = (
            affected
            | imputed.eq(True)
            | imputed.isna()
            | df[feature].isna()
        )

    # Remove observations affected by unavailable
    # or interpolated wind measurements.

    # Remove the affected rows. The model is then trained only on rows whose wind inputs were measured.
    df = df.loc[~affected].copy()

    # Renumber the remaining rows.
    df = df.reset_index(drop=True)

    # Assertion: the retained rows have no missing wind features.
    assert not df[
        list(HOURLY_WIND_FEATURES)
    ].isna().any().any()

    df.to_csv(output_file, index=False)

    print(f"\n===== HOURLY {period.upper()} =====")

    print("Original observations:", original_rows)
    # Report how many rows were removed.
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

    # Record the counts for this split in the summary table.
    summary.append({
        "Task": "Hourly",
        "Period": period,
        "Original_Rows": original_rows,
        "Removed_Rows": original_rows - len(df),
        "Final_Rows": len(df)
    })

# ==================================================
# Section 7: add the daily wind features to each daily split.
# 7. MERGE DAILY WIND FEATURES
# ==================================================

# The three daily wind features.
DAILY_WIND_FEATURES = [
    "Wind_Speed_Mean",
    "Wind_Speed_Min",
    "Wind_Speed_Max"
]

# Process each daily split.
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

    # The wind features come from the observation day (the day before the target date), so they are known when the forecast
    # is made and no future wind data are used.
    # Use wind speed from the current completed day,
    # not from the future target day.

    # Key for the merge: the target date minus one day.
    df["Wind_Date"] = (
        pd.to_datetime(df["Target_Date"]).dt.normalize()
        - pd.Timedelta(days=1)
    )

    # Left join of the daily wind table onto the rows by the key. many_to_one checks that each row matches at most one day.
    # suffixes=("", "_Wind") keeps the existing columns when names collide.
    df = df.merge(
        daily_wind,
        left_on="Wind_Date",
        right_on="Date",
        how="left",
        validate="many_to_one",
        suffixes=("", "_Wind")
    )

    # Assertion: the merge did not change the number of rows.
    assert len(df) == original_rows

    # A row is affected if the wind day is missing, had imputed hours, or has a missing daily feature.
    affected = (
        df["Wind_Imputed_Hours"].isna()
        | (df["Wind_Imputed_Hours"] > 0)
        | df[DAILY_WIND_FEATURES].isna().any(axis=1)
    )

    # Remove the affected rows.
    df = df.loc[~affected].copy()

    # Remove the helper columns that were used only for the merge.
    df = df.drop(columns=[
        "Wind_Date",
        "Wind_Hourly_Observations",
        "Wind_Imputed_Hours"
    ])

    # Remove the temporary date column created by
    # the wind data merge, preserving original dates.

    # Both tables have a Date column, so the wind copy was renamed to Date_Wind by the merge. Drop the copy and keep the
    # original Date, so the dates still refer to the target rows.
    if "Date_Wind" in df.columns:
        df = df.drop(columns=["Date_Wind"])
    else:
        # If no Date_Wind was created, the wind table's Date column is the one to remove, because it is the duplicate.
        df = df.drop(columns=["Date"])

    df = df.reset_index(drop=True)

    # Assertion: the retained rows have no missing daily wind features.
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
# Section 8: summarise how many rows were kept in each split.
# 8. FINAL SUMMARY
# ==================================================

# Convert the summary records to a table.
summary_df = pd.DataFrame(summary)

print("\n===== FINAL DATASET SUMMARY =====")

print(summary_df.to_string(index=False))

# Totals across all splits: original rows, removed rows and retained rows.
print("\nTotal original observations:",
      summary_df["Original_Rows"].sum())

print("Total removed observations:",
      summary_df["Removed_Rows"].sum())

print("Total retained observations:",
      summary_df["Final_Rows"].sum())

# Save the summary table for the report.
summary_df.to_csv(
    PROCESSED_DIR / "wind_preprocessing_summary.csv",
    index=False
)

# Completion message.
print("\nSTEP 62 COMPLETED")