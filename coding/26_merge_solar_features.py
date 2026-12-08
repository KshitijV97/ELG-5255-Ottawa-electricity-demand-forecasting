# FILE PURPOSE (solar stage 3): adds lagged solar features to the population-and-holiday datasets. Hourly rows get
# the solar irradiance at the observation hour and at 1, 24 and 168 hours earlier. Daily rows get the solar summary
# of the observation day. Output: the "_population_holidays_solar.csv" files used by 27_complete_model_comparison_solar.py.

# Standard library path handling.
from pathlib import Path
# pandas: tables, datetime arithmetic and the merge and map operations used below.
import pandas as pd

# ============================================================
# Section 1: folders and the solar column name.
# 1. Configuration
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"

# Column name of the cleaned hourly irradiance (from 25_prepare_solar_data.py).
SOLAR_COLUMN = "Solar_Radiation_Wh_m2"

# ============================================================
# Section 2: load the cleaned hourly solar table and check its integrity.
# 2. Load solar data
# ============================================================

solar = pd.read_csv(
    DATA_DIR / "nasa_ottawa_hourly_solar_2020_2025.csv"
)

# Parse the timestamps as datetimes.
solar["DateTime_EST"] = pd.to_datetime(
    solar["DateTime_EST"]
)

# Sort by time so that the series is chronological.
solar = solar.sort_values("DateTime_EST")

# Assertion: no repeated timestamps. Repeats would make the lookup below ambiguous.
assert not solar["DateTime_EST"].duplicated().any()
# Assertion: no missing irradiance values. A missing value would become a missing feature.
assert not solar[SOLAR_COLUMN].isna().any()

# A Series indexed by timestamp. Looking up a timestamp returns its irradiance. This is a lookup table, which
# the hourly section uses with map().
solar_lookup = solar.set_index(
    "DateTime_EST"
)[SOLAR_COLUMN]

# ============================================================
# Section 3: summarise the hourly irradiance into one row per day.
# 3. Prepare daily solar radiation
# ============================================================

# Keep only timestamps before 1 January 2026, so that each day is complete.
daily_solar = solar[
    solar["DateTime_EST"] < pd.Timestamp("2026-01-01")
].copy()

# Date label for the day: the timestamp with the time set to 00:00.
daily_solar["Date"] = (
    daily_solar["DateTime_EST"].dt.normalize()
)

# Group the hourly rows by day and compute daily statistics:
#   Solar_Radiation_Mean: average irradiance over the day (including night hours)
#   Solar_Radiation_Max: peak hourly irradiance of the day
#   Solar_Radiation_Total: sum of the hourly values (a proxy for the day's total solar energy)
#   Solar_Hourly_Observations: number of hours counted (should be 24)
daily_solar = daily_solar.groupby("Date").agg(

    Solar_Radiation_Mean=(
        SOLAR_COLUMN, "mean"
    ),

    Solar_Radiation_Max=(
        SOLAR_COLUMN, "max"
    ),

    Solar_Radiation_Total=(
        SOLAR_COLUMN, "sum"
    ),

    Solar_Hourly_Observations=(
        SOLAR_COLUMN, "count"
    )

# Turn the grouped Date index back into a column.
).reset_index()

# Assertion: every day has exactly 24 hourly values, so the daily summaries are based on complete days.
assert (
    daily_solar["Solar_Hourly_Observations"] == 24
).all()

print("\nDAILY SOLAR DATA")
print("=" * 60)

print(f"Total days: {len(daily_solar)}")

print(daily_solar.head().to_string(index=False))

# Save the daily solar table for reference.
daily_solar.to_csv(
    DATA_DIR / "nasa_ottawa_daily_solar_2020_2025.csv",
    index=False
)

# ============================================================
# Section 4: add hourly solar features to the hourly train, validation and test sets.
# 4. Merge hourly solar features
# ============================================================

# The names of the three solar lag features that are added to the hourly sets.
hourly_features = [
    "Solar_Radiation_t_minus_1",
    "Solar_Radiation_t_minus_24",
    "Solar_Radiation_t_minus_168"
]

# Process each hourly split separately.
for period in ["train", "validation", "test"]:

    # Name of the split, for example "hourly_train".
    dataset_name = f"hourly_{period}"

    df = pd.read_csv(
        DATA_DIR /
        f"{dataset_name}_population_holidays.csv"
    )

    # Number of rows before the merge, used to check that no rows are lost.
    original_count = len(df)

    # Date of the predicted hour.
    target_date = pd.to_datetime(
        df["Target_Date"]
    ).dt.normalize()

    # The target hour is hour-ending: hour h covers the hour that ends at h:00. The target timestamp is therefore the
    # target date at midnight plus Target_Hour hours.
    # IESO hour-ending convention: Hours 1-24

    # Full timestamp of the predicted hour.
    target_datetime = (
        target_date
        + pd.to_timedelta(df["Target_Hour"], unit="h")
    )

    # The observation time is the hour before the predicted hour, which is the most recent value known when the forecast
    # is made.
    current_datetime = (
        target_datetime - pd.Timedelta(hours=1)
    )

    # Lag features for the solar irradiance at the observation time.
    # Historical solar radiation

    # Create three features: the irradiance 1 hour, 24 hours and 168 hours before the observation time.
    for lag in [1, 24, 168]:

        # Name of the new column.
        feature_name = f"Solar_Radiation_t_minus_{lag}"

        # Timestamp of the lagged hour: the observation time minus the lag.
        solar_datetime = (
            current_datetime
            - pd.Timedelta(hours=lag)
        )

        # Look up each timestamp in the solar lookup table. Each row receives the irradiance at its own lagged time.
        df[feature_name] = solar_datetime.map(
            solar_lookup
        )

    print(f"\n{dataset_name.upper()}")
    print("=" * 60)

    print(f"Original observations: {original_count}")
    # Compare with the original count.
    print(f"Final observations: {len(df)}")

    print("\nMissing solar values:")
    # Missing values in the new features (expected to be zero).
    print(df[hourly_features].isna().sum())

    print("\nSolar feature statistics:")
    print(df[hourly_features].describe().round(2))

    # Assertion: the merge did not add or remove rows.
    assert len(df) == original_count
    # Assertion: no missing solar features. This would fail if a lagged timestamp were outside the solar data.
    assert not df[hourly_features].isna().any().any()

    output_file = (
        DATA_DIR /
        f"{dataset_name}_population_holidays_solar.csv"
    )

    # Save the augmented hourly split.
    df.to_csv(output_file, index=False)

    print(f"\nSaved: {output_file.name}")

# ============================================================
# Section 5: add the daily solar summary to the daily train, validation and test sets.
# 5. Merge daily solar features
# ============================================================

# The names of the three daily solar features.
daily_features = [
    "Solar_Radiation_Mean",
    "Solar_Radiation_Max",
    "Solar_Radiation_Total"
]

# Process each daily split separately.
for period in ["train", "validation", "test"]:

    dataset_name = f"daily_{period}"

    df = pd.read_csv(
        DATA_DIR /
        f"{dataset_name}_population_holidays.csv"
    )

    original_count = len(df)

    # Key for the merge. The solar features of a row come from the observation day (one day before the target date),
    # so the daily features are known when the forecast is made and no future irradiance is used.
    df["Solar_Date"] = (
        pd.to_datetime(df["Target_Date"]).dt.normalize()
        - pd.Timedelta(days=1)
    )

    # Left join of the daily solar table onto the daily rows by Solar_Date. many_to_one checks that each row matches at
    # most one solar day.
    df = df.merge(
        daily_solar.rename(
            columns={"Date": "Solar_Date"}
        ),
        on="Solar_Date",
        how="left",
        validate="many_to_one"
    )

    print(f"\n{dataset_name.upper()}")
    print("=" * 60)

    print(f"Original observations: {original_count}")
    print(f"Final observations: {len(df)}")

    print("\nMissing solar values:")
    print(df[daily_features].isna().sum())

    print("\nSolar feature statistics:")
    print(df[daily_features].describe().round(2))

    assert len(df) == original_count
    assert not df[daily_features].isna().any().any()

    # Remove the helper key and the count column. The count column was used only for the assertion above.
    df = df.drop(
        columns=[
            "Solar_Date",
            "Solar_Hourly_Observations"
        ]
    )

    output_file = (
        DATA_DIR /
        f"{dataset_name}_population_holidays_solar.csv"
    )

    df.to_csv(output_file, index=False)

    print(f"\nSaved: {output_file.name}")

# ============================================================
# 6. Completion
# ============================================================

print("\n" + "=" * 60)
print("SOLAR FEATURE MERGING COMPLETED SUCCESSFULLY")
print("=" * 60)
