
from pathlib import Path
import pandas as pd

# ============================================================
# 1. Configuration
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"

SOLAR_COLUMN = "Solar_Radiation_Wh_m2"

# ============================================================
# 2. Load solar data
# ============================================================

solar = pd.read_csv(
    DATA_DIR / "nasa_ottawa_hourly_solar_2020_2025.csv"
)

solar["DateTime_EST"] = pd.to_datetime(
    solar["DateTime_EST"]
)

solar = solar.sort_values("DateTime_EST")

assert not solar["DateTime_EST"].duplicated().any()
assert not solar[SOLAR_COLUMN].isna().any()

solar_lookup = solar.set_index(
    "DateTime_EST"
)[SOLAR_COLUMN]

# ============================================================
# 3. Prepare daily solar radiation
# ============================================================

daily_solar = solar[
    solar["DateTime_EST"] < pd.Timestamp("2026-01-01")
].copy()

daily_solar["Date"] = (
    daily_solar["DateTime_EST"].dt.normalize()
)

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

).reset_index()

assert (
    daily_solar["Solar_Hourly_Observations"] == 24
).all()

print("\nDAILY SOLAR DATA")
print("=" * 60)

print(f"Total days: {len(daily_solar)}")

print(daily_solar.head().to_string(index=False))

daily_solar.to_csv(
    DATA_DIR / "nasa_ottawa_daily_solar_2020_2025.csv",
    index=False
)

# ============================================================
# 4. Merge hourly solar features
# ============================================================

hourly_features = [
    "Solar_Radiation_t_minus_1",
    "Solar_Radiation_t_minus_24",
    "Solar_Radiation_t_minus_168"
]

for period in ["train", "validation", "test"]:

    dataset_name = f"hourly_{period}"

    df = pd.read_csv(
        DATA_DIR /
        f"{dataset_name}_population_holidays.csv"
    )

    original_count = len(df)

    target_date = pd.to_datetime(
        df["Target_Date"]
    ).dt.normalize()

    # IESO hour-ending convention: Hours 1-24

    target_datetime = (
        target_date
        + pd.to_timedelta(df["Target_Hour"], unit="h")
    )

    current_datetime = (
        target_datetime - pd.Timedelta(hours=1)
    )

    # Historical solar radiation

    for lag in [1, 24, 168]:

        feature_name = f"Solar_Radiation_t_minus_{lag}"

        solar_datetime = (
            current_datetime
            - pd.Timedelta(hours=lag)
        )

        df[feature_name] = solar_datetime.map(
            solar_lookup
        )

    print(f"\n{dataset_name.upper()}")
    print("=" * 60)

    print(f"Original observations: {original_count}")
    print(f"Final observations: {len(df)}")

    print("\nMissing solar values:")
    print(df[hourly_features].isna().sum())

    print("\nSolar feature statistics:")
    print(df[hourly_features].describe().round(2))

    assert len(df) == original_count
    assert not df[hourly_features].isna().any().any()

    output_file = (
        DATA_DIR /
        f"{dataset_name}_population_holidays_solar.csv"
    )

    df.to_csv(output_file, index=False)

    print(f"\nSaved: {output_file.name}")

# ============================================================
# 5. Merge daily solar features
# ============================================================

daily_features = [
    "Solar_Radiation_Mean",
    "Solar_Radiation_Max",
    "Solar_Radiation_Total"
]

for period in ["train", "validation", "test"]:

    dataset_name = f"daily_{period}"

    df = pd.read_csv(
        DATA_DIR /
        f"{dataset_name}_population_holidays.csv"
    )

    original_count = len(df)

    df["Solar_Date"] = (
        pd.to_datetime(df["Target_Date"]).dt.normalize()
        - pd.Timedelta(days=1)
    )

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
