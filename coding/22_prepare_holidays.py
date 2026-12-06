
from pathlib import Path
import pandas as pd
import holidays

# ============================================================
# 1. Configuration
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"

# ============================================================
# 2. Generate Ontario holiday calendar
# ============================================================

ontario_holidays = holidays.Canada(
    subdiv="ON",
    years=range(2020, 2026),
    observed=True
)

print("\nONTARIO HOLIDAYS")
print("=" * 60)

for date, name in sorted(ontario_holidays.items()):
    print(f"{date}: {name}")

# ============================================================
# 3. Add holiday feature to datasets
# ============================================================

datasets = [
    "hourly_train",
    "hourly_validation",
    "hourly_test",
    "daily_train",
    "daily_validation",
    "daily_test"
]

for dataset_name in datasets:

    df = pd.read_csv(
        DATA_DIR / f"{dataset_name}_population.csv"
    )

    target_dates = pd.to_datetime(df["Target_Date"])

    df["IsHoliday"] = target_dates.apply(
        lambda date: int(date.date() in ontario_holidays)
    )

    df["HolidayName"] = target_dates.apply(
        lambda date: ontario_holidays.get(
            date.date(), "Not a holiday"
        )
    )

    output_file = (
        DATA_DIR /
        f"{dataset_name}_population_holidays.csv"
    )

    df.to_csv(output_file, index=False)

    print(f"\n{dataset_name}")
    print(f"Total observations: {len(df)}")
    print(f"Holiday observations: {df['IsHoliday'].sum()}")
    print(f"Missing holiday values: {df['IsHoliday'].isna().sum()}")

print("\nAll holiday datasets saved successfully.")
