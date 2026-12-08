# FILE PURPOSE (holiday feature, stage 1): creates a binary feature, IsHoliday, that marks whether the predicted day
# is an Ontario public holiday. Holiday demand is usually lower and follows a different pattern, so the feature may
# help the models.

# Standard library path handling.
from pathlib import Path
import pandas as pd
# The "holidays" package supplies official holiday calendars for each country and province. It is used here instead
# of a hand-written list.
import holidays

# ============================================================
# Section 1: folders.
# 1. Configuration
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"

# ============================================================
# Section 2: build the holiday calendar for Ontario, Canada, for 2020 to 2025.
# 2. Generate Ontario holiday calendar
# ============================================================

# A dictionary-like object that maps each date to the holiday name. subdiv="ON" selects Ontario.
ontario_holidays = holidays.Canada(
    subdiv="ON",
    # The calendar covers 2020 to 2025 inclusive (range excludes its end).
    years=range(2020, 2026),
    # When a holiday falls on a weekend, the observed (weekday) date is also included. Only the observed weekday is
    # a day off for most workers, so this matters for the demand pattern.
    observed=True
)

print("\nONTARIO HOLIDAYS")
print("=" * 60)

# Print the holidays in date order, so that the calendar can be checked by eye.
for date, name in sorted(ontario_holidays.items()):
    print(f"{date}: {name}")

# ============================================================
# Section 3: add the holiday feature to the six population-augmented datasets.
# 3. Add holiday feature to datasets
# ============================================================

# The six datasets: hourly and daily train, validation and test splits.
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

    # Holiday status refers to the predicted day, consistent with the other calendar features.
    target_dates = pd.to_datetime(df["Target_Date"])

    # Set IsHoliday to 1 if the target date is in the calendar, otherwise 0. The date-to-date lookup uses the
    # .date() value, because the dictionary keys are plain dates. int() turns True/False into 1/0.
    df["IsHoliday"] = target_dates.apply(
        lambda date: int(date.date() in ontario_holidays)
    )

    # Store the holiday's name, or "Not a holiday". The name is kept for inspection and is not a model feature.
    df["HolidayName"] = target_dates.apply(
        lambda date: ontario_holidays.get(
            date.date(), "Not a holiday"
        )
    )

    output_file = (
        DATA_DIR /
        f"{dataset_name}_population_holidays.csv"
    )

    # Save the augmented dataset.
    df.to_csv(output_file, index=False)

    print(f"\n{dataset_name}")
    print(f"Total observations: {len(df)}")
    # The sum of a 0/1 column is the number of holiday rows.
    print(f"Holiday observations: {df['IsHoliday'].sum()}")
    # Check for missing values: there should be none.
    print(f"Missing holiday values: {df['IsHoliday'].isna().sum()}")

print("\nAll holiday datasets saved successfully.")
