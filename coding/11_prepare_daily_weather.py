# FILE PURPOSE (daily model, weather stage 1): converts the hourly Ottawa temperature series into one row per day.
# Each day gets the mean, minimum and maximum temperature, a count of the hourly observations, and the number of
# imputed hours. Output: eccc_ottawa_daily_2020_2025.csv.

# Standard library path handling, and pandas.
from pathlib import Path
import pandas as pd

# ============================================================
# 1. File paths
# ============================================================

# Folder paths.
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"

# weather_file: the cleaned hourly temperature series from 05_prepare_eccc.py.
weather_file = DATA_DIR / "eccc_ottawa_hourly_2020_2025.csv"
# output_file: the daily temperature summary.
output_file = DATA_DIR / "eccc_ottawa_daily_2020_2025.csv"

# ============================================================
# 2. Load hourly weather
# ============================================================

# Load the hourly weather data.
weather = pd.read_csv(weather_file)

# Parse the local timestamp as datetime.
weather["DateTime_LST"] = pd.to_datetime(
    weather["DateTime_LST"]
)

# normalize() sets each timestamp's time to 00:00, leaving only the date. Grouping by this column gives one group per day.
weather["Date"] = weather["DateTime_LST"].dt.normalize()

# ============================================================
# 3. Aggregate hourly temperature by day
# ============================================================

# Group the hourly rows by day, then compute one value per output column:
#   Temperature_Mean_C: mean of the day's hourly temperatures (a daily average)
#   Temperature_Min_C: coldest hourly reading of the day
#   Temperature_Max_C: warmest hourly reading of the day
#   Hourly_Observations: count of non-missing readings (24 for a complete day)
#   Imputed_Hours: sum of the imputation flags, i.e. how many hours were filled by interpolation
# reset_index() then turns the grouped Date index back into an ordinary column.
daily_weather = (
    weather.groupby("Date")
    .agg(
        Temperature_Mean_C=("Temperature_C", "mean"),
        Temperature_Min_C=("Temperature_C", "min"),
        Temperature_Max_C=("Temperature_C", "max"),
        Hourly_Observations=("Temperature_C", "count"),
        Imputed_Hours=("Was_Imputed", "sum")
    )
    .reset_index()
)

# Section 4: data coverage checks.
# ============================================================
# 4. Check daily coverage
# ============================================================

print("\nDAILY WEATHER SUMMARY")
print("=" * 50)

# Number of days in the daily table.
print(f"Total days: {len(daily_weather)}")

# Show the first and last dates covered.
print(
    "Date range:",
    daily_weather["Date"].min(),
    "to",
    daily_weather["Date"].max()
)

# Days with fewer or more than 24 observations. A complete day has exactly 24 readings, so this flags gaps.
incomplete = daily_weather[
    daily_weather["Hourly_Observations"] != 24
]

# Number of incomplete days.
print(f"Days without 24 observations: {len(incomplete)}")

print("\nFirst 5 days:")
# Preview the first five days.
print(daily_weather.head().to_string(index=False))

print("\nLast 5 days:")
# Preview the last five days.
print(daily_weather.tail().to_string(index=False))

# ============================================================
# 5. Save
# ============================================================

# Save the daily weather table.
daily_weather.to_csv(output_file, index=False)

print("\nSaved to:")
print(output_file)
