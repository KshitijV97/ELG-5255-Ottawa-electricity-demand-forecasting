# FILE PURPOSE (stage 4, HOURLY model dataset): selects the model inputs, removes rows that are unreliable
# because they involve imputed values, and splits the data into train, validation and test sets in time order.
# The target is next-hour demand.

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
# Section 2: load the merged demand-and-weather table from 06_merge_eccc_ieso.py.
# 2. Load merged dataset
# ============================================================

# low_memory=False: parse the whole file at once for consistent column types.
df = pd.read_csv(
    DATA_DIR / "ieso_eccc_ottawa_merged.csv",
    low_memory=False,
    parse_dates=["Date", "Target_Date", "DateTime_EST"]
)
# Section 3: the model inputs (features) and the target.

# ============================================================
# 3. Select forecasting features
# ============================================================

# Feature list. These are the variables known at the time of prediction:
#   Demand_t, Demand_t_minus_1, Demand_t_minus_24, Demand_t_minus_168: recent and same-time-of-day demand (autoregressive features)
#   Temperature_C: current air temperature, which drives heating and cooling load
#   Target_Hour, DayOfWeek, Month, IsWeekend: calendar effects
features = [
    "Demand_t",
    "Demand_t_minus_1",
    "Demand_t_minus_24",
    "Demand_t_minus_168",
    "Temperature_C",
    "Target_Hour",
    "DayOfWeek",
    "Month",
    "IsWeekend"
]

# Target: the demand in the next hour (y_t+1). The model learns a function f(X_t) that approximates y_t+1.
target = "Target_Next_Hour"

# ============================================================
# Section 4: remove rows that are unreliable because they involve imputed data.
# 4. Exclude rows affected by imputed data
# ============================================================

# Demand imputation flag as a boolean. fillna(False) treats a missing flag as "not imputed".
# IESO demand imputation flags
demand_imputed = (
    df["Was_Imputed"]
    .astype("boolean")
    # Weather imputation flag, treated in the same way.
    .fillna(False)
)

# Weather imputation flags
weather_imputed = (
    df["Weather_Was_Imputed"]
    .astype("boolean")
    .fillna(False)
)

# A row's features and target draw on several time points. A row is excluded if any of these time points
# was imputed: the current hour, the 1-hour, 24-hour and 168-hour lags, and the next hour (the target).
# Check current and lagged demand observations,
# plus the next-hour target.
# Logical OR across the shifted flags. shift(k) moves a flag from row t-k to row t. A positive shift looks
# back in time (lags), and shift(-1) looks at the target row.
affected_demand = (
    # Each shift() brings a flag from a different time point onto the current row.
    demand_imputed
    | demand_imputed.shift(1, fill_value=False)
    | demand_imputed.shift(24, fill_value=False)
    | demand_imputed.shift(168, fill_value=False)
    # shift(-1): the next row's flag, for the target.
    | demand_imputed.shift(-1, fill_value=False)
)

# Also exclude rows whose temperature was interpolated.
# Exclude interpolated weather observations
# Combine the two conditions: a row is affected if either its demand or its weather is imputed.
affected_rows = affected_demand | weather_imputed

# Count the rows that will be removed because of imputation.
print("Rows affected by imputation:")
print(affected_rows.sum())

# Section 5: keep only the clean rows, with the columns needed for modelling.
# ============================================================
# 5. Remove incomplete or affected observations
# ============================================================

# Boolean mask: keep the rows that are not affected (~ is logical NOT). Then select the columns.
# Date, Target_Date and DateTime_EST are kept for splitting and traceability, and .copy() makes an independent table.
model_df = df.loc[
    ~affected_rows,
    ["Date", "Target_Date", "DateTime_EST"] + features + [target]
].copy()

# Number of rows before removing rows with missing feature or target values.
rows_before = len(model_df)

# Drop any row with a NaN in a feature or the target. This removes the first 168 hours (their lags do not exist)
# and the last hour (it has no next-hour target).
model_df = model_df.dropna(
    subset=features + [target]
)

# Number of rows dropped for missing values.
print("\nRows removed due to missing values:")
print(rows_before - len(model_df))

# Section 6: chronological split. The data are split by time, not at random, so that the model is trained on
# the past and tested on the future. A random split would leak future information into training.
# ============================================================
# 6. Chronological split
# ============================================================

# Training set: target dates in 2020-2023 (4 years). The model learns its parameters here.
train = model_df[
    model_df["Target_Date"].dt.year.between(2020, 2023)
].copy()

# Validation set: 2024. Used to choose hyperparameters and compare models, without touching the test data.
validation = model_df[
    model_df["Target_Date"].dt.year == 2024
].copy()

# Test set: 2025. Held out until the end, to estimate performance on unseen data.
test = model_df[
    model_df["Target_Date"].dt.year == 2025
].copy()

# Report the number of observations in each set.
print("\nTraining observations (2020-2023):")
print(len(train))

print("\nValidation observations (2024):")
print(len(validation))

print("\nTest observations (2025):")
print(len(test))

# Total usable observations. This should equal the number of rows kept after removing rows with missing values.
print("\nTotal usable observations:")
print(len(train) + len(validation) + len(test))

# Section 7: save the three datasets for the model scripts.
# ============================================================
# 7. Save datasets
# ============================================================

# Save the training set.
train.to_csv(
    DATA_DIR / "hourly_train.csv",
    index=False
)

# Save the validation set.
validation.to_csv(
    DATA_DIR / "hourly_validation.csv",
    index=False
)

# Save the test set.
test.to_csv(
    DATA_DIR / "hourly_test.csv",
    index=False
)

print("\nHourly forecasting datasets saved.")

# Diagnostic output: how many original rows were flagged as imputed (demand and weather, before conversion).
print("\nOriginal electricity imputation values:")
print(df["Was_Imputed"].value_counts(dropna=False))

# Counts of the weather flag before conversion, to check how the flags were read from the CSV.
print("\nOriginal weather imputation values:")
print(df["Weather_Was_Imputed"].value_counts(dropna=False))

# Counts of the converted weather flag, to confirm that the conversion behaved as expected.
print("\nConverted weather imputation values:")
print(weather_imputed.value_counts(dropna=False))

