# FILE PURPOSE (population stage): attaches Ottawa's annual population to every row of the six hourly and daily
# train/validation/test datasets. The result is a version of each dataset with an extra feature, Population, for
# the experiments in 18, 19 and 20. Population is a slow-moving, year-level covariate.

# Standard library path handling, and pandas.
from pathlib import Path
import pandas as pd

# ============================================================
# 1. File paths
# ============================================================

# Folder paths.
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"

# Input: a CSV with one row per year (Year, Population) for Ottawa, 2020-2025, from Statistics Canada.
population_file = DATA_DIR / "ottawa_ontario_population_2020_2025.csv"

# ============================================================
# Section 2: load and validate the population table.
# 2. Load population
# ============================================================

# Read the table.
population = pd.read_csv(population_file)

# Print the table, to check the values by eye.
print("\nPOPULATION DATA")
print("=" * 50)
print(population.to_string(index=False))

# Assertion: the two required columns must exist. An assert stops the script immediately if they do not.
assert {"Year", "Population"}.issubset(population.columns)

# Make Year an integer, so it can match the integer years derived from the dates.
population["Year"] = population["Year"].astype(int)
# Make Population numeric.
population["Population"] = pd.to_numeric(
    population["Population"]
)

# Assertion: each year appears only once. Otherwise the merge below would duplicate rows.
assert population["Year"].is_unique

# ============================================================
# Section 3: merge the population into each dataset.
# 3. Merge into hourly and daily datasets
# ============================================================

# The six input datasets: the hourly and daily train, validation and test splits.
datasets = [
    "hourly_train",
    "hourly_validation",
    "hourly_test",
    "daily_train",
    "daily_validation",
    "daily_test"
]

# Loop over the datasets, one file at a time.
for dataset_name in datasets:

    # Load one split.
    df = pd.read_csv(
        DATA_DIR / f"{dataset_name}.csv"
    )

    # The population used for a row is the population of the year being predicted (the target date). This keeps the
    # feature aligned with the target, not with the observation.
    # Use the year of the prediction target
    # Extract the year from the target date.
    df["Year"] = pd.to_datetime(
        df["Target_Date"]
    ).dt.year

    # Left join on Year. validate="many_to_one" checks that each row matches at most one population record.
    merged = df.merge(
        population[["Year", "Population"]],
        on="Year",
        how="left",
        validate="many_to_one"
    )

    # Count the rows with no population value (a year missing from the population table).
    missing = merged["Population"].isna().sum()

    # If any row has no population, stop with an error. A partly filled feature would silently bias the models.
    if missing:
        raise ValueError(
            f"{dataset_name}: {missing} rows "
            "have missing population values."
        )

    output_file = (
        DATA_DIR / f"{dataset_name}_population.csv"
    )

    # Save the augmented split with the Population column added.
    merged.to_csv(output_file, index=False)

    # Print the row count and the number of missing population values (expected to be 0).
    print(
        f"{dataset_name}: "
        f"{len(merged)} rows, "
        f"{missing} missing population values"
    )

print("\nAll population datasets saved successfully.")
