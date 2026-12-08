# FILE PURPOSE (heating and cooling features): creates heating degree and cooling degree features from temperature.
# These are standard energy-engineering features: heating demand grows as temperature falls below a base level, and
# cooling demand grows as temperature rises above it. The base temperature is 18 degrees Celsius.

# Standard library path handling.
from pathlib import Path
import pandas as pd
# NumPy: np.maximum is used for the hinge (positive-part) function.
import numpy as np

# ============================================================
# 1. Configuration
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"

# Base temperature in degrees Celsius. Below it the building needs heat; above it, air conditioning may be needed.
BASE_TEMPERATURE = 18.0

# ============================================================
# Section 2: process the hourly and daily splits (train, validation, test).
# 2. Prepare hourly and daily datasets
# ============================================================

# Loop over the two tasks.
for task in ["hourly", "daily"]:

    # Loop over the three splits within each task.
    for period in ["train", "validation", "test"]:

        # Name of the split.
        dataset_name = f"{task}_{period}"

        # Read the table with the population, holiday and solar features.
        input_file = (
            DATA_DIR /
            f"{dataset_name}_population_holidays_solar.csv"
        )

        df = pd.read_csv(input_file)

        # Row count before the new features are added, used for a check at the end.
        original_count = len(df)

        # ====================================================
        # Section 3: hourly features from the hourly temperature.
        # 3. Hourly heating and cooling features
        # ====================================================

        # Hourly branch.
        if task == "hourly":

            # Use the hourly temperature.
            temperature = df["Temperature_C"]

            # Heating degree hours: HDH = max(0, 18 - T). This is a hinge (positive-part) function. It is zero when the
            # temperature is at or above 18 C, and grows linearly as the temperature falls below 18 C.
            df["HDH"] = np.maximum(
                0,
                BASE_TEMPERATURE - temperature
            )

            # Cooling degree hours: CDH = max(0, T - 18). It is zero when the temperature is at or below 18 C, and grows
            # linearly above it.
            df["CDH"] = np.maximum(
                0,
                temperature - BASE_TEMPERATURE
            )

            # Names of the two new hourly features.
            new_features = ["HDH", "CDH"]

        # ====================================================
        # Section 4: daily features from the daily mean temperature.
        # 4. Daily heating and cooling features
        # ====================================================

        else:

            # Use the daily mean temperature.
            temperature = df["Temperature_Mean_C"]

            # Heating degree days: HDD = max(0, 18 - T_mean). The same hinge function applied to the daily mean.
            df["HDD"] = np.maximum(
                0,
                BASE_TEMPERATURE - temperature
            )

            # Cooling degree days: CDD = max(0, T_mean - 18).
            df["CDD"] = np.maximum(
                0,
                temperature - BASE_TEMPERATURE
            )

            # Names of the two new daily features.
            new_features = ["HDD", "CDD"]

        # ====================================================
        # Section 5: check the mathematical properties of the new features, and stop if one fails.
        # 5. Data verification
        # ====================================================

        # The heating feature (HDH or HDD).
        heating = df[new_features[0]]
        # The cooling feature (CDH or CDD).
        cooling = df[new_features[1]]

        # Assertion: no rows were added or removed.
        assert len(df) == original_count

        # Assertion: no missing values in the new features.
        assert not df[new_features].isna().any().any()

        # Assertion: heating degrees are never negative (a property of max(0, .)).
        assert (heating >= 0).all()
        # Assertion: cooling degrees are never negative.
        assert (cooling >= 0).all()

        # Assertion: a row can't have both heating and cooling degrees above zero at once, because the temperature cannot be
        # above and below 18 C at the same time.
        assert not (
            (heating > 0) & (cooling > 0)
        ).any()

        # Assertion: the identity T = 18 - HDD + CDD holds for every row. This confirms that the two features are the two
        # halves of the hinge decomposition of the temperature around 18 C.
        assert np.allclose(
            temperature,
            BASE_TEMPERATURE - heating + cooling
        )

        # ====================================================
        # Section 6: print counts and statistics of the new features.
        # 6. Print statistics
        # ====================================================

        print("\n" + "=" * 60)
        print(dataset_name.upper())
        print("=" * 60)

        print(f"Original observations: {original_count}")
        print(f"Final observations: {len(df)}")

        # Report the base temperature.
        print(f"Base temperature: {BASE_TEMPERATURE} C")

        print("\nMissing values:")
        print(df[new_features].isna().sum())

        print("\nHeating observations:")
        # Number of rows with a heating load (temperature below 18 C).
        print(f"{(heating > 0).sum()}")

        print("\nCooling observations:")
        # Number of rows with a cooling load (temperature above 18 C).
        print(f"{(cooling > 0).sum()}")

        print("\nNeutral observations:")
        print(
            # Rows exactly at the base temperature (both features zero).
            ((heating == 0) & (cooling == 0)).sum()
        )

        print("\nFeature statistics:")
        print(
            # Summary statistics of the new features.
            df[new_features].describe().round(2)
        )

        # ====================================================
        # Section 7: save the split with the new features in a separate file.
        # 7. Save dataset
        # ====================================================

        output_file = (
            DATA_DIR /
            f"{dataset_name}_population_holidays_solar_hc.csv"
        )

        # Write the file. The original split is not overwritten.
        df.to_csv(output_file, index=False)

        print(f"\nSaved: {output_file.name}")

# ============================================================
# Section 8: completion message.
# 8. Completion
# ============================================================

print("\n" + "=" * 60)
print("HEATING AND COOLING FEATURES COMPLETED SUCCESSFULLY")
print("=" * 60)
