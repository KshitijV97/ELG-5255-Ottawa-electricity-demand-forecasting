
from pathlib import Path
import pandas as pd
import numpy as np

# ============================================================
# 1. Configuration
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"

BASE_TEMPERATURE = 18.0

# ============================================================
# 2. Prepare hourly and daily datasets
# ============================================================

for task in ["hourly", "daily"]:

    for period in ["train", "validation", "test"]:

        dataset_name = f"{task}_{period}"

        input_file = (
            DATA_DIR /
            f"{dataset_name}_population_holidays_solar.csv"
        )

        df = pd.read_csv(input_file)

        original_count = len(df)

        # ====================================================
        # 3. Hourly heating and cooling features
        # ====================================================

        if task == "hourly":

            temperature = df["Temperature_C"]

            df["HDH"] = np.maximum(
                0,
                BASE_TEMPERATURE - temperature
            )

            df["CDH"] = np.maximum(
                0,
                temperature - BASE_TEMPERATURE
            )

            new_features = ["HDH", "CDH"]

        # ====================================================
        # 4. Daily heating and cooling features
        # ====================================================

        else:

            temperature = df["Temperature_Mean_C"]

            df["HDD"] = np.maximum(
                0,
                BASE_TEMPERATURE - temperature
            )

            df["CDD"] = np.maximum(
                0,
                temperature - BASE_TEMPERATURE
            )

            new_features = ["HDD", "CDD"]

        # ====================================================
        # 5. Data verification
        # ====================================================

        heating = df[new_features[0]]
        cooling = df[new_features[1]]

        assert len(df) == original_count

        assert not df[new_features].isna().any().any()

        assert (heating >= 0).all()
        assert (cooling >= 0).all()

        assert not (
            (heating > 0) & (cooling > 0)
        ).any()

        assert np.allclose(
            temperature,
            BASE_TEMPERATURE - heating + cooling
        )

        # ====================================================
        # 6. Print statistics
        # ====================================================

        print("\n" + "=" * 60)
        print(dataset_name.upper())
        print("=" * 60)

        print(f"Original observations: {original_count}")
        print(f"Final observations: {len(df)}")

        print(f"Base temperature: {BASE_TEMPERATURE} C")

        print("\nMissing values:")
        print(df[new_features].isna().sum())

        print("\nHeating observations:")
        print(f"{(heating > 0).sum()}")

        print("\nCooling observations:")
        print(f"{(cooling > 0).sum()}")

        print("\nNeutral observations:")
        print(
            ((heating == 0) & (cooling == 0)).sum()
        )

        print("\nFeature statistics:")
        print(
            df[new_features].describe().round(2)
        )

        # ====================================================
        # 7. Save dataset
        # ====================================================

        output_file = (
            DATA_DIR /
            f"{dataset_name}_population_holidays_solar_hc.csv"
        )

        df.to_csv(output_file, index=False)

        print(f"\nSaved: {output_file.name}")

# ============================================================
# 8. Completion
# ============================================================

print("\n" + "=" * 60)
print("HEATING AND COOLING FEATURES COMPLETED SUCCESSFULLY")
print("=" * 60)
