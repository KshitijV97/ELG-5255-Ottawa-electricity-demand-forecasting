
from pathlib import Path
import requests
import json
import time

# ============================================================
# 1. Configuration
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "NASA_POWER"

DATA_DIR.mkdir(parents=True, exist_ok=True)

LATITUDE = 45.4215
LONGITUDE = -75.6972

PARAMETER = "ALLSKY_SFC_SW_DWN"

URL = "https://power.larc.nasa.gov/api/temporal/hourly/point"

# ============================================================
# 2. Download annual solar data
# ============================================================

downloaded = 0
skipped = 0
failed = 0

for year in range(2020, 2027):

    output_file = (
        DATA_DIR / f"NASA_POWER_Ottawa_{year}.json"
    )

    if output_file.exists():
        print(f"{year}: Already downloaded")
        skipped += 1
        continue

    # Include January 1, 2026 for EST alignment
    end_date = (
        "20260101" if year == 2026
        else f"{year}1231"
    )

    params = {
        "parameters": PARAMETER,
        "community": "RE",
        "longitude": LONGITUDE,
        "latitude": LATITUDE,
        "start": f"{year}0101",
        "end": end_date,
        "format": "JSON",
        "time-standard": "UTC"
    }

    print(f"\nDownloading {year}...")

    try:

        response = requests.get(
            URL,
            params=params,
            timeout=180
        )

        response.raise_for_status()

        data = response.json()

        values = data["properties"]["parameter"][PARAMETER]

        if not values:
            raise ValueError("No solar data returned.")

        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

        units = data.get("parameters", {}).get(
            PARAMETER, {}
        ).get("units", "Unknown")

        print(f"{year}: Download successful")
        print(f"Hourly observations: {len(values)}")
        print(f"Units: {units}")

        downloaded += 1

    except Exception as e:

        print(f"{year}: DOWNLOAD FAILED")
        print(f"Error: {e}")

        failed += 1

    time.sleep(2)

# ============================================================
# 3. Download summary
# ============================================================

print("\n" + "=" * 60)
print("NASA POWER DOWNLOAD SUMMARY")
print("=" * 60)

print(f"Downloaded: {downloaded}")
print(f"Already existed: {skipped}")
print(f"Failed: {failed}")
print(f"Output directory: {DATA_DIR}")
