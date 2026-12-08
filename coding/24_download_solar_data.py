# FILE PURPOSE (solar stage 1): downloads hourly solar irradiance for Ottawa from the NASA POWER API, one JSON file per
# year, 2020 to 2026. The data are the input for the solar-feature experiments (25 to 27).
# Variable: ALLSKY_SFC_SW_DWN, the all-sky surface shortwave downward irradiance, in W/m2. It is the solar power
# arriving at ground level, including cloud effects.

# Standard library path handling.
from pathlib import Path
# HTTP client for the NASA POWER API.
import requests
# Used to save the response as JSON.
import json
# Used to pause between requests.
import time

# ============================================================
# Section 1: folders, location and API settings.
# 1. Configuration
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
# Output folder for the solar files.
DATA_DIR = BASE_DIR / "data" / "NASA_POWER"

DATA_DIR.mkdir(parents=True, exist_ok=True)

# LONGITUDE = -75.6972
# Coordinates of Ottawa (decimal degrees). Negative longitude means west of Greenwich.
LATITUDE = 45.4215
LONGITUDE = -75.6972

# The NASA POWER variable name: all-sky surface shortwave downward irradiance.
PARAMETER = "ALLSKY_SFC_SW_DWN"

# Endpoint for hourly point data.
URL = "https://power.larc.nasa.gov/api/temporal/hourly/point"

# ============================================================
# Section 2: download one year at a time.
# 2. Download annual solar data
# ============================================================

# Counters for the summary.
downloaded = 0
skipped = 0
failed = 0

# Years 2020 to 2026 (range excludes 2027).
for year in range(2020, 2027):

    # Output path for this year's file.
    output_file = (
        DATA_DIR / f"NASA_POWER_Ottawa_{year}.json"
    )

    # Skip years already on disk, so the script can be re-run safely.
    if output_file.exists():
        print(f"{year}: Already downloaded")
        skipped += 1
        continue

    # The 2025 request ends on 31 December. Adding 1 January 2026 gives the last hours of 2025 in local time, because
    # UTC is ahead of Eastern time, so the local day's final hours fall in the next UTC day.
    # Include January 1, 2026 for EST alignment
    # Choose the end date: 1 January 2026 for year 2026 (so the request is 2026-01-01 only), otherwise 31 December.
    end_date = (
        "20260101" if year == 2026
        else f"{year}1231"
    )

    # Query parameters for the API. community="RE" selects the renewable-energy dataset. time-standard="UTC" returns
    # timestamps in UTC; the local time conversion happens later in the pipeline.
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

    # Progress message.
    print(f"\nDownloading {year}...")

    try:

        response = requests.get(
            URL,
            params=params,
            # Allow up to 180 seconds for the response, because hourly data for a full year is large.
            timeout=180
        )

        # Raise an error on HTTP failure.
        response.raise_for_status()

        # Parse the JSON body.
        data = response.json()

        # Pull the hourly values for the variable from the nested JSON structure.
        values = data["properties"]["parameter"][PARAMETER]

        # Reject an empty response.
        if not values:
            raise ValueError("No solar data returned.")

        with open(output_file, "w", encoding="utf-8") as f:
            # Save the full response as formatted JSON.
            json.dump(data, f, indent=2)

        # Read the units reported by the API (expected W/m2). The chained .get calls return "Unknown" if any key is missing,
        # rather than raising an error.
        units = data.get("parameters", {}).get(
            PARAMETER, {}
        ).get("units", "Unknown")

        print(f"{year}: Download successful")
        print(f"Hourly observations: {len(values)}")
        print(f"Units: {units}")

        downloaded += 1

    # Any error (network, HTTP status, bad JSON, empty data) is reported, and the loop moves to the next year.
    except Exception as e:

        print(f"{year}: DOWNLOAD FAILED")
        print(f"Error: {e}")

        failed += 1

    # Pause 2 seconds between requests to respect the API's rate limits.
    time.sleep(2)

# ============================================================
# Section 3: print the summary of the run.
# 3. Download summary
# ============================================================

print("\n" + "=" * 60)
print("NASA POWER DOWNLOAD SUMMARY")
print("=" * 60)

print(f"Downloaded: {downloaded}")
print(f"Already existed: {skipped}")
print(f"Failed: {failed}")
print(f"Output directory: {DATA_DIR}")
