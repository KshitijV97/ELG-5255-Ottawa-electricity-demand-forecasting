# FILE PURPOSE (weather stage 1): downloads hourly weather observations for Ottawa from Environment and
# Climate Change Canada (ECCC). Station 6106001 is the Ottawa climate station. The data are requested as
# one CSV per calendar month for 2020-2025 (6 years x 12 months = 72 files).

# Standard library helpers: Path for file paths and time for pausing between requests.
# requests is used for HTTP. pandas is used to validate each downloaded CSV.
from pathlib import Path
# requests: HTTP client library.
import requests
import pandas as pd
# time: standard library, used for the polite pause between requests.
import time

# Section 1: folders. BASE_DIR is the folder containing this script. Downloads are stored in data/ECCC.
# ============================================================
# 1. Project directories
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
ECCC_DIR = BASE_DIR / "data" / "ECCC"

# Create the download folder if it does not exist.
ECCC_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# 2. ECCC station configuration
# Section 2: station and request settings.
# ============================================================

# CLIMATE_ID is the ECCC station identifier for Ottawa (Ottawa CDA RCS).
CLIMATE_ID = "6106001"
# Endpoint of the ECCC bulk-data download page.
BASE_URL = "https://climate.weather.gc.ca/climate_data/bulk_data_e.html"

# Years to download, inclusive (2020-2025).
START_YEAR = 2020
END_YEAR = 2025

# A requests.Session reuses the underlying TCP/TLS connection for all the requests, which is faster.
session = requests.Session()

# Section 3: download loop. Each (year, month) pair produces one file.
# ============================================================
# 3. Download monthly hourly weather data
# ============================================================

# Counters for the summary at the end, plus a list of files that failed.
downloaded = 0
skipped = 0
failed = []

# Outer loop: years 2020 to 2025 inclusive (END_YEAR + 1 because range() excludes its end).
for year in range(START_YEAR, END_YEAR + 1):

    # Inner loop: months 1 to 12.
    for month in range(1, 13):

        # Target file name for this month, following the pattern ECCC uses for hourly data.
        filename = (
            f"en_climate_hourly_ON_{CLIMATE_ID}_"
            f"{month:02d}-{year}_P1H.csv"
        )

        # Full local path of the target file.
        output_file = ECCC_DIR / filename

        # Idempotent download: if the file already exists the request is skipped, so the script can be re-run
        # safely after an interruption.
        # Skip files already downloaded
        if output_file.exists():
            print(f"Already exists: {filename}")
            skipped += 1
            continue

        # Query parameters sent to ECCC. timeframe=1 means hourly data and time="LST" means local standard time.
        params = {
            "format": "csv",
            "climate_id": CLIMATE_ID,
            "Year": year,
            "Month": month,
            "Day": 1,
            "time": "LST",
            "timeframe": 1,
            "submit": "Download Data"
        }

        # Start of the error-handling block. Any failure in this block is recorded and the loop continues.
        try:
            # Send the HTTP GET request with a 60-second timeout so the script cannot hang forever.
            response = session.get(
                BASE_URL,
                params=params,
                timeout=60
            )

            # Raise an exception for HTTP error codes (4xx and 5xx).
            response.raise_for_status()

            # Validate the downloaded CSV
            # Import BytesIO here so that the CSV text in memory can be read with pandas as if it were a file.
            from io import BytesIO

            # Parse the downloaded bytes into a DataFrame. This is the validation step: a corrupt or HTML error page would fail here.
            test_df = pd.read_csv(BytesIO(response.content))

            # Columns the code relies on later. Their presence confirms that the response is the expected hourly CSV.
            required_columns = [
                "Climate ID",
                "Date/Time (LST)",
                "Temp (°C)"
            ]

            # Check that every required column is present.
            if not all(
                col in test_df.columns
                for col in required_columns
            ):
                raise ValueError("Unexpected CSV format")

            # Reject empty files.
            if test_df.empty:
                raise ValueError("Downloaded CSV is empty")

            # Check that every row belongs to the Ottawa station. The comparison is done on the text value of Climate ID.
            if not (
                test_df["Climate ID"].astype(str) == CLIMATE_ID
            ).all():
                raise ValueError("Climate ID mismatch")

            # Save validated file
            # Save the file only after it has passed all of the checks above, so no bad data reaches disk.
            output_file.write_bytes(response.content)

            # Count the successful download.
            downloaded += 1
            print(f"Downloaded: {filename} ({len(test_df)} rows)")

            # Avoid sending requests too quickly
            # Pause half a second between requests, to avoid overloading the ECCC server.
            time.sleep(0.5)

        # Any exception (network error, bad CSV, failed validation) lands here. The error is logged and the filename is recorded.
        except Exception as error:
            print(f"FAILED: {filename} — {error}")
            failed.append(filename)

# Section 4: summary of the download run.
# ============================================================
# 4. Download summary
# ============================================================

print("\n========================================")
print("ECCC DOWNLOAD SUMMARY")
print("========================================")

print(f"Downloaded: {downloaded}")
print(f"Skipped existing files: {skipped}")
print(f"Failed: {len(failed)}")

# List the files that failed so they can be retried by running the script again.
if failed:
    print("\nFailed files:")
    for filename in failed:
        print(filename)

# Print the folder that holds the downloaded data.
print(f"\nData directory: {ECCC_DIR}")
print("\nDownload process completed.")
