"""Compare yesterday's next-hour forecasts with the demand that actually occurred.

Run daily by ``.github/workflows/daily-forecast-check.yml``. For every hour of the
target day it rebuilds the model inputs exactly as they stood one hour earlier,
predicts the next hour, and sets the prediction beside the demand IESO reports.

Data sources (all public, no keys):

* demand: IESO Hourly Zonal Demand report, Ottawa zone (``PUB_DemandZonal``)
* temperature: ECCC hourly observations, Ottawa Intl A (Climate ID 6106001)
* solar radiation: Open-Meteo ``shortwave_radiation`` (NASA POWER, used for training,
  lags by about three months, so it cannot supply yesterday's radiation)

Only lagged information is used (demand at hour t and earlier, solar at least one hour
old), so recomputing a day afterwards gives the predictions a live hourly job would
have made, apart from later data revisions.

Usage::

    python3 scripts/daily_forecast_check.py --history path/to/history.json
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import holidays
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import export_hourly_model as exporter  # noqa: E402

IESO_URL = "https://reports-public.ieso.ca/public/DemandZonal/PUB_DemandZonal{suffix}.csv"
ECCC_URL = (
    "https://climate.weather.gc.ca/climate_data/bulk_data_e.html"
    "?format=csv&stationID=49568&Year={year}&Month={month}&Day=1&timeframe=1"
    "&submit=Download+Data"
)
OPEN_METEO_URL = (
    "https://api.open-meteo.com/v1/forecast?latitude=45.4215&longitude=-75.6972"
    "&hourly=shortwave_radiation&past_days={past_days}&forecast_days=1&timezone=GMT"
)
# Open-Meteo labels an hourly mean at the END of the hour in GMT. The training solar
# series (NASA POWER) is labelled in EST at the START of the hour, so
# EST label L corresponds to Open-Meteo GMT time L + 5 h (UTC) + 1 h (end of hour).
OPEN_METEO_TO_EST = pd.Timedelta(hours=-6)

RETENTION_DAYS = 7
BASE_TEMPERATURE_C = 18.0
MAX_TEMPERATURE_GAP_HOURS = 6
EST = timedelta(hours=-5)  # IESO and the training data use fixed EST, no daylight saving
LAG_HOURS = (1, 24, 168)
SOLAR_LOOKBACK_DAYS = 9  # 168 h of lag plus the day itself


# --------------------------------------------------------------------------- parsing


def parse_ieso(text: str) -> pd.DataFrame:
    """Parse an IESO zonal-demand report into ``Date, Hour, Ottawa`` rows."""
    frame = pd.read_csv(io.StringIO(text), skiprows=3)
    frame = frame[["Date", "Hour", "Ottawa"]].copy()
    frame["Date"] = pd.to_datetime(frame["Date"])
    frame["Hour"] = pd.to_numeric(frame["Hour"])
    frame["Ottawa"] = pd.to_numeric(frame["Ottawa"], errors="coerce")
    return frame.dropna(subset=["Ottawa"]).sort_values(["Date", "Hour"]).reset_index(drop=True)


def parse_eccc(text: str) -> pd.Series:
    """Parse an ECCC hourly bulk CSV into temperature (deg C) indexed by LST time."""
    rows = list(csv.DictReader(io.StringIO(text.lstrip("﻿"))))
    index, values = [], []
    for row in rows:
        stamp, temp = row["Date/Time (LST)"], row["Temp (°C)"]
        if stamp:
            index.append(pd.Timestamp(stamp))
            values.append(float(temp) if temp else np.nan)
    return pd.Series(values, index=pd.DatetimeIndex(index), name="Temperature_C")


def parse_open_meteo(payload: dict) -> pd.Series:
    """Parse Open-Meteo hourly radiation into W/m2 indexed by the training EST label."""
    hourly = payload["hourly"]
    index = pd.to_datetime(hourly["time"]) + OPEN_METEO_TO_EST
    return pd.Series(hourly["shortwave_radiation"], index=index, dtype=float, name="Solar")


# ---------------------------------------------------------------------------- features


def exogenous_features(
    hours: pd.DatetimeIndex, temperature: pd.Series, solar: pd.Series
) -> pd.DataFrame:
    """Weather and calendar inputs for forecast origins ``hours`` (everything but demand).

    ``hours`` are hour-ending timestamps of the latest demand already known; each row
    describes the forecast of the following hour. ``temperature`` is indexed by LST hour
    and ``solar`` by the training EST label. Shared by the daily check and the live
    forecast so both build inputs exactly as the training pipeline did.
    """
    frame = pd.DataFrame(index=hours)
    temp = temperature[~temperature.index.duplicated(keep="last")].reindex(hours)
    frame["Temperature_C"] = temp.interpolate(limit=MAX_TEMPERATURE_GAP_HOURS, limit_area="inside")
    frame["HDH"] = np.maximum(0, BASE_TEMPERATURE_C - frame["Temperature_C"])
    frame["CDH"] = np.maximum(0, frame["Temperature_C"] - BASE_TEMPERATURE_C)

    for lag in LAG_HOURS:
        frame[f"Solar_Radiation_t_minus_{lag}"] = solar.reindex(
            hours - pd.Timedelta(hours=lag)
        ).to_numpy()

    hour = hours.hour
    frame["Hour"] = np.where(hour == 0, 24, hour)
    frame["Date"] = pd.DatetimeIndex(hours - pd.to_timedelta(frame["Hour"], unit="h")).normalize()
    frame["Target_Hour"] = (frame["Hour"] % 24) + 1
    frame["Target_Date"] = frame["Date"] + pd.to_timedelta((frame["Hour"] == 24).astype(int), "D")
    frame["DayOfWeek"] = frame["Target_Date"].dt.dayofweek
    frame["Month"] = frame["Target_Date"].dt.month
    frame["IsWeekend"] = (frame["DayOfWeek"] >= 5).astype(int)

    years = range(
        int(frame["Target_Date"].dt.year.min()), int(frame["Target_Date"].dt.year.max()) + 1
    )
    ontario = holidays.Canada(subdiv="ON", years=years, observed=True)
    frame["IsHoliday"] = frame["Target_Date"].map(lambda d: int(d.date() in ontario))
    return frame


def demand_series(ieso: pd.DataFrame) -> pd.Series:
    """Ottawa demand indexed by hour-ending timestamp (``Date + Hour``), one row per hour."""
    stamp = ieso["Date"] + pd.to_timedelta(ieso["Hour"], unit="h")
    demand = pd.Series(ieso["Ottawa"].to_numpy(), index=pd.DatetimeIndex(stamp))
    demand = demand[~demand.index.duplicated(keep="last")]
    return demand.reindex(pd.date_range(demand.index.min(), demand.index.max(), freq="h"))


def build_features(ieso: pd.DataFrame, temperature: pd.Series, solar: pd.Series) -> pd.DataFrame:
    """Rebuild the hourly model inputs, matching the training pipeline.

    One row per IESO hour. ``T`` is the hour-ending timestamp (``Date + Hour``) of the
    demand already known; the row forecasts the following hour. Definitions follow
    ``coding/02_prepare_featuresv1.py``, ``06_merge_eccc_ieso.py``,
    ``26_merge_solar_features.py`` and ``28_prepare_heating_cooling_features.py``.
    """
    demand = demand_series(ieso)
    hours = demand.index

    frame = pd.DataFrame(index=hours)
    frame["Demand_t"] = demand
    for lag in LAG_HOURS:
        frame[f"Demand_t_minus_{lag}"] = demand.shift(lag)
    frame[exporter.TARGET] = demand.shift(-1)
    return frame.join(exogenous_features(hours, temperature, solar))


# -------------------------------------------------------------------------- evaluation


def forecast_day(frame: pd.DataFrame, models: dict, day: date) -> dict:
    """Predict every hour of ``day`` and pair it with the actual demand."""
    rows = frame[frame["Target_Date"] == pd.Timestamp(day)]
    features = sorted(set(models["rf_features"]) | set(models["lr_features"]))
    complete = rows.dropna(subset=[*features, exporter.TARGET])
    records = []
    if len(complete):
        rf = models["rf"].predict(complete[models["rf_features"]])
        lr = models["lr"].predict(complete[models["lr_features"]])
        for (_, row), rf_value, lr_value in zip(complete.iterrows(), rf, lr, strict=True):
            records.append(
                {
                    "hour_ending": int(row["Target_Hour"]),
                    "actual": float(row[exporter.TARGET]),
                    "random_forest": round(float(rf_value), 2),
                    "linear_regression": round(float(lr_value), 2),
                    "persistence": float(row["Demand_t"]),
                }
            )
    records.sort(key=lambda r: r["hour_ending"])
    return {"records": records, "missing_hours": 24 - len(records)}


def day_summary(records: list[dict]) -> dict:
    """Mean absolute error in MW for each model over one day's records."""
    actual = np.array([r["actual"] for r in records])
    out = {"hours": len(records)}
    for name in ("random_forest", "linear_regression", "persistence"):
        out[f"{name}_mae"] = round(
            float(np.mean(np.abs(np.array([r[name] for r in records]) - actual))), 3
        )
    return out


# ----------------------------------------------------------------------------- history


def update_history(history: dict, day: date, result: dict, today: date) -> dict:
    """Insert one day's result, drop days outside the retention window."""
    days = dict(history.get("days", {}))
    if result["records"]:
        days[day.isoformat()] = {**day_summary(result["records"]), **result}
    cutoff = (today - timedelta(days=RETENTION_DAYS)).isoformat()
    days = {k: v for k, v in sorted(days.items()) if k >= cutoff}
    return {**history, "days": days}


def days_to_process(history: dict, today: date, explicit: date | None) -> list[date]:
    """Return the EST days still missing from the last ``RETENTION_DAYS``, oldest first."""
    if explicit:
        return [explicit]
    present = set(history.get("days", {}))
    wanted = [today - timedelta(days=n) for n in range(RETENTION_DAYS, 0, -1)]
    return [d for d in wanted if d.isoformat() not in present]


# ------------------------------------------------------------------------------ fetching


def http_session() -> requests.Session:
    """Session with retries and a generic client name."""
    session = requests.Session()
    retry = Retry(total=4, backoff_factor=2, status_forcelist=(429, 500, 502, 503, 504))
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.headers["User-Agent"] = "ottawa-load-forecast-check"
    return session


def fetch_inputs(days: list[date], today: date) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Download demand, temperature and solar covering ``days`` plus their lags."""
    session = http_session()
    start = min(days) - timedelta(days=SOLAR_LOOKBACK_DAYS)
    years = sorted({start.year, today.year})

    ieso_frames = []
    for year in years:
        suffix = "" if year == today.year else f"_{year}"
        response = session.get(IESO_URL.format(suffix=suffix), timeout=90)
        response.raise_for_status()
        ieso_frames.append(parse_ieso(response.text))
    ieso = pd.concat(ieso_frames, ignore_index=True)

    months = sorted({(d.year, d.month) for d in pd.date_range(start, today)})
    temps = []
    for year, month in months:
        response = session.get(ECCC_URL.format(year=year, month=month), timeout=90)
        response.raise_for_status()
        temps.append(parse_eccc(response.text))
    temperature = pd.concat(temps)

    past_days = (today - start).days + 2
    if past_days > 92:
        raise ValueError("Open-Meteo serves at most 92 past days; use a more recent --date")
    response = session.get(OPEN_METEO_URL.format(past_days=past_days), timeout=90)
    response.raise_for_status()
    return ieso, temperature, parse_open_meteo(response.json())


# ---------------------------------------------------------------------------------- main


def train_models() -> dict:
    """Train the frozen hourly models on the frozen training split."""
    train = exporter.load_split("train")
    rf, rf_features = exporter.train_forest(train)
    lr, lr_features = exporter.train_linear(train)
    return {"rf": rf, "rf_features": rf_features, "lr": lr, "lr_features": lr_features}


def run(history_path: Path, explicit: date | None, now: datetime) -> dict:
    """Update the history file; return the new history."""
    history = json.loads(history_path.read_text()) if history_path.exists() else {}
    today = (now + EST).date()  # current EST calendar day
    pending = days_to_process(history, today, explicit)
    if not pending:
        print("History is already up to date.")
        return history

    ieso, temperature, solar = fetch_inputs(pending, today)
    frame = build_features(ieso, temperature, solar)
    models = train_models()

    for day in pending:
        result = forecast_day(frame, models, day)
        if not result["records"]:
            print(f"::warning::No complete data yet for {day}; will retry on the next run.")
            continue
        if result["missing_hours"]:
            print(f"::warning::{day}: {result['missing_hours']} hour(s) lacked inputs.")
        history = update_history(history, day, result, today)
        summary = history["days"][day.isoformat()]
        print(
            f"{day}: forest {summary['random_forest_mae']:.2f} MW, "
            f"linear {summary['linear_regression_mae']:.2f} MW, "
            f"persistence {summary['persistence_mae']:.2f} MW ({summary['hours']} h)"
        )

    history["updated_at"] = now.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    history["model"] = {
        "random_forest": dict(exporter.BROWSER_FOREST),
        "trained_on": "2020-2023 (frozen split); not retrained on new data",
    }
    history["sources"] = {
        "demand": "IESO Hourly Zonal Demand, Ottawa zone",
        "temperature": "ECCC hourly observations, Ottawa Intl A (6106001)",
        "solar": "Open-Meteo shortwave radiation (training used NASA POWER)",
    }
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text(json.dumps(history, indent=1) + "\n")
    return history


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--history", type=Path, required=True, help="history.json to update")
    parser.add_argument("--date", type=date.fromisoformat, help="EST day to (re)process")
    args = parser.parse_args()
    run(args.history, args.date, datetime.now(UTC))


if __name__ == "__main__":
    main()
