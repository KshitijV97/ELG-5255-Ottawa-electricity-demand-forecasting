"""Forecast Ottawa demand forward from the latest published data.

Covers every hour to the end of tomorrow, plus today's and tomorrow's minimum hourly
demand.

Run hourly by ``.github/workflows/live-forecast.yml``.

Why "forward from the latest data" rather than one hour ahead of now: IESO publishes
Ottawa-zone demand once a day (around 07:30 EST), up to the end of the previous day.
So when this runs, the newest known reading is usually 8 to 32 hours old. The frozen
models forecast one step (one hour, or one day) ahead; to reach the hour after "now"
they are stepped forward, each forecast becoming the next step's "latest demand".
Future weather comes from Open-Meteo's forecast. The typical error at each distance
ahead is measured by ``--backtest`` on the 2025 test year and shipped with the output.

Sources (all public, no keys): IESO ``PUB_DemandZonal`` (demand), ECCC Ottawa Intl A
hourly observations (temperature, wind), Open-Meteo (temperature and wind forecast,
shortwave radiation).

Usage::

    python3 scripts/live_forecast.py --out forecast.json
    python3 scripts/live_forecast.py --backtest docs/live/models/forward_backtest.json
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
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import daily_forecast_check as check  # noqa: E402
import export_hourly_model as exporter  # noqa: E402

DAILY_SUFFIX = "_population_holidays_solar_hc_wind.csv"
DAILY_TARGET = "Target_Next_Day_Baseload"
OPEN_METEO_LIVE_URL = (
    "https://api.open-meteo.com/v1/forecast?latitude=45.4215&longitude=-75.6972"
    "&hourly=temperature_2m,wind_speed_10m,shortwave_radiation"
    "&past_days={past_days}&forecast_days=3&timezone=GMT&wind_speed_unit=kmh"
)
# ECCC reports in LST (fixed UTC-5); Open-Meteo instantaneous values are labelled in GMT.
GMT_TO_LST = pd.Timedelta(hours=-5)
BACKTEST_HOURS = 72  # data can be up to 32 h old and we forecast to the end of tomorrow
BACKTEST_DAYS = 3
RECENT_ACTUAL_HOURS = 72
COMPARE_HOURS = 12  # latest published hours scored against what the page forecast
PUBLISH_HOUR_EST = 8  # IESO refreshes at about 07:30 EST; treat a day as known from 08:00
LOG_RETENTION_DAYS = 4
BIAS_FIT_SPLIT = "validation"  # 2024: the correction is fitted here and scored on 2025
BACKTEST_PATH = SCRIPT_DIR.parent / "docs" / "live" / "models" / "forward_backtest.json"
HOUR = pd.Timedelta(hours=1)


# --------------------------------------------------------------------------- models


def frozen_daily(kind: str) -> tuple[list[str], pd.Series]:
    """Frozen daily feature list and configuration row (``"rf"`` or ``"lr"``)."""
    path = {
        "rf": exporter.PROCESSED
        / "rf_final_feature_selection"
        / "rf_final_best_feature_configurations.csv",
        "lr": exporter.PROCESSED / "lr_feature_selection" / "lr_best_feature_configurations.csv",
    }[kind]
    row = pd.read_csv(path).query("Task == 'Daily'").iloc[0]
    return json.loads(row["Features"]), row


def load_daily(name: str) -> pd.DataFrame:
    """One frozen daily split (``train``/``validation``/``test``)."""
    return pd.read_csv(exporter.PROCESSED / f"daily_{name}{DAILY_SUFFIX}", parse_dates=["Date"])


def train_models() -> dict:
    """Hourly: the browser forest and frozen linear model. Daily: the frozen models."""
    hourly = check.train_models()
    train = load_daily("train")
    rf_features, row = frozen_daily("rf")
    depth = row["max_depth"]
    daily_rf = RandomForestRegressor(
        n_estimators=int(row["n_estimators"]),
        max_depth=None if pd.isna(depth) else int(depth),
        min_samples_leaf=int(row["min_samples_leaf"]),
        min_samples_split=int(row["min_samples_split"]),
        max_features=int(row["max_features"]),
        random_state=42,
        n_jobs=-1,
    ).fit(train[rf_features], train[DAILY_TARGET])
    lr_features, _ = frozen_daily("lr")
    daily_lr = LinearRegression().fit(train[lr_features], train[DAILY_TARGET])
    return {
        **hourly,
        "daily_rf": daily_rf,
        "daily_rf_features": rf_features,
        "daily_lr": daily_lr,
        "daily_lr_features": lr_features,
    }


# ------------------------------------------------------------------- stepping forward


def step_hourly(model, features: list[str], actual: pd.Series, origins, exog, steps: int):
    """Forecast ``steps`` hours ahead from each origin, feeding forecasts back in.

    ``actual`` holds known demand by hour-ending time; values after an origin are never
    read for that origin. ``exog`` holds the non-demand inputs by forecast origin time.
    Returns an array ``[len(origins), steps]``; column ``k`` is ``k + 1`` hours ahead.
    """
    origins = pd.DatetimeIndex(origins)
    preds = np.full((len(origins), steps), np.nan)

    def demand_at(offset: int) -> np.ndarray:
        # Demand at origin + offset hours: known if offset <= 0, else a forecast.
        if offset <= 0:
            return actual.reindex(origins + offset * HOUR).to_numpy(dtype=float)
        return preds[:, offset - 1]

    for k in range(steps):
        t = origins + k * HOUR  # origin of this one-hour step
        row = exog.reindex(t).reset_index(drop=True)
        row["Demand_t"] = demand_at(k)
        for lag in check.LAG_HOURS:
            row[f"Demand_t_minus_{lag}"] = demand_at(k - lag)
        ok = row[features].notna().all(axis=1).to_numpy()
        if ok.any():
            preds[ok, k] = model.predict(row.loc[ok, features])
    return preds


def step_daily(model, features: list[str], baseload: pd.Series, rows: pd.DataFrame, last: date):
    """Forecast the minimum of each day after ``last``, feeding forecasts back in.

    ``baseload`` is the known daily minimum by date (through ``last``). ``rows`` holds
    the non-demand daily inputs indexed by feature date ``D`` (weather of ``D``,
    calendar of ``D + 1``); each row forecasts the minimum of ``D + 1``.
    Returns {target date: forecast} for every feature date in ``rows`` from ``last``.
    """
    known = baseload.copy()
    out = {}
    for d in sorted(x for x in rows.index if x.date() >= last):
        row = rows.loc[[d]].copy()
        row["Baseload_d"] = known.get(d, np.nan)
        row["Baseload_d_minus_1"] = known.get(d - pd.Timedelta(days=1), np.nan)
        row["Baseload_d_minus_7"] = known.get(d - pd.Timedelta(days=7), np.nan)
        if row[features].isna().any(axis=None):
            break
        target = d + pd.Timedelta(days=1)
        value = float(model.predict(row[features])[0])
        out[target] = value
        known[target] = value  # becomes "today's minimum" for the next step
    return out


# ----------------------------------------------------------------------------- inputs


def parse_eccc_hourly(text: str) -> pd.DataFrame:
    """ECCC hourly bulk CSV -> temperature (deg C) and wind speed (km/h) by LST hour."""
    rows = list(csv.DictReader(io.StringIO(text.lstrip("﻿"))))
    index, temp, wind = [], [], []
    for row in rows:
        if not row.get("Date/Time (LST)"):
            continue
        index.append(pd.Timestamp(row["Date/Time (LST)"]))
        temp.append(float(row["Temp (°C)"]) if row.get("Temp (°C)") else np.nan)
        wind.append(float(row["Wind Spd (km/h)"]) if row.get("Wind Spd (km/h)") else np.nan)
    frame = pd.DataFrame(
        {"Temperature_C": temp, "Wind_Speed_kmh": wind}, index=pd.DatetimeIndex(index)
    )
    return frame[~frame.index.duplicated(keep="last")].sort_index()


def parse_open_meteo_live(payload: dict) -> tuple[pd.DataFrame, pd.Series]:
    """Open-Meteo hourly -> (temperature and wind by LST hour, solar by training label)."""
    hourly = payload["hourly"]
    gmt = pd.to_datetime(hourly["time"])
    weather = pd.DataFrame(
        {
            "Temperature_C": pd.to_numeric(hourly["temperature_2m"], errors="coerce"),
            "Wind_Speed_kmh": pd.to_numeric(hourly["wind_speed_10m"], errors="coerce"),
        },
        index=gmt + GMT_TO_LST,
    )
    solar = pd.Series(
        pd.to_numeric(hourly["shortwave_radiation"], errors="coerce"),
        index=gmt + check.OPEN_METEO_TO_EST,
        name="Solar",
    )
    return weather, solar


def blend_weather(observed: pd.DataFrame, forecast: pd.DataFrame) -> pd.DataFrame:
    """Observed values where present (short gaps interpolated), Open-Meteo elsewhere.

    Adds ``Observed`` (True where the temperature is an observation).
    """
    hours = pd.date_range(
        min(observed.index.min(), forecast.index.min()),
        max(observed.index.max(), forecast.index.max()),
        freq="h",
    )
    obs = observed.reindex(hours).interpolate(
        limit=check.MAX_TEMPERATURE_GAP_HOURS, limit_area="inside"
    )
    out = obs.combine_first(forecast.reindex(hours))
    out["Observed"] = obs["Temperature_C"].notna()
    return out


def daily_inputs(
    days: pd.DatetimeIndex, weather: pd.DataFrame, solar: pd.Series, population: pd.Series
) -> pd.DataFrame:
    """Non-demand daily inputs for feature dates ``days``, as in scripts 11-31.

    Weather and solar are aggregated over hours 00-23 of the feature date; calendar,
    holiday and population describe the target date (the next day).
    """
    rows = {}
    years = range(days.min().year, days.max().year + 2)
    ontario = holidays.Canada(subdiv="ON", years=years, observed=True)
    for d in days:
        hours = pd.date_range(d, periods=24, freq="h")
        w = weather.reindex(hours)
        s = solar.reindex(hours)
        if w[["Temperature_C", "Wind_Speed_kmh"]].isna().any(axis=None) or s.isna().any():
            continue
        target = d + pd.Timedelta(days=1)
        mean = float(w["Temperature_C"].mean())
        rows[d] = {
            "Temperature_Mean_C": mean,
            "Temperature_Min_C": float(w["Temperature_C"].min()),
            "Temperature_Max_C": float(w["Temperature_C"].max()),
            "Solar_Radiation_Max": float(s.max()),
            "Solar_Radiation_Total": float(s.sum()),
            "Wind_Speed_Mean": float(w["Wind_Speed_kmh"].mean()),
            "Wind_Speed_Min": float(w["Wind_Speed_kmh"].min()),
            "Wind_Speed_Max": float(w["Wind_Speed_kmh"].max()),
            "HDD": max(0.0, check.BASE_TEMPERATURE_C - mean),
            "CDD": max(0.0, mean - check.BASE_TEMPERATURE_C),
            "DayOfWeek": target.dayofweek,
            "Month": target.month,
            "IsWeekend": int(target.dayofweek >= 5),
            "IsHoliday": int(target.date() in ontario),
            # Population is annual and ends at 2025; later years reuse the latest value.
            "Population": float(population.get(target.year, population.iloc[-1])),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def load_population() -> pd.Series:
    """Annual population used in training, by year."""
    frame = pd.read_csv(exporter.PROCESSED / "ottawa_ontario_population_2020_2025.csv")
    return frame.set_index("Year")["Population"].astype(float).sort_index()


def fetch_live(today: date) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series]:
    """Download demand, observed weather and Open-Meteo for the forecast."""
    session = check.http_session()
    start = today - timedelta(days=check.SOLAR_LOOKBACK_DAYS + 3)
    ieso = []
    for year in sorted({start.year, today.year}):
        suffix = "" if year == today.year else f"_{year}"
        response = session.get(check.IESO_URL.format(suffix=suffix), timeout=90)
        response.raise_for_status()
        ieso.append(check.parse_ieso(response.text))
    observed = []
    for year, month in sorted({(d.year, d.month) for d in pd.date_range(start, today)}):
        response = session.get(check.ECCC_URL.format(year=year, month=month), timeout=90)
        response.raise_for_status()
        observed.append(parse_eccc_hourly(response.text))
    response = session.get(
        OPEN_METEO_LIVE_URL.format(past_days=(today - start).days + 2), timeout=90
    )
    response.raise_for_status()
    forecast, solar = parse_open_meteo_live(response.json())
    return pd.concat(ieso, ignore_index=True), pd.concat(observed), forecast, solar


# ------------------------------------------------------------------------- forecast


def hour_label(stamp: pd.Timestamp) -> str:
    """Hour-ending timestamp as ``YYYY-MM-DD HH:MM`` (hour 24 shows as next day 00:00)."""
    return stamp.strftime("%Y-%m-%d %H:%M")


def origin_available_at(start: pd.Timestamp) -> pd.Timestamp:
    """Latest published hour (hour-ending) at EST wall-clock time ``start``.

    IESO publishes day D at about 07:30 EST on D + 1, so before 08:00 the newest full
    day is two days back, afterwards one.
    """
    days_back = 1 if start.hour >= PUBLISH_HOUR_EST else 2
    return start.normalize() - pd.Timedelta(days=days_back - 1)


def update_log(log: dict, document: dict, now: datetime) -> dict:
    """Record what the page shows as "next hour" until the next hourly run.

    Between this run and the next, the page's next hour is one of the two hours after
    the one in progress. Entries are keyed by hour-ending time and kept for
    ``LOG_RETENTION_DAYS``.
    """
    hour = pd.Timestamp((now + check.EST).replace(tzinfo=None)).floor("h")
    targets = {hour_label(hour + 2 * HOUR), hour_label(hour + 3 * HOUR)}
    entries = dict(log.get("entries", {}))
    for row in document["hourly"]:
        if row["time"] in targets and row["random_forest"] is not None:
            entries[row["time"]] = {
                "forecast": row["random_forest"],
                "hours_ahead": row["hours_ahead"],
                "issued_at": document["generated_at"],
            }
    cutoff = hour_label(hour - pd.Timedelta(days=LOG_RETENTION_DAYS))
    return {"entries": {k: v for k, v in sorted(entries.items()) if k >= cutoff}}


def compare_published(
    models, demand, weather, solar, log: dict | None, correction: dict | None = None
) -> dict:
    """Score the forecasts for the latest ``COMPARE_HOURS`` published hours.

    Uses the forecast the page actually showed when the log has it ("logged");
    otherwise recomputes what it would have shown, starting from the data published by
    the start of that hour ("replayed"). Replays use today's weather record, which may
    be more accurate than the forecast available at the time.
    """
    entries = (log or {}).get("entries", {})
    targets = demand.index[-COMPARE_HOURS:]
    rows, groups = {}, {}
    for t in targets:
        logged = entries.get(hour_label(t))
        if logged:
            rows[t] = {**logged, "source": "logged"}
        else:
            groups.setdefault(origin_available_at(t - HOUR), []).append(t)
    for origin, times in groups.items():
        steps = int((max(times) - origin) / HOUR)
        exog = check.exogenous_features(
            pd.date_range(origin, max(times) - HOUR, freq="h"), weather["Temperature_C"], solar
        )
        known = demand[demand.index <= origin]
        preds = step_hourly(models["rf"], models["rf_features"], known, [origin], exog, steps)[0]
        preds = apply_correction(preds, correction, "hourly")
        for t in times:
            k = int((t - origin) / HOUR)
            value = preds[k - 1]
            if not np.isnan(value):
                rows[t] = {
                    "forecast": round(float(value), 1),
                    "hours_ahead": k,
                    "source": "replayed",
                }
    out = []
    for t in targets:
        if t in rows:
            actual = float(demand[t])
            out.append(
                {
                    "time": hour_label(t),
                    "actual": actual,
                    "forecast": rows[t]["forecast"],
                    "error": round(rows[t]["forecast"] - actual, 1),
                    "hours_ahead": rows[t]["hours_ahead"],
                    "source": rows[t]["source"],
                }
            )
    errors = np.array([r["error"] for r in out])
    return {
        "hours": out,
        "mae": round(float(np.mean(np.abs(errors))), 1) if len(errors) else None,
        "logged": sum(r["source"] == "logged" for r in out),
    }


def make_forecast(
    ieso,
    observed,
    forecast_weather,
    solar,
    models,
    now: datetime,
    log: dict | None = None,
    correction: dict | None = None,
) -> dict:
    """Build the forecast document from fetched inputs.

    ``random_forest`` values include the bias correction when one is given;
    ``random_forest_uncorrected`` keeps the model's own output.
    """
    today = pd.Timestamp((now + check.EST).date())
    end = today + pd.Timedelta(days=2)  # end of tomorrow, as an hour-ending time
    demand = check.demand_series(ieso).dropna()
    origin = demand.index.max()  # latest published hour (hour-ending)
    steps = int((end - origin) / HOUR)
    weather = blend_weather(observed, forecast_weather)
    origins_needed = pd.date_range(origin, end - HOUR, freq="h")
    exog = check.exogenous_features(origins_needed, weather["Temperature_C"], solar)

    rf_raw = step_hourly(models["rf"], models["rf_features"], demand, [origin], exog, steps)[0]
    rf = apply_correction(rf_raw, correction, "hourly")
    lr = step_hourly(models["lr"], models["lr_features"], demand, [origin], exog, steps)[0]
    hourly = []
    for k in range(steps):
        target = origin + (k + 1) * HOUR
        start_hour = target - HOUR
        hourly.append(
            {
                "time": hour_label(target),
                "hours_ahead": k + 1,
                "random_forest": None if np.isnan(rf[k]) else round(float(rf[k]), 1),
                "random_forest_uncorrected": _round(rf_raw[k]),
                "linear_regression": None if np.isnan(lr[k]) else round(float(lr[k]), 1),
                "same_hour_last_known_day": _round(demand.get(target - same_hour_lag(k + 1))),
                "temperature_c": _round(weather["Temperature_C"].get(start_hour)),
                "weather": "observed" if bool(weather["Observed"].get(start_hour)) else "forecast",
            }
        )

    # Daily: today's minimum may already be partly known; it is still forecast here
    # because the day's full set of readings is not.
    path = pd.Series(rf, index=[origin + (k + 1) * HOUR for k in range(steps)])
    hour_dates = pd.DatetimeIndex(demand.index - HOUR).normalize()
    baseload = demand.groupby(hour_dates).min()
    full_days = demand.groupby(hour_dates).count()
    baseload = baseload[full_days == 24]
    last_day = baseload.index.max()
    days = pd.date_range(last_day - pd.Timedelta(days=7), end - pd.Timedelta(days=2), freq="D")
    rows = daily_inputs(days, weather, solar, load_population())
    daily = []
    rf_days = step_daily(
        models["daily_rf"], models["daily_rf_features"], baseload, rows, last_day.date()
    )
    lr_days = step_daily(
        models["daily_lr"], models["daily_lr_features"], baseload, rows, last_day.date()
    )
    for target, value in rf_days.items():
        hours = path[(path.index > target) & (path.index <= target + pd.Timedelta(days=1))]
        ahead = int((target - last_day).days)
        fixed = float(apply_correction([value], correction, "daily", first=ahead)[0])
        daily.append(
            {
                "date": target.strftime("%Y-%m-%d"),
                "days_ahead": ahead,
                "random_forest": round(fixed, 1),
                "random_forest_uncorrected": round(value, 1),
                "linear_regression": _round(lr_days.get(target)),
                "hourly_path_min": round(float(hours.min()), 1) if len(hours) == 24 else None,
            }
        )

    recent = demand[demand.index > origin - RECENT_ACTUAL_HOURS * HOUR]
    return {
        "generated_at": now.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "latest_demand_hour": hour_label(origin),
        "latest_full_day": last_day.strftime("%Y-%m-%d"),
        "hourly": hourly,
        "daily": daily,
        "recent_actual": [{"time": hour_label(t), "actual": float(v)} for t, v in recent.items()],
        "last_published_hours": compare_published(models, demand, weather, solar, log, correction),
        "model": {
            "hourly": dict(exporter.BROWSER_FOREST),
            "daily": "frozen Random Forest (300 trees, depth 15)",
            "trained_on": "2020-2023 (frozen split); not retrained on new data",
            "bias_correction": (
                "Random forest values add back its median miss at each distance ahead, "
                "fitted on 2024"
                if correction
                else "none"
            ),
        },
        "sources": {
            "demand": "IESO Hourly Zonal Demand, Ottawa zone (published daily)",
            "temperature": "ECCC Ottawa Intl A observations; Open-Meteo forecast after that",
            "wind": "ECCC Ottawa Intl A observations; Open-Meteo forecast after that",
            "solar": "Open-Meteo shortwave radiation (training used NASA POWER)",
        },
    }


def _round(value) -> float | None:
    return None if value is None or pd.isna(value) else round(float(value), 1)


# ------------------------------------------------------------------------- backtest


def same_hour_lag(hours_ahead: int) -> pd.Timedelta:
    """Shift back to the same clock hour on the latest day already known."""
    return pd.Timedelta(days=-(-hours_ahead // 24))


def _error_stats(errors: np.ndarray) -> dict:
    """MAE, mean bias, median and the 10th/90th percentiles of forecast minus actual, in MW."""
    errors = errors[~np.isnan(errors)]
    return {
        "n": int(len(errors)),
        "mae": round(float(np.mean(np.abs(errors))), 2),
        "bias": round(float(np.mean(errors)), 2),
        "median": round(float(np.median(errors)), 2),
        "p10": round(float(np.percentile(errors, 10)), 2),
        "p90": round(float(np.percentile(errors, 90)), 2),
    }


def backtest_errors(models: dict, split: str) -> dict:
    """Forecast minus actual from every midnight of a frozen split, by distance ahead.

    Each origin is the end of an IESO day (what the live job sees after IESO publishes).
    Weather inputs are the observations in the split, so the error excludes weather
    forecast error. Returns ``{"origins", "hourly": {name: (origins, hours)},
    "daily": {name: [errors at 1 day, 2 days, ...]}}``.
    """
    frames = [exporter.load_split(s) for s in ("train", "validation", "test")]
    rows = pd.concat(frames, ignore_index=True)
    rows["DateTime_EST"] = pd.to_datetime(rows["DateTime_EST"])
    rows = rows.drop_duplicates("DateTime_EST").set_index("DateTime_EST").sort_index()
    actual = rows["Demand_t"]
    target = rows[exporter.TARGET]
    actual = actual.combine_first(pd.Series(target.to_numpy(), index=target.index + HOUR))
    split_rows = exporter.load_split(split)
    times = pd.to_datetime(split_rows["DateTime_EST"])
    origins = pd.DatetimeIndex(sorted(t for t in times if t.hour == 0))
    truth = np.column_stack(
        [actual.reindex(origins + (k + 1) * HOUR).to_numpy() for k in range(BACKTEST_HOURS)]
    )

    hourly = {}
    for name, key in (("random_forest", "rf"), ("linear_regression", "lr")):
        preds = step_hourly(
            models[key], models[f"{key}_features"], actual, origins, rows, BACKTEST_HOURS
        )
        hourly[name] = preds - truth
    persist = actual.reindex(origins).to_numpy()[:, None]
    hourly["persistence"] = persist - truth
    hourly["same_hour_last_known_day"] = np.column_stack(
        [
            actual.reindex(origins + (k + 1) * HOUR - same_hour_lag(k + 1)).to_numpy() - truth[:, k]
            for k in range(BACKTEST_HOURS)
        ]
    )

    daily_frames = [load_daily(s) for s in ("train", "validation", "test")]
    days = pd.concat(daily_frames, ignore_index=True).drop_duplicates("Date").set_index("Date")
    days = days.sort_index()
    baseload_all = days["Baseload_d"]
    split_days = load_daily(split)["Date"]
    daily = {}
    for name, key in (("random_forest", "daily_rf"), ("linear_regression", "daily_lr")):
        errors = {k: [] for k in range(1, BACKTEST_DAYS + 1)}
        for last in split_days:
            known = baseload_all[baseload_all.index <= last]
            window = days.loc[last : last + pd.Timedelta(days=BACKTEST_DAYS - 1)]
            out = step_daily(models[key], models[f"{key}_features"], known, window, last.date())
            for k in range(1, BACKTEST_DAYS + 1):
                tgt = last + pd.Timedelta(days=k)
                if tgt in out and tgt in baseload_all.index:
                    errors[k].append(out[tgt] - baseload_all[tgt])
        daily[name] = [np.array(errors[k]) for k in errors]
    return {"origins": len(origins), "hourly": hourly, "daily": daily}


def fit_bias_correction(errors: dict) -> dict:
    """Amount to add to the forest at each distance ahead: minus its median miss.

    Fitted on the validation year so the test year still measures it honestly. The
    median is the shift that minimises the absolute error (the reported metric) and is
    not pulled by a few unusual days such as holidays.
    """

    def shift(values: np.ndarray) -> float:
        values = values[~np.isnan(values)]
        return round(float(-np.median(values)), 2)

    hourly = errors["hourly"]["random_forest"]
    return {
        "fitted_on": BIAS_FIT_SPLIT,
        "statistic": "minus the median of forecast minus actual",
        "hourly": [shift(hourly[:, k]) for k in range(hourly.shape[1])],
        "daily": [shift(e) for e in errors["daily"]["random_forest"]],
    }


def apply_correction(values, correction: dict | None, kind: str, first: int = 1) -> np.ndarray:
    """Add the bias correction to forecasts ``first``, ``first + 1``, ... steps ahead.

    Past the fitted range the last value is reused; with no correction the values are
    returned unchanged.
    """
    values = np.asarray(values, dtype=float)
    if not correction:
        return values
    table = np.asarray(correction[kind], dtype=float)
    steps = np.arange(first, first + len(values))
    return values + table[np.minimum(steps, len(table)) - 1]


def load_correction(path: Path = BACKTEST_PATH) -> dict | None:
    """Read the bias correction shipped in the backtest file, if there is one."""
    if not path.exists():
        return None
    return json.loads(path.read_text()).get("bias_correction")


def backtest(models: dict, split: str = "test") -> dict:
    """Error by distance ahead on the test year, before and after the bias correction.

    The correction is fitted on the validation year (2024) and then applied to the test
    year (2025), so the corrected figures are out of sample.
    """
    correction = fit_bias_correction(backtest_errors(models, BIAS_FIT_SPLIT))
    errors = backtest_errors(models, split)
    hourly = {
        name: [_error_stats(e[:, k]) for k in range(e.shape[1])]
        for name, e in errors["hourly"].items()
    }
    rf = errors["hourly"]["random_forest"]
    hourly["random_forest_corrected"] = [
        _error_stats(rf[:, k] + correction["hourly"][k]) for k in range(rf.shape[1])
    ]
    daily = {name: [_error_stats(e) for e in errs] for name, errs in errors["daily"].items()}
    daily["random_forest_corrected"] = [
        _error_stats(e + correction["daily"][k])
        for k, e in enumerate(errors["daily"]["random_forest"])
    ]
    return {
        "split": split,
        "origins": errors["origins"],
        "note": "Observed weather; live forecasts also carry weather-forecast error.",
        "bias_correction": correction,
        "hourly": hourly,
        "daily": daily,
    }


# ----------------------------------------------------------------------------- main


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--out", type=Path, help="write the live forecast JSON here")
    group.add_argument("--backtest", type=Path, help="write the backtest JSON here")
    parser.add_argument("--log", type=Path, help="forecast log to read and update")
    args = parser.parse_args()
    models = train_models()
    if args.backtest:
        result = backtest(models)
        args.backtest.write_text(json.dumps(result, indent=1) + "\n")
        for k in (1, 6, 12, 24, 36, 48, 72):
            h = result["hourly"]
            print(
                f"hourly +{k} h: forest {h['random_forest'][k - 1]['mae']} MW, "
                f"same hour {h['same_hour_last_known_day'][k - 1]['mae']} MW"
            )
        for k in (1, 6, 12, 24, 36, 48, 72):
            raw = result["hourly"]["random_forest"][k - 1]
            fixed = result["hourly"]["random_forest_corrected"][k - 1]
            print(
                f"hourly +{k} h corrected: MAE {raw['mae']} -> {fixed['mae']} MW, "
                f"bias {raw['bias']} -> {fixed['bias']} MW"
            )
        for k, stats in enumerate(result["daily"]["random_forest"], start=1):
            fixed = result["daily"]["random_forest_corrected"][k - 1]
            print(f"daily +{k} d: forest MAE {stats['mae']} -> {fixed['mae']} MW corrected")
        return
    now = datetime.now(UTC)
    today = (now + check.EST).date()
    log = json.loads(args.log.read_text()) if args.log and args.log.exists() else {}
    document = make_forecast(*fetch_live(today), models, now, log, load_correction())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(document, indent=1) + "\n")
    if args.log:
        args.log.write_text(json.dumps(update_log(log, document, now), indent=1) + "\n")
    compared = document["last_published_hours"]
    print(f"last {len(compared['hours'])} published hours: MAE {compared['mae']} MW")
    print(f"latest demand {document['latest_demand_hour']}; {len(document['hourly'])} hours")


if __name__ == "__main__":
    main()
