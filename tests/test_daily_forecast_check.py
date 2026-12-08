"""Tests for the daily forecast-vs-actual comparison."""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).parent / "fixtures"
spec = importlib.util.spec_from_file_location(
    "daily_forecast_check", REPO / "scripts" / "daily_forecast_check.py"
)
check = importlib.util.module_from_spec(spec)
sys.modules["daily_forecast_check"] = check
spec.loader.exec_module(check)

RAW = REPO / "coding" / "data"
PROCESSED = RAW / "processed"


def test_parse_ieso_drops_rows_without_demand():
    frame = check.parse_ieso((FIXTURES / "ieso_sample.csv").read_text())
    assert frame["Hour"].tolist() == [23, 24]
    assert frame["Ottawa"].tolist() == [1092, 1012]


def test_parse_eccc_keeps_missing_temperature_as_nan():
    temp = check.parse_eccc((FIXTURES / "eccc_sample.csv").read_text())
    assert temp.index[0] == pd.Timestamp("2026-12-06 22:00")
    assert temp.iloc[0] == -3.1
    assert np.isnan(temp.iloc[1])
    assert temp.iloc[2] == -3.9


def test_open_meteo_is_relabelled_to_training_est_convention():
    payload = json.loads((FIXTURES / "open_meteo_sample.json").read_text())
    solar = check.parse_open_meteo(payload)
    # GMT 16:00 is an hour-end label: EST hour-start label = 16:00 - 6 h = 10:00.
    assert solar.index[0] == pd.Timestamp("2026-12-06 10:00")
    assert solar.iloc[0] == 120.0


def test_features_reproduce_the_training_data_exactly():
    """The live feature builder must equal the frozen 2025 test features."""
    ieso = pd.concat(
        [
            check.parse_ieso((RAW / "IESO" / f"PUB_DemandZonal_{y}.csv").read_text())
            for y in (2024, 2025)
        ],
        ignore_index=True,
    )
    weather = pd.read_csv(
        PROCESSED / "eccc_ottawa_hourly_2020_2025.csv", parse_dates=["DateTime_LST"]
    )
    temperature = weather.set_index("DateTime_LST")["Temperature_C"]
    nasa = pd.read_csv(
        PROCESSED / "nasa_ottawa_hourly_solar_2020_2025.csv", parse_dates=["DateTime_EST"]
    )
    solar = nasa.set_index("DateTime_EST")["Solar_Radiation_Wh_m2"]

    built = check.build_features(ieso, temperature, solar)
    test = check.exporter.load_split("test")
    test = test.assign(stamp=pd.to_datetime(test["DateTime_EST"])).set_index("stamp")
    columns = sorted(
        set(check.exporter.frozen_features("rf")[0])
        | set(check.exporter.frozen_features("lr")[0])
        | {check.exporter.TARGET}
    )
    left = built.reindex(test.index)[columns]
    assert left.notna().all().all()
    pd.testing.assert_frame_equal(left, test[columns].astype(float), check_dtype=False, atol=1e-9)


class _Const:
    def __init__(self, value):
        self.value = value

    def predict(self, frame):
        return np.full(len(frame), self.value)


def _models():
    feats = ["Demand_t"]
    return {"rf": _Const(100.0), "rf_features": feats, "lr": _Const(90.0), "lr_features": feats}


def _frame(hours=48, missing_at=None):
    index = pd.date_range("2026-12-06 01:00", periods=hours, freq="h")
    frame = pd.DataFrame(index=index)
    frame["Demand_t"] = 100.0
    frame["Target_Next_Hour"] = 110.0
    frame["Hour"] = np.where(index.hour == 0, 24, index.hour)
    frame["Target_Hour"] = (frame["Hour"] % 24) + 1
    date_ = pd.DatetimeIndex(index - pd.to_timedelta(frame["Hour"], unit="h")).normalize()
    frame["Target_Date"] = date_ + pd.to_timedelta((frame["Hour"] == 24).astype(int), "D")
    if missing_at is not None:
        frame.loc[frame.index[missing_at], "Demand_t"] = np.nan
    return frame


def test_forecast_day_pairs_predictions_with_actuals():
    result = check.forecast_day(_frame(), _models(), date(2026, 12, 7))
    assert [r["hour_ending"] for r in result["records"]] == list(range(1, 25))
    assert result["missing_hours"] == 0
    first = result["records"][0]
    assert (first["actual"], first["random_forest"], first["linear_regression"]) == (
        110.0,
        100.0,
        90.0,
    )
    assert first["persistence"] == 100.0


def test_forecast_day_reports_hours_lacking_inputs():
    result = check.forecast_day(_frame(missing_at=30), _models(), date(2026, 12, 7))
    assert result["missing_hours"] == 1
    assert len(result["records"]) == 23


def test_day_summary_is_mean_absolute_error():
    records = [
        {"actual": 100, "random_forest": 90, "linear_regression": 100, "persistence": 120},
        {"actual": 200, "random_forest": 210, "linear_regression": 200, "persistence": 180},
    ]
    summary = check.day_summary(records)
    assert summary == {
        "hours": 2,
        "random_forest_mae": 10.0,
        "linear_regression_mae": 0.0,
        "persistence_mae": 20.0,
    }


def test_history_keeps_one_week_and_is_idempotent():
    today = date(2026, 12, 8)
    result = {
        "records": [{"actual": 1, "random_forest": 1, "linear_regression": 1, "persistence": 1}]
    }
    history: dict = {}
    for offset in range(1, 11):
        history = check.update_history(
            history, date(2026, 12, 8 - offset) if offset < 8 else date(2026, 11, 28), result, today
        )
    again = check.update_history(history, date(2026, 12, 7), result, today)
    assert again["days"].keys() == history["days"].keys()
    assert min(history["days"]) >= "2026-12-01"
    assert len(history["days"]) <= check.RETENTION_DAYS


def test_days_to_process_backfills_only_missing_days():
    today = date(2026, 12, 8)
    assert len(check.days_to_process({}, today, None)) == check.RETENTION_DAYS
    history = {"days": {"2026-12-06": {}, "2026-12-07": {}}}
    pending = check.days_to_process(history, today, None)
    assert date(2026, 12, 7) not in pending and date(2026, 12, 6) not in pending
    assert pending[-1] == date(2026, 12, 5)
    assert check.days_to_process(history, today, date(2026, 12, 7)) == [date(2026, 12, 7)]


def test_empty_day_is_not_recorded():
    history = check.update_history({}, date(2026, 12, 7), {"records": []}, date(2026, 12, 8))
    assert history["days"] == {}


@pytest.mark.parametrize("offset", [0])
def test_est_today_uses_fixed_offset(offset):
    from datetime import UTC, datetime

    now = datetime(2026, 12, 8, 3, 0, tzinfo=UTC)  # 22:00 EST on 7 Dec
    assert (now + check.EST).date() == date(2026, 12, 7)


def test_history_js_flattens_days_in_order_and_picks_nice_ticks():
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        pytest.skip("node is required")
    rec = {
        "hour_ending": 1,
        "actual": 1,
        "random_forest": 1,
        "linear_regression": 1,
        "persistence": 1,
    }
    history = {
        "days": {
            "2026-12-06": {"records": [rec]},
            "2026-12-05": {"records": [rec, {**rec, "hour_ending": 2}]},
        }
    }
    payload = {"history": history, "range": [843, 1356, 5]}
    out = subprocess.run(
        [node, str(REPO / "tests" / "node_history.js")],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=True,
    )
    result = json.loads(out.stdout)
    assert [(p["day"], p["hourEnding"]) for p in result["flat"]["points"]] == [
        ("2026-12-05", 1),
        ("2026-12-05", 2),
        ("2026-12-06", 1),
    ]
    assert result["range"]["lo"] <= 843 and result["range"]["hi"] >= 1356
    assert result["range"]["ticks"][0] == result["range"]["lo"]
