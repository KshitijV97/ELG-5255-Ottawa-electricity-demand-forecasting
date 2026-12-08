"""Tests for the forward (live) forecast in scripts/live_forecast.py."""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).parent / "fixtures"
PROCESSED = REPO / "coding" / "data" / "processed"
sys.path.insert(0, str(REPO / "scripts"))
spec = importlib.util.spec_from_file_location(
    "live_forecast", REPO / "scripts" / "live_forecast.py"
)
live = importlib.util.module_from_spec(spec)
sys.modules["live_forecast"] = live
spec.loader.exec_module(live)


class _NextIsPlusOne:
    """Predicts the latest demand plus one, so stepping forward counts upwards."""

    def predict(self, frame):
        return frame["Demand_t"].to_numpy() + 1


def test_step_hourly_feeds_each_forecast_into_the_next_step():
    times = pd.date_range("2025-01-01 01:00", periods=400, freq="h")
    actual = pd.Series(np.arange(400, dtype=float), index=times)
    exog = pd.DataFrame({"x": 0.0}, index=times)
    origin = times[200]
    preds = live.step_hourly(_NextIsPlusOne(), ["Demand_t"], actual, [origin], exog, 5)
    assert preds[0].tolist() == [201.0, 202.0, 203.0, 204.0, 205.0]


def test_step_hourly_never_reads_demand_after_the_origin():
    times = pd.date_range("2025-01-01 01:00", periods=400, freq="h")
    actual = pd.Series(np.arange(400, dtype=float), index=times)
    leaky = actual.copy()
    leaky[times > times[200]] = 1e9  # future values must not matter
    exog = pd.DataFrame({"x": 0.0}, index=times)
    feats = ["Demand_t", "Demand_t_minus_1", "Demand_t_minus_24"]

    class _Sum:
        def predict(self, frame):
            return frame[feats].sum(axis=1).to_numpy() / 3

    a = live.step_hourly(_Sum(), feats, actual, [times[200]], exog, 30)
    b = live.step_hourly(_Sum(), feats, leaky, [times[200]], exog, 30)
    np.testing.assert_array_equal(a, b)


def test_step_daily_uses_its_own_forecast_as_the_next_days_minimum():
    days = pd.date_range("2025-01-01", periods=20, freq="D")
    baseload = pd.Series(np.arange(20, dtype=float), index=days)
    rows = pd.DataFrame({"x": 0.0}, index=days)

    class _Plus10:
        def predict(self, frame):
            return frame["Baseload_d"].to_numpy() + 10

    out = live.step_daily(_Plus10(), ["Baseload_d"], baseload[:11], rows[10:13], days[10].date())
    assert list(out.values()) == [20.0, 30.0, 40.0]
    assert list(out) == [days[11], days[12], days[13]]


def test_same_hour_lag_goes_back_to_the_latest_known_day():
    assert live.same_hour_lag(1) == pd.Timedelta(days=1)
    assert live.same_hour_lag(24) == pd.Timedelta(days=1)
    assert live.same_hour_lag(25) == pd.Timedelta(days=2)


def test_parse_eccc_hourly_reads_temperature_and_wind():
    frame = live.parse_eccc_hourly((FIXTURES / "eccc_wind_sample.csv").read_text())
    assert frame.index[0] == pd.Timestamp("2026-12-06 22:00")
    assert frame.iloc[0].tolist() == [-3.1, 15.0]
    assert np.isnan(frame.iloc[1]["Temperature_C"])


def test_parse_open_meteo_live_relabels_each_variable():
    payload = json.loads((FIXTURES / "open_meteo_live_sample.json").read_text())
    weather, solar = live.parse_open_meteo_live(payload)
    # Instantaneous temperature at 16:00 GMT is 11:00 LST.
    assert weather.index[0] == pd.Timestamp("2026-12-06 11:00")
    assert weather.iloc[0].tolist() == [-2.5, 12.0]
    # Radiation is an hour-end mean: EST hour-start label = 16:00 - 6 h.
    assert solar.index[0] == pd.Timestamp("2026-12-06 10:00")


def test_blend_prefers_observations_and_marks_forecast_hours():
    hours = pd.date_range("2026-12-06 00:00", periods=6, freq="h")
    observed = pd.DataFrame(
        {"Temperature_C": [1.0, np.nan, 3.0, np.nan, np.nan, np.nan]}, index=hours
    )
    observed["Wind_Speed_kmh"] = 10.0
    forecast = pd.DataFrame({"Temperature_C": 9.0, "Wind_Speed_kmh": 20.0}, index=hours)
    out = live.blend_weather(observed.iloc[:3], forecast)
    assert out["Temperature_C"].tolist() == [1.0, 2.0, 3.0, 9.0, 9.0, 9.0]
    assert out["Observed"].tolist() == [True, True, True, False, False, False]


# ---------------------------------------------------------------- end to end, offline


@pytest.fixture(scope="module")
def models():
    return live.train_models()


CORRECTION = {"hourly": [float(k) for k in range(1, 73)], "daily": [5.0, 6.0, 7.0]}


@pytest.fixture(scope="module")
def december_forecast(models):
    """Run the live forecast on 16 Dec 2025, 10:00 EST, with the training data as inputs."""
    return _december(models)


@pytest.fixture(scope="module")
def december_corrected(models):
    """Run the same forecast with a made-up bias correction (k MW at k hours ahead)."""
    return _december(models, CORRECTION)


def _december(models, correction=None):
    raw = REPO / "coding" / "data" / "IESO" / "PUB_DemandZonal_2025.csv"
    ieso = live.check.parse_ieso(raw.read_text())
    ieso = ieso[ieso["Date"] <= "2025-12-15"]
    temp = pd.read_csv(PROCESSED / "eccc_ottawa_hourly_2020_2025.csv", parse_dates=["DateTime_LST"])
    wind = pd.read_csv(
        PROCESSED / "eccc_ottawa_hourly_wind_clean_2020_2025.csv", parse_dates=["DateTime_LST"]
    )
    weather = pd.DataFrame(
        {
            "Temperature_C": temp.set_index("DateTime_LST")["Temperature_C"],
            "Wind_Speed_kmh": wind.set_index("DateTime_LST")["Wind_Speed_kmh"],
        }
    )
    weather = weather.loc["2025-11-01":"2025-12-31"]
    observed = weather.loc[:"2025-12-16 09:00"]
    nasa = pd.read_csv(
        PROCESSED / "nasa_ottawa_hourly_solar_2020_2025.csv", parse_dates=["DateTime_EST"]
    )
    solar = nasa.set_index("DateTime_EST")["Solar_Radiation_Wh_m2"].loc["2025-11-01":]
    now = datetime(2025, 12, 16, 15, 0, tzinfo=UTC)  # 10:00 EST
    return live.make_forecast(ieso, observed, weather, solar, models, now, None, correction)


def test_forecast_starts_after_the_latest_published_hour(december_forecast):
    doc = december_forecast
    assert doc["latest_demand_hour"] == "2025-12-16 00:00"
    assert doc["latest_full_day"] == "2025-12-15"
    assert doc["hourly"][0]["time"] == "2025-12-16 01:00"
    assert doc["hourly"][-1]["time"] == "2025-12-18 00:00"  # end of tomorrow
    assert len(doc["hourly"]) == 48
    assert all(h["random_forest"] is not None for h in doc["hourly"])
    assert doc["hourly"][0]["weather"] == "observed"
    assert doc["hourly"][-1]["weather"] == "forecast"
    assert doc["recent_actual"][-1]["time"] == "2025-12-16 00:00"


def test_first_hour_matches_the_frozen_model_on_the_training_inputs(december_forecast, models):
    test = live.exporter.load_split("test")
    row = test[test["DateTime_EST"] == "2025-12-16 00:00:00"]
    expected = models["rf"].predict(row[models["rf_features"]])[0]
    assert december_forecast["hourly"][0]["random_forest"] == pytest.approx(expected, abs=0.051)


def test_next_day_minimum_matches_the_frozen_daily_model(december_forecast, models):
    daily = december_forecast["daily"]
    assert [d["date"] for d in daily] == ["2025-12-16", "2025-12-17"]
    assert [d["days_ahead"] for d in daily] == [1, 2]
    frozen = live.load_daily("test")
    row = frozen[frozen["Date"] == "2025-12-15"]
    expected = models["daily_rf"].predict(row[models["daily_rf_features"]])[0]
    assert daily[0]["random_forest"] == pytest.approx(expected, abs=0.051)


def test_committed_backtest_has_every_horizon():
    doc = json.loads((REPO / "docs" / "live" / "models" / "forward_backtest.json").read_text())
    assert doc["split"] == "test"
    for name in ("random_forest", "linear_regression", "persistence", "same_hour_last_known_day"):
        assert len(doc["hourly"][name]) == live.BACKTEST_HOURS
    assert len(doc["daily"]["random_forest"]) == live.BACKTEST_DAYS
    first = doc["hourly"]["random_forest"][0]
    assert first["p10"] <= 0 <= first["p90"] and first["mae"] > 0


def test_page_helpers_pick_the_next_hour_and_todays_minimum():
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        pytest.skip("node is required")
    doc = {
        "hourly": [
            {"time": "2026-12-08 21:00", "hours_ahead": 21, "random_forest": 1100.0},
            {"time": "2026-12-08 22:00", "hours_ahead": 22, "random_forest": 1050.0},
        ],
        "daily": [
            {"date": "2026-12-08", "days_ahead": 1, "random_forest": 850.0},
            {"date": "2026-12-09", "days_ahead": 2, "random_forest": 860.0},
        ],
    }
    backtest = {"hourly": {"random_forest": [{"mae": k} for k in range(1, 37)]}}

    # 01:30 UTC on 9 Dec is 20:30 EST on 8 Dec: the next hour is 21:00-22:00.
    def compared(errors):
        return {"hours": [{"error": e, "hours_ahead": 13 + i} for i, e in enumerate(errors)]}

    payload = {
        "now": "2026-12-09T01:30:00Z",
        "doc": doc,
        "backtest": backtest,
        "biasBacktest": {"hourly": {"random_forest": [{"bias": -20.0}] * 36}},
        "compareLow": compared([-100.0] * 11 + [5.0]),
        "compareHigh": compared([40.0] * 12),
        "compareMixed": compared([-30.0, 30.0] * 6),
        "fixBacktest": {
            "origins": 364,
            "bias_correction": {"hourly": [15.0] * 36, "daily": [4.0]},
            "hourly": {
                "random_forest": [{"mae": 40.0, "bias": -20.0, "p10": -90, "p90": 30}] * 36,
                "random_forest_corrected": [{"mae": 35.0, "bias": -2.0, "p10": -60, "p90": 50}]
                * 36,
            },
        },
    }
    out = subprocess.run(
        [node, str(REPO / "tests" / "node_forecast.js")],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=True,
    )
    result = json.loads(out.stdout)
    assert result["clock"] == {
        "nextStart": "2026-12-08 21:00",
        "nextEnd": "2026-12-08 22:00",
        "today": "2026-12-08",
        "tomorrow": "2026-12-09",
    }
    assert result["headline"]["next"]["random_forest"] == 1050.0
    assert result["headline"]["today"]["random_forest"] == 850.0
    assert result["headline"]["tomorrow"]["days_ahead"] == 2
    assert result["band"] == {"mae": 36}  # past the backtest's range: use the last one
    assert result["roundTrip"] == "2026-12-08 21:00"
    assert result["nice"] == "8 Dec 2026, 21:00"
    assert (
        result["url"] == "https://raw.githubusercontent.com/owner/repo/forecast-data/forecast.json"
    )
    assert result["localUrl"] is None
    # A consistent under-forecast is explained with the backtest bias at those horizons.
    assert "low in 11 of 12 hours" in result["biasLow"]
    assert "by 20 MW" in result["biasLow"]
    assert "larger than usual" in result["biasLow"]
    assert "above actual in 12 of 12 hours" in result["biasHigh"]
    assert result["biasMixed"] == ""
    # With a correction, the note says the shortfall is after adding it back.
    assert "already adds 15 MW" in result["biasCorrected"]
    assert result["bandCorrected"]["mae"] == 35.0
    assert result["matchedOld"]["mae"] == 40.0  # a forecast made before the correction
    assert result["matchedNew"]["mae"] == 35.0
    assert "correction for 24 hours ahead is +15.0 MW" in result["biasExample"]
    assert "1000 + 15.0 = 1015.0 MW" in result["biasExample"]
    assert result["biasExampleMissing"] == ""
    assert result["biasRows"][0] == {
        "ahead": 1,
        "added": 15.0,
        "maeBefore": 40.0,
        "maeAfter": 35.0,
        "biasBefore": -20.0,
        "biasAfter": -2.0,
    }


def test_origin_available_at_follows_the_morning_publication():
    # After 08:00 the previous day is published; before it, only the day before that.
    assert live.origin_available_at(pd.Timestamp("2026-12-07 12:00")) == pd.Timestamp(
        "2026-12-07 00:00"
    )
    assert live.origin_available_at(pd.Timestamp("2026-12-07 07:00")) == pd.Timestamp(
        "2026-12-06 00:00"
    )


def test_update_log_keeps_what_the_page_shows_until_the_next_run():
    doc = {
        "generated_at": "2026-12-08T02:41:00Z",
        "hourly": [
            {"time": f"2026-12-07 {h:02d}:00", "hours_ahead": h, "random_forest": 1000.0 + h}
            for h in range(20, 24)
        ],
    }
    old = {"entries": {"2026-12-01 05:00": {"forecast": 1.0}, "2026-12-07 22:00": {"x": 1}}}
    now = datetime(2026, 12, 8, 2, 41, tzinfo=UTC)  # 21:41 EST: next hours end 23:00, 24:00
    log = live.update_log(old, doc, now)
    assert set(log["entries"]) == {"2026-12-07 22:00", "2026-12-07 23:00"}
    assert log["entries"]["2026-12-07 23:00"]["forecast"] == 1023.0
    assert log["entries"]["2026-12-07 22:00"] == {"x": 1}  # earlier forecasts are kept


def test_last_published_hours_are_replayed_from_what_was_known_then(december_forecast):
    compared = december_forecast["last_published_hours"]
    hours = compared["hours"]
    assert [h["time"] for h in hours][0] == "2025-12-15 13:00"
    assert hours[-1]["time"] == "2025-12-16 00:00"
    assert len(hours) == 12 and compared["logged"] == 0
    # Hours of 15 Dec were forecast from data up to the end of 14 Dec.
    assert [h["hours_ahead"] for h in hours] == list(range(13, 25))
    assert all(h["source"] == "replayed" for h in hours)
    assert all(h["error"] == pytest.approx(h["forecast"] - h["actual"], abs=0.11) for h in hours)
    assert compared["mae"] == pytest.approx(np.mean([abs(h["error"]) for h in hours]), abs=0.06)


def test_logged_forecasts_take_precedence_over_replays(models):
    demand = pd.Series(
        1000.0, index=pd.date_range("2025-12-01 01:00", "2025-12-16 00:00", freq="h")
    )
    log = {"entries": {"2025-12-16 00:00": {"forecast": 990.0, "hours_ahead": 24}}}
    weather = pd.DataFrame({"Temperature_C": 0.0}, index=demand.index - pd.Timedelta(hours=1))
    solar = pd.Series(0.0, index=pd.date_range("2025-11-20", "2025-12-17", freq="h"))
    compared = live.compare_published(models, demand, weather, solar, log)
    last = compared["hours"][-1]
    assert (last["source"], last["forecast"], last["error"]) == ("logged", 990.0, -10.0)
    assert compared["logged"] == 1


def test_backtest_stats_include_mean_bias():
    stats = live._error_stats(np.array([-30.0, -10.0, 10.0, np.nan]))
    assert stats["bias"] == -10.0
    assert stats["median"] == -10.0
    shipped = json.loads((REPO / "docs/live/models/forward_backtest.json").read_text())
    assert all("bias" in row for row in shipped["hourly"]["random_forest"])


def test_every_model_input_has_an_english_label():
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    models = REPO / "docs/live/models"
    names = set(json.loads((models / "hourly_random_forest.json").read_text())["features"])
    names |= set(json.loads((models / "hourly_linear_regression.json").read_text())["features"])
    script = (
        "const f = require(process.argv[1]);"
        "const names = JSON.parse(process.argv[2]);"
        "process.stdout.write(JSON.stringify(names.map((n) => f.describe(n))));"
    )
    out = subprocess.run(
        [node, "-e", script, str(REPO / "docs/live/features.js"), json.dumps(sorted(names))],
        capture_output=True,
        text=True,
        check=True,
    )
    for entry in json.loads(out.stdout):
        assert entry["label"] != entry["name"], entry["name"]
        assert entry["unit"], entry["name"]
        assert len(entry["what"]) > 20 and len(entry["why"]) > 30, entry["name"]
        assert "average miss" in entry["impact"], entry["name"]


def test_feature_impacts_match_the_permutation_importance_results():
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = (
        "const f = require(process.argv[1]);"
        "process.stdout.write(JSON.stringify({features: f.FEATURES, baseline: f.BASELINE}));"
    )
    out = subprocess.run(
        [node, "-e", script, str(REPO / "docs/live/features.js")],
        capture_output=True,
        text=True,
        check=True,
    )
    shipped = json.loads(out.stdout)
    table = pd.read_csv(
        PROCESSED / "final_model_interpretability" / "permutation_importance.csv"
    ).query("Task == 'Hourly' and Type == 'Individual'")
    models = {"forest": "Random Forest", "linear": "Linear Regression"}
    for name, entry in shipped["features"].items():
        row = table[
            (table["Model"] == models[entry["impact"]["model"]]) & (table["Feature"] == name)
        ]
        assert len(row) == 1, name
        assert entry["impact"]["mw"] == pytest.approx(row["Importance_MW"].iloc[0], abs=0.01), name
        base = shipped["baseline"][entry["impact"]["model"]]
        assert base == pytest.approx(row["Baseline_MAE_MW"].iloc[0], abs=0.01), name


def test_apply_correction_adds_the_shift_for_each_distance_ahead():
    table = {"hourly": [1.0, 2.0, 3.0]}
    out = live.apply_correction([100.0, 100.0, 100.0, 100.0], table, "hourly")
    assert out.tolist() == [101.0, 102.0, 103.0, 103.0]  # past the table: reuse the last
    assert live.apply_correction([100.0], table, "hourly", first=2).tolist() == [102.0]
    assert live.apply_correction([100.0], None, "hourly").tolist() == [100.0]


def test_fit_bias_correction_adds_back_the_median_miss():
    errors = {
        "hourly": {"random_forest": np.array([[-10.0, 4.0], [-30.0, 2.0], [-20.0, np.nan]])},
        "daily": {"random_forest": [np.array([-1.0, -3.0]), np.array([2.0])]},
    }
    fit = live.fit_bias_correction(errors)
    assert fit["hourly"] == [20.0, -3.0]
    assert fit["daily"] == [2.0, -2.0]
    assert fit["fitted_on"] == "validation"


def test_corrected_forecast_adds_the_correction_and_keeps_the_raw_value(
    december_forecast, december_corrected
):
    for raw, fixed in zip(december_forecast["hourly"], december_corrected["hourly"], strict=True):
        assert fixed["random_forest_uncorrected"] == raw["random_forest"]
        assert fixed["random_forest"] == pytest.approx(
            raw["random_forest"] + fixed["hours_ahead"], abs=0.11
        )
    for raw, fixed in zip(december_forecast["daily"], december_corrected["daily"], strict=True):
        shift = CORRECTION["daily"][fixed["days_ahead"] - 1]
        assert fixed["random_forest"] == pytest.approx(raw["random_forest"] + shift, abs=0.11)
    # Replayed hours are corrected the same way as the live forecast.
    raw_hours = december_forecast["last_published_hours"]["hours"]
    fixed_hours = december_corrected["last_published_hours"]["hours"]
    for raw, fixed in zip(raw_hours, fixed_hours, strict=True):
        assert fixed["forecast"] == pytest.approx(raw["forecast"] + fixed["hours_ahead"], abs=0.11)
    assert "fitted on 2024" in december_corrected["model"]["bias_correction"]
    assert december_forecast["model"]["bias_correction"] == "none"


def test_committed_bias_correction_improves_the_2025_backtest():
    doc = json.loads((REPO / "docs" / "live" / "models" / "forward_backtest.json").read_text())
    fix = doc["bias_correction"]
    assert fix["fitted_on"] == "validation"
    assert len(fix["hourly"]) == live.BACKTEST_HOURS and len(fix["daily"]) == live.BACKTEST_DAYS
    raw, fixed = doc["hourly"]["random_forest"], doc["hourly"]["random_forest_corrected"]
    # The page claims the correction lowers the average miss and removes most of the lean.
    assert np.mean([r["mae"] for r in fixed]) < np.mean([r["mae"] for r in raw])
    assert abs(np.mean([r["bias"] for r in fixed])) < abs(np.mean([r["bias"] for r in raw])) / 2
    assert live.load_correction() == fix
