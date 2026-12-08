"""Parity tests: browser JavaScript must reproduce scikit-learn predictions."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "export_hourly_model", REPO / "scripts" / "export_hourly_model.py"
)
exporter = importlib.util.module_from_spec(spec)
sys.modules["export_hourly_model"] = exporter
spec.loader.exec_module(exporter)

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="node is required for parity tests")


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    """Export once, then run the JS predictor over the entire 2025 test year."""
    out = tmp_path_factory.mktemp("models")
    summary = exporter.export(out)
    test = exporter.load_split("test")
    columns = sorted(
        set(summary["forest"]["features"] + summary["linear"]["features"]) | {"DateTime_EST"}
    )
    rows = test[columns].to_dict(orient="records")
    result = subprocess.run(
        [NODE, str(REPO / "tests" / "node_predict.js"), str(out)],
        input=json.dumps(rows),
        capture_output=True,
        text=True,
        check=True,
    )
    return summary, test, json.loads(result.stdout), out


def test_forest_matches_sklearn(exported):
    summary, test, js, out = exported
    model, features = exporter.train_forest(exporter.load_split("train"))
    expected = model.predict(test[features])
    # Leaf values are stored as float32, so allow float32 rounding only.
    assert np.max(np.abs(np.array(js["forest"]) - expected)) < 1e-3


def test_linear_matches_sklearn(exported):
    summary, test, js, out = exported
    model, features = exporter.train_linear(exporter.load_split("train"))
    expected = model.predict(test[features])
    assert np.max(np.abs(np.array(js["linear"]) - expected)) < 1e-6


def test_js_error_matches_reported_error(exported):
    summary, test, js, out = exported
    forest_mae = exporter.mae(test[exporter.TARGET], js["forest"])
    assert forest_mae == pytest.approx(summary["forest"]["test_mae_mw"], abs=1e-3)


def test_calendar_features_match_training_data(exported):
    summary, test, js, out = exported
    got = pd.DataFrame(js["calendar"])
    for column in ("Target_Hour", "DayOfWeek", "Month", "IsWeekend"):
        assert (got[column].to_numpy() == test[column].to_numpy()).all(), column


def test_frozen_models_reproduce_reported_results():
    """The exporter's training path must match the published evaluation table."""
    results = pd.read_csv(
        exporter.PROCESSED / "final_model_evaluation" / "final_model_evaluation_results.csv"
    ).query("Task == 'Hourly' and Period == 'Test_2025'")
    train, test = exporter.load_split("train"), exporter.load_split("test")
    linear, lr_features = exporter.train_linear(train)
    forest, rf_features = exporter.train_forest(train, n_estimators=300, max_depth=None)
    expected = results.set_index("Model")["MAE_MW"]
    assert exporter.mae(test[exporter.TARGET], linear.predict(test[lr_features])) == pytest.approx(
        expected["Linear Regression"], abs=1e-6
    )
    assert exporter.mae(test[exporter.TARGET], forest.predict(test[rf_features])) == pytest.approx(
        expected["Random Forest"], abs=1e-6
    )


def test_browser_forest_stays_within_size_and_accuracy_budget(exported):
    summary, test, js, out = exported
    assert summary["forest"]["bytes"] < 20_000_000
    assert summary["forest"]["test_mae_mw"] < 15.0
