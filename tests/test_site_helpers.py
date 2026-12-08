"""Tests for the shared page helpers in docs/site.js (run through Node)."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def run_site(payload):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is required")
    out = subprocess.run(
        [node, str(REPO / "tests" / "node_site.js")],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(out.stdout)


PAYLOAD = {
    "texts": [
        "MAE (MW)",
        "R² and NMAE, then sMAPE vs MAPE.",
        "MAE_MW and DMAE are not abbreviations here.",
        "No abbreviations.",
    ],
    "timestamps": ["2025-01-01 01:00:00", "2026-01-01 00:00:00", "2025-12-31", "not a date"],
    "utc": "2026-12-08T00:48:02Z",
    "range": [843, 1356, 5],
}


def test_abbreviations_are_split_with_their_definitions():
    result = run_site(PAYLOAD)
    first, second, third, fourth = result["split"]
    assert first[0]["abbr"] == "MAE" and "Mean absolute error" in first[0]["title"]
    assert first[1] == " (MW)"
    assert [p["abbr"] for p in second if isinstance(p, dict)] == ["R²", "NMAE", "sMAPE", "MAPE"]
    assert third == ["MAE_MW and DMAE are not abbreviations here."]
    assert fourth == ["No abbreviations."]


def test_every_requested_metric_has_a_tooltip():
    keys = run_site(PAYLOAD)["keys"]
    assert {"MAE", "MAPE", "RMSE", "R²", "NMAE"} <= set(keys)


def test_timestamps_are_formatted_for_readers():
    result = run_site(PAYLOAD)
    assert result["timestamps"] == [
        "1 Jan 2025, 01:00",
        "1 Jan 2026, 00:00",
        "31 Dec 2025",
        "not a date",
    ]
    assert result["values"][1] - result["values"][0] == (365 * 24 - 1) * 3600 * 1000
    assert result["values"][3] is None  # NaN serialises as null
    assert result["utc"] == "8 Dec 2026, 00:48 UTC"


def test_nice_ticks_cover_the_range_with_round_steps():
    ticks = run_site(PAYLOAD)["ticks"]
    assert ticks["lo"] <= 843 and ticks["hi"] >= 1356
    assert ticks["ticks"][0] == ticks["lo"] and ticks["ticks"][-1] == ticks["hi"]
    assert ticks["step"] == 200
