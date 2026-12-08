"""Export the frozen hourly forecasting models for in-browser inference.

Trains the hourly models exactly as ``coding/39_final_model_evaluation.py``
does (same features, same frozen hyper-parameters, same train split) and
writes them in formats a static web page can read without Python:

* ``hourly_linear_regression.json``  exact coefficients (lossless).
* ``hourly_random_forest.bin`` / ``.json``  a compact random forest.

The frozen forest (300 unbounded trees) has about 12.7 million nodes, which
is far too large to ship to a browser. The browser edition therefore uses a
smaller forest chosen on the 2024 validation year only (see
``BROWSER_FOREST``); the 2025 test year is used for reporting, never for the
choice.

Usage::

    python3 scripts/export_hourly_model.py [--out docs/live/models]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

REPO_ROOT = Path(__file__).resolve().parents[1]
PROCESSED = REPO_ROOT / "coding" / "data" / "processed"
SUFFIX = "_population_holidays_solar_hc_wind.csv"
TARGET = "Target_Next_Hour"

# Smallest forest, among those swept, whose 2024 validation MAE is within
# 0.5 MW of the frozen 300-tree forest (sweep recorded in the docs).
BROWSER_FOREST = {"n_estimators": 50, "max_depth": 14}

LEAF = -1  # marker stored in the feature array for leaf nodes


def load_split(name: str) -> pd.DataFrame:
    """Load one of the frozen hourly splits (``train``/``validation``/``test``)."""
    return pd.read_csv(PROCESSED / f"hourly_{name}{SUFFIX}", low_memory=False)


def frozen_features(kind: str) -> tuple[list[str], pd.Series]:
    """Return the frozen hourly feature list and config row.

    ``kind`` is ``"rf"`` or ``"lr"``.
    """
    path = {
        "rf": PROCESSED / "rf_final_feature_selection" / "rf_final_best_feature_configurations.csv",
        "lr": PROCESSED / "lr_feature_selection" / "lr_best_feature_configurations.csv",
    }[kind]
    row = pd.read_csv(path).query("Task == 'Hourly'").iloc[0]
    return json.loads(row["Features"]), row


def train_linear(train: pd.DataFrame) -> tuple[LinearRegression, list[str]]:
    """Fit the frozen hourly linear regression."""
    features, _ = frozen_features("lr")
    model = LinearRegression(fit_intercept=True).fit(train[features], train[TARGET])
    return model, features


def train_forest(
    train: pd.DataFrame,
    n_estimators: int | None = None,
    max_depth: int | None = BROWSER_FOREST["max_depth"],
) -> tuple[RandomForestRegressor, list[str]]:
    """Fit the frozen hourly forest, optionally with a smaller size.

    Pass ``n_estimators=300, max_depth=None`` to reproduce the frozen forest.
    """
    features, row = frozen_features("rf")
    model = RandomForestRegressor(
        n_estimators=n_estimators or BROWSER_FOREST["n_estimators"],
        max_depth=max_depth,
        min_samples_leaf=int(row["min_samples_leaf"]),
        min_samples_split=int(row["min_samples_split"]),
        max_features=int(row["max_features"]),
        random_state=42,
        n_jobs=-1,
    ).fit(train[features], train[TARGET])
    return model, features


def pack_forest(model: RandomForestRegressor) -> tuple[bytes, dict]:
    """Serialise a fitted forest into one binary blob plus JSON metadata.

    Node arrays are concatenated across trees; child indices are global.
    Section order (largest alignment first, so every section is aligned):
    threshold f64, left i32, right i32, value f32, feature i8.
    """
    feature, threshold, left, right, value, roots = [], [], [], [], [], []
    offset = 0
    for estimator in model.estimators_:
        tree = estimator.tree_
        n = tree.node_count
        roots.append(offset)
        is_leaf = tree.children_left == -1
        feature.append(np.where(is_leaf, LEAF, tree.feature).astype(np.int8))
        threshold.append(np.where(is_leaf, 0.0, tree.threshold).astype(np.float64))
        left.append(np.where(is_leaf, -1, tree.children_left + offset).astype(np.int32))
        right.append(np.where(is_leaf, -1, tree.children_right + offset).astype(np.int32))
        value.append(tree.value[:, 0, 0].astype(np.float32))
        offset += n
    blob = b"".join(
        np.concatenate(part).tobytes() for part in (threshold, left, right, value, feature)
    )
    meta = {
        "format": "forest-v1",
        "n_trees": len(roots),
        "n_nodes": offset,
        "roots": roots,
        "bytes": len(blob),
    }
    return blob, meta


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean absolute error in MW."""
    return float(np.mean(np.abs(np.asarray(y_pred) - np.asarray(y_true))))


def export(out: Path) -> dict:
    """Train, export and return a summary of what was written."""
    out.mkdir(parents=True, exist_ok=True)
    train, validation, test = (load_split(s) for s in ("train", "validation", "test"))

    linear, lr_features = train_linear(train)
    forest, rf_features = train_forest(train)
    blob, forest_meta = pack_forest(forest)

    lr_doc = {
        "format": "linear-v1",
        "features": lr_features,
        "coefficients": [float(c) for c in linear.coef_],
        "intercept": float(linear.intercept_),
        "test_mae_mw": mae(test[TARGET], linear.predict(test[lr_features])),
    }
    rf_doc = {
        **forest_meta,
        "features": rf_features,
        "params": {**BROWSER_FOREST, "max_features": forest.max_features},
        "validation_mae_mw": mae(validation[TARGET], forest.predict(validation[rf_features])),
        "test_mae_mw": mae(test[TARGET], forest.predict(test[rf_features])),
    }

    columns = sorted(set(rf_features) | set(lr_features) | {"DateTime_EST", TARGET})
    sample = test[test["DateTime_EST"].str.startswith("2025-01-15")][columns]
    (out / "sample_inputs.json").write_text(
        json.dumps(sample.to_dict(orient="records"), indent=1) + "\n"
    )
    (out / "hourly_linear_regression.json").write_text(json.dumps(lr_doc, indent=2) + "\n")
    (out / "hourly_random_forest.bin").write_bytes(blob)
    (out / "hourly_random_forest.json").write_text(json.dumps(rf_doc, indent=2) + "\n")
    return {"linear": lr_doc, "forest": rf_doc}


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "docs" / "live" / "models")
    summary = export(parser.parse_args().out)
    for name, doc in summary.items():
        print(f"{name}: test MAE {doc['test_mae_mw']:.3f} MW")
    print(f"forest: {summary['forest']['n_nodes']:,} nodes, {summary['forest']['bytes']:,} bytes")


if __name__ == "__main__":
    main()
