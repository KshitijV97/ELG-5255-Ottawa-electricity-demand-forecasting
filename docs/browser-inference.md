# Running the hourly model in the browser

Technical and functional documentation for `docs/live/`, `scripts/export_hourly_model.py`
and `tests/`.

## What it does (functional)

The page at `docs/live/index.html` predicts Ottawa electricity demand for the **next hour**
entirely in the visitor's browser. The visitor picks an hour from a sample day (15 January
2025); the page fills in the model inputs, runs two models and shows them beside the actual
value:

| Model | Test-2025 MAE | Notes |
|---|---|---|
| Random forest, browser edition (50 trees, depth 14) | 13.87 MW | 13.8 MB, about 4.5 MB gzipped |
| Linear regression (frozen) | 20.10 MW | exact, under 1 KB |
| Random forest, frozen (300 trees, unbounded) | 13.47 MW | not shippable, see below |

The browser edition is **not** the model behind the dashboard's 13.47 MW. It is a smaller
forest that costs about 0.4 MW of accuracy so that it fits in a web page.

Inputs may also be edited by hand; predictions update as you type.

## Why a smaller forest

The frozen hourly forest (`n_estimators=300`, `max_depth=None`) has 12.7 million nodes, about
150 MB serialised. The size was chosen using **2024 validation MAE only**, never the 2025 test
year. Rule: the smallest swept forest within 0.5 MW of the frozen forest on validation (14.338 MW).

| Trees | Max depth | Nodes | Validation MAE (MW) |
|---|---|---|---|
| 300 | none (frozen) | 12,695,814 | 14.338 |
| 100 | 10 | 185,646 | 16.657 |
| 100 | 12 | 564,506 | 15.277 |
| 100 | 14 | 1,308,196 | 14.673 |
| 50 | 12 | 282,894 | 15.382 |
| **50** | **14** | **655,168** | **14.718** |
| 30 | 14 | 392,192 | 14.885 |
| 30 | 16 | 680,614 | 14.758 |
| 50 | 16 | 1,132,704 | 14.614 |

Chosen: 50 trees, depth 14. Change `BROWSER_FOREST` in the exporter to trade size for accuracy.

## Components (technical)

- `scripts/export_hourly_model.py` retrains the hourly models with the frozen features and
  hyper-parameters from `coding/data/processed/*/..._best_feature_configurations.csv` and the
  frozen train split, then writes to `docs/live/models/`:
  - `hourly_linear_regression.json`: features, coefficients, intercept (lossless doubles).
  - `hourly_random_forest.bin` + `.json`: flattened trees. Sections in order: threshold f64,
    left i32, right i32, leaf value f32, feature i8 (-1 marks a leaf). Child indices are global.
  - `sample_inputs.json`: the 24 hours of 15 January 2025 used by the demo.
- `docs/live/model.js`: dependency-free predictor. Loads both formats and exposes
  `calendarFeatures(year, month, day, hour)`. Runs in browsers and in Node (UMD).
- `docs/live/app.js`, `index.html`: demo page.
- `tests/`: parity tests (below).

### Matching scikit-learn exactly

scikit-learn casts inputs to float32 and compares them with float64 thresholds. `model.js`
does the same with `Math.fround`, and thresholds are stored as float64. Leaf values are stored
as float32, so predictions can differ from scikit-learn by float32 rounding (under 0.001 MW).

### Calendar inputs

`Target_Hour` is the IESO hour-ending number (1-24) of the hour being forecast. `DayOfWeek` is
Monday=0 to Sunday=6 and `Month` is 1-12, both taken from the start of the target hour.
Times are Ottawa standard time (EST, no daylight saving), as in the IESO data.

## Required inputs

Random forest: `Demand_t`, `Demand_t_minus_1`, `Demand_t_minus_24`, `Demand_t_minus_168`,
`Temperature_C`, `Target_Hour`, `DayOfWeek`, `Month`, `IsWeekend`, `Solar_Radiation_t_minus_1`,
`Solar_Radiation_t_minus_24`, `Solar_Radiation_t_minus_168`.
The linear model also uses `IsHoliday`, `HDH`, `CDH` and drops `Temperature_C`.

## Tests, lint, hooks

```bash
pip install -r requirements-dev.txt
pre-commit install            # once
pre-commit run --all-files    # ruff, formatting, JSON checks, node --check, pytest
python3 -m pytest tests -q    # parity tests only (needs Node 18+)
```

`tests/test_hourly_export.py` exports the models, runs `model.js` in Node over all 8,746 test
hours and asserts that:

- forest predictions match scikit-learn within 0.001 MW, linear within 1e-6 MW;
- calendar features match the training data for every test hour;
- the exporter's training path reproduces the published frozen results (13.468 MW forest,
  linear MAE from `final_model_evaluation_results.csv`);
- the browser forest stays under 20 MB and under 15 MW MAE.

The lint hooks cover only the new code. The research scripts under `coding/` are experiment
records and are left untouched. CI (`.github/workflows/ci.yml`) runs the same hooks.

## Deployment

`.github/workflows/pages.yml` trains and exports the models during the build, so the 14 MB
`.bin` is generated on every deploy and never committed (it is in `.gitignore`).

## Limits: what "real time" would need on GitHub Pages and Actions alone

Hosting the model and page: **fully feasible** (this is what is built).

Feeding it live data: **possible only with caveats.** None of the endpoints below have been
tested yet.

1. **Solar inputs are the blocker.** The forest uses solar radiation 1, 24 and 168 hours ago.
   Training used NASA POWER, which publishes with a delay of days. A live version needs a
   different source for the last hour, which shifts the input distribution, so the model would
   need re-validation against that source.
2. **Demand and temperature** need an hourly feed (IESO, ECCC). A scheduled Action can fetch
   and publish them as JSON, which avoids browser CORS limits. Not yet verified.
3. **Scheduled workflows are best-effort.** GitHub may delay or skip cron runs under load, and
   disables schedules on repositories with 60 days of no activity. Expect hourly freshness,
   not minute-level.
4. **Redeploying the site hourly is wasteful** (the model is 14 MB). Publish the data feed to a
   separate branch or location so the model files are not rebuilt each hour.
5. **Hourly model, hourly cadence.** The target is the next hour, so predictions only change
   when a new hour of data arrives.
