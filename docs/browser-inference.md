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

Inputs may also be edited by hand; predictions update as you type. Each input has an English
label and unit (for example "Demand at this time yesterday (MW)" for `Demand_t_minus_24`).
The ⓘ next to each label opens an explanation on mouse hover, keyboard focus or tap. It
closes when the reader taps elsewhere or presses Escape. Native `title` tooltips are not used,
because they never appear on touch screens and are slow on desktop. The explanation has three
parts:

- **What it is**, for example "Demand 24 hours before the latest hour."
- **Why it matters**: why it moves electricity demand.
- **How much it counts**: permutation importance on 2025. If the model is fed random values
  for this input, its average miss grows by this much, from 13.5 MW (random forest) or
  20.1 MW (linear model). Figures come from
  `coding/data/processed/final_model_interpretability/permutation_importance.csv`. They were
  measured on the frozen 300-tree forest, not the 50-tree browser edition. The linear model's
  figures are used for its own inputs (holiday, heating and cooling degree-hours). A test checks
  that the shipped numbers match the CSV.

The hint ends with the model's own name for the input.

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
- `docs/live/features.js`: `OttawaFeatures.describe(name)` returns `{label, unit, what, why,
  impact, help}` for each hourly model input (UMD). A test checks that every input of both
  models has one. `app.js` builds the ⓘ button (`aria-expanded`, `aria-describedby`) and its
  `role="tooltip"` hint.
- `docs/live/app.js`, `index.html`: the "Live forecast" page. It leads with the hourly forward
  forecast ([live-forecast.md](live-forecast.md)), then the 7-day comparison, then the demo.
  Each demo option names the hour being forecast (for example "15 Jan 2025, 00:00 → forecast for
  00:00–01:00 EST"). Shared tooltips and date formatting come from `docs/site.js`
  ([site-frontend.md](site-frontend.md)).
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

`tests/test_daily_forecast_check.py` additionally checks that the daily job's feature builder
reproduces the frozen 2025 test features exactly from the raw IESO, ECCC and NASA files, plus the
parsers, solar relabelling, scoring, history retention and the chart helpers (via Node).

The lint hooks cover only the new code. The research scripts under `coding/` are experiment
records and are left untouched. CI (`.github/workflows/ci.yml`) runs the same hooks.

## Deployment

`.github/workflows/pages.yml` trains and exports the models during the build, so the 14 MB
`.bin` is generated on every deploy and never committed (it is in `.gitignore`).

## Daily forecast check (last 7 days on the page)

`.github/workflows/daily-forecast-check.yml` runs every day at 15:23 UTC (10:23 EST, after IESO's once-daily refresh at about 08:00) and on demand
(`Run workflow`, optionally with a `date`). `scripts/daily_forecast_check.py` does the work.

**What it compares.** For every hour of the previous EST day it rebuilds the model inputs as they
stood one hour earlier, predicts the next hour, and sets the prediction beside the demand IESO
reported. Three predictors are scored: the browser random forest, the linear regression and
persistence. The result is mean absolute error per day and the hourly series.

**Why a daily job can stand in for a live one.** Every input is lagged (demand at hour t and
earlier, solar at least one hour old), so recomputing a day afterwards gives the predictions an
hourly job would have made at the time. The only differences are later data revisions. The models
are the frozen 2020-2023 fits and are not retrained on new data.

**Sources (all public, no keys)**

| Input | Source | Notes |
|---|---|---|
| Ottawa demand | IESO Hourly Zonal Demand, `PUB_DemandZonal` | usually current to the previous day |
| Temperature | ECCC hourly observations, Ottawa Intl A (6106001) | gaps up to 6 h are interpolated, as in training |
| Solar radiation | Open-Meteo `shortwave_radiation` | **a substitute**, see below |

**Solar substitute.** Training used NASA POWER, but its hourly data ends about three months before
today (last valid hour checked: 2026-08-31), so it cannot supply yesterday's radiation. Open-Meteo is
relabelled to the NASA convention (EST hour-start; GMT hour-end minus 6 h). Against NASA over 2025 the
correlation is 0.96 and the mean absolute difference 36 Wh/m2 (mean 148). Replacing the solar inputs
with Open-Meteo on the full 2025 test year changes the forest's MAE from 13.87 to 14.25 MW and leaves
the linear model unchanged (20.11 to 20.11 MW). Expect the live forest figures to run a little above
the headline test MAE for this reason, and because a week in winter is a small sample.

**Storage and publishing.** History (7 days, newest replacing oldest) lives in `history.json` on
the `forecast-data` branch, which is force-pushed as a single commit each run so it never grows. The
workflow then dispatches `pages.yml`, which downloads that file into `docs/live/data/` at build time
(the folder is git-ignored) and deploys. The page (`docs/live/history.js`) draws the chart and the
table from it.

**Behaviour to know**

- The first run backfills the last 7 days. Later runs add only missing days; re-running a day
  replaces it.
- If IESO has not yet published yesterday, the job logs a warning, records nothing for that day and
  tries again next run. The page shows the date range it actually has.
- Scheduled workflows run only from the default branch and GitHub disables them after 60 days
  without repository activity.
- Open-Meteo serves at most 92 past days, which bounds `--date`.

## Limits: what "real time" would need on GitHub Pages and Actions alone

The hourly forward forecast that now exists is described in [live-forecast.md](live-forecast.md).
The notes below remain the constraints it works within.

Hosting the model and page: **fully feasible** (this is what is built).

Feeding it live data: **feasible with caveats.** The daily check above fetches IESO, ECCC and
Open-Meteo from a scheduled Action and has been run against the real sources. The points below
remain true for anything faster than daily.

1. **Solar needed a substitute.** The forest uses solar radiation 1, 24 and 168 hours ago. NASA
   POWER lags by about three months, so the daily check uses Open-Meteo, validated on 2025
   (see above). Zeroing solar entirely would cost about 5 MW, so it matters.
2. **Demand and temperature** need an hourly feed (IESO, ECCC). A scheduled Action can fetch
   and publish them as JSON, which avoids browser CORS limits. Not yet verified.
3. **Scheduled workflows are best-effort.** GitHub may delay or skip cron runs under load, and
   disables schedules on repositories with 60 days of no activity. Expect hourly freshness,
   not minute-level.
4. **Redeploying the site hourly is wasteful** (the model is 14 MB). Publish the data feed to a
   separate branch or location so the model files are not rebuilt each hour.
5. **Hourly model, hourly cadence.** The target is the next hour, so predictions only change
   when a new hour of data arrives.
