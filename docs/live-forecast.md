# Live forecast: next hour and next-day minimum

Technical and functional documentation for `scripts/live_forecast.py`,
`.github/workflows/live-forecast.yml`, `docs/live/forecast.js` and
`docs/live/models/forward_backtest.json`.

## What the reader sees (functional)

The top of the [live page](https://kshitijv97.github.io/ELG-5255-Ottawa-electricity-demand-forecasting/live/)
shows, refreshed every hour:

- **Next hour**: forecast demand for the hour after the one in progress (for example
  21:00–22:00 EST when it is 20:30), computed in the reader's browser from their clock.
- **Today's minimum** and **tomorrow's minimum**: the lowest single hourly demand of each
  EST day.
- A chart of the last 3 days of published demand and the forecast to the end of tomorrow,
  with a shaded band covering 80% of the 2025 backtest misses at each distance ahead.
- Under each figure, the range and average miss measured in the 2025 backtest at that distance
  ahead.

## Last 12 published hours: forecast vs actual

Real Ottawa demand for the most recent hours is not public until the next morning, so the page
compares the **12 most recent hours IESO has published** with what it forecast for them:

- **Logged**: each hourly run records the "next hour" figure the page shows until the next run
  (the two hours after the one in progress) in `forecast_log.json` on the `forecast-data`
  branch, kept for 4 days. Once IESO publishes those hours, the logged figure is scored.
- **Replayed**: hours the log does not cover yet are recomputed from the data that had been
  published by the start of that hour (`origin_available_at`: before 08:00 EST the newest full
  day is two days back, afterwards one). Replays use today's weather record, which can be
  better than the forecast available then.

Each row gives forecast, actual, miss (forecast minus actual), hours after the latest data,
and source; the summary gives the average miss. The comparison also appears at the top of
the home page together with the next-hour and minimum cards (hidden until a forecast exists).

## Why the forecast starts before "now"

IESO publishes Ottawa-zone demand (`PUB_DemandZonal`) **once a day, at about 07:30 EST**, up
to the end of the previous day. No public source gives the Ottawa zone in real time; IESO's
hourly reports cover Ontario as a whole only. So the newest known reading is 8 to 32 hours
old when the job runs.

The frozen models forecast one step ahead (an hour, or a day). To reach the next hour they
are **stepped forward**: each forecast becomes the next step's "latest demand", and the lag
inputs (1, 24 and 168 hours back) read forecasts once they pass the latest reading. Inputs
that do not depend on demand come from:

| Input | Hours already past | Hours not yet past |
|---|---|---|
| Temperature, wind | ECCC Ottawa Intl A observations (gaps up to 6 h interpolated) | Open-Meteo forecast |
| Solar radiation | Open-Meteo (training used NASA POWER, which lags 3 months) | Open-Meteo forecast |
| Calendar, holidays | computed | computed |
| Population (daily model) | annual StatCan value | 2025 value reused; no later figure is in the data |

The daily model is stepped the same way: the forecast minimum for day D becomes "today's
minimum" when forecasting D + 1. Today's minimum is still a forecast even after its hour has
passed, because that reading is not published until tomorrow morning.

## How accurate it is (backtest)

`python3 scripts/live_forecast.py --backtest docs/live/models/forward_backtest.json` replays
the procedure from every midnight of 2025 (364 starting points) out to 72 hours ahead, which
covers the oldest data the live job sees plus the end of tomorrow. Mean absolute error (MW),
browser random forest:

| Hours ahead | 1 | 2 | 3 | 6 | 12 | 18 | 24 | 36 | 48 | 72 |
|---|---|---|---|---|---|---|---|---|---|---|
| Random forest | 10.0 | 13.8 | 15.9 | 32.7 | 50.9 | 43.2 | 36.3 | 52.3 | 41.1 | 42.4 |
| Linear regression | 16.7 | 34.3 | 52.2 | 47.6 | 94.5 | 119.7 | 53.2 | 103.4 | 72.6 | 75.7 |
| Same hour, latest known day | 43.5 | 42.1 | 41.7 | 57.9 | 73.1 | 66.5 | 45.4 | 99.9 | 63.0 | 70.8 |

Daily minimum, random forest: 28.7 MW one day ahead, 30.5 MW two days, 31.2 MW three days
(linear regression 33.7, 39.2, 40.0).

Error peaks around midday and evening (12 and 36 hours after midnight), when demand changes
fastest. The forest beats the "same hour, latest known day" reference at every distance.
The 1-hour figure (10.0 MW) is lower than the 13.9 MW test MAE because midnight hours are
easier than the average hour.

**Limits.** The backtest uses observed weather, so live forecasts carry extra weather-forecast
error and the figures are a lower bound. The 80% band is a spread of past misses, not a
calibrated prediction interval. The models are the frozen 2020–2023 fits, not retrained.

## Components (technical)

`scripts/live_forecast.py`

- `step_hourly(model, features, actual, origins, exog, steps)`: steps any number of origins
  forward at once; column *k* is *k* + 1 hours ahead. Never reads demand after an origin
  (tested).
- `step_daily(model, features, baseload, rows, last)`: the same for daily minimums.
- `blend_weather`, `daily_inputs`: observed-then-forecast weather, and daily inputs
  aggregated exactly as `coding/11_*`, `26_*` and `31_*` do (hours 00–23 of the feature date;
  calendar, holiday and population of the target date).
- `make_forecast(...)`: builds the output document from fetched inputs; `fetch_live(today)`
  downloads them; `backtest(models)` writes the accuracy file.
- Shares `exogenous_features` and `demand_series` with `scripts/daily_forecast_check.py`, so
  the live inputs and the daily check are built by the same code, which a test checks
  against the frozen training data.

Output `forecast.json`: `generated_at` (UTC), `latest_demand_hour` and `latest_full_day`
(EST), `hourly[]` (`time` hour-ending EST, `hours_ahead`, `random_forest`,
`linear_regression`, `same_hour_last_known_day`, `temperature_c`, `weather`:
observed/forecast), `daily[]` (`date`, `days_ahead`, `random_forest`, `linear_regression`,
`hourly_path_min`), `recent_actual[]`, `last_published_hours` (`hours[]` with `time`,
`actual`, `forecast`, `error`, `hours_ahead`, `source`; `mae`; `logged`), `model`, `sources`.

`forecast_log.json`: `entries` keyed by hour-ending EST time, each with `forecast`,
`hours_ahead` and `issued_at`. Written with `--log`.

`docs/live/forecast.js` loads `forecast.json` from
`raw.githubusercontent.com/<owner>/<repo>/forecast-data/forecast.json` when served from
GitHub Pages (falling back to the copy deployed with the site) and
`models/forward_backtest.json`. Its pure helpers (`clock`, `headline`, `band`, date
conversion, `dataBranchUrl`) are tested in Node.

## Scheduling and storage (infrastructure as code)

`.github/workflows/live-forecast.yml` runs at minute 41 of every hour and on demand. It trains
the models from the committed data (about a minute), fetches the inputs, and force-pushes
`forecast.json` to the `forecast-data` branch as a single commit, beside the daily check's
`history.json`. Both workflows share a concurrency group and keep each other's file. The page
reads the branch directly, so the site is not rebuilt hourly. Free on public repositories;
no servers, keys or paid services.

Things to know: GitHub may delay scheduled runs at busy times and disables schedules after 60
days without repository activity. If a source is down, the run fails and the previous
forecast stays up; the page shows when it was generated.

## Tests

`tests/test_live_forecast.py`: stepping feeds forecasts back and never reads the future;
parsers and weather blending; an offline end-to-end run on 16 Dec 2025 whose first hour and
next-day minimum match the frozen models exactly on the training inputs; the committed
backtest's shape; publication timing (`origin_available_at`), the forecast log, replayed and
logged comparisons; the page helpers via `tests/node_forecast.js`.
