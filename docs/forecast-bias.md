# Why the live forecast leans low, and why it is not corrected

Decision record for the [live forecast](https://kshitijv97.github.io/ELG-5255-Ottawa-electricity-demand-forecasting/live/).
Technical background: [live-forecast.md](live-forecast.md).

## What was observed

On the live page, actual demand was above the forecast in almost every recent hour. The 2025
backtest shows it is a steady pattern, not bad luck. Mean of (forecast − actual), random
forest, from every midnight of 2025:

| Hours ahead | 1 | 2 | 3 | 6 | 12 | 24 | 48 | 72 |
|---|---|---|---|---|---|---|---|---|
| Mean bias (MW) | +3.7 | +4.1 | +3.4 | −13.5 | −24.9 | −21.2 | −25.6 | −27.2 |

Averaged over 1–72 hours the forecast is 20.7 MW too low. These figures are the `bias` field of
`docs/live/models/forward_backtest.json`.

## Why it happens

1. **Main cause: the forecast is built one hour at a time.** IESO publishes Ottawa demand once a
   day, so the live job starts from the latest published hour and steps forward. Each forecast
   hour is fed back in as the next hour's "latest demand" and lags. The model was trained to
   predict one hour ahead from *real* readings, and a random forest averages similar past hours.
   That pulls each step slightly towards typical demand, and over many steps the pull adds up.
   When demand is above typical, as on cold days, the forecast drifts low. Evidence: one hour
   ahead, where all inputs are real, the forest has almost no lean (+3.7 MW, slightly high). The
   lean appears only once forecasts are fed back (−13.5 MW at 6 hours).
2. **Minor cause: demand has grown since training.** The models were trained on 2020–2023. The
   mean daily minimum rose from 770 MW in 2020 to 827 MW in 2025. The hard limit of a random
   forest (it cannot forecast above the largest value it was trained on) almost never applies:
   only 0.01% of 2025 hours were above the 2020–2023 maximum of 1,766 MW. The daily-minimum
   model leans 7 MW low one day ahead, where its inputs are real, which suggests this effect is
   small.

An earlier version of the page named demand growth as an equal cause. The evidence above shows
that stepping forward is the main one, and the page wording was corrected.

## What was tried and removed

For a short time the live job added a **bias correction**: for each distance ahead (1–72 hours),
minus the forest's median miss on 2024 was added to every forecast. Out of sample, on 2025, it
lowered the mean absolute error over 1–72 hours from 41.0 to 37.3 MW, and the mean bias from
−20.7 to −3.6 MW.

**Decision: removed.** It treats the symptom rather than the cause. It added a second layer that
readers had to understand before they could trust the numbers. It is a fixed shift learned from
one year. The live page now shows the model's own output, with its likely range and accuracy
measured on the same uncorrected forecasts, and says plainly that the forecast tends to run low
beyond a few hours ahead.

## What would remove the lean (not implemented)

These change the model itself. None has been prototyped. Each would need its own backtest
before replacing the current live model.

1. **Forecast each distance ahead directly (main fix).** Train a model to predict demand *k* hours
   ahead from what is known at the start (real readings only), either one model with "hours
   ahead" as an input or one model per distance. Nothing is fed back, so nothing compounds. Cost:
   a larger training set (each hour appears once per distance ahead) and a model too large for the
   in-browser demo. The live job runs in GitHub Actions, so that is acceptable there. Changes:
   replace `step_hourly` in `scripts/live_forecast.py`, the backtest and model training.
2. **Retrain on recent years, and refresh regularly.** Train the live model on 2020–2024, keep 2025
   for testing, and retrain yearly in the existing scheduled workflow. Addresses the growth part.
3. **Predict the change, not the level (optional).** Predict demand *k* hours ahead minus the latest
   reading, then add the reading back, so the level always comes from real data.

When the backtest of a new model shows a mean bias near zero at every distance ahead, the
"forecast tends to run low" wording on the live page can be removed.

**Not affected:** the course project's frozen 2020–2023 models and their results (Results page,
learning guide). Any of the above would make the live forecast a separately documented
operational model.
