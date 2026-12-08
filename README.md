# Ottawa electricity demand forecasting

This project forecasts electricity demand for the IESO Ottawa zone: demand in the next hour, and the lowest hourly demand of the next day. The **[project website](https://kshitijv97.github.io/ELG-5255-Ottawa-electricity-demand-forecasting/)** explains how the forecasts were built and how well they did, with typeset equations, diagrams and worked examples. The repository holds the code and the saved predictions behind every figure.

1. **Follow one forecast.** See how the midnight forecast was made and which inputs were known before the next hour's demand arrived. [Worked forecast](https://kshitijv97.github.io/ELG-5255-Ottawa-electricity-demand-forecasting/learning.html#follow-one-join-across-new-years-eve) · [Saved hourly predictions](coding/data/processed/final_model_evaluation/hourly_test_2025_predictions.csv)
2. **Why these inputs.** Why solar stayed in the hourly forest and wind was left out, with the validation MAE when each group changes. [Feature comparisons](https://kshitijv97.github.io/ELG-5255-Ottawa-electricity-demand-forecasting/learning.html#which-feature-groups-earned-a-place) · [Candidate configurations](coding/data/processed/rf_final_feature_selection/rf_final_feature_selection_results.csv)
3. **Limits of the results.** Where average error hides peak misses, and the questions the experiment cannot answer. [Questions to check your understanding](https://kshitijv97.github.io/ELG-5255-Ottawa-electricity-demand-forecasting/learning.html#questions-to-check-your-understanding) · [Results](https://kshitijv97.github.io/ELG-5255-Ottawa-electricity-demand-forecasting/results.html)
4. **Live forecast.** Updated hourly: demand for the next hour, and today's and tomorrow's minimum, with the typical error at each distance ahead. The random forest's forecasts include a bias correction: its median miss at each distance ahead, measured on 2024 and added back. On 2025 that lowers the average miss over 1–72 hours from 41.0 to 37.3 MW ([how it is calculated](docs/live-forecast.md#bias-correction)). A daily check scores the past week. [Live forecast](https://kshitijv97.github.io/ELG-5255-Ottawa-electricity-demand-forecasting/live/)

The [Markdown source](docs/learning-pathway.md) and [evaluation script](coding/39_final_model_evaluation.py) are available here to read offline.

Install Pandoc for the mathematics build. Rebuild the static data and learning page with `python3 scripts/export_results.py` and `python3 scripts/build_site.py`. See the pathway for reproduction and caveats.

To try the hourly model running in the browser, open `docs/live/index.html`. Technical notes, tests and limits are in [docs/browser-inference.md](docs/browser-inference.md).
