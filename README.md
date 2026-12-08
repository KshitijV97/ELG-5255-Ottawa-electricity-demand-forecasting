# Ottawa electricity demand forecasting

For a presentation or interview, **study from the [published defense guide](https://kshitijv97.github.io/ELG-5255-Ottawa-electricity-demand-forecasting/learning.html) first**. It puts the typeset equations, diagrams, and worked forecasts together. Use the repository when you want to verify an answer against the implementation or the saved predictions.

1. **Explain one forecast.** Trace the midnight forecast and identify which inputs were available before the next hour’s demand arrived. [Worked forecast](https://kshitijv97.github.io/ELG-5255-Ottawa-electricity-demand-forecasting/learning.html#follow-one-join-across-new-years-eve) · [Saved hourly predictions](coding/data/processed/final_model_evaluation/hourly_test_2025_predictions.csv)
2. **Defend a model choice.** Explain why solar stayed in the hourly forest and wind was omitted. Check the validation MAE when each group changes. [Feature comparisons](https://kshitijv97.github.io/ELG-5255-Ottawa-electricity-demand-forecasting/learning.html#which-feature-groups-earned-a-place) · [Candidate configurations](coding/data/processed/rf_final_feature_selection/rf_final_feature_selection_results.csv)
3. **Rehearse the limitations.** Answer the oral questions aloud, then use the results to check your account of average error and peak misses. [Oral examination](https://kshitijv97.github.io/ELG-5255-Ottawa-electricity-demand-forecasting/learning.html#oral-examination) · [Results](https://kshitijv97.github.io/ELG-5255-Ottawa-electricity-demand-forecasting/results.html)

The [Markdown source](docs/learning-pathway.md) and [evaluation script](coding/39_final_model_evaluation.py) are available here for offline study.

Install Pandoc for the mathematics build. Rebuild the static data and learning page with `python3 scripts/export_results.py` and `python3 scripts/build_site.py`. See the pathway for reproduction and caveats.

To try the hourly model running in the browser, open `docs/live/index.html`. Technical notes, tests and limits are in [docs/browser-inference.md](docs/browser-inference.md).
