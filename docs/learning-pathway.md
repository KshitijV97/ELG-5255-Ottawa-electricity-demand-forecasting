# How Ottawa demand forecasting was built

This is an engineering record of a retrospective forecasting experiment, starting with the concepts needed to read its Python code. The numbers describe the committed experiment, not a guarantee of future performance.

## I. The forecasting problem

Electricity **load** is the power demanded at a given time, measured here in megawatts (MW). A forecast estimates a future value so that system operators, generators, and planners can prepare supply and capacity. The project selects the `Ottawa` column from the Independent Electricity System Operator (IESO) zonal demand files. It is an IESO demand zone, not evidence of a city-boundary or single-utility meter. The repository does not establish a licence for these source files; check the source terms before reuse.

There are two targets: the next hourly zonal demand, and next-day **baseload**, defined in this code as the minimum of that day's hourly demand. This definition is not an estimate of a separately metered physical baseload. Source records cover 2020–2025; scripts construct fixed Eastern Standard Time (EST) timestamps. Hour labels and timestamps should be checked carefully before joining other sources. A timestamp identifies a time; a **horizon** is the distance to the target. A repeated daily or weekly pattern is **seasonality**, a longer change is a **trend**, and a **peak** is a high demand value. Holidays can change human activity and demand.

Randomly distributing time-series rows between training and testing lets a model learn from the future when predicting the past; neighboring rows also share information. **Leakage** occurs whenever information unavailable at the forecast decision is used. Splitting by time is necessary, though not sufficient: feature availability matters too.

Where this lives: `coding/01_load_ieso.py`, `coding/03_prepare_baseloadv1.py`, `coding/06_merge_eccc_ieso.py`.

## II. Python and tables

Python is a programming language. A **variable** names a value, as in `target = "Target_Next_Hour"`. A **function** is a named reusable operation; `fit(...)` calls one. A **list** such as `["Demand_t", "Month"]` keeps ordered items; a **dictionary** such as `{"target": "Target_Next_Hour"}` maps keys to values. `import pandas as pd` loads a library and gives it the short name `pd`.

pandas represents a table as a **DataFrame**: rows are observations and columns are named sequences, or vectors. A time index identifies rows by time. A missing value means no usable observation is recorded; dropping it discards the row, while interpolation estimates it from neighbors. A join matches tables on keys such as date. NumPy provides numerical arrays, collections of numbers that support calculations. scikit-learn supplies estimators: `fit(X, y)` learns from predictor table `X` and known target `y`; `predict(X)` applies the learned rules to another table. The distinction prevents accidentally retraining on the answers being evaluated.

Read numbered files in order for the data path, then `39` for frozen evaluation and `41` for interpretation. Paths are relative to the scripts, not the shell's current directory. The repository has no dependency lockfile; installed package versions may affect reproduction.

Where this lives: `coding/01_load_ieso.py`, `coding/07_prepare_hourly_model.py`, `coding/39_final_model_evaluation.py`.

## III. Probability and evaluation vocabulary

A **random variable** represents a quantity whose value is uncertain; its **distribution** describes possible values and their probabilities. The **expectation** is its probability-weighted average. **Variance** measures average squared distance from that average; **covariance** measures how two variables move together, and **correlation** rescales covariance by their standard deviations (square roots of variances). Correlation does not establish cause.

Conditional expectation, written E[Y | X], is the average future load Y among cases with information X. Under squared-error loss it is the ideal prediction if the relevant distribution is known. The finite **sample** of past cases contains noise: variation not explained by the available inputs. **Bias** can mean systematic prediction error, while model bias in the bias–variance trade-off means the error caused by an overly restrictive model. Model variance means sensitivity to the training sample.

Let actual load be yᵢ, prediction ŷᵢ, and n the number of observations, with i numbering each observation. Residual eᵢ = yᵢ − ŷᵢ. MAE is the average |eᵢ|; RMSE is the square root of the average eᵢ², giving large errors more weight. MAPE averages |eᵢ/yᵢ| × 100%; it becomes unstable near zero. sMAPE uses 2|eᵢ|/(|yᵢ|+|ŷᵢ|), with care when both are zero. R² compares squared errors with predicting the sample mean; it can be negative. This project's NMAE is 100 × MAE / mean actual, not MAPE. Residuals by hour, month, and temperature can reveal patterns hidden by an average. A peak miss deserves separate attention: underestimating the annual peak can have disproportionate planning consequences.

Where this lives: `coding/39_final_model_evaluation.py`, `coding/40_final_scientific_error_analysis.py`.

## IV. A regression tree

A decision tree repeatedly asks yes/no questions, such as whether temperature is below a threshold, dividing the data into smaller groups. A leaf predicts the average target among its training rows. A regression split is chosen greedily: among candidate questions, choose the one that most reduces the sum of squared deviations from each group's mean. This local choice need not yield the globally best tree.

For targets 2, 4, 8, 10, the unsplit mean is 6 and squared deviations sum to 40. A split into [2, 4] and [8, 10] gives means 3 and 9, with squared deviations summing to 4: the reduction is 36. This is a hypothetical arithmetic example, not project data. Deep trees can memorize noise (low training error, high variance); shallow trees may miss patterns (high bias). `max_depth` limits question levels, `min_samples_split` sets the minimum rows needed to consider a split, and `min_samples_leaf` sets the minimum in each resulting leaf.

Where this lives: `coding/39_final_model_evaluation.py`, `coding/data/processed/final_model_evaluation/final_frozen_model_configurations.csv`.

## V. A forest of trees

A Random Forest averages predictions from many trees. **Bootstrap sampling** draws training rows with replacement for each tree; some rows repeat and others are absent. Bagging means averaging models trained on such samples. At each split the algorithm considers a random subset of features, reducing similarity between trees. If each tree has error variance σ², pairwise error correlation ρ, and there are B trees, the variance of their average is ρσ² + (1−ρ)σ²/B under equal-variance, equal-correlation assumptions. More trees reduce the second term; correlated errors leave the first term.

Out-of-bag error evaluates each training row using only trees whose bootstrap samples omitted it. It is useful for some generalization checks, but random bootstrap samples can include later observations than the row, so it is not a substitute for a chronological future-period evaluation.

`n_estimators` is the tree count, `max_features` the number considered at each split, and `bootstrap` controls sampling with replacement. The final hourly forest uses 300 trees, 5 candidate features, unlimited depth, leaf minimum 1 and split minimum 2; the daily forest uses 300, 3, depth 15, 1 and 2 respectively. The code leaves bootstrap at the library default. A regression forest averages training targets in leaves, so it cannot predict beyond the training target range; unprecedented demand or temperatures can be particularly difficult.

Impurity importance sums training split improvements; it can favor features with many possible splits. Permutation importance measures how much error changes when a feature is shuffled. Correlated predictors can substitute for one another, so an individual permutation can understate their joint importance; shuffling can also create unrealistic combinations. Neither importance proves causation. The repository also computes SHAP contributions and dependence plots: these describe model behavior under their assumptions, not causal effects.

Where this lives: `coding/39_final_model_evaluation.py`, `coding/41_final_model_interpretability.py`, `coding/data/processed/final_model_interpretability/`.

## VI. Features and availability

A **lag** is a previously observed value. The hourly forest uses current demand and demand 1, 24 and 168 hours earlier; the daily forest uses current baseload and baseload 1 and 7 days earlier. The final feature lists contain no rolling mean or Fourier encoding. Calendar inputs include target hour, day of week, month and weekend; the daily forest also uses holiday and population. The hourly forest uses current temperature and lagged solar radiation; the daily forest uses observed daily temperature summaries, solar summaries, heating and cooling degree days, and wind summaries. The linear models use different selected features. Humidity, precipitation and cloud are not in the frozen forest lists.

Degree days compare temperature with a reference: heating is max(reference − temperature, 0), cooling is max(temperature − reference, 0), with the daily construction specified in the script. Lagged values must be available at the decision time, and a rolling window must exclude future observations. A calendar can generally be known ahead, but holiday definitions and population revisions need a fixed publication date. Weather measurements and daily summaries are observations, not weather forecasts. Their availability at the claimed decision time must be checked; this experiment does not demonstrate a deployable real-time weather feed.

One committed hourly row has current demand 942 MW, demand one hour earlier 974 MW, temperature 1.5 °C and target demand 897 MW; the target date is 2025-01-01. The one-hour lag is the prior row's demand, not the target. This example illustrates the table, not an independent performance estimate.

Where this lives: `coding/02_prepare_featuresv1.py`, `coding/28_prepare_heating_cooling_features.py`, `coding/data/processed/final_model_evaluation/final_frozen_model_configurations.csv`, `coding/data/processed/hourly_test_population_holidays_solar_hc_wind.csv`.

## VII. Honest evaluation

The frozen evaluation trains on target years 2020–2023, selects configurations against 2024 validation, then evaluates 2025. It trains on the training period only, rather than refitting on validation. This is a hold-out scheme, not evidence of nested cross-validation. Repeated selection on one validation year can overfit that year. Future work can use expanding chronological folds inside the training period, then leave the final test untouched. Once test results have been inspected for feature selection, they cannot serve as an untouched test of that subsequent selection.

Persistence predicts the next value as the current one. It is a strong short-horizon baseline because demand changes gradually. Linear regression predicts a weighted sum of features plus an intercept. For actual values [100, 200] and predictions [90, 220], residuals are [10, −20] MW, MAE is 15 MW and RMSE is √250 ≈ 15.81 MW. This example is illustrative. The project reports mean bias as predicted minus actual, opposite in sign to its residual. Prediction intervals and their coverage are not in the final evaluation; point errors do not express uncertainty. COVID, policy changes, unusual weather and revisions are plausible regime changes, not established explanations for particular errors here.

Where this lives: `coding/07_prepare_hourly_model.py`, `coding/13_prepare_daily_model.py`, `coding/39_final_model_evaluation.py`.

## VIII. What the committed results show

For 2025 hourly data (8,746 rows), forest MAE is 13.47 MW, linear regression 20.10 MW and persistence 36.17 MW; forest RMSE is 17.84 MW and R² is 0.9913. For 2025 daily baseload (359 rows), their MAEs are 28.67, 33.83 and 39.65 MW respectively; forest RMSE is 38.69 MW and R² is 0.9049. These are results on retained rows, not a complete calendar. The interactive results page shows residuals, peaks and permutation importance from committed files. The relative ordering is evidence for these particular periods and targets, not a universal ranking.

The data preparation interpolates isolated missing load values, then excludes rows affected by imputation and incomplete weather or lagged values. This reduces contamination but leaves gaps and can change which conditions are evaluated. Actual weather and retrospective explanations constrain operational claims. Feature interpretation was run on the test period: use it descriptively, not to justify repeated test-driven tuning.

Where this lives: `coding/data/processed/final_model_evaluation/final_model_evaluation_results.csv`, `coding/07_prepare_hourly_model.py`, `coding/41_final_model_interpretability.py`.

## Appendix: notation, formulas, and glossary

| Symbol | Meaning |
| --- | --- |
| yᵢ, ŷᵢ | Actual and predicted load for observation i |
| eᵢ, n | Actual minus predicted; observation count |
| ȳ | Mean actual load |
| σ², ρ, B | Individual tree variance, pairwise correlation, tree count |

MAE = Σ|yᵢ − ŷᵢ|/n; RMSE = √(Σ(yᵢ − ŷᵢ)²/n); R² = 1 − Σ(yᵢ − ŷᵢ)²/Σ(yᵢ − ȳ)². Σ means sum over observations. MAPE = 100Σ|eᵢ/yᵢ|/n; sMAPE = 100Σ(2|eᵢ|/(|yᵢ|+|ŷᵢ|))/n. Forest-average variance is ρσ² + (1−ρ)σ²/B under the assumptions above.

**Feature/predictor:** input column. **Target:** value to predict. **Training:** fitting parameters. **Validation:** choosing a configuration. **Test:** later assessment. **Baseline:** simple comparison. **Residual:** actual minus prediction. **DataFrame:** table. **Function:** reusable operation. **Library:** reusable code. **Index:** row labels. **Join:** matching tables by keys. **Imputation:** filling a missing observation with an estimate.

To regenerate the site data without model fitting, run `python3 scripts/export_results.py`. The committed predictions, metrics and configurations live in `coding/data/processed/final_model_evaluation/`; interpretation tables live in `coding/data/processed/final_model_interpretability/`. Re-running `python3 coding/39_final_model_evaluation.py` fits models and overwrites its output; it needs pandas, NumPy, matplotlib, scikit-learn and joblib, and exact versions are not pinned. No prior Markdown learning pathway was found.

Where this lives: scripts and committed output paths named above.
