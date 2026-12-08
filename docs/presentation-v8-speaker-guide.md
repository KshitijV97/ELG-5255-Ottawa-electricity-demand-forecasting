# ELG 5255 Final Presentation (V8): Speaker Guide

A slide-by-slide study guide for `ELG5255_Final_V8.pptx`. For every slide it gives:

- **On the slide**: what the audience sees
- **Say**: a short script you can speak in about 30–60 seconds
- **Understand**: the concepts behind the slide, explained plainly
- **Likely questions**: what an examiner may ask, with answers

All numbers come from the deck and from `ELG5255_Research_V4.docx`.

---

## 0. Before you start

### Running order and hidden slides

The file has **33 slides**. **15 of them are hidden** and do not appear in the slideshow. They are backup slides for Q&A.

| Shown in the slideshow (18) | Hidden backup (15) |
|---|---|
| 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 13, 14, 15, 21, 22, 23, 24, 25 | 5, 12, 16, 17, 18, 19, 20, 26–33 |

Presenter labels on the slides: **Kshitij** presents 1–5 and 25. **Victor** presents 6–24 and the annex.

> **Check this:** slide 16 (operating conditions), slide 17 (statistical significance) and slide 18 (interpretability) are hidden, but slide 25 says *"improvements were statistically supported"*. If someone asks "how do you know it's significant?", jump to slide 17 (in the slideshow, type `17` and press Enter). Decide with Victor whether 17 should be shown.

### The project in 30 seconds (memorize this)

> We forecast electricity demand for the IESO Ottawa zone on two horizons: **one hour ahead**, and the **next day's minimum hourly demand (baseload)**. We compared **Random Forest**, **Linear Regression** and a **persistence** baseline. Models were trained on **2020–2023**, tuned on **2024**, and tested once on **2025**. We tuned RF in **four stages**, alternating hyperparameter tuning and exhaustive feature selection. On 2025, RF won on both horizons: **13.47 MW hourly MAE** (33% better than LR) and **28.67 MW daily MAE** (15% better than LR). A moving-block bootstrap supports these gains statistically.

### The ten numbers to know cold

| What | Value |
|---|---|
| Hourly MAE, 2025: Persistence / LR / RF | 36.17 / 20.10 / **13.47 MW** |
| Daily MAE, 2025: Persistence / LR / RF | 39.65 / 33.83 / **28.67 MW** |
| RF vs LR, MAE reduction | **32.99%** hourly, **15.24%** daily |
| RF vs persistence, MAE reduction | **62.77%** hourly, **27.70%** daily |
| RF R² | **0.9913** hourly, **0.9049** daily |
| RF NMAE | **1.31%** hourly, **3.46%** daily |
| Dataset sizes | 52,355 hourly rows (19 candidate predictors); 2,159 daily rows (18) |
| Split | Train 2020–2023, validate 2024, test 2025 |
| Feature-selection search | 7 optional groups → 2⁷ = **128** combinations per horizon |
| Largest demand changes, RF vs persistence | **77.18%** lower hourly MAE, **45.27%** lower daily MAE |

---

## Part 1: Introduction (Kshitij)

### Slide 1: Title

**On the slide:** "Short-term electricity demand forecasting: Machine learning for the IESO Ottawa electricity zone. One-hour-ahead demand and next-day baseload." Names, uOttawa ELG 5255, Phase 2, December 8, 2026.

**Say:**
> "Good morning. I'm Kshitij Vengurlekar, and with Victor Blaja we present our Phase 2 project: short-term electricity demand forecasting for the IESO Ottawa zone. We forecast on two horizons, one hour ahead and next-day baseload, and compare Random Forest against Linear Regression."

**Understand:**
- **IESO** is the Independent Electricity System Operator, which runs Ontario's grid. It publishes hourly demand for each of its zones, and Ottawa is one zone.
- **Baseload** here means the **minimum hourly demand of a calendar day**. It is not the peak. Baseload is the floor of demand that must always be met.
- **Short-term** means hours to a day ahead. Long-term forecasting (years ahead, for planning new plants) is a different problem.

**Likely questions:**
- *Why these two horizons?* They serve different operational decisions. One hour ahead supports real-time balancing. Next-day minimum demand supports planning for minimum-load commitments (how much must-run generation, storage and flexible load scheduling is needed).

---

### Slide 2: Problem definition and engineering challenges

**On the slide:** three boxes (forecasting problem, engineering challenges, real-world impact) and a "why it matters" line.

**Say:**
> "The problem has two targets: demand one hour ahead, and the minimum hourly demand of the next calendar day. It is hard for five reasons: demand is weather-sensitive; the weather effect is nonlinear; there are daily and weekly cycles; demand can change quickly; and our weather station does not exactly match the area of the electricity zone. Errors cost money in both directions. Underpredicting means the grid has to scramble to balance. Overpredicting means paying for generation that isn't needed. An accurate forecast lets operators schedule supply, storage and flexible loads such as EV charging ahead of time instead of reacting."

**Understand each challenge:**
- **Weather sensitivity:** heating in winter and air conditioning in summer drive demand.
- **Nonlinear effects:** demand vs temperature is roughly U-shaped. Demand is high when it's cold, lowest around 15–18 °C, and high again when it's hot. A straight line cannot fit a U.
- **Daily and weekly cycles:** morning and evening peaks, a night trough, lower demand on weekends.
- **Rapid changes:** for example, a sudden heat wave or the morning ramp.
- **Geographic mismatch:** weather comes from one station (Ottawa International Airport), while the IESO zone covers a wider area, and population is the city's annual figure. The inputs do not perfectly represent the area whose demand we predict.

**Likely questions:**
- *Which error is worse, under or over?* It depends on the operator. Under-forecasting is usually riskier for reliability (reserves have to be dispatched), and over-forecasting is wasteful. That is why we report **bias** later, and why "asymmetric loss" is listed as future work.

---

### Slide 3: Research question

**On the slide:** the research question in full, and the experimental objective.

**Say:**
> "Our research question: can Random Forest Regression provide more accurate one-hour-ahead and next-day baseload forecasts for Ottawa than Linear Regression, when both are optimized using candidate features from historical demand, weather, population and calendar data? To answer it fairly, we compare optimized RF and optimized LR against a persistence baseline, on exactly the same observations, with chronological evaluation."

**Understand the key phrases:**
- **"Both models are optimized":** the comparison is fair. LR is not a weak straw man; it also got feature selection.
- **"Candidate features":** features were *tested*, not assumed useful. Each model picked its own best subset.
- **"Common observations":** RF, LR and persistence are scored on the identical rows, so differences come from the models and not from the data.
- **"Chronological evaluation":** train on the past, test on the future. No random shuffling (explained on slide 6).

**Likely questions:**
- *Why include persistence if the question is RF vs LR?* Any ML model must beat "tomorrow equals today". If it can't, it adds no value. Persistence is the sanity floor.

---

### Slide 4: ML algorithms and engineering justification

**On the slide:** persistence, Linear Regression and Random Forest, each with a short description, plus a literature line.

**Say:**
> "We used three approaches. Persistence simply repeats the latest observed value. It's strong when demand is stable but can't anticipate change. Linear Regression, fitted by ordinary least squares, is our interpretable benchmark; we helped it with engineered heating and cooling features so it can partly represent the temperature curve. Random Forest averages many decision trees, each trained on a bootstrap sample and choosing among random subsets of features at each split. It captures thresholds and interactions automatically, and averaging reduces the variance of a single tree. Prior studies motivated this choice, which we cover next."

**Understand:**
- **Persistence:** forecast = last value. One hour ahead: next hour's demand = this hour's demand. Daily: tomorrow's baseload = today's baseload.
- **OLS (ordinary least squares):** finds coefficients β that minimize the sum of squared errors. The prediction is a weighted sum of the features: ŷ = β₀ + β₁x₁ + … It has no hyperparameters.
- **Why heating/cooling features help LR:** with HDH = max(0, 18 − T) and CDH = max(0, T − 18), LR gets two separate slopes, one for cold and one for heat. That turns the U shape into two straight pieces LR can fit.
- **Random Forest (Breiman 2001):**
  1. **Bootstrap:** each tree is trained on a random sample of rows drawn with replacement.
  2. **Random feature subsets:** at each split a tree considers only `max_features` randomly chosen features. This de-correlates the trees.
  3. **Average:** the forest prediction is the mean of all trees' predictions. Individual deep trees overfit (high variance); averaging many de-correlated trees cancels much of that noise.
- **Thresholds and interactions:** a tree can learn "if temperature > 28 °C and hour is 17:00, demand is high" without anyone writing that rule.

**Likely questions:**
- *Why not deep learning (LSTM)?* The scope was a classical, interpretable comparison with a modest dataset (about 2,000 daily rows). LSTM, XGBoost and gradient boosting are listed as future work (slide 24).
- *Why not Ridge or Lasso?* We deliberately kept plain OLS as the benchmark; slide 9 says so. Regularization mainly helps when there are many correlated features; we fixed exact collinearity directly instead.
- *Can RF extrapolate?* No. RF can't predict beyond the range seen in training. That links to the extreme-heat weakness on slide 21.

---

### Slide 5 (hidden): State of the art and literature justification

**On the slide:** four papers, what each found and why it matters to us, plus the research gap.

**Say (if asked):**
> "Gökçe and Duman compared RF and XGBoost to linear models and motivated a nonlinear comparison. Rawal and Ahmad found RF beat LR in New South Wales, which motivated our RF vs LR question with chronological evaluation. Ibrahim et al. showed lagged demand and weather are key predictors, which shaped our feature design. Magalhães et al. tuned RF in stages, which inspired our four-stage optimization. The gap: none of these establishes performance for the Ottawa zone on two distinct horizons. Our contribution is a careful local empirical comparison, not a new algorithm."

**Likely questions:**
- *What's novel?* Local (Ottawa zone), two horizons including a daily-minimum target, systematic optimization for both models, exhaustive feature-group analysis, temporal-block statistics, and interpretability.

---

## Part 2: What we did (Victor, slides 6–12)

### Slide 6: Research and methodology overview

**On the slide:** two horizons, three models, how predictors were chosen, RF optimization inspired by Magalhães, and the timeline: **Training 2020–2023 → Validation 2024 → Testing 2025**.

**Say:**
> "Here's the methodology at a glance. Two horizons, three models. We train on 2020 to 2023, choose configurations on 2024, and then do a single final evaluation on 2025 with everything frozen."

**Understand: why a chronological split?**
- **Leakage:** demand at 3 pm is very similar to 2 pm. If you shuffle randomly, the test set contains hours whose neighbours are in training, so the model effectively "peeks", and scores look unrealistically good.
- **Realism:** in deployment you always predict the future from the past.
- **Three sets:** training fits the models; validation (2024) chooses features and hyperparameters; test (2025) is touched only once, so the final score is not biased by selection.

| Period | Role | Hourly rows | Daily rows |
|---|---|---|---|
| 2020–2023 | Training | 34,834 | 1,437 |
| 2024 | Validation / selection | 8,775 | 363 |
| 2025 | Final evaluation | 8,746 | 359 |

**Likely questions:**
- *Doesn't 2020 (COVID) distort training?* It's a possible limitation: 2020 had unusual demand patterns. Training on several years dilutes it, and validation on 2024 shows how the models do on a normal year.
- *Why not time-series cross-validation?* A single forward split with a dedicated test year is simple and transparent. Rolling-origin CV is a reasonable extension.

---

### Slide 7: Data preparation and feature engineering

**On the slide:** five sources (IESO, ECCC, StatCan, NASA POWER, Calendar) → cleaning and alignment → feature engineering → partitioning. Hourly dataset: 52,355 rows, 19 candidate predictors. Daily dataset: 2,159 rows, 18 candidate predictors.

**Say:**
> "We combined five sources: IESO demand, Environment Canada weather, Statistics Canada population, NASA POWER solar radiation and Ontario holidays. Missing values were interpolated and flagged, and records affected by them were excluded from modeling. All timestamps were aligned to fixed Eastern Standard Time. We then built lags, daily summaries and heating and cooling indicators, and removed predictors that were mathematically redundant. The result is an hourly dataset with 52,355 observations and 19 candidate predictors, and a daily one with 2,159 observations and 18."

**Understand: the candidate features (from the report):**

| Group (source) | Hourly predictors | Daily predictors |
|---|---|---|
| Historical demand (IESO) | Current, 1 h, 24 h, 168 h lags | Current, 1-day, 7-day baseload lags |
| Temperature (ECCC) | Current temperature | Mean, min, max |
| Calendar | Target hour, weekday, month, weekend | Target weekday, month, weekend |
| Population (StatCan) | Annual population | Annual population |
| Holidays | Holiday flag | Holiday flag |
| Solar radiation (NASA POWER) | 1 h, 24 h, 168 h lags | Daily max and total |
| Heating/cooling | HDH, CDH | HDD, CDD |
| Wind speed (ECCC) | Current, 24 h, 168 h lags | Mean, min, max |
| **Total** | **19** | **18** |

- **Lags:** 24 h = same hour yesterday, 168 h = same hour last week. They capture daily and weekly cycles.
- **Fixed EST (UTC−5), not local time:** with daylight saving, one hour per year is skipped and one is repeated. That breaks lags and joins between sources. A fixed offset avoids it.
- **Interpolated but excluded:** interpolation keeps the time series continuous, so lags can still be computed, but a target filled in by interpolation is not real data, so those records were not used to train or score.
- **Redundant predictors removed:** daily mean solar = daily total ÷ 24, so it adds nothing and was dropped. Temperature vs HDH/CDH is covered on slide 9.
- **Daily target leakage guard:** daily weather summaries use the **completed current day**, never the future target day.

**Likely questions:**
- *Is using actual weather "cheating"?* For one hour ahead, the current temperature is already observed. For the daily model, we use today's completed weather to forecast tomorrow's minimum, so no future weather is used. A real deployment could also add weather forecasts.
- *Why the 18 °C base?* It's the standard Canadian degree-day reference temperature.

---

### Slide 8: How Random Forest was trained

**On the slide:** four stages (01 initial hyperparameter optimization, 02 exhaustive feature selection, 03 hyperparameter reoptimization, 04 final feature reselection) and the final hyperparameter table.

| Hyperparameter | Hourly | Daily |
|---|---|---|
| Trees | 300 | 300 |
| Max depth | Unlimited | 15 |
| Min samples per leaf | 1 | 1 |
| Min samples per split | 2 | 2 |
| Max features | 5 | 3 |

**Say:**
> "RF was optimized in four sequential stages, always picking the configuration with the lowest 2024 validation MAE. Stage one tunes hyperparameters using only historical demand: first one at a time, then jointly with a grid search. Stage two tries all 128 feature-group combinations. Stage three re-tunes the hyperparameters for the selected features. Stage four repeats feature selection with those new hyperparameters. The final configurations were frozen before touching 2025. Sequential search doesn't guarantee a global optimum, and we say so."

**Understand the hyperparameters:**
- **Trees (n_estimators = 300):** more trees give more stable averages, with diminishing returns.
- **Max depth:** how many levels of questions a tree can ask. *Unlimited* (hourly) lets trees grow until leaves are pure. *15* (daily) limits complexity because there is much less daily data (about 1,400 training rows vs about 35,000).
- **Min samples per leaf = 1, min split = 2:** the loosest settings, so trees grow fully. Individual trees overfit, but averaging 300 de-correlated trees controls the variance.
- **Max features (5 hourly, 3 daily):** number of features randomly considered at each split. Smaller values make trees more different from each other, which helps averaging.
- **Why interesting:** stage 1 (demand only) preferred *shallow, constrained* trees (for example depth 12 hourly, depth 4 daily). Once richer features were added, *deep* trees became best. **The best hyperparameters depend on the features.** That is the core reason for alternating the stages.

**Likely questions:**
- *Why not tune everything jointly?* The cost would be 128 feature sets × the full hyperparameter grid × 2 horizons. The staged approach is a practical approximation, acknowledged as a limitation.
- *Random seed?* Fixed at 42 for reproducibility.

---

### Slide 9: How Linear Regression was trained

**On the slide:** OLS with feature selection, no Ridge/Lasso, definition of rank, the example T = 18 − HDH + CDH, and the counts: 256 model fits, 64 redundancy corrections, 224 unique effective predictor sets, 0 remaining rank-deficient configurations.

**Say:**
> "Linear Regression was fitted with ordinary least squares. We started from a historical-demand baseline and then evaluated the same 128 feature-group combinations per horizon, picking the lowest validation MAE. There are no hyperparameters to tune, and we did not use Ridge or Lasso. One subtlety is rank deficiency. Because HDH is max(0, 18 − T) and CDH is max(0, T − 18), temperature exactly equals 18 minus HDH plus CDH. If all three are in the model with an intercept, the columns are linearly dependent and OLS has no unique solution. So whenever both groups were selected, we removed raw temperature. We checked all 256 fits and none remained rank-deficient."

**Understand:**
- **Rank:** the number of linearly independent columns in the design matrix. **Full column rank** means no column can be written as a combination of the others, so the OLS solution is unique.
- **Where the numbers come from:**
  - **256** = 128 combinations × 2 horizons.
  - **64 corrections:** the combinations that include *both* temperature and heating/cooling are 2⁵ = 32 per horizon (the other 5 optional groups are free), and 32 × 2 = 64.
  - **224 unique sets:** hourly temperature is a single column. Removing it makes those 32 hourly sets identical to sets that already exist, so hourly has 128 − 32 = 96 unique sets. Daily only removes *mean* temperature (min and max stay), so all 128 daily sets stay unique. 96 + 128 = **224**.
- **Exact vs approximate collinearity:** the fix removes *exact* dependence. Correlated features (for example demand lags) still exist, which can make individual coefficients unstable but doesn't break prediction.

**Likely questions:**
- *Why doesn't RF need this fix?* Trees split on one feature at a time and don't solve a matrix equation, so redundant columns don't break them.
- *Did you standardize features?* Not needed: OLS predictions don't change with scaling, and trees are scale-invariant.

---

### Slide 10: Exhaustive feature selection

**On the slide:** historical demand is mandatory, and 7 optional groups give 2⁷ = 128 combinations. Table of the groups each final model selected:

| Feature group | Hourly RF | Daily RF | Hourly LR | Daily LR |
|---|---|---|---|---|
| Historical demand | Yes | Yes | Yes | Yes |
| Temperature | Yes | Yes | — | — |
| Calendar | Yes | Yes | Yes | — |
| Population | — | Yes | — | — |
| Holidays | — | Yes | Yes | — |
| Solar radiation | Yes | Yes | Yes | Yes |
| Heating/cooling | — | Yes | Yes | Yes |
| Wind speed | — | Yes | — | — |
| **Total predictors** | **12** | **18** | **14** | **7** |

**Say:**
> "Historical demand is always included. Each of the seven other groups is either in or out, so 2 to the 7, which is 128 combinations per horizon. We tested every one. Each model ended up with a different set. Daily RF used all 18 predictors, while daily LR used only 7. In total that's 512 RF fits and 256 LR fits, all on identical observations within a horizon."

**Understand:**
- **Why groups, not individual features?** 19 individual features would mean 2¹⁹ ≈ 524,000 combinations. Grouping keeps the search exhaustive and interpretable ("does wind help?").
- **Check the totals:** Hourly RF = demand 4 + temp 1 + calendar 4 + solar 3 = 12. Hourly LR = demand 4 + calendar 4 + holiday 1 + solar 3 + HDH/CDH 2 = 14. Daily LR = demand 3 + solar 2 + HDD/CDD 2 = 7. Daily RF = all 18.
- **512 RF** = 128 × 2 horizons × 2 selection stages (stages 2 and 4). **256 LR** = 128 × 2 horizons.
- **Interesting contrasts:**
  - LR prefers **heating/cooling** over raw temperature. It needs the U shape broken into straight pieces, while RF can use raw temperature directly.
  - **Solar** was selected by **all four** models.
  - Daily LR rejected population, which hurt it (see slide 15).

**Likely questions:**
- *Isn't selecting on 2024 a risk of overfitting the validation set?* Some risk, yes. That's why 2025 is a separate test year. Results on 2025 were consistent with 2024.

---

### Slide 11: How the models were compared

**On the slide:** principles (same observations, independent optimization, common baseline, consistent evaluation, statistical comparison), a flow diagram, and definitions of moving-block bootstrap, Holm correction and p-value.

**Say:**
> "To keep the comparison fair: all models use identical observations and targets within a horizon. RF and LR were each optimized independently on 2020 to 2023 with their own features. Persistence is the common baseline. Every model is scored on MAE, RMSE, R² and NMAE, plus residuals, monthly performance and bias. Finally, we test whether differences are statistically real, using a paired moving-block bootstrap with Holm correction. The whole process was repeated separately for each horizon."

**Understand the metrics:**
- **MAE (mean absolute error):** average size of the error, in MW. Easy to interpret. It was our **selection criterion**.
- **RMSE:** squares the errors before averaging, so large errors count more. If RMSE is much larger than MAE, there are occasional big misses.
- **R²:** share of variance explained relative to always predicting the mean. 1 is perfect.
- **NMAE** = 100 × MAE / mean actual demand. It's a scale-free percentage. We used it **instead of MAPE**, because MAPE divides by each individual value and becomes unstable when values are small.
- **Bias** = mean(predicted − actual). Negative means underprediction.

**Understand the statistics:**
- **Paired:** for each hour we compare model A's error with model B's error on the *same* hour: dₜ = |e_A,t| − |e_B,t|.
- **Bootstrap:** resample the data many times (5,000) to see how much the average difference would vary by chance. That gives a confidence interval.
- **Moving-block:** errors are autocorrelated (a bad hour is followed by more bad hours). Resampling individual hours would pretend they are independent and give overconfident intervals. So we resample **contiguous blocks** (24 hours for hourly, 7 days for daily), keeping the dependence inside each block.
- **Holm correction:** we ran 6 primary comparisons. Testing many things raises the chance of a false positive somewhere. Holm adjusts the p-values to control the **family-wise error rate** (the chance of *any* false positive) at 5%. It's a less conservative improvement on Bonferroni.
- **p-value:** *assuming the models are equally accurate*, the probability of seeing a difference at least this extreme. It is **not** the probability that the null hypothesis is true.

---

### Slide 12 (hidden): Project implementation and code inventory

**On the slide:** 42 Python programs, 29 implementation phases, 4 final trained models. Program ranges: 01–07 data, 08–16 initial models, 17–32 feature integration, 33–37 RF optimization, 38 LR optimization, 39 final evaluation, 40 error analysis and statistics, 41 interpretability (permutation, SHAP), 42 actual vs predicted plots. Deliverables: GitHub repo, Code README Inventory, presentation, report.

**Say (if asked):**
> "The work is fully scripted in 42 numbered Python programs, in the `coding/` folder of the repository. Programs 33 to 37 are the four RF stages, 38 is LR, 39 produces the final metrics and the four saved models, 40 and 41 are statistics and interpretability, and 42 plots saved 2025 predictions without retraining."

---

## Part 3: Results (Victor, slides 13–18)

### Slide 13: Final model comparison (2025)

**On the slide:** bar chart of MAE and a metrics table.

| Metric | Persistence | LR | RF |
|---|---|---|---|
| Hourly MAE (MW) | 36.17 | 20.10 | **13.47** |
| Hourly RMSE | 45.02 | 26.38 | **17.84** |
| Hourly R² | 0.9447 | 0.9810 | **0.9913** |
| Hourly NMAE | 3.51% | 1.95% | **1.31%** |
| Daily MAE (MW) | 39.65 | 33.83 | **28.67** |
| Daily RMSE | 53.82 | 44.49 | **38.69** |
| Daily R² | 0.8160 | 0.8743 | **0.9049** |
| Daily NMAE | 4.79% | 4.09% | **3.46%** |

**Say:**
> "This is the main result, on the untouched 2025 test year. RF is best on every metric for both horizons. Hourly, RF's mean absolute error is 13.47 MW, 33% lower than LR and 63% lower than persistence. For daily baseload, RF reaches 28.67 MW, 15% lower than LR and 28% lower than persistence. In relative terms RF is off by about 1.3% hourly and 3.5% daily."

**Understand:**
- **How the percentages are computed:** (MAE_ref − MAE_RF) / MAE_ref. For example (20.10 − 13.47) / 20.10 = 32.99%.
- **Implied average demand:** 13.47 / 1.31% ≈ **1,030 MW** average hourly demand; 28.67 / 3.46% ≈ **830 MW** average daily minimum.
- **Why hourly R² is so high, even for persistence (0.94):** next hour's demand is extremely close to this hour's. High R² is easy here, so **MAE gains over persistence are more informative than R²**.
- **Why daily is harder:** a whole day ahead, and fewer training rows (about 1,400 vs about 35,000). So RF's advantage is smaller (15% vs 33%).
- **RMSE/MAE ratio:** about 1.32 hourly and 1.35 daily for RF, so there is no extreme tail of huge errors relative to typical errors.

**Likely questions:**
- *Is 13 MW good?* It's about 1.3% of average demand, and 63% better than the naive baseline.
- *Was 2025 truly unseen?* Configurations were frozen using 2024. However, slide 24 honestly notes there was earlier exploratory analysis involving 2025, so it's not a perfectly pristine holdout.

---

### Slide 14: Results of model optimization

**On the slide:** line chart of 2024 validation MAE across the RF stages, and a table of total MAE reduction from optimization: RF 37.31% hourly and 31.02% daily; LR 5.42% hourly and 12.35% daily.

Chart values (2024 validation MAE, MW):

| Stage | Hourly RF | Daily RF |
|---|---|---|
| Baseline (demand only, default settings) | 22.87 | 39.09 |
| 1A: individual tuning | 22.33 | 37.39 |
| 1B: joint grid search | 22.29 | 37.31 |
| 2: feature selection | **17.35** (biggest drop) | 32.22 |
| 3: retuning | 14.80 | 28.36 |
| 4: reselection | **14.34** | **26.97** |

**Say:**
> "This shows what optimization bought us on 2024 validation data. Tuning hyperparameters alone barely helped, under 3%. The big jump came from adding external features in stage two. Then retuning the hyperparameters for those features, and re-selecting features, kept improving it. Every stage improved RF, for a total reduction of 37% hourly and 31% daily. LR improved much less, 5% and 12%, because it only has feature selection to gain from. The lesson is that features and hyperparameters interact, so you should alternate between them."

**Understand:**
- 37.31% = (22.87 − 14.34) / 22.87. 31.02% = (39.09 − 26.97) / 39.09.
- **Why does retuning (stage 3) help so much?** With more features, deeper trees and more candidate features per split become useful. The demand-only optimum (shallow trees) was too restrictive for the richer feature set.
- This doesn't guarantee a *global* optimum; it is a greedy, alternating search.

---

### Slide 15: Most important feature findings

**On the slide:** two bar charts showing the **average validation MAE improvement (%)** from adding each feature group, for RF and LR, hourly and daily.

| Group | Hourly RF | Hourly LR | Daily RF | Daily LR |
|---|---|---|---|---|
| Calendar | **+24.31** | +2.20 | +3.18 | −0.20 |
| Solar | +8.44 | +1.22 | +0.81 | −0.16 |
| Heating/cooling | +2.94 | +1.86 | +9.52 | +6.73 |
| Temperature | +2.94 | +0.08 | **+14.15** | +0.66 |
| Population | −0.35 | −0.39 | +2.48 | **−6.33** |
| Holidays | −0.20 | +0.05 | +0.05 | −0.25 |
| Wind | −1.13 | −0.01 | +3.69 | −0.22 |

**How these are computed:** for a given group, pair each of the 64 combinations *without* it with the same combination *plus* it, everything else held fixed. Compute the % change in validation MAE for each pair, then average over the 64 pairs. Positive means adding the group helped.

**Say:**
> "These charts show how much each feature group helped on average across all matched combinations. Historical demand is the foundation. Solar was selected by all four final models. For hourly RF, calendar features dominate, cutting MAE by 24% on average, because RF exploits the hour-of-day and weekday cycle. For daily RF, temperature and heating/cooling matter most. Wind improved daily RF in all 64 comparisons. Population helped daily RF but hurt daily LR by over 6%. So feature usefulness depends on the horizon, the algorithm and the hyperparameters."

**Understand:**
- **Why calendar matters so much more for RF than LR:** hour-of-day is a number from 0 to 23, but demand doesn't increase linearly with hour (it peaks in the morning and evening). LR can only fit one slope per feature, while RF can split hour into any ranges.
- **Why population hurts LR:** it's an annual value, essentially a step that goes up once per year. LR extrapolates that trend linearly into the test year and gets shifted. RF can't extrapolate, so it treats population as a "which year" regime marker.
- **Why solar helps:** it is a proxy for daylight and season, and for behind-the-meter rooftop solar that reduces the load the grid sees.

**Likely questions:**
- *Does this mean calendar causes demand?* No. These are **conditional predictive contributions**, not causal effects.

---

### Slide 16 (hidden): Performance under different operating conditions

**On the slide:** RF had the lowest MAE in 12/12 months (hourly), 10/12 months (daily), all 4 seasons on both horizons, and 23/24 hours of the day. Bar chart for the **largest demand-change quartile**: hourly MAE P 75.05 / LR 28.79 / RF 17.13 MW; daily P 90.80 / LR 66.02 / RF 49.69 MW.

**Say (if asked):**
> "RF wasn't just better on average. It had the lowest hourly error in every month, in 10 of 12 months for daily (persistence won January and LR won February), in every season, and in 23 of 24 hours of the day (LR was slightly better at hour 10). When demand changed the most, which is exactly when persistence fails, RF cut error by 77% hourly and 45% daily compared with persistence. Extreme heat remains hard, and both ML models underpredict on average."

**Understand:**
- **"Largest demand-change quartile":** the 25% of time steps where |actual − previous value| was largest. These groups were defined **after the fact**, using realized changes, so this is a diagnostic, not something known in advance.
- 77.18% = (75.05 − 17.13) / 75.05. 45.27% = (90.80 − 49.69) / 90.80.
- RF's best hour was 3 am (MAE 8.57 MW), and its worst was 6 pm (18.41 MW), around the evening peak.

---

### Slide 17 (hidden, but important): Statistical significance

**On the slide:**

| Comparison | MAE reduction (MW) | 95% CI (MW) |
|---|---|---|
| Hourly RF vs LR | 6.63 | [6.23, 7.02] |
| Hourly RF vs P | 22.70 | [22.10, 23.46] |
| Hourly LR vs P | 16.07 | [15.45, 16.87] |
| Daily RF vs LR | 5.16 | [3.10, 7.21] |
| Daily RF vs P | 10.99 | [7.09, 14.17] |
| Daily LR vs P | 5.83 | [2.66, 8.45] |

5,000 bootstrap repetitions; 18/18 confidence intervals excluded zero; unadjusted p ≈ 0.0002; Holm-adjusted p ≈ 0.0012; primary blocks of 24 hours and 7 days.

**Say:**
> "Are these differences real or luck? We used a paired moving-block bootstrap with 5,000 repetitions. For every comparison, the 95% confidence interval for the MAE reduction is entirely above zero. For example, RF beats LR hourly by 6.6 MW, with an interval from 6.2 to 7.0. That holds for all 18 intervals: the 6 primary comparisons plus sensitivity checks with other block lengths. After Holm correction the p-value is about 0.0012, well below 0.05."

**Understand:**
- **18 = 6 comparisons × 3 block lengths.** Program 40 uses **24, 72 and 168 hours** for hourly and **7, 14 and 28 days** for daily; 24 h and 7 days are the primary ones. The conclusion didn't depend on the block length.
- **Why p ≈ 0.0002?** With 5,000 resamples, the smallest p-value a bootstrap can report is about 1/5,001 ≈ 0.0002. So **no** resample showed the opposite result; the p-value sits at the floor the method can resolve.
- **Holm:** 6 × 0.0002 = 0.0012.
- **Daily intervals are wider** because there are only 359 test days vs 8,746 test hours.
- **Daily RF vs LR [3.10, 7.21]** is the weakest result, but it still clearly excludes zero.

**Likely questions:**
- *Does significance guarantee the same performance in 2026?* No. It's conditional on these fitted models, these observations and the bootstrap assumptions.

---

### Slide 18 (hidden): Model interpretability

**On the slide:** grouped permutation importance (MAE increase, in MW, when a group is shuffled):
- **Hourly RF:** Demand 191.46, Calendar 19.36, Solar 7.93, Temperature 5.06
- **Daily RF:** Temperature 34.72, Demand 33.40, Heating/cooling 11.47, Wind 2.48, Calendar 1.82, Solar 1.73

SHAP top predictors: hourly RF and LR use current demand, then the 1 h demand lag; daily RF uses current baseload, then mean temperature; daily LR uses current baseload, then HDD.

**Say (if asked):**
> "Two interpretability methods on the frozen models. Permutation importance asks how much worse the model gets if we scramble a feature. For hourly RF, scrambling historical demand increases error by 191 MW, so the model relies on it overwhelmingly. For daily RF, temperature is the most important group, slightly ahead of demand. SHAP explains individual predictions; for every model the top driver is current demand or baseload. We verified that SHAP values add up to the predictions. Importance shows reliance, not causation."

**Understand:**
- **Permutation importance:** shuffle one feature group's column, so its relationship with the target breaks, and re-score. The bigger the MAE increase, the more the model relies on that group.
- **SHAP (Lundberg & Lee 2017):** based on Shapley values from game theory. Each prediction = a reference (average) prediction + the sum of each feature's contribution.
- **"SHAP reconstruction verified":** we checked that reference + Σ contributions = the model's prediction. Slide 31 notes the *interventional* SHAP method failed that numerical check for RF, so *tree-path-dependent* SHAP was used.
- **Feature selection vs permutation vs SHAP:** selection asks "does adding it improve accuracy?"; permutation asks "how much does the trained model use it?"; SHAP asks "how did it affect *this* prediction?". These are complementary, not interchangeable (slide 22).

---

## Part 4: Analysis and conclusion (Victor, then Kshitij)

### Slide 19 (hidden): Why Random Forest performed better

**On the slide:** a conceptual U-shaped demand vs temperature curve with a straight line, LR vs RF table, and the line "RF exploited external predictors more effectively; the difference cannot be attributed exclusively to nonlinear capacity." Chart: calendar/solar/temperature improvement RF vs LR (24.31 vs 2.20, 8.44 vs 1.22, 2.94 vs 0.08).

**Say (if asked):**
> "Demand vs temperature is U-shaped. A linear model fits a straight line unless we engineer heating and cooling terms. RF learns thresholds and regimes automatically, and extracts much more value from the same external predictors. For example, calendar features improved RF by 24% but LR by only 2%. We're careful not to say nonlinearity is the only reason, because the models also used different feature sets."

---

### Slide 20 (hidden): Optimization and feature interactions

**On the slide:** the four-stage path, and a chart of **daily RF** average improvement before and after hyperparameter reoptimization: Calendar −0.41 → +3.18; Population −0.58 → +2.48; Solar −1.49 → +0.81; Wind −1.88 → +3.69.

**Say (if asked):**
> "This is the clearest evidence that features and hyperparameters interact. With the demand-only hyperparameters, adding calendar, population, solar or wind made daily RF *worse* on average. After retuning, all four became *helpful*. Wind swung by 5.6 percentage points. If we had done feature selection only once, we'd have wrongly discarded these features. So feature selection should be repeated after tuning."

**Understand:** the early shallow trees (depth 4) couldn't use extra features; adding them only diluted the splits. Deeper trees (depth 15) have room to exploit them.

---

### Slide 21: Scientific analysis: forecasting behaviour

**On the slide:** hourly R² = 0.9913 (historical demand, calendar and solar; RF 32.99% lower MAE than LR); daily R² = 0.9049 (historical baseload and weather; RF 15.24% lower). Chart of RF MAE in moderate vs hot conditions: **hourly 11.95 → 22.12 MW; daily 15.98 → 52.38 MW**. Bullets: extreme heat increases errors; both ML models underestimate on average; daily RF has a larger maximum error than LR; persistence is better during stable demand; daily residual autocorrelation remains. Definitions: moderate = 10–18 °C; hot = hourly ≥ 30 °C, daily preceding-day mean 25–30 °C (only 13 daily observations).

**Say:**
> "Looking deeper at behaviour. Hourly, RF explains 99% of variance; daily, about 90%. But there are clear weak spots. In hot weather RF's error roughly doubles hourly and more than triples daily, though the daily hot group has only 13 days, so treat it carefully. Both ML models underpredict on average, which matters operationally because underprediction means extra balancing. Daily RF's single worst error is larger than LR's. When demand is stable, persistence is very hard to beat. And daily errors still show autocorrelation, meaning some temporal pattern is left unexploited."

**Understand:**
- **Why heat is hard:** hot days are rare in training, the AC response is steep, and **RF can't extrapolate** beyond values seen in training. A record hot day gets predicted like the hottest days it has seen.
- **Residual autocorrelation:** if today's error predicts tomorrow's error, the model is missing a pattern. Hourly RF reduced daily and weekly autocorrelation strongly, but daily RF retained some.
- **Bias detail:** daily RF underpredicts *less* than daily LR, but hourly RF underpredicts slightly *more* than hourly LR.

**Likely questions:**
- *How would you fix heat underprediction?* Add weather forecasts and humidity, use an asymmetric loss that penalizes underprediction more, or use models that extrapolate (for example a hybrid of a linear trend and RF residuals).

---

### Slide 22: Scientific contributions

**On the slide:** eight contribution tiles (local forecasting, dual horizons, multi-source data, systematic optimization, feature-group analysis, scientific error analysis, statistical validation, interpretability) and a table of the three complementary feature methods.

**Say:**
> "Our contributions: a local study for the IESO Ottawa zone; two horizons, including a daily-minimum target that's less studied; five integrated data sources; a systematic RF optimization with an optimized LR benchmark, not a weak one; exhaustive feature-group analysis; error analysis across operating conditions; temporal-dependence-aware statistics; and interpretability. The three feature methods answer different questions. Exhaustive selection says which combinations improve accuracy, permutation importance says how much the fitted model relies on a predictor, and SHAP explains individual predictions. Together they're complementary evidence, and none of them proves causality."

---

### Slide 23: Engineering significance and real-world impact

**On the slide:** 77.18% hourly and 45.27% daily MAE reduction vs persistence during the largest demand changes; six application tiles (scheduling, grid balancing, reserve planning, renewable integration, baseload forecasting, operational risk); disclaimer that savings, reserves, reliability and deployment were not measured.

**Say:**
> "Why should an engineer care? The biggest gains are exactly when they matter: during the largest demand swings, RF cut error by 77% hourly and 45% daily compared with persistence. Better forecasts support scheduling, balancing, reserve planning, renewable integration and minimum-load planning, and knowing *when* errors grow, like in heat waves, helps manage operational risk. To be honest about scope: we did not measure dollar savings, reserve reductions or deployed performance."

**Understand:** the 77%/45% figures come from the hidden slide 16 (largest-change quartile, defined after the fact).

---

### Slide 24: Limitations and future investigations

**On the slide:** a two-column table pairing each limitation with future work.

| Limitation | Plain explanation | Future work |
|---|---|---|
| Sequential optimization, restricted grids | Might miss the global best | Joint feature and hyperparameter search |
| Group-level selection; models used different predictor sets | Coarse; RF vs LR differ in features too | Finer selection; controlled same-feature comparisons |
| Earlier exploratory analysis touched 2025 | Test year not perfectly untouched | Evaluate on a genuinely new year (2026) |
| Geographic mismatch; annual population | One weather station; coarse population | Spatially aligned, finer data |
| No renewable generation or EV data | Couldn't find consistent zonal series | Add measured solar, wind, EV charging |
| Few extreme-weather cases; underprediction | Rare hot days | Extreme-event models; asymmetric loss |
| Data latency not verified | Real-time availability of inputs unknown | Real-time deployment tests |
| Few algorithms; one zone | Generalizability | XGBoost, LSTM, gradient boosting; other IESO zones |
| Remaining temporal dependence; no uncertainty | Point forecasts only | Hybrid persistence/ML; prediction intervals |

**Say:**
> "We want to be transparent. Our optimization is sequential, so it's not guaranteed globally optimal. We selected features by group, and RF and LR ended up with different predictor sets. 2025 had some earlier exploratory use, so a truly fresh year would be stronger. Weather comes from one station and population is annual. We had no renewable or EV data, few extreme-heat cases, and we haven't tested real-time data availability. Future work addresses each: joint optimization, finer data, extreme-event and asymmetric-loss models, more algorithms and zones, and prediction intervals. These limit generalization but don't invalidate the observed results."

**Likely questions:**
- *Which limitation worries you most?* The prior exploratory use of 2025 and the different feature sets. The first affects how pristine the test is; the second means part of RF's advantage could come from features rather than the algorithm. A controlled same-feature comparison would isolate it.

---

### Slide 25: Final conclusion (Kshitij)

**On the slide:** the research question again, then **"Yes — for both forecasting horizons"**: 32.99% lower hourly MAE than LR (final RF MAE 13.47 MW) and 15.24% lower daily MAE than LR (28.67 MW). Four takeaways and a scope caveat.

**Say:**
> "So, back to our question: can an optimized Random Forest forecast Ottawa demand more accurately than an optimized Linear Regression? Yes, for both horizons. Hourly, 33% lower error, at 13.47 MW. Daily baseload, 15% lower error, at 28.67 MW. RF beat LR and persistence on every principal metric, and the gains are statistically supported. Iteratively alternating tuning and feature selection improved RF at every stage, and historical demand remains the foundation. Which features help depends on the horizon, algorithm, hyperparameters and other predictors. RF shows strong potential during rapid demand changes, while extreme weather and underprediction remain challenges. This conclusion applies to our Ottawa dataset and methodology; it's not a claim that RF is universally superior. Thank you, and we're happy to take questions."

---

## Annex (all hidden; use for Q&A)

### Slide 26: Individual contributions
Names, signature lines, and "Joint contributions: research design, literature, data preparation, implementation, evaluation, interpretation and reporting." **Be ready to describe your own role in one or two sentences.**

### Slide 27: References
[1] Gökçe & Duman 2022 (IEEE IISEC); [2] Rawal & Ahmad 2022 (IEEE ICPC2T); [3] Ibrahim et al. 2022 (*Energies*); [4] Magalhães et al. 2024, optimized RF and feature selection (*Energies*); [5] Breiman 2001, Random Forests; [6] Lundberg & Lee 2017, SHAP; [7]–[11] data sources (IESO, ECCC Ottawa Airport station 6106001, StatCan Table 17-10-0148-01, NASA POWER, Python `holidays`); [12] the GitHub repo.

> Note: reference [4] is listed without author names, but slides 4–6 cite it as "Magalhães et al. (2024)". Consider adding the authors for consistency.

### Slide 28: AI-use disclosure
"ChatGPT was used to make some parts of this slide, all info was vetted." The speaker note asks both members to confirm it covers AI use across the whole presentation. **Agree on this with Victor before presenting.** Also consider tidying the wording: "ChatGPT" capitalization, and "slides" or "presentation" instead of "this slide".

### Slide 29: Equations and metrics
- Persistence: ŷ_{t+h} = y_t
- LR: ŷ = β₀ + Σ βⱼ xⱼ
- RF: ŷ = (1/B) Σ_b T_b(x), the average of B trees
- MAE = (1/n) Σ |y − ŷ|; RMSE = √((1/n) Σ (y − ŷ)²); R² = 1 − SS_res / SS_tot; NMAE = 100 × MAE / mean(y)

### Slide 30: Bootstrap and Holm formulas
- H₀: E[dₜ] = 0, where dₜ = |e_A,t| − |e_B,t| (equal expected absolute error).
- Two-sided p = P₀(|T| ≥ |T_obs|).
- Holm: sort the p-values ascending; multiply the smallest by m = 6, the next by 5, and so on; take the cumulative maximum; cap at 1. Reject if adjusted p ≤ 0.05.
- Example: 6 × 0.0002 ≈ 0.0012.

### Slide 31: How the scope evolved from Phase 1
- **Kept:** Ottawa zone, two horizons, LR vs RF, and the 2020–2023 / 2024 / 2025 split.
- **Changed:** Open-Meteo → ECCC station observations plus NASA POWER irradiation; features were *tested* rather than assumed; NMAE replaced MAPE; seasonal naive was dropped (persistence kept).
- **Dropped:** simulated solar/wind farms, residential/industrial allocation, EV charging and a net-load scenario layer. There was no consistent zonal data, and simulations would answer a different question than predicting observed demand.
- **Added:** feature-group experiments, permutation importance and SHAP (tree-path-dependent, after interventional SHAP failed the reconstruction check).

> If asked *"why did you drop the renewable and EV scenarios from Phase 1?"*, this slide is your answer.

### Slide 32: Daily baseload, June 2025 (plot)
- June 24: actual ≈ 1,130 MW; RF ≈ 925, LR ≈ 960. Both miss the sharp jump.
- June 25: actual ≈ 930 MW; RF ≈ 930 (spot on), LR ≈ 1,060, persistence ≈ 1,130 (yesterday's value, one day late).
- Illustrative only. Full-year MAE: RF 28.67 vs LR 33.83.

### Slide 33: Hourly demand, June 2025 (plot)
- Demand ranges from about 660 to 1,780 MW with daily cycles.
- Around June 23, RF underestimates the peak (≈ 1,690 vs ≈ 1,780 MW), the extreme-heat weakness in action.
- All forecasts track the daily cycle; persistence lags one hour behind.

---

## Rapid-fire Q&A cheat sheet

| Question | Short answer |
|---|---|
| Why not random train/test split? | Temporal leakage from autocorrelation; deployment always predicts the future. |
| Why MAE as the criterion? | Interpretable in MW, robust to outliers, operationally meaningful. |
| Why NMAE, not MAPE? | MAPE divides by each value and is unstable; NMAE divides by mean demand. |
| What is baseload here? | The next calendar day's minimum hourly demand. |
| Why EST and not local time? | DST creates skipped and repeated hours that break lags and joins. |
| Why does LR need HDH/CDH? | It turns the U-shaped temperature response into two linear pieces. |
| Why drop temperature when HDH/CDH are present? | T = 18 − HDH + CDH: exact collinearity, no unique OLS solution. |
| Why 128? | 7 optional groups, each in or out: 2⁷. |
| Why alternate tuning and selection? | Best features depend on hyperparameters and vice versa (slide 20). |
| Biggest single optimization gain? | Stage 2, adding external features (hourly 22.29 → 17.35 MW). |
| Is the improvement significant? | Yes: all 18 bootstrap CIs exclude zero; Holm p ≈ 0.0012. |
| Why moving-block bootstrap? | Errors are autocorrelated; blocks keep that dependence. |
| What does p = 0.0002 mean here? | The floor for 5,000 resamples: no resample reversed the result. |
| Where does RF struggle? | Extreme heat (can't extrapolate), underprediction, stable periods where persistence is strong. |
| Most important feature? | Historical (current) demand. Daily RF: temperature is the top group. |
| Does importance imply causality? | No. |
| Is RF always better than LR? | Only for this dataset and methodology; not a universal claim. |
| What would you do next? | Joint optimization, XGBoost/LSTM, weather forecasts, asymmetric loss, prediction intervals, test on 2026. |
