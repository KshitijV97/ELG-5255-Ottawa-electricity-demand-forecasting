# Learning track: Ottawa electricity forecasting from first principles

**Who this is for:** a reader with no assumed Python, probability, statistics or machine-learning background. The goal is to make the project understandable at a whiteboard: what is predicted, which information is available, how a forest makes a prediction, how its error was measured, and what the numbers do—and do not—support.

**How to read it:** work through the chapters in order. Each introduces ideas that later chapters reuse. Small examples are deliberately invented for arithmetic and are labeled illustrative; project figures come from the committed files. Open the named scripts as you go. The [glossary](glossary.html) is a quick reference.

## Reading order

1. The forecasting problem and the two targets
2. Python and tabular data
3. Probability: uncertainty and expectations
4. Statistics: samples, variability and relationships
5. Learning, splits and leakage
6. Measuring forecasts and understanding residuals
7. Decision trees from the ground up
8. Random Forests and their limits
9. Designing features for this project
10. Reconstructing the experiment and its results
11. Interpretation, failure modes and next steps
12. Notation, formulas and reproduction

```mermaid
flowchart LR
    A[Problem and data] --> B[Probability and statistics]
    B --> C[Evaluation and error]
    C --> D[Trees and forests]
    D --> E[Features and results]
```

## 1. The forecasting problem and the two targets

### Power, load and the Ottawa zone

**Electric power** is the rate at which energy is used. A megawatt (MW) is one million watts. Think of a car's speed: speed is a rate, while the distance covered accumulates over time. Similarly, MW measures power; energy over a period is measured in megawatt-hours (MWh). This project reports demand in MW, not an electricity bill or the energy used by one household.

**Load** means demand for electrical power. The model uses the `Ottawa` column of the Independent Electricity System Operator (IESO) zonal demand files. That is the IESO Ottawa demand zone; the files do not establish that it is exactly the city boundary, one utility's customer base, or an individual meter. Forecasts can help system operators and planners anticipate supply and capacity needs. This repository evaluates models; it does not demonstrate that any operator uses them.

A **timestamp** labels a time. A **time series** is a sequence of values indexed by time. A **forecast horizon** is how far ahead the target lies. **Seasonality** is a recurring pattern, such as a weekday/weekend cycle; a **trend** is a longer-term change in level. A **peak** is a high observed value. Holidays may change activity and demand, but a calendar label alone does not tell us its effect.

### Two questions, two answers

The hourly target is demand in the next hour. The daily target is the next day's minimum of its 24 hourly readings, called `Baseload` by the scripts. It is not a separately measured constant background component. Both targets use MW but answer different questions and should be compared separately.

Illustration: if a hypothetical day has hourly readings 700, 750 and 800 MW in a shortened three-hour example, its minimum is 700 MW. Predicting the next hour asks for one next reading; predicting the next day's minimum asks for the smallest reading over the next whole day. A minimum can be high or low even when the daily maximum behaves differently.

The input load files cover 2020–2025. The code aligns IESO hours with fixed Eastern Standard Time (EST); it uses hour labels 1–24. The evaluation constructs a timestamp by adding that hour label to the target date, so hour 24 appears at midnight of the following date. That is an encoding convention, not an extra hour of 2026 test data. The repository does not establish a licence for every source; consult source terms before reuse.

```mermaid
flowchart LR
    A[Past zonal demand] --> B[Features at decision time]
    B --> C[Forecast model]
    C --> D[Next hour or next day minimum]
    D --> E[Compare with later observation]
```

**In the code:** `coding/01_load_ieso.py`, `coding/02_prepare_featuresv1.py`, `coding/03_prepare_baseloadv1.py`, `coding/06_merge_eccc_ieso.py`, `coding/39_final_model_evaluation.py`.

## 2. Python and tabular data

### Reading a script

Python is a programming language. A **variable** is a name attached to a value: `target = "Target_Next_Hour"` names a string, or piece of text. A **list**, such as `["Demand_t", "Month"]`, keeps items in order. A **dictionary**, such as `{"target": "Target_Next_Hour"}`, associates a key with a value. A **function** is a named operation; `len(rows)` calls the function `len` on `rows`. Parentheses hold arguments, the values passed to a function. An **import** makes another module's code available: `import pandas as pd` gives pandas the short name `pd`.

Analogy: a script is a recipe, a function is a reusable recipe step, a variable is a labeled container, and a library is a collection of prepared tools. Python runs the statements in a file, and an error may stop later statements from executing.

### Tables, arrays and missing values

A pandas **DataFrame** is a table with named columns and labeled rows. One row can represent one forecast case; a column is a sequence, or **vector**, such as all temperatures. A NumPy **array** stores values in an indexed numerical structure. A **time index** can organize observations by timestamp. A **join** matches records from two tables on a key such as date and hour. A wrong key or time convention can silently attach the wrong weather to demand.

Example: a load table has `(date, hour, demand)` and a weather table has `(date, hour, temperature)`. Joining on both date and hour places the matching temperature on each load row. Joining on date alone can match each hour to many weather rows, duplicating observations. Think of a key as the address printed on a parcel: a city name alone is not enough to identify one apartment.

A **missing value** means a value was not recorded or cannot be used; it is not automatically zero. **Interpolation** estimates a missing value from neighboring observations. If 100 and 120 surround one missing hourly value, linear interpolation gives 110. This borrows information from the future neighbor, so it is unsuitable as a real-time observation unless that neighbor is already available. The preparation scripts flag imputation and remove affected model rows; later joins and exclusions still deserve auditing.

### Fit and predict

scikit-learn is a Python library of machine-learning tools. `model.fit(X, y)` estimates model rules from feature table `X` and target vector `y`. `model.predict(X_new)` applies the already fitted rules to new rows. Here `X` is a matrix: rows are cases and columns are input features; `y` is one target per case. Fit is like practicing from worked examples; predict is answering a new question without seeing its answer. Fitting again on the test answers would invalidate the test.

**In the code:** `coding/01_load_ieso.py`, `coding/05_prepare_eccc.py`, `coding/06_merge_eccc_ieso.py`, `coding/39_final_model_evaluation.py`.

## 3. Probability: uncertainty and expectations

### Random variables and distributions

A **random variable** represents an uncertain numerical outcome before it is observed. Write the next-hour load as the capital letter Y; a particular observed value is written y. A **distribution** specifies probabilities for possible values or ranges. A probability is between 0 and 1, where 0 means impossible and 1 means certain under the stated model. The probabilities of mutually exclusive possibilities that together cover every outcome sum to 1.

Illustration: suppose tomorrow's simplified load is 800 MW with probability 0.25 and 1,000 MW with probability 0.75. This is a toy distribution, not an Ottawa estimate. A useful analogy is a bag of four equally likely cards: one says 800 and three say 1,000. The distribution describes the bag, not a promise about the next draw.

### Expectation and conditional expectation

The **expectation** E[Y] is a probability-weighted mean. For possible values y₁, …, yₖ with probabilities p₁, …, pₖ, E[Y] = Σᵢ pᵢyᵢ. The symbol Σ means add the indicated terms; i is an index identifying a possibility. In the example, E[Y] = 0.25 × 800 + 0.75 × 1,000 = 950 MW. The expectation need not itself be a possible outcome, just as an average family size can be fractional.

Information changes a distribution. Let X denote available features, and x a particular feature row. The **conditional expectation** E[Y | X = x] is the average outcome under the conditional distribution for that information. For example, suppose the two-card distribution on cold days is 800 or 1,000 MW with equal probability: its conditional mean is 900 MW. This is a hypothetical calculation, not evidence about cold Ottawa days. A weather forecast narrows what you expect to wear; it does not remove uncertainty. Similarly, a load prediction can use known information while future demand remains uncertain.

Under squared-error loss, the conditional mean minimizes expected squared error. Under absolute-error loss, a conditional median—a value with at least half the probability at or below it and at least half at or above it—minimizes expected absolute error; it need not coincide with the mean. The forest is trained using squared-error tree splits by default, while the report prominently evaluates MAE, or mean absolute error. These are related but distinct choices.

**In the code:** `coding/39_final_model_evaluation.py` constructs `X` from selected columns and `y` from the target; the toy probabilities above are explanatory only.

## 4. Statistics: samples, variability and relationships

### Samples, mean and variance

A **population** in statistics means all cases of interest; it is different from the human-population feature in this project. A **sample** is the subset observed. Imagine tasting one spoonful of soup: the spoonful may be representative, but it can miss ingredients settled at the bottom. A year of test data is a sample of possible future conditions, not all possible years.

For n observations y₁, …, yₙ, the sample mean is ȳ = (1/n) Σᵢ₌₁ⁿ yᵢ. An observation's **deviation** is yᵢ − ȳ. The population variance of a random variable is Var(Y) = E[(Y − E[Y])²]. A common sample estimate divides the sum of squared deviations by n − 1; this correction estimates population variance under standard independent sampling assumptions. A descriptive mean squared deviation instead divides by n. **Standard deviation** is the square root of variance and returns to the original units.

Illustration: for 2, 4 and 6 MW, ȳ = 4 MW. Deviations are −2, 0, 2; squared deviations sum to 8 MW². The descriptive variance is 8/3 MW²; the sample variance is 8/2 = 4 MW² and sample standard deviation is 2 MW. Squaring prevents positive and negative deviations from canceling. Time-series observations can be dependent, so independent-sample formulas cannot be blindly used for uncertainty about forecasts.

### Covariance and correlation

For random variables X and Y, covariance is Cov(X,Y) = E[(X − E[X])(Y − E[Y])]. It is positive when above-average values tend to occur together and negative when one tends to be above average while the other is below. Correlation is Corr(X,Y) = Cov(X,Y)/(σₓσᵧ), where σₓ and σᵧ are their standard deviations; it is undefined if either is zero. It rescales linear association to −1 through 1.

Illustration: temperatures [10, 20, 30] and ice-cream sales [1, 2, 3] rise in lockstep and have correlation 1. That alone does not establish that ice cream changes temperature. Both may be affected by season. Correlation is like two clocks whose hands move together: it does not identify which mechanism drives them, and a nonlinear relationship can have small linear correlation.

### Noise, bias and variance

**Noise** is variation not explained by the information and model used; it need not be measurement error. **Prediction bias** here means average predicted minus actual load. A negative bias indicates average underprediction. **Model bias** in the bias–variance trade-off instead describes systematic error from restrictive modeling assumptions. **Model variance** describes how much a fitted prediction changes across possible training samples. These meanings are related but not interchangeable.

Analogy: an archer whose shots cluster away from the center has systematic bias; widely scattered shots show variability. A simple model may consistently miss a curved relationship; an overly flexible model may react strongly to quirks in a particular sample. A single forecast error cannot separate these sources.

**In the code:** `coding/39_final_model_evaluation.py` computes mean bias and errors; `coding/40_final_scientific_error_analysis.py` investigates error patterns.

## 5. Learning, splits and leakage

A **feature** is an input available to a prediction; a **target** is the value to predict. A model learns a function f from historical examples: ŷ = f(x), where x is a feature row and ŷ (y-hat) is the predicted target. **Training** fits the function. **Validation** compares configurations and choices. The **test** assesses a frozen choice on later cases. An untouched test is like an exam whose questions were not used to practice; repeated decisions based on exam answers turn it into practice material.

For time series, random row splits can train on the future and test on the past. Adjacent rows may also share lagged measurements. **Leakage** is information entering a prediction or decision that would not have been available at the stated forecast time. Examples include a target-day weather measurement treated as an earlier forecast, a rolling average that includes the target hour, or choosing features after inspecting test outcomes.

Illustration: a model forecasting Tuesday at Monday night cannot use Tuesday's observed maximum temperature. It may use a Tuesday weather forecast issued by Monday night, provided that forecast was archived and aligned to its issue time. The distinction is like using tomorrow's newspaper to predict today's game: the result looks impressive but cannot be repeated at decision time.

The final script trains on target years 2020–2023, uses 2024 for validation, and evaluates 2025. It checks validation MAE before test evaluation and fits the final models on training rather than refitting on training plus validation. This is a chronological hold-out, not nested cross-validation. An **expanding-window** alternative would repeatedly train on earlier years and validate on the next, within development data; the final test must stay separate. Repeatedly tuning against the same validation year can still overfit that year. The interpretability script later inspects 2025, so subsequent changes chosen from it need a fresh test.

```mermaid
flowchart LR
    A[2020 to 2023 train] --> B[2024 choose settings]
    B --> C[Freeze model]
    C --> D[2025 evaluate]
```

**In the code:** `coding/07_prepare_hourly_model.py`, `coding/13_prepare_daily_model.py`, `coding/33_random_forest_baseline_optimization.py`, `coding/39_final_model_evaluation.py`.

## 6. Measuring forecasts and understanding residuals

### Residuals and baseline comparisons

For case i, let actual load be yᵢ and predicted load be ŷᵢ. The **residual** is eᵢ = yᵢ − ŷᵢ. A positive residual means underprediction. The project's mean bias uses the opposite sign, ŷᵢ − yᵢ, so negative bias means underprediction. A **baseline** is a simple comparison. Persistence predicts the next value as the current value; it is hard to beat at short horizons because neighboring loads are often similar. Linear regression predicts an intercept plus a weighted sum of features, with weights fitted from training data.

A model can look good merely because load changes slowly. Comparing it with persistence is like judging a runner against the speed of a moving walkway: the comparison reveals what the model adds beyond carrying the previous value forward.

### MAE, RMSE, MAPE and R²

Let n be the number of test cases, |eᵢ| the absolute value of a residual, and ȳ the mean of the actual test values. The metrics below use the same test cases for all compared models.

- MAE = (1/n) Σᵢ |eᵢ|. It is the average error magnitude in MW; every additional MW of error contributes equally.
- RMSE = √[(1/n) Σᵢ eᵢ²]. Squaring gives larger errors more influence; the square root returns the result to MW.
- MAPE = (100/n) Σᵢ |eᵢ/yᵢ|%, when every yᵢ is nonzero. It can explode near zero and is undefined at zero.
- sMAPE = (100/n) Σᵢ [2|eᵢ|/(|yᵢ| + |ŷᵢ|)]%, when each denominator is nonzero. Its conventions vary, especially at zero.
- R² = 1 − Σᵢ eᵢ² / Σᵢ(yᵢ − ȳ)², provided the denominator is nonzero. It compares squared error with predicting the actual sample mean; it can be negative.
- This project's NMAE = 100 × MAE / ȳ, not MAPE. It divides one aggregate by another rather than averaging individual percentage errors.

Illustration: actual [100, 200] and predictions [90, 220] MW give residuals [10, −20] MW. MAE = (10 + 20)/2 = 15 MW; RMSE = √[(100 + 400)/2] ≈ 15.81 MW. MAPE = (10% + 10%)/2 = 10%. Actual mean is 150 MW; NMAE = 100 × 15/150 = 10%. The percentages happen to agree here; they generally do not. The squared-error denominator is (100−150)² + (200−150)² = 5,000, so R² = 1 − 500/5,000 = 0.9. These are toy numbers.

### Where averages hide trouble

Plot residuals against time, hour, month and temperature. A cluster of negative residuals would signal overprediction under the actual-minus-predicted convention. Examine high-demand cases separately: underpredicting a peak may matter much more operationally than a small average error. The top-ten peak list is conditional on observed peaks and should not be mistaken for a forecast made before the year began.

A **prediction interval** gives lower and upper bounds intended to contain future outcomes with a stated frequency. **Coverage** is the share of observed targets inside those bounds. For 10 intervals containing 8 outcomes, empirical coverage is 80%; that small sample does not prove long-run coverage. Residual-based intervals require assumptions about future residuals; quantile forests estimate conditional quantiles. The final evaluation does not report intervals or coverage.

**In the code:** `coding/39_final_model_evaluation.py`, `coding/40_final_scientific_error_analysis.py`, `coding/data/processed/final_model_evaluation/`.

## 7. Decision trees from the ground up

### A series of yes/no questions

A regression tree repeatedly partitions training rows by asking questions like “is the most recent demand at most 900 MW?” A **node** is a group of rows; a **split** sends them to two child nodes, and a **leaf** is a final group. A leaf predicts the mean training target of its rows. Think of sorting letters by a sequence of questions about destination, then using the average delivery time in the final pile.

```mermaid
flowchart TD
    A[Recent demand at most 900?] --> B[Yes: lower demand group]
    A --> C[No: higher demand group]
    B --> D[Predict group mean]
    C --> E[Predict group mean]
```

### How a split is selected

For a node containing a set S of targets, define its squared-error impurity as SSE(S) = Σᵢ∈S(yᵢ − ȳₛ)², where ȳₛ is the mean of targets in that node and ∈ means “belongs to.” For a candidate split into left L and right R, the reduction is SSE(S) − SSE(L) − SSE(R). The algorithm searches candidate features and thresholds and greedily chooses a large reduction. **Greedy** means choosing the best immediate step; it does not guarantee the best whole tree. For regression, this is variance reduction; Gini and entropy are classification criteria, not the regression criterion here.

Illustration: ordered targets [2, 4, 8, 10] have mean 6 and SSE 16 + 4 + 4 + 16 = 40. Splitting after the second gives [2, 4] and [8, 10], with means 3 and 9. Each child has SSE 2, total 4, so the reduction is 36. The feature threshold must actually separate those rows; target order alone is not a valid feature.

### Overfitting and controls

An unrestricted tree can isolate a small set of training examples and fit their noise. This is **overfitting**: excellent performance on seen data but worse generalization. Like memorizing answers rather than learning a pattern, a tiny leaf can be brittle when the next case differs. A very shallow tree can underfit and miss useful distinctions.

`max_depth` limits how many levels of splitting occur; `min_samples_split` is the minimum number of rows required before attempting a split; `min_samples_leaf` is the minimum rows in each leaf. For example, with a leaf minimum of 2, a candidate that sends one row to one child is rejected. These controls trade flexibility against stability.

**In the code:** `coding/33_random_forest_baseline_optimization.py`, `coding/data/processed/final_model_evaluation/final_frozen_model_configurations.csv`.

## 8. Random Forests and their limits

### Bootstrap and bagging

A Random Forest averages the predictions of B decision trees. A **bootstrap sample** draws n training rows with replacement from the n original rows: a row can appear multiple times and another may not appear. For original rows [A, B, C, D], one possible sample is [A, A, C, D]. **Bagging** means bootstrap aggregating: fit a model to each resample, then average their predictions. Each tree gets a slightly different view of the data, like asking several judges who saw different selections of examples.

A second source of diversity is **random feature subsampling**: at each split, the algorithm considers a random subset of candidate features, governed by `max_features`. Trees still use greedy splits on the candidates. If every tree makes exactly the same error, averaging cannot remove it; diversity matters.

### Why averaging helps

Let each tree's error have variance σ², and let the correlation between any two tree errors be ρ. Under those equal-variance and equal-correlation assumptions, the average of B trees has variance:

Var(mean error) = ρσ² + (1 − ρ)σ²/B.

For example, if σ² = 100 MW², ρ = 0.2 and B = 10, the variance is 20 + 8 = 28 MW². If ρ = 1 it stays 100 no matter how many trees are averaged. This is a simplified model of dependence, not a measured value for this project. It explains why adding trees reduces the independent part of variation but not shared error or systematic bias.

### Out-of-bag and settings

A row not selected in a tree's bootstrap sample is **out of bag** for that tree. An out-of-bag estimate predicts that row using only trees that omitted it. It saves a separate random validation split, but those trees can still have trained on later timestamps; it does not replace a future-period time-series test.

`n_estimators` is the number of trees; `max_features` controls candidates at each split; `max_depth`, `min_samples_leaf`, and `min_samples_split` control tree size; `bootstrap` determines whether sampling with replacement is used. The frozen hourly forest uses 300 trees, 5 candidate features, unlimited depth, minimum leaf 1 and minimum split 2. The daily forest uses 300 trees, 3 candidate features, depth 15, minimum leaf 1 and minimum split 2. The script leaves `bootstrap` at the library default and sets `random_state` to 42 for reproducibility; library versions are not pinned.

### A forest cannot predict a new extreme

A regression leaf predicts an average of training targets; averaging those leaf predictions keeps the forest's output within the overall range of training targets. This does not mean it ignores new feature values, but it cannot extrapolate beyond the training target range. Think of mixing paint colors: averaging shades already in the box cannot create a value outside their numeric range. Unprecedented load or temperature extremes can therefore cause substantial underprediction.

**In the code:** `coding/39_final_model_evaluation.py`, `coding/data/processed/final_model_evaluation/final_frozen_model_configurations.csv`.

## 9. Designing features for this project

### The information available at prediction time

Feature engineering turns raw records into columns usable by a model. Every column should answer: what does it measure, when was it known, and can it be reproduced for future predictions? A model can learn a statistical relationship from a feature that is not operationally available.

A **lag** is an earlier value. If yₜ is load at time t, lag 1 is yₜ₋₁; lag 24 is yₜ₋₂₄. The hourly forest uses current demand and lags of 1, 24 and 168 hours, representing recent, daily and weekly history. The daily forest uses current daily minimum and values 1 and 7 days earlier. A **rolling mean** of the previous k values would be (1/k)Σⱼ₌₁ᵏ yₜ₋ⱼ; the index j starts at 1 to exclude the target at t. The frozen feature lists do not include rolling means. If a row is missing, shifting by rows can differ from shifting by actual hours, so continuity matters.

Illustration from a committed hourly test row: current demand is 942 MW, demand one hour earlier is 974 MW, current temperature is 1.5 °C, and the next-hour target is 897 MW. The lagged demand and target play different roles; revealing 897 to the model before prediction would be leakage. This is an example row, not an error statistic.

### Calendar, weather and other signals

Target hour, day of week, month and weekend encode recurring human routines. The daily forest also includes holiday and population; the hourly forest does not include holiday in its frozen feature list. Calendar values may be known ahead, while holiday definitions and population revisions should be versioned to what was known at the decision time. A model can treat neighboring hour labels 1 and 24 as far apart; cyclic encodings can use sin(2πh/24) and cos(2πh/24), where h is hour and π is the circle constant. The final forests do not use those encodings or Fourier terms.

Hourly features include observed temperature and lagged solar radiation; daily features include previous-day mean/min/max temperature, solar summaries, wind summaries and heating/cooling degree days. Using base temperature 18 °C, a heating degree value is max(18 − T, 0) and a cooling degree value is max(T − 18, 0), where T is the relevant temperature. At 12 °C the heating value is 6 and cooling is 0; at 23 °C they are 0 and 5. This threshold is a modeling convention, not a physical switch in every building. For daily HDD and CDD the script uses daily mean temperature. Frozen forest lists contain no humidity, cloud or precipitation columns.

Observed weather is not a weather forecast. The daily weather is joined on the feature date, while the daily target is the next day. The hourly weather alignment and publication timing also need to be checked against the intended decision time. This is a retrospective evaluation with historical measurements, not a demonstrated live operational system. Interpolated data and missingness need special care: the scripts exclude rows affected by selected flags and missing inputs, leaving gaps in the reported evaluation.

**In the code:** `coding/02_prepare_featuresv1.py`, `coding/03_prepare_baseloadv1.py`, `coding/11_prepare_daily_weather.py`, `coding/12_merge_daily_baseload_weather.py`, `coding/28_prepare_heating_cooling_features.py`, `coding/data/processed/final_model_evaluation/final_frozen_model_configurations.csv`.

## 10. Reconstructing the experiment and its results

### Training, validation and test

The script compares persistence, ordinary linear regression and Random Forest. The model configuration and feature lists were chosen using 2024 validation; the final script fits on 2020–2023 and checks the 2024 MAE before evaluating the 2025 test. The row counts are not the full calendar: hourly test has 8,746 retained observations and daily test has 359. Consequently the metrics describe retained rows, not all hours or days.

| 2025 target and model | MAE (MW) | RMSE (MW) | R² |
| --- | --- | --- | --- |
| Hourly forest | 13.47 | 17.84 | 0.9913 |
| Hourly linear regression | 20.10 | 26.38 | 0.9810 |
| Hourly persistence | 36.17 | 45.02 | 0.9447 |
| Daily forest | 28.67 | 38.69 | 0.9049 |
| Daily linear regression | 33.83 | 44.49 | 0.8743 |
| Daily persistence | 39.65 | 53.82 | 0.8160 |

The hourly forest's MAE is about 22.70 MW lower than persistence on these rows; the daily forest's is about 10.99 MW lower. The table does not mean that every forecast beats persistence or that this difference will recur in every year. For the 2024 validation period, hourly forest MAE was 14.34 MW and daily forest MAE was 26.97 MW. Those are validation results, not another untouched test.

### Peaks and uncertainty

The results page calculates peak misses directly from committed predictions. In the hourly test, the highest retained observed load is 1,780 MW and the forest predicted approximately 1,681.17 MW, an error of −98.83 MW using prediction minus actual. The retained daily target is a daily minimum, so its highest value is a peak of minima, not the system's annual hourly peak. These figures illustrate why good average error cannot guarantee accurate extremes.

Calendar, pandemic disruptions, policy changes, unusual weather and data revisions are plausible reasons a future period might differ. The committed experiment does not establish which caused any particular miss. No prediction intervals are reported.

**In the code:** `coding/data/processed/final_model_evaluation/final_model_evaluation_results.csv`, `hourly_test_2025_predictions.csv`, `daily_test_2025_predictions.csv` in the same directory, `coding/39_final_model_evaluation.py`.

## 11. Interpretation, failure modes and next steps

### Importance is not causation

**Impurity importance** adds up improvements from a feature's training splits. It can favor variables with many possible split points. **Permutation importance** shuffles a feature and measures the resulting change in error; a large increase suggests the fitted model relied on that feature for those rows. If correlated inputs substitute for each other, individual shuffling can understate their combined contribution. Shuffling also breaks relationships and can create unrealistic rows. A negative value can occur when shuffling happens to improve error; it is not proof a feature helps or harms consumption.

Analogy: removing one road from a map can reveal whether drivers use it, but it does not prove that the road caused people to travel. If a parallel road remains, removing either alone understates their joint role. In the committed hourly forest interpretation, current demand has the largest individual permutation importance; for the daily forest, current baseload is largest. This describes fitted-model behavior on the 2025 evaluation, not causal effects on electricity use.

The interpretability script also produces SHAP values and SHAP dependence plots. A SHAP value allocates a model prediction's difference from a reference across features according to a chosen explanatory setup; a dependence plot compares a feature's value with its contribution. Correlated features and background choices affect interpretation. A SHAP contribution is not an intervention or causal effect. The existing dependence plots are not a claim of partial dependence or a measurement of what would happen if temperature were changed.

### What a stronger follow-up would require

A future operational evaluation would archive weather forecasts with issue times, define precisely when demand readings become available, preserve data revisions, and evaluate rolling-origin forecasts after each information cutoff. A fresh later test is needed after decisions based on 2025 interpretation. Test intervals for coverage and check errors in extreme temperatures, holidays and abrupt changes. Compare with seasonal naive baselines where appropriate. These are proposals, not results already established by the repository.

**In the code:** `coding/41_final_model_interpretability.py`, `coding/data/processed/final_model_interpretability/permutation_importance.csv`, `coding/data/processed/final_model_interpretability/shap_importance.csv`.

## 12. Notation, formulas and reproduction

| Symbol | Meaning |
| --- | --- |
| t, i, j, n | Time, observation index, summation index, number of cases |
| X, x, Y, y | Random feature vector, one feature row, random target, observed target |
| ŷᵢ, eᵢ, ȳ | Prediction, actual minus prediction, mean actual value |
| E, Var, Cov, Corr | Expectation, variance, covariance and correlation |
| σ², ρ, B | Tree error variance, pairwise correlation, tree count |
| Σ, √, ∈ | Sum, square root, membership |

**Formula sheet:** E[Y] = Σᵢpᵢyᵢ; Var(Y) = E[(Y − E[Y])²]; Cov(X,Y) = E[(X − E[X])(Y − E[Y])]; Corr(X,Y) = Cov(X,Y)/(σₓσᵧ). MAE = Σᵢ|yᵢ − ŷᵢ|/n; RMSE = √[Σᵢ(yᵢ − ŷᵢ)²/n]; R² = 1 − Σᵢ(yᵢ − ŷᵢ)²/Σᵢ(yᵢ − ȳ)²; MAPE and sMAPE are in chapter 6. Under the equal-variance and equal-correlation assumptions, Var(mean tree error) = ρσ² + (1 − ρ)σ²/B.

**Reproduce the website:** from the repository root, run `python3 scripts/export_results.py` and `python3 scripts/build_site.py`. These read the committed prediction and interpretation tables; they do not train models. To refit, `python3 coding/39_final_model_evaluation.py` requires pandas, NumPy, matplotlib, scikit-learn and joblib and overwrites its output files. Versions are not pinned, so exact reproduction is not guaranteed. Interpretability additionally uses SHAP. Do not download source data without checking permissions and terms. The [previous short pathway](learning-pathway-original.md) is preserved as an appendix.

**In the code:** `scripts/export_results.py`, `scripts/build_site.py`, `coding/39_final_model_evaluation.py`, `coding/data/processed/final_model_evaluation/`, `coding/data/processed/final_model_interpretability/`.
