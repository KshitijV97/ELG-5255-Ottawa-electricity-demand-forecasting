# Glossary: load forecasting and machine learning

Use this reference alongside the [learning track](learning.html). Each entry points to its first substantial explanation by chapter number.

## A–C

**Absolute error** — Size of a residual without regard to sign; chapter 6.

**Baseline** — Simple comparison model, such as persistence; chapter 6.

**Baseload** — In this repository, a day's minimum hourly demand, not a separately metered component; chapter 1.

**Bias** — Systematic prediction error, or a model's restrictive tendency, depending on context; chapter 4.

**Bootstrap** — Sampling with replacement to form a training sample for a tree; chapter 8.

**Calendar feature** — Input describing a time or date, such as month or weekend; chapter 9.

**Conditional expectation** — Mean outcome given specified information; chapter 3.

**Correlation** — Standardized linear association, not proof of causation; chapter 4.

**Covariance** — Measure of how deviations of two variables vary together; chapter 4.

**Coverage** — Fraction of targets falling inside prediction intervals; chapter 6.

**Cross-validation** — Repeated training and validation across multiple splits; for time series the order must respect time; chapter 5.

## D–L

**DataFrame** — pandas table with rows and named columns; chapter 2.

**Decision tree** — Model that recursively partitions rows using questions; chapter 7.

**Degree day** — Temperature-derived measure of distance above or below a reference; chapter 9.

**Distribution** — Description of probabilities of possible outcomes; chapter 3.

**Expectation** — Probability-weighted mean; chapter 3.

**Feature** — Input column used to make a prediction; chapter 5.

**Fit** — Learn model parameters or rules from data; chapter 2.

**Forecast horizon** — Time between the decision and the target; chapter 1.

**Impurity** — Measure of variation within a tree node that a split seeks to reduce; chapter 7.

**Imputation** — Filling in a missing value with an estimate; chapter 2.

**Lag** — Earlier value used as an input; chapter 9.

**Leakage** — Using information unavailable at the decision time, or letting evaluation information influence model selection; chapter 5.

**Leaf** — Terminal tree node whose training targets determine its prediction; chapter 7.

**Linear regression** — Model predicting a weighted sum of features and an intercept; chapter 6.

**Load** — Demand for electrical power, here measured in MW; chapter 1.

## M–R

**MAE** — Mean absolute error, the average size of a residual; chapter 6.

**MAPE** — Mean absolute percentage error, sensitive to actual values near zero; chapter 6.

**MW / MWh** — Megawatt measures power; megawatt-hour measures energy; chapter 1.

**NMAE** — Here, MAE divided by mean actual load, expressed as a percentage; chapter 6.

**Noise** — Variation not explained by the chosen information and model; chapter 4.

**Out-of-bag error** — Evaluation using trees whose bootstrap sample omitted the evaluated row; chapter 8.

**Overfitting** — Learning details of training data that do not generalize; chapter 7.

**Peak** — A high observed demand value; chapter 1.

**Permutation importance** — Change in model error after shuffling an input; chapter 11.

**Persistence** — Baseline predicting the next value as the current value; chapter 6.

**Prediction interval** — A lower and upper bound intended to contain a future outcome at a specified frequency; chapter 6.

**Random Forest** — Average of decision trees trained with randomization; chapter 8.

**Residual** — Actual minus predicted value in this project; chapter 6.

**RMSE** — Root mean squared error, which gives large errors more influence than MAE; chapter 6.

**R²** — Comparison of squared forecast errors with using the actual sample mean; chapter 6.

## S–Z

**Sample** — Observed subset of cases of interest; chapter 4.

**Seasonality** — Pattern recurring at a characteristic interval; chapter 1.

**SHAP value** — Feature attribution of a model prediction under a specified explanation method; chapter 11.

**Standard deviation** — Square root of variance, expressed in the original units; chapter 4.

**Target** — Quantity the model is asked to predict; chapter 5.

**Test set** — Held-out cases used to assess a frozen model; chapter 5.

**Time series** — Values indexed by time; chapter 1.

**Training set** — Cases used to fit a model; chapter 5.

**Validation set** — Cases used to compare and choose model settings; chapter 5.

**Variance** — Expected squared deviation from a mean, or a sample-based estimate; chapter 4.

**Weather forecast versus observation** — A forecast is issued before the weather occurs; an observation is measured later or as it occurs; chapter 9.

## Terms used in the defense

**Ablation** means removing an input or group, refitting, and comparing scores. Chapter 10 holds the other group choices fixed.

**Autocorrelation** measures association between a series and its own earlier values. Chapter 11 compares residuals at matched clock times.

**Confidence interval** describes uncertainty in an estimated quantity under a sampling procedure. Here that quantity is a difference in mean errors.

**Design matrix and rank** describe the table of numeric regression inputs and the number of linearly independent column directions. The temperature identity in chapter 9 explains a rank deficiency.

**Interaction** means that the effect of a predictor depends on another input's value. Splitting on hour only within a hot-weather branch is an example.

**Moving-block bootstrap** resamples consecutive runs to preserve short-range dependence. Chapter 11 uses it to compare frozen models.

**Quantile** is an ordered cutoff in a distribution. The 95th percentile of absolute error describes the upper tail in chapter 10.

**Regime change** means the relationship learned in one period can change in a later one. A single test year samples only the conditions it contains.

**Where this lives:** `docs/learning-pathway.md`, `coding/39_final_model_evaluation.py`.
