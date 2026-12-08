# How it was built: forecasting Ottawa electricity demand

**Who this is for:** a reader with no assumed Python, probability, statistics or machine-learning background. By the end you should be able to explain the project in your own words: what is predicted, which information is available, how a forest makes a prediction, how its error was measured, and what the numbers do—and do not—support.

**How to read it:** the chapters build on each other, so reading them in order works best. Small examples are deliberately invented for arithmetic and are labeled illustrative; project figures come from the committed files. Each chapter names the scripts behind it if you want to see the code. The [glossary](glossary.html) is a quick reference.

**The project in brief.** The project forecasts two quantities for the IESO Ottawa zone: demand in the next hour, and the lowest hourly demand of the next day. Simply copying the latest observation (persistence) is a surprisingly strong reference. On the retained 2025 hours, that reference missed by 36.17 MW on average; the Random Forest reduced the miss to 13.47 MW. Average error is not the whole story: at the highest observed test load, the forest undershot by 98.83 MW. Chapters 1–9 explain the ideas needed to follow this comparison, and chapters 10–12 show how it was measured and where its limits lie.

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

### Put the forecast on a clock

Let $L_t$ be the zonal demand for the hour ending at time $t$, in MW. Let $L_{d,h}$ be the reading labeled hour $h$ of IESO date $d$. The two supervised targets are

$$
Y_t^{\mathrm{hour}}=L_{t+1}, \qquad
B_d=\min_{1\le h\le24}L_{d,h}, \qquad Y_d^{\mathrm{day}}=B_{d+1}.
$$

> **In plain English.** The hourly target is simply the demand one hour from now. The daily target takes tomorrow's 24 hourly readings and keeps the smallest one. The day's minimum $B_d$ is defined first, and the daily target is that minimum for the following day.
>
> - $Y_t^{\mathrm{hour}}$: the hourly target, in MW, for a forecast made at time $t$. "hour" is a label, not a number.
> - $L_t$, $L_{t+1}$: Ottawa zonal demand (MW) for the hour ending at time $t$, and for the next hour.
> - $L_{d,h}$: demand (MW) in hour $h$ of date $d$.
> - $d$: a calendar date (IESO day); $d+1$ is the next day.
> - $h$: hour of the day, from 1 to 24.
> - $B_d$: the minimum hourly demand on day $d$ (called "Baseload" in the scripts).
> - $\min_{1\le h\le24}$: "take the smallest value as $h$ runs from 1 to 24".
> - $Y_d^{\mathrm{day}}$: the daily target, in MW, for a forecast made at the end of day $d$.

For the hourly model, the forecast origin is the end of hour $t$. For the daily model, forming $B_d$ requires the last hour of day $d$ to have arrived. Could the same setup deliver a next-day minimum at noon? Not as built: it needs that last reading of day $d$. Moving the issue time to noon would require reconstructing every daily predictor as it stood at noon and retesting the resulting task. Knowing tomorrow's date is harmless. Knowing today's full-day minimum six hours before the day ends would change the experiment.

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

### How the proposal became this experiment

The final report gives a specific reason for narrowing the scope. The proposal contemplated simulated wind and solar farms, residential and industrial allocation, EV charging and net-load scenarios. The authors could not identify measured generation and charging series with consistent zonal coverage and resolution. Subtracting a hypothetical solar farm from measured demand would estimate a scenario under assumed capacity and output. Scoring that scenario against the original demand series would give the wrong answer to the original forecasting question.

The proposal's Open-Meteo inputs gave way to ECCC station observations and NASA POWER irradiation. Irradiation measures sunlight reaching a surface. Converting it to zonal PV generation would also require installed capacity, orientation, efficiency and availability. The final pipeline uses irradiation as an input. The report documents the source substitution but supplies no head-to-head weather-provider score. Likewise it discusses LSTM and boosting as future comparisons. The available leaderboard supports a ranking among three implemented approaches. A claim about the best algorithm for Ottawa generally would require more competitors, including seasonal persistence, on the same timestamps.

[Project report, “Evolution of Research Scope from Phase 1”](https://github.com/KshitijV97/ELG-5255-Ottawa-electricity-demand-forecasting/blob/main/ELG5255_Research_V4.docx).

## 2. Python and tabular data

### Reading a script

Python is a programming language. A **variable** is a name attached to a value: `target = "Target_Next_Hour"` names a string, or piece of text. A **list**, such as `["Demand_t", "Month"]`, keeps items in order. A **dictionary**, such as `{"target": "Target_Next_Hour"}`, associates a key with a value. A **function** is a named operation; `len(rows)` calls the function `len` on `rows`. Parentheses hold arguments, the values passed to a function. An **import** makes another module's code available: `import pandas as pd` gives pandas the short name `pd`.

Analogy: a script is a recipe, a function is a reusable recipe step, a variable is a labeled container, and a library is a collection of prepared tools. Python runs the statements in a file, and an error may stop later statements from executing.

### Tables, arrays and missing values

A pandas **DataFrame** is a table with named columns and labeled rows. One row can represent one forecast case; a column is a sequence, or **vector**, such as all temperatures. A NumPy **array** stores values in an indexed numerical structure. A **time index** can organize observations by timestamp. A **join** matches records from two tables on a key such as date and hour. A wrong key or time convention can silently attach the wrong weather to demand.

Example: a load table has `(date, hour, demand)` and a weather table has `(date, hour, temperature)`. Joining on both date and hour places the matching temperature on each load row. Joining on date alone can match each hour to many weather rows, duplicating observations. Think of a key as the address printed on a parcel: a city name alone is not enough to identify one apartment.

A **missing value** means a value was not recorded or cannot be used; it is not automatically zero. **Interpolation** estimates a missing value from neighboring observations. If 100 and 120 surround one missing hourly value, linear interpolation gives 110. This borrows information from the future neighbor, so it is unsuitable as a real-time observation unless that neighbor is already available. The preparation scripts flag imputation and remove affected model rows; later joins and exclusions still deserve auditing.

### Follow one join across New Year's Eve

Start with the first hourly test feature row. Its IESO source date is December 31, 2024. Hour-ending 24 places the origin at January 1, 2025, 00:00 fixed EST. Script 06 joins the airport temperature to this **origin** timestamp and requests a one-to-one match. Script 25 subtracts five hours from the NASA POWER UTC timestamps to get the project's fixed EST convention. Applying Toronto's summer daylight-saving offset to just one source would align different physical hours for part of the year.

At that origin, the model has demand history $[942,974,943,1036]$ MW in the order current, one hour back, one day back, one week back. Temperature is $1.5^\circ\mathrm C$. Target hour is 1, weekday code is 2, month is 1 and the weekend flag is zero. All three selected solar lags are zero. The row also contains a holiday flag and wind speed. The hourly forest reads only the twelve columns in its frozen configuration. So a column appearing in the CSV does not by itself mean it affected this prediction.

At 01:00 the observed answer is 897 MW. The persistence, linear and forest forecasts were 942.00, 928.52 and 900.58 MW respectively. The forest's signed residual is $897-900.58=-3.58$ MW. On the **next** row, persistence predicts 897 against 880, while the forest predicts 862.72. Persistence wins that hour by 0.28 MW of absolute error. These two cases are worth remembering when reading the annual leaderboard in chapter 10.

Sources: [hourly features](https://github.com/KshitijV97/ELG-5255-Ottawa-electricity-demand-forecasting/blob/main/coding/data/processed/hourly_test_population_holidays_solar_hc_wind.csv) and [saved forecasts](https://github.com/KshitijV97/ELG-5255-Ottawa-electricity-demand-forecasting/blob/main/coding/data/processed/final_model_evaluation/hourly_test_2025_predictions.csv).

### Fit and predict

scikit-learn is a Python library of machine-learning tools. `model.fit(X, y)` estimates model rules from feature table `X` and target vector `y`. `model.predict(X_new)` applies the already fitted rules to new rows. Here `X` is a matrix: rows are cases and columns are input features; `y` is one target per case. Fit is like practicing from worked examples; predict is answering a new question without seeing its answer. Fitting again on the test answers would invalidate the test.

**In the code:** `coding/01_load_ieso.py`, `coding/05_prepare_eccc.py`, `coding/06_merge_eccc_ieso.py`, `coding/39_final_model_evaluation.py`.

## 3. Probability: uncertainty and expectations

### Random variables and distributions

A **random variable** represents an uncertain numerical outcome before it is observed. Write the next-hour load as the capital letter Y; a particular observed value is written y. A **distribution** specifies probabilities for possible values or ranges. A probability is between 0 and 1, where 0 means impossible and 1 means certain under the stated model. The probabilities of mutually exclusive possibilities that together cover every outcome sum to 1.

Illustration: suppose tomorrow's simplified load is 800 MW with probability 0.25 and 1,000 MW with probability 0.75. This is a toy distribution, not an Ottawa estimate. A useful analogy is a bag of four equally likely cards: one says 800 and three say 1,000. The distribution describes the bag, not a promise about the next draw.

### Expectation and conditional expectation

Treat the four cards as four equally likely outcomes. The expected reading balances them like weights on a ruler.

$$
\mu=\mathbb E[Y]=\sum_{j=1}^{k}p_j y_j
       =\tfrac14(800)+\tfrac34(1000)=950\ \mathrm{MW}.
$$

> **In plain English.** The expected load is each possible load multiplied by how likely it is, added up. Here a quarter of the cards read 800 MW and three quarters read 1000 MW, so the average is 950 MW.
>
> - $\mu$: the expected (long-run average) load, in MW.
> - $\mathbb E[\cdot]$: the expectation operator, the probability-weighted average of what is inside the brackets.
> - $Y$: the load, treated as a random quantity.
> - $y_j$: the $j$-th possible load value; $p_j$: its probability.
> - $k$: the number of possible values (2 here); $\sum_{j=1}^{k}$: add the terms for $j=1,\dots,k$.
> - $\tfrac14(800)+\tfrac34(1000)$: the same sum with the numbers filled in.

Here $p_j$ is the probability assigned to the possible load $y_j$. Knowing that the hour is cold changes which historical cases you compare. Write $\mu(x)=\mathbb E[Y\mid X=x]$ for the mean after conditioning on feature values $x$. If the two loads were equally likely under those conditions, the mean would become 900 MW. Both distributions in this example are illustrative.

**Why does a leaf predict a mean?** Choose a single forecast $a$ for all cases that reach the leaf. Under squared loss the expected penalty can be expanded around the conditional mean.

$$
\mathbb E[(Y-a)^2\mid X=x]
=\operatorname{Var}(Y\mid X=x)+(\mu(x)-a)^2.
$$

> **In plain English.** If you must announce one forecast $a$ for every case in a group, your average squared error equals the group's natural spread plus the squared distance between $a$ and the group's true mean. Only the second part depends on your choice, so the best squared-error forecast is the mean.
>
> - $\mathbb E[\cdot\mid X=x]$: average over cases whose features equal $x$.
> - $Y$: the load; $X$: the feature values; $x$: one particular set of feature values (the group reaching a leaf).
> - $a$: the single forecast announced for that group, in MW.
> - $(Y-a)^2$: squared error of that forecast, in MW².
> - $\operatorname{Var}(Y\mid X=x)$: the variance of load within the group, which no choice of $a$ can reduce.
> - $\mu(x)=\mathbb E[Y\mid X=x]$: the group's mean load, so $(\mu(x)-a)^2$ is the penalty for being off the mean.

The cross term vanishes because the average of $Y-\mu(x)$ within the group is zero. You cannot change the first term by moving $a$. Choosing $a=\mu(x)$ makes the second term zero. For the original four cards, predicting 950 costs an average of 7,500 MW². Predicting 1,000 costs 10,000 MW². Now score the same decisions by absolute loss. Their costs are respectively 75 and 50 MW. A **median**, the value crossing the halfway point in ordered observations, minimizes absolute loss. The forest fits mean-valued leaves and the project selects configurations by their validation MAE. Fitting an individual tree and choosing a forecasting procedure answer different optimization questions.

**In the code:** `coding/39_final_model_evaluation.py` constructs `X` from selected columns and `y` from the target; the toy probabilities above are explanatory only.

## 4. Statistics: samples, variability and relationships

### Samples, mean and variance

A **population** in statistics means all cases of interest; it is different from the human-population feature in this project. A **sample** is the subset observed. Imagine tasting one spoonful of soup: the spoonful may be representative, but it can miss ingredients settled at the bottom. A year of test data is a sample of possible future conditions, not all possible years.

For $n$ observations, the sample mean $\bar y$ estimates the population mean $\mu$. The sample variance $s^2$ estimates the population variance $\sigma^2$ under independent, identically distributed sampling.

$$
\bar y=\frac{1}{n}\sum_{i=1}^{n}y_i,\qquad
s^2=\frac{1}{n-1}\sum_{i=1}^{n}(y_i-\bar y)^2,\qquad
\sigma^2=\mathbb E[(Y-\mu)^2].
$$

> **In plain English.** The sample mean is the ordinary average. The sample variance is the average squared distance from that mean, dividing by $n-1$ instead of $n$ to correct for having estimated the mean from the same data. The population variance is the same idea applied to the whole population.
>
> - $n$: number of observations; $i$: the index of one observation.
> - $y_i$: the $i$-th observed value; $\bar y$: their mean ("y-bar").
> - $s^2$: sample variance, in squared units (MW²); $\sum_{i=1}^{n}$ adds over all observations.
> - $\sigma^2$: population variance; $\mu$: population mean; $Y$: the random value; $\mathbb E$: expectation.

Once you fit the mean, the deviations must sum to zero. Knowing all but one therefore determines the last. This explains the one lost degree of freedom. To describe the spread of the observed values themselves, divide their squared deviations by $n$. Taking the square root restores the original units.

Illustration: for 2, 4 and 6 MW, ȳ = 4 MW. Deviations are −2, 0, 2; squared deviations sum to 8 MW². The descriptive variance is 8/3 MW²; the sample variance is 8/2 = 4 MW² and sample standard deviation is 2 MW. Squaring prevents positive and negative deviations from canceling. Time-series observations can be dependent, so independent-sample formulas cannot be blindly used for uncertainty about forecasts.

### Covariance and correlation

For random variables X and Y, covariance is $\operatorname{Cov}(X,Y)=\mathbb E[(X-\mathbb E[X])(Y-\mathbb E[Y])]$. It is positive when above-average values tend to occur together and negative when one tends to be above average while the other is below. Correlation is $\operatorname{Corr}(X,Y)=\operatorname{Cov}(X,Y)/(\sigma_X\sigma_Y)$, where σₓ and σᵧ are their standard deviations; it is undefined if either is zero. It rescales linear association to −1 through 1.

Illustration: temperatures [10, 20, 30] and ice-cream sales [1, 2, 3] rise in lockstep and have correlation 1. That alone does not establish that ice cream changes temperature. Both may be affected by season. Correlation is like two clocks whose hands move together: it does not identify which mechanism drives them, and a nonlinear relationship can have small linear correlation.

For the three paired observations above, the centered temperatures are $(-10,0,10)$ and the centered sales are $(-1,0,1)$. Pairwise products sum to 20. Dividing by $3-1$ gives sample covariance 10 in temperature-times-sales units. The sample standard deviations are 10 and 1, so the units cancel in the correlation.

$$
s_{xy}=\frac{\sum_{i=1}^{n}(x_i-\bar x)(y_i-\bar y)}{n-1},
\qquad r=\frac{s_{xy}}{s_xs_y}.
$$

> **In plain English.** Covariance multiplies, for each pair, how far $x$ is above or below its average by how far $y$ is above or below its average, and averages the products. Correlation divides by both standard deviations so the result is unit-free and lies between −1 and 1.
>
> - $x_i$, $y_i$: the $i$-th paired observations of two quantities (for example temperature and sales); $\bar x$, $\bar y$: their means.
> - $n$: number of pairs; $s_{xy}$: sample covariance, in units of $x$ times units of $y$.
> - $s_x$, $s_y$: sample standard deviations of $x$ and $y$.
> - $r$: sample correlation coefficient.

Replacing Celsius with Fahrenheit multiplies the centered temperatures and their standard deviation by the same positive factor. Covariance changes scale while correlation stays the same. For load, a different trap is a U-shaped temperature response. High demand on both hot and cold days can yield weak linear correlation even when temperature is highly informative.

### Noise, bias and variance

**Noise** is variation not explained by the information and model used; it need not be measurement error. **Prediction bias** here means average predicted minus actual load. A negative bias indicates average underprediction. **Model bias** in the bias–variance trade-off instead describes systematic error from restrictive modeling assumptions. **Model variance** describes how much a fitted prediction changes across possible training samples. These meanings are related but not interchangeable.

Analogy: an archer whose shots cluster away from the center has systematic bias; widely scattered shots show variability. A simple model may consistently miss a curved relationship; an overly flexible model may react strongly to quirks in a particular sample. A single forecast error cannot separate these sources.

**In the code:** `coding/39_final_model_evaluation.py` computes mean bias and errors; `coding/40_final_scientific_error_analysis.py` investigates error patterns.

**In the live forecast:** the stepped-forward forest showed a prediction bias of about −20 MW (too low) in 2025, because demand has grown since the 2020–2023 training years and a random forest cannot forecast above the values it was trained on. The live job adds back the forest's median miss at each distance ahead, measured on 2024. In steps: replay the forest from each midnight of 2024 out to 72 hours; record every miss (forecast − actual); group the misses by hours ahead k; set correction_k = −median of group k; publish model forecast_k + correction_k. At 24 hours ahead, for example, the median miss was −21.0 MW, so 21.0 MW is added. On 2025 that cut the average miss from 41.0 to 37.3 MW and the bias to −3.6 MW. It is a correction of prediction bias, not model bias: the model itself is unchanged. See [why the forecast is corrected for bias](live/#bias-correction).

## 5. Learning, splits and leakage

A **feature** is an input available to a prediction; a **target** is the value to predict. A model learns a function f from historical examples: $\hat y=f(x)$, where x is a feature row and ŷ (y-hat) is the predicted target. **Training** fits the function. **Validation** compares configurations and choices. The **test** assesses a frozen choice on later cases. An untouched test is like an exam whose questions were not used to practice; repeated decisions based on exam answers turn it into practice material.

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

The vertical bars denote magnitude, and the hat denotes a prediction. Bias reports a direction. MAE discards direction so that an overshoot cannot cancel an undershoot.

$$
e_i=y_i-\hat y_i,\qquad
\mathrm{Bias}=-\frac{1}{n}\sum_{i=1}^{n}e_i,\qquad
\mathrm{MAE}=\frac{1}{n}\sum_{i=1}^{n}|e_i|.
$$

> **In plain English.** The residual is actual minus predicted. Bias is the average amount the forecasts overshoot (positive means they run high). MAE (mean absolute error) is the average size of the miss, ignoring direction.
>
> - $i$: index of a test case; $n$: number of test cases.
> - $y_i$: the actual value; $\hat y_i$: the model's prediction ("y-hat").
> - $e_i$: residual for case $i$, in MW. The minus sign in Bias makes positive Bias mean over-prediction.
> - $|e_i|$: absolute value (size without sign). $\sum_{i=1}^{n}$ adds over all cases.

RMSE penalizes large errors quadratically before restoring MW units. The denominator of the coefficient of determination measures how much the actual observations varied around their own mean.

$$
\mathrm{RMSE}=\sqrt{\frac{1}{n}\sum_{i=1}^{n}e_i^2},\qquad
R^2=1-\frac{\sum_{i=1}^{n}e_i^2}{\sum_{i=1}^{n}(y_i-\bar y)^2}.
$$

> **In plain English.** RMSE squares each miss, averages the squares and takes the square root, so large misses count extra. $R^2$ compares the model's squared errors with the squared errors of always guessing the average; 1 is perfect, 0 is no better than the average, and negative is worse.
>
> - $e_i$, $n$: residual and number of test cases, as above.
> - $y_i$: actual value; $\bar y$: mean of the actual values.
> - $\sum e_i^2$: total squared error of the model; $\sum(y_i-\bar y)^2$: total squared variation of the actual values.
> - $\sqrt{\cdot}$: square root, which returns the units to MW.

A constant target makes the theoretical $R^2$ denominator zero. For a varying target, a model can score below zero if its squared error exceeds the denominator. Percent metrics require a second choice about the reference scale. The following expressions give numerical values in percent.

$$
\mathrm{MAPE}=\frac{100}{n}\sum_{i=1}^{n}\frac{|e_i|}{|y_i|},
\qquad
\mathrm{NMAE}=100\,\frac{\mathrm{MAE}}{\bar y}.
$$

> **In plain English.** MAPE expresses each error as a percentage of that case's actual load and averages them. NMAE divides the average error by the average actual load instead, giving one percentage for the whole test set.
>
> - $e_i$: residual; $y_i$: actual value; $n$: number of cases.
> - $|e_i|/|y_i|$: the error as a fraction of the actual load; the factor 100 converts it to percent.
> - $\mathrm{MAE}$: mean absolute error (previous equation); $\bar y$: mean actual load.


$$
\mathrm{sMAPE}=\frac{100}{n}\sum_{i=1}^{n}
\frac{2|e_i|}{|y_i|+|\hat y_i|}.
$$

> **In plain English.** sMAPE is a percentage error that divides each miss by the average size of the actual and predicted values (hence the factor 2 on top), so over- and under-predictions are treated more evenly than in MAPE.
>
> - $e_i$, $y_i$, $\hat y_i$, $n$: residual, actual value, prediction and number of cases.
> - $|y_i|+|\hat y_i|$: the sum of the two magnitudes; $2|e_i|$ over this sum is the error relative to their average.

MAPE gives unusually small actual loads disproportionate weight. At zero actual load its ratio is undefined. The symmetric version needs a convention when both values are zero. The evaluation CSV records NMAE. The site additionally derives MAPE from the saved positive loads.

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

### Compare the fitted rules on the same inputs

Linear regression fits an intercept $\beta_0$ and one coefficient $\beta_j$ for each of $p$ features. For row $i$, $x_{ij}$ is its value in column $j$. Ordinary least squares chooses coefficients that minimize the training sum of squared residuals.

$$
\hat y_i=\beta_0+\sum_{j=1}^{p}\beta_j x_{ij},
\qquad
\hat{\boldsymbol\beta}=\arg\min_{\boldsymbol\beta}
\sum_{i=1}^{n}\left(y_i-\beta_0-\sum_{j=1}^{p}\beta_jx_{ij}\right)^2.
$$

> **In plain English.** Linear regression predicts by adding a baseline number to each feature multiplied by its own weight. Training picks the weights that make the squared training errors as small as possible.
>
> - $\hat y_i$: prediction for row $i$; $y_i$: its actual target.
> - $\beta_0$: the intercept (the prediction when all features are zero); $\beta_j$: the weight (coefficient) on feature $j$.
> - $x_{ij}$: value of feature $j$ in row $i$; $p$: number of features; $n$: number of training rows.
> - $\hat{\boldsymbol\beta}$: the chosen set of all coefficients (bold means a list); $\arg\min$: "the values that make what follows smallest".

Read “arg min” as “the settings that give the smallest value.” With an intercept and a single straight temperature slope, a one-degree increase changes the prediction by the same amount at every temperature. Heating and cooling features let a linear model have different slopes on either side of 18 °C. A tree can first branch on temperature and then on hour **inside only the hot branch**. That is an interaction. The effect of changing the hour depends on the branch already reached.

### How a split is selected

For a node containing a set S of targets, define its squared-error impurity as $\mathrm{SSE}(S)=\sum_{i\in S}(y_i-\bar y_S)^2$, where ȳₛ is the mean of targets in that node and ∈ means “belongs to.” For a candidate split into left L and right R, the reduction is SSE(S) − SSE(L) − SSE(R). The algorithm searches candidate features and thresholds and greedily chooses a large reduction. **Greedy** means choosing the best immediate step; it does not guarantee the best whole tree. For regression, this is variance reduction; Gini and entropy are classification criteria, not the regression criterion here.

Illustration: ordered targets [2, 4, 8, 10] have mean 6 and SSE 16 + 4 + 4 + 16 = 40. Splitting after the second gives [2, 4] and [8, 10], with means 3 and 9. Each child has SSE 2, total 4, so the reduction is 36. The feature threshold must actually separate those rows; target order alone is not a valid feature.

Put numbers on the split search. Suppose the four feature values, in increasing order, are 760, 800, 900 and 940 MW and the response is the next-hour **change** in MW, with toy targets 2, 4, 8 and 10. The Ottawa model itself fits demand levels. The three distinct midpoints available to this toy tree are 780, 850 and 920. A threshold of 780 leaves a singleton and a group with targets 4, 8 and 10. Their mean is $22/3$ and the two children together have squared error $56/3$. The threshold of 920 gives the same total by symmetry. At 850 the total is just 4. The tree chooses 850 and predicts 3 MW change for a new 810 MW input.

$$
\mathcal S(A)=\sum_{i\in A}(y_i-\bar y_A)^2,\qquad
\Delta(s)=\mathcal S(A)-\mathcal S(A_L(s))-\mathcal S(A_R(s)).
$$

> **In plain English.** $\mathcal S$ measures how spread out a group of targets is (sum of squared distances to the group mean). The gain from a threshold is the spread before splitting minus the spread left in the two child groups; the tree picks the threshold with the largest gain.
>
> - $A$: the set of training rows in the parent node; $A_L(s)$, $A_R(s)$: rows sent left (feature $\le s$) and right (feature $>s$).
> - $s$: a candidate threshold on a feature.
> - $y_i$: target of row $i$; $\bar y_A$: mean target in $A$; $i\in A$: "row $i$ belongs to $A$".
> - $\mathcal S(A)$: sum of squared errors in $A$; $\Delta(s)$: the reduction in squared error achieved by threshold $s$.

Here $s$ is a candidate threshold, $A$ indexes the parent rows, and $A_L,A_R$ index the children. Dividing every candidate gain by the same parent size yields the usual weighted variance reduction and preserves the ordering. Averaging the two child variances with equal weights would give a one-row child the same influence as a hundred-row child.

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

$$
\operatorname{Var}\!\left(\frac1B\sum_{b=1}^{B}E_b\right)
=\frac{B\sigma^2+B(B-1)\rho\sigma^2}{B^2}
=\rho\sigma^2+\frac{1-\rho}{B}\sigma^2.
$$

> **In plain English.** Averaging many trees cuts the part of the error that is independent from tree to tree, but not the part they share. As trees are added ($B$ grows) the variance falls toward $\rho\sigma^2$, not toward zero.
>
> - $B$: number of trees; $b$: index of one tree.
> - $E_b$: the error of tree $b$ on a given case; $\sum_{b=1}^{B}$ adds over trees, and $\frac1B$ turns the sum into an average.
> - $\operatorname{Var}(\cdot)$: variance (spread) of the quantity inside.
> - $\sigma^2$: the variance of a single tree's error (MW²).
> - $\rho$: the correlation between any two trees' errors (0 independent, 1 identical).

$E_b$ denotes tree $b$'s error for a case across repeated fits. Expanding the variance gives $B$ diagonal variance terms and $B(B-1)$ ordered cross-tree covariance terms. Drawing different rows and offering different split features can reduce those covariances. If three trees predict 890, 903 and 910 MW, their forest predicts 901 MW. Increasing the tree count stabilizes that average while the shared component of error persists.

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

A **lag** is an earlier value. If yₜ is load at time t, lag 1 is yₜ₋₁; lag 24 is yₜ₋₂₄. The hourly forest uses current demand and lags of 1, 24 and 168 hours, representing recent, daily and weekly history. The daily forest uses current daily minimum and values 1 and 7 days earlier. A **rolling mean** of the previous k values would be $\frac1k\sum_{j=1}^{k}y_{t-j}$; the index j starts at 1 to exclude the target at t. The frozen feature lists do not include rolling means. If a row is missing, shifting by rows can differ from shifting by actual hours, so continuity matters.

Illustration from a committed hourly test row: current demand is 942 MW, demand one hour earlier is 974 MW, current temperature is 1.5 °C, and the next-hour target is 897 MW. The lagged demand and target play different roles; revealing 897 to the model before prediction would be leakage. This is an example row, not an error statistic.

### Calendar, weather and other signals

Target hour, day of week, month and weekend encode recurring human routines. The daily forest also includes holiday and population; the hourly forest does not include holiday in its frozen feature list. Calendar values may be known ahead, while holiday definitions and population revisions should be versioned to what was known at the decision time. A model can treat neighboring hour labels 1 and 24 as far apart; cyclic encodings can use $\sin(2\pi h/24)$ and $\cos(2\pi h/24)$, where h is hour and π is the circle constant. The final forests do not use those encodings or Fourier terms.

Hourly features include observed temperature and lagged solar radiation; daily features include previous-day mean/min/max temperature, solar summaries, wind summaries and heating/cooling degree days. Using base temperature 18 °C, a heating degree value is max(18 − T, 0) and a cooling degree value is max(T − 18, 0), where T is the relevant temperature. At 12 °C the heating value is 6 and cooling is 0; at 23 °C they are 0 and 5. This threshold is a modeling convention, not a physical switch in every building. For daily HDD and CDD the script uses daily mean temperature. Frozen forest lists contain no humidity, cloud or precipitation columns.

Observed weather is not a weather forecast. The daily weather is joined on the feature date, while the daily target is the next day. The hourly weather alignment and publication timing also need to be checked against the intended decision time. This is a retrospective evaluation with historical measurements, not a demonstrated live operational system. Interpolated data and missingness need special care: the scripts exclude rows affected by selected flags and missing inputs, leaving gaps in the reported evaluation.

**In the code:** `coding/02_prepare_featuresv1.py`, `coding/03_prepare_baseloadv1.py`, `coding/11_prepare_daily_weather.py`, `coding/12_merge_daily_baseload_weather.py`, `coding/28_prepare_heating_cooling_features.py`, `coding/data/processed/final_model_evaluation/final_frozen_model_configurations.csv`.

### Why a temperature column disappeared from some linear fits

Think of a thermostat with two counters. At 12 °C the heating counter reads 6 and cooling reads zero. At 23 °C they read zero and 5. With $T$ in degrees Celsius, both counters together determine $T$ exactly.

$$
H(T)=\max(18-T,0),\qquad C(T)=\max(T-18,0),\qquad T=18+C(T)-H(T).
$$

> **In plain English.** Heating demand is how many degrees Celsius the temperature is below 18 °C (zero if it is warmer), cooling is how many degrees above 18 °C (zero if it is colder). Temperature can be recovered exactly from the two, which is why a regression cannot use all three together.
>
> - $T$: air temperature in °C; 18 is the reference (balance) temperature in °C.
> - $H(T)$: the heating variable; $C(T)$: the cooling variable, both in °C.
> - $\max(a,b)$: the larger of the two values.

With an intercept, the columns for one, temperature, heating and cooling are linearly dependent. For any real number $k$, adding $k[T-18-C(T)+H(T)]$ to a regression equation changes its coefficients but changes every prediction by zero. The table cannot identify a unique allocation of those slopes. Script 38 removes raw hourly temperature or daily **mean** temperature when both groups are requested and checks matrix rank. The daily minimum and maximum can still supply additional information. A forest can split on redundant features, but they then compete for split opportunities and attribution.

There is a separate model-selection decision here. The best hourly linear configuration used energy, calendar, holidays, solar and heating/cooling (14 predictors). The daily linear winner used energy, solar and heating/cooling (7). Each competed using its own selected inputs. This makes the final test a comparison of two **forecasting procedures**. To isolate the contribution of the model class alone, refit both on an identical feature matrix and tune them under the same validation protocol.

[Regression selection code](https://github.com/KshitijV97/ELG-5255-Ottawa-electricity-demand-forecasting/blob/main/coding/38_linear_regression_feature_selection.py) · [Winning linear configurations](https://github.com/KshitijV97/ELG-5255-Ottawa-electricity-demand-forecasting/blob/main/coding/data/processed/lr_feature_selection/lr_best_feature_configurations.csv).

## 10. Reconstructing the experiment and its results

### Which decision actually improved the forecast?

Read down each column. Each cell is scored on the same validation year for its target. “Energy-only” in the experiment names means load-history inputs. The measured targets are still power in MW.

| 2024 validation stage | Hourly MAE (MW) | Daily MAE (MW) |
|---|---:|---:|
| Persistence | 36.445 | 38.617 |
| Original Energy-Only RF | 22.872 | 39.091 |
| RF Step 1 - Baseline Optimization | 22.289 | 37.314 |
| RF Step 2 - Feature Selection | 17.350 | 32.221 |
| RF Step 3 - Reoptimization | 14.797 | 28.362 |
| RF Step 4 - Final Feature Selection | 14.338 | 26.966 |

The original daily forest **lost to copying yesterday**. Its 39.091 MW MAE exceeded 38.617 MW for persistence. This is a counterexample to the claim that adding trees automatically improves a forecast. Tuning on load history alone cut daily MAE to 37.314 MW. The winning load-only daily configuration used depth 4, at least 16 samples per leaf and at least 80 to split. The hourly winner at this stage used depth 12, leaf minimum 8 and split minimum 40. These settings were conditional on a restricted set of predictors.

The first group search kept historical demand in every candidate. It added combinations of seven optional groups. At this stage the hourly winner used temperature and calendar alongside history (17.350 MW). The daily winner added temperature, calendar, population, holidays and degree terms (32.221 MW). Script 36 then retuned **on those selected inputs**. Hourly MAE dropped by another 2.554 MW to 14.797. A deeper tree can exploit an hour-of-day split that was impossible when hour was absent. That mechanism explains why it is reasonable to search again. The results measure the combined change in settings and cannot assign the entire gain to depth.

The last search reran the group combinations using the revised settings. Solar entered the hourly winner and solar and wind entered the daily winner. The hourly forest now had a leaf minimum of one, and the daily depth limit became 15. The staged procedure searched alternating slices of the possible group-by-settings combinations. Its minimum is the best **observed** score along that search path. A full joint search or another validation year could select differently.

[Stage-by-stage scores](https://github.com/KshitijV97/ELG-5255-Ottawa-electricity-demand-forecasting/blob/main/coding/data/processed/rf_final_feature_selection/rf_complete_optimization_progress.csv) · [Tuned load-only settings](https://github.com/KshitijV97/ELG-5255-Ottawa-electricity-demand-forecasting/blob/main/coding/data/processed/hyperparameter_optimization/rf_best_simultaneous_hyperparameters.csv).

### Which feature groups earned a place?

**Why keep solar but omit wind hourly?** Ask a question the experiment actually answers. Keep the other six group switches at the winner's values, flip the seventh, refit and compare the 2024 validation MAE. Each cell below gives the alternative's MAE in MW and its increase over the winner. Energy is mandatory in all 128 combinations per task. The implementation caps candidate split features at the number of available columns.

| Optional group | Hourly change from winner | Daily change from winner |
|---|---|---|
| Temperature | Remove → 14.936 (+0.598) | Remove → 29.257 (+2.291) |
| Calendar | Remove → 17.967 (+3.629) | Remove → 27.744 (+0.777) |
| Population | Add → 14.440 (+0.102) | Remove → 28.498 (+1.532) |
| Holidays | Add → 14.376 (+0.038) | Remove → 27.221 (+0.255) |
| Solar | Remove → 14.797 (+0.459) | Remove → 27.167 (+0.200) |
| Heating / Cooling | Add → 14.498 (+0.160) | Remove → 27.724 (+0.758) |
| Wind | Add → 14.582 (+0.244) | Remove → 28.185 (+1.219) |

Read the calendar row as the cost of dropping the whole calendar bundle from that selected model. It cannot identify the individual value of hour versus weekday. Read a small increase as a close contest on one year. Keeping all groups daily was the numerical winner under the specified MAE rule. The table supplies no uncertainty interval for that selection margin. This is especially important for population, which changes across years but is constant inside the 2025 test year.

Rolling means, Fourier terms and separate humidity or precipitation groups have no switch in this table. Their omission establishes the boundary of the search. Attributing a loss to them would require a new experiment. For a sound extension, introduce one predeclared group, compare on historical chronological folds, and reserve a later period for the final assessment.

[All final candidate fits](https://github.com/KshitijV97/ELG-5255-Ottawa-electricity-demand-forecasting/blob/main/coding/data/processed/rf_final_feature_selection/rf_final_feature_selection_results.csv).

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

### Where the ranking reverses

For hourly RF on 2025, the median absolute error is 10.38 MW, the 95th percentile is 35.94 MW and the largest error is 112.06 MW. A percentile is an ordered cutoff. Roughly one in twenty retained cases had an absolute error at or above the 95th-percentile threshold. The peak-load miss answers a different question because ordering by observed load selects different rows from ordering by error.

In the 1,834 retained hours with temperatures from 10 to 18 °C, RF MAE was 11.95 MW. In the 117 hours at or above 30 °C, it rose to 22.12 MW, with mean signed bias −8.94 MW. Linear regression scored **18.90 MW** in that hottest group. A linear function can continue a slope beyond observed inputs, while terminal leaves predict bounded averages. That is a plausible mechanism to investigate. These subgroup scores alone cannot determine whether extrapolation, the mix of hours or another correlated input produced the reversal. Switching models above 30 °C after seeing these figures would require evaluating that new rule on fresh data.

[Error percentiles](https://github.com/KshitijV97/ELG-5255-Ottawa-electricity-demand-forecasting/blob/main/coding/data/processed/final_scientific_error_analysis/absolute_error_statistics.csv) · [Errors by operating condition](https://github.com/KshitijV97/ELG-5255-Ottawa-electricity-demand-forecasting/blob/main/coding/data/processed/final_scientific_error_analysis/grouped_error_analysis.csv).

### Peaks and uncertainty

The results page calculates peak misses directly from committed predictions. In the hourly test, the highest retained observed load is 1,780 MW and the forest predicted approximately 1,681.17 MW, an error of −98.83 MW using prediction minus actual. The retained daily target is a daily minimum, so its highest value is a peak of minima, not the system's annual hourly peak. These figures illustrate why good average error cannot guarantee accurate extremes.

Calendar, pandemic disruptions, policy changes, unusual weather and data revisions are plausible reasons a future period might differ. The committed experiment does not establish which caused any particular miss. No prediction intervals are reported.

**In the code:** `coding/data/processed/final_model_evaluation/final_model_evaluation_results.csv`, `hourly_test_2025_predictions.csv`, `daily_test_2025_predictions.csv` in the same directory, `coding/39_final_model_evaluation.py`.

## 11. Interpretation, failure modes and next steps

### Importance is not causation

**Impurity importance** adds up improvements from a feature's training splits. It can favor variables with many possible split points. **Permutation importance** shuffles a feature and measures the resulting change in error; a large increase suggests the fitted model relied on that feature for those rows. If correlated inputs substitute for each other, individual shuffling can understate their combined contribution. Shuffling also breaks relationships and can create unrealistic rows. A negative value can occur when shuffling happens to improve error; it is not proof a feature helps or harms consumption.

Analogy: removing one road from a map can reveal whether drivers use it, but it does not prove that the road caused people to travel. If a parallel road remains, removing either alone understates their joint role. In the committed hourly forest interpretation, current demand has the largest individual permutation importance; for the daily forest, current baseload is largest. This describes fitted-model behavior on the 2025 evaluation, not causal effects on electricity use.

The interpretability script also produces SHAP values and SHAP dependence plots. A SHAP value allocates a model prediction's difference from a reference across features according to a chosen explanatory setup; a dependence plot compares a feature's value with its contribution. Correlated features and background choices affect interpretation. A SHAP contribution is not an intervention or causal effect. The existing dependence plots are not a claim of partial dependence or a measurement of what would happen if temperature were changed.

### Why two importance measures disagree about population

A shuffled column asks an operational question about a **fixed model**. Let $X^{\pi,j}$ be the test table with column $j$ reordered by a permutation $\pi$. Across 20 shuffles the code averages the following increase in test MAE.

$$
I_j=\frac{1}{20}\sum_{r=1}^{20}
\left[\mathrm{MAE}\!\left(y,f(X^{\pi_r,j})\right)-\mathrm{MAE}(y,f(X))\right].
$$

> **In plain English.** To measure how much the model relies on feature $j$, shuffle that column 20 times, re-score the model each time and average how much the error worsens versus the unshuffled score. A larger number means the model leans more on that feature.
>
> - $I_j$: permutation importance of feature $j$, in MW of MAE.
> - $r$: which of the 20 shuffles; $\pi_r$: the random reordering used in shuffle $r$.
> - $X$: the unmodified test feature table; $X^{\pi_r,j}$: the same table with column $j$ shuffled.
> - $f$: the fixed fitted model; $y$: the actual test targets.
> - $\mathrm{MAE}(y,f(\cdot))$: the mean absolute error of the model's predictions against $y$.

Shuffling current hourly demand alone raised MAE by 160.97 MW from a 13.47 MW baseline. The operation can pair a winter-evening load with another season's temperature and hour. Shuffling the four history columns **together** preserves their within-row associations but breaks their connection to the target and other predictors. The grouped increase was 191.46 MW. These numbers answer different questions from the validation refits in chapter 10, where a new forest could learn substitutes for an omitted column.

SHAP instead asks how to allocate a particular model prediction relative to a reference. Think of dividing a shared bill among contributors. Contributions may be positive or negative, but the allocation must add back to the total.

$$
f(x)=\phi_0+\sum_{j=1}^{p}\phi_j(x).
$$

> **In plain English.** SHAP splits one prediction into a starting reference value plus one positive or negative contribution per feature; adding them all back gives exactly the model's prediction.
>
> - $x$: one row of features; $f(x)$: the model's prediction for it (MW).
> - $\phi_0$: the reference (baseline) prediction.
> - $\phi_j(x)$: the contribution assigned to feature $j$ for this row; $p$: number of features.
> - $\sum_{j=1}^{p}$: add the contributions of every feature.

Here $\phi_0$ is the reference prediction in MW and $\phi_j(x)$ the contribution credited to feature $j$ for row $x$. For daily RF the report gives a mean absolute population attribution of about 6.68 MW, while shuffling population within 2025 changes essentially nothing. Every 2025 row has the same population. Reordering identical values preserves the column, but the historical paths in the forest include several annual population values. Both results follow from the questions asked. Neither identifies how many MW an additional resident consumes.

Script 41 first tried interventional explanations with a background sample. The RF explanations failed the numerical reconstruction check under that setup. The recorded RF method uses tree-path-dependent explanations. The largest reconstruction discrepancy for hourly RF was about $9.12\times10^{-11}$ MW. That check establishes arithmetic consistency of the attribution. Evidence about a real-world intervention would require a different design.

[Permutation results](https://github.com/KshitijV97/ELG-5255-Ottawa-electricity-demand-forecasting/blob/main/coding/data/processed/final_model_interpretability/permutation_importance.csv) · [SHAP verification](https://github.com/KshitijV97/ELG-5255-Ottawa-electricity-demand-forecasting/blob/main/coding/data/processed/final_model_interpretability/verification.csv).

### Can consecutive test hours count as independent evidence?

Wind, temperature and demand ramps persist across neighboring hours. Script 40 matches clock times at each lag so gaps do not turn two nonadjacent hours into neighbors. Lag-one residual correlation was 0.153 for the hourly forest over 8,733 matched pairs. Compare the two models on the **same** case first, then resample contiguous runs of those paired differences.

$$
d_t=|y_t-\hat y_t^{\mathrm{LR}}|-|y_t-\hat y_t^{\mathrm{RF}}|,
\qquad \bar d=\frac1n\sum_{t=1}^{n} d_t.
$$

> **In plain English.** For each hour, $d_t$ is how much smaller the forest's absolute error was than linear regression's; positive means the forest won that hour. $\bar d$ is the average of those advantages over all hours.
>
> - $t$: a test hour; $n$: the number of paired test hours.
> - $y_t$: actual demand; $\hat y_t^{\mathrm{LR}}$, $\hat y_t^{\mathrm{RF}}$: predictions from linear regression and the random forest.
> - $d_t$: the per-hour error difference (MW); $\bar d$: its mean.

For the first 2025 hour, $d_t=31.52-3.58=27.94$ MW in favor of the forest. A different hour may favor linear regression. The annual average was 6.63 MW. Resampling isolated hours would break serial dependence. The primary hourly comparison sampled contiguous 24-hour blocks with replacement, excluded blocks crossing gaps and formed 5,000 resampled means. If $q_{.025}$ and $q_{.975}$ are the lower and upper bootstrap quantiles, the basic interval reflects them about the observed mean.

$$
[\,2\bar d-q_{.975},\;2\bar d-q_{.025}\,].
$$

> **In plain English.** This is the "basic" bootstrap 95% confidence interval for the average advantage $\bar d$. Take the middle 95% of the bootstrap averages, flip it around the observed mean, and use that as the range.
>
> - $\bar d$: the observed mean difference (MW).
> - $q_{.025}$, $q_{.975}$: the 2.5th and 97.5th percentiles of the 5,000 bootstrap means.
> - $[\,\text{lower},\ \text{upper}\,]$: the interval endpoints, $2\bar d-q_{.975}$ and $2\bar d-q_{.025}$.

The 95% interval for hourly LR minus RF MAE was **6.23 to 7.02 MW**. With a 168-hour block it widened to 5.84 to 7.05 MW. For daily baseload, the primary seven-day blocks gave 5.16 MW with an interval of 3.10 to 7.21 MW. All three intervals favor the forest under those resampling assumptions. They quantify uncertainty in a **mean difference between methods**. They cannot tell an operator the range for tomorrow's individual load. They also condition on the fitted models and the available year, so they do not capture repeated tuning or future regime changes.

**Was 2025 untouched?** Script 39 verifies the frozen 2024 validation scores before its final 2025 scoring loop. Earlier numbered scripts, including 10 and 16, also evaluate 2025, and earlier test outputs are committed. The implementation supports chronological separation of training, validation and test rows. It cannot establish that nobody saw earlier 2025 results during development. A prospective evaluation would log predictions and their input vintages before the outcomes arrive.

[Block comparisons](https://github.com/KshitijV97/ELG-5255-Ottawa-electricity-demand-forecasting/blob/main/coding/data/processed/final_scientific_error_analysis/bootstrap_model_comparisons.csv) · [Analysis implementation](https://github.com/KshitijV97/ELG-5255-Ottawa-electricity-demand-forecasting/blob/main/coding/40_final_scientific_error_analysis.py).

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
| Lₜ, L_{d,h}, B_d | Hourly demand at time t; demand in hour h of date d; minimum hourly demand on date d (MW) |
| μ, σ², s², r, s_xy | Population mean, population variance, sample variance, sample correlation, sample covariance |
| β₀, βⱼ, xᵢⱼ, p | Regression intercept, coefficient on feature j, value of feature j in row i, number of features |
| Δ(s), 𝒮(A), A_L, A_R | Gain from threshold s, squared-error spread of row set A, left and right child row sets |
| H(T), C(T), T | Heating and cooling degrees relative to 18 °C, temperature |
| I_j, π, φ₀, φⱼ | Permutation importance of feature j, a random shuffle, SHAP reference value, SHAP contribution of feature j |
| d_t, d̄, q | Per-hour error advantage of forest over linear regression, its mean, bootstrap quantile |
| A_b(x), f̂ | Training rows in the leaf reached by x in tree b; forest prediction |

### Key equations

Start with the two baseline rules. Write the target time on the left and the latest available measurement on the right. For comparison, a weekly seasonal baseline would copy the same target hour one week earlier. The final three-way comparison scores the first rule for each horizon.

$$
\hat L_{t+1}^{\mathrm{pers}}=L_t,\qquad
\hat B_{d+1}^{\mathrm{pers}}=B_d,\qquad
\hat L_{t+1}^{\mathrm{weekly}}=L_{t+1-168}.
$$

> **In plain English.** Persistence predicts that the next hour (or next day's minimum) will equal the latest value. The weekly rule predicts the same hour one week ago.
>
> - $\hat L_{t+1}^{\mathrm{pers}}$: persistence forecast for the next hour; $\hat B_{d+1}^{\mathrm{pers}}$: persistence forecast for the next day's minimum.
> - $\hat L_{t+1}^{\mathrm{weekly}}$: weekly seasonal forecast.
> - $L_t$: current hourly demand; $B_d$: today's minimum demand; $L_{t+1-168}$: demand 168 hours (7 days) before the target hour.
> - The hat marks a prediction.

For a fitted forest, let $A_b(x)$ be the training observations in the leaf reached by input $x$ in tree $b$, counting bootstrap duplicates. The inner average explains the leaf prediction. The outer average explains why the overall prediction lies between training target extremes.

$$
\hat f(x)=\frac1B\sum_{b=1}^{B}
\left(\frac{1}{|A_b(x)|}\sum_{i\in A_b(x)}y_i\right).
$$

> **In plain English.** To forecast, each tree sends the input $x$ down to a leaf and reports the average target of the training rows in that leaf. The forest then averages those tree answers.
>
> - $\hat f(x)$: the forest's prediction for input $x$ (MW).
> - $B$: number of trees; $b$: tree index.
> - $A_b(x)$: the training rows in the leaf that $x$ reaches in tree $b$; $|A_b(x)|$: how many rows that is.
> - $y_i$: target of training row $i$; $\sum_{i\in A_b(x)}$: add over the rows in that leaf.

To express improvement over persistence, take the error saved **relative to the reference error**. Using the hourly test MAEs gives the reported relative gain. Each denominator has a different meaning from the mean load used in NMAE.

$$
100\left(1-\frac{\mathrm{MAE}_{\mathrm{RF}}}{\mathrm{MAE}_{\mathrm{pers}}}\right)
\approx100\left(1-\frac{13.4681}{36.1721}\right)=62.77\%.
$$

> **In plain English.** The relative improvement is the share of the persistence error that the forest removes. With forest MAE 13.4681 MW and persistence MAE 36.1721 MW, the forest's error is about 62.77% smaller.
>
> - $\mathrm{MAE}_{\mathrm{RF}}$: forest mean absolute error (MW); $\mathrm{MAE}_{\mathrm{pers}}$: persistence mean absolute error (MW).
> - The ratio is the forest's error relative to persistence; $1-$ ratio is the fraction saved; multiplying by 100 gives percent.
> - $\approx$: approximately equal.

### Questions to check your understanding

Each question draws on several chapters. Try answering it before looking back at the sections it points to.

1. **What could a forecaster actually have known?** Start at midnight fixed EST on January 1. The last known reading is 942 MW and the later answer is 897 MW. Which two timestamp keys does the weather join use (chapter 2)? What assumption about reporting delay would need checking before the model ran live?
2. **Why did tuning twice help?** The four selection stages in chapter 10 change the preferred hourly leaf minimum between load-only inputs and the first feature search. Extra calendar information can support finer partitions, which is why searching again made sense. The staged search still cannot show that the final forest is globally optimal.
3. **Can a linear model use raw temperature and both degree terms?** The identity in chapter 9 makes one of those columns redundant in a regression with an intercept. A tree faces a different problem with redundant columns: they compete for splits and share attribution.
4. **Does the improvement survive temporal dependence?** Hours from the same day tend to move together, so chapter 11 compares the models hour by hour and resamples whole days. The resulting interval describes the average difference between models; the study supplies no interval for an individual forecast.
5. **Is the forecast suitable for capacity planning?** Annual MAE, the signed miss at the highest retained hour and the hottest-group ranking each tell a different part of the story. Optimizing for a planner would also require stating what a missed peak costs.
6. **Will performance be similar next year?** The hold-out design, earlier scripts' access to 2025 and the use of retrospective weather measurements all limit that claim. A dated forecast log and a later prospective evaluation would test it directly.

### Three common questions, answered

**“The hourly $R^2$ is above 0.99. Why look at other metrics?”** The denominator of $R^2$ uses the variability across the entire year's actual demand. A model can track the seasonal level well while still missing rapid changes; persistence alone reaches 0.9447. The forest's 22.70 MW reduction in MAE against persistence shows what the extra complexity buys. The 98.83 MW shortfall at the year's highest retained hour shows what that annual average conceals.

**“What would be the most useful next experiment?”** A weekly seasonal reference built from the original chronological hour grid: join each target to the reading 168 hours earlier, flag missing or imputed reference values, and score all models on their common rows. That would measure how much of the hourly gain simple weekly repetition can reproduce. The final comparison has no score for that alternative.

**“Why keep population if shuffling it changes nothing?”** During validation, removing the population group from the winning daily configuration and refitting raised MAE by 1.532 MW. During 2025 the frozen model received the same annual population on every row, so a within-year shuffle could not alter its predictions. Those are two different experiments. Identifying demand growth attributable to population would require independent variation and a way to separate it from other year-to-year changes.

**Reproduce the website:** from the repository root, with Pandoc on the build machine, run `python3 scripts/export_results.py` and `python3 scripts/build_site.py`. These read the committed prediction and interpretation tables; they do not train models. To refit, `python3 coding/39_final_model_evaluation.py` requires pandas, NumPy, matplotlib, scikit-learn and joblib and overwrites its output files. Versions are not pinned, so exact reproduction is not guaranteed. Interpretability additionally uses SHAP. Do not download source data without checking permissions and terms. The [previous short pathway](learning-pathway-original.md) is preserved as an appendix.

**In the code:** `scripts/export_results.py`, `scripts/build_site.py`, `coding/39_final_model_evaluation.py`, `coding/data/processed/final_model_evaluation/`, `coding/data/processed/final_model_interpretability/`.
