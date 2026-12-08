# FILE PURPOSE (interpretability, stage 72): explains the frozen final models without retraining them. Four analyses:
#   1. Permutation importance: how much the MAE grows when a feature (or a group of features) is shuffled.
#   2. Native importance: random-forest impurity importance, or standardised linear coefficients.
#   3. SHAP values: each prediction is split into additive contributions from each feature.
#   4. Local explanations: SHAP breakdowns of the five largest forecast errors.
# The inputs are the saved final models and the saved 2025 predictions from 39_final_model_evaluation.py.
# Standard library path handling.
from pathlib import Path
# Timer, to report how long the analysis takes.
from time import perf_counter
import numpy as np
import pandas as pd
# Loads the saved model objects (joblib is the standard way to store scikit-learn models).
import joblib
import matplotlib
# Use the non-interactive "Agg" backend, so that figures are written to files without needing a display.
matplotlib.use('Agg')
import matplotlib.pyplot as plt
# SHAP library: Shapley-value explanations of model predictions.
import shap

# Base folder of the processed data.
BASE = Path(__file__).resolve().parent / 'data' / 'processed'
# Folder with the frozen models and the saved predictions.
INPUT = BASE / 'final_model_evaluation'
# Output folder for tables and figures.
OUT = BASE / 'final_model_interpretability'
OUT.mkdir(parents=True, exist_ok=True)
# Suffix of the split files (all features are included).
SUFFIX = '_population_holidays_solar_hc_wind'
# Random seed, so that the random samples are reproducible.
SEED = 42
# Number of random shuffles per feature in the permutation test. The mean over 20 shuffles is more stable than one shuffle.
REPEATS = 20
# Maps each family of features to its member columns. Grouped permutation shuffles a whole family together.
GROUPS = {
    # Lagged demand features (hourly and daily).
    'Historical demand': ['Demand_t','Demand_t_minus_1','Demand_t_minus_24','Demand_t_minus_168','Baseload_d','Baseload_d_minus_1','Baseload_d_minus_7'],
    'Temperature': ['Temperature_C','Temperature_Mean_C','Temperature_Min_C','Temperature_Max_C'],
    'Calendar': ['Target_Hour','DayOfWeek','Month','IsWeekend'],
    'Population': ['Population'],
    'Holidays': ['IsHoliday'],
    'Solar radiation': ['Solar_Radiation_t_minus_1','Solar_Radiation_t_minus_24','Solar_Radiation_t_minus_168','Solar_Radiation_Max','Solar_Radiation_Total'],
    # Heating and cooling degree features (both hourly and daily).
    'Heating/cooling': ['HDH','CDH','HDD','CDD'],
    # Wind speed features (current, lags and daily summaries).
    'Wind': ['Wind_Speed_t','Wind_Speed_t_minus_24','Wind_Speed_t_minus_168','Wind_Speed_Mean','Wind_Speed_Min','Wind_Speed_Max']
}
# Expected row counts: training rows, test rows, and the number of rows sampled for the global SHAP analysis.
# The asserts below check these, so the script fails if the data have changed.
TASKS = {'Hourly': (34834,8746,1000), 'Daily': (1437,359,359)}
# The MAEs reported in the final evaluation. The script recomputes the baseline MAE and checks that it matches,
# which confirms that the saved model reproduces the earlier results.
EXPECTED = {('Hourly','Linear Regression'):20.0972,('Hourly','Random Forest'):13.4681,('Daily','Linear Regression'):33.8251,('Daily','Random Forest'):28.6685}
# Result containers, filled in the loops and saved to CSV.
permutation_rows, shap_rows, native_rows, local_rows, checks = [], [], [], [], []
# Start the timer.
start = perf_counter()

# Helper: tidy the layout, save the figure at 200 dpi and close it, so that memory is released.
def save_plot(path):
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches='tight')
    plt.close('all')

# Helper: draw a horizontal bar chart of one value per feature, sorted by that value.
def bar_plot(frame, label, value, title, path, xlabel):
    frame = frame.sort_values(value)
    fig, ax = plt.subplots(figsize=(10, max(4, len(frame)*0.35)))
    ax.barh(frame[label], frame[value])
    # A vertical line at zero. Bars to the right are positive, to the left negative.
    ax.axvline(0, color='black', linewidth=.7)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    save_plot(path)

# Mean absolute error, computed directly as mean(|y - p|).
def mae(y, p):
    return np.mean(np.abs(y-p))

# Loop over the hourly and daily tasks.
for task, (ntrain, ntest, nsample) in TASKS.items():
    prefix = task.lower()
    # Load the training split (2020-2023) and the test split (2025) with all features.
    train = pd.read_csv(BASE / f'{prefix}_train{SUFFIX}.csv', low_memory=False)
    test = pd.read_csv(BASE / f'{prefix}_test{SUFFIX}.csv', low_memory=False)
    # The saved predictions from the frozen evaluation.
    saved = pd.read_csv(INPUT / f'{prefix}_test_2025_predictions.csv')
    # Assertion: the row counts match the expected values.
    assert len(train)==ntrain and len(test)==ntest and len(saved)==ntest
    # Assertion: the training rows are from the training years only (no leakage).
    assert pd.to_datetime(train.Target_Date).dt.year.isin([2020,2021,2022,2023]).all()
    # Assertion: the test rows are from 2025 only.
    assert pd.to_datetime(test.Target_Date).dt.year.eq(2025).all()
    # Build the timestamp of each target. For the daily task this is the target date.
    test['Timestamp'] = pd.to_datetime(test.Target_Date).dt.normalize()
    if task == 'Hourly':
        # For the hourly task, add the hour-ending offset (Target_Hour), giving the full timestamp of the predicted hour.
        test['Timestamp'] += pd.to_timedelta(test.Target_Hour, unit='h')
    # Sort by time, so that the rows match the saved predictions.
    test = test.sort_values('Timestamp').reset_index(drop=True)
    # Parse the timestamps of the saved predictions.
    saved['Target_Timestamp'] = pd.to_datetime(saved.Target_Timestamp)
    saved = saved.sort_values('Target_Timestamp').reset_index(drop=True)
    # Assertion: each timestamp appears once.
    assert test.Timestamp.is_unique and saved.Target_Timestamp.is_unique
    # Assertion: the test rows and the saved predictions line up one-to-one by time.
    assert (test.Timestamp == saved.Target_Timestamp).all()
    # The random draws are made once per task, so the linear and forest analyses use the same sample and shuffles.
    # Same rows and permutation orders for both algorithms.
    # Create a seeded random number generator (the modern NumPy generator).
    rng = np.random.default_rng(SEED)
    # Draw the rows for the global SHAP analysis, without replacement, and sort them.
    sample_idx = np.sort(rng.choice(ntest, nsample, replace=False))
    # Draw 100 training rows as the background (reference) distribution used by SHAP.
    background_idx = rng.choice(ntrain, 100, replace=False)
    # 20 random row orders. Each one is used to shuffle a feature's values across the test rows.
    orders = [rng.permutation(ntest) for _ in range(REPEATS)]
    # Analyse each of the two models.
    for name in ['Linear Regression','Random Forest']:
        tag = f'{prefix}_{name.lower().replace(" ","_")}'
        print(f'\n===== {task} {name} =====', flush=True)
        # Load the frozen model and its metadata (feature list and target).
        obj = joblib.load(INPUT / 'models' / f'{tag}.joblib')
        # Unpack the model, its feature names and its target column.
        model, features, target = obj['model'], list(obj['features']), obj['target']
        # Feature matrices for the test and training rows.
        X, Xtrain = test[features].copy(), train[features].copy()
        # Actual test values, as an array.
        y = test[target].to_numpy()
        # Assertion: no NaN or infinite values in the inputs.
        assert np.isfinite(X.to_numpy()).all() and np.isfinite(Xtrain.to_numpy()).all()
        # Assertion: the actual values match the saved file.
        assert np.allclose(y, saved.Actual_MW, atol=1e-8, rtol=0)
        # Recompute the predictions with the loaded model.
        pred = model.predict(X)
        # Assertion: the recomputed predictions equal the saved predictions. This confirms that the model is the same one that
        # was evaluated.
        assert np.allclose(pred, saved[name.replace(' ','_')+'_MW'], atol=1e-7, rtol=0)
        # Baseline MAE on the test year, the reference for all importance measures.
        baseline = mae(y,pred)
        # Assertion: the baseline MAE matches the reported value to within 0.0001 MW.
        assert np.isclose(baseline, EXPECTED[task,name], atol=.0001, rtol=0)
        # Report the reproduced baseline.
        print(f'Baseline reproduced: {baseline:.4f} MW', flush=True)
        # Keep only the group members that are in this model's feature list.
        groups = {g:[f for f in fs if f in features] for g,fs in GROUPS.items()}
        # Drop empty groups.
        groups = {g:fs for g,fs in groups.items() if fs}
        # Assertion: every feature belongs to exactly one group, so the grouped analysis covers the full model.
        assert sorted(f for fs in groups.values() for f in fs)==sorted(features)
        # Grouped permutation: all columns of a group are shuffled with the same row order. Their values stay related to each
        # other (for example, the lags of one signal move together), but the link to the target is broken. This measures the
        # importance of the whole family.
        # Joint shuffling preserves relationships within each group.
        # Run the analysis twice: once for single features and once for groups.
        for kind, items in [('Individual',{f:[f] for f in features}),('Grouped',groups)]:
            rows=[]
            for label, cols in items.items():
                changes=[]
                # Repeat the shuffle for every order.
                for order in orders:
                    shuffled = X.copy()
                    # Replace the columns with their values in the new row order. Because the same order is used for all columns, the
                    # rows keep their internal relationships.
                    shuffled[cols] = X[cols].to_numpy()[order]
                    # Change in MAE caused by the shuffle. A large increase means the model relies on that feature.
                    changes.append(mae(y,model.predict(shuffled))-baseline)
                # Record the mean change (permutation importance in MW), its standard deviation over the repeats (a measure of
                # stability), and the change as a percentage of the baseline MAE.
                rows.append(dict(Task=task,Model=name,Type=kind,Feature=label,Members=';'.join(cols),Baseline_MAE_MW=baseline,Importance_MW=np.mean(changes),Repeat_SD_MW=np.std(changes,ddof=1),Importance_Percent=100*np.mean(changes)/baseline))
            permutation_rows.extend(rows)
            # Sort by importance, highest first.
            frame=pd.DataFrame(rows).sort_values('Importance_MW',ascending=False)
            print(f'\n{kind} permutation importance:',flush=True)
            print(frame[['Feature','Importance_MW','Repeat_SD_MW']].round(4).to_string(index=False))
            # Save a bar chart of the permutation importance.
            bar_plot(frame,'Feature','Importance_MW',f'{task} {name}: {kind} permutation',OUT/f'{tag}_{kind.lower()}_permutation.png','Increase in MAE (MW)')
        # Random forest: impurity-based importance, as in the earlier scripts.
        if name=='Random Forest':
            # Native importance values of the forest.
            native=pd.DataFrame({'Feature':features,'Value':model.feature_importances_})
            metric='Impurity importance'
        else:
            # Standardised coefficient: coefficient x (sd of feature / sd of target), computed from the training data. It is
            # the change in the target, in standard deviations, for a one-standard-deviation change in the feature, so the
            # coefficients can be compared with each other.
            # Both X and y standardized using training statistics only.
            # Standardised linear coefficients. ddof=0 gives the population standard deviation, as used by the training statistics.
            native=pd.DataFrame({'Feature':features,'Value':model.coef_*Xtrain.std(ddof=0).to_numpy()/train[target].std(ddof=0)})
            # Keep the raw coefficient (in MW per unit) for reference.
            native['Raw_Coefficient']=model.coef_
            metric='Standardized coefficient'
        native['Task']=task; native['Model']=name; native['Metric']=metric
        native_rows.extend(native.to_dict('records'))
        bar_plot(native,'Feature','Value',f'{task} {name}: {metric}',OUT/f'{tag}_native_importance.png',metric)
        # Background sample used by the SHAP explainers (the reference distribution of inputs).
        background=Xtrain.iloc[background_idx]
        # The SHAP explanations cover the random sample and the five largest errors. The worst errors are used only for the
        # local explanations, so the global importances describe typical behaviour.
        # Explain the random sample plus five worst forecasts; do not
        # include the deliberately selected errors in global importance.
        # Indices of the five largest absolute errors (negative sign sorts from largest to smallest).
        worst=np.argsort(-np.abs(y-pred),kind='stable')[:5]
        # All rows to explain: the sample plus the worst errors, without duplicates.
        explain_idx=np.unique(np.concatenate([sample_idx,worst]))
        # Rows to explain.
        Xe=X.iloc[explain_idx]
        print('Computing SHAP (may take several minutes)...',flush=True)
        # Forest: tree-based SHAP.
        if name=='Random Forest':
            # Match scikit-learn's tree prediction input precision.
            # Convert to float32, the precision used internally by scikit-learn's trees, so that the explanation follows the same
            # decision path as the model.
            Xe32 = Xe.astype(np.float32)
            background32 = background.astype(np.float32)
            method = 'Interventional Tree SHAP (float32 inputs)'
            background_count = len(background32)
            # Interventional tree SHAP: the background sample defines the reference. For each feature, the value is replaced by a
            # background value, and the change in prediction is averaged. model_output='raw' explains the prediction in MW.
            explainer=shap.TreeExplainer(model,data=background32,feature_perturbation='interventional',model_output='raw')
            # Compute the SHAP values. The additivity check is turned off here and done explicitly below.
            explanation=explainer(Xe32,check_additivity=False)
            # SHAP is additive: base value + sum of contributions should equal the prediction. This computes the reconstruction.
            trial_reconstruction = np.asarray(explanation.base_values).reshape(-1) + np.asarray(explanation.values).sum(axis=1)
            # Largest absolute gap between the reconstruction and the actual prediction.
            trial_error = float(np.max(np.abs(trial_reconstruction-pred[explain_idx])))
            print(f'Interventional reconstruction error: {trial_error:.8f} MW',flush=True)
            # If the interventional explanation does not reconstruct the predictions, use the built-in path-dependent method instead.
            if trial_error > .01 or not np.isfinite(trial_error):
                print('Using tree-path-dependent SHAP fallback; reference distribution changes.',flush=True)
                method = 'Tree-path-dependent Tree SHAP'
                background_count = 0
                # Path-dependent tree SHAP: uses the training paths stored in the trees, with no separate background sample. It is a
                # fallback with a different reference distribution.
                explainer=shap.TreeExplainer(model,feature_perturbation='tree_path_dependent',model_output='raw')
                explanation=explainer(Xe32,check_additivity=False)
        else:
            # Linear model: linear SHAP with an independent background. For a linear model the SHAP value of a feature is
            # coef x (value - background mean).
            method = 'Independent-background Linear SHAP'
            background_count = len(background)
            # Linear explainer that uses the background sample to estimate the feature means.
            explainer=shap.LinearExplainer(model,shap.maskers.Independent(background,max_samples=100))
            # Compute the SHAP values for the linear model.
            explanation=explainer(Xe)
        # SHAP values as an array: one row per explained observation, one column per feature.
        values=np.asarray(explanation.values)
        # Base value (the expected prediction) for each explained row, repeated to the right length.
        bases=np.broadcast_to(np.asarray(explanation.base_values).reshape(-1),(len(Xe),))
        # Base value plus the sum of SHAP values, for each row.
        reconstructed=bases+values.sum(axis=1)
        # Largest reconstruction error in MW.
        max_diff=float(np.max(np.abs(reconstructed-pred[explain_idx])))
        # Assertion: the SHAP decomposition is exact to within 0.01 MW.
        assert np.allclose(reconstructed,pred[explain_idx],atol=.01,rtol=0), max_diff
        # Map from row index to its position in the explanation arrays.
        pos={idx:i for i,idx in enumerate(explain_idx)}
        # Positions of the random-sample rows (excluding the worst errors).
        global_pos=[pos[i] for i in sample_idx]
        global_exp=explanation[global_pos]
        # SHAP values of the random sample only, used for global importance.
        global_values=values[global_pos]
        # Global importance: the mean of |SHAP| per feature (average size of the contribution), and the mean signed SHAP (the
        # average direction of the effect).
        frame=pd.DataFrame({'Feature':features,'Mean_Absolute_SHAP_MW':np.abs(global_values).mean(axis=0),'Mean_Signed_SHAP_MW':global_values.mean(axis=0)})
        frame['Task']=task; frame['Model']=name; frame['Observations']=nsample; frame['SHAP_Method']=method
        shap_rows.extend(frame.to_dict('records'))
        print('\nSHAP importance:',flush=True)
        print(frame.sort_values('Mean_Absolute_SHAP_MW',ascending=False)[['Feature','Mean_Absolute_SHAP_MW']].round(4).to_string(index=False))
        # SHAP bar plot: mean absolute SHAP per feature.
        shap.plots.bar(global_exp,max_display=len(features),show=False)
        save_plot(OUT/f'{tag}_shap_bar.png')
        # Beeswarm plot: each dot is one observation; the colour shows the feature value and the horizontal position shows the
        # SHAP contribution, so it shows both the size and the direction of each effect.
        shap.plots.beeswarm(global_exp,max_display=len(features),show=False)
        save_plot(OUT/f'{tag}_shap_beeswarm.png')
        # Dependence plots: SHAP contribution against the feature's value, for the top three features and the weather features.
        # Dependence plots for the top three features plus all selected weather predictors.
        # The three features with the largest mean |SHAP|.
        top=frame.nlargest(3,'Mean_Absolute_SHAP_MW').Feature.tolist()
        # Weather features present in this model.
        weather=[f for g in ['Temperature','Heating/cooling','Solar radiation','Wind'] for f in groups.get(g,[])]
        # Plot each feature once (dict.fromkeys removes duplicates and keeps the order).
        for f in dict.fromkeys(top+weather):
            j=features.index(f)
            plt.figure(figsize=(8,5))
            # Scatter plot of the feature value against its SHAP contribution. The shape of the curve shows how the model responds.
            plt.scatter(X.iloc[sample_idx][f],global_values[:,j],s=12,alpha=.45)
            plt.axhline(0,color='black',linewidth=.7)
            plt.xlabel(f); plt.ylabel('SHAP contribution (MW)'); plt.title(f'{task} {name}: {f}')
            save_plot(OUT/f'{tag}_dependence_{f}.png')
        # Local explanations for the five largest errors, ranked from largest to smallest.
        for rank,idx in enumerate(worst,1):
            p=pos[idx]
            # Waterfall plot: starts at the base value and adds each feature's contribution to reach the prediction for that hour.
            shap.plots.waterfall(explanation[p],max_display=len(features),show=False)
            save_plot(OUT/f'{tag}_worst_error_{rank}.png')
            for j,f in enumerate(features):
                # Record the contribution of each feature for each large error, with the actual and predicted values.
                local_rows.append(dict(Task=task,Model=name,SHAP_Method=method,Error_Rank=rank,Timestamp=test.Timestamp.iloc[idx],Actual_MW=y[idx],Predicted_MW=pred[idx],Residual_MW=y[idx]-pred[idx],Base_Value_MW=bases[p],Feature=f,Feature_Value=X.iloc[idx,j],SHAP_MW=values[p,j]))
        # Verification summary for this model: the baseline MAE, sample sizes, SHAP method and largest reconstruction error.
        checks.append(dict(Task=task,Model=name,MAE_MW=baseline,Global_SHAP_Observations=nsample,Background_Observations=background_count,SHAP_Method=method,Total_Explained_Observations=len(Xe),Max_SHAP_Reconstruction_Error_MW=max_diff))
        # The CSV files are rewritten after each model, so a partial run still leaves usable outputs.
        # Checkpoint completed models.
        for filename,rows in [('permutation_importance',permutation_rows),('shap_importance',shap_rows),('native_importance',native_rows),('largest_error_shap_explanations',local_rows),('verification',checks)]:
            pd.DataFrame(rows).to_csv(OUT/f'{filename}.csv',index=False)
        # Report the maximum SHAP reconstruction error for this model.
        print(f'SHAP reconstruction maximum error: {max_diff:.8f} MW',flush=True)

# Assertion: two tasks x two models gives four verification rows.
assert len(checks)==4
# Assertion: the feature count in the global SHAP table matches the expected total (51 rows across the four models).
assert len(shap_rows)==51
# Assertion: the local explanation table has 5 worst errors x features for each model, as expected.
assert len(local_rows)==255
print('\n===== FINAL VERIFICATION =====')
print(pd.DataFrame(checks).to_string(index=False))
# Confirms that this script does not retrain any model.
print('Models retrained: 0')
# Report the number of shuffles.
print('Permutation repetitions per feature/group:',REPEATS)
print('Total permutation evaluations:',len(permutation_rows)*REPEATS)
print('Global SHAP explanations:',sum(c['Global_SHAP_Observations'] for c in checks))
# Report the number of largest errors explained (5 for each of the four models).
print('Largest errors explained: 20')
print('Duration (seconds):',round(perf_counter()-start,2))
print('Results directory:',OUT)
# Completion message.
print('STEP 72 COMPLETED')

