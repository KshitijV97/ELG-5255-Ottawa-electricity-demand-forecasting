from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shap

BASE = Path(__file__).resolve().parent / 'data' / 'processed'
INPUT = BASE / 'final_model_evaluation'
OUT = BASE / 'final_model_interpretability'
OUT.mkdir(parents=True, exist_ok=True)
SUFFIX = '_population_holidays_solar_hc_wind'
SEED = 42
REPEATS = 20
GROUPS = {
    'Historical demand': ['Demand_t','Demand_t_minus_1','Demand_t_minus_24','Demand_t_minus_168','Baseload_d','Baseload_d_minus_1','Baseload_d_minus_7'],
    'Temperature': ['Temperature_C','Temperature_Mean_C','Temperature_Min_C','Temperature_Max_C'],
    'Calendar': ['Target_Hour','DayOfWeek','Month','IsWeekend'],
    'Population': ['Population'],
    'Holidays': ['IsHoliday'],
    'Solar radiation': ['Solar_Radiation_t_minus_1','Solar_Radiation_t_minus_24','Solar_Radiation_t_minus_168','Solar_Radiation_Max','Solar_Radiation_Total'],
    'Heating/cooling': ['HDH','CDH','HDD','CDD'],
    'Wind': ['Wind_Speed_t','Wind_Speed_t_minus_24','Wind_Speed_t_minus_168','Wind_Speed_Mean','Wind_Speed_Min','Wind_Speed_Max']
}
TASKS = {'Hourly': (34834,8746,1000), 'Daily': (1437,359,359)}
EXPECTED = {('Hourly','Linear Regression'):20.0972,('Hourly','Random Forest'):13.4681,('Daily','Linear Regression'):33.8251,('Daily','Random Forest'):28.6685}
permutation_rows, shap_rows, native_rows, local_rows, checks = [], [], [], [], []
start = perf_counter()

def save_plot(path):
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches='tight')
    plt.close('all')

def bar_plot(frame, label, value, title, path, xlabel):
    frame = frame.sort_values(value)
    fig, ax = plt.subplots(figsize=(10, max(4, len(frame)*0.35)))
    ax.barh(frame[label], frame[value])
    ax.axvline(0, color='black', linewidth=.7)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    save_plot(path)

def mae(y, p):
    return np.mean(np.abs(y-p))

for task, (ntrain, ntest, nsample) in TASKS.items():
    prefix = task.lower()
    train = pd.read_csv(BASE / f'{prefix}_train{SUFFIX}.csv', low_memory=False)
    test = pd.read_csv(BASE / f'{prefix}_test{SUFFIX}.csv', low_memory=False)
    saved = pd.read_csv(INPUT / f'{prefix}_test_2025_predictions.csv')
    assert len(train)==ntrain and len(test)==ntest and len(saved)==ntest
    assert pd.to_datetime(train.Target_Date).dt.year.isin([2020,2021,2022,2023]).all()
    assert pd.to_datetime(test.Target_Date).dt.year.eq(2025).all()
    test['Timestamp'] = pd.to_datetime(test.Target_Date).dt.normalize()
    if task == 'Hourly':
        test['Timestamp'] += pd.to_timedelta(test.Target_Hour, unit='h')
    test = test.sort_values('Timestamp').reset_index(drop=True)
    saved['Target_Timestamp'] = pd.to_datetime(saved.Target_Timestamp)
    saved = saved.sort_values('Target_Timestamp').reset_index(drop=True)
    assert test.Timestamp.is_unique and saved.Target_Timestamp.is_unique
    assert (test.Timestamp == saved.Target_Timestamp).all()
    # Same rows and permutation orders for both algorithms.
    rng = np.random.default_rng(SEED)
    sample_idx = np.sort(rng.choice(ntest, nsample, replace=False))
    background_idx = rng.choice(ntrain, 100, replace=False)
    orders = [rng.permutation(ntest) for _ in range(REPEATS)]
    for name in ['Linear Regression','Random Forest']:
        tag = f'{prefix}_{name.lower().replace(" ","_")}'
        print(f'\n===== {task} {name} =====', flush=True)
        obj = joblib.load(INPUT / 'models' / f'{tag}.joblib')
        model, features, target = obj['model'], list(obj['features']), obj['target']
        X, Xtrain = test[features].copy(), train[features].copy()
        y = test[target].to_numpy()
        assert np.isfinite(X.to_numpy()).all() and np.isfinite(Xtrain.to_numpy()).all()
        assert np.allclose(y, saved.Actual_MW, atol=1e-8, rtol=0)
        pred = model.predict(X)
        assert np.allclose(pred, saved[name.replace(' ','_')+'_MW'], atol=1e-7, rtol=0)
        baseline = mae(y,pred)
        assert np.isclose(baseline, EXPECTED[task,name], atol=.0001, rtol=0)
        print(f'Baseline reproduced: {baseline:.4f} MW', flush=True)
        groups = {g:[f for f in fs if f in features] for g,fs in GROUPS.items()}
        groups = {g:fs for g,fs in groups.items() if fs}
        assert sorted(f for fs in groups.values() for f in fs)==sorted(features)
        # Joint shuffling preserves relationships within each group.
        for kind, items in [('Individual',{f:[f] for f in features}),('Grouped',groups)]:
            rows=[]
            for label, cols in items.items():
                changes=[]
                for order in orders:
                    shuffled = X.copy()
                    shuffled[cols] = X[cols].to_numpy()[order]
                    changes.append(mae(y,model.predict(shuffled))-baseline)
                rows.append(dict(Task=task,Model=name,Type=kind,Feature=label,Members=';'.join(cols),Baseline_MAE_MW=baseline,Importance_MW=np.mean(changes),Repeat_SD_MW=np.std(changes,ddof=1),Importance_Percent=100*np.mean(changes)/baseline))
            permutation_rows.extend(rows)
            frame=pd.DataFrame(rows).sort_values('Importance_MW',ascending=False)
            print(f'\n{kind} permutation importance:',flush=True)
            print(frame[['Feature','Importance_MW','Repeat_SD_MW']].round(4).to_string(index=False))
            bar_plot(frame,'Feature','Importance_MW',f'{task} {name}: {kind} permutation',OUT/f'{tag}_{kind.lower()}_permutation.png','Increase in MAE (MW)')
        if name=='Random Forest':
            native=pd.DataFrame({'Feature':features,'Value':model.feature_importances_})
            metric='Impurity importance'
        else:
            # Both X and y standardized using training statistics only.
            native=pd.DataFrame({'Feature':features,'Value':model.coef_*Xtrain.std(ddof=0).to_numpy()/train[target].std(ddof=0)})
            native['Raw_Coefficient']=model.coef_
            metric='Standardized coefficient'
        native['Task']=task; native['Model']=name; native['Metric']=metric
        native_rows.extend(native.to_dict('records'))
        bar_plot(native,'Feature','Value',f'{task} {name}: {metric}',OUT/f'{tag}_native_importance.png',metric)
        background=Xtrain.iloc[background_idx]
        # Explain the random sample plus five worst forecasts; do not
        # include the deliberately selected errors in global importance.
        worst=np.argsort(-np.abs(y-pred),kind='stable')[:5]
        explain_idx=np.unique(np.concatenate([sample_idx,worst]))
        Xe=X.iloc[explain_idx]
        print('Computing SHAP (may take several minutes)...',flush=True)
        if name=='Random Forest':
            # Match scikit-learn's tree prediction input precision.
            Xe32 = Xe.astype(np.float32)
            background32 = background.astype(np.float32)
            method = 'Interventional Tree SHAP (float32 inputs)'
            background_count = len(background32)
            explainer=shap.TreeExplainer(model,data=background32,feature_perturbation='interventional',model_output='raw')
            explanation=explainer(Xe32,check_additivity=False)
            trial_reconstruction = np.asarray(explanation.base_values).reshape(-1) + np.asarray(explanation.values).sum(axis=1)
            trial_error = float(np.max(np.abs(trial_reconstruction-pred[explain_idx])))
            print(f'Interventional reconstruction error: {trial_error:.8f} MW',flush=True)
            if trial_error > .01 or not np.isfinite(trial_error):
                print('Using tree-path-dependent SHAP fallback; reference distribution changes.',flush=True)
                method = 'Tree-path-dependent Tree SHAP'
                background_count = 0
                explainer=shap.TreeExplainer(model,feature_perturbation='tree_path_dependent',model_output='raw')
                explanation=explainer(Xe32,check_additivity=False)
        else:
            method = 'Independent-background Linear SHAP'
            background_count = len(background)
            explainer=shap.LinearExplainer(model,shap.maskers.Independent(background,max_samples=100))
            explanation=explainer(Xe)
        values=np.asarray(explanation.values)
        bases=np.broadcast_to(np.asarray(explanation.base_values).reshape(-1),(len(Xe),))
        reconstructed=bases+values.sum(axis=1)
        max_diff=float(np.max(np.abs(reconstructed-pred[explain_idx])))
        assert np.allclose(reconstructed,pred[explain_idx],atol=.01,rtol=0), max_diff
        pos={idx:i for i,idx in enumerate(explain_idx)}
        global_pos=[pos[i] for i in sample_idx]
        global_exp=explanation[global_pos]
        global_values=values[global_pos]
        frame=pd.DataFrame({'Feature':features,'Mean_Absolute_SHAP_MW':np.abs(global_values).mean(axis=0),'Mean_Signed_SHAP_MW':global_values.mean(axis=0)})
        frame['Task']=task; frame['Model']=name; frame['Observations']=nsample; frame['SHAP_Method']=method
        shap_rows.extend(frame.to_dict('records'))
        print('\nSHAP importance:',flush=True)
        print(frame.sort_values('Mean_Absolute_SHAP_MW',ascending=False)[['Feature','Mean_Absolute_SHAP_MW']].round(4).to_string(index=False))
        shap.plots.bar(global_exp,max_display=len(features),show=False)
        save_plot(OUT/f'{tag}_shap_bar.png')
        shap.plots.beeswarm(global_exp,max_display=len(features),show=False)
        save_plot(OUT/f'{tag}_shap_beeswarm.png')
        # Dependence plots for the top three features plus all selected weather predictors.
        top=frame.nlargest(3,'Mean_Absolute_SHAP_MW').Feature.tolist()
        weather=[f for g in ['Temperature','Heating/cooling','Solar radiation','Wind'] for f in groups.get(g,[])]
        for f in dict.fromkeys(top+weather):
            j=features.index(f)
            plt.figure(figsize=(8,5))
            plt.scatter(X.iloc[sample_idx][f],global_values[:,j],s=12,alpha=.45)
            plt.axhline(0,color='black',linewidth=.7)
            plt.xlabel(f); plt.ylabel('SHAP contribution (MW)'); plt.title(f'{task} {name}: {f}')
            save_plot(OUT/f'{tag}_dependence_{f}.png')
        for rank,idx in enumerate(worst,1):
            p=pos[idx]
            shap.plots.waterfall(explanation[p],max_display=len(features),show=False)
            save_plot(OUT/f'{tag}_worst_error_{rank}.png')
            for j,f in enumerate(features):
                local_rows.append(dict(Task=task,Model=name,SHAP_Method=method,Error_Rank=rank,Timestamp=test.Timestamp.iloc[idx],Actual_MW=y[idx],Predicted_MW=pred[idx],Residual_MW=y[idx]-pred[idx],Base_Value_MW=bases[p],Feature=f,Feature_Value=X.iloc[idx,j],SHAP_MW=values[p,j]))
        checks.append(dict(Task=task,Model=name,MAE_MW=baseline,Global_SHAP_Observations=nsample,Background_Observations=background_count,SHAP_Method=method,Total_Explained_Observations=len(Xe),Max_SHAP_Reconstruction_Error_MW=max_diff))
        # Checkpoint completed models.
        for filename,rows in [('permutation_importance',permutation_rows),('shap_importance',shap_rows),('native_importance',native_rows),('largest_error_shap_explanations',local_rows),('verification',checks)]:
            pd.DataFrame(rows).to_csv(OUT/f'{filename}.csv',index=False)
        print(f'SHAP reconstruction maximum error: {max_diff:.8f} MW',flush=True)

assert len(checks)==4
assert len(shap_rows)==51
assert len(local_rows)==255
print('\n===== FINAL VERIFICATION =====')
print(pd.DataFrame(checks).to_string(index=False))
print('Models retrained: 0')
print('Permutation repetitions per feature/group:',REPEATS)
print('Total permutation evaluations:',len(permutation_rows)*REPEATS)
print('Global SHAP explanations:',sum(c['Global_SHAP_Observations'] for c in checks))
print('Largest errors explained: 20')
print('Duration (seconds):',round(perf_counter()-start,2))
print('Results directory:',OUT)
print('STEP 72 COMPLETED')

