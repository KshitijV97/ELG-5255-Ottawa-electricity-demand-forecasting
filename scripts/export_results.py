#!/usr/bin/env python3
"""Export committed evaluation rows for the static site; no model fitting."""
import csv
import json
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'coding/data/processed'
EVAL = DATA / 'final_model_evaluation'

def read(path):
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))

result = {'source': 'coding/data/processed/final_model_evaluation', 'tasks': {}}
metrics = read(EVAL / 'final_model_evaluation_results.csv')
importance = read(DATA / 'final_model_interpretability/permutation_importance.csv')
for task in ('Hourly', 'Daily'):
    rows = read(EVAL / f'{task.lower()}_test_2025_predictions.csv')
    inputs = read(DATA / f'{task.lower()}_test_population_holidays_solar_hc_wind.csv')
    if len(rows) != len(inputs):
        raise ValueError(f'{task}: feature and prediction row counts differ')
    # The evaluation sorts predictions by timestamp; sort features by the same target keys.
    inputs.sort(key=lambda x: (x['Target_Date'], int(x.get('Target_Hour', 0))))
    points = []
    for row, feature in zip(rows, inputs):
        expected = datetime.fromisoformat(feature['Target_Date'][:10]) + timedelta(hours=int(feature.get('Target_Hour', 0)))
        if row['Target_Date'][:10] != feature['Target_Date'][:10] or datetime.fromisoformat(row['Target_Timestamp']) != expected:
            raise ValueError('Prediction/feature dates do not align')
        points.append({'time': row['Target_Timestamp'], 'date': feature['Target_Date'][:10], 'hour': int(feature.get('Target_Hour', 0)), 'actual': float(row['Actual_MW']),
                       'predicted': float(row['Random_Forest_MW']),
                       'temperature': float(feature['Temperature_C' if task == 'Hourly' else 'Temperature_Mean_C'])})
    result['tasks'][task] = {'points': points,
        'metrics': [x for x in metrics if x['Task'] == task and x['Period'] == 'Test_2025'],
        'importance': [x for x in importance if x['Task'] == task and x['Model'] == 'Random Forest' and x['Type'] == 'Individual']}
(ROOT / 'docs/results.json').write_text(json.dumps(result, separators=(',', ':'), allow_nan=False) + '\n', encoding='utf-8')
