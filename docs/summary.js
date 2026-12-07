'use strict';
fetch('results.json').then(response => {
  if (!response.ok) throw new Error('Results unavailable');
  return response.json();
}).then(data => {
  const summary = document.getElementById('summary');
  summary.replaceChildren();
  for (const [task, label] of [['Hourly', 'Next hour'], ['Daily', 'Next-day minimum']]) {
    const entry = data.tasks[task];
    const forest = entry.metrics.find(row => row.Model === 'Random Forest');
    const persistence = entry.metrics.find(row => row.Model === 'Persistence');
    const card = document.createElement('article');
    card.className = 'metric';
    const heading = document.createElement('h3');
    heading.textContent = label;
    const value = document.createElement('strong');
    value.textContent = `${Number(forest.MAE_MW).toFixed(2)} MW MAE`;
    const detail = document.createElement('p');
    detail.textContent = `Persistence: ${Number(persistence.MAE_MW).toFixed(2)} MW MAE · ${entry.points.length.toLocaleString()} test observations`;
    card.append(heading, value, detail);
    summary.append(card);
  }
  const names = {Demand_t: 'most recent demand', Target_Hour: 'target hour', Demand_t_minus_1: 'demand one hour earlier', Baseload_d: 'most recent daily minimum', Temperature_Mean_C: 'daily mean temperature', HDD: 'heating degree days'};
  const describe = (task, label) => {
    const features = data.tasks[task].importance.slice().sort((a, b) => Number(b.Importance_MW) - Number(a.Importance_MW)).slice(0, 3).map(row => names[row.Feature] || row.Feature);
    return `${label}: ${features.join(', ')}.`;
  };
  document.getElementById('factors').textContent = `The strongest individual permutation-importance inputs on the test set were ${describe('Hourly', 'hourly model')} ${describe('Daily', 'daily model')} Shuffling each input independently increased the model’s prediction error; the detailed results list every input.`;
}).catch(() => {
  document.getElementById('summary').textContent = 'Results could not be loaded. Visit the results page to try again.';
  document.getElementById('factors').textContent = 'Feature importance could not be loaded.';
});
