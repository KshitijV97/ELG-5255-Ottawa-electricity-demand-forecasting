'use strict';
/*
 * Results page (results.html). Draws every chart from results.json as inline SVG.
 * Each chart names the quantity and unit on both axes. Shared helpers (dates, tick
 * values, abbreviation tooltips) come from site.js.
 */
const el = id => document.getElementById(id);
const NS = 'http://www.w3.org/2000/svg';
const { formatTimestamp, timestampValue, niceTicks } = window.OttawaSite;
const node = (tag, attrs = {}, text) => { const n = document.createElementNS(NS, tag); Object.entries(attrs).forEach(([k, v]) => n.setAttribute(k, v)); if (text !== undefined) n.textContent = text; return n; };
const fmt = x => Number(x).toFixed(2);
const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
const HOUR_MS = 3600e3;
const DAY_MS = 24 * HOUR_MS;

/** Tick values for a time axis: the first day of each month in the range, labelled by month. */
function monthTicks(xmin, xmax) {
  const ticks = [];
  const start = new Date(xmin);
  for (let y = start.getUTCFullYear(), m = start.getUTCMonth(); ; m++) {
    const t = Date.UTC(y, m, 1);
    if (t > xmax) break;
    if (t >= xmin) { const d = new Date(t); ticks.push([t, MONTHS[d.getUTCMonth()] + (d.getUTCMonth() === 0 ? ' ' + d.getUTCFullYear() : '')]); }
  }
  return ticks;
}

/** Number labels without trailing noise: 1,200 / 0.5 / -40. */
const tickLabel = v => Math.abs(v) >= 1000 ? Math.round(v).toLocaleString('en-CA') : String(Number(v.toPrecision(6)));

/**
 * Draw one chart.
 * axes.x / axes.y: { label: 'Quantity (unit)', ticks?: [[value, label], ...] }.
 * Without explicit ticks, tidy numeric ticks are chosen. A series may set `gap` (in x
 * units) so the line breaks instead of joining points across a gap in the data.
 */
function plot(title, description, series, axes) {
  const all = series.flatMap(s => s.points).filter(p => Number.isFinite(p[0]) && Number.isFinite(p[1]));
  if (!all.length) return;
  const fig = document.createElement('figure'), heading = document.createElement('h2'); heading.textContent = title; fig.append(heading);
  const W = 800, H = 340, m = { l: 78, r: 16, t: 16, b: 62 };
  const svg = node('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `${description} Horizontal axis: ${axes.x.label}. Vertical axis: ${axes.y.label}.` });
  const xs = all.map(p => p[0]), ys = all.map(p => p[1]);
  let xmin = Math.min(...xs), xmax = Math.max(...xs);
  if (axes.x.ticks) { xmin = Math.min(xmin, ...axes.x.ticks.map(t => t[0])); xmax = Math.max(xmax, ...axes.x.ticks.map(t => t[0])); }
  if (xmin === xmax) { xmin -= 1; xmax += 1; }
  const yr = niceTicks(Math.min(...ys, axes.y.zero ? 0 : Infinity), Math.max(...ys), 5);
  const xr = axes.x.ticks ? { lo: xmin, hi: xmax, ticks: axes.x.ticks } : (() => { const r = niceTicks(xmin, xmax, 6); return { lo: r.lo, hi: r.hi, ticks: r.ticks.map(v => [v, tickLabel(v)]) }; })();
  const pad = axes.x.pad || 0;
  const X = x => m.l + (W - m.l - m.r) * (x - xr.lo + pad) / (xr.hi - xr.lo + 2 * pad);
  const Y = y => H - m.b - (H - m.t - m.b) * (y - yr.lo) / (yr.hi - yr.lo);
  for (const v of yr.ticks) {
    svg.append(node('line', { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), stroke: v === 0 ? '#9fb3b6' : '#e3eaea' }));
    svg.append(node('text', { x: m.l - 8, y: Y(v) + 4, 'font-size': 12, 'text-anchor': 'end', fill: '#37545a' }, tickLabel(v)));
  }
  for (const [v, label] of xr.ticks) {
    svg.append(node('line', { x1: X(v), x2: X(v), y1: H - m.b, y2: H - m.b + 5, stroke: '#37545a' }));
    const anchor = X(v) > W - m.r - 30 ? 'end' : X(v) < m.l + 20 ? 'start' : 'middle';
    svg.append(node('text', { x: X(v), y: H - m.b + 19, 'font-size': 12, 'text-anchor': anchor, fill: '#37545a' }, label));
  }
  svg.append(node('path', { d: `M${m.l} ${m.t}V${H - m.b}H${W - m.r}`, fill: 'none', stroke: '#37545a' }));
  svg.append(node('text', { x: m.l + (W - m.l - m.r) / 2, y: H - 12, 'font-size': 13, 'font-weight': 600, 'text-anchor': 'middle', fill: '#172c36' }, axes.x.label));
  const cy = m.t + (H - m.t - m.b) / 2;
  svg.append(node('text', { x: 16, y: cy, 'font-size': 13, 'font-weight': 600, 'text-anchor': 'middle', fill: '#172c36', transform: `rotate(-90 16 ${cy})` }, axes.y.label));
  series.forEach(s => {
    let path = '', prev = null;
    s.points.forEach((p, i) => {
      if (!Number.isFinite(p[0]) || !Number.isFinite(p[1])) { prev = null; return; }
      const move = s.dots || (s.segments && i % 2 === 0) || prev === null || (s.gap && p[0] - prev > s.gap);
      path += (move ? 'M' : 'L') + X(p[0]).toFixed(1) + ' ' + Y(p[1]).toFixed(1) + (s.dots ? 'h0.4' : '');
      prev = p[0];
    });
    svg.append(node('path', { d: path, fill: 'none', stroke: s.color, 'stroke-width': s.width || 1.5, opacity: s.opacity || 1, 'stroke-linecap': s.dots ? 'round' : 'butt' }));
  });
  fig.append(svg);
  const cap = document.createElement('figcaption'); cap.textContent = description; fig.append(cap); el('charts').append(fig);
}

function groups(points, key) { const map = new Map(); points.forEach(p => { const k = key(p); const a = map.get(k) || []; a.push(Math.abs(p.actual - p.predicted)); map.set(k, a); }); return [...map].sort((a, b) => a[0] - b[0]).map(([k, v]) => [k, v.reduce((a, b) => a + b, 0) / v.length]); }

function addList(title, items, note) {
  const section = document.createElement('section'), h = document.createElement('h2'); h.textContent = title; section.append(h);
  const list = document.createElement('ol'); items.forEach(t => { const li = document.createElement('li'); li.textContent = t; list.append(li); }); section.append(list);
  if (note) { const p = document.createElement('p'); p.textContent = note; section.append(p); }
  el('charts').append(section);
}

const TASKS = {
  Hourly: {
    status: (n, first, last) => `Next-hour forecasts: each made 1 hour ahead, from data up to the end of the previous hour. Target hours from ${formatTimestamp(first)} to ${formatTimestamp(last)} EST (IESO hour-ending convention), ${n.toLocaleString('en-CA')} hours scored.`,
    demand: 'Demand (MW)', window: 24, step: HOUR_MS, windowLabel: 'Hours from the highest observed load (h)',
  },
  Daily: {
    status: (n, first, last) => `Next-day minimum forecasts: each made at midnight for the lowest hourly demand of the 24 hours that follow. Target days from ${formatTimestamp(first)} to ${formatTimestamp(last)}, ${n.toLocaleString('en-CA')} days scored.`,
    demand: 'Daily minimum demand (MW)', window: 3, step: DAY_MS, windowLabel: 'Days from the highest observed daily minimum (d)',
  },
};

function render(data) {
  const task = el('task').value, cfg = TASKS[task], d = data.tasks[task], p = d.points, m = d.metrics.find(x => x.Model === 'Random Forest');
  el('status').textContent = cfg.status(p.length, p[0].time, p[p.length - 1].time);
  el('metrics').replaceChildren(); el('charts').replaceChildren();
  const peak = p.reduce((a, b) => a.actual > b.actual ? a : b);
  const mape = 100 * p.reduce((a, v) => a + Math.abs((v.actual - v.predicted) / v.actual), 0) / p.length;
  const cards = [['MAE', fmt(m.MAE_MW) + ' MW'], ['MAPE', fmt(mape) + '%'], ['RMSE', fmt(m.RMSE_MW) + ' MW'], ['R²', fmt(m.R2)], ['NMAE', fmt(m.NMAE_Percent) + '%'], ['Peak error', fmt(peak.predicted - peak.actual) + ' MW']];
  cards.forEach(([a, b]) => { const c = document.createElement('div'); c.className = 'metric'; const s = document.createElement('strong'); s.textContent = b; c.append(s, document.createTextNode(a)); el('metrics').append(c); });

  const colors = ['#096d80', '#c44d20'];
  const t = p.map(v => timestampValue(v.time));
  const time = { label: 'Date (2025, EST)', ticks: monthTicks(Math.min(...t), Math.max(...t)) };
  const gap = 1.5 * cfg.step;
  plot('Actual and predicted through 2025', 'Teal: actual demand; orange: Random Forest forecast. Breaks in the lines are excluded hours or days.',
    [{ points: p.map((v, i) => [t[i], v.actual]), color: colors[0], gap }, { points: p.map((v, i) => [t[i], v.predicted]), color: colors[1], gap }],
    { x: time, y: { label: cfg.demand } });

  const idx = p.indexOf(peak), win = p.slice(Math.max(0, idx - cfg.window), idx + cfg.window + 1), t0 = timestampValue(peak.time);
  const rel = v => (timestampValue(v.time) - t0) / cfg.step;
  plot('Around the highest observed load', `Retained observations either side of ${formatTimestamp(peak.time)}. Teal: actual; orange: forecast.`,
    [{ points: win.map(v => [rel(v), v.actual]), color: colors[0], gap: 1.5 }, { points: win.map(v => [rel(v), v.predicted]), color: colors[1], gap: 1.5 }],
    { x: { label: cfg.windowLabel }, y: { label: cfg.demand } });

  const lo = Math.min(...p.map(v => v.actual)), hi = Math.max(...p.map(v => v.actual));
  plot('Actual versus predicted', 'Each dot is one forecast. The dark line marks perfect agreement; dots below it are underforecasts.',
    [{ points: p.map(v => [v.actual, v.predicted]), color: colors[0], opacity: .4, width: 2, dots: true }, { points: [[lo, lo], [hi, hi]], color: '#172c36' }],
    { x: { label: 'Actual ' + cfg.demand.charAt(0).toLowerCase() + cfg.demand.slice(1) }, y: { label: 'Predicted ' + cfg.demand.charAt(0).toLowerCase() + cfg.demand.slice(1) } });

  plot('Residual over time', 'Residual means actual minus predicted: above zero the forecast was too low, below zero too high.',
    [{ points: p.map((v, i) => [t[i], v.actual - v.predicted]), color: colors[0], gap, width: 1 }],
    { x: time, y: { label: 'Residual, actual − predicted (MW)', zero: true } });

  const residual = p.map(v => v.actual - v.predicted), rmin = Math.min(...residual), rmax = Math.max(...residual), nb = 30, bins = Array(nb).fill(0);
  residual.forEach(v => bins[Math.min(nb - 1, Math.floor(nb * (v - rmin) / (rmax - rmin)))]++);
  const bw = (rmax - rmin) / nb;
  plot('Residual distribution', `How often each size of residual occurred, in ${bw.toFixed(1)} MW wide bins.`,
    [{ points: bins.flatMap((n, i) => [[rmin + (i + .5) * bw, 0], [rmin + (i + .5) * bw, n]]), color: colors[0], width: Math.max(2, 600 / nb - 4), segments: true }],
    { x: { label: 'Residual, actual − predicted (MW)' }, y: { label: task === 'Hourly' ? 'Number of hours' : 'Number of days', zero: true } });

  if (task === 'Hourly') plot('MAE by hour', 'Average size of the miss for each target hour of the day.',
    [{ points: groups(p, v => v.hour), color: colors[1] }],
    { x: { label: 'Target hour (hour ending, 1–24, EST)', ticks: [1, 4, 8, 12, 16, 20, 24].map(h => [h, String(h)]) }, y: { label: 'MAE (MW)', zero: true } });
  plot('MAE by month', 'Average size of the miss for target dates in each month of 2025.',
    [{ points: groups(p, v => Number(v.date.slice(5, 7))), color: colors[1] }],
    { x: { label: 'Month of 2025', ticks: MONTHS.map((n, i) => [i + 1, n]) }, y: { label: 'MAE (MW)', zero: true } });
  plot('MAE by observed temperature', `Average size of the miss within 5 °C temperature bins; each point sits at its bin's lower edge.${task === 'Daily' ? ' Daily uses the current-day mean temperature.' : ''}`,
    [{ points: groups(p, v => Math.floor(v.temperature / 5) * 5), color: colors[1] }],
    { x: { label: task === 'Hourly' ? 'Observed temperature (°C)' : 'Daily mean temperature (°C)' }, y: { label: 'MAE (MW)', zero: true } });

  const imp = d.importance.slice().sort((a, b) => Number(b.Importance_MW) - Number(a.Importance_MW));
  addList('Permutation importance · 2025', imp.map(v => `${v.Feature}: ${fmt(v.Importance_MW)} MW increase in MAE when shuffled`));
  const top = p.slice().sort((a, b) => b.actual - a.actual).slice(0, 10);
  addList(task === 'Hourly' ? 'Ten highest observed loads' : 'Ten highest observed daily minimums',
    top.map(v => `${formatTimestamp(v.time)}: actual ${fmt(v.actual)} MW; forecast ${fmt(v.predicted)} MW; forecast minus actual ${fmt(v.predicted - v.actual)} MW`),
    `Average forecast minus actual across these ten: ${fmt(top.reduce((a, v) => a + v.predicted - v.actual, 0) / top.length)} MW. Negative values mean the forecast was too low.`);

  const names = ['Persistence', 'Linear Regression', 'Random Forest'];
  plot('Model comparison · MAE', 'Average size of the miss on the same 2025 test observations; lower is better.',
    [{ points: names.flatMap((name, i) => { const v = Number(d.metrics.find(x => x.Model === name).MAE_MW); return [[i + 1, 0], [i + 1, v]]; }), color: colors[0], width: 40, segments: true }],
    { x: { label: 'Model', ticks: names.map((n, i) => [i + 1, n]), pad: 0.5 }, y: { label: 'MAE (MW)', zero: true } });

  const table = document.createElement('table'); table.innerHTML = '<thead><tr><th scope="col">Model</th><th scope="col">MAE (MW)</th><th scope="col">RMSE (MW)</th><th scope="col">R²</th></tr></thead>';
  const body = document.createElement('tbody'); d.metrics.forEach(v => { const tr = document.createElement('tr'); [v.Model, fmt(v.MAE_MW), fmt(v.RMSE_MW), fmt(v.R2)].forEach(x => { const td = document.createElement('td'); td.textContent = x; tr.append(td); }); body.append(tr); });
  table.append(body); el('table').replaceChildren(table);
}

fetch('results.json').then(r => { if (!r.ok) throw Error(r.status); return r.json(); }).then(data => { el('task').addEventListener('change', () => render(data)); render(data); }).catch(() => { el('status').textContent = 'Could not load results.json. Serve this site over HTTP or visit the published site.'; });
