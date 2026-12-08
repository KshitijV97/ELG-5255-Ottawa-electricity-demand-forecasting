/*
 * Last-seven-days comparison of forecast vs actual demand.
 *
 * Reads data/history.json, written daily by scripts/daily_forecast_check.py.
 * `flatten` and `niceRange` are pure and unit-tested in Node; the rest draws
 * an SVG chart and a table in the browser.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.OttawaHistory = factory();
    document.addEventListener("DOMContentLoaded", () => root.OttawaHistory.init());
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  const SERIES = [
    { key: "actual", label: "Actual", css: "var(--viz-actual)", width: 2.5, dash: "" },
    { key: "random_forest", label: "Random forest", css: "var(--viz-forest)", width: 2, dash: "" },
    { key: "persistence", label: "Persistence", css: "var(--viz-persist)", width: 1.5, dash: "5 4" },
  ];
  const SVG_NS = "http://www.w3.org/2000/svg";

  /** One point per forecast hour, oldest first, with the day each belongs to. */
  function flatten(history) {
    const points = [];
    const days = Object.keys(history.days || {}).sort();
    for (const day of days) {
      for (const r of history.days[day].records) {
        points.push({ day, hourEnding: r.hour_ending, ...r });
      }
    }
    return { points, days };
  }

  /** Round a data range outwards to tidy axis bounds and ticks. */
  function niceRange(min, max, count) {
    const span = Math.max(max - min, 1);
    const raw = span / count;
    const magnitude = 10 ** Math.floor(Math.log10(raw));
    const step = [1, 2, 5, 10].map((m) => m * magnitude).find((s) => s >= raw);
    const lo = Math.floor(min / step) * step;
    const hi = Math.ceil(max / step) * step;
    const ticks = [];
    for (let v = lo; v <= hi + step / 2; v += step) ticks.push(v);
    return { lo, hi, ticks };
  }

  function el(name, attrs, text) {
    const node = document.createElementNS(SVG_NS, name);
    for (const [k, v] of Object.entries(attrs || {})) node.setAttribute(k, v);
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function shortDay(iso) {
    const [y, m, d] = iso.split("-").map(Number);
    return new Date(Date.UTC(y, m - 1, d)).toLocaleDateString("en-GB", {
      day: "numeric",
      month: "short",
      timeZone: "UTC",
    });
  }

  function hourLabel(point) {
    const start = String(point.hourEnding - 1).padStart(2, "0");
    const end = String(point.hourEnding % 24).padStart(2, "0");
    return `${shortDay(point.day)}, ${start}:00–${end}:00 EST`;
  }

  function drawChart(container, flat) {
    const W = 900;
    const H = 350;
    const m = { l: 72, r: 12, t: 16, b: 58 };
    const { points } = flat;
    const values = points.flatMap((p) => SERIES.map((s) => p[s.key]));
    const y = niceRange(Math.min(...values), Math.max(...values), 5);
    const x = (i) => m.l + (i / Math.max(points.length - 1, 1)) * (W - m.l - m.r);
    const yy = (v) => m.t + (1 - (v - y.lo) / (y.hi - y.lo)) * (H - m.t - m.b);

    const svg = el("svg", {
      viewBox: `0 0 ${W} ${H}`,
      role: "img",
      "aria-label": `Hourly demand forecast against actual demand for the last ${flat.days.length} days. A table of daily errors follows.`,
    });
    for (const tick of y.ticks) {
      svg.append(el("line", { x1: m.l, x2: W - m.r, y1: yy(tick), y2: yy(tick), class: "grid" }));
      svg.append(el("text", { x: m.l - 8, y: yy(tick) + 4, class: "axis", "text-anchor": "end" }, String(tick)));
    }
    const midY = m.t + (H - m.t - m.b) / 2;
    svg.append(el("text", { x: 16, y: midY, class: "axis-title", "text-anchor": "middle", transform: `rotate(-90 16 ${midY})` }, "Ottawa zone demand (MW)"));
    svg.append(el("text", { x: m.l + (W - m.l - m.r) / 2, y: H - 8, class: "axis-title", "text-anchor": "middle" }, "Day and hour (EST); each day runs 00:00 to 24:00"));
    points.forEach((p, i) => {
      if (p.hourEnding === 1) {
        svg.append(el("line", { x1: x(i), x2: x(i), y1: m.t, y2: H - m.b, class: "daysep" }));
        svg.append(el("text", { x: x(i) + 4, y: H - m.b + 18, class: "axis" }, shortDay(p.day)));
      }
    });
    for (const s of [...SERIES].reverse()) {
      const d = points.map((p, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${yy(p[s.key]).toFixed(1)}`).join("");
      const path = el("path", { d, fill: "none", stroke: s.css, "stroke-width": s.width, "stroke-linejoin": "round" });
      if (s.dash) path.setAttribute("stroke-dasharray", s.dash);
      svg.append(path);
    }

    const cross = el("line", { y1: m.t, y2: H - m.b, class: "cross", visibility: "hidden" });
    const dots = SERIES.map((s) => el("circle", { r: 4.5, fill: s.css, class: "dot", visibility: "hidden" }));
    svg.append(cross, ...dots);
    const hit = el("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: "transparent" });
    svg.append(hit);

    const tip = document.createElement("div");
    tip.className = "tip";
    tip.hidden = true;
    const hide = () => {
      tip.hidden = true;
      cross.setAttribute("visibility", "hidden");
      dots.forEach((d) => d.setAttribute("visibility", "hidden"));
    };
    hit.addEventListener("pointermove", (event) => {
      const box = svg.getBoundingClientRect();
      const px = ((event.clientX - box.left) / box.width) * W;
      const i = Math.min(points.length - 1, Math.max(0, Math.round(((px - m.l) / (W - m.l - m.r)) * (points.length - 1))));
      const p = points[i];
      cross.setAttribute("x1", x(i));
      cross.setAttribute("x2", x(i));
      cross.setAttribute("visibility", "visible");
      SERIES.forEach((s, k) => {
        dots[k].setAttribute("cx", x(i));
        dots[k].setAttribute("cy", yy(p[s.key]));
        dots[k].setAttribute("visibility", "visible");
      });
      tip.replaceChildren();
      const head = document.createElement("strong");
      head.textContent = hourLabel(p);
      tip.append(head);
      for (const s of SERIES) {
        const row = document.createElement("div");
        row.textContent = `${s.label}: ${p[s.key].toFixed(0)} MW`;
        tip.append(row);
      }
      tip.hidden = false;
      const left = (x(i) / W) * box.width;
      tip.style.left = `${Math.min(left + 12, box.width - tip.offsetWidth)}px`;
    });
    hit.addEventListener("pointerleave", hide);
    container.replaceChildren(svg, tip);
  }

  function drawLegend(container) {
    container.replaceChildren(
      ...SERIES.map((s) => {
        const item = document.createElement("span");
        const swatch = document.createElement("i");
        swatch.style.background = s.dash ? "transparent" : s.css;
        swatch.style.borderTop = `3px ${s.dash ? "dashed" : "solid"} ${s.css}`;
        item.append(swatch, s.label);
        return item;
      }),
    );
  }

  function drawTable(table, history, flat) {
    const head = "<thead><tr><th>Day (EST)</th><th>Hours scored</th><th>Random forest</th><th>Linear regression</th><th>Persistence</th></tr></thead>";
    const rows = [...flat.days].reverse().map((day) => {
      const d = history.days[day];
      const cells = [d.random_forest_mae, d.linear_regression_mae, d.persistence_mae];
      const best = Math.min(...cells);
      const tds = cells.map((v) => `<td${v === best ? ' class="best"' : ""}>${v.toFixed(1)}</td>`).join("");
      return `<tr><th scope="row">${shortDay(day)}</th><td>${d.hours}</td>${tds}</tr>`;
    });
    table.innerHTML = `<caption>MAE of the next-hour forecasts for each day, in MW (lower is better)</caption>${head}<tbody>${rows.join("")}</tbody>`;
  }

  async function init() {
    const section = document.getElementById("history");
    if (!section) return;
    const note = document.getElementById("history-status");
    try {
      const response = await fetch("data/history.json", { cache: "no-cache" });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const history = await response.json();
      const flat = flatten(history);
      if (!flat.points.length) throw new Error("no days recorded yet");
      drawLegend(document.getElementById("history-legend"));
      drawChart(document.getElementById("history-chart"), flat);
      drawTable(document.getElementById("history-table"), history, flat);
      const first = flat.days[0];
      const last = flat.days[flat.days.length - 1];
      const site = typeof OttawaSite !== "undefined" ? OttawaSite : null;
      const updated = site ? site.formatUtc(history.updated_at) : history.updated_at;
      const year = last.slice(0, 4);
      note.textContent = `Showing next-hour forecasts for every hour from ${shortDay(first)} to ${shortDay(last)} ${year} (EST), each made 1 hour ahead. Last updated ${updated}. Solar input: ${history.sources.solar}.`;
    } catch (error) {
      note.textContent = `No comparison available yet (${error.message}). It appears after the first daily run.`;
    }
  }

  return { flatten, niceRange, init };
});
