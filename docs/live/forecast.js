/*
 * Forward forecast panel on docs/live/index.html.
 *
 * Reads forecast.json (written hourly by scripts/live_forecast.py to the
 * forecast-data branch) and models/forward_backtest.json (typical error by
 * distance ahead, measured on 2025). Shows the next hour, today's and tomorrow's
 * minimum, and a chart of recent demand plus the forecast.
 *
 * The pure helpers at the top are unit-tested in Node (tests/node_forecast.js).
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.OttawaForecast = factory();
    document.addEventListener("DOMContentLoaded", () => root.OttawaForecast.init());
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  const HOUR = 3600e3;
  const EST_OFFSET = -5 * HOUR; // IESO and the models use fixed EST, no daylight saving
  const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  const pad = (n) => String(n).padStart(2, "0");

  /** "YYYY-MM-DD HH:MM" (EST wall clock) for a UTC instant in ms. */
  function estLabel(ms) {
    const d = new Date(ms + EST_OFFSET);
    return `${d.getUTCFullYear()}-${pad(d.getUTCMonth() + 1)}-${pad(d.getUTCDate())} ${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}`;
  }

  /** UTC ms for an EST wall-clock "YYYY-MM-DD HH:MM" label. */
  function estToMs(label) {
    const [day, time = "00:00"] = label.split(" ");
    const [y, m, d] = day.split("-").map(Number);
    const [h, min] = time.split(":").map(Number);
    return Date.UTC(y, m - 1, d, h, min) - EST_OFFSET;
  }

  /**
   * The hour after the one in progress, and today's/tomorrow's EST dates.
   * `nextEnd` is its hour-ending label, the key used in forecast.json.
   */
  function clock(nowMs) {
    const startOfHour = Math.floor(nowMs / HOUR) * HOUR;
    const nextStart = startOfHour + HOUR;
    const today = estLabel(nowMs).slice(0, 10);
    const tomorrow = estLabel(nowMs + 24 * HOUR).slice(0, 10);
    return { nextStart: estLabel(nextStart), nextEnd: estLabel(nextStart + HOUR), today, tomorrow };
  }

  /** Pick what the headline cards show from a forecast document. */
  function headline(doc, nowMs) {
    const c = clock(nowMs);
    const next = doc.hourly.find((h) => h.time === c.nextEnd) || null;
    const day = (date) => doc.daily.find((d) => d.date === date) || null;
    return { clock: c, next, today: day(c.today), tomorrow: day(c.tomorrow) };
  }

  /** Typical error band at a distance ahead (1-based), from the backtest. */
  function band(backtest, kind, ahead) {
    const rows = backtest && backtest[kind] && backtest[kind].random_forest;
    if (!rows || !rows.length) return null;
    return rows[Math.min(ahead, rows.length) - 1];
  }

  /** "8 Dec 2026, 21:00" style label for an EST wall-clock string. */
  function niceLabel(label) {
    const [day, time] = label.split(" ");
    const [y, m, d] = day.split("-").map(Number);
    return `${d} ${MONTHS[m - 1]} ${y}${time ? `, ${time}` : ""}`;
  }

  // ------------------------------------------------------------------- browser

  /** Raw URL of the data branch when served from <owner>.github.io/<repo>/. */
  function dataBranchUrl(loc) {
    const m = /^([^.]+)\.github\.io$/.exec(loc.hostname);
    const repo = loc.pathname.split("/").filter(Boolean)[0];
    return m && repo ? `https://raw.githubusercontent.com/${m[1]}/${repo}/forecast-data/forecast.json` : null;
  }

  async function getJson(url) {
    const response = await fetch(url, { cache: "no-cache" });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const text = await response.text();
    if (!text.trim()) throw new Error(`${url} is empty`);
    return JSON.parse(text);
  }

  async function loadForecast(base) {
    const remote = dataBranchUrl(window.location);
    if (remote) {
      try {
        return await getJson(remote);
      } catch (error) {
        console.warn("Falling back to the copy deployed with the site", error);
      }
    }
    return getJson(`${base}data/forecast.json`);
  }

  const SVG_NS = "http://www.w3.org/2000/svg";
  function svgEl(name, attrs, text) {
    const n = document.createElementNS(SVG_NS, name);
    for (const [k, v] of Object.entries(attrs || {})) n.setAttribute(k, v);
    if (text !== undefined) n.textContent = text;
    return n;
  }

  function card(title, value, lines) {
    const c = document.createElement("article");
    c.className = "metric";
    const h = document.createElement("h3");
    h.textContent = title;
    const v = document.createElement("strong");
    v.textContent = value;
    c.append(h, v);
    for (const line of lines) {
      const p = document.createElement("p");
      p.textContent = line;
      c.append(p);
    }
    return c;
  }

  const rangeText = (b) =>
    b ? `In the 2025 backtest at this distance ahead, 80% of forecasts were between ${Math.round(-b.p10)} MW below and ${Math.round(b.p90)} MW above the actual figure (average miss ${Math.round(b.mae)} MW).` : "";

  function drawCards(container, doc, backtest, nowMs) {
    const h = headline(doc, nowMs);
    const cards = [];
    if (h.next && h.next.random_forest !== null) {
      cards.push(
        card(`Next hour · ${h.clock.nextStart.slice(11)}–${h.clock.nextEnd.slice(11)} EST`, `${Math.round(h.next.random_forest)} MW`, [
          `${h.next.hours_ahead} hours after the latest published reading.`,
          rangeText(band(backtest, "hourly", h.next.hours_ahead)),
        ]),
      );
    } else {
      cards.push(card("Next hour", "Not available", ["The latest forecast does not reach this hour yet; it refreshes every hour."]));
    }
    for (const [label, entry, date] of [["Today's minimum", h.today, h.clock.today], ["Tomorrow's minimum", h.tomorrow, h.clock.tomorrow]]) {
      if (entry) {
        cards.push(
          card(`${label} · ${niceLabel(date)}`, `${Math.round(entry.random_forest)} MW`, [
            "Lowest single hour of the day (00:00–24:00 EST).",
            rangeText(band(backtest, "daily", entry.days_ahead)),
          ]),
        );
      } else {
        cards.push(card(`${label} · ${niceLabel(date)}`, "Not available", ["Waiting for the inputs this forecast needs."]));
      }
    }
    container.replaceChildren(...cards);
  }

  function drawChart(container, doc, backtest, nowMs) {
    const W = 900, H = 360, m = { l: 72, r: 12, t: 16, b: 58 };
    const actual = doc.recent_actual.map((r) => [estToMs(r.time), r.actual]);
    const fc = doc.hourly.filter((r) => r.random_forest !== null).map((r) => {
      const b = band(backtest, "hourly", r.hours_ahead);
      // Band: forecast minus the 10th..90th percentile of (forecast - actual).
      return { t: estToMs(r.time), y: r.random_forest, lo: b ? r.random_forest - b.p90 : r.random_forest, hi: b ? r.random_forest - b.p10 : r.random_forest };
    });
    const ts = [...actual.map((p) => p[0]), ...fc.map((p) => p.t)];
    const ys = [...actual.map((p) => p[1]), ...fc.flatMap((p) => [p.lo, p.hi])];
    const t0 = Math.min(...ts), t1 = Math.max(...ts);
    const site = typeof OttawaSite !== "undefined" ? OttawaSite : null;
    const yr = site ? site.niceTicks(Math.min(...ys), Math.max(...ys), 5) : { lo: Math.min(...ys), hi: Math.max(...ys), ticks: [] };
    const X = (t) => m.l + ((t - t0) / (t1 - t0)) * (W - m.l - m.r);
    const Y = (v) => H - m.b - ((v - yr.lo) / (yr.hi - yr.lo)) * (H - m.t - m.b);
    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Recent Ottawa demand and the forecast to the end of tomorrow, with the typical error range shaded." });
    for (const v of yr.ticks) {
      svg.append(svgEl("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), class: "grid" }));
      svg.append(svgEl("text", { x: m.l - 8, y: Y(v) + 4, class: "axis", "text-anchor": "end" }, String(v)));
    }
    // EST midnights: UTC midnight minus the (negative) EST offset.
    for (let t = Math.ceil((t0 + EST_OFFSET) / (24 * HOUR)) * 24 * HOUR - EST_OFFSET; t <= t1; t += 24 * HOUR) {
      svg.append(svgEl("line", { x1: X(t), x2: X(t), y1: m.t, y2: H - m.b, class: "daysep" }));
      if (X(t) < W - m.r - 50) svg.append(svgEl("text", { x: X(t) + 4, y: H - m.b + 18, class: "axis" }, niceLabel(estLabel(t).slice(0, 10)).replace(/ \d{4}$/, "")));
    }
    const midY = m.t + (H - m.t - m.b) / 2;
    svg.append(svgEl("text", { x: 16, y: midY, class: "axis-title", "text-anchor": "middle", transform: `rotate(-90 16 ${midY})` }, "Ottawa zone demand (MW)"));
    svg.append(svgEl("text", { x: m.l + (W - m.l - m.r) / 2, y: H - 8, class: "axis-title", "text-anchor": "middle" }, "Date and hour (EST)"));
    if (fc.length) {
      const top = fc.map((p) => `${X(p.t).toFixed(1)},${Y(p.hi).toFixed(1)}`);
      const bottom = fc.slice().reverse().map((p) => `${X(p.t).toFixed(1)},${Y(p.lo).toFixed(1)}`);
      svg.append(svgEl("polygon", { points: [...top, ...bottom].join(" "), fill: "var(--viz-forest)", opacity: 0.15 }));
    }
    const line = (pts, css, width, dash) => {
      const p = svgEl("path", { d: pts.map((q, i) => `${i ? "L" : "M"}${X(q[0]).toFixed(1)},${Y(q[1]).toFixed(1)}`).join(""), fill: "none", stroke: css, "stroke-width": width });
      if (dash) p.setAttribute("stroke-dasharray", dash);
      svg.append(p);
    };
    line(actual, "var(--viz-actual)", 2.5);
    line([...actual.slice(-1), ...fc.map((p) => [p.t, p.y])], "var(--viz-forest)", 2, "6 4");
    if (nowMs >= t0 && nowMs <= t1) {
      svg.append(svgEl("line", { x1: X(nowMs), x2: X(nowMs), y1: m.t, y2: H - m.b, stroke: "var(--viz-persist)", "stroke-width": 1.5 }));
      svg.append(svgEl("text", { x: X(nowMs) + 4, y: m.t + 12, class: "axis" }, "now"));
    }
    container.replaceChildren(svg);
  }

  /** Summary sentence for the published-hours comparison. */
  function compareSummary(compared) {
    if (!compared || !compared.hours.length) return "No published hours to compare yet.";
    const first = compared.hours[0].time, last = compared.hours[compared.hours.length - 1].time;
    const logged = compared.logged ? `${compared.logged} logged, ${compared.hours.length - compared.logged} replayed` : "all replayed so far";
    return `${niceLabel(first)} to ${niceLabel(last)} EST (hour ending): average miss ${compared.mae} MW over ${compared.hours.length} hours (${logged}).`;
  }

  function drawComparison(doc) {
    const compared = doc.last_published_hours;
    document.getElementById("compare-status").textContent = compareSummary(compared);
    if (!compared || !compared.hours.length) return;
    const rows = compared.hours;
    const W = 900, H = 300, m = { l: 72, r: 12, t: 16, b: 58 };
    const ys = rows.flatMap((r) => [r.actual, r.forecast]);
    const site = typeof OttawaSite !== "undefined" ? OttawaSite : null;
    const yr = site ? site.niceTicks(Math.min(...ys), Math.max(...ys), 4) : { lo: Math.min(...ys), hi: Math.max(...ys), ticks: [] };
    const X = (i) => m.l + (i / Math.max(rows.length - 1, 1)) * (W - m.l - m.r);
    const Y = (v) => H - m.b - ((v - yr.lo) / (yr.hi - yr.lo)) * (H - m.t - m.b);
    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Forecast and actual demand for the last 12 published hours. A table with each hour follows." });
    for (const v of yr.ticks) {
      svg.append(svgEl("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), class: "grid" }));
      svg.append(svgEl("text", { x: m.l - 8, y: Y(v) + 4, class: "axis", "text-anchor": "end" }, String(v)));
    }
    rows.forEach((r, i) => {
      const lastIndex = rows.length - 1;
      const show = i === lastIndex || (i % 2 === lastIndex % 2 && i !== lastIndex - 1);
      if (show) svg.append(svgEl("text", { x: X(i), y: H - m.b + 18, class: "axis", "text-anchor": i === lastIndex ? "end" : i === 0 ? "start" : "middle" }, r.time.slice(11)));
    });
    const midY = m.t + (H - m.t - m.b) / 2;
    svg.append(svgEl("text", { x: 16, y: midY, class: "axis-title", "text-anchor": "middle", transform: `rotate(-90 16 ${midY})` }, "Ottawa zone demand (MW)"));
    svg.append(svgEl("text", { x: m.l + (W - m.l - m.r) / 2, y: H - 8, class: "axis-title", "text-anchor": "middle" }, "Hour ending (EST)"));
    const path = (key, css, width, dash) => {
      const p = svgEl("path", { d: rows.map((r, i) => `${i ? "L" : "M"}${X(i).toFixed(1)},${Y(r[key]).toFixed(1)}`).join(""), fill: "none", stroke: css, "stroke-width": width });
      if (dash) p.setAttribute("stroke-dasharray", dash);
      svg.append(p);
    };
    path("actual", "var(--viz-actual)", 2.5);
    path("forecast", "var(--viz-forest)", 2, "6 4");
    const chart = document.getElementById("compare-chart");
    if (chart) chart.replaceChildren(svg);
    const body = rows.slice().reverse().map((r) =>
      `<tr><th scope="row">${niceLabel(r.time)}</th><td>${r.forecast.toFixed(0)}</td><td>${r.actual.toFixed(0)}</td><td>${r.error > 0 ? "+" : ""}${r.error.toFixed(0)}</td><td>${r.hours_ahead}</td><td>${r.source}</td></tr>`,
    );
    const table = document.getElementById("compare-table");
    if (!table) return;
    table.innerHTML =
      "<caption>Demand in MW. Miss = forecast minus actual (negative: forecast too low).</caption><thead><tr><th>Hour ending (EST)</th><th>Forecast</th><th>Actual</th><th>Miss</th><th>Hours after latest data</th><th>Source</th></tr></thead><tbody>" +
      body.join("") + "</tbody>";
  }

  async function init() {
    const section = document.getElementById("forecast");
    if (!section) return;
    // data-base: path from this page to docs/live/ (empty on the live page itself).
    const base = section.dataset.base || "";
    const note = document.getElementById("forecast-status");
    try {
      const [doc, backtest] = await Promise.all([loadForecast(base), getJson(`${base}models/forward_backtest.json`).catch(() => null)]);
      const now = Date.now();
      drawCards(document.getElementById("forecast-cards"), doc, backtest, now);
      const chart = document.getElementById("forecast-chart");
      if (chart) drawChart(chart, doc, backtest, now);
      if (document.getElementById("compare")) drawComparison(doc);
      const site = typeof OttawaSite !== "undefined" ? OttawaSite : null;
      const updated = site ? site.formatUtc(doc.generated_at) : doc.generated_at;
      note.textContent = `Latest published Ottawa demand: ${niceLabel(doc.latest_demand_hour)} EST (hour ending). Everything after that is forecast. Forecast updated ${updated}; it refreshes every hour.`;
    } catch (error) {
      console.warn("Forecast unavailable", error);
      if ("hideIfMissing" in section.dataset) {
        section.hidden = true; // e.g. the home page shows nothing until a forecast exists
        return;
      }
      const compareNote = document.getElementById("compare-status");
      if (compareNote) compareNote.textContent = "Appears with the first published forecast.";
      note.textContent = "No forecast has been published yet. It appears after the first hourly run of the forecast job, and refreshes every hour after that.";
    }
  }

  return { clock, headline, band, compareSummary, estLabel, estToMs, niceLabel, dataBranchUrl, init };
});
