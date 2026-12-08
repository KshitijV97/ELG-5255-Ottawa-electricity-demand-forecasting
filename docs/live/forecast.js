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
  // Mean daily minimum demand (MW) in the first training year and the 2025 test year,
  // from coding/data/processed/daily_train.csv and daily_test.csv.
  const GROWTH = { from: 770, to: 827 };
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

  /**
   * Typical error band at a distance ahead (1-based), from the backtest. Uses the
   * bias-corrected forest's errors when the backtest has them, because the published
   * forecast is corrected.
   */
  function band(backtest, kind, ahead) {
    const table = backtest && backtest[kind];
    const rows = table && (table.random_forest_corrected || table.random_forest);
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

  /**
   * Chart: published demand on the left, forecast on the right, split at the latest
   * published reading. The card values (next hour, today's and tomorrow's minimum)
   * are marked on the line, and hovering shows each hour's forecast and range.
   */
  function drawChart(container, doc, backtest, nowMs) {
    const W = 900, H = 400, m = { l: 72, r: 16, t: 40, b: 58 };
    const actual = doc.recent_actual.map((r) => [estToMs(r.time), r.actual]);
    const fc = doc.hourly.filter((r) => r.random_forest !== null).map((r) => {
      const b = band(backtest, "hourly", r.hours_ahead);
      // Range of actual demand: forecast minus the 10th..90th percentile of (forecast - actual).
      return { t: estToMs(r.time), time: r.time, ahead: r.hours_ahead, y: r.random_forest, lo: b ? r.random_forest - b.p90 : r.random_forest, hi: b ? r.random_forest - b.p10 : r.random_forest };
    });
    const ts = [...actual.map((p) => p[0]), ...fc.map((p) => p.t)];
    const ys = [...actual.map((p) => p[1]), ...fc.flatMap((p) => [p.lo, p.hi])];
    const t0 = Math.min(...ts), t1 = Math.max(...ts);
    const site = typeof OttawaSite !== "undefined" ? OttawaSite : null;
    const yr = site ? site.niceTicks(Math.min(...ys), Math.max(...ys), 5) : { lo: Math.min(...ys), hi: Math.max(...ys), ticks: [] };
    const X = (t) => m.l + ((t - t0) / (t1 - t0)) * (W - m.l - m.r);
    const Y = (v) => H - m.b - ((v - yr.lo) / (yr.hi - yr.lo)) * (H - m.t - m.b);
    const split = estToMs(doc.latest_demand_hour);
    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `Ottawa demand published by IESO up to ${niceLabel(doc.latest_demand_hour)}, then the forecast to the end of tomorrow with its likely range shaded.` });

    // Background: the forecast side is tinted so the two halves read at a glance.
    svg.append(svgEl("rect", { x: X(split), y: m.t, width: W - m.r - X(split), height: H - m.t - m.b, fill: "#eef5fd" }));
    svg.append(svgEl("text", { x: (m.l + X(split)) / 2, y: m.t - 12, class: "region", "text-anchor": "middle" }, "Published by IESO"));
    svg.append(svgEl("text", { x: (X(split) + W - m.r) / 2, y: m.t - 12, class: "region", "text-anchor": "middle" }, "Forecast"));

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
      svg.append(svgEl("polygon", { points: [...top, ...bottom].join(" "), fill: "var(--viz-forest)", opacity: 0.18 }));
    }
    const line = (pts, css, width, dash) => {
      const p = svgEl("path", { d: pts.map((q, i) => `${i ? "L" : "M"}${X(q[0]).toFixed(1)},${Y(q[1]).toFixed(1)}`).join(""), fill: "none", stroke: css, "stroke-width": width, "stroke-linejoin": "round" });
      if (dash) p.setAttribute("stroke-dasharray", dash);
      svg.append(p);
    };
    line(actual, "var(--viz-actual)", 2.5);
    line([...actual.slice(-1), ...fc.map((p) => [p.t, p.y])], "var(--viz-forest)", 2.5, "7 4");

    const marker = (t, label, color, row) => {
      svg.append(svgEl("line", { x1: X(t), x2: X(t), y1: m.t, y2: H - m.b, stroke: color, "stroke-width": 1.5 }));
      const anchor = X(t) > W - 160 ? "end" : "start";
      svg.append(svgEl("text", { x: X(t) + (anchor === "end" ? -5 : 5), y: m.t + 14 + row * 15, class: "marker", fill: color, "text-anchor": anchor }, label));
    };
    marker(split, `Latest published reading · ${niceLabel(doc.latest_demand_hour).replace(/ \d{4},/, ",")}`, "#37545a", 0);
    if (nowMs >= t0 && nowMs <= t1) marker(nowMs, `Now · ${estLabel(nowMs).slice(11)} EST`, "var(--viz-persist)", 1);

    // Mark what the cards show on the line itself.
    const h = headline(doc, nowMs);
    const point = (p, label) => {
      if (!p) return;
      svg.append(svgEl("circle", { cx: X(p.t), cy: Y(p.y), r: 5, fill: "var(--viz-forest)", stroke: "#fff", "stroke-width": 2 }));
      const anchor = X(p.t) > W - 140 ? "end" : "middle";
      svg.append(svgEl("text", { x: X(p.t), y: Y(p.y) + 20, class: "point", "text-anchor": anchor }, label));
    };
    const at = (time) => fc.find((p) => p.time === time);
    if (h.next) point(at(h.clock.nextEnd), `Next hour ${Math.round(h.next.random_forest)}`);
    for (const [entry, word] of [[h.today, "Today"], [h.tomorrow, "Tomorrow"]]) {
      if (!entry) continue;
      // The daily model's minimum, placed at the lowest hour of that day on the hourly path.
      const day = fc.filter((p) => estLabel(p.t - HOUR).slice(0, 10) === entry.date);
      if (!day.length) continue;
      const low = day.reduce((a, b) => (b.y < a.y ? b : a));
      point({ t: low.t, y: low.y }, `${word}'s min ${Math.round(entry.random_forest)}`);
    }

    // Hover: hour, forecast and its likely range (or the published value).
    const cross = svgEl("line", { y1: m.t, y2: H - m.b, stroke: "var(--viz-text)", visibility: "hidden" });
    const hit = svgEl("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: "transparent" });
    svg.append(cross, hit);
    const tip = document.createElement("div");
    tip.className = "tip";
    tip.hidden = true;
    const all = [...actual.map((p) => ({ t: p[0], actual: p[1] })), ...fc];
    hit.addEventListener("pointermove", (event) => {
      const box = svg.getBoundingClientRect();
      const t = t0 + (((event.clientX - box.left) / box.width) * W - m.l) / (W - m.l - m.r) * (t1 - t0);
      const p = all.reduce((a, b) => (Math.abs(b.t - t) < Math.abs(a.t - t) ? b : a));
      cross.setAttribute("x1", X(p.t));
      cross.setAttribute("x2", X(p.t));
      cross.setAttribute("visibility", "visible");
      const end = estLabel(p.t), start = estLabel(p.t - HOUR);
      tip.replaceChildren();
      const head = document.createElement("strong");
      head.textContent = `${niceLabel(start.slice(0, 10)).replace(/ \d{4}$/, "")}, ${start.slice(11)}–${end.slice(11)} EST`;
      tip.append(head);
      const lines = p.actual !== undefined
        ? [`Actual: ${Math.round(p.actual)} MW (published)`]
        : [`Forecast: ${Math.round(p.y)} MW`, `Likely range: ${Math.round(p.lo)}–${Math.round(p.hi)} MW`, `${p.ahead} h after the latest reading`];
      for (const text of lines) {
        const row = document.createElement("div");
        row.textContent = text;
        tip.append(row);
      }
      tip.hidden = false;
      const left = (X(p.t) / W) * box.width;
      tip.style.left = `${Math.min(left + 12, box.width - tip.offsetWidth)}px`;
    });
    hit.addEventListener("pointerleave", () => {
      tip.hidden = true;
      cross.setAttribute("visibility", "hidden");
    });
    container.replaceChildren(svg, tip);
  }


  /** Summary sentence for the published-hours comparison. */
  function compareSummary(compared) {
    if (!compared || !compared.hours.length) return "No published hours to compare yet.";
    const first = compared.hours[0].time, last = compared.hours[compared.hours.length - 1].time;
    const logged = compared.logged ? `${compared.logged} logged, ${compared.hours.length - compared.logged} replayed` : "all replayed so far";
    return `${niceLabel(first)} to ${niceLabel(last)} EST (hour ending): average miss ${compared.mae} MW over ${compared.hours.length} hours (${logged}).`;
  }

  /**
   * The backtest as it applies to this forecast: a forecast made before the bias
   * correction existed (no ``random_forest_uncorrected``) is compared with the
   * uncorrected backtest.
   */
  function matchBacktest(doc, backtest) {
    if (!backtest) return backtest;
    const corrected = doc && doc.hourly && doc.hourly.length && "random_forest_uncorrected" in doc.hourly[0];
    if (corrected) return backtest;
    const strip = (table) => table && Object.fromEntries(Object.entries(table).filter(([k]) => k !== "random_forest_corrected"));
    return { ...backtest, bias_correction: undefined, hourly: strip(backtest.hourly), daily: strip(backtest.daily) };
  }

  /**
   * One line explaining a consistent lean in the compared hours, using the backtest's
   * mean bias at the same distances ahead. Empty when there is no clear lean.
   */
  function biasNote(compared, backtest) {
    if (!compared || compared.hours.length < 4) return "";
    const rows = compared.hours;
    const low = rows.filter((r) => r.error < 0).length;
    const high = rows.filter((r) => r.error > 0).length;
    const mean = rows.reduce((a, r) => a + r.error, 0) / rows.length;
    const aheads = rows.map((r) => r.hours_ahead);
    const lo = Math.min(...aheads), hi = Math.max(...aheads);
    const range = lo === hi ? `${lo} hours` : `${lo}–${hi} hours`;
    const bands = [];
    for (let a = lo; a <= hi; a++) {
      const b = band(backtest, "hourly", a);
      if (b && typeof b.bias === "number") bands.push(b.bias);
    }
    const past = bands.length ? bands.reduce((a, b) => a + b, 0) / bands.length : null;
    const causes =
      `Ottawa demand has grown since the 2020–2023 training years (the average daily minimum rose from ${GROWTH.from} MW in 2020 to ${GROWTH.to} MW in 2025), and a random forest cannot forecast above the levels it was trained on. ` +
      "Each forecast hour is also fed back as the next hour's \"latest demand\", so an early shortfall carries forward.";
    const fix = backtest && backtest.bias_correction;
    if (low >= 0.75 * rows.length) {
      const head = `Why is the forecast mostly below actual? It was low in ${low} of ${rows.length} hours, by ${Math.round(-mean)} MW on average.`;
      if (fix) {
        const added = [];
        for (let a = lo; a <= hi; a++) added.push(fix.hourly[Math.min(a, fix.hourly.length) - 1]);
        const avg = added.reduce((a, b) => a + b, 0) / added.length;
        return `${head} That is after the bias correction, which already adds ${Math.round(avg)} MW on average at ${range} ahead (the forest's usual shortfall, measured on 2024). ` +
          `The rest is beyond the usual lean. That happens when demand climbs above the training years' levels, as on cold days: ${causes}`;
      }
      const backtestText = past !== null && past < 0
        ? ` At ${range} after the latest published reading, the 2025 backtest was also low on average, by ${Math.round(-past)} MW, so some lean is expected${-mean > 2 * -past ? "; this miss is larger than usual" : ""}.`
        : "";
      return `${head}${backtestText} Two causes: ${causes}`;
    }
    if (high >= 0.75 * rows.length) {
      return `The forecast was above actual in ${high} of ${rows.length} hours, by ${Math.round(mean)} MW on average. ` +
        "In the 2025 backtest the forecast leaned low rather than high, so an over-forecast like this usually comes from weather: a forecast colder or hotter than what happened.";
    }
    return "";
  }

  /** Rows for the bias-correction table: what is added and the 2025 effect. */
  function biasRows(backtest, aheads = [1, 6, 12, 24, 48, 72]) {
    const fix = backtest && backtest.bias_correction;
    const raw = backtest && backtest.hourly && backtest.hourly.random_forest;
    const fixed = backtest && backtest.hourly && backtest.hourly.random_forest_corrected;
    if (!fix || !raw || !fixed) return [];
    return aheads.filter((a) => a <= raw.length).map((a) => ({
      ahead: a,
      added: fix.hourly[a - 1],
      maeBefore: raw[a - 1].mae,
      maeAfter: fixed[a - 1].mae,
      biasBefore: raw[a - 1].bias,
      biasAfter: fixed[a - 1].bias,
    }));
  }

  /** Worked example of the correction for one forecast, from the shipped values. */
  function biasExample(backtest, ahead = 24, raw = 1000) {
    const fix = backtest && backtest.bias_correction;
    if (!fix || !fix.hourly || fix.hourly.length < ahead) return "";
    const c = fix.hourly[ahead - 1];
    const sign = c >= 0 ? "+" : "−";
    const word = c >= 0 ? "too low" : "too high";
    return `Example: in 2024, forecasts made ${ahead} hours ahead were typically ${Math.abs(c).toFixed(1)} MW ${word} (median miss ${c >= 0 ? "−" : "+"}${Math.abs(c).toFixed(1)} MW), ` +
      `so the correction for ${ahead} hours ahead is ${sign}${Math.abs(c).toFixed(1)} MW. A model forecast of ${raw} MW for that hour is published as ` +
      `${raw} ${sign} ${Math.abs(c).toFixed(1)} = ${(raw + c).toFixed(1)} MW.`;
  }

  /** Bar chart of the correction added at each distance ahead. */
  function drawBiasChart(backtest) {
    const container = document.getElementById("bias-chart");
    const fix = backtest && backtest.bias_correction;
    if (!container || !fix || !fix.hourly) return;
    const values = fix.hourly;
    const W = 900, H = 260, m = { l: 64, r: 12, t: 12, b: 50 };
    const site = typeof OttawaSite !== "undefined" ? OttawaSite : null;
    const lo = Math.min(0, ...values), hi = Math.max(0, ...values);
    const yr = site ? site.niceTicks(lo, hi, 5) : { lo, hi, ticks: [lo, hi] };
    const band = (W - m.l - m.r) / values.length;
    const X = (k) => m.l + (k - 1) * band; // k = 1..n
    const Y = (v) => H - m.b - ((v - yr.lo) / (yr.hi - yr.lo)) * (H - m.t - m.b);
    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `Correction added at each distance ahead, from ${Math.min(...values).toFixed(1)} to ${Math.max(...values).toFixed(1)} MW.` });
    for (const v of yr.ticks) {
      svg.append(svgEl("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), class: "grid" }));
      svg.append(svgEl("text", { x: m.l - 8, y: Y(v) + 4, class: "axis", "text-anchor": "end" }, String(v)));
    }
    values.forEach((v, i) => {
      const k = i + 1;
      const y0 = Y(0), y1 = Y(v);
      const bar = svgEl("rect", { x: X(k) + 1, width: Math.max(band - 2, 1), y: Math.min(y0, y1), height: Math.max(Math.abs(y1 - y0), 0.5), fill: v >= 0 ? "var(--viz-forest)" : "var(--viz-persist)" });
      bar.append(svgEl("title", {}, `${k} h ahead: ${v >= 0 ? "+" : ""}${v.toFixed(1)} MW`));
      svg.append(bar);
      if (k === 1 || k % 12 === 0) svg.append(svgEl("text", { x: X(k) + band / 2, y: H - m.b + 18, class: "axis", "text-anchor": "middle" }, String(k)));
    });
    svg.append(svgEl("line", { x1: m.l, x2: W - m.r, y1: Y(0), y2: Y(0), stroke: "var(--viz-text)" }));
    const midY = m.t + (H - m.t - m.b) / 2;
    svg.append(svgEl("text", { x: 14, y: midY, class: "axis-title", "text-anchor": "middle", transform: `rotate(-90 14 ${midY})` }, "Added to forecast (MW)"));
    svg.append(svgEl("text", { x: m.l + (W - m.l - m.r) / 2, y: H - 8, class: "axis-title", "text-anchor": "middle" }, "Hours ahead of the latest published reading (h)"));
    container.replaceChildren(svg);
  }

  function drawBiasTable(backtest) {
    const example = document.getElementById("bias-example");
    if (example) {
      example.textContent = biasExample(backtest);
      example.hidden = !example.textContent;
    }
    drawBiasChart(backtest);
    const table = document.getElementById("bias-table");
    if (!table) return;
    const rows = biasRows(backtest);
    if (!rows.length) {
      table.innerHTML = "<caption>Bias-correction figures are not available.</caption>";
      return;
    }
    const raw = backtest.hourly.random_forest, fixed = backtest.hourly.random_forest_corrected;
    const mean = (list, key) => list.reduce((a, r) => a + r[key], 0) / list.length;
    const better = raw.filter((r, i) => fixed[i].mae < r.mae).length;
    const signed = (v) => `${v > 0 ? "+" : ""}${v.toFixed(1)}`;
    table.innerHTML =
      `<caption>2025 test year, ${backtest.origins} forecasts from each midnight. Average miss over 1–${raw.length} hours ahead: ` +
      `${mean(raw, "mae").toFixed(1)} MW before, ${mean(fixed, "mae").toFixed(1)} MW after; lower at ${better} of ${raw.length} distances ahead. ` +
      "Lean = average of forecast minus actual (negative: too low).</caption>" +
      "<thead><tr><th>Hours ahead</th><th>Added (MW)</th><th>Average miss before → after (MW)</th><th>Lean before → after (MW)</th></tr></thead><tbody>" +
      rows.map((r) => `<tr><th scope="row">${r.ahead}</th><td>${signed(r.added)}</td><td>${r.maeBefore.toFixed(1)} → ${r.maeAfter.toFixed(1)}</td><td>${signed(r.biasBefore)} → ${signed(r.biasAfter)}</td></tr>`).join("") +
      "</tbody>";
  }

  function drawComparison(doc, backtest) {
    const compared = doc.last_published_hours;
    document.getElementById("compare-status").textContent = compareSummary(compared);
    const note = document.getElementById("compare-bias");
    if (note) {
      note.textContent = biasNote(compared, backtest);
      note.hidden = !note.textContent;
    }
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
      const [doc, loaded] = await Promise.all([loadForecast(base), getJson(`${base}models/forward_backtest.json`).catch(() => null)]);
      const backtest = matchBacktest(doc, loaded);
      drawBiasTable(loaded);
      const now = Date.now();
      drawCards(document.getElementById("forecast-cards"), doc, backtest, now);
      const chart = document.getElementById("forecast-chart");
      if (chart) drawChart(chart, doc, backtest, now);
      if (document.getElementById("compare")) drawComparison(doc, backtest);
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
      getJson(`${base}models/forward_backtest.json`).then(drawBiasTable, () => drawBiasTable(null));
      note.textContent = "No forecast has been published yet. It appears after the first hourly run of the forecast job, and refreshes every hour after that.";
    }
  }

  return { clock, headline, band, compareSummary, biasNote, matchBacktest, biasRows, biasExample, estLabel, estToMs, niceLabel, dataBranchUrl, init };
});
