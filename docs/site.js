/*
 * Shared helpers for every page of the site.
 *
 * - Abbreviation tooltips: wraps known abbreviations (MAE, RMSE, R², ...) found in
 *   page text in <abbr title="..."> so a reader can hover for the meaning. Runs on
 *   load and again whenever a script adds content (results charts, live tables).
 * - Date formatting: turns "2025-01-01 01:00:00" into "1 Jan 2025, 01:00".
 * - Axis ticks: rounds a data range out to tidy tick values.
 *
 * The pure functions are unit-tested in Node (tests/node_site.js); the DOM part only
 * runs in a browser.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.OttawaSite = factory();
    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", () => root.OttawaSite.init());
    } else {
      root.OttawaSite.init();
    }
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  const ABBREVIATIONS = {
    MAE: "Mean absolute error: the average size of a forecast miss, ignoring whether it was too high or too low. In MW; lower is better.",
    RMSE: "Root mean squared error: like MAE, but large misses count more heavily. In MW; lower is better.",
    MAPE: "Mean absolute percentage error: the average miss as a percentage of actual demand. Lower is better.",
    sMAPE: "Symmetric mean absolute percentage error: the miss as a percentage of the average of actual and forecast. Lower is better.",
    NMAE: "Normalised mean absolute error: MAE divided by average actual demand, in percent. Lower is better.",
    "R²": "Coefficient of determination: the share of the variation in actual demand that the forecast explains. 1 is perfect; 0 is no better than always predicting the average.",
    IESO: "Independent Electricity System Operator, which runs Ontario's power grid and publishes the demand data.",
    EST: "Eastern Standard Time (UTC−5) all year, with no daylight-saving shift, as in the IESO data.",
    HDD: "Heating degree days: how far the daily mean temperature is below 18 °C.",
    CDD: "Cooling degree days: how far the daily mean temperature is above 18 °C.",
    HDH: "Heating degree hours: how far the hourly temperature is below 18 °C.",
    CDH: "Cooling degree hours: how far the hourly temperature is above 18 °C.",
    SHAP: "SHapley Additive exPlanations: splits one prediction into contributions from each input.",
  };

  // Longest first so that "sMAPE" is not read as "MAPE"; letters and digits on either
  // side mean the text is part of a longer word (for example MAE_MW), so it is skipped.
  const KEYS = Object.keys(ABBREVIATIONS).sort((a, b) => b.length - a.length);
  const PATTERN = new RegExp(
    `(?<![A-Za-z0-9_])(${KEYS.map((k) => k.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|")})(?![A-Za-z0-9_])`,
    "g",
  );

  /** Split text into plain strings and {abbr, title} parts. */
  function splitAbbreviations(text) {
    const parts = [];
    let last = 0;
    for (const match of text.matchAll(PATTERN)) {
      if (match.index > last) parts.push(text.slice(last, match.index));
      parts.push({ abbr: match[1], title: ABBREVIATIONS[match[1]] });
      last = match.index + match[1].length;
    }
    if (last < text.length) parts.push(text.slice(last));
    return parts;
  }

  const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

  /** Parse "YYYY-MM-DD" or "YYYY-MM-DD HH:MM[:SS]" (wall-clock, no zone) into its parts. */
  function parseTimestamp(text) {
    const m = /^(\d{4})-(\d{2})-(\d{2})(?:[ T](\d{2}):(\d{2})(?::(\d{2}))?)?/.exec(String(text));
    if (!m) return null;
    return { year: +m[1], month: +m[2], day: +m[3], hour: m[4] === undefined ? null : +m[4], minute: m[5] === undefined ? 0 : +m[5] };
  }

  /** Milliseconds for a wall-clock timestamp, for use as a chart coordinate. */
  function timestampValue(text) {
    const t = parseTimestamp(text);
    return t ? Date.UTC(t.year, t.month - 1, t.day, t.hour || 0, t.minute) : NaN;
  }

  /** "2025-01-01 01:00:00" -> "1 Jan 2025, 01:00"; "2025-01-01" -> "1 Jan 2025". */
  function formatTimestamp(text) {
    const t = parseTimestamp(text);
    if (!t) return String(text);
    const day = `${t.day} ${MONTHS[t.month - 1]} ${t.year}`;
    if (t.hour === null) return day;
    return `${day}, ${String(t.hour).padStart(2, "0")}:${String(t.minute).padStart(2, "0")}`;
  }

  /** An ISO time in UTC ("2026-12-08T00:48:02Z") -> "8 Dec 2026, 00:48 UTC". */
  function formatUtc(text) {
    return /Z$/.test(String(text)) ? `${formatTimestamp(text)} UTC` : formatTimestamp(text);
  }

  /** Round a data range outwards to tidy axis bounds and roughly `count` ticks. */
  function niceTicks(min, max, count) {
    const span = Math.max(max - min, 1e-9);
    const raw = span / count;
    const magnitude = 10 ** Math.floor(Math.log10(raw));
    const step = [1, 2, 5, 10].map((m) => m * magnitude).find((s) => s >= raw * 0.999);
    const lo = Math.floor(min / step) * step;
    const hi = Math.ceil(max / step) * step;
    const ticks = [];
    for (let v = lo; v <= hi + step / 2; v += step) ticks.push(Number(v.toPrecision(12)));
    return { lo, hi: hi === lo ? lo + step : hi, ticks, step };
  }

  const SKIP = new Set(["ABBR", "CODE", "PRE", "SCRIPT", "STYLE", "MATH", "SVG", "OPTION", "SELECT", "TEXTAREA", "TITLE"]);

  function skipped(node) {
    for (let n = node.parentNode; n && n.nodeType === 1; n = n.parentNode) {
      if (SKIP.has(n.nodeName.toUpperCase()) || n.classList.contains("no-abbr")) return true;
    }
    return false;
  }

  function wrap(rootNode) {
    const walker = document.createTreeWalker(rootNode, NodeFilter.SHOW_TEXT);
    const targets = [];
    for (let n = walker.nextNode(); n; n = walker.nextNode()) {
      PATTERN.lastIndex = 0;
      if (PATTERN.test(n.nodeValue) && !skipped(n)) targets.push(n);
    }
    for (const n of targets) {
      const fragment = document.createDocumentFragment();
      for (const part of splitAbbreviations(n.nodeValue)) {
        if (typeof part === "string") {
          fragment.append(part);
        } else {
          const abbr = document.createElement("abbr");
          abbr.title = part.title;
          abbr.textContent = part.abbr;
          fragment.append(abbr);
        }
      }
      n.replaceWith(fragment);
    }
  }

  function init() {
    const main = document.querySelector("main");
    if (!main) return;
    wrap(main);
    const observer = new MutationObserver((records) => {
      observer.disconnect();
      for (const r of records) r.addedNodes.forEach((n) => (n.nodeType === 1 ? wrap(n) : n.parentNode && wrap(n.parentNode)));
      observer.observe(main, { childList: true, subtree: true });
    });
    observer.observe(main, { childList: true, subtree: true });
  }

  return { ABBREVIATIONS, splitAbbreviations, parseTimestamp, timestampValue, formatTimestamp, formatUtc, niceTicks, init };
});
