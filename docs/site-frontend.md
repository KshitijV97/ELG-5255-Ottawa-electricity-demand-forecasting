# Website front end

Technical and functional documentation for the static pages in `docs/`: `index.html`,
`results.html`, `learning.html`, `glossary.html` and `live/index.html`, and the scripts
`site.js`, `results.js` and `summary.js`. The live page's model code is covered in
[browser-inference.md](browser-inference.md).

## What the reader sees (functional)

| Page | What it shows | Forecast horizon stated on the page |
|---|---|---|
| Home (`index.html`) | At the top, when a live forecast exists: next hour, today's and tomorrow's minimum, and the last 12 published hours against the forecast (`live/forecast.js` with `data-base="live/"`, hidden via `data-hide-if-missing` if none). Then headline MAE for both targets, top inputs, method summary | Next hour: made 1 hour ahead. Next-day minimum: made at midnight for the following 24 hours |
| Results (`results.html`) | Metrics, charts and peak lists for the 2025 test year | Status line gives the horizon, target period and number of rows scored |
| How it was built (`learning.html`) | The explanatory guide, built from `learning-pathway.md` | Chapter 1 |
| Live forecast (`live/`) | Hourly forecast of the next hour and today's and tomorrow's minimum ([live-forecast.md](live-forecast.md)); the last 7 days of one-hour-ahead forecasts against actual demand; an interactive demo on 15 Jan 2025 | Each card names its hour or day, how far it is from the latest published reading, and the typical miss at that distance |

The live forecast is stepped forward from the latest published Ottawa reading, because IESO
publishes that zone once a day; see [live-forecast.md](live-forecast.md).

### Abbreviation tooltips

Hovering over MAE, RMSE, MAPE, sMAPE, NMAE, R², IESO, EST, HDD, CDD, HDH, CDH or SHAP shows a
plain-language definition. They are rendered as `<abbr title="...">` with a dotted underline
(`style.css`).

### Charts

Every results chart names the quantity and its unit on both axes, for example
"Demand (MW)", "Residual, actual − predicted (MW)", "Target hour (hour ending, 1–24, EST)",
"Number of hours". Time charts use real dates with month ticks, and the lines break where
rows were excluded instead of joining across the gap. The live chart labels its axes
"Ottawa zone demand (MW)" and "Day and hour (EST)" / "Date and hour (EST)".

Mermaid diagrams on the learning page are flowcharts, so they have no axes.

### Dates

Timestamps read like "1 Jan 2025, 01:00" instead of "2025-01-01 01:00:00". The hourly data
follows the IESO hour-ending convention, so the last 2025 hour appears as
"1 Jan 2026, 00:00".

## How it works (technical)

### `docs/site.js`

UMD module, loaded on every page (`build_site.py` adds it to the learning and glossary pages).
In the browser it is `window.OttawaSite`; in Node, `require("../docs/site.js")`.

| Export | Purpose |
|---|---|
| `ABBREVIATIONS` | Abbreviation → definition. Add an entry here to get a new tooltip on every page |
| `splitAbbreviations(text)` | Splits text into strings and `{abbr, title}` parts. Ignores matches inside longer words such as `MAE_MW`; tries longer keys first so `sMAPE` is not read as `MAPE` |
| `parseTimestamp`, `timestampValue`, `formatTimestamp` | Wall-clock `YYYY-MM-DD[ HH:MM[:SS]]` parsing and formatting. No time zone is applied, so the result does not depend on the reader's zone |
| `formatUtc` | Formats the `updated_at` time of the daily check |
| `niceTicks(min, max, count)` | Round axis bounds and tick values |
| `init()` | Wraps abbreviations in `<main>` once on load, then again whenever scripts add content (a `MutationObserver`). Skips `code`, `pre`, `math`, `svg`, `option`, `select` and anything inside `.no-abbr` |

Put `class="no-abbr"` on an element whose layout an inserted `<abbr>` would break, for
example the CSS-grid labels on the live page.

### `docs/results.js`

`plot(title, caption, series, axes)` draws one SVG chart. `axes.x` and `axes.y` take a
`label` (quantity and unit), optional `ticks` (`[[value, label], ...]`), `zero` (include 0 on
the y axis) and `pad` (space around categorical x values). A series can set `gap` so its line
breaks where consecutive x values are further apart than that.

## Tests, lint, hooks

`tests/test_site_helpers.py` runs `tests/node_site.js` in Node and checks abbreviation
splitting, date formatting and tick values. `node --check` and the whitespace hooks in
`.pre-commit-config.yaml` cover `site.js`, `results.js` and `summary.js`; CI runs the same
hooks.

```bash
pre-commit run --all-files
python3 -m pytest tests/test_site_helpers.py -q
```

To preview locally:

```bash
python3 scripts/build_site.py && python3 -m http.server -d docs 8000
```
