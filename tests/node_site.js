// Test harness for the pure helpers in docs/site.js.
"use strict";
const site = require("../docs/site.js");
const input = JSON.parse(require("fs").readFileSync(0, "utf8"));
process.stdout.write(
  JSON.stringify({
    split: input.texts.map((t) => site.splitAbbreviations(t)),
    timestamps: input.timestamps.map((t) => site.formatTimestamp(t)),
    values: input.timestamps.map((t) => site.timestampValue(t)),
    utc: site.formatUtc(input.utc),
    ticks: site.niceTicks(...input.range),
    keys: Object.keys(site.ABBREVIATIONS),
  }),
);
