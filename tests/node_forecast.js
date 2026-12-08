// Test harness for the pure helpers in docs/live/forecast.js.
"use strict";
const f = require("../docs/live/forecast.js");
const input = JSON.parse(require("fs").readFileSync(0, "utf8"));
const now = Date.parse(input.now);
process.stdout.write(
  JSON.stringify({
    clock: f.clock(now),
    headline: f.headline(input.doc, now),
    band: f.band(input.backtest, "hourly", 40),
    roundTrip: f.estLabel(f.estToMs("2026-12-08 21:00")),
    nice: f.niceLabel("2026-12-08 21:00"),
    url: f.dataBranchUrl({ hostname: "owner.github.io", pathname: "/repo/live/" }),
    biasLow: f.biasNote(input.compareLow, input.biasBacktest),
    biasHigh: f.biasNote(input.compareHigh, input.biasBacktest),
    biasMixed: f.biasNote(input.compareMixed, input.biasBacktest),
    biasCorrected: f.biasNote(input.compareLow, input.fixBacktest),
    bandCorrected: f.band(input.fixBacktest, "hourly", 1),
    matchedOld: f.band(f.matchBacktest({ hourly: [{ random_forest: 1 }] }, input.fixBacktest), "hourly", 1),
    matchedNew: f.band(f.matchBacktest({ hourly: [{ random_forest: 1, random_forest_uncorrected: 1 }] }, input.fixBacktest), "hourly", 1),
    biasRows: f.biasRows(input.fixBacktest, [1, 2]),
    biasExample: f.biasExample(input.fixBacktest, 24, 1000),
    biasExampleMissing: f.biasExample(null),
    localUrl: f.dataBranchUrl({ hostname: "localhost", pathname: "/live/" }),
  }),
);
