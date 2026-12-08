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
    localUrl: f.dataBranchUrl({ hostname: "localhost", pathname: "/live/" }),
  }),
);
