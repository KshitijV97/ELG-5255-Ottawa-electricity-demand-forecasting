// Test harness: read rows on stdin, predict with docs/live/model.js, write JSON.
// Usage: node tests/node_predict.js <models-dir> < rows.json
"use strict";
const fs = require("fs");
const path = require("path");
const OttawaModel = require("../docs/live/model.js");

const dir = process.argv[2];
const read = (name) => fs.readFileSync(path.join(dir, name));
const forestMeta = JSON.parse(read("hourly_random_forest.json"));
const blob = read("hourly_random_forest.bin");
const forest = OttawaModel.loadForest(
  forestMeta,
  blob.buffer.slice(blob.byteOffset, blob.byteOffset + blob.byteLength),
);
const linear = OttawaModel.loadLinear(JSON.parse(read("hourly_linear_regression.json")));

const rows = JSON.parse(fs.readFileSync(0, "utf8"));
const out = {
  forest: rows.map((r) => forest.predict(r)),
  linear: rows.map((r) => linear.predict(r)),
  calendar: rows.map((r) => {
    if (!r.DateTime_EST) return null;
    const [d, t] = r.DateTime_EST.split(" ");
    const [y, m, day] = d.split("-").map(Number);
    return OttawaModel.calendarFeatures(y, m, day, Number(t.slice(0, 2)));
  }),
};
process.stdout.write(JSON.stringify(out));
