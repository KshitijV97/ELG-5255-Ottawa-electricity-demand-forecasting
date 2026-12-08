// Test harness for the pure helpers in docs/live/history.js.
"use strict";
const { flatten, niceRange } = require("../docs/live/history.js");
const input = JSON.parse(require("fs").readFileSync(0, "utf8"));
process.stdout.write(
  JSON.stringify({ flat: flatten(input.history), range: niceRange(...input.range) }),
);
