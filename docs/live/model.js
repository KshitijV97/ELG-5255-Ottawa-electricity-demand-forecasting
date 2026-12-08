/*
 * Browser inference for the Ottawa hourly demand models.
 *
 * Works unchanged in a browser (exposes `OttawaModel` on `globalThis`) and in
 * Node (`require("./model.js")`), which is how the parity tests run it.
 *
 * Models are produced by scripts/export_hourly_model.py. No dependencies.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.OttawaModel = factory();
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  const LEAF = -1;

  /** Linear model: intercept + sum(coef * x), in float64 like scikit-learn. */
  function loadLinear(doc) {
    return {
      features: doc.features,
      predict(row) {
        let total = doc.intercept;
        for (let i = 0; i < doc.features.length; i += 1) {
          total += doc.coefficients[i] * row[doc.features[i]];
        }
        return total;
      },
    };
  }

  /**
   * Random forest from the binary blob written by `pack_forest`.
   * Section order: threshold f64, left i32, right i32, value f32, feature i8.
   */
  function loadForest(meta, buffer) {
    const n = meta.n_nodes;
    if (buffer.byteLength !== meta.bytes) {
      throw new Error(`forest blob is ${buffer.byteLength} bytes, expected ${meta.bytes}`);
    }
    let offset = 0;
    const threshold = new Float64Array(buffer, offset, n);
    offset += 8 * n;
    const left = new Int32Array(buffer, offset, n);
    offset += 4 * n;
    const right = new Int32Array(buffer, offset, n);
    offset += 4 * n;
    const value = new Float32Array(buffer, offset, n);
    offset += 4 * n;
    const feature = new Int8Array(buffer, offset, n);

    return {
      features: meta.features,
      predict(row) {
        // scikit-learn casts inputs to float32 before comparing to thresholds.
        const x = meta.features.map((name) => Math.fround(row[name]));
        let total = 0;
        for (const root of meta.roots) {
          let node = root;
          while (feature[node] !== LEAF) {
            node = x[feature[node]] <= threshold[node] ? left[node] : right[node];
          }
          total += value[node];
        }
        return total / meta.roots.length;
      },
    };
  }

  /**
   * Calendar inputs for the hour being forecast, mirroring the training data:
   * Target_Hour is the IESO hour-ending number (1-24) of the target hour,
   * DayOfWeek is Monday=0..Sunday=6 and Month is 1-12 of the target hour's
   * start. `year, month, day, hour` are Ottawa standard-time (EST, no DST)
   * clock fields of the start of the target hour, hour 0-23.
   */
  function calendarFeatures(year, month, day, hour) {
    const weekday = new Date(Date.UTC(year, month - 1, day)).getUTCDay(); // Sun=0
    const dayOfWeek = (weekday + 6) % 7;
    return {
      Target_Hour: hour + 1,
      DayOfWeek: dayOfWeek,
      Month: month,
      IsWeekend: dayOfWeek >= 5 ? 1 : 0,
    };
  }

  return { loadLinear, loadForest, calendarFeatures };
});
