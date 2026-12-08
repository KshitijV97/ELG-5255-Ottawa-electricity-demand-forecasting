/* Page wiring for docs/live/index.html. Model maths lives in model.js. */
(async function () {
  "use strict";
  const status = document.getElementById("status");
  const form = document.getElementById("inputs");
  const picker = document.getElementById("sample");
  try {
    const get = (name) => fetch(`models/${name}`);
    const [meta, lr, samples] = await Promise.all([
      get("hourly_random_forest.json").then((r) => r.json()),
      get("hourly_linear_regression.json").then((r) => r.json()),
      get("sample_inputs.json").then((r) => r.json()),
    ]);
    const blob = await get("hourly_random_forest.bin").then((r) => r.arrayBuffer());
    const forest = OttawaModel.loadForest(meta, blob);
    const linear = OttawaModel.loadLinear(lr);
    const names = [...new Set([...meta.features, ...lr.features])];

    for (const name of names) {
      // English label and unit; hovering (or focusing the ⓘ) explains what it is and why it matters.
      const info = OttawaFeatures.describe(name);
      const label = document.createElement("label");
      label.className = "no-abbr";
      const text = document.createElement("span");
      text.textContent = info.unit ? `${info.label} (${info.unit})` : info.label;
      label.append(text);
      if (info.help) {
        const tip = `${info.help} (Model input: ${name})`;
        label.title = tip;
        const mark = document.createElement("span");
        mark.className = "info";
        mark.tabIndex = 0;
        mark.textContent = "ⓘ";
        mark.title = tip;
        mark.setAttribute("aria-label", tip);
        text.append(" ", mark);
      }
      const input = document.createElement("input");
      input.type = "number";
      input.step = "any";
      input.name = name;
      label.append(input);
      form.append(label);
    }
    // The sample time is the forecast origin; the target is the hour that follows it.
    const pad = (h) => `${String(h % 24).padStart(2, "0")}:00`;
    const targetWindow = (row) => {
      const hour = Number(String(row.DateTime_EST).slice(11, 13));
      return `${pad(hour)}–${pad(hour + 1)} EST`;
    };
    samples.forEach((row, i) => {
      const option = document.createElement("option");
      option.value = i;
      option.textContent = `${OttawaSite.formatTimestamp(row.DateTime_EST)} → forecast for ${targetWindow(row)}`;
      picker.append(option);
    });

    const show = (id, v) => {
      document.getElementById(id).textContent = v.toFixed(1);
    };
    const predict = () => {
      const row = Object.fromEntries(names.map((n) => [n, Number(form.elements[n].value)]));
      show("forest", forest.predict(row));
      show("linear", linear.predict(row));
    };
    const load = () => {
      const row = samples[Number(picker.value)];
      for (const n of names) form.elements[n].value = row[n];
      show("actual", row.Target_Next_Hour);
      document.getElementById("target-window").textContent = targetWindow(row);
      predict();
    };
    form.addEventListener("input", predict);
    picker.addEventListener("change", load);
    load();
    status.textContent = `Model loaded: ${meta.n_trees} trees, ${(meta.bytes / 1e6).toFixed(1)} MB.`;
  } catch (error) {
    status.textContent = `Could not load the model: ${error.message}`;
  }
})();
