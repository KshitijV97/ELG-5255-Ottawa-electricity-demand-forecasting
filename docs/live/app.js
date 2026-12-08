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
      // English label and unit, plus an ⓘ button that opens an explanation on hover,
      // keyboard focus or tap (native title tooltips never show on touch screens).
      const info = OttawaFeatures.describe(name);
      const label = document.createElement("label");
      label.className = "no-abbr field";
      const text = document.createElement("span");
      text.textContent = info.unit ? `${info.label} (${info.unit})` : info.label;
      label.append(text);
      if (info.help) {
        const id = `hint-${name}`;
        const button = document.createElement("button");
        button.type = "button";
        button.className = "info";
        button.textContent = "ⓘ";
        button.setAttribute("aria-label", `What is “${info.label}”?`);
        button.setAttribute("aria-describedby", id);
        button.setAttribute("aria-expanded", "false");
        const hint = document.createElement("div");
        hint.className = "hint";
        hint.id = id;
        hint.setAttribute("role", "tooltip");
        for (const [title, body] of [["What it is", info.what], ["Why it matters", info.why], ["How much it counts", info.impact]]) {
          if (!body) continue;
          const row = document.createElement("p");
          const head = document.createElement("strong");
          head.textContent = `${title}: `;
          row.append(head, body);
          hint.append(row);
        }
        const code = document.createElement("p");
        code.className = "hint-name";
        code.textContent = `Model input: ${name}`;
        hint.append(code);
        button.addEventListener("click", (event) => {
          event.preventDefault(); // keep the click from focusing the input
          const open = !label.classList.contains("open");
          for (const other of form.querySelectorAll(".field.open")) {
            other.classList.remove("open");
            other.querySelector(".info").setAttribute("aria-expanded", "false");
          }
          label.classList.toggle("open", open);
          button.setAttribute("aria-expanded", String(open));
        });
        text.append(" ", button);
        label.append(hint);
      }
      const input = document.createElement("input");
      input.type = "number";
      input.step = "any";
      input.name = name;
      label.append(input);
      form.append(label);
    }
    const closeHints = () => {
      for (const open of form.querySelectorAll(".field.open")) {
        open.classList.remove("open");
        open.querySelector(".info").setAttribute("aria-expanded", "false");
      }
    };
    document.addEventListener("click", (event) => {
      if (!event.target.closest(".field")) closeHints();
    });
    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape") closeHints();
    });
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
