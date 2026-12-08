/*
 * Plain-English labels and explanations for the hourly model inputs, used by the
 * "Try the model on a past hour" demo. Each entry gives:
 *   label, unit  shown on the form
 *   what         what the input is
 *   why          why it moves electricity demand
 *   impact       how much the model relies on it: permutation importance on the 2025
 *                test year (shuffle this input alone and measure how much the average
 *                miss grows), from
 *                coding/data/processed/final_model_interpretability/permutation_importance.csv
 * Works as a browser global (OttawaFeatures) and a Node module.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.OttawaFeatures = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  // Average miss of each model on 2025 with nothing shuffled (MW).
  const BASELINE = { forest: 13.47, linear: 20.1 };

  const SOLAR_WHY =
    "Sunshine feeds rooftop solar panels, so homes and businesses draw less from the grid. Sunny weather also tends to be milder, which means less heating. Sunlight at earlier times helps the model judge what kind of day it is.";

  const FEATURES = {
    Demand_t: {
      label: "Demand in the latest hour",
      unit: "MW",
      what: "Ottawa zone electricity demand in the hour that just ended.",
      why: "Demand changes slowly from one hour to the next, so the latest hour is the best starting point for the next one.",
      impact: { model: "forest", mw: 160.97 },
    },
    Demand_t_minus_1: {
      label: "Demand one hour earlier",
      unit: "MW",
      what: "Demand in the hour before the latest one.",
      why: "Compared with the latest hour, it shows whether demand is rising (morning) or falling (night), so the model can continue the trend.",
      impact: { model: "forest", mw: 16.83 },
    },
    Demand_t_minus_24: {
      label: "Demand at this time yesterday",
      unit: "MW",
      what: "Demand 24 hours before the latest hour.",
      why: "Daily routines of waking, working, cooking and sleeping repeat, so yesterday at the same time shows where today is heading.",
      impact: { model: "forest", mw: 2.6 },
    },
    Demand_t_minus_168: {
      label: "Demand at this time last week",
      unit: "MW",
      what: "Demand 168 hours (exactly one week) before the latest hour.",
      why: "Captures the weekly rhythm: a Monday morning looks more like last Monday morning than like Sunday.",
      impact: { model: "forest", mw: 0.52 },
    },
    Temperature_C: {
      label: "Air temperature",
      unit: "°C",
      what: "Temperature measured at Ottawa airport in the latest hour.",
      why: "Cold weather switches on electric heating and hot weather switches on air conditioning. Demand is lowest around 15–20 °C and rises as it gets colder or hotter.",
      impact: { model: "forest", mw: 5.06 },
    },
    Target_Hour: {
      label: "Hour being forecast (hour ending)",
      unit: "1–24",
      what: "The hour being forecast, as IESO numbers it: 1 means 00:00–01:00 EST and 24 means 23:00–24:00.",
      why: "Demand follows the clock. It bottoms out around 03:00–05:00 and peaks in the morning and early evening.",
      impact: { model: "forest", mw: 18.69 },
    },
    DayOfWeek: {
      label: "Day of the week",
      unit: "0 = Mon … 6 = Sun",
      what: "The day of the forecast hour.",
      why: "Offices, schools and businesses run on weekdays, so weekday daytime demand is higher than at weekends.",
      impact: { model: "forest", mw: 0.5 },
    },
    Month: {
      label: "Month of the year",
      unit: "1–12",
      what: "The month of the forecast hour.",
      why: "Stands in for the season: long dark winter evenings and heating in winter, air conditioning in summer.",
      impact: { model: "forest", mw: 0.51 },
    },
    IsWeekend: {
      label: "Weekend?",
      unit: "1 = yes, 0 = no",
      what: "Whether the forecast hour falls on a Saturday or Sunday.",
      why: "Most workplaces are closed, so commercial demand drops and the daily shape flattens.",
      impact: { model: "forest", mw: 0.35 },
    },
    IsHoliday: {
      label: "Ontario public holiday?",
      unit: "1 = yes, 0 = no",
      what: "Whether the forecast day is an Ontario statutory holiday. Used by the linear model only.",
      why: "Holidays behave like weekends: workplaces close and demand drops.",
      impact: { model: "linear", mw: 0.01 },
    },
    Solar_Radiation_t_minus_1: {
      label: "Sunlight one hour earlier",
      unit: "W/m²",
      what: "Solar energy reaching the ground in the hour before the latest one.",
      why: SOLAR_WHY,
      impact: { model: "forest", mw: 2.69 },
    },
    Solar_Radiation_t_minus_24: {
      label: "Sunlight at this time yesterday",
      unit: "W/m²",
      what: "Solar energy reaching the ground 24 hours before the latest hour.",
      why: SOLAR_WHY,
      impact: { model: "forest", mw: 1.92 },
    },
    Solar_Radiation_t_minus_168: {
      label: "Sunlight at this time last week",
      unit: "W/m²",
      what: "Solar energy reaching the ground one week before the latest hour.",
      why: SOLAR_WHY,
      impact: { model: "forest", mw: 2.71 },
    },
    HDH: {
      label: "Heating degree-hours",
      unit: "°C below 18",
      what: "How many degrees the temperature is below 18 °C (0 when it is warmer). Used by the linear model only.",
      why: "Heating need grows roughly in step with how cold it is. A straight-line model cannot bend around the 18 °C comfort point, so it gets cold and heat as separate inputs.",
      impact: { model: "linear", mw: 1.84 },
    },
    CDH: {
      label: "Cooling degree-hours",
      unit: "°C above 18",
      what: "How many degrees the temperature is above 18 °C (0 when it is cooler). Used by the linear model only.",
      why: "Air-conditioning need grows roughly in step with how hot it is.",
      impact: { model: "linear", mw: 1.78 },
    },
  };

  /** Sentence saying how much a model relies on an input. */
  function impactText(impact) {
    if (!impact) return "";
    const name = impact.model === "forest" ? "random forest" : "linear model";
    const base = BASELINE[impact.model];
    if (impact.mw < 0.1) {
      return `Barely used: feeding the ${name} random values for this input changes its average miss by under 0.1 MW.`;
    }
    return `When the ${name} is fed random values for this input, its average miss grows by ${impact.mw.toFixed(1)} MW (from ${base.toFixed(1)} MW, tested on 2025). The bigger the growth, the more the model relies on it.`;
  }

  /** Label, unit, explanation and impact for an input; falls back to the raw name. */
  function describe(name) {
    const entry = FEATURES[name];
    if (!entry) return { label: name, unit: "", what: "", why: "", impact: "", help: "", name };
    const impact = impactText(entry.impact);
    return {
      label: entry.label,
      unit: entry.unit,
      what: entry.what,
      why: entry.why,
      impact,
      help: `${entry.what} ${entry.why} ${impact}`.trim(),
      name,
    };
  }

  return { FEATURES, BASELINE, describe, impactText };
});
