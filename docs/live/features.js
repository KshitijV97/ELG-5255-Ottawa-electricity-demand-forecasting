/*
 * Plain-English labels and explanations for the hourly model inputs, used by the
 * "Try the model on a past hour" demo. Each entry says what the input is and why it
 * moves the forecast. Works as a browser global (OttawaFeatures) and a Node module.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.OttawaFeatures = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const SOLAR_WHY =
    "Sunlight hitting rooftop solar panels lowers the demand the grid sees, and sunny days are usually milder.";

  const FEATURES = {
    Demand_t: {
      label: "Demand in the latest hour",
      unit: "MW",
      help: "Ottawa zone demand in the hour just ended. Demand changes slowly from one hour to the next, so this is the strongest single clue.",
    },
    Demand_t_minus_1: {
      label: "Demand one hour earlier",
      unit: "MW",
      help: "Demand in the hour before the latest one. Together with the latest hour it shows whether demand is rising or falling.",
    },
    Demand_t_minus_24: {
      label: "Demand at this time yesterday",
      unit: "MW",
      help: "Demand 24 hours before the latest hour. Daily routines (waking, work, cooking, sleep) repeat, so yesterday's shape is a good guide.",
    },
    Demand_t_minus_168: {
      label: "Demand at this time last week",
      unit: "MW",
      help: "Demand 168 hours (one week) before the latest hour. Captures the weekly rhythm, for example a Monday looking like last Monday.",
    },
    Temperature_C: {
      label: "Air temperature",
      unit: "°C",
      help: "Temperature at Ottawa airport in the latest hour. Cold weather drives electric heating and hot weather drives air conditioning.",
    },
    Target_Hour: {
      label: "Hour being forecast (hour ending)",
      unit: "1–24",
      help: "IESO hour-ending number of the forecast hour, in EST: 1 means 00:00–01:00, 24 means 23:00–24:00. Demand is lowest overnight and peaks morning and evening.",
    },
    DayOfWeek: {
      label: "Day of the week",
      unit: "0 = Mon … 6 = Sun",
      help: "Day of the forecast hour. Offices, schools and businesses use more electricity on weekdays than at weekends.",
    },
    Month: {
      label: "Month of the year",
      unit: "1–12",
      help: "Month of the forecast hour. Captures the seasons: daylight hours, heating in winter, cooling in summer.",
    },
    IsWeekend: {
      label: "Weekend?",
      unit: "1 = yes, 0 = no",
      help: "Whether the forecast hour falls on a Saturday or Sunday, when commercial demand drops.",
    },
    IsHoliday: {
      label: "Ontario public holiday?",
      unit: "1 = yes, 0 = no",
      help: "Whether the forecast day is an Ontario statutory holiday. Holidays look like weekends: most workplaces are closed. Used by the linear model only.",
    },
    Solar_Radiation_t_minus_1: {
      label: "Sunlight one hour earlier",
      unit: "W/m²",
      help: `Solar radiation reaching the ground in the hour before the latest one. ${SOLAR_WHY}`,
    },
    Solar_Radiation_t_minus_24: {
      label: "Sunlight at this time yesterday",
      unit: "W/m²",
      help: `Solar radiation 24 hours before the latest hour. ${SOLAR_WHY}`,
    },
    Solar_Radiation_t_minus_168: {
      label: "Sunlight at this time last week",
      unit: "W/m²",
      help: `Solar radiation one week before the latest hour. ${SOLAR_WHY}`,
    },
    HDH: {
      label: "Heating degree-hours",
      unit: "°C below 18",
      help: "How far the temperature is below 18 °C (0 when warmer). Heating need grows roughly in line with this, so a straight-line model can use it directly. Used by the linear model only.",
    },
    CDH: {
      label: "Cooling degree-hours",
      unit: "°C above 18",
      help: "How far the temperature is above 18 °C (0 when cooler). Air-conditioning need grows roughly in line with this. Used by the linear model only.",
    },
  };

  /** Label, unit and explanation for an input; falls back to the raw name. */
  function describe(name) {
    const entry = FEATURES[name];
    if (!entry) return { label: name, unit: "", help: "", name };
    return { ...entry, name };
  }

  return { FEATURES, describe };
});
