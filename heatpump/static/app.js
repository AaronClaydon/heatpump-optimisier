const $ = (selector) => document.querySelector(selector);
let snapshot;
let editing = false;
const palette = ["#006457", "#b4511c", "#434f9f"];

function element(tag, text, parent) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (parent) parent.append(node);
  return node;
}

async function request(path, body) {
  const response = await fetch(path, body === undefined ? {} : {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body),
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || response.statusText);
  return result;
}

function error(message = "") {
  $("#error").hidden = !message;
  $("#error").textContent = message;
}

function format(value, suffix, precision = 2) {
  return Number.isFinite(value) ? value.toFixed(precision) + suffix : "Unavailable";
}

function timeLabel(value) {
  return new Intl.DateTimeFormat(undefined, {timeZone: snapshot.settings.timezone || "Europe/London",
    hour: "2-digit", minute: "2-digit", timeZoneName: "short"}).format(new Date(value));
}

function graph(title, timeline, series, unit, stepped = false, note) {
  if (!timeline?.length || !series.some((line) => line.values.some(Number.isFinite))) return;
  const section = element("section", undefined, $("#charts"));
  element("h2", title, section);
  if (note) element("p", note, section);
  const canvas = element("canvas", undefined, section);
  canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label", title + " over the upcoming planning horizon");
  const legend = element("ul", undefined, section);
  legend.className = "legend";
  for (const line of series) element("li", line.name, legend);
  const observer = new ResizeObserver(() => draw(canvas, timeline, series, unit, stepped));
  observer.observe(canvas);
  canvasObservers.push(observer);
}
let canvasObservers = [];

function draw(canvas, times, series, unit, stepped) {
  const width = canvas.clientWidth, height = canvas.clientHeight, dpr = devicePixelRatio || 1;
  if (!width || !height) return;
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  const p = {left: 54, right: 11, top: 12, bottom: 29};
  const values = series.flatMap((line) => line.values).filter(Number.isFinite);
  let min = Math.min(...values), max = Math.max(...values);
  if (max === min) { max += .5; min -= .5; }
  const first = new Date(times[0]).getTime();
  const span = Math.max(1, new Date(times[times.length - 1]).getTime() - first);
  const x = (i) => p.left + (new Date(times[i]).getTime() - first) / span * (width - p.left - p.right);
  const y = (v) => height - p.bottom - (v - min) * (height - p.top - p.bottom) / (max - min);
  ctx.font = "11px system-ui";
  ctx.fillStyle = "#345153";
  for (let i = 0; i <= 4; i++) {
    const v = min + (max - min) * i / 4;
    ctx.strokeStyle = "#dce6e0";
    ctx.beginPath(); ctx.moveTo(p.left, y(v)); ctx.lineTo(x(times.length - 1), y(v)); ctx.stroke();
    ctx.fillText(v.toFixed(unit === "£" ? 2 : 1) + unit, 0, y(v) + 4);
  }
  const labelCount = width < 550 ? 3 : 5;
  for (let i = 0; i < labelCount; i++) {
    const fraction = i / (labelCount - 1);
    const label = timeLabel(first + fraction * span);
    const left = p.left + fraction * (width - p.left - p.right);
    ctx.fillText(label, Math.min(width - ctx.measureText(label).width, left), height - 6);
  }
  series.forEach((line, j) => {
    ctx.strokeStyle = palette[j % palette.length];
    ctx.lineWidth = 2;
    ctx.setLineDash(j >= palette.length ? [4, 2] : []);
    let previous;
    ctx.beginPath();
    line.values.forEach((v, i) => {
      if (!Number.isFinite(v)) {
        if (stepped && previous !== undefined) ctx.lineTo(x(i), y(previous));
        previous = undefined;
        return;
      }
      if (previous === undefined) ctx.moveTo(x(i), y(v));
      else {
        if (stepped) ctx.lineTo(x(i), y(previous));
        ctx.lineTo(x(i), y(v));
      }
      previous = v;
    });
    ctx.stroke();
  });
}

function renderPlanOverview(status) {
  const section = $("#plan-overview");
  const canvas = $("#plan-overview-chart");
  const control = $("#plan-overview-interval");
  const detail = $("#plan-overview-detail");
  const starts = (status.time_start || []).map(Date.parse);
  const ends = (status.times || []).map(Date.parse);
  if (!starts.length || starts.length !== ends.length || !status.heat?.length ||
      !starts.every((start, i) => Number.isFinite(start) && ends[i] > start)) {
    section.hidden = true;
    return;
  }

  const dhw = starts.map((_, i) => status.dhw?.active?.[i] === true
    ? "on" : status.plant_reserved?.[i] || status.dhw?.protected?.[i] ? "reserved" : "off");
  const zoneColours = ["#006457", "#434f9f", "#00758c", "#824470", "#426525"];
  const lanes = (status.zones || []).map((name, zone) => ({
    name, colour: zoneColours[zone % zoneColours.length],
    states: starts.map((_, i) => {
      const heat = status.heat[i]?.[zone];
      const active = Number.isFinite(heat) ? heat > .01 : status.demand?.[i]?.[zone] === true;
      return dhw[i] === "off" && active ? "on" : "off";
    }),
  }));
  const spaceHeatingPlanned = lanes.some((lane) => lane.states.includes("on"));
  if (snapshot.settings.dhw?.enabled || dhw.some((state) => state !== "off")) {
    lanes.push({name: "Hot water", colour: "#b4511c", states: dhw});
  }
  const flow = starts.map((_, i) => status.flow?.planned_c?.[i]);
  const targets = flow.filter(Number.isFinite);
  const diagnostic = status.status === "absolute_minimum_unreachable";
  const note = $("#plan-overview-note");
  note.hidden = !diagnostic;
  note.textContent = "No feasible schedule. Shading shows the heating tested by the diagnostic solve.";
  const tickTime = new Intl.DateTimeFormat(undefined, {
    timeZone: snapshot.settings.timezone || "Europe/London", hour: "2-digit",
    minute: "2-digit", timeZoneName: "short",
  });
  const fullTime = new Intl.DateTimeFormat(undefined, {
    timeZone: snapshot.settings.timezone || "Europe/London", weekday: "short",
    hour: "2-digit", minute: "2-digit", timeZoneName: "short",
  });
  const peak = (status.peak_periods || []).map((window) => ({
    ...window, start: Date.parse(window.start), end: Date.parse(window.end),
  }));
  const tariffStyles = {
    cheap: {label: "Cheap / off-peak", colour: "#267b61"},
    standard: {label: "Standard", colour: "#58688f"},
    peak: {label: "Peak", colour: "#a46320"},
  };
  const tariffStyle = (band) => Object.hasOwn(tariffStyles, band)
    ? tariffStyles[band] : {label: band, colour: "#546562"};
  const tariffs = (status.tariff_windows || peak.map((window) => ({...window, band: "peak"})))
    .map((window) => ({...window, start: new Date(window.start).valueOf(), end: new Date(window.end).valueOf()}));
  const legend = $("#plan-overview-tariffs");
  legend.replaceChildren();
  legend.hidden = !tariffs.length;
  const bands = new Set(tariffs.map(({band}) => band));
  for (const band of new Set([...Object.keys(tariffStyles), ...bands])) {
    if (!bands.has(band)) continue;
    const {label, colour} = tariffStyle(band);
    element("li", label, legend).style.setProperty("--band-colour", colour);
  }
  const peakSummary = $("#plan-overview-peak");
  peakSummary.replaceChildren();
  peakSummary.hidden = !peak.length;
  const durationLabel = (value) => {
    const minutes = Math.round(value), hours = Math.floor(minutes / 60), rest = minutes % 60;
    return [hours ? hours + " h" : "", rest ? rest + " min" : ""].filter(Boolean).join(" ") || "off";
  };
  for (const period of peak) {
    const summary = (status.zones || []).map((zone, i) => zone + " " + durationLabel(period.zone_minutes[i]));
    if (snapshot.settings.dhw?.enabled) summary.push("Hot water " + durationLabel(period.dhw_minutes));
    element("li", `Peak tariff ${fullTime.formatRange(new Date(period.start), new Date(period.end))} · ${summary.join(" · ")}`, peakSummary);
  }
  const first = starts[0], last = ends.at(-1), span = last - first;
  const chosen = Number(control.dataset.at);
  let selected = starts.findIndex((start, i) => chosen >= start && chosen < ends[i]);
  if (selected < 0) selected = 0;
  control.max = starts.length - 1;
  control.disabled = starts.length === 1;
  canvas.style.height = (120 + lanes.length * 28) + "px";
  section.hidden = false;

  const left = () => canvas.clientWidth < 480 ? 91 : 112;
  function paint() {
    const width = canvas.clientWidth, height = canvas.clientHeight, dpr = devicePixelRatio || 1;
    const labelWidth = left(), right = 10, plotWidth = width - labelWidth - right;
    if (plotWidth <= 0 || !height) return;
    control.style.marginLeft = labelWidth + "px";
    control.style.width = plotWidth + "px";
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    const ctx = canvas.getContext("2d");
    ctx.scale(dpr, dpr);
    ctx.font = "11px system-ui";
    const x = (at) => labelWidth + (at - first) / span * plotWidth;
    const top = 14, bottom = 77, lanesTop = 90;
    ctx.fillStyle = "#edf5ee";
    ctx.fillRect(labelWidth, top, plotWidth, bottom - top);
    lanes.forEach((lane, row) => {
      const y = lanesTop + row * 28;
      ctx.fillStyle = "#edf2ef";
      ctx.fillRect(labelWidth, y, plotWidth, 21);
      ctx.fillStyle = lane.colour;
      ctx.fillRect(0, y + 7, 7, 7);
      ctx.fillStyle = "#183236";
      ctx.fillText(lane.name, 12, y + 14, labelWidth - 17);
      lane.states.forEach((state, i) => {
        if (state === "off") return;
        const start = x(starts[i]), end = x(ends[i]);
        ctx.fillStyle = state === "reserved" ? "#d6b9a4" : lane.colour;
        ctx.fillRect(start, y, end - start, 21);
        if (state === "reserved") {
          ctx.strokeStyle = lane.colour;
          ctx.setLineDash([2, 2]);
          ctx.beginPath(); ctx.moveTo(start, y + 10.5); ctx.lineTo(end, y + 10.5); ctx.stroke();
          ctx.setLineDash([]);
        }
      });
    });

    const axisY = height - 9;
    for (const period of tariffs) {
      const start = x(period.start), end = x(period.end);
      ctx.fillStyle = tariffStyle(period.band).colour;
      ctx.fillRect(start, top - 9, end - start, 6);
      if (period.band !== "peak") continue;
      ctx.strokeStyle = ctx.fillStyle;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(start, top - 4); ctx.lineTo(start, axisY - 14);
      ctx.moveTo(end, top - 4); ctx.lineTo(end, axisY - 14);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    const columns = width < 480 ? 2 : width < 720 ? 4 : 6;
    for (let i = 0; i <= columns; i++) {
      const at = first + i * span / columns, plotX = x(at);
      ctx.strokeStyle = "#c4d1cc";
      ctx.beginPath(); ctx.moveTo(plotX, top); ctx.lineTo(plotX, axisY - 14); ctx.stroke();
      const label = tickTime.format(at);
      const textWidth = ctx.measureText(label).width;
      ctx.fillStyle = "#345153";
      ctx.fillText(label, Math.max(labelWidth, Math.min(plotX - textWidth / 2, width - textWidth)), axisY);
    }

    ctx.fillStyle = "#253b61";
    ctx.fillText("Shared flow", 0, (top + bottom) / 2);
    if (targets.length) {
      const min = Math.floor(Math.min(...targets)) - 1, max = Math.ceil(Math.max(...targets)) + 1;
      const y = (value) => bottom - (value - min) / (max - min) * (bottom - top);
      ctx.fillText(max + "°C", labelWidth - 32, top + 5);
      ctx.fillText(min + "°C", labelWidth - 32, bottom);
      ctx.strokeStyle = "#253b61";
      ctx.lineWidth = 2;
      if (diagnostic) ctx.setLineDash([4, 3]);
      ctx.beginPath();
      flow.forEach((target, i) => {
        if (!Number.isFinite(target)) return;
        if (Number.isFinite(flow[i - 1]) && ends[i - 1] === starts[i]) ctx.lineTo(x(starts[i]), y(target));
        else ctx.moveTo(x(starts[i]), y(target));
        ctx.lineTo(x(ends[i]), y(target));
      });
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.lineWidth = 1;
    } else {
      ctx.fillText(spaceHeatingPlanned
        ? "Flow forecast unavailable" : "No space-heating flow scheduled",
        labelWidth + 8, (top + bottom) / 2, plotWidth - 16);
    }
    ctx.strokeStyle = "#142c31";
    const cursor = x((starts[selected] + ends[selected]) / 2);
    ctx.beginPath(); ctx.moveTo(cursor, top); ctx.lineTo(cursor, axisY - 14); ctx.stroke();
  }

  function select(index) {
    selected = index;
    control.value = index;
    control.dataset.at = starts[index];
    const active = lanes.filter((lane) => lane.states[index] === "on").map((lane) => lane.name);
    if (dhw[index] === "reserved") active.push("Hot water reserved");
    const bits = [
      `${fullTime.format(starts[index])}–${fullTime.format(ends[index])}`,
      active.join(", ") || "No heating scheduled",
    ];
    if (Number.isFinite(flow[index])) bits.push("Flow " + format(flow[index], " °C", 1));
    const slotBands = new Set(tariffs.filter(({start, end}) => start < ends[index] && end > starts[index])
      .map(({band}) => tariffStyle(band).label));
    const price = status.prices?.[index];
    if (slotBands.size) bits.push([...slotBands].join(" → ") + " tariff");
    if (Number.isFinite(price)) {
      bits.push(format(price * 100, "p/kWh", 1) + (slotBands.size > 1 ? " slot average" : ""));
    }
    if (diagnostic) bits.push("Diagnostic forecast");
    detail.textContent = bits.join(" · ");
    control.setAttribute("aria-valuetext", detail.textContent);
    paint();
  }
  function point(event) {
    const at = first + span * (event.offsetX - left()) / (canvas.clientWidth - left() - 10);
    const index = starts.findIndex((start, i) => at >= start && at < ends[i]);
    if (index >= 0 && index !== selected) select(index);
  }
  canvas.onpointermove = (event) => { if (event.pointerType === "mouse") point(event); };
  canvas.onclick = point;
  control.oninput = () => select(Number(control.value));
  select(selected);
  const observer = new ResizeObserver(paint);
  observer.observe(canvas);
  canvasObservers.push(observer);
}

function renderStatus() {
  const status = snapshot.status;
  const mode = status.control?.mode === "restored" ? "fallback"
    : status.control?.mode === "conflict" ? "override" : status.mode || snapshot.settings.mode || "shadow";
  $("#mode").textContent = (snapshot.demo ? "Simulation · " : "") + mode[0].toUpperCase() + mode.slice(1) +
    (status.generated_at ? " · " + timeLabel(status.generated_at) : "");
  $("#explanation").textContent = status.explanation || "Waiting for the first plan.";
  const metrics = $("#metrics");
  const energy = status.energy || {};
  const cost = status.cost;
  const hotWater = status.dhw;
  const flow = status.flow;
  const combined = status.baseline_scope === "space_only";
  const date = new Intl.DateTimeFormat("en-CA", {timeZone: snapshot.settings.timezone || "Europe/London"});
  const today = date.format(new Date());
  const daily = snapshot.energy_history[today]?.space;
  const monthly = Object.entries(snapshot.energy_history).filter(([day, values]) =>
    day.startsWith(today.slice(0, 7)) && Object.keys(values.space?.cost || {}).length);
  const sum = (values) => Object.values(values || {}).reduce((total, value) => total + value, 0);
  metrics.replaceChildren();
  const totals = [];
  if (Number.isFinite(cost)) {
    totals.push([combined ? "Combined plan cost" : "Plan cost", format(cost, " GBP")],
      [combined ? "Conventional space-only baseline cost" : "Conventional thermostat baseline cost", format(status.baseline?.cost, " GBP")],
      ["Plan comfort shortfall", format(status.comfort_degree_hours, " °C·h")],
      ["Baseline comfort shortfall", format(status.baseline?.comfort_degree_hours, " °C·h")]);
    if (!flow && !combined && Number.isFinite(status.baseline?.cost) &&
        status.comfort_degree_hours <= status.baseline.comfort_degree_hours + .01 &&
        status.status !== "absolute_minimum_unreachable") {
      totals.push(["Modelled cost difference", format(status.baseline.cost - cost, " GBP")]);
    }
  }
  if (status.status === "absolute_minimum_unreachable") {
    for (const zone of status.floor_shortfall_by_zone || []) {
      totals.push([zone.zone + " minimum-temperature shortfall", format(zone.degree_hours, " °C·h")],
        [zone.zone + " largest gap · " + timeLabel(zone.worst_at),
          `${format(zone.predicted_c, " °C", 1)} forecast / ${format(zone.minimum_c, " °C", 1)} modelled minimum`]);
    }
  }
  if (flow?.comparison) {
    totals.push([flow.reference_source + " MPC cost", format(flow.comparison.cost, " GBP")],
      ["Reference MPC comfort shortfall", format(flow.comparison.comfort_degree_hours, " °C·h")]);
    if (Number.isFinite(flow.comparison.cost_difference)) {
      totals.push(["Modelled cost difference at matched comfort", format(flow.comparison.cost_difference, " GBP")]);
    }
  }
  totals.push(["Thermal output", format(energy.thermal_kw, " kW")],
    ["Electrical power", format(energy.electrical_kw, " kW")],
    ["Logged heating cost today", format(daily?.cost && sum(daily.cost), " GBP")],
    ["Logged heating cost this month", format(monthly.length ?
      monthly.reduce((total, [, values]) => total + sum(values.space.cost), 0) : null, " GBP")]);
  for (const [label, value] of totals) {
    const item = element("div", undefined, metrics);
    item.className = "metric";
    element("span", label, item);
    element("strong", value, item);
  }
  canvasObservers.forEach((observer) => observer.disconnect());
  canvasObservers = [];
  renderPlanOverview(status);
  $("#charts").replaceChildren();
  graph("Electricity price", status.time_start, [{name: "GBP/kWh", values: status.prices || []}], "£", true);
  graph("Outdoor forecast", status.time_start, [{name: "Outdoor temperature", values: status.outdoor || []}], "°C");
  if (flow?.planned_c?.some(Number.isFinite) || flow?.diagnostic_c?.some(Number.isFinite)) {
    const times = [...status.time_start, status.times.at(-1)];
    const series = [
      {name: flow.status === "diagnostic" ? "Diagnostic flow" : "Modelled flow plan", values: [...(flow.planned_c || []), null]},
      {name: flow.reference_source || "Fixed reference",
        values: [...(flow.reference_schedule_c || status.time_start.map(() => flow.reference_c)), null]},
    ];
    if (flow.diagnostic_c) series.push({name: "Infeasible flow scenario", values: [...flow.diagnostic_c, null]});
    const shortfall = flow.diagnostic_floor_degree_hours ?? (flow.status === "diagnostic" ? status.absolute_degree_hours : null);
    graph("Shared space-heating flow", times, series, "°C", true,
      Number.isFinite(shortfall) ? `${status.model?.ready ? "Infeasible scenario" : "Provisional forecast"} · minimum temperature shortfall ${format(shortfall, " °C·h")}` : undefined);
  }
  $("#hot-water").hidden = !snapshot.settings.dhw?.enabled || !hotWater;
  if (hotWater && snapshot.settings.dhw?.enabled) {
    $("#hot-water-plan").textContent = hotWater.reason || "Waiting for a cylinder plan.";
    const details = $("#hot-water-details");
    details.replaceChildren();
    const logged = snapshot.energy_history[today]?.dhw?.cost;
    const fields = [
      ["Cylinder now", format("observed_current" in hotWater ? hotWater.observed_current : hotWater.current, " °C", 1)],
      ["Current normal target", format(hotWater.target, " °C", 1)],
      ["Modelled service reserve", format(hotWater.minimum, " °C", 1)],
      ["Forecast DHW cost", format(hotWater.cost, " GBP")],
      ["Logged DHW cost today", format(logged && sum(logged), " GBP")],
      ["Expected draws", hotWater.demand_source || "Unavailable"],
      ["Cylinder model", hotWater.capacity_source || "Unavailable"],
      ["Efficiency model", hotWater.cop_source || "Unavailable"],
      ["FTC hot-water permit", hotWater.deferral_active === true ? "Temporarily deferred by the optimiser"
        : hotWater.existing_schedule_prohibits === true ? "Currently prohibits DHW"
        : hotWater.existing_schedule_prohibits === false ? "Currently permits DHW" : "Permit state unavailable"],
    ];
    if (hotWater.observed_hygiene ?? hotWater.hygiene_active) fields.push(["Hygiene programme", "Active"]);
    if (hotWater.first_protected_start) fields.push(["First protected interval", timeLabel(hotWater.first_protected_start)]);
    for (const [label, value] of fields) {
      element("dt", label, details);
      element("dd", value, details);
    }
    if (hotWater.predicted_temperature?.length) {
      const times = [status.generated_at, ...status.times];
      graph("Cylinder temperature", times, [
        {name: "Predicted temperature", values: [hotWater.current, ...hotWater.predicted_temperature]},
        {name: "Service reserve", values: times.map(() => hotWater.minimum)},
        {name: "Existing target", values: times.map(() => hotWater.target)},
      ], "°C");
      graph("Planned cylinder heat", status.time_start, [
        {name: "Cylinder heating power", values: hotWater.heat},
      ], " kW", true);
    }
  }
  if (status.temperature?.length) {
    status.zones.forEach((zone, index) => {
      const rooms = status.rooms[index];
      const values = status.temperature.map((row) => row[index]);
      const history = (snapshot.room_history || []).filter((row) => row.at < status.generated_at);
      const series = rooms.map((room) => ({
        name: room.name + (room.source === "thermostat_estimate" ? " (estimated)" : ""),
        values: [...history.map((row) => row.rooms[room.sensor]), room.current,
          ...values.map((v) => Number.isFinite(room.offset) ? v + room.offset : null)]}));
      const times = [...history.map((row) => row.at), status.generated_at, ...status.times];
      graph(zone + " room temperatures", times, series, "°C");
      graph(zone + " heating demand", status.time_start, [
        {name: "Planned thermal power", values: status.heat.map((row) => row[index])},
        {name: "Baseline thermal power", values: (status.baseline?.heat || []).map((row) => row[index])},
      ], " kW", true);
    });
  }
  const diagnostics = $("#diagnostics");
  diagnostics.replaceChildren();
  const sensorHistory = snapshot.sensor_history;
  const openingFilter = status.model?.opening_filter;
  const temperatureSources = (status.zones || []).flatMap((zone, index) => {
    const thermostat = status.thermostats?.[index];
    const storage = status.storage_kw_bounds?.[index];
    const delivery = status.model?.call_delivery_kw?.[index];
    const learnedDelivery = status.model?.call_delivery_learned?.[index];
    const score = status.model?.metrics?.zones?.[index];
    const age = (minutes) => Number.isFinite(minutes) ? ` · ${Math.round(minutes)} min old` : "";
    return [
      [zone + " zone estimate", format(status.current?.[index], " °C", 1)],
      [zone + " thermostat reading", format(thermostat?.current, " °C", 1) + age(thermostat?.age_minutes)],
      ...(Number.isFinite(delivery) ? [[zone + " heat delivered per call",
        format(delivery, " kW average", 2) + (learnedDelivery
          ? ` · ${status.model.call_delivery_samples[index]} solo-call samples`
          : " · configured capacity pending local evidence")]] : []),
      ...(score?.coupling_validation ? [[zone + " heat transfer",
        score.coupling_validation.supported
          ? `Supported by ${score.coupling_validation.windows} overnight windows`
          : "Independent zone model until overnight transfer can be validated"]] : []),
      ...(score?.forecasts?.overnight ? [[zone + " overnight demand forecast",
        score.forecasts.overnight.action_independent_windows
          ? `${format(score.forecasts.overnight.action_rmse, " °C RMSE", 2)} · ${score.forecasts.overnight.action_independent_windows} independent windows`
          : "No independent overnight validation"]] : []),
      ...(storage?.length === 2 && storage[1] - storage[0] >= .1
        ? [[zone + " stored heat uncertainty", `${format(storage[0], "", 1)}–${format(storage[1], " kW equivalent", 1)}`]]
        : []),
      ...(status.rooms?.[index] || []).map((room) => {
        const measured = "measured" in room ? room.measured : room.current;
        const value = format(measured, " °C", 1) + age(room.age_minutes);
        const detail = room.source === "thermostat_estimate"
          ? ` · used ${format(room.current, " °C", 1)} from thermostat estimate`
          : room.source === "delayed" ? " · lower weight" : "";
        const validation = status.model?.metrics?.zones?.[index]?.rooms?.[room.sensor]?.["3h"];
        const score = validation?.samples
          ? ` · 3h forecast RMSE ${format(validation.rmse, " °C", 2)} over ${validation.samples} direct readings`
          : " · no 3h room validation";
        return [room.name, value + detail + score];
      }),
    ];
  });
  for (const [label, value] of [
    ["Plan status", status.status],
    ["Equipment control", status.control?.reason || status.model?.control_reason || "Advisory only"],
    ["Owned overrides", [
      ...Object.keys(snapshot.control_recovery?.owned || {}),
      ...Object.keys(snapshot.control_recovery?.holds || {}),
      snapshot.control_recovery?.flow?.entity,
    ].filter(Boolean).join(", ") || "None"],
    ["Zone temperature forecast", status.model?.ready ? "Validated with observed heat and thermostat demand" : "Learning or low confidence"],
    ["Training completed", status.model?.trained_at],
    ["Training history", status.model?.history_source],
    ...(openingFilter ? [["Window and door filter",
      `${openingFilter.contacts} contacts · ${openingFilter.excluded_intervals} × ${openingFilter.step_minutes}-minute training intervals excluded`]] : []),
    ["History samples", status.model?.samples],
    ["Training temperature coverage", format(
      Number.isFinite(status.model?.metrics?.coverage) ? status.model.metrics.coverage * 100 : null, "%", 0)],
    ["Local sensor snapshots", sensorHistory ? `${sensorHistory.count} retained over the last ${sensorHistory.retention_days} days` : null],
    ["Last local snapshot", sensorHistory?.latest ? timeLabel(sensorHistory.latest) : null],
    ["Tariff", status.tariff_source],
    ["Weather", status.weather_source],
    ["Electrical provenance", energy.provenance],
    ["COP provenance", energy.cop_provenance],
    ["COP", format(energy.cop, "")],
    ["Compressor frequency", format(energy.compressor_frequency, " Hz", 0)],
    ["Thermal energy price", format(energy.thermal_energy_price, " GBP/kWh")],
    ["Flow / return", format(energy.flow_temp, " °C") + " / " + format(energy.return_temp, " °C")],
    ...(flow ? [
      ["Flow control mode", flow.mode],
      ["Shared flow reference", format(flow.reference_c, " °C", 1)],
      ["Next modelled flow target", flow.next ? `${format(flow.next.target_c, " °C", 1)} · ${timeLabel(flow.next.at)}` : null],
      ["Flow assumptions", flow.reason],
    ] : []),
    ["Absolute minimum shortfall", format(status.absolute_degree_hours, " °C·h")],
    ["Logged tariff shares", Object.entries(daily?.tariff_kwh || {}).map(([name, value]) =>
      name + " " + format(100 * value / sum(daily.tariff_kwh), "%", 0)).join(", ") || null],
    ["Optimisation time", format(status.seconds, " s")],
    ...temperatureSources,
  ]) {
    element("dt", label, diagnostics); element("dd", value ?? "Unavailable", diagnostics);
  }
}

function renderSettings() {
  const settings = snapshot.settings;
  if (editing) return;
  const modeSelect = $("#mode-select");
  if (snapshot.automatic_available && !modeSelect.querySelector('option[value="automatic"]')) {
    const option = element("option", "Automatic · live equipment control", modeSelect);
    option.value = "automatic";
  }
  modeSelect.value = settings.mode || "shadow";
  $("#interval").value = settings.plan_minutes || 60;
  $("#hot-water-settings").hidden = !settings.dhw?.temperature_entity;
  $("#hot-water-enabled").checked = Boolean(settings.dhw?.enabled);
  $("#json-settings").value = JSON.stringify(settings, null, 2);
  $("#entities").textContent = (snapshot.entities || []).join("\n");
  const container = $("#rooms");
  container.replaceChildren();
  settings.zones.forEach((zone, i) => {
    element("h3", zone.name, container);
    const all = element("label", "Set all rooms in zone (°C)", container);
    const bulk = element("input", undefined, all);
    bulk.type = "number"; bulk.step = ".1"; bulk.min = "12"; bulk.max = "30";
    bulk.addEventListener("change", () => {
      if (bulk.value && bulk.checkValidity()) {
        container.querySelectorAll(`[data-zone="${i}"]`).forEach((field) => { field.value = bulk.value; });
      }
    });
    zone.rooms.forEach((room, j) => {
      const label = element("label", room.name || room.sensor, container);
      const input = element("input", undefined, label);
      input.type = "number"; input.min = "12"; input.max = "30"; input.step = ".1";
      input.value = room.target; input.required = true;
      input.dataset.zone = i; input.dataset.room = j;
      input.setAttribute("aria-label", (room.name || room.sensor) + " target in degrees Celsius");
    });
  });
}

async function refresh() {
  try {
    snapshot = await request("/api/status");
    renderStatus();
    renderSettings();
  } catch (failure) { error(failure.message); }
}

async function submit(path, body) {
  try {
    await request(path, body);
    editing = false;
    error();
    await refresh();
  } catch (failure) { error(failure.message); }
}
for (const form of document.querySelectorAll("form")) form.addEventListener("input", () => editing = true);
$("#settings").addEventListener("submit", (event) => {
  event.preventDefault();
  if (!snapshot) return;
  const settings = structuredClone(snapshot.settings);
  settings.mode = $("#mode-select").value;
  settings.plan_minutes = Number($("#interval").value);
  if (settings.mode === "automatic" && snapshot.settings.mode !== "automatic") {
    if (!settings.zones.every((zone) => zone.control?.actuator === "heatmiser_hold")) {
      error("Configure a timed-hold actuator and setpoint limits for each zone in Advanced settings.");
      return;
    }
    if (!confirm("Enable live control of the configured thermostats, flow target and hot water when the thermal model passes validation?")) return;
    settings.control = {...settings.control, verified: true, dry_run: false};
    settings.plan_minutes = Math.min(settings.plan_minutes, settings.step_minutes || 30);
  }
  if (settings.dhw?.temperature_entity) settings.dhw.enabled = $("#hot-water-enabled").checked;
  $("#rooms").querySelectorAll("[data-room]").forEach((input) => {
    settings.zones[input.dataset.zone].rooms[input.dataset.room].target = Number(input.value);
  });
  submit("/api/settings", settings);
});
$("#advanced").addEventListener("submit", (event) => {
  event.preventDefault();
  try { submit("/api/settings", JSON.parse($("#json-settings").value)); }
  catch (failure) { error(failure.message); }
});
for (const name of ["plan", "train", "reset"]) {
  $("#" + name).addEventListener("click", () => {
    if (name !== "reset" || confirm("Reset the learned thermal model and retrain from history?")) {
      submit("/api/action", {action: name});
    }
  });
}
refresh();
setInterval(refresh, 20000);
