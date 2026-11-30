"""Recorder alignment, model lifecycle, forecasts, and shadow plans."""

from bisect import bisect_right
from dataclasses import asdict
from datetime import timedelta
from math import ceil, isfinite
from statistics import median
from time import monotonic
from zoneinfo import ZoneInfo

import numpy as np

from .dhw import (
    binary,
    cylinder_temperature,
    learn_cylinder,
    prepare_cylinder,
    read_cylinder,
    reserve_observed_cycle,
)
from .flow import (
    COMPENSATION,
    flow_scenarios,
    observed_weather_curve,
    reference_scenario,
)
from .model import ZoneModel, fit, training_split
from .mpc import plan
from .providers import energy, forecast_grid, tariff_windows, tariffs, timestamp
from .settings import clock, room_limits, sensor_temperature
from .temperatures import room_age_limit, zone_temperatures
from .ventilation import excluded_intervals


def parsed_time(value):
    try:
        return timestamp(value)
    except (ValueError, TypeError, AttributeError):
        return None


def state_time(state, live=False):
    if not state:
        return None
    if live:
        return parsed_time(
            state.get("last_reported")
            or state.get("last_updated")
            or state.get("last_changed")
        )
    return parsed_time(state.get("last_updated") or state.get("last_changed"))


def fresh_states(states, settings, now):
    stale = timedelta(minutes=settings.get("stale_minutes", 180))
    return {
        entity: state
        for entity, state in states.items()
        if (seen := state_time(state, live=True)) is not None
        and -timedelta(minutes=5) <= now - seen <= stale
    }


def demand(states, zone):
    if zone.get("demand"):
        return {"on": True, "off": False}.get(
            states.get(zone["demand"], {}).get("state")
        )
    state = states.get(zone.get("climate"), {})
    action = state.get("attributes", {}).get("hvac_action")
    return {"heating": True, "idle": False, "off": False}.get(action)


def relevant(settings):
    keys = (
        "outdoor",
        "feed",
        "return",
        "flow",
        "compressor",
        "compressor_frequency",
        "mode",
        "defrost",
        "measured_power",
        "reported_power",
        "cop",
        "solar_entity",
    )
    entities = {settings.get("inputs", {}).get(k) for k in keys}
    entities.update(settings.get("ventilation", {}).get("contacts", []))
    if (flow := settings.get("flow", {})).get("enabled"):
        entities.update((flow.get("reference_entity"), flow.get("mode_entity")))
    for zone in settings["zones"]:
        entities.update(
            (
                zone.get("demand"),
                zone.get("climate"),
                zone.get("thermostat_temperature_sensor"),
            )
        )
        entities.update(room["sensor"] for room in zone["rooms"])
    if (dhw := settings.get("dhw", {})).get("enabled"):
        entities.update(
            dhw.get(key)
            for key in (
                "temperature_entity",
                "hygiene_entity",
                "setpoint_entity",
                "restart_drop_entity",
                "prohibit_entity",
            )
        )
    return sorted(entities - {None, ""})


def aligned(history, starts, settings, local_snapshots=()):
    max_age = timedelta(minutes=settings.get("stale_minutes", 180))
    inputs = settings["inputs"]
    stateful = {inputs.get("mode"), inputs.get("compressor"), inputs.get("defrost")}
    stateful.add(settings.get("dhw", {}).get("hygiene_entity"))
    limits = {}
    for zone in settings["zones"]:
        stateful.update((zone.get("climate"), zone.get("demand")))
        if entity := zone.get("thermostat_temperature_sensor"):
            limits[entity] = timedelta(
                minutes=zone.get(
                    "thermostat_max_age_minutes", min(60, max_age.total_seconds() / 60)
                )
            )
        for room in zone["rooms"]:
            entities_age = timedelta(minutes=room_age_limit(room, settings))
            limits[room["sensor"]] = max(
                entities_age, limits.get(room["sensor"], timedelta())
            )
    pairs = {}
    for entity, states in history.items():
        events = [(state_time(state), state) for state in states]
        events = sorted(
            (event for event in events if event[0] is not None),
            key=lambda event: event[0],
        )
        pairs[entity] = ([event[0] for event in events], [event[1] for event in events])
    local_times = [at for at, _ in local_snapshots]
    for at in starts:
        local_index = bisect_right(local_times, at) - 1
        if local_index >= 0:
            # A polling outage is missing data. Older Recorder values cannot
            # be carried through the local collection period.
            captured, snapshot = local_snapshots[local_index]
            yield (snapshot if at - captured < timedelta(minutes=10) else {}), True
            continue
        snapshot = {}
        for entity, (times, states) in pairs.items():
            index = bisect_right(times, at) - 1
            limit = (
                timedelta(days=1) if entity in stateful else limits.get(entity, max_age)
            )
            if index >= 0 and at - times[index] <= limit:
                snapshot[entity] = states[index]
        yield snapshot, False


def sun_reading(states, settings):
    raw = states.get(settings["inputs"].get("solar_entity"), {}).get("state")
    try:
        value = float(raw)
        return (
            max(0.0, min(1.0, value / settings["inputs"].get("solar_scale", 1000)))
            if isfinite(value)
            else 0.0
        )
    except (TypeError, ValueError):
        return 0.0


def zone_heat_input(mode, thermal_kw, demands, shares, limit_kw):
    if mode in ("idle", "dhw", "hygiene"):
        return [0.0] * len(shares)
    if (
        mode != "space"
        or thermal_kw is None
        or not 0 <= thermal_kw <= limit_kw
        or None in demands
    ):
        return None
    total = sum(share for share, active in zip(shares, demands) if active)
    if total == 0:
        return [0.0] * len(shares) if thermal_kw == 0 else None
    return [
        thermal_kw * share / total if active else 0.0
        for share, active in zip(shares, demands)
    ]


def propagate_storage(bounds, retention, heat, limit_kw):
    """Propagate the range of stored heat allowed by known or missing input."""
    lower, upper = bounds
    input_lower, input_upper = (
        (heat, heat) if heat is not None and isfinite(heat) else (0.0, limit_kw)
    )
    return [
        float(retention * lower + (1 - retention) * input_lower),
        float(retention * upper + (1 - retention) * input_upper),
    ]


def fit_history(history, start, now, settings, *, local_snapshots=()):
    minutes = settings.get("step_minutes", 30)
    step = timedelta(minutes=minutes)
    if now - start >= step:
        # Keep resampling boundaries fixed across retrains. Restarting the
        # app a few minutes later must not redefine every historical slot.
        start = timestamp(start)
        hour = start.replace(minute=0, second=0, microsecond=0)
        start = hour + ceil((start - hour) / step) * step
    substeps = minutes // 5
    sample = timedelta(minutes=5)
    zones = settings["zones"]
    config = settings["inputs"]
    thermal_limit = 1.5 * settings.get("plant_kw", 5)
    intervals = int((now - start) / step)
    ventilation = settings.get("ventilation", {})
    vented = excluded_intervals(
        history, local_snapshots, start, intervals, step, ventilation
    )
    measurements = aligned(
        history,
        (start + k * sample for k in range(intervals * substeps + 1)),
        settings,
        local_snapshots,
    )
    rows = []
    tank_rows = []
    tank = settings.get("dhw", {})
    single_zone_power = [[] for _ in zones]
    solo_call_power = [[] for _ in zones]
    flow_config = settings.get("flow", {})
    curve_samples = []
    previous_feed = None
    stable_feed_samples = 0
    offset_samples = {}
    all_pairs = []
    temperature_entities = {
        entity
        for zone in zones
        for entity in (
            zone.get("climate"),
            zone.get("thermostat_temperature_sensor"),
            *(room["sensor"] for room in zone["rooms"]),
        )
        if entity
    }
    temperature_states = []
    for index, (snapshot, locally_sampled) in enumerate(measurements):
        at = start + index * sample
        interval = index // substeps
        affected = interval < len(vented) and vented[interval]
        # This is a discrete setting, which ESPHome typically sends on change.
        flow_mode = snapshot.get(flow_config.get("mode_entity"), {}).get("state", "")
        temperatures, room_readings, _, _ = zone_temperatures(snapshot, settings, at)
        temperature_states.append(
            {
                entity: snapshot[entity]
                for entity in temperature_entities & snapshot.keys()
            }
        )
        all_pairs.append(
            [
                (room["sensor"], room["pair"])
                for zone_rooms in room_readings
                for room in zone_rooms
                if room["pair"] and not affected
            ]
        )
        if locally_sampled:
            snapshot = fresh_states(snapshot, settings, at)
        outdoor = sensor_temperature(snapshot.get(config.get("outdoor")))
        readings = energy(snapshot, config)
        demands = [demand(snapshot, zone) for zone in zones]
        thermal = readings.get("thermal_kw")
        mode = readings.get("mode")
        if thermal is not None and thermal > thermal_limit:
            thermal = None
        if tank.get("enabled"):
            tank_temp = cylinder_temperature(
                snapshot.get(tank.get("temperature_entity"))
            )
            tank_mode = (
                "hygiene"
                if binary(snapshot, tank.get("hygiene_entity")) is True
                else mode
            )
            independent = readings.get("cop_provenance") in (
                "calculated_from_measured_power",
                "calculated_from_reported_power",
            )
            tank_rows.append(
                (
                    start + index * sample,
                    tank_temp,
                    tank_mode,
                    thermal,
                    readings.get("cop") if independent else None,
                )
            )
            mode = tank_mode
        if flow_config.get("enabled"):
            feed = readings["flow_temp"]
            feed_seen = state_time(
                snapshot.get(config.get("feed")), live=locally_sampled
            )
            if (
                not affected
                and mode == "space"
                and str(flow_mode).strip().lower() == COMPENSATION
                and outdoor is not None
                and feed is not None
                and thermal is not None
                and thermal > 0.5
                and feed_seen is not None
                and timedelta(minutes=-1) <= at - feed_seen <= timedelta(minutes=10)
            ):
                stable_feed_samples = (
                    stable_feed_samples + 1
                    if previous_feed is not None and abs(feed - previous_feed) <= 1
                    else 1
                )
                if stable_feed_samples >= 3:
                    curve_samples.append((outdoor, feed))
                previous_feed = feed
            else:
                previous_feed, stable_feed_samples = None, 0
        rows.append(
            (
                temperatures,
                outdoor,
                demands,
                mode,
                thermal,
                sun_reading(snapshot, settings),
            )
        )

    # Fit the available period rather than treating days before collection began
    # as missing samples. Keep outages inside the observed period as gaps.
    first = next(
        (
            i
            for i in range(0, len(rows), substeps)
            if None not in rows[i][0] and rows[i][1] is not None
        ),
        len(rows) - 1,
    )
    rows = rows[first:]
    tank_rows = tank_rows[first:]
    vented = vented[first // substeps :]
    fit_start = start + first * sample
    split = training_split(len(rows[::substeps]), minutes)
    for index, (_, _, demands, mode, thermal, _) in enumerate(
        rows[: max(0, split - 1) * substeps]
    ):
        for entity, pair in all_pairs[first + index]:
            offset_samples.setdefault(entity, {}).setdefault(pair["at"], pair["offset"])
        active = [i for i, value in enumerate(demands) if value]
        if not vented[index // substeps] and None not in demands and len(active) == 1:
            if mode in ("idle", "defrost"):
                solo_call_power[active[0]].append(0.0)
            elif mode == "space" and thermal is not None and thermal >= 0:
                solo_call_power[active[0]].append(thermal)
                if thermal > 0.15:
                    single_zone_power[active[0]].append(thermal)

    shares = [
        median(power) if len(power) >= 6 else zone.get("kw", 3)
        for power, zone in zip(single_zone_power, zones)
    ]
    delivery_learned = [
        len(power) >= 6 and len(running) >= 3
        for power, running in zip(solo_call_power, single_zone_power)
    ]
    delivery = [
        min(zone.get("kw", 3), sum(power) / len(power))
        if learned
        else zone.get("kw", 3)
        for zone, power, learned in zip(zones, solo_call_power, delivery_learned)
    ]
    plant_kw = settings.get("plant_kw", 5)
    scale = plant_kw / max(plant_kw, sum(delivery))
    # Forecast available space heat from demand. An observed DHW/hygiene
    # interval is an external plant reservation, as it is in the optimiser.
    action_heat = [
        [0.0] * len(zones)
        if mode in ("dhw", "hygiene")
        else [kw * scale if active else 0.0 for kw, active in zip(delivery, demands)]
        if mode in ("space", "idle", "defrost") and None not in demands
        else [np.nan] * len(zones)
        for _, _, demands, mode, _, _ in rows
    ]
    heat = [
        zone_heat_input(mode, thermal, demands, shares, thermal_limit)
        or [np.nan] * len(zones)
        for _, _, demands, mode, thermal, _ in rows
    ]
    temps = np.asarray([row[0] for row in rows[::substeps]], dtype=float)
    outdoor = np.asarray([row[1] for row in rows[::substeps]], dtype=float)
    solar = np.asarray([row[5] for row in rows[::substeps]], dtype=float)

    def aggregate(samples):
        out = []
        for index in range(0, len(samples) - 1, substeps):
            readings = np.asarray(samples[index : index + substeps])
            valid = readings[np.isfinite(readings).all(axis=1)]
            out.append(
                np.mean(valid, axis=0)
                if not vented[index // substeps] and len(valid) >= ceil(0.8 * substeps)
                else np.full(len(zones), np.nan)
            )
        return np.asarray(out + [np.full(len(zones), np.nan)])

    # Preserve each direct reading's own timestamp, including packets
    # between two modelling boundaries. Polling the same reading adds no data.
    room_sensors = {room["sensor"] for zone in zones for room in zone["rooms"]}
    room_events = {entity: {} for entity in room_sensors}

    def collect(entity, state, observed_at):
        seen = state_time(state)
        value = sensor_temperature(state)
        if seen is not None and fit_start <= seen <= observed_at and value is not None:
            room_events[entity][(seen - fit_start) / step] = value

    recorder_end = local_snapshots[0][0] if local_snapshots else now
    for entity in room_sensors:
        for state in history.get(entity, ()):
            collect(entity, state, recorder_end)
    for at, snapshot in local_snapshots:
        for entity in room_sensors & snapshot.keys():
            collect(entity, snapshot[entity], min(at, now))

    learned_offsets = {
        entity: median(samples.values())
        for entity, samples in offset_samples.items()
        if len(samples) >= 6
    }
    anchors = {}
    room_offsets = {entity: [] for entity in room_sensors}
    for index, snapshot in enumerate(temperature_states[first:]):
        _, fused, _, anchors = zone_temperatures(
            snapshot,
            settings,
            fit_start + index * sample,
            learned=learned_offsets,
            anchors=anchors,
        )
        if index % substeps == 0:
            for room in (room for zone_rooms in fused for room in zone_rooms):
                room_offsets[room["sensor"]].append(room["offset"])
    fitted = fit(
        temps,
        outdoor,
        aggregate(heat),
        solar,
        [zone["kind"] for zone in zones],
        minutes,
        action_heat=aggregate(action_heat),
        demand_observations=(
            [
                demands
                if mode != "unknown" and not vented[index // substeps]
                else [np.nan] * len(zones)
                for index, (_, _, demands, mode, _, _) in enumerate(rows[:-1])
            ],
            [mode in ("idle", "space") for _, _, _, mode, _, _ in rows[:-1]],
            substeps,
        ),
        room_observations=[
            {
                room["sensor"]: (
                    sorted(room_events[room["sensor"]].items()),
                    room_offsets[room["sensor"]],
                )
                for room in zone["rooms"]
            }
            for zone in zones
        ],
    )
    storage_bounds = [[0.0, thermal_limit] for _ in zones]
    per_sample_retention = [
        model.retention ** (1 / substeps) for model in fitted.models
    ]
    for heat_sample in heat[:-1]:
        storage_bounds = [
            propagate_storage(bounds, retention, power, thermal_limit)
            for bounds, retention, power in zip(
                storage_bounds, per_sample_retention, heat_sample
            )
        ]
    ready = bool(fitted.ready and all(delivery_learned))
    result = {
        "models": [asdict(model) for model in fitted.models],
        "storage": [sum(bounds) / 2 for bounds in storage_bounds],
        "storage_kw_bounds": storage_bounds,
        "heat_allocation_kw": shares,
        "call_delivery_kw": delivery,
        "call_delivery_samples": [len(power) for power in solo_call_power],
        "call_delivery_learned": delivery_learned,
        "observed_weather_curve": observed_weather_curve(curve_samples),
        "metrics": fitted.metrics,
        "ready": ready,
        "control_ready": ready
        and all(
            zone.get("control", {}).get("actuator") == "heatmiser_hold"
            for zone in zones
        ),
        "control_reason": (
            "The thermal model passes validation. Switch to Automatic to use configured actuators."
            if ready
            else "Waiting for a thermal model that passes validation."
        ),
        "trained_at": now.isoformat(),
        "attribution": [
            "solo-zone history" if len(power) >= 6 else "configured capacity"
            for power in single_zone_power
        ],
        "samples": len(temps),
        "history_start": fit_start.isoformat(),
        "room_offsets": learned_offsets,
    }
    if tank.get("enabled"):
        result["dhw"] = learn_cylinder(
            tank_rows,
            tank,
            settings.get("timezone", "Europe/London"),
            settings.get("plant_kw", 5),
        )
    if ventilation.get("contacts"):
        result["opening_filter"] = {
            "contacts": len(ventilation["contacts"]),
            "excluded_intervals": sum(vented),
            "step_minutes": minutes,
        }
    return result


def comfort_grid(zones, rooms, times, settings, states):
    lower, upper, absolute, weights = [], [], [], []
    timezone = settings.get("timezone", "Europe/London")
    for at in times:
        interval = [[], [], [], []]
        for i, zone in enumerate(zones):
            candidates = []
            for room, desc in zip(zone["rooms"], rooms[i]):
                occupancy = states.get(room.get("occupancy"), {}).get("state")
                occupied = {
                    "on": True,
                    "off": False,
                    "home": True,
                    "not_home": False,
                }.get(occupancy)
                limits = room_limits(room, at, timezone, occupied)
                candidates.append(
                    [
                        *(limit - (desc["offset"] or 0.0) for limit in limits),
                        room.get("priority", 1.0),
                    ]
                )
            interval[0].append(max(row[0] for row in candidates))
            interval[1].append(min(row[1] for row in candidates))
            interval[2].append(max(row[2] for row in candidates))
            interval[3].append(max(row[3] for row in candidates))
        for grid, values in zip((lower, upper, absolute, weights), interval):
            grid.append(values)
    return lower, upper, absolute, weights


def annotate_dhw(solution, starts, ends, timezone):
    tank = solution["dhw"]
    if tank.get("status") != "planned":
        return
    temperatures = tank.get("predicted_temperature")
    if not temperatures:
        tank.update(
            status="plan_unavailable",
            reason="The joint room and cylinder solve did not return a plan.",
        )
        return
    active = tank.get("active", [])
    tz = ZoneInfo(timezone)
    tank["next_run"] = None
    if any(active):
        first = active.index(True)
        stop = next(
            (index for index in range(first + 1, len(active)) if not active[index]),
            len(active),
        )
        tank["next_run"] = {
            "start": starts[first].isoformat(),
            "stop": ends[stop - 1].isoformat(),
            "temperature": temperatures[stop - 1],
        }
        tank["reason"] = (
            f"Suggested cylinder heating {starts[first].astimezone(tz):%a %H:%M %Z} to "
            f"{ends[stop - 1].astimezone(tz):%a %H:%M %Z}."
        )
    else:
        tank["reason"] = (
            "No discretionary cylinder heating is scheduled in this horizon."
        )
    if tank.get("coasting_through_peak"):
        tank["reason"] += (
            " The cylinder is forecast to stay above its reserve through the current peak tariff."
        )
    if tank.get("reserve_degree_hours", 0) > 0.01:
        tank["reason"] += (
            f" Predicted cylinder reserve shortfall {tank['reserve_degree_hours']:.1f} °C·h."
        )
    if tank.get("unmet_draw_kwh", 0) > 0.01:
        tank["reason"] += (
            f" Modelled unmet hot-water draw {tank['unmet_draw_kwh']:.1f} kWh."
        )


def make_plan(client, states, settings, trained, observed, now, *, flow_owner=None):
    began = monotonic()
    zones = settings["zones"]
    config = settings["inputs"]
    live = fresh_states(states, settings, now)
    temperatures, room_readings, thermostats, _ = zone_temperatures(
        states,
        settings,
        now,
        learned=trained.get("room_offsets"),
        anchors=observed.get("temperature_anchors"),
    )
    rooms = [
        [
            {key: value for key, value in reading.items() if key != "pair"}
            for reading in zone_rooms
        ]
        for zone_rooms in room_readings
    ]
    weather = states.get(config.get("weather"), {})
    outdoor_now = sensor_temperature(live.get(config.get("outdoor")))
    if outdoor_now is None and config.get("weather") in live:
        attributes = weather.get("attributes", {})
        outdoor_now = sensor_temperature(
            {
                "state": attributes.get("temperature"),
                "attributes": {
                    "unit_of_measurement": attributes.get("temperature_unit")
                },
            }
        )
    result = {
        "generated_at": now.isoformat(),
        "mode": settings.get("mode", "shadow"),
        "zones": [zone["name"] for zone in zones],
        "current": temperatures,
        "thermostats": thermostats,
        "rooms": rooms,
        "energy": energy(live, config),
        "model": trained,
        "storage_kw_bounds": observed.get(
            "storage_kw_bounds", trained.get("storage_kw_bounds")
        ),
    }
    tank = settings.get("dhw", {})
    if tank.get("enabled"):
        result["dhw"] = read_cylinder(live, states, tank, result["energy"]["mode"])
    if None in temperatures or outdoor_now is None:
        return result | {
            "status": "data_unavailable",
            "explanation": "A zone has no usable temperature readings, or outdoor temperature is unavailable.",
        }
    rows = []
    if config.get("weather"):
        try:
            rows = client.forecast(config["weather"])
        except (OSError, RuntimeError, ValueError):
            pass
    step = settings.get("step_minutes", 30)
    interval = timedelta(minutes=step)
    starts = [
        now + index * interval
        for index in range(ceil(settings.get("horizon_hours", 24) * 60 / step))
    ]
    ends = [start + interval for start in starts]
    outdoor, solar, weather_source = forecast_grid(
        rows,
        starts,
        outdoor_now,
        weather.get("attributes", {}).get("temperature_unit", "°C"),
    )
    prices, tariff_source = tariffs(
        states,
        config | {"timezone": settings.get("timezone", "Europe/London")},
        starts,
        step,
    )
    fallback_cop = config.get("default_cop", 2.5)
    base_outdoor = config.get("cop_reference_outdoor", 7)
    slope = config.get("cop_outdoor_slope", 0.06)
    cop = [
        min(6.0, max(1.0, fallback_cop + slope * (value - base_outdoor)))
        for value in outdoor
    ]
    lower, upper, absolute, weights = comfort_grid(zones, rooms, ends, settings, live)
    result |= {
        "rooms": rooms,
        "times": [at.isoformat() for at in ends],
        "time_start": [at.isoformat() for at in starts],
        "outdoor": outdoor,
        "prices": prices,
        "cop_prediction": cop,
        "weather_source": weather_source,
        "tariff_source": tariff_source,
        "comfort_min": lower,
        "comfort_max": upper,
    }
    if any(value is None or not isfinite(value) for value in prices):
        return result | {
            "status": "tariff_unavailable",
            "explanation": "There is no price for part of the horizon. Supply a complete forecast or a verified recurring tariff.",
        }
    if not trained:
        return result | {
            "status": "learning",
            "explanation": "Waiting for a training history or a cold-start fit.",
        }
    windows = tariff_windows(
        starts[0],
        ends[-1],
        config.get("tariff_schedule", []),
        settings.get("timezone", "Europe/London"),
    )
    result["tariff_windows"] = [
        {"start": start.isoformat(), "end": end.isoformat(), "band": band}
        for start, end, band in windows
    ]
    peak_windows = [(start, end) for start, end, band in windows if band == "peak"]
    peak_minutes = [
        [
            max(0.0, (min(end, slot_end) - max(start, slot_start)).total_seconds() / 60)
            for slot_start, slot_end in zip(starts, ends)
        ]
        for start, end in peak_windows
    ]
    tank_model, tank_summary = prepare_cylinder(
        result.get("dhw"),
        tank,
        trained.get("dhw"),
        starts,
        outdoor,
        step,
        settings.get("timezone", "Europe/London"),
        settings.get("plant_kw", 5),
        result["mode"],
        peak_windows=peak_windows,
        prices=prices,
    )
    reserved = None
    if tank_model is None:
        mode = result["energy"]["mode"]
        cylinder = result.get(
            "dhw", {"active": mode == "dhw", "hygiene_active": mode == "hygiene"}
        )
        if tank.get("enabled") or cylinder["active"] or cylinder["hygiene_active"]:
            reserved = reserve_observed_cycle(
                cylinder,
                tank,
                starts,
                step,
                settings.get("timezone", "Europe/London"),
            )
            if any(reserved):
                result["plant_reserved"] = reserved
    models = [ZoneModel(**item) for item in trained["models"]]
    recent_storage = observed.get("storage", trained["storage"])
    initial_on = [bool(demand(states, zone)) for zone in zones]
    changes = observed.get("demand_since", {})
    elapsed = [
        max(
            0.0,
            (now - (parsed_time(changes.get(zone["name"])) or now)).total_seconds()
            / 60,
        )
        for zone in zones
    ]
    zone_kw = [zone.get("kw", 3) for zone in zones]
    binary_calls = result["mode"] == "automatic" or all(
        (zone.get("control") or {}).get("actuator") == "heatmiser_hold"
        for zone in zones
    )
    if binary_calls:
        zone_kw = [
            min(limit, measured)
            for limit, measured in zip(
                zone_kw, trained.get("call_delivery_kw", zone_kw)
            )
        ]
    flow_config = settings.get("flow", {})
    flow, flow_summary = None, None
    fixed_flow_live = (
        result["mode"] == "automatic"
        and flow_config.get("live")
        and str(states.get(flow_config.get("mode_entity"), {}).get("state", "")).lower()
        == "heat flow temperature"
    )
    if flow_config.get("enabled") and (
        result["mode"] in ("shadow", "assisted") or fixed_flow_live
    ):
        flow, flow_summary = flow_scenarios(
            flow_config,
            live
            | {
                key: states[key]
                for key in (
                    flow_config.get("reference_entity"),
                    flow_config.get("mode_entity"),
                )
                if key in states
                and (key == flow_config.get("mode_entity") or fixed_flow_live)
            },
            temperatures,
            outdoor,
            cop,
            zone_kw,
            result["energy"]["flow_temp"]
            if result["energy"]["mode"] == "space" and not fixed_flow_live
            else None,
            learned_curve=trained.get("observed_weather_curve", ()),
            kinds=[zone["kind"] for zone in zones],
            step_minutes=step,
            fixed_reference=(
                flow_owner["original"]
                if fixed_flow_live
                and flow_owner
                and flow_owner["entity"] == flow_config["reference_entity"]
                else None
            ),
        )
    plan_args = (
        models,
        temperatures,
        recent_storage,
        outdoor,
        solar,
        prices,
        cop,
        lower,
        upper,
        absolute,
        zone_kw,
        settings.get("plant_kw", 5),
        step,
        [zone.get("min_on", 30) for zone in zones],
        [zone.get("min_off", 30) for zone in zones],
        initial_on,
        elapsed,
    )
    plan_options = {
        "weights": weights,
        "allow_floor_relaxation": True,
        "reserved_slots": reserved,
        "space_peak_fraction": [sum(minutes) / step for minutes in zip(*peak_minutes)]
        if peak_minutes
        else None,
        "dhw": tank_model,
        "on_off": binary_calls,
    }
    budget = settings.get("solver_seconds", 5)
    flow_budget = budget * 0.6 if flow is not None else budget
    solution = plan(*plan_args, **plan_options, flow=flow, time_limit=flow_budget)
    if flow is not None:
        reference_plan = plan(
            *plan_args,
            **plan_options,
            flow=reference_scenario(flow),
            time_limit=budget - flow_budget,
        )
        valid = ("optimal", "feasible_limit")
        reference_avoids_peak = (
            solution.get("peak_space_needed")
            and reference_plan["status"] in valid
            and not reference_plan.get("peak_space_needed")
            and all(
                reference_plan.get("dhw", {}).get(metric, 0)
                <= solution.get("dhw", {}).get(metric, 0) + 1e-6
                for metric in ("reserve_degree_hours", "unmet_draw_kwh")
            )
        )
        if reference_avoids_peak or (
            solution["status"] not in valid
            and (
                reference_plan["status"] in valid
                or (
                    not solution.get("temperature")
                    and reference_plan.get("temperature")
                )
            )
        ):
            diagnosis = solution["status"]
            if diagnosis == "absolute_minimum_unreachable":
                flow_summary["diagnostic_c"] = solution.get("flow", {}).get("planned_c")
                flow_summary["diagnostic_floor_degree_hours"] = solution[
                    "absolute_degree_hours"
                ]
            solution = reference_plan
            flow_summary.update(
                status="reference_plan",
                used_reference_schedule=True,
                reason=(
                    "The reference-flow plan avoids peak space heating."
                    if reference_avoids_peak
                    else f"Shared-flow solve returned {diagnosis.replace('_', ' ')}. Showing the reference-flow plan."
                ),
            )
        elif reference_plan["status"] in valid:
            comparison = {
                "cost": reference_plan["cost"],
                "comfort_degree_hours": reference_plan["comfort_degree_hours"],
            }
            water = solution.get("dhw", {})
            water_ref = reference_plan.get("dhw", {})
            same_water_service = all(
                abs(water.get(key, 0) - water_ref.get(key, 0)) <= 0.01
                for key in ("reserve_degree_hours", "unmet_draw_kwh")
            )
            if water and water_ref:
                same_water_service &= (
                    abs(
                        water["predicted_temperature"][-1]
                        - water_ref["predicted_temperature"][-1]
                    )
                    <= 0.25
                )
            if (
                trained["ready"]
                and solution["status"] == reference_plan["status"] == "optimal"
                and abs(
                    solution["comfort_degree_hours"]
                    - reference_plan["comfort_degree_hours"]
                )
                <= 0.01
                and same_water_service
            ):
                comparison["cost_difference"] = (
                    reference_plan["cost"] - solution["cost"]
                )
            flow_summary["comparison"] = comparison
    if flow_summary is not None:
        solution["flow"] = flow_summary | solution.get("flow", {})
        if flow is not None and "planned_c" not in solution["flow"]:
            solution["flow"].update(
                status="unavailable",
                reason="The joint solve did not return a shared-flow schedule.",
            )
        elif (
            flow is not None
            and flow_summary["status"] != "reference_plan"
            and solution["status"] in ("optimal", "feasible_limit")
        ):
            next_flow = next(
                (
                    (starts[i], target)
                    for i, target in enumerate(solution["flow"]["planned_c"])
                    if target is not None
                ),
                None,
            )
            if next_flow:
                at, target = next_flow
                solution["flow"]["next"] = {"at": at.isoformat(), "target_c": target}
        elif flow is not None and solution["status"] == "absolute_minimum_unreachable":
            solution["flow"].update(
                status="diagnostic",
                reason=(
                    flow_summary["reason"]
                    if flow_summary.get("used_reference_schedule")
                    else "The indoor temperature floor could not be met. Flow targets are diagnostic only."
                ),
            )
    if tank.get("enabled"):
        solution["dhw"] = tank_summary | solution.get("dhw", {})
        annotate_dhw(solution, starts, ends, settings.get("timezone", "Europe/London"))
    if solution.get("temperature"):
        tz = ZoneInfo(settings.get("timezone", "Europe/London"))
        peak_periods = []
        for (start, end), minutes in zip(peak_windows, peak_minutes):
            peak_periods.append(
                {
                    "start": start.isoformat(),
                    "end": end.isoformat(),
                    "zone_minutes": [
                        sum(
                            duration
                            for duration, heat in zip(minutes, solution["heat"])
                            if heat[index] > 0.01
                        )
                        for index in range(len(zones))
                    ],
                    "dhw_minutes": sum(
                        duration
                        for duration, active in zip(
                            minutes, solution.get("dhw", {}).get("heat", [])
                        )
                        if active > 0.01
                    ),
                }
            )
        if peak_periods:
            solution["peak_periods"] = peak_periods
            if any(
                minutes > 0
                for period in peak_periods
                for minutes in period["zone_minutes"]
            ):
                if solution["status"] == "absolute_minimum_unreachable":
                    peak_note = "The diagnostic tests peak heating because the forecast cannot hold the room minimums."
                elif solution.get("peak_for_tank"):
                    peak_note = "Peak space heating lets the shared heat pump preserve the cylinder reserve."
                elif solution.get("peak_space_needed"):
                    peak_note = "Peak space heating is needed to hold the absolute room minimums."
                else:
                    peak_note = (
                        "An existing minimum heating run overlaps the peak tariff."
                    )
            else:
                peak_note = "Space heating is paused during the peak tariff."
            solution["explanation"] = peak_note + " " + solution["explanation"]
        if solution["status"] == "absolute_minimum_unreachable":
            solution["floor_shortfall_by_zone"] = []
            for index, zone in enumerate(zones):
                temperatures = [row[index] for row in solution["temperature"]]
                floors = [row[index] for row in absolute]
                gaps = [
                    max(0.0, floor - value)
                    for floor, value in zip(floors, temperatures)
                ]
                degree_hours = sum(gaps) * step / 60
                if degree_hours > 0.005:
                    worst = max(range(len(gaps)), key=gaps.__getitem__)
                    solution["floor_shortfall_by_zone"].append(
                        {
                            "zone": zone["name"],
                            "degree_hours": degree_hours,
                            "worst_at": ends[worst].isoformat(),
                            "predicted_c": temperatures[worst],
                            "minimum_c": floors[worst],
                        }
                    )
        next_starts = []
        for index, zone in enumerate(
            zones if solution["status"] in ("optimal", "feasible_limit") else ()
        ):
            active = [i for i, row in enumerate(solution["heat"]) if row[index] > 0.01]
            if active:
                first = active[0]
                stop = next(
                    (n for n in range(first + 1, len(starts)) if n not in active),
                    len(starts),
                )
                next_starts.append(
                    {
                        "zone": zone["name"],
                        "start": starts[first].isoformat(),
                        "stop": ends[stop - 1].isoformat(),
                        "temperature": solution["temperature"][stop - 1][index],
                    }
                )
        solution["next_actions"] = next_starts
        statements = [
            f"{action['zone']} calls for heat at "
            f"{timestamp(action['start']).astimezone(tz):%a %H:%M %Z}, "
            f"with a predicted zone temperature of {action['temperature']:.1f}°C by "
            f"{timestamp(action['stop']).astimezone(tz):%a %H:%M %Z}."
            for action in next_starts
        ]
        if statements:
            solution["explanation"] = " ".join(statements + [solution["explanation"]])
        elif solution["status"] in ("optimal", "feasible_limit"):
            solution["explanation"] = (
                "No heating is scheduled in this horizon. " + solution["explanation"]
            )
        if "space_electrical_kwh" in solution:
            solution["electrical_kwh"] = solution["space_electrical_kwh"]
        else:
            solution["electrical_kwh"] = sum(
                sum(slot) / coeff * step / 60
                for slot, coeff in zip(solution["heat"], cop)
            )
        if tank_model and solution["dhw"].get("heat"):
            solution["space_electrical_kwh"] = solution["electrical_kwh"]
            solution["dhw"]["electrical_kwh"] = sum(
                max(0.0, slot) / coeff * step / 60
                for slot, coeff in zip(solution["dhw"]["heat"], tank_model["cop"])
            )
            solution["electrical_kwh"] += solution["dhw"]["electrical_kwh"]
    if not trained["ready"]:
        explanation = solution.get("explanation") or ""
        unfitted = [
            zone["name"]
            for zone, metrics in zip(zones, trained.get("metrics", {}).get("zones", []))
            if metrics.get("samples") == 0
        ]
        confidence = (
            f"Provisional forecast. Default thermal response for {', '.join(unfitted)}."
            if unfitted
            else "Low-confidence model."
        )
        solution["explanation"] = f"{confidence} {explanation}"
    if any(
        room["source"] == "unavailable" for zone_rooms in rooms for room in zone_rooms
    ):
        solution["explanation"] += (
            " The zone estimate is used for comfort planning where a room has no reliable reading."
        )
    return result | solution | {"seconds": round(monotonic() - began, 3)}


def update_observation(states, settings, trained, previous, now):
    config = settings["inputs"]
    live = fresh_states(states, settings, now)
    readings = energy(live, config)
    tank = settings.get("dhw", {})
    if tank.get("enabled") and binary(live, tank.get("hygiene_entity")) is True:
        readings["mode"] = "hygiene"
    prices, _ = tariffs(
        states,
        config | {"timezone": settings.get("timezone", "Europe/London")},
        [now],
        1,
    )
    readings["price"] = prices[0]
    readings["thermal_energy_price"] = (
        prices[0] / readings["cop"]
        if prices[0] is not None and readings["cop"]
        else None
    )
    local = now.astimezone(ZoneInfo(settings.get("timezone", "Europe/London")))
    minute = local.hour * 60 + local.minute
    for band in config.get("tariff_schedule", []):
        lower, upper = clock(band["start"]), clock(band["end"])
        active = (
            lower <= minute < upper
            if lower < upper
            else minute >= lower or minute < upper
        )
        if active:
            readings["band"] = band.get("band", "other")
            break
    demands = {zone["name"]: demand(live, zone) for zone in settings["zones"]}
    last_seen = parsed_time(previous.get("observed_at"))
    elapsed = (now - last_seen).total_seconds() / 60 if last_seen else 0
    since = {
        name: previous.get("demand_since", {}).get(name, now.isoformat())
        if value is not None and value == previous.get("demands", {}).get(name)
        else now.isoformat()
        for name, value in demands.items()
    }
    result = {
        "demands": demands,
        "demand_since": since,
        "observed_at": now.isoformat(),
        "energy": readings,
        "storage": [] if not trained else trained["storage"],
    }
    _, room_readings, _, result["temperature_anchors"] = zone_temperatures(
        states,
        settings,
        now,
        anchors=previous.get("temperature_anchors"),
    )
    result["room_measurements"] = {
        room["sensor"]: room["measured"]
        for zone_rooms in room_readings
        for room in zone_rooms
    }
    if tank.get("enabled"):
        cylinder = read_cylinder(live, states, tank, readings["mode"])
        result["dhw"] = {
            "observed_current": cylinder["current"],
            "observed_hygiene": cylinder["hygiene_active"],
            "existing_schedule_prohibits": cylinder["existing_schedule_prohibits"],
            "deferral_active": cylinder["deferral_active"],
        }
    if trained:
        zones = settings["zones"]
        limit_kw = 1.5 * settings.get("plant_kw", 5)
        step = settings.get("step_minutes", 30)
        shares = trained.get(
            "heat_allocation_kw", [zone.get("kw", 3) for zone in zones]
        )
        prior = previous.get("storage_kw_bounds", trained.get("storage_kw_bounds"))
        if prior is None:
            prior = [[0.0, limit_kw] for _ in zones]
        if (
            last_seen is None
            and (fit_time := parsed_time(trained.get("trained_at"))) is not None
        ):
            elapsed = (now - fit_time).total_seconds() / 60
        measured_input = None
        if last_seen is not None and 0 < elapsed <= 2 * min(
            settings.get("measure_minutes", 5), 5
        ):
            power = previous.get("energy", {})
            measured_input = zone_heat_input(
                power.get("mode"),
                power.get("thermal_kw"),
                [previous.get("demands", {}).get(zone["name"]) for zone in zones],
                shares,
                limit_kw,
            )
        if elapsed > 0:
            prior = [
                propagate_storage(
                    bounds, item["retention"] ** (elapsed / step), heat, limit_kw
                )
                for item, bounds, heat in zip(
                    trained["models"], prior, measured_input or [None] * len(zones)
                )
            ]
        result["storage_kw_bounds"] = prior
        result["storage"] = [sum(bounds) / 2 for bounds in prior]
    return result
