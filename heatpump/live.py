"""Execute the current MPC interval against observed Home Assistant actuators."""

from datetime import timedelta
from math import ceil, floor

from .control import (
    _configured_zone,
    _fresh,
    _number,
    _result_event,
    thermostat_blocker,
)
from .coordinator import demand, parsed_time
from .dhw import binary, in_protected_window, restart_drop_temperature
from .dhw_control import (
    LEASE_SECONDS,
    apply_deferral,
    deferral_protection,
    recover_deferral,
)
from .flow import MINIMUM_HEADROOM
from .settings import room_limits, sensor_temperature
from .temperatures import zone_temperatures

FIXED_FLOW = "heat flow temperature"
IDLE = {"off", "idle", "standby"}
SPACE = {"heating", "space", "space heating"}
WATER = {"hot water", "domestic hot water", "dhw"}
RECOVERY_DELAY = timedelta(minutes=5)
REQUEST_TIMEOUT = timedelta(minutes=12)
SERVICE_ERRORS = (OSError, RuntimeError, ValueError)


def _state(states, entity):
    return str(states.get(entity, {}).get("state", "")).strip().lower()


def _celsius(attributes, default=None):
    return str(
        attributes.get("temperature_unit")
        or attributes.get("unit_of_measurement")
        or default
    ).lower() in {"°c", "c", "celsius"}


def _grid(attrs, minimum, maximum):
    start = _number(attrs.get("min_temp"))
    end = _number(attrs.get("max_temp"))
    step = _number(attrs.get("target_temp_step", attrs.get("target_step")))
    if None in (start, end, step) or step <= 0 or start >= end:
        return None
    minimum, maximum = max(start, minimum), min(end, maximum)
    if minimum > maximum:
        return None
    return start, step, minimum, maximum


def _snap(grid, value, rounding):
    start, step, lower, upper = grid
    target = round(start + rounding((value - start) / step) * step, 6)
    return target if lower - 1e-6 <= target <= upper + 1e-6 else None


def _hold_matches(attrs, record, now):
    expected = record["expected"]
    remaining = attrs.get("hold_time")
    expires = parsed_time(record.get("expires"))
    if attrs.get("hold_on") is not True or expires is None:
        return False
    try:
        hours, minutes = map(int, remaining.split(":")[:2])
    except (AttributeError, TypeError, ValueError):
        return False
    readback = _number(attrs.get("hold_temp"))
    actual = hours * 60 + minutes
    planned = (expires - now).total_seconds() / 60
    # The hub reports whole minutes and can lag one poll.
    return readback == expected and abs(actual - planned) <= 5


def _pause(journal, entity, now, save, reason):
    journal.setdefault("manual_until", {})[entity] = (
        now + timedelta(hours=2)
    ).isoformat()
    _result_event(
        journal, entity, "manual_override_preserved", now, save, reason=reason
    )


def _paused(journal, entity, now):
    until = parsed_time(journal.get("manual_until", {}).get(entity))
    return bool(until and until > now)


def _attempt(journal, entity, tag, now, save, callback, **details):
    _result_event(journal, entity, tag + "_requested", now, save, **details)
    try:
        callback()
    except SERVICE_ERRORS:
        _result_event(journal, entity, tag + "_failed", now, save, **details)
        return False
    _result_event(journal, entity, tag + "_returned", now, save, **details)
    return True


def _live_states(states, settings, now):
    stale = min(settings.get("stale_minutes", 180), 60)
    live = {
        entity: state
        for entity, state in states.items()
        if _fresh(states, entity, now, stale) is not None
    }
    inputs = settings["inputs"]
    tank, flow = settings.get("dhw", {}), settings.get("flow", {})
    # The FTC publishes discrete flags and user settings on change. An old
    # unchanged flag is usable while a separate FTC measurement proves liveness.
    if any(
        sensor_temperature(_fresh(states, entity, now, min(20, stale))) is not None
        for entity in (
            inputs.get("feed"),
            inputs.get("return"),
            inputs.get("outdoor"),
            tank.get("temperature_entity"),
        )
    ):
        for entity in (
            inputs.get("mode"),
            inputs.get("defrost"),
            inputs.get("compressor"),
            tank.get("hygiene_entity"),
            tank.get("prohibit_entity"),
            tank.get("request_entity"),
            (tank.get("deferral") or {}).get("active_entity"),
            tank.get("setpoint_entity"),
            tank.get("restart_drop_entity"),
            flow.get("mode_entity"),
            flow.get("reference_entity"),
        ):
            if entity in states:
                live[entity] = states[entity]
    return live


def _plant(settings, live, now):
    inputs = settings["inputs"]
    mode = _state(live, inputs.get("mode"))
    if binary(live, inputs.get("defrost")) is not False:
        return mode, "Defrost is active or unavailable."
    if mode not in IDLE | SPACE | WATER:
        return mode, "The heat pump is in a protected or unknown operating mode."
    if inputs.get("compressor") and binary(live, inputs["compressor"]) is None:
        return mode, "Compressor state is unavailable."
    tank = settings.get("dhw", {})
    if (
        tank.get("hygiene_entity") and binary(live, tank["hygiene_entity"]) is not False
    ) or in_protected_window(now, settings.get("timezone", "Europe/London"), tank):
        return mode, "The cylinder hygiene programme is active or protected."
    return mode, None


def _zone_blocker(settings, live, zone, state, now, owned):
    if not state or state.get("attributes", {}).get("offline") is True:
        return "thermostat is unavailable"
    if owned and state["attributes"].get("hold_on") is True:
        attrs = state["attributes"] | {"hold_on": False}
        if attrs.get("preset_mode") == "boost":
            attrs["preset_mode"] = "home"
        state = state | {"attributes": attrs}
    return thermostat_blocker(settings, live, zone, state, now)


def _observe_hold(journal, entity, attrs, now, save):
    holds = journal.get("holds", {})
    record = holds.get(entity)
    if not record or attrs.get("hold_on") not in (True, False):
        return record
    if _hold_matches(attrs, record, now):
        if not record.get("observed"):
            record["observed"] = True
            _result_event(journal, entity, "hold_observed", now, save)
        return record
    if previous := record.get("prior"):
        requested = parsed_time(record["requested"])
        if now - requested < RECOVERY_DELAY and _hold_matches(attrs, previous, now):
            return record
    if (
        attrs["hold_on"] is False
        and not record.get("observed")
        and not record.get("release")
    ):
        if now - parsed_time(record["requested"]) < RECOVERY_DELAY:
            return record
    del holds[entity]
    expiry = parsed_time(record["expires"])
    if attrs["hold_on"] is True or (
        record.get("observed")
        and not record.get("release")
        and expiry
        and now < expiry - timedelta(minutes=2)
    ):
        _pause(journal, entity, now, save, "the timed hold was changed")
    else:
        _result_event(journal, entity, "hold_released_observed", now, save)
        if not record.get("observed") and not record.get("release"):
            _pause(journal, entity, now, save, "the timed hold was not acknowledged")
    return None


def _release_holds(client, settings, live, journal, now, save, *, entities=None):
    pending = []
    zones = {zone.get("climate"): zone for zone in settings["zones"]}
    for entity in list(journal.get("holds", {}) if entities is None else entities):
        state = live.get(entity, {})
        attrs = state.get("attributes", {})
        record = _observe_hold(journal, entity, attrs, now, save)
        if not record:
            continue
        pending.append(entity)
        zone = zones.get(entity)
        if (
            not zone
            or not _hold_matches(attrs, record, now)
            or _zone_blocker(settings, live, zone, state, now, True)
        ):
            continue
        if (
            attempt := parsed_time(record.get("release"))
        ) and now - attempt < RECOVERY_DELAY:
            continue
        record["release"] = now.isoformat()
        _attempt(
            journal,
            entity,
            "hold_release",
            now,
            save,
            lambda: client.release_temperature(entity),
        )
    return pending


def _flow_observation(settings, live):
    conf = settings.get("flow", {})
    entity = conf.get("reference_entity")
    state = live.get(entity, {})
    attrs = state.get("attributes", {})
    return conf, entity, state, attrs, _number(attrs.get("temperature"))


def _observe_flow(journal, entity, current, now, save):
    record = journal.get("flow")
    if not record or record["entity"] != entity or current is None:
        return record
    if abs(current - record["expected"]) <= 1e-4:
        if record.get("restoring"):
            journal.pop("flow")
            _result_event(
                journal, entity, "flow_restored_observed", now, save, target=current
            )
            return None
        if not record.get("observed"):
            record["observed"] = True
            _result_event(journal, entity, "flow_observed", now, save, target=current)
        return record
    if abs(current - record["before_write"]) <= 1e-4 and not record.get("observed"):
        if now - parsed_time(record["requested"]) < RECOVERY_DELAY:
            return record
        if record.get("restoring"):
            # Keep the original target owned and retry recovery once the delay passes.
            record.update(expected=current, restoring=False, observed=True)
            save(journal)
            return record
        if abs(current - record["original"]) > 1e-4:
            record.update(expected=current, observed=True)
            save(journal)
            _pause(
                journal,
                entity,
                now,
                save,
                "the shared flow change was not acknowledged",
            )
            return record
    journal.pop("flow")
    _pause(
        journal,
        entity,
        now,
        save,
        "the shared flow target changed or did not acknowledge",
    )
    return None


def _write_flow(
    client, journal, entity, current, target, now, save, *, restoring=False
):
    original = journal.get("flow", {}).get("original", current)
    journal["flow"] = {
        "entity": entity,
        "original": original,
        "before_write": current,
        "expected": target,
        "requested": now.isoformat(),
        "restoring": restoring,
    }
    return _attempt(
        journal,
        entity,
        "flow_restore" if restoring else "flow",
        now,
        save,
        lambda: client.set_temperature(entity, target),
        target=target,
    )


def recover_live(client, settings, journal, now, save, *, states=None):
    if not any(journal.get(key) for key in ("holds", "flow", "dhw_deferral")):
        return {"mode": "fallback", "reason": "Conventional controls are available."}
    try:
        live = _live_states(
            client.states() if states is None else states, settings, now
        )
    except SERVICE_ERRORS:
        return {
            "mode": "recovery_pending",
            "reason": "Home Assistant is unavailable for recovery.",
        }
    mode, problem = _plant(settings, live, now)
    pending = []
    if not problem and mode not in WATER:
        pending = _release_holds(client, settings, live, journal, now, save)
    else:
        pending = list(journal.get("holds", {}))
        # Expired hardware holds can be acknowledged even during a protected cycle.
        pending = [
            entity
            for entity in pending
            if _observe_hold(
                journal, entity, live.get(entity, {}).get("attributes", {}), now, save
            )
        ]
    if not recover_deferral(client, settings, live, journal, now, save):
        pending.append("hot-water deferral")
    if journal.get("flow"):
        conf, entity, state, attrs, target = _flow_observation(settings, live)
        selected = _state(live, conf.get("mode_entity"))
        record = journal["flow"]
        if entity != record["entity"] or selected in ("", "unknown", "unavailable"):
            pending.append(record["entity"])
        elif selected != FIXED_FLOW:
            # Selection is under operator control; avoid writing flow in another mode.
            journal.pop("flow")
            _pause(journal, entity, now, save, "FTC fixed-flow mode was left")
        elif record := _observe_flow(journal, entity, target, now, save):
            pending.append(entity)
            original = record["original"]
            grid = _grid(attrs, conf["min_c"], conf["max_c"])
            if (
                not problem
                and mode not in WATER
                and state.get("state") == "heat"
                and target is not None
                and _celsius(attrs)
                and grid
                and _snap(grid, original, round) == original
                and record.get("observed")
                and not record.get("restoring")
            ):
                _write_flow(
                    client, journal, entity, target, original, now, save, restoring=True
                )
    return {
        "mode": "recovery_pending" if pending else "fallback",
        "reason": ("Awaiting conventional control readback for " + ", ".join(pending))
        if pending
        else "Conventional controls are available.",
    }


def _zone_intent(settings, zone, states, live, rooms, call, journal, now, save):
    cfg, entity, low, high, fallback = _configured_zone(zone)
    state = live.get(entity)
    attrs = (state or {}).get("attributes", {})
    record = _observe_hold(journal, entity, attrs, now, save)
    problem = _zone_blocker(settings, live, zone, state, now, bool(record))
    if problem or _paused(journal, entity, now):
        return None, problem or "manual override is active"
    current = _number(attrs.get("current_temperature"))
    regular = _number(attrs.get("temperature"))
    grid = _grid(attrs, low, high)
    actual = demand(live, zone)
    if (
        current is None
        or regular is None
        or actual is None
        or grid is None
        or attrs.get("hold_on") not in (True, False)
        or not _celsius(attrs, cfg.get("temperature_unit"))
    ):
        return None, "temperature, demand, timed-hold status or limits are unavailable"
    limits = [
        room_limits(
            room,
            now,
            settings.get("timezone", "Europe/London"),
            {"on": True, "home": True, "off": False, "not_home": False}.get(
                states.get(room.get("occupancy"), {}).get("state")
            ),
        )
        for room in zone["rooms"]
    ]
    readings = [room["current"] for room in rooms]
    if any(value is None for value in readings):
        return None, "a room has no usable temperature"
    if call and any(value >= limit[1] for value, limit in zip(readings, limits)):
        return None, "a room is at its comfort ceiling"
    if not call and any(
        value <= limit[2] + 0.5 for value, limit in zip(readings, limits)
    ):
        return None, "a room is near its absolute minimum"
    start, step, lo, hi = grid
    margin = max(0.5, cfg.get("boost_c", 0.5))
    selected = current + margin if call else current - margin
    if call:
        grid = start, step, lo, min(hi, min(limit[1] for limit in limits))
        target = _snap(grid, max(lo, selected) - 1e-8, ceil)
    else:
        grid = start, step, max(lo, fallback), hi
        target = _snap(grid, min(hi, selected) + 1e-8, floor)
    if record and not record.get("observed"):
        return None, "awaiting timed-hold readback"
    if record and actual == call and grid[2] <= record["expected"] <= grid[3]:
        # Leave a hold that is already producing the requested relay state
        # in place while the room drifts towards its target.
        return (entity, record["expected"], actual, record), None
    if actual == call and not record:
        # Let the conventional schedule do the work if it already gives this demand,
        # except where removing the current target would immediately reverse the call.
        same = regular >= current + margin if call else regular <= current - margin
        if same or target is None:
            return (entity, None, actual, record), None
    if target is None:
        return (
            None,
            "no setpoint within the zone's comfort and equipment limits can request this action",
        )
    return (entity, target, actual, record), None


def _apply_hold(client, journal, now, save, intent, minutes, *, latest_end=None):
    entity, target, actual, record = intent
    if target is None:
        return True
    if latest_end:
        minutes = min(minutes, floor((latest_end - now).total_seconds() / 60))
        if minutes < 1:
            return True
    if record and record["expected"] == target:
        expires = parsed_time(record["expires"])
        if (latest_end is None or expires <= latest_end) and (
            expires - now
        ).total_seconds() >= minutes * 60 - 60:
            return True
    expires = now + timedelta(minutes=minutes)
    journal.setdefault("holds", {})[entity] = {
        "expected": target,
        "expires": expires.isoformat(),
        "requested": now.isoformat(),
        **(
            {"prior": {key: record[key] for key in ("expected", "expires")}}
            if record
            else {}
        ),
    }
    return _attempt(
        journal,
        entity,
        "hold",
        now,
        save,
        lambda: client.hold_temperature(entity, target, minutes),
        target=target,
    )


def _apply_flow(client, settings, live, journal, now, save, plan, air, calls, mode):
    conf, entity, state, attrs, current = _flow_observation(settings, live)
    if not conf.get("enabled") or not conf.get("live"):
        return None
    selected = _state(live, conf.get("mode_entity"))
    if selected != FIXED_FLOW:
        return "Shared flow awaits FTC fixed-flow mode."
    record = _observe_flow(journal, entity, current, now, save)
    if _paused(journal, entity, now):
        return "Shared flow is under manual override."
    if record and not record.get("observed"):
        return "Awaiting shared flow readback."
    schedule = plan.get("schedule_c") or []
    if plan.get("status") not in {"estimated", "reference_plan"} or not schedule:
        return "Shared flow is using the FTC target."
    target = _number(schedule[0])
    grid = _grid(attrs, conf["min_c"], conf["max_c"])
    if (
        state.get("state") != "heat"
        or not _celsius(attrs)
        or not grid
        or current is None
        or target is None
        or not conf["min_c"] <= current <= conf["max_c"]
        or _snap(grid, target, round) != target
        or target - max(air) < MINIMUM_HEADROOM
    ):
        return "Shared flow target or equipment limits are unavailable."
    if abs(target - current) <= 1e-4:
        return None
    compressor = settings["inputs"].get("compressor")
    if (
        mode not in IDLE
        or any(calls)
        or any(demand(live, zone) is not False for zone in settings["zones"])
        or (compressor and binary(live, compressor) is not False)
    ):
        return "Shared flow is waiting for verified space-heating idle."
    elapsed = (
        (now - parsed_time(record["requested"])).total_seconds() / 60
        if record
        else settings.get("step_minutes", 30)
    )
    if (
        record
        and elapsed < conf["min_hold_minutes"]
        or abs(target - current)
        > conf["max_change_c_per_hour"]
        * min(elapsed, settings.get("step_minutes", 30))
        / 60
        + 1e-6
    ):
        return "Shared flow is waiting for its rate or hold limit."
    if not _write_flow(client, journal, entity, current, target, now, save):
        return "Shared flow service failed."
    return "Shared flow target requested."


def _dhw_request_problem(trigger, states, live, requested, now):
    if trigger.startswith("switch."):
        switch = binary(live, trigger)
        if switch is True:
            return "An external DHW request is active; waiting for its cycle to clear."
        if switch is False:
            return None
    else:
        # HA button state is the last press timestamp, or "unknown" before
        # its first press. An attribute update is not a button press.
        state = states.get(trigger, {}).get("state")
        pressed = parsed_time(state)
        if pressed:
            external = not requested or pressed > requested + timedelta(seconds=30)
            if external and timedelta(0) <= now - pressed < REQUEST_TIMEOUT:
                return "A recent DHW button press is awaiting FTC mode confirmation."
        if state == "unknown" or pressed:
            return None
    return "The regular DHW request state is unavailable; discretionary commands are paused."


def _dhw_cycle_available(water, trigger, live, requested, now):
    current = sensor_temperature(live.get(water.get("temperature_entity")))
    target_entity = water.get("setpoint_entity")
    target = sensor_temperature(live.get(target_entity))
    if trigger.startswith("switch."):
        drop = restart_drop_temperature(live.get(water.get("restart_drop_entity")))
        # Older Ecodan firmware briefly raises the actual FTC target. Do
        # not substitute a planning default for any of these live values.
        if (
            target is None
            or drop is None
            or target + drop + 1 > water["request_max_c"] + 1e-6
        ):
            return False
    elif not target_entity:
        target = water.get("target_c")
    return (
        current is not None
        and target is not None
        and current < target - 0.5
        and (not requested or now - requested >= timedelta(minutes=60))
    )


def execute(client, settings, status, observed, journal, now, save):
    """Dispatch one unexpired interval and report what equipment actually accepted."""
    start = parsed_time((status.get("time_start") or [None])[0])
    end = parsed_time((status.get("times") or [None])[0])
    calls = (status.get("demand") or [[]])[0]
    zones = settings["zones"]
    model = status.get("model") or {}
    reason = None
    if not model.get("ready"):
        reason = "Waiting for a thermal model that passes validation."
    elif (
        status.get("mode") != "automatic"
        or status.get("status") not in {"optimal", "feasible_limit"}
        or not start
        or not end
        or not start <= now < end
        or len(calls) != len(zones)
        or status.get("weather_source") == "observed outdoor fallback"
    ):
        reason = "The current interval has no usable, feasible plan."
    if reason:
        recovery = recover_live(client, settings, journal, now, save)
        return recovery | {"reason": reason + " " + recovery["reason"]}

    try:
        states = client.states()
    except SERVICE_ERRORS:
        return {
            "mode": "fallback",
            "reason": "Home Assistant is unavailable. Timed thermostat holds will expire.",
        }
    live = _live_states(states, settings, now)
    mode, problem = _plant(settings, live, now)
    if problem or mode in WATER:
        recover_deferral(client, settings, live, journal, now, save)
        if (
            mode in WATER
            and (request := journal.get("dhw_request"))
            and not request.get("observed")
        ):
            request["observed"] = True
            _result_event(journal, request["entity"], "dhw_cycle_observed", now, save)
        return {
            "mode": "waiting",
            "reason": problem
            or "The FTC is running hot water. Space-heating writes are paused.",
        }
    if sensor_temperature(live.get(settings["inputs"].get("outdoor"))) is None:
        return recover_live(client, settings, journal, now, save, states=states) | {
            "reason": "The outdoor sensor is unavailable. Returning to conventional heating."
        }

    water = settings.get("dhw", {})
    trigger = water.get("request_entity") if water.get("enabled") else None
    request = journal.get("dhw_request") or {}
    requested = parsed_time(request.get("at"))
    if trigger:
        if problem := _dhw_request_problem(trigger, states, live, requested, now):
            recover_deferral(client, settings, live, journal, now, save)
            return {"mode": "waiting", "reason": problem}
        if (
            requested
            and not request.get("observed")
            and now - requested < REQUEST_TIMEOUT
        ):
            recover_deferral(client, settings, live, journal, now, save)
            return {
                "mode": "waiting",
                "reason": "Waiting for the regular DHW request to clear or confirm.",
            }
        if requested and not request.get("observed") and not request.get("timed_out"):
            request["timed_out"] = True
            _result_event(journal, trigger, "dhw_unconfirmed", now, save)

    reserved = (status.get("plant_reserved") or [False])[0]
    tank = status.get("dhw") or {}
    heat = (status.get("heat") or [[]])[0]
    water_now = (
        trigger and isinstance(tank.get("active"), list) and any(tank["active"][:1])
    )
    if reserved or (tank.get("protected") or [False])[0]:
        recover_deferral(client, settings, live, journal, now, save)
        return {
            "mode": "waiting",
            "reason": "This interval is reserved for the existing cylinder programme.",
        }
    if water_now and any(value > 1e-4 for value in heat):
        recover_deferral(client, settings, live, journal, now, save)
        return {
            "mode": "fallback",
            "reason": "The interval contains conflicting plant requests.",
        }

    deferral_message = None
    if water_now:
        record = journal.get("dhw_deferral")
        if not _dhw_cycle_available(water, trigger, live, requested, now):
            recover_deferral(client, settings, live, journal, now, save)
            return {
                "mode": "waiting",
                "reason": "Regular DHW is above its trigger temperature, in cooldown, or missing safe setpoint telemetry.",
            }
        if record:
            expiry = parsed_time(record.get("expires"))
            seconds = min(
                LEASE_SECONDS,
                ceil((expiry - now).total_seconds()) if expiry else LEASE_SECONDS,
            )
            protection = deferral_protection(settings, states, live, now, seconds)
            if protection or record.get("releasing") or seconds <= 0:
                if not recover_deferral(client, settings, live, journal, now, save):
                    return {
                        "mode": "waiting",
                        "reason": protection
                        or "Waiting for the FTC to confirm release of the hot-water deferral.",
                    }
        if (
            not journal.get("dhw_deferral")
            and binary(live, water.get("prohibit_entity")) is not False
        ):
            return {
                "mode": "waiting",
                "reason": "The FTC hot-water permit is prohibited or unavailable.",
            }
    else:
        deferral_message = apply_deferral(
            client, settings, status, states, live, journal, now, end, save
        )
    air, rooms, _, _ = zone_temperatures(
        states,
        settings,
        now,
        learned=model.get("room_offsets"),
        anchors=observed.get("temperature_anchors"),
    )
    duration = max(1, ceil((end - now).total_seconds() / 60)) + 2
    intents = []
    errors = []
    for index, zone in enumerate(zones):
        desired = bool(calls[index]) and not water_now
        actual = demand(live, zone)
        since = parsed_time(observed.get("demand_since", {}).get(zone["name"]))
        if actual is not None and actual != desired:
            wait = zone.get("min_on" if actual else "min_off", 30)
            if (
                actual != observed.get("demands", {}).get(zone["name"])
                or since is None
                or now - since < timedelta(minutes=wait)
            ):
                errors.append(
                    zone["name"] + " awaits its minimum heating or idle time."
                )
                continue
        intent, reason = _zone_intent(
            settings, zone, states, live, rooms[index], desired, journal, now, save
        )
        if intent is None:
            errors.append(f"{zone['name']}: {reason}.")
            if reason in {
                "a room is at its comfort ceiling",
                "a room is near its absolute minimum",
                "a room has no usable temperature",
            }:
                _release_holds(
                    client,
                    settings,
                    live,
                    journal,
                    now,
                    save,
                    entities=[zone["climate"]],
                )
        else:
            intents.append((intent, desired, index))

    flow_message = None
    if water_now and errors:
        return {
            "mode": "waiting",
            "reason": "Hot water awaits safe space-heating release. "
            + " ".join(errors),
        }
    if not water_now and None not in air:
        flow_message = _apply_flow(
            client,
            settings,
            live,
            journal,
            now,
            save,
            status.get("flow", {}),
            air,
            calls,
            mode,
        )
        if flow_message == "Shared flow service failed.":
            return {"mode": "fallback", "reason": flow_message}

    next_peak_start, next_peak = next(
        (
            (peak, period)
            for period in status.get("peak_periods", [])
            if (peak := parsed_time(period.get("start"))) and peak > now
        ),
        (None, {}),
    )
    peak_zone_minutes = next_peak.get("zone_minutes", [0] * len(zones))
    for intent, desired, index in intents:
        if not _apply_hold(
            client,
            journal,
            now,
            save,
            intent,
            duration,
            latest_end=next_peak_start
            if desired and not peak_zone_minutes[index]
            else None,
        ):
            return {
                "mode": "fallback",
                "reason": f"{intent[0]} did not accept its timed hold.",
            }
    if water_now:
        # A service response is not relay or compressor confirmation. Use the
        # next live observation before transferring the plant to hot water.
        if (
            any(intent[2] for intent, _, _ in intents)
            or mode not in IDLE
            or binary(live, settings["inputs"].get("compressor")) is not False
            or any(
                intent[1] is not None
                and (
                    not intent[3]
                    or intent[3]["expected"] != intent[1]
                    or not intent[3].get("observed")
                )
                for intent, _, _ in intents
            )
        ):
            return {
                "mode": "waiting",
                "reason": "Waiting for all space-heating calls and the compressor to stop before requesting hot water.",
            }
        # Keep an owned permit until the room relays and compressor have both
        # confirmed idle. Cancel it now, then wait for its separate readback
        # before issuing the regular request on a later interval.
        if journal.get("dhw_deferral"):
            recover_deferral(client, settings, live, journal, now, save)
            return {
                "mode": "waiting",
                "reason": "Waiting for the FTC to confirm release of the hot-water deferral.",
            }
        journal["dhw_request"] = {"entity": trigger, "at": now.isoformat()}
        accepted = _attempt(
            journal,
            trigger,
            "dhw_request",
            now,
            save,
            lambda: client.request_hot_water(trigger),
        )
        return {
            "mode": "waiting" if accepted else "fallback",
            "reason": "Regular DHW requested. Waiting for the FTC to confirm the cycle."
            if accepted
            else "Home Assistant did not accept the regular DHW request.",
        }
    messages = [
        message for message in (deferral_message, flow_message) if message
    ] + errors
    return {
        "mode": "automatic" if not errors else "limited",
        "reason": " ".join(messages)
        or "Current space-heating calls are under automatic control.",
    }
