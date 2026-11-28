"""Opt-in, restart-safe thermostat setpoint dispatch.

The controller only changes the target of explicitly mapped climate entities.
It never changes HVAC modes or heat-pump controls. ``journal`` is a JSON-safe
mapping keyed by climate entity; persist it with the supplied ``save`` callback
before a command so a restart can detect ownership and manual target changes.
"""

from datetime import timedelta
from math import isfinite

from .coordinator import demand, parsed_time
from .dhw import binary, in_protected_window
from .providers import energy, tariffs
from .settings import sensor_temperature
from .temperatures import room_age_limit


def _result(mode, reason):
    return {"mode": mode, "reason": reason}


def _number(value):
    try:
        value = float(value)
        return value if isfinite(value) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _fresh(states, entity, now, stale_minutes):
    state = states.get(entity) if entity else None
    seen = parsed_time(
        (state or {}).get("last_reported")
        or (state or {}).get("last_updated")
        or (state or {}).get("last_changed")
    )
    if (
        not state
        or seen is None
        or not -timedelta(minutes=5) <= now - seen <= timedelta(minutes=stale_minutes)
    ):
        return None
    return state


def _on(value):
    return str(value).strip().lower() in ("on", "true", "1", "yes", "home", "heating")


def _safe_target(value, minimum, maximum, fallback):
    value = _number(value)
    return value is not None and minimum <= value <= maximum and value >= fallback


def _snap(value, step):
    return round(round(value / step) * step, 4) if step > 0 else value


def _configured_zone(settings, zone):
    control = zone.get("control") or {}
    # Control configuration belongs to each zone and carries an explicit entity
    # mapping so a name mismatch can never select another thermostat.
    if control.get("climate") != zone.get("climate"):
        raise ValueError(
            f"{zone.get('name')}: control climate must explicitly match the zone climate"
        )
    climate = control.get("climate", "")
    if not climate.startswith("climate."):
        raise ValueError(f"{zone.get('name')}: mapped entity must be climate.*")
    minimum = _number(control.get("min_setpoint"))
    maximum = _number(control.get("max_setpoint"))
    fallback = _number(control.get("fallback_setpoint"))
    if (
        minimum is None
        or maximum is None
        or fallback is None
        or not minimum < fallback <= maximum
        or minimum < 16
        or maximum > 24
        or maximum - minimum > 6
    ):
        raise ValueError(
            f"{zone.get('name')}: setpoint limits must be safe conventional Celsius values"
        )
    return control, climate, minimum, maximum, fallback


def _control_flag(observed, zone, key, control, states, now, stale_minutes):
    value = observed.get(key)
    if isinstance(value, dict):
        value = value.get(zone["name"])
    if value is not None and _on(value):
        return True
    entity = control.get(f"{key}_entity")
    if entity:
        state = _fresh(states, entity, now, stale_minutes)
        return state is None or _on(state.get("state"))
    return False


def _commit(journal, updated, save):
    """Mutate the caller's restart-state object, then persist that same object."""
    journal.clear()
    journal.update(updated)
    save(journal)


def _operating_mode(states, inputs, now, stale):
    mode = _fresh(states, inputs.get("mode"), now, stale)
    defrost = _fresh(states, inputs.get("defrost"), now, stale)
    raw_mode = str((mode or {}).get("state", "")).strip().lower()
    raw_defrost = str((defrost or {}).get("state", "")).strip().lower()
    if raw_mode in {"", "unknown", "unavailable", "none"}:
        return "unknown"
    if raw_defrost not in {"on", "off", "true", "false", "1", "0", "defrost"}:
        return "unknown"
    return energy(states, inputs).get("mode")


def _fresh_inputs(settings, now, states):
    stale = int(settings.get("stale_minutes", 180))
    inputs = settings.get("inputs") or {}
    tank = settings.get("dhw", {})
    if tank.get("enabled"):
        if in_protected_window(now, settings.get("timezone", "Europe/London"), tank):
            return "heat-pump mode is reserved for an existing cylinder programme"
        if hygiene_entity := tank.get("hygiene_entity"):
            signal = _fresh(states, hygiene_entity, now, stale)
            if (
                signal is None
                or binary({hygiene_entity: signal}, hygiene_entity) is not False
            ):
                return "heat-pump mode is cylinder hygiene or its signal is unavailable"
    outdoor_entity = inputs.get("outdoor")
    outdoor_state = _fresh(states, outdoor_entity, now, stale)
    if sensor_temperature(outdoor_state) is None:
        return "outdoor reading is missing, invalid, or stale"
    weather_entity = inputs.get("weather")
    if weather_entity:
        weather = _fresh(states, weather_entity, now, stale)
        if weather is None:
            return "weather state is missing or stale"
        if (
            sensor_temperature(
                {
                    "state": weather.get("attributes", {}).get("temperature"),
                    "attributes": {
                        "unit_of_measurement": weather.get("attributes", {}).get(
                            "temperature_unit", "°C"
                        )
                    },
                }
            )
            is None
        ):
            return "weather temperature is invalid"
    tariff_values, tariff_source = tariffs(
        states,
        inputs | {"timezone": settings.get("timezone", "Europe/London")},
        [now],
        settings.get("step_minutes", 30),
    )
    if (
        not tariff_values
        or tariff_values[0] is None
        or not isfinite(float(tariff_values[0]))
    ):
        return "current tariff is unavailable"
    if tariff_source in (
        "observed rates with tariff recurrence",
        "configured tariff_schedule",
    ):
        config = settings.get("control") or {}
        if not (
            config.get("allow_cosy_recurrence") is True
            and inputs.get("cosy_recurrence_verified") is True
            and tariff_source == "observed rates with tariff recurrence"
        ):
            return "recurring tariff is not explicitly verified for control"
    # Event entities can legitimately be quiet for a day. Their rate intervals,
    # checked above by tariffs(), establish validity; only scalar price sensors
    # need a recent state timestamp.
    if not inputs.get("tariff_entities") and inputs.get("price_entity"):
        if _fresh(states, inputs["price_entity"], now, stale) is None:
            return "price sensor is missing or stale"
    for zone in settings.get("zones", []):
        climate = _fresh(states, zone.get("climate"), now, stale)
        if climate is None:
            return f"{zone.get('name')}: climate state is missing or stale"
        for room in zone.get("rooms", []):
            sensor = _fresh(
                states, room.get("sensor"), now, room_age_limit(room, settings)
            )
            temperature = sensor_temperature(sensor)
            if temperature is None:
                return f"{zone.get('name')}: room sensor is missing, invalid, or stale"
            if temperature < room.get("absolute_min", 16):
                return f"{zone.get('name')}: measured room temperature is below its absolute minimum"
        if zone.get("demand") and _fresh(states, zone["demand"], now, stale) is None:
            return f"{zone.get('name')}: demand state is missing or stale"
        if demand(states, zone) is None:
            return f"{zone.get('name')}: demand state is unknown"
    for key in ("mode", "defrost"):
        if not inputs.get(key) or _fresh(states, inputs[key], now, stale) is None:
            return f"{key} state is missing or stale"
    if (
        inputs.get("compressor")
        and _fresh(states, inputs["compressor"], now, stale) is None
    ):
        return "compressor state is missing or stale"
    operating = _operating_mode(states, inputs, now, stale)
    if operating not in ("space", "idle"):
        return f"heat-pump mode is {operating}; dispatch is inhibited"
    return None


def dispatch(client, settings, status, observed, journal, now, save) -> dict:
    """Apply a tightly guarded setpoint plan or return a visible inhibit reason.

    ``settings.mode`` must be ``automatic`` and ``settings.control`` must contain
    ``verified: true`` and ``dry_run: false``. Each zone needs
    ``control`` with a matching climate entity and safe Celsius limits. The caller
    supplies the current plan, observation and restart-persisted ownership journal.
    """
    journal = journal if isinstance(journal, dict) else {}
    try:
        states = client.states()  # Fresh preflight state is mandatory on every call.
    except Exception:
        return _result("inhibited", "could not read fresh Home Assistant states")
    control = settings.get("control") or {}
    if not (settings.get("mode") == "automatic" and control.get("verified") is True):
        return _result(
            "shadow", "thermostat control is not explicitly enabled and verified"
        )
    if control.get("dry_run", True) is not False:
        return _result("dry_run", "control preflight passed only when dry_run is false")

    status_ok = status.get("status") == "optimal"
    trained = status.get("model") or {}
    model_ok = trained.get("ready") is True
    stale = int(settings.get("stale_minutes", 180))
    input_problem = _fresh_inputs(settings, now, states)
    if input_problem:
        status_ok = False
    if not model_ok:
        status_ok = False
    if status.get("mode") != "automatic":
        status_ok = False
    generated = parsed_time(status.get("generated_at"))
    plan_age = now - generated if generated else None
    max_age = timedelta(minutes=settings.get("step_minutes", 30))
    if plan_age is None or plan_age < -timedelta(minutes=5) or plan_age > max_age:
        status_ok = False
        input_problem = input_problem or "plan is missing or stale"
    if status_ok:
        prices, outdoor = status.get("prices"), status.get("outdoor")
        if (
            not isinstance(prices, list)
            or not prices
            or not isinstance(outdoor, list)
            or len(prices) != len(outdoor)
            or any(_number(value) is None for value in prices + outdoor)
        ):
            status_ok = False
            input_problem = "plan weather or tariff horizon is incomplete"
        weather_source = str(status.get("weather_source", ""))
        tariff_source = str(status.get("tariff_source", ""))
        if not weather_source or "fallback" in weather_source.lower():
            status_ok = False
            input_problem = "plan weather forecast is missing or degraded"
        if not tariff_source or tariff_source in (
            "missing",
            "configured tariff_schedule",
        ):
            status_ok = False
            input_problem = "plan tariff source is missing or unverified"
        if tariff_source == "observed rates with tariff recurrence":
            inputs = settings.get("inputs") or {}
            if not (
                control.get("allow_cosy_recurrence") is True
                and inputs.get("cosy_recurrence_verified") is True
            ):
                status_ok = False
                input_problem = "plan uses an unverified recurring tariff"

    # Validate every climate and planned value before any ownership or service call.
    zones = settings.get("zones", [])
    heat = status.get("heat")
    if status_ok and (
        not isinstance(heat, list) or not heat or len(heat[0]) != len(zones)
    ):
        status_ok = False
        input_problem = "plan has no valid first-step heat vector"
    desired = {}
    current = {}
    configs = {}
    preflight_error = None
    for i, zone in enumerate(zones):
        try:
            cfg, entity, minimum, maximum, fallback = _configured_zone(settings, zone)
            climate = _fresh(states, entity, now, stale)
            if climate is None:
                raise ValueError(
                    f"{zone.get('name')}: climate state is missing or stale"
                )
            attrs = climate.get("attributes") or {}
            if str(climate.get("state", "")).lower() != "heat" or "heat" not in (
                attrs.get("hvac_modes") or []
            ):
                raise ValueError(
                    f"{zone.get('name')}: thermostat is not in supported heat mode"
                )
            target = _number(attrs.get("temperature"))
            ha_min, ha_max = (
                _number(attrs.get("min_temp")),
                _number(attrs.get("max_temp")),
            )
            step = _number(attrs.get("target_temp_step", attrs.get("target_step", 0.1)))
            unit = (
                str(
                    attrs.get(
                        "temperature_unit",
                        attrs.get(
                            "unit_of_measurement", cfg.get("temperature_unit", "")
                        ),
                    )
                )
                .strip()
                .lower()
            )
            if (
                target is None
                or ha_min is None
                or ha_max is None
                or step is None
                or step <= 0
                or unit not in ("°c", "c", "celsius")
                or minimum < ha_min
                or maximum > ha_max
            ):
                raise ValueError(
                    f"{zone.get('name')}: climate limits or Celsius target metadata are invalid"
                )
            preset = str(attrs.get("preset_mode", "")).strip().lower()
            hold_on = attrs.get("hold_on")
            hold_time = parsed_time(hold_on)
            native_hold = _on(hold_on) or (hold_time is not None and hold_time > now)
            if native_hold or preset in {
                "away",
                "boost",
                "standby",
                "temporary",
                "manual",
            }:
                raise ValueError(
                    f"{zone.get('name')}: thermostat hold or manual preset is active"
                )
            if _control_flag(observed, zone, "manual_hold", cfg, states, now, stale):
                raise ValueError(
                    f"{zone.get('name')}: manual hold is active or unknown"
                )
            if _control_flag(observed, zone, "away", cfg, states, now, stale):
                raise ValueError(f"{zone.get('name')}: away mode is active or unknown")
            demand_now = demand(states, zone)
            if demand_now is None:
                raise ValueError(f"{zone.get('name')}: demand state is unknown")
            plan_heat = _number(heat[0][i]) if status_ok else None
            if status_ok and plan_heat is None:
                raise ValueError(f"{zone.get('name')}: planned heat is invalid")
            if status_ok:
                boost = max(0.0, min(1.0, _number(cfg.get("boost_c", 0.5)) or 0.0))
                if plan_heat > 0.01:
                    owner = (journal.get("owned") or {}).get(entity, {})
                    base = (
                        _number(owner.get("previous"))
                        if isinstance(owner, dict)
                        else None
                    )
                    base = base if base is not None else target
                    if base < fallback:
                        raise ValueError(
                            f"{zone.get('name')}: current target is below its conventional fallback"
                        )
                    wanted = min(maximum, base + boost)
                else:
                    wanted = fallback
                wanted = _snap(min(maximum, max(minimum, wanted)), step)
                if not _safe_target(wanted, minimum, maximum, fallback):
                    raise ValueError(
                        f"{zone.get('name')}: planned setpoint is outside safe limits"
                    )
                if demand_now != (plan_heat > 0.01):
                    since_raw = (observed.get("demand_since") or {}).get(zone["name"])
                    since = parsed_time(since_raw)
                    if since is None:
                        raise ValueError(
                            f"{zone.get('name')}: demand dwell start is missing"
                        )
                    elapsed = (now - since).total_seconds() / 60
                    required = (
                        _number(zone.get("min_on" if demand_now else "min_off", 30))
                        or 0.0
                    )
                    if elapsed < required:
                        raise ValueError(
                            f"{zone.get('name')}: demand dwell is {elapsed:.0f}/{required:.0f} minutes"
                        )
                desired[entity] = wanted
                current[entity] = target
                configs[entity] = (zone, cfg, minimum, maximum, fallback, step)
            else:
                current[entity] = target
                configs[entity] = (zone, cfg, minimum, maximum, fallback, step)
        except (TypeError, ValueError, KeyError) as exc:
            preflight_error = str(exc)
            break

    owned = journal.get("owned", {})
    if not isinstance(owned, dict):
        owned = {}
    # Manual edits revoke ownership and inhibit the whole batch. Never overwrite them.
    conflicts = []
    changed_journal = False
    for entity, record in list(owned.items()):
        if entity in current:
            target = current[entity]
            expected = (
                _number(record.get("expected")) if isinstance(record, dict) else None
            )
            step = configs.get(entity, (None, None, None, None, None, 0.1))[5]
            if expected is None or abs(target - expected) > max(0.03, step / 2):
                conflicts.append(entity)
                owned.pop(entity, None)
                changed_journal = True
    if conflicts:
        sticky = dict(journal.get("conflicts", {}))
        for entity in conflicts:
            sticky[entity] = {"at": now.isoformat(), "observed": current.get(entity)}
        updated = journal | {"owned": owned, "conflicts": sticky}
        if changed_journal:
            _commit(journal, updated, save)
        return _result(
            "conflict",
            "manual target change detected; ownership released for "
            + ", ".join(conflicts),
        )

    sticky = dict(journal.get("conflicts", {}))
    if sticky:
        if control.get("reset_conflicts") is True:
            sticky.clear()
            _commit(journal, journal | {"conflicts": sticky}, save)
        else:
            suspension = max(
                1.0, _number(control.get("conflict_suspend_minutes", 1440)) or 1440.0
            )
            active = [
                entity
                for entity, record in sticky.items()
                if (
                    not isinstance(record, dict)
                    or not parsed_time(record.get("at"))
                    or now - parsed_time(record.get("at"))
                    < timedelta(minutes=suspension)
                )
            ]
            if active:
                return _result(
                    "conflict",
                    "manual override suspension is active for " + ", ".join(active),
                )
            sticky.clear()
            _commit(journal, journal | {"conflicts": sticky}, save)

    if preflight_error or not status_ok:
        # Degraded operation can only restore an unchanged target we still own.
        if not preflight_error and input_problem is None and not model_ok:
            input_problem = "thermal model is not ready"
        if not preflight_error and input_problem is None:
            input_problem = "plan is not optimal and ready for automatic dispatch"
        restores = []
        if input_problem and not preflight_error:
            for entity, record in list(owned.items()):
                if (
                    entity not in configs
                    or entity not in current
                    or not isinstance(record, dict)
                ):
                    continue
                zone, cfg, minimum, maximum, fallback, step = configs[entity]
                previous = _number(record.get("previous"))
                safe = (
                    previous
                    if _safe_target(previous, minimum, maximum, fallback)
                    else fallback
                )
                safe = _snap(safe, step)
                if abs(current[entity] - safe) > max(0.03, step / 2):
                    restores.append((entity, safe))
        restore_safe = not (input_problem and "heat-pump mode is" in input_problem)
        if input_problem and "heat-pump mode is" not in input_problem:
            protective = settings.get("inputs") or {}
            safe_mode = _operating_mode(states, protective, now, stale) in (
                "space",
                "idle",
            )
            restore_safe = bool(safe_mode)
        if restores and restore_safe:
            _commit(journal, journal | {"owned": owned}, save)
            try:
                for entity, safe in restores:
                    client.set_temperature(entity, safe)
            except Exception:
                return _result(
                    "error", "safe fallback was journaled but thermostat service failed"
                )
            for entity, _ in restores:
                owned.pop(entity, None)
            _commit(journal, journal | {"owned": owned}, save)
            return _result(
                "restored",
                input_problem + "; returned owned targets to the safe fallback",
            )
        if input_problem and not preflight_error and restore_safe:
            # An already-safe target needs no service call; release the journal claim.
            safe_owned = [
                entity
                for entity, record in owned.items()
                if entity in current
                and isinstance(record, dict)
                and _safe_target(
                    current[entity],
                    configs[entity][2],
                    configs[entity][3],
                    configs[entity][4],
                )
            ]
            if safe_owned:
                for entity in safe_owned:
                    owned.pop(entity, None)
                _commit(journal, journal | {"owned": owned}, save)
        return _result(
            "inhibited",
            preflight_error or input_problem or "plan is not optimal and model-ready",
        )

    actions = []
    for entity, wanted in desired.items():
        target = current[entity]
        record = owned.get(entity)
        if abs(target - wanted) <= max(0.03, configs[entity][5] / 2):
            continue
        previous = record.get("previous") if isinstance(record, dict) else target
        actions.append((entity, wanted, previous))
    if not actions:
        return _result(
            "optimal", "all mapped thermostat targets already match the plan"
        )
    updated_owned = dict(owned)
    for entity, wanted, previous in actions:
        updated_owned[entity] = {
            "expected": wanted,
            "previous": previous,
            "action_at": now.isoformat(),
        }
    updated = journal | {"owned": updated_owned}
    _commit(
        journal, updated, save
    )  # Ownership must survive a process restart before service invocation.
    try:
        for entity, wanted, _ in actions:
            client.set_temperature(entity, wanted)
    except Exception:
        return _result("error", "ownership was persisted but thermostat service failed")
    return _result(
        "dispatched", f"updated {len(actions)} explicitly mapped thermostat target(s)"
    )
