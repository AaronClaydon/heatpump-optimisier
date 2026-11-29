"""Thermostat commissioning interlock and restart-safe recovery of owned targets."""

from datetime import timedelta
from math import isfinite

from .coordinator import parsed_time
from .dhw import in_protected_window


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


def _safe_target(value, minimum, maximum, fallback):
    value = _number(value)
    return value is not None and minimum <= value <= maximum and value >= fallback


def _snap(value, step):
    return round(round(value / step) * step, 4) if step > 0 else value


def _configured_zone(zone):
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


def _result_event(journal, entity, event, now, save, **details):
    events = list(journal.get("events", []))
    events.append({"at": now.isoformat(), "entity": entity, "event": event, **details})
    journal["events"] = events[-256:]
    save(journal)


def _restore_blocker(settings, states, zone, climate, now):
    stale = settings.get("stale_minutes", 180)
    inputs = settings.get("inputs", {})
    mode = _fresh(states, inputs.get("mode"), now, stale) or {}
    defrost = _fresh(states, inputs.get("defrost"), now, stale) or {}
    if str(mode.get("state", "")).strip().lower() not in {
        "heating",
        "space heating",
        "space",
        "idle",
        "off",
        "standby",
    }:
        return "FTC operating mode is unknown or protected"
    if str(defrost.get("state", "")).strip().lower() not in {"off", "false", "0"}:
        return "defrost is active or unknown"
    if entity := inputs.get("compressor"):
        compressor = _fresh(states, entity, now, stale) or {}
        if str(compressor.get("state", "")).strip().lower() not in {
            "on",
            "off",
            "true",
            "false",
            "0",
            "1",
        }:
            return "compressor state is unknown"
    tank = settings.get("dhw") or {}
    if tank.get("enabled") and in_protected_window(
        now, settings.get("timezone", "Europe/London"), tank
    ):
        return "existing cylinder programme"
    return thermostat_blocker(settings, states, zone, climate, now)


def thermostat_blocker(settings, states, zone, climate, now):
    stale = settings.get("stale_minutes", 180)
    tank = settings.get("dhw") or {}
    cfg = zone["control"]
    for key, entity in (
        ("hygiene", tank.get("hygiene_entity") if tank.get("enabled") else None),
        ("manual hold", cfg.get("manual_hold_entity")),
        ("away", cfg.get("away_entity")),
    ):
        if entity:
            signal = _fresh(states, entity, now, stale) or {}
            value = str(signal.get("state", "")).strip().lower()
            if value not in (
                {"off", "false", "0", "home"}
                if key == "away"
                else {"off", "false", "0"}
            ):
                return f"{key} is active or unknown"
    attrs = climate.get("attributes") or {}
    preset = str(attrs.get("preset_mode") or "").strip().lower()
    if str(climate.get("state")).lower() != "heat" or preset not in {
        "",
        "none",
        "schedule",
        "program",
        "normal",
        "home",
    }:
        return "thermostat mode or preset is unsupported"
    hold = str(attrs.get("hold_on") or "").strip().lower()
    if hold not in {"", "off", "false", "0", "none"}:
        until = parsed_time(hold)
        if until is None or until > now:
            return "thermostat hold is active or unknown"
    return None


def reconcile_owned(client, settings, journal, now, save):
    """Recover unchanged owned targets. Only a fresh read acknowledges a restore."""
    owned = journal.get("owned", {})
    if not owned:
        return _result(
            "inhibited",
            "No commissioned thermostat action and heat-delivery model is available.",
        )
    try:
        states = client.states()
    except (OSError, RuntimeError, ValueError):
        return _result("inhibited", "Could not read thermostat targets for recovery.")
    zones = {z.get("climate"): z for z in settings.get("zones", [])}
    pending, conflicts = [], []
    for entity, record in list(owned.items()):
        zone = zones.get(entity)
        climate = _fresh(states, entity, now, settings.get("stale_minutes", 180))
        if not zone or not climate or not isinstance(record, dict):
            pending.append(f"{entity} has no current mapping or observation")
            continue
        try:
            cfg, _, minimum, maximum, fallback = _configured_zone(zone)
        except ValueError as exc:
            pending.append(str(exc))
            continue
        attrs = climate.get("attributes") or {}
        target = _number(attrs.get("temperature"))
        step = _number(attrs.get("target_temp_step", attrs.get("target_step")))
        ha_min, ha_max = _number(attrs.get("min_temp")), _number(attrs.get("max_temp"))
        unit = str(
            attrs.get("temperature_unit")
            or attrs.get("unit_of_measurement")
            or cfg.get("temperature_unit")
            or ""
        ).lower()
        if (
            None in (target, step, ha_min, ha_max)
            or step <= 0
            or unit not in {"°c", "c", "celsius"}
            or minimum < ha_min
            or maximum > ha_max
        ):
            pending.append(f"{entity} has invalid target metadata")
            continue
        previous = _number(record.get("previous"))
        safe = _snap(
            previous
            if _safe_target(previous, minimum, maximum, fallback)
            else fallback,
            step,
        )
        if not _safe_target(safe, minimum, maximum, fallback):
            pending.append(f"{entity} fallback is outside safe limits")
            continue
        tolerance = max(0.001, min(0.03, step / 4))
        expected = _number(record.get("expected"))
        if expected is None:
            pending.append(f"{entity} has invalid ownership metadata")
            continue
        if abs(target - safe) <= tolerance:
            del owned[entity]
            _result_event(
                journal, entity, "restored_observed", now, save, target=target
            )
            continue
        if abs(target - expected) > tolerance:
            del owned[entity]
            conflicts.append(entity)
            _result_event(
                journal, entity, "manual_target_preserved", now, save, target=target
            )
            continue
        problem = _restore_blocker(settings, states, zone, climate, now)
        if problem:
            pending.append(f"{entity}: {problem}")
            continue
        last = parsed_time(record.get("restore_attempt"))
        if last and now - last < timedelta(minutes=settings.get("measure_minutes", 5)):
            pending.append(f"{entity} awaits target readback")
            continue
        record.update(
            phase="restore_pending",
            restore_target=safe,
            restore_attempt=now.isoformat(),
        )
        _result_event(
            journal,
            entity,
            "restore_requested",
            now,
            save,
            target=safe,
            previous_target=target,
        )
        try:
            client.set_temperature(entity, safe)
        except (OSError, RuntimeError, ValueError):
            _result_event(
                journal, entity, "restore_service_failed", now, save, target=safe
            )
            pending.append(f"{entity} restore service failed")
            continue
        _result_event(
            journal, entity, "restore_service_returned", now, save, target=safe
        )
        pending.append(f"{entity} awaits target readback")
    if pending:
        return _result("recovery_pending", ". ".join(pending))
    if conflicts:
        return _result(
            "conflict", "Preserved manual targets for " + ", ".join(conflicts)
        )
    return _result(
        "restored", "Observed all owned thermostats at their conventional targets."
    )


def dispatch(client, settings, status, observed, journal, now, save):
    """Restore legacy overrides before executing plans with the live adapter."""
    control = settings.get("control") or {}
    if settings.get("mode") != "automatic" or control.get("verified") is not True:
        return _result("shadow", "Thermostat control is disarmed.")
    if control.get("dry_run", True) is not False:
        return _result("dry_run", "Thermostat control is in dry run.")
    if journal.get("owned") or not all(
        zone.get("control", {}).get("actuator") == "heatmiser_hold"
        for zone in settings["zones"]
    ):
        return reconcile_owned(client, settings, journal, now, save)
    from .live import execute

    return execute(client, settings, status, observed, journal, now, save)
