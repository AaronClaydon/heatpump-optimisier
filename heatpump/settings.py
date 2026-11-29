"""Configuration validation and local schedules."""

from datetime import datetime
from math import isfinite
from re import fullmatch
from zoneinfo import ZoneInfo

from .providers import number

DEFAULT_HISTORY_DAYS = 14


def bounded(record, key, minimum, maximum, default):
    value = record.get(key, default)
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not isfinite(value)
        or not minimum <= value <= maximum
    ):
        raise ValueError(f"{key} must be between {minimum} and {maximum}")
    return value


def clock(value):
    hour, minute = map(int, value.split(":"))
    if hour not in range(24) or minute not in range(60):
        raise ValueError("Schedule times must use HH:MM")
    return hour * 60 + minute


def schedule_at(schedule, when, timezone):
    if not schedule:
        return {}
    local = when.astimezone(ZoneInfo(timezone))
    minute = local.hour * 60 + local.minute
    ordered = sorted(schedule, key=lambda rule: clock(rule["start"]))
    return next(
        (rule for rule in reversed(ordered) if clock(rule["start"]) <= minute),
        ordered[-1],
    )


def room_limits(room, when, timezone, occupied):
    current = schedule_at(room.get("schedule"), when, timezone)
    target = current.get("target", room["target"])
    if occupied is False:
        target -= room.get("unoccupied_setback", 0)
    absolute = room.get("absolute_min", 16)
    return (
        max(absolute, target - room.get("tolerance", 0.3)),
        min(room.get("maximum", 24), target + room.get("max_preheat", 1)),
        absolute,
    )


def validate(settings, *, automatic=False):
    from .dhw import validate_dhw
    from .flow import validate_flow

    ZoneInfo(settings.get("timezone", "Europe/London"))
    bounded(settings, "plan_minutes", 1, 1440, 60)
    bounded(settings, "solver_seconds", 0.5, 120, 5)
    bounded(settings, "measure_minutes", 1, 60, 5)
    bounded(settings, "train_hours", 1, 168, 24)
    bounded(settings, "history_days", 1, 60, DEFAULT_HISTORY_DAYS)
    bounded(settings, "snapshot_days", 1, 60, DEFAULT_HISTORY_DAYS)
    if not isinstance(settings.get("recorder_bootstrap", True), bool):
        raise ValueError("recorder_bootstrap must be true or false")
    bounded(settings, "stale_minutes", 5, 720, 180)
    bounded(settings, "room_fresh_minutes", 1, 180, 20)
    bounded(settings, "horizon_hours", 3, 48, 24)
    bounded(settings, "plant_kw", 0.1, 100, 5)
    step = settings.get("step_minutes", 30)
    if not isinstance(step, int) or step not in (15, 30, 60):
        raise ValueError("Planning step must be 15, 30 or 60 minutes")
    mode = settings.get("mode", "shadow")
    if mode not in (
        "disabled",
        "learning",
        "shadow",
        "assisted",
        "override",
        "automatic",
    ):
        raise ValueError(
            "Choose Disabled, Learning, Shadow, Assisted, Override or Automatic"
        )
    if mode == "automatic":
        control = settings.get("control", {})
        if (
            not automatic
            or control.get("verified") is not True
            or control.get("dry_run") is not False
        ):
            raise ValueError(
                "Automatic mode requires deployment opt-in, verified thermostat configuration and dry_run set to false"
            )
        if settings.get("plan_minutes", 60) > settings.get("step_minutes", 30):
            raise ValueError(
                "Automatic mode requires a planning interval at most one planning step"
            )
    zones = settings.get("zones", [])
    if not 1 <= len(zones) <= 12:
        raise ValueError("Configure between 1 and 12 heating zones")
    if len({zone["name"] for zone in zones}) != len(zones):
        raise ValueError("Zone names must be unique")
    climates = [zone["climate"] for zone in zones if zone.get("climate")]
    if len(climates) != len(set(climates)):
        raise ValueError("A thermostat can serve only one zone")
    seen = set()
    for zone in zones:
        if not zone["name"].strip() or zone.get("kind") not in (
            "underfloor",
            "radiator",
            "other",
        ):
            raise ValueError("Each zone requires a name and a heating type")
        bounded(zone, "kw", 0.05, 100, 3)
        bounded(zone, "min_on", 0, 720, 30)
        bounded(zone, "min_off", 0, 720, 30)
        bounded(zone, "thermostat_max_age_minutes", 5, 720, 60)
        thermostat_sensor = zone.get("thermostat_temperature_sensor")
        if thermostat_sensor is not None and (
            not isinstance(thermostat_sensor, str)
            or not thermostat_sensor.startswith("sensor.")
            or any(
                room["sensor"] == thermostat_sensor for room in zone.get("rooms", [])
            )
        ):
            raise ValueError(
                "Select a distinct sensor for the thermostat's measured temperature"
            )
        if not zone.get("rooms"):
            raise ValueError("Each zone needs at least one room")
        if mode == "automatic":
            if not zone.get("climate", "").startswith("climate."):
                raise ValueError(
                    "Automatic mode requires a climate entity for every zone"
                )
            control = zone.get("control", {})
            if control.get("climate") != zone["climate"]:
                raise ValueError(
                    "Each control climate must match the mapped zone thermostat"
                )
            minimum = bounded(control, "min_setpoint", 16, 24, None)
            fallback = bounded(control, "fallback_setpoint", minimum, 24, None)
            maximum = bounded(control, "max_setpoint", fallback, 24, None)
            if fallback <= minimum or maximum - minimum > 6:
                raise ValueError(
                    "Automatic bounds must span at most 6°C with fallback above the minimum"
                )
            bounded(control, "boost_c", 0, 1, 0.5)
            if control.get("actuator") not in (None, "heatmiser_hold"):
                raise ValueError("Select a supported thermostat actuator")
        for room in zone["rooms"]:
            sensor = room["sensor"]
            if not sensor.startswith("sensor.") or sensor in seen:
                raise ValueError("Each room requires a distinct sensor entity")
            seen.add(sensor)
            target = bounded(room, "target", 12, 30, None)
            absolute = bounded(room, "absolute_min", 5, 29, 16)
            maximum = bounded(room, "maximum", 13, 35, 24)
            if not absolute < target < maximum:
                raise ValueError(
                    "Absolute minimum must be below the target, and maximum must be above it"
                )
            if mode == "automatic" and fallback < absolute:
                raise ValueError(
                    "Fallback target must cover each room's configured absolute minimum"
                )
            bounded(room, "tolerance", 0, 4, 0.3)
            bounded(room, "max_preheat", 0, 5, 1)
            bounded(room, "unoccupied_setback", 0, 10, 0)
            bounded(room, "priority", 0.1, 10, 1)
            bounded(room, "max_age_minutes", 5, 720, 180)
            for rule in room.get("schedule", []):
                clock(rule["start"])
                bounded(rule, "target", absolute, maximum, target)
    inputs = settings.get("inputs")
    if not isinstance(inputs, dict):
        raise ValueError("Configure Home Assistant inputs as an object")
    if mode == "automatic" and any(
        not inputs.get(key) for key in ("weather", "outdoor", "defrost", "mode")
    ):
        raise ValueError(
            "Automatic mode requires weather, outdoor, defrost and operating-mode entities"
        )
    bounded(inputs, "default_cop", 1, 10, 2.5)
    bounded(inputs, "fluid_coefficient", 0.1, 2, 1.0)
    if "fixed_flow" in inputs:
        bounded(inputs, "fixed_flow", 0.05, 150, None)
    for band in inputs.get("tariff_schedule", []):
        start, end = clock(band["start"]), clock(band["end"])
        if start == end:
            raise ValueError("A tariff band needs distinct start and end times")
        for key in ("price", "value_inc_vat"):
            if key in band:
                bounded(band, key, -100, 100, None)
    validate_dhw(settings.get("dhw", {}))
    if (
        mode == "automatic"
        and settings.get("dhw", {}).get("enabled")
        and settings["dhw"].get("request_entity")
        and not inputs.get("compressor")
    ):
        raise ValueError("Live hot water requires the compressor status entity")
    flow = settings.get("flow", {})
    validate_flow(flow)
    if flow.get("enabled") and flow["reference_entity"] in climates:
        raise ValueError(
            "Use the supply-temperature climate entity, separate from room thermostats"
        )
    ventilation = settings.get("ventilation", {})
    if not isinstance(ventilation, dict):
        raise ValueError("Ventilation settings must be an object")
    contacts = ventilation.get("contacts", [])
    if (
        not isinstance(contacts, list)
        or any(
            not isinstance(entity, str)
            or not fullmatch(r"binary_sensor\.[a-z0-9_]+", entity)
            for entity in contacts
        )
        or len(set(contacts)) != len(contacts)
    ):
        raise ValueError(
            "Ventilation contacts must be distinct Home Assistant binary sensors"
        )
    bounded(ventilation, "min_open_minutes", 5, 180, 10)
    bounded(ventilation, "settle_minutes", 0, 180, 15)
    return settings


def sensor_temperature(state):
    if not state:
        return None
    value = number(state, "temperature")
    return value if value is not None and -50 <= value <= 70 else None


def save_json(path, value):
    import json
    import os
    import tempfile

    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(value, handle, allow_nan=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def now_utc():
    from datetime import UTC

    return datetime.now(UTC)
