"""Cylinder telemetry, demand learning and shadow scheduling inputs."""

from datetime import timedelta
from re import fullmatch
from statistics import median
from zoneinfo import ZoneInfo

from .providers import number
from .settings import bounded, clock, sensor_temperature

WATER_KWH_PER_LITRE_C = 0.001163
NORMAL_ACTIVITY = {"space", "idle"}


def validate_dhw(config):
    if not isinstance(config, dict):
        raise ValueError("DHW configuration must be an object")
    if not isinstance(config.get("enabled", False), bool):
        raise ValueError("DHW enabled must be true or false")
    if not config.get("enabled"):
        return
    if (
        not isinstance(config.get("temperature_entity"), str)
        or not config["temperature_entity"]
    ):
        raise ValueError("DHW planning requires a cylinder temperature entity")
    if not config.get("setpoint_entity") and "target_c" not in config:
        raise ValueError(
            "Provide the existing normal cylinder target or a setpoint entity"
        )
    if "request_entity" in config:
        request = config["request_entity"]
        permit = config.get("prohibit_entity")
        if (
            not isinstance(request, str)
            or not fullmatch(r"(?:switch|button)\.[a-z0-9_]+", request)
            or not isinstance(permit, str)
            or not fullmatch(r"[a-z_]+\.[a-z0-9_]+", permit)
            or request == permit
        ):
            raise ValueError(
                "Live DHW requires a request switch or button and a separate prohibit status"
            )
        if request.startswith("switch."):
            for key in ("setpoint_entity", "restart_drop_entity"):
                if not isinstance(config.get(key), str) or not fullmatch(
                    r"sensor\.[a-z0-9_]+", config[key]
                ):
                    raise ValueError(
                        "Legacy DHW request switches require live setpoint and restart-drop sensors"
                    )
            bounded(config, "request_max_c", 30, 60, None)
        elif "request_max_c" in config:
            bounded(config, "request_max_c", 30, 60, None)
    for key, lo, hi, default in (
        ("target_c", 20, 70, 46),
        ("minimum_c", 10, 69, 35),
        ("restart_drop_c", 0.5, 30, 6),
        ("volume_litres", 20, 1000, 190),
        ("ambient_c", 0, 35, 18),
        ("loss_per_hour", 0, 0.15, 0.012),
        ("kw", 0.2, 100, 4),
        ("default_cop", 1, 8, 2.5),
        ("cop_outdoor_slope", 0, 0.25, 0.05),
        ("cop_reference_outdoor", -20, 30, 7),
        ("protected_minutes_active", 1, 360, 60),
    ):
        bounded(config, key, lo, hi, default)
    if config.get("minimum_c", -100) >= config.get("target_c", 70):
        raise ValueError("DHW reserve must be below the normal cylinder target")
    for window in config.get("protected_windows", []):
        if clock(window["start"]) == clock(window["end"]):
            raise ValueError("Protected DHW windows need distinct start and end times")
        if any(
            day not in ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
            for day in window.get("days", [])
        ):
            raise ValueError("Protected DHW days must use mon through sun")
    if deferral := config.get("deferral"):
        if not isinstance(deferral, dict):
            raise ValueError("DHW deferral must be an object")
        for key, pattern in (
            ("service", r"esphome\.[a-z0-9_]+"),
            ("active_entity", r"binary_sensor\.[a-z0-9_]+"),
        ):
            value = deferral.get(key)
            if not isinstance(value, str) or not fullmatch(pattern, value):
                raise ValueError(
                    "DHW deferral requires the ESPHome timed action and its active sensor"
                )
        if not config.get("request_entity") or not config.get("protected_windows"):
            raise ValueError(
                "DHW deferral requires a request action and confirmed hygiene windows"
            )
        conflicts = deferral.get("conflicting_automations", [])
        if not isinstance(conflicts, list) or any(
            not isinstance(entity, str)
            or not fullmatch(r"automation\.[a-z0-9_]+", entity)
            for entity in conflicts
        ):
            raise ValueError(
                "Select valid Home Assistant automations that also use Prohibit DHW"
            )
        bounded(config, "minimum_c", 30, 60, None)
        bounded(deferral, "temperature_buffer_c", 0.5, 5, 1)
    draws = config.get("draws", [])
    if len({clock(draw["time"]) for draw in draws}) != len(draws):
        raise ValueError("Combine draws at the same local time")
    for draw in draws:
        bounded(draw, "kwh", 0, 40, None)


def cylinder_temperature(state):
    value = sensor_temperature(state)
    return value if value is not None and 3 <= value <= 75 else None


def restart_drop_temperature(state):
    """Read a cylinder restart differential in °C, without an absolute offset."""
    if not state:
        return None
    value = number(state.get("state") if isinstance(state, dict) else state)
    unit = (
        str(
            (state.get("attributes") or {}).get("unit_of_measurement", "")
            if isinstance(state, dict)
            else ""
        )
        .strip()
        .lower()
    )
    if unit in ("°f", "f"):
        value = value * 5 / 9 if value is not None else None
    return value if value is not None and 0.5 <= value <= 30 else None


def state_value(states, entity):
    return str(states.get(entity, {}).get("state", "")).strip().lower()


def binary(states, entity):
    value = state_value(states, entity)
    if value in {"on", "true", "1"}:
        return True
    if value in {"off", "false", "0"}:
        return False
    return None


def read_cylinder(live, states, config, mode):
    current = cylinder_temperature(live.get(config.get("temperature_entity")))
    # A setpoint is a setting with a valid value until it changes. A configured
    # normal target also caps a transient hygiene setpoint.
    target = cylinder_temperature(states.get(config.get("setpoint_entity")))
    normal_target = config.get("target_c")
    target = (
        min(target, normal_target)
        if target is not None and normal_target is not None
        else (target if target is not None else normal_target)
    )
    drop = restart_drop_temperature(states.get(config.get("restart_drop_entity")))
    if drop is None:
        drop = config.get("restart_drop_c", 6)
    minimum = (
        config.get("minimum_c", max(10, target - drop)) if target is not None else None
    )
    hygiene = mode == "hygiene" or binary(live, config.get("hygiene_entity")) is True
    return {
        "status": "pending",
        "current": current,
        "target": target,
        "minimum": minimum,
        "hygiene_active": hygiene,
        "existing_schedule_prohibits": binary(states, config.get("prohibit_entity")),
        "deferral_active": binary(
            states, (config.get("deferral") or {}).get("active_entity")
        ),
        "active": mode == "dhw" and not hygiene,
    }


def learn_cylinder(samples, config, timezone, plant_kw):
    """Estimate effective capacity from recovery runs and draws from non-heating drops."""
    volume = config.get("volume_litres", 190)
    capacity = volume * WATER_KWH_PER_LITRE_C
    capacity_source = (
        "configured cylinder volume"
        if "volume_litres" in config
        else "provisional 190 L model"
    )
    modes = NORMAL_ACTIVITY | {"dhw"}
    runs, start, total, previous_at = [], None, 0.0, None
    for at, temp, mode, thermal, *_ in samples:
        valid = (
            mode == "dhw"
            and temp is not None
            and thermal is not None
            and 0.1 <= thermal <= plant_kw * 1.5
        )
        if not valid or (
            previous_at is not None and at - previous_at != timedelta(minutes=5)
        ):
            start, total = None, 0.0
        if valid:
            if start is None:
                start = (at, temp)
            elif at - start[0] >= timedelta(minutes=20) and temp >= start[1] + 3:
                runs.append(total / (temp - start[1]))
                start, total = (at, temp), 0.0
            total += thermal / 12
        previous_at = at
    plausible = [value for value in runs if 0.035 <= value <= 1.2]
    if "volume_litres" not in config and len(plausible) >= 4:
        capacity = median(plausible)
        capacity_source = "effective capacity from observed recovery periods"

    tz = ZoneInfo(timezone)
    losses = []
    ambient = config.get("ambient_c", 18)
    for index in range(0, len(samples) - 12, 12):
        block = samples[index : index + 13]
        first, last = block[0][1], block[-1][1]
        if (
            first is not None
            and last is not None
            and first >= ambient + 8
            and all(row[2] in NORMAL_ACTIVITY and row[1] is not None for row in block)
        ):
            loss = (first - last) / (first - ambient)
            if 0 <= loss <= 0.035:
                losses.append(loss)
    loss = config.get(
        "loss_per_hour", max(0.002, median(losses)) if len(losses) >= 12 else 0.012
    )
    loss_source = (
        "configured"
        if "loss_per_hour" in config
        else ("observed cooling periods" if len(losses) >= 12 else "default")
    )

    hourly = {}
    events = 0
    cops = []
    for before, after in zip(samples, samples[1:]):
        at, previous, mode, _, measured_cop = before
        end, current, next_mode, _, _ = after
        if mode == "dhw" and measured_cop is not None and 1 <= measured_cop <= 6:
            cops.append(measured_cop)
        if (
            previous is None
            or current is None
            or mode not in modes
            or next_mode not in modes
            or end - at != timedelta(minutes=5)
        ):
            continue
        bucket = (
            at.astimezone(tz).replace(minute=0, second=0, microsecond=0).isoformat()
        )
        valid, drawn = hourly.get(bucket, (0, 0.0))
        estimated_loss = max(0.0, previous - ambient) * (1 - (1 - loss) ** (1 / 12))
        drop = previous - current - estimated_loss
        used = (
            drop * capacity
            if drop >= 1.2 and mode in NORMAL_ACTIVITY and next_mode in NORMAL_ACTIVITY
            else 0.0
        )
        events += used > 0.0
        hourly[bucket] = (valid + 1, drawn + used)
    full = [
        (key, sum_drawn) for key, (valid, sum_drawn) in hourly.items() if valid >= 9
    ]
    profile = []
    days = len({key[:10] for key, _ in full})
    if days >= 4 and len(full) >= 72 and events >= 3:
        for hour in range(24):
            values = [min(value, 8.0) for key, value in full if int(key[11:13]) == hour]
            profile.append(sum(values) / len(values) if values else 0.0)
    return {
        "capacity_kwh_c": capacity,
        "capacity_source": capacity_source,
        "recovery_samples": len(plausible),
        "loss_per_hour": loss,
        "loss_source": loss_source,
        "hourly_draw_kwh": profile,
        "draw_events": events,
        "history_days": days,
        "reference_cop": median(cops) if len(cops) >= 6 else None,
    }


def _windows(at, tz, windows):
    local = at.astimezone(tz)
    minute = local.hour * 60 + local.minute
    for rule in windows:
        start, end = clock(rule["start"]), clock(rule["end"])
        in_window = (
            start <= minute < end if start < end else minute >= start or minute < end
        )
        origin = local.date() - timedelta(days=int(start > end and minute < end))
        day = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")[origin.weekday()]
        if in_window and (not rule.get("days") or day in rule["days"]):
            return True
    return False


def in_protected_window(at, timezone, config):
    return _windows(at, ZoneInfo(timezone), config.get("protected_windows", []))


def _demand(start, minutes, tz, config, hourly):
    end = start + timedelta(minutes=minutes)
    cursor = start
    used = 0.0
    reserved = False
    events = {clock(draw["time"]): draw["kwh"] for draw in config.get("draws", [])}
    while cursor < end:
        local = cursor.astimezone(tz)
        minute = local.hour * 60 + local.minute
        boundary = min(
            end, cursor.replace(second=0, microsecond=0) + timedelta(minutes=1)
        )
        elapsed = (boundary - cursor).total_seconds()
        if "draws" in config:
            # Manual draws occur once at a wall-clock time even if the DST hour repeats.
            if cursor.second == cursor.microsecond == local.fold == 0:
                used += events.get(minute, 0.0)
        elif hourly:
            used += hourly[local.hour] * elapsed / 3600
        reserved |= _windows(cursor, tz, config.get("protected_windows", []))
        cursor = boundary
    return used, reserved


def prepare_cylinder(
    reading,
    config,
    trained,
    starts,
    outdoor,
    minutes,
    timezone,
    plant_kw,
    mode,
    *,
    peak_windows=(),
    prices=(),
):
    trained = trained or {}
    if not config.get("enabled"):
        return None, {}
    if mode == "automatic" and not config.get("request_entity"):
        return None, reading | {
            "status": "advisory_paused",
            "reason": "Use Shadow or Assisted for combined hot-water and room planning.",
        }
    current, target, minimum = (
        reading[key] for key in ("current", "target", "minimum")
    )
    if current is None:
        return None, reading | {
            "status": "data_unavailable",
            "reason": "Cylinder temperature is missing or stale.",
        }
    if target is None or minimum is None or not 10 <= minimum < target:
        return None, reading | {
            "status": "data_unavailable",
            "reason": "The existing cylinder target or reserve is invalid.",
        }
    tz = ZoneInfo(timezone)
    hourly = trained.get("hourly_draw_kwh", [])
    projected = [_demand(start, minutes, tz, config, hourly) for start in starts]
    reserved = [
        protected
        or (
            reading["hygiene_active"]
            and index * minutes < config.get("protected_minutes_active", 60)
        )
        for index, (_, protected) in enumerate(projected)
    ]
    base = trained.get("reference_cop") or config.get("default_cop", 2.5)
    reference = config.get("cop_reference_outdoor", 7)
    slope = config.get("cop_outdoor_slope", 0.05)
    capacity = trained.get(
        "capacity_kwh_c", config.get("volume_litres", 190) * WATER_KWH_PER_LITRE_C
    )
    managed = bool(config.get("request_entity"))
    model = {
        "current": current,
        "target": target,
        "minimum": minimum,
        "capacity_kwh_c": capacity,
        "loss": 1
        - (1 - trained.get("loss_per_hour", config.get("loss_per_hour", 0.012)))
        ** (minutes / 60),
        "ambient": config.get("ambient_c", 18),
        "draw_kwh": [draw for draw, _ in projected],
        "kw": min(plant_kw, config.get("kw", 4)),
        "cop": [
            max(1.0, min(6.0, base + slope * (temp - reference))) for temp in outdoor
        ],
        "blocked": reserved,
        "active": reading["active"],
        "regular_cycle": managed,
        # A denied request is different from a protected programme. Space
        # heating can still use the plant when normal DHW is prohibited.
        "request_blocked_first": managed
        and (
            (
                reading["existing_schedule_prohibits"] is not False
                and not reading.get("deferral_active")
            )
            or current >= target - 0.5
        )
        and not reading["active"],
    }
    if managed and peak_windows:
        # A warm tank can wait through expensive periods that it would cross
        # without heating. Use the reserve plus a margin for model error.
        coast = []
        temperature = current
        for draw in model["draw_kwh"]:
            previous = temperature
            temperature += (
                model["loss"] * (model["ambient"] - temperature) - draw / capacity
            )
            coast.append(min(previous, temperature))
        step = timedelta(minutes=minutes)
        effective = [value / cop for value, cop in zip(prices, model["cop"])]
        avoid = [False] * len(starts)
        for start, end in peak_windows:
            slots = [
                index
                for index, at in enumerate(starts)
                if at < end and at + step > start
            ]
            if not slots or slots[-1] + 1 >= len(effective):
                continue
            after = slots[-1] + 1
            if min(coast[i] for i in slots) >= minimum + 1 and effective[after] < min(
                effective[i] for i in slots
            ):
                for index in slots:
                    avoid[index] = True
        model["avoid_peak_starts"] = avoid
    summary = reading | {
        "status": "planned",
        "coasting_through_peak": (model.get("avoid_peak_starts") or [False])[0]
        and not reading["active"],
        "capacity_kwh_c": capacity,
        "protected": reserved,
        "first_protected_start": next(
            (
                start.isoformat()
                for start, protected in zip(starts, reserved)
                if protected
            ),
            None,
        ),
        "capacity_source": trained.get("capacity_source")
        or (
            "configured cylinder volume"
            if "volume_litres" in config
            else "provisional 190 L model"
        ),
        "demand_source": (
            "configured draws"
            if "draws" in config
            else "historical tank-temperature drops"
            if hourly
            else "insufficient draw history"
        ),
        "cop_source": "independent historical estimates"
        if trained.get("reference_cop")
        else "outdoor-adjusted COP assumption",
        "draw_kwh": model["draw_kwh"],
    }
    return model, summary


def reserve_observed_cycle(reading, config, starts, minutes, timezone):
    """Reserve plant time when cylinder heat cannot be planned explicitly."""
    tz = ZoneInfo(timezone)
    protected = {"protected_windows": config.get("protected_windows", [])}
    return [
        (index == 0 and reading["active"])
        or (
            reading["hygiene_active"]
            and index * minutes < config.get("protected_minutes_active", 60)
        )
        or _demand(start, minutes, tz, protected, ())[1]
        for index, start in enumerate(starts)
    ]
