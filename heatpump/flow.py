"""Shared supply-temperature scenarios for space-heating planning."""

from bisect import bisect_right
from math import ceil, floor, isfinite
from re import fullmatch
from statistics import median

from .providers import number
from .settings import bounded, sensor_temperature

COMPENSATION = "heat compensation curve"
MINIMUM_HEADROOM = 5.0


def validate_flow(config):
    if not isinstance(config, dict) or not isinstance(
        config.get("enabled", False), bool
    ):
        raise ValueError(
            "Flow planning requires an object with enabled set to true or false"
        )
    if not config.get("enabled"):
        return
    reference = config.get("reference_entity")
    if not isinstance(reference, str) or not fullmatch(
        r"climate\.[a-z0-9_]+", reference
    ):
        raise ValueError("Select one climate entity for the shared flow temperature")
    mode = config.get("mode_entity")
    if mode is not None and (
        not isinstance(mode, str) or not fullmatch(r"[a-z0-9_]+\.[a-z0-9_]+", mode)
    ):
        raise ValueError("Select a valid entity for the heat pump operating mode")
    low = bounded(config, "min_c", 5, 70, 5)
    bounded(config, "max_c", low, 70, 70)
    if not isinstance(config.get("live", False), bool):
        raise ValueError("Live flow must be true or false")
    if config.get("live"):
        if not mode:
            raise ValueError("Live flow requires the operating mode entity")
        low = bounded(config, "min_c", 20, 55, None)
        bounded(config, "max_c", low, 55, None)
        bounded(config, "max_change_c_per_hour", 0.1, 12, None)
        bounded(config, "min_hold_minutes", 15, 720, None)
    offsets = config.get("offsets_c", [-2, 0, 2])
    if (
        not isinstance(offsets, list)
        or not 2 <= len(offsets) <= 5
        or any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not isfinite(value)
            or not -5 <= value <= 5
            for value in offsets
        )
        or len(set(offsets)) != len(offsets)
        or 0 not in offsets
    ):
        raise ValueError(
            "Use two to five distinct flow offsets between -5°C and 5°C, including 0"
        )
    if "max_change_c_per_hour" in config or "min_hold_minutes" in config:
        bounded(config, "max_change_c_per_hour", 0.1, 30, None)
        bounded(config, "min_hold_minutes", 15, 720, None)
    if "weather_curve" in config:
        curve = config["weather_curve"]
        if (
            not isinstance(curve, list)
            or len(curve) < 2
            or any(
                not isinstance(point, list)
                or len(point) != 2
                or any(
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not isfinite(value)
                    for value in point
                )
                or not (-40 <= point[0] <= 40 and 5 <= point[1] <= 70)
                for point in curve
            )
            or any(a[0] >= b[0] or a[1] < b[1] for a, b in zip(curve, curve[1:]))
        ):
            raise ValueError(
                "Weather curve needs ascending outdoor temperatures and nonincreasing flow temperatures"
            )


def observed_weather_curve(samples):
    """Use median active-space supply readings across well-sampled outdoor bands."""
    groups = {}
    for outside, feed in samples:
        groups.setdefault(round(outside / 2) * 2, []).append(feed)
    curve = [
        [outside, median(feeds)]
        for outside, feeds in sorted(groups.items())
        if len(feeds) >= 12
    ]
    if len(curve) < 3 or curve[-1][0] - curve[0][0] < 4:
        return []
    if curve[0][1] - curve[-1][1] < 0.5:
        return []
    # Accept a decreasing curve within the noise of the feed probe.
    if any(a[1] + 1 < b[1] for a, b in zip(curve, curve[1:])):
        return []
    for a, b in zip(curve, curve[1:]):
        b[1] = min(a[1], b[1])
    return curve


def _curve_at(curve, outside):
    index = bisect_right([point[0] for point in curve], outside)
    if index == 0 or index == len(curve):
        return curve[0 if index == 0 else -1][1]
    a, b = curve[index - 1], curve[index]
    return a[1] + (b[1] - a[1]) * (outside - a[0]) / (b[0] - a[0])


def flow_scenarios(
    config,
    live,
    air,
    outdoor,
    base_cop,
    zone_kw,
    actual_flow,
    *,
    learned_curve=(),
    kinds=(),
    step_minutes=30,
    fixed_reference=None,
):
    entity = config["reference_entity"]
    state = live.get(entity) or {}
    attrs = state.get("attributes") or {}
    unit = str(attrs.get("temperature_unit") or attrs.get("unit_of_measurement") or "")

    def temperature(key):
        return sensor_temperature(
            {"state": attrs.get(key), "attributes": {"unit_of_measurement": unit}}
        )

    target = temperature("temperature") if state.get("state") == "heat" else None
    mode = live.get(config.get("mode_entity"), {}).get("state")
    mode_text = str(mode or "").strip().lower()
    summary = {
        "entity": entity,
        "mode": mode,
        "actual_c": actual_flow,
        "reference_c": target,
        "status": "unavailable",
    }
    native_min, native_max = temperature("min_temp"), temperature("max_temp")
    native_step = number(attrs.get("target_temp_step"))
    if (
        target is None
        or native_min is None
        or native_max is None
        or native_step is None
        or native_step <= 0
    ):
        return None, summary | {
            "reason": "Current flow target, device limits or setpoint increment are unavailable."
        }
    if mode_text.startswith("cool") or mode_text == "floor dry up":
        return None, summary | {
            "reason": "The controller is in a non-space-heating mode."
        }
    if unit.lower() in {"f", "°f"}:
        native_step *= 5 / 9
    low = max(native_min, config.get("min_c", 5))
    high = min(native_max, config.get("max_c", 70))

    def on_grid(value):
        return round(
            native_min + round((value - native_min) / native_step) * native_step, 7
        )

    grid_low = ceil((low - native_min) / native_step - 1e-9)
    grid_high = floor((high - native_min) / native_step + 1e-9)
    reference_source = "Fixed-temperature reference (weather curve unverified)"
    reference = [
        on_grid(fixed_reference if fixed_reference is not None else target)
    ] * len(outdoor)
    if mode_text == COMPENSATION:
        curve = config.get("weather_curve") or learned_curve
        if curve and (
            config.get("weather_curve")
            or all(curve[0][0] <= outside <= curve[-1][0] for outside in outdoor)
        ):
            reference = [on_grid(_curve_at(curve, outside)) for outside in outdoor]
            reference_source = (
                "Configured weather curve"
                if config.get("weather_curve")
                else "Weather curve estimated from measured supply"
            )
    elif mode_text == "heat flow temperature":
        reference_source = "Current fixed-flow target"
    if grid_low > grid_high or any(
        not low - 1e-6 <= value <= high + 1e-6 for value in reference
    ):
        return None, summary | {
            "reason": "The reference flow is outside the allowed comparison range."
        }
    nominal = reference[0]
    if min(reference + [nominal]) - max(air) < MINIMUM_HEADROOM:
        return None, summary | {
            "reason": "Reference flow is too close to room temperature for a reliable emitter estimate."
        }

    moving = "max_change_c_per_hour" in config
    offsets = sorted(config.get("offsets_c", [-2, 0, 2]))
    offsets.remove(0)
    candidates = [reference]
    for offset in offsets:
        source = reference if moving else [nominal] * len(reference)
        values = [on_grid(value + offset) for value in source]
        if values not in candidates and all(
            low - 1e-6 <= value <= high + 1e-6 and value > max(air) for value in values
        ):
            candidates.append(values)
    initial_target = on_grid(target)
    if moving:
        if not low - 1e-6 <= initial_target <= high + 1e-6:
            return None, summary | {
                "reason": "The current controller target is outside the configured flow range."
            }
        # The controller can hold its current target while space heating or
        # DHW prevents a change, even if the reference curve is moving.
        held_target = [initial_target] * len(reference)
        if held_target not in candidates:
            candidates.append(held_target)
    if len(candidates) < 2:
        return None, summary | {
            "reason": "The device increment and configured range leave only the reference."
        }

    targets = list(map(list, zip(*candidates)))
    exponent = (
        [1.3 if kind == "radiator" else 1.0 for kind in kinds]
        if kinds
        else [1.0] * len(air)
    )
    caps = [
        [
            [
                cap * ((value - room) / (nominal - room)) ** power
                for cap, room, power in zip(zone_kw, air, exponent)
            ]
            for value in row
        ]
        for row in targets
    ]
    cops = [
        [
            min(
                6.0,
                max(
                    1.0,
                    cop
                    * max(10.0, nominal - outside + 10.0)
                    / max(10.0, value - outside + 10.0),
                ),
            )
            for value in row
        ]
        for row, cop, outside in zip(targets, base_cop, outdoor)
    ]

    options = {
        "targets_c": targets,
        "zone_kw": caps,
        "cop": cops,
        "sustained": not moving,
    }
    if moving:
        options.update(
            max_step_c=config["max_change_c_per_hour"] * step_minutes / 60,
            hold_steps=ceil(config["min_hold_minutes"] / step_minutes),
            initial_c=initial_target,
        )
    return options, summary | {
        "status": "estimated",
        "reference_source": reference_source,
        "reference_schedule_c": reference,
        "candidates_c": sorted({value for row in targets for value in row}),
        "reason": (
            "Estimated emitter and COP response. "
            + (
                "Uses configured change and hold limits."
                if moving
                else "Compares sustained targets while transition response is unmeasured."
            )
        ),
    }


def reference_scenario(flow):
    return {
        key: [row[:1] for row in flow[key]] for key in ("targets_c", "zone_kw", "cop")
    }
