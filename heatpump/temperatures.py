"""Age-aware zone and room temperatures for live planning and Recorder training."""

from .providers import timestamp
from .settings import sensor_temperature


def room_age_limit(room, settings):
    return room.get("max_age_minutes", settings.get("stale_minutes", 180))


def _weight(age, fresh, maximum):
    return 1.0 if age <= fresh else (maximum - age) / max(1, maximum - fresh)


def _sample(state, now, live, maximum, *, climate=False):
    state = state or {}
    seen = timestamp(
        (state.get("last_reported") if live else None)
        or state.get("last_updated")
        or state.get("last_changed")
    )
    if seen is None:
        return None, None, None
    age = (now - seen).total_seconds() / 60
    if not (-5 if live else 0) <= age <= maximum:
        return None, seen, max(0, age)
    if climate:
        if state.get("state") in (None, "unavailable", "unknown"):
            return None, seen, max(0, age)
        attributes = state.get("attributes", {})
        state = {
            "state": attributes.get("current_temperature"),
            "attributes": {
                "unit_of_measurement": attributes.get("temperature_unit")
                or attributes.get("unit_of_measurement")
            },
        }
    return sensor_temperature(state), seen, max(0, age)


def zone_temperatures(states, settings, now, *, live=True, learned=None, anchors=None):
    """Fuse measured inputs and carry room offsets forward when sensors run slowly."""
    learned = learned or {}
    anchors = anchors or {}
    threshold = settings.get("room_fresh_minutes", 20)
    thermostats, zones, rooms, updated_anchors = [], [], [], {}

    for zone in settings["zones"]:
        thermostat_entity = zone.get("thermostat_temperature_sensor")
        maximum = zone.get(
            "thermostat_max_age_minutes", min(60, settings.get("stale_minutes", 180))
        )
        thermostat, thermostat_at, thermostat_age = _sample(
            states.get(thermostat_entity), now, live, maximum
        )
        if thermostat is None:
            thermostat_entity = zone.get("climate")
            thermostat, thermostat_at, thermostat_age = _sample(
                states.get(thermostat_entity), now, live, maximum, climate=True
            )
        thermostats.append(
            {
                "sensor": thermostat_entity,
                "current": thermostat,
                "age_minutes": thermostat_age,
            }
        )
        thermostat_fresh = thermostat is not None and thermostat_age <= min(
            threshold, maximum
        )
        weighted = (
            [
                (
                    thermostat,
                    max(
                        0.05, _weight(thermostat_age, min(threshold, maximum), maximum)
                    ),
                )
            ]
            if thermostat is not None
            else []
        )
        room_details = []
        for room in zone["rooms"]:
            entity = room["sensor"]
            maximum = room_age_limit(room, settings)
            fresh = min(threshold, maximum)
            measured, seen, age = _sample(states.get(entity), now, live, maximum)
            sample_time = seen.isoformat() if seen is not None else None
            source = "unavailable"
            value = measured
            weight = 0.0
            if measured is not None:
                weight = _weight(age, fresh, maximum)
                weighted.append((measured, max(0.05, weight)))
                source = "measured" if age <= fresh else "delayed"

            paired = None
            anchor = anchors.get(entity)
            if thermostat is not None and measured is not None:
                difference = measured - thermostat
                if (
                    abs((seen - thermostat_at).total_seconds()) <= 300
                    and abs(difference) <= 8
                ):
                    paired = {
                        "at": sample_time,
                        "offset": difference,
                    }
                    if live and (anchor is None or sample_time != anchor["at"]):
                        anchor = paired
            if anchor is not None and live:
                anchor_at = timestamp(anchor["at"])
                if (
                    anchor_at is not None
                    and 0 <= (now - anchor_at).total_seconds() <= 86400
                ):
                    updated_anchors[entity] = anchor
                else:
                    anchor = None
            offset = (
                anchor["offset"]
                if anchor is not None
                and (measured is None or anchor["at"] == sample_time)
                else learned.get(entity)
            )
            if (
                thermostat_fresh
                and offset is not None
                and (value is None or age > fresh)
            ):
                projection = thermostat + offset
                value = (
                    projection
                    if measured is None
                    else measured * weight + projection * (1 - weight)
                )
                source = "thermostat_estimate"

            room_details.append(
                {
                    "name": room.get("name", entity),
                    "sensor": entity,
                    "current": value,
                    "measured": measured,
                    "age_minutes": age,
                    "source": source,
                    "target": room["target"],
                    "pair": paired,
                }
            )

        total_weight = sum(weight for _, weight in weighted)
        temperature = (
            sum(value * weight for value, weight in weighted) / total_weight
            if total_weight
            else None
        )
        zones.append(temperature)
        for details in room_details:
            value = details["current"]
            details["offset"] = (
                value - temperature
                if value is not None and temperature is not None
                else None
            )
        rooms.append(room_details)
    return zones, rooms, thermostats, updated_anchors
