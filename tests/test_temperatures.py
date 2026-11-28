from datetime import UTC, datetime, timedelta

import pytest

from heatpump.temperatures import zone_temperatures

NOW = datetime(2026, 11, 28, 18, tzinfo=UTC)


def settings():
    return {
        "stale_minutes": 120,
        "zones": [
            {
                "name": "Upstairs",
                "climate": "climate.upstairs",
                "rooms": [{"sensor": "sensor.bedroom", "target": 19.5}],
            }
        ],
    }


def readings(thermostat=21.0, room=18.0, room_age=0, thermostat_age=0):
    return {
        "climate.upstairs": {
            "state": "heat",
            "attributes": {
                "current_temperature": thermostat,
                "temperature": 25,
                "temperature_unit": "°C",
            },
            "last_reported": (NOW - timedelta(minutes=thermostat_age)).isoformat(),
        },
        "sensor.bedroom": {
            "state": room,
            "last_reported": (NOW - timedelta(minutes=room_age)).isoformat(),
        },
    }


def test_combines_room_and_current_thermostat_temperature():
    zones, rooms, stats, _ = zone_temperatures(readings(), settings(), NOW)
    assert zones == [19.5]
    assert rooms[0][0]["current"] == 18.0
    assert stats[0]["current"] == 21.0


def test_delayed_room_has_less_weight_and_can_track_thermostat_change():
    original = readings(thermostat=19, room=18)
    _, _, _, anchors = zone_temperatures(original, settings(), NOW)
    original["climate.upstairs"]["attributes"]["current_temperature"] = 22
    later = NOW + timedelta(minutes=80)
    original["climate.upstairs"]["last_reported"] = later.isoformat()
    zones, rooms, _, _ = zone_temperatures(original, settings(), later, anchors=anchors)
    assert zones[0] > 20.5
    assert rooms[0][0]["source"] == "thermostat_estimate"
    assert rooms[0][0]["measured"] == 18
    assert rooms[0][0]["current"] == pytest.approx(19.8)
    assert rooms[0][0]["age_minutes"] == 80


def test_expired_room_uses_learned_offset_only_with_fresh_thermostat():
    expired = readings(room_age=121)
    zones, rooms, _, _ = zone_temperatures(
        expired,
        settings(),
        NOW,
        learned={"sensor.bedroom": -2.0},
    )
    assert zones == [21.0]
    assert rooms[0][0]["current"] == 19.0
    assert rooms[0][0]["measured"] is None
    expired["climate.upstairs"]["last_reported"] = (
        NOW - timedelta(minutes=61)
    ).isoformat()
    zones, rooms, _, _ = zone_temperatures(
        expired, settings(), NOW, learned={"sensor.bedroom": -2.0}
    )
    assert zones == [None]
    assert rooms[0][0]["source"] == "unavailable"


def test_recorder_uses_historical_timestamps_and_fahrenheit_thermostat_sensor():
    config = settings()
    config["zones"][0]["thermostat_temperature_sensor"] = "sensor.thermostat"
    states = readings(room_age=0)
    states["sensor.bedroom"]["last_updated"] = (NOW - timedelta(minutes=80)).isoformat()
    states["sensor.thermostat"] = {
        "state": "71.6",
        "attributes": {"unit_of_measurement": "°F"},
        "last_updated": NOW.isoformat(),
    }
    zones, rooms, stats, _ = zone_temperatures(states, config, NOW, live=False)
    assert stats[0]["current"] == pytest.approx(22.0)
    assert 20.5 < zones[0] < 22.0
    assert rooms[0][0]["source"] == "delayed"
