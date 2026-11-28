from datetime import UTC, datetime

from heatpump.control import dispatch

NOW = datetime(2026, 11, 28, 12, 0, tzinfo=UTC)


class FakeClient:
    def __init__(self, states):
        self.current = states
        self.writes = []
        self.saved_before_write = False

    def states(self):
        return self.current

    def set_temperature(self, entity, value):
        self.saved_before_write = bool(self.writes is not None)
        self.writes.append((entity, value))


def setup(target=20.0, demand="off"):
    stamp = NOW.isoformat()

    def state(value, **attrs):
        return {"state": str(value), "attributes": attrs, "last_reported": stamp}

    states = {
        "sensor.outdoor": state(6, unit_of_measurement="°C"),
        "sensor.mode": state("Space Heating"),
        "binary_sensor.defrost": state("off"),
        "binary_sensor.compressor": state("on"),
        "sensor.feed": state(32, unit_of_measurement="°C"),
        "sensor.return": state(30, unit_of_measurement="°C"),
        "sensor.flow": state(9, unit_of_measurement="L/min"),
        "sensor.price": state(0.2, unit_of_measurement="GBP/kWh"),
        "sensor.room": state(19.5, unit_of_measurement="°C"),
        "binary_sensor.demand": state(demand),
        "climate.room": state(
            "heat",
            temperature=target,
            current_temperature=19.5,
            min_temp=7,
            max_temp=28,
            target_temp_step=0.5,
            temperature_unit="°C",
            hvac_modes=["off", "heat"],
            hvac_action="heating" if demand == "on" else "idle",
        ),
    }
    settings = {
        "mode": "automatic",
        "stale_minutes": 10,
        "step_minutes": 30,
        "control": {"verified": True, "dry_run": False},
        "inputs": {
            "outdoor": "sensor.outdoor",
            "mode": "sensor.mode",
            "defrost": "binary_sensor.defrost",
            "compressor": "binary_sensor.compressor",
            "feed": "sensor.feed",
            "return": "sensor.return",
            "flow": "sensor.flow",
            "price_entity": "sensor.price",
        },
        "zones": [
            {
                "name": "Room",
                "kind": "radiator",
                "climate": "climate.room",
                "demand": "binary_sensor.demand",
                "min_on": 30,
                "min_off": 30,
                "rooms": [{"sensor": "sensor.room"}],
                "control": {
                    "climate": "climate.room",
                    "min_setpoint": 17,
                    "max_setpoint": 22,
                    "fallback_setpoint": 18,
                    "temperature_unit": "°C",
                    "boost_c": 0.5,
                },
            }
        ],
    }
    status = {
        "status": "optimal",
        "mode": "automatic",
        "generated_at": stamp,
        "weather_source": "weather forecast",
        "tariff_source": "configured tariff entities",
        "prices": [0.2],
        "outdoor": [6.0],
        "model": {"ready": True},
        "heat": [[0.0]],
    }
    observed = {"demand_since": {"Room": NOW.isoformat()}}
    return FakeClient(states), settings, status, observed


def test_dry_mode_never_writes():
    client, settings, status, observed = setup()
    settings["control"]["dry_run"] = True
    result = dispatch(client, settings, status, observed, {}, NOW, lambda _: None)
    assert result["mode"] == "dry_run"
    assert client.writes == []


def test_unverified_or_shadow_control_never_writes():
    client, settings, status, observed = setup()
    settings["control"]["verified"] = False
    result = dispatch(client, settings, status, observed, {}, NOW, lambda _: None)
    assert result["mode"] == "shadow"
    assert client.writes == []


def test_plan_sets_conventional_fallback_and_persists_ownership_before_write():
    client, settings, status, observed = setup(target=20)
    saved = []
    events = []
    client.set_temperature = lambda entity, value: (
        events.append("write"),
        client.writes.append((entity, value)),
    )
    result = dispatch(
        client,
        settings,
        status,
        observed,
        {},
        NOW,
        lambda journal: (events.append("save"), saved.append(journal.copy())),
    )
    assert result["mode"] == "dispatched"
    assert client.writes == [("climate.room", 18.0)]
    assert saved[0]["owned"]["climate.room"]["expected"] == 18.0
    assert saved[0]["owned"]["climate.room"]["previous"] == 20.0
    assert events == ["save", "write"]


def test_owned_heating_boost_does_not_ratchet_and_obeys_one_degree_steps():
    client, settings, status, observed = setup(target=20.0)
    settings["zones"][0]["control"]["boost_c"] = 1.0
    client.current["climate.room"]["attributes"]["target_temp_step"] = 1.0
    client.current["binary_sensor.demand"]["state"] = "on"
    client.current["climate.room"]["attributes"]["hvac_action"] = "heating"
    status["heat"] = [[1.0]]
    journal = {
        "owned": {
            "climate.room": {
                "expected": 20.0,
                "previous": 20.0,
                "action_at": NOW.isoformat(),
            }
        }
    }
    result = dispatch(client, settings, status, observed, journal, NOW, lambda _: None)
    assert result["mode"] == "dispatched"
    assert client.writes == [("climate.room", 21.0)]
    assert journal["owned"]["climate.room"]["expected"] == 21.0
    assert journal["owned"]["climate.room"]["previous"] == 20.0
    client.current["climate.room"]["attributes"]["temperature"] = 21.0
    client.writes.clear()
    result = dispatch(client, settings, status, observed, journal, NOW, lambda _: None)
    assert result["mode"] == "optimal"
    assert client.writes == []


def test_manual_target_change_releases_ownership_without_overwrite():
    client, settings, status, observed = setup(target=19.5)
    journal = {
        "owned": {
            "climate.room": {
                "expected": 20.0,
                "previous": 19.0,
                "action_at": NOW.isoformat(),
            }
        }
    }
    saved = []
    result = dispatch(client, settings, status, observed, journal, NOW, saved.append)
    assert result["mode"] == "conflict"
    assert client.writes == []
    assert saved[0]["owned"] == {}
    result = dispatch(client, settings, status, observed, journal, NOW, saved.append)
    assert result["mode"] == "conflict"
    assert client.writes == []


def test_missing_tariff_fails_closed_without_write():
    client, settings, status, observed = setup()
    del client.current["sensor.price"]
    result = dispatch(client, settings, status, observed, {}, NOW, lambda _: None)
    assert result["mode"] == "inhibited"
    assert "tariff" in result["reason"]
    assert client.writes == []


def test_daily_tariff_event_uses_current_interval_coverage_not_entity_recency():
    client, settings, status, observed = setup()
    del settings["inputs"]["price_entity"]
    settings["inputs"]["tariff_entities"] = ["event.octopus"]
    client.current["event.octopus"] = {
        "state": "published",
        "last_reported": "2026-11-27T12:00:00+00:00",
        "attributes": {
            "rates": [
                {
                    "start": NOW.isoformat(),
                    "end": "2026-11-28T12:30:00+00:00",
                    "value_inc_vat": 0.2,
                }
            ]
        },
    }
    result = dispatch(client, settings, status, observed, {}, NOW, lambda _: None)
    assert result["mode"] == "dispatched"
    assert client.writes == [("climate.room", 18.0)]


def test_degraded_plan_restores_only_owned_target_then_drops_ownership():
    client, settings, status, observed = setup(target=20.0)
    status["generated_at"] = "2026-11-28T11:00:00+00:00"
    journal = {
        "owned": {
            "climate.room": {
                "expected": 20.0,
                "previous": 19.0,
                "action_at": NOW.isoformat(),
            }
        }
    }
    saved = []
    result = dispatch(client, settings, status, observed, journal, NOW, saved.append)
    assert result["mode"] == "restored"
    assert client.writes == [("climate.room", 19.0)]
    assert journal["owned"] == {}


def test_dwell_and_nonoptimal_status_fail_closed():
    client, settings, status, observed = setup(demand="off")
    status["heat"] = [[2.0]]
    client.current["binary_sensor.demand"]["state"] = "off"
    client.current["climate.room"]["attributes"]["hvac_action"] = "idle"
    observed["demand_since"]["Room"] = NOW.isoformat()
    result = dispatch(client, settings, status, observed, {}, NOW, lambda _: None)
    assert result["mode"] == "inhibited"
    assert "dwell" in result["reason"]
    assert client.writes == []
    status["status"] = "feasible_limit"
    result = dispatch(client, settings, status, observed, {}, NOW, lambda _: None)
    assert result["mode"] == "inhibited"
    assert client.writes == []


def test_protected_cylinder_window_preserves_owned_thermostat_during_stale_plan():
    client, settings, status, observed = setup(target=20)
    settings["dhw"] = {
        "enabled": True,
        "protected_windows": [{"start": "11:30", "end": "12:45", "days": ["sat"]}],
    }
    status["generated_at"] = "2026-11-28T11:00:00+00:00"
    journal = {
        "owned": {
            "climate.room": {
                "expected": 20.0,
                "previous": 19.0,
                "action_at": NOW.isoformat(),
            }
        }
    }
    result = dispatch(client, settings, status, observed, journal, NOW, lambda _: None)
    assert result["mode"] == "inhibited"
    assert "existing cylinder programme" in result["reason"]
    assert client.writes == []
    assert "climate.room" in journal["owned"]


def test_thermostat_temperature_does_not_replace_expired_room_for_dispatch():
    client, settings, status, observed = setup()
    client.current["sensor.room"]["last_reported"] = "2026-11-28T11:30:00+00:00"
    result = dispatch(client, settings, status, observed, {}, NOW, lambda _: None)
    assert result["mode"] == "inhibited"
    assert "room sensor is missing, invalid, or stale" in result["reason"]
    assert client.writes == []
