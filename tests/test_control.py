from copy import deepcopy
from datetime import UTC, datetime

import pytest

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


def test_optimal_forecast_and_matching_targets_never_authorize_power_dispatch():
    client, settings, status, observed = setup(target=18)
    for heat in (0, 0.5, 3):
        status["heat"] = [[heat]]
        result = dispatch(client, settings, status, observed, {}, NOW, lambda _: None)
        assert result["mode"] == "inhibited"
        assert "commissioned" in result["reason"]
    assert not client.writes


def ownership(entity="climate.room"):
    return {entity: {"expected": 21.0, "previous": 20.0}}


def test_recovery_waits_for_readback_across_restart_and_preserves_manual_edit():
    client, settings, status, observed = setup(target=21)
    journal = {"owned": ownership()}
    saved = []

    def save(value):
        saved.append(deepcopy(value))

    result = dispatch(client, settings, status, observed, journal, NOW, save)
    assert result["mode"] == "recovery_pending"
    assert client.writes == [("climate.room", 20)]
    assert saved[0]["owned"]["climate.room"]["phase"] == "restore_pending"
    assert [e["event"] for e in journal["events"]] == [
        "restore_requested",
        "restore_service_returned",
    ]
    result = dispatch(client, settings, status, observed, saved[-1], NOW, save)
    assert len(client.writes) == 1
    client.current["climate.room"]["attributes"]["temperature"] = 19
    result = dispatch(client, settings, status, observed, journal, NOW, save)
    assert result["mode"] == "conflict" and not journal["owned"]
    assert journal["events"][-1]["event"] == "manual_target_preserved"
    assert len(client.writes) == 1


def test_partial_two_zone_restore_and_bounded_durable_outcomes():
    client, settings, status, observed = setup(target=21)
    second = deepcopy(settings["zones"][0])
    second["climate"] = second["control"]["climate"] = "climate.other"
    settings["zones"].append(second)
    client.current["climate.other"] = deepcopy(client.current["climate.room"])
    journal = {"owned": ownership() | ownership("climate.other"), "events": [{}] * 256}

    def write(entity, target):
        if entity == "climate.other":
            raise OSError("service failed")
        client.current[entity]["attributes"]["temperature"] = target

    client.set_temperature = write
    dispatch(client, settings, status, observed, journal, NOW, lambda _: None)
    assert set(journal["owned"]) == {"climate.room", "climate.other"}
    assert journal["events"][-1]["event"] == "restore_service_failed"
    assert len(journal["events"]) == 256
    dispatch(client, settings, status, observed, journal, NOW, lambda _: None)
    assert set(journal["owned"]) == {"climate.other"}
    assert journal["events"][-1]["event"] == "restored_observed"


@pytest.mark.parametrize(
    "entity,value",
    [
        ("sensor.mode", "Cooling"),
        ("sensor.mode", "Heating fault"),
        ("sensor.mode", "Hot Water"),
        ("binary_sensor.defrost", "unavailable"),
        ("binary_sensor.compressor", "unavailable"),
        ("binary_sensor.guard", "unknown"),
        ("binary_sensor.guard", "unavailable"),
        ("binary_sensor.guard", "on"),
    ],
)
def test_recovery_requires_positive_safe_mode_and_inactive_inhibitors(entity, value):
    client, settings, status, observed = setup(target=21)
    settings["zones"][0]["control"]["manual_hold_entity"] = "binary_sensor.guard"
    client.current["binary_sensor.compressor"]["state"] = "off"
    client.current["binary_sensor.guard"] = deepcopy(
        client.current["binary_sensor.defrost"]
    )
    client.current[entity]["state"] = value
    journal = {"owned": ownership()}
    result = dispatch(client, settings, status, observed, journal, NOW, lambda _: None)
    assert result["mode"] == "recovery_pending"
    assert not client.writes and journal["owned"]


def test_shadow_cannot_restore_owned_thermostat_or_modify_journal():
    client, settings, status, observed = setup(target=21)
    settings["mode"] = "shadow"
    journal = {"owned": ownership()}
    result = dispatch(client, settings, status, observed, journal, NOW, lambda _: None)
    assert result["mode"] == "shadow" and not client.writes
    assert journal == {"owned": ownership()}


def test_protected_cylinder_window_preserves_owned_thermostat():
    client, settings, status, observed = setup(target=21)
    settings["dhw"] = {
        "enabled": True,
        "protected_windows": [{"start": "11:30", "end": "12:45", "days": ["sat"]}],
    }
    journal = {"owned": ownership()}
    result = dispatch(client, settings, status, observed, journal, NOW, lambda _: None)
    assert "existing cylinder programme" in result["reason"]
    assert not client.writes and journal["owned"]


def test_configuration_releases_using_old_mapping_before_persisting_exit(
    tmp_path, monkeypatch
):
    from heatpump.runtime import Runtime

    client, settings, _, _ = setup(target=21)
    settings["inputs"]["weather"] = "weather.home"
    settings["zones"][0]["rooms"][0]["target"] = 20
    settings["plan_minutes"] = 30
    monkeypatch.setattr("heatpump.runtime.now_utc", lambda: NOW)
    app = Runtime(tmp_path, client, settings, automatic=True)
    app.save_control({"owned": ownership()})
    # Simulate a saved Automatic profile across a restart.
    app.write("settings", settings)
    disarmed = Runtime(tmp_path, client, settings, automatic=False)
    assert disarmed.settings["mode"] == "shadow"
    assert disarmed.snapshot()["control_recovery"]["owned"] == ownership()
    assert not client.writes

    changed = deepcopy(settings)
    changed["mode"] = "shadow"
    changed["zones"][0]["climate"] = "climate.new"
    with pytest.raises(ValueError, match="pending"):
        app.configure(changed)
    assert client.writes == [("climate.room", 20)]
    assert app.settings["mode"] == app.read("settings", {})["mode"] == "automatic"
    client.current["climate.room"]["attributes"]["temperature"] = 20
    app.configure(changed)
    assert app.settings["mode"] == "shadow"
    assert not app.journal["owned"]
    assert len(client.writes) == 1
