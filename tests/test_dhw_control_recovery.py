from datetime import UTC, datetime, timedelta

from heatpump.dhw import restart_drop_temperature
from heatpump.dhw_control import recover_deferral
from heatpump.providers import HA

NOW = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)


def setup(record, active_state="on", *, updated=None, inhibited="off"):
    settings = {
        "dhw": {
            "prohibit_entity": "binary_sensor.prohibit",
            "deferral": {
                "service": "esphome.ftc_deferral",
                "active_entity": "binary_sensor.deferral",
            },
        }
    }
    live = {
        "binary_sensor.deferral": {"state": active_state},
        "binary_sensor.prohibit": {"state": inhibited},
    }
    if updated:
        live["binary_sensor.deferral"]["last_updated"] = updated.isoformat()
    journal = {"dhw_deferral": record}

    class Client:
        writes = []

        def set_hot_water_deferral(self, service, seconds):
            self.writes.append((service, seconds))

    client = Client()
    saves = []
    return client, settings, live, journal, lambda value: saves.append(value), saves


def test_release_clears_owned_lease_when_manual_inhibit_remains_on():
    record = {
        "service": "esphome.ftc_deferral",
        "requested": (NOW - timedelta(minutes=2)).isoformat(),
        "expires": (NOW + timedelta(minutes=8)).isoformat(),
        "releasing": (NOW - timedelta(seconds=30)).isoformat(),
    }
    client, settings, live, journal, save, _ = setup(
        record,
        "off",
        updated=NOW - timedelta(seconds=30),
        inhibited="on",
    )

    assert recover_deferral(client, settings, live, journal, NOW, save)
    assert "dhw_deferral" not in journal
    assert journal["events"][-1]["physical_inhibit"] is True
    assert client.writes == []


def test_old_or_missing_active_timestamp_does_not_confirm_release():
    record = {
        "service": "esphome.ftc_deferral",
        "requested": (NOW - timedelta(minutes=2)).isoformat(),
        "expires": (NOW + timedelta(minutes=8)).isoformat(),
        "releasing": (NOW - timedelta(seconds=30)).isoformat(),
    }
    client, settings, live, journal, save, _ = setup(
        record, "off", updated=NOW - timedelta(minutes=2)
    )

    assert not recover_deferral(client, settings, live, journal, NOW, save)
    assert journal["dhw_deferral"]
    assert client.writes == []  # the release retry window is still open


def test_missing_active_timestamp_never_confirms_release():
    record = {
        "service": "esphome.ftc_deferral",
        "requested": (NOW - timedelta(minutes=2)).isoformat(),
        "expires": (NOW + timedelta(minutes=8)).isoformat(),
        "releasing": (NOW - timedelta(minutes=1)).isoformat(),
    }
    client, settings, live, journal, save, _ = setup(record, "off")

    assert not recover_deferral(client, settings, live, journal, NOW, save)
    assert "dhw_deferral" in journal


def test_legacy_noop_request_retires_after_maximum_lease_horizon():
    record = {
        "service": "esphome.ftc_deferral",
        "requested": (NOW - timedelta(seconds=601)).isoformat(),
    }
    client, settings, live, journal, save, _ = setup(record, "off")

    assert recover_deferral(client, settings, live, journal, NOW, save)
    assert "dhw_deferral" not in journal
    assert client.writes == []


def test_changed_service_mapping_never_releases_unknown_device_action():
    record = {
        "service": "esphome.old_device_action",
        "requested": (NOW - timedelta(minutes=2)).isoformat(),
    }
    client, settings, live, journal, save, _ = setup(record)

    assert not recover_deferral(client, settings, live, journal, NOW, save)
    assert journal["dhw_deferral"] == record
    assert client.writes == []


def test_restart_drop_fahrenheit_is_converted_as_a_difference():
    assert (
        restart_drop_temperature(
            {"state": "10.8", "attributes": {"unit_of_measurement": "°F"}}
        )
        == 6
    )
    assert (
        restart_drop_temperature(
            {"state": "bad", "attributes": {"unit_of_measurement": "°C"}}
        )
        is None
    )


def test_hot_water_request_dispatches_to_entity_domain(monkeypatch):
    client = HA("http://ha", "token")
    calls = []
    monkeypatch.setattr(client, "_request", lambda *args: calls.append(args))

    client.request_hot_water("switch.dhw_request")
    client.request_hot_water("button.dhw_request")

    assert calls == [
        ("POST", "/api/services/switch/turn_on", {"entity_id": "switch.dhw_request"}),
        ("POST", "/api/services/button/press", {"entity_id": "button.dhw_request"}),
    ]
