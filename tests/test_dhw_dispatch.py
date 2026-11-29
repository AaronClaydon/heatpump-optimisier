from datetime import timedelta

import pytest
from test_control import NOW
from test_live import add_water, configured, deferral_case, report, run


def test_deferral_permit_stays_until_room_relay_and_compressor_are_idle():
    parts = configured()
    client, settings, status, observed, journal = parts
    add_water(parts)
    status["demand"] = [[False]]
    status["dhw"].update(active=[False], predicted_temperature=[39.5])
    settings["dhw"].update(
        minimum_c=38,
        protected_windows=[{"start": "13:00", "end": "15:00"}],
        deferral={
            "service": "esphome.ftc_deferral",
            "active_entity": "binary_sensor.deferral",
        },
    )
    client.current["sensor.tank"]["state"] = "40"
    client.current["binary_sensor.deferral"] = {
        "state": "off",
        "last_reported": NOW.isoformat(),
    }
    client.set_hot_water_deferral = lambda service, seconds: client.writes.append(
        (service, seconds)
    )

    run(parts)
    assert ("esphome.ftc_deferral", 600) in client.writes
    client.current["binary_sensor.deferral"]["state"] = "on"
    client.current["binary_sensor.prohibit"]["state"] = "on"
    status["demand"] = [[True]]
    status["dhw"].update(active=[True], predicted_temperature=[39.5])

    result = run(parts, NOW + timedelta(minutes=1))
    assert "timed-hold readback" in result["reason"]
    assert client.writes[-1][0] == "hold"
    assert not any(write == ("esphome.ftc_deferral", 0) for write in client.writes)

    report(
        client,
        NOW + timedelta(minutes=3),
        hold=19,
        minutes=29,
        demand="off",
    )
    observed["demands"]["Room"] = False
    result = run(parts, NOW + timedelta(minutes=3))
    assert "compressor to stop" in result["reason"]
    assert not any(write == ("esphome.ftc_deferral", 0) for write in client.writes)

    client.current["binary_sensor.compressor"]["state"] = "off"
    client.current["sensor.mode"]["state"] = "Idle"
    result = run(parts, NOW + timedelta(minutes=4))
    assert "release of the hot-water deferral" in result["reason"]
    assert client.writes[-1] == ("esphome.ftc_deferral", 0)
    assert ("water", "switch.regular") not in client.writes

    client.current["binary_sensor.deferral"]["state"] = "off"
    client.current["binary_sensor.deferral"]["last_changed"] = (
        NOW + timedelta(minutes=5)
    ).isoformat()
    client.current["binary_sensor.prohibit"]["state"] = "off"
    result = run(parts, NOW + timedelta(minutes=5))
    assert "Regular DHW requested" in result["reason"]
    assert client.writes[-1] == ("water", "switch.regular")


def test_button_request_uses_ftc_mode_ack_without_switch_readback():
    parts = configured()
    client, settings, status, _, journal = parts
    add_water(parts)
    settings["dhw"]["request_entity"] = "button.regular"
    client.current.pop("switch.regular")
    client.current["button.regular"] = {
        "state": "unknown",
        "last_reported": NOW.isoformat(),
    }
    client.request_hot_water = lambda entity: client.writes.append(("water", entity))
    status["dhw"]["active"] = [True]
    client.current["sensor.mode"]["state"] = "Idle"
    client.current["binary_sensor.compressor"]["state"] = "off"

    result = run(parts)
    assert "Waiting for all space-heating calls" in result["reason"]
    report(client, NOW + timedelta(minutes=2), hold=19, minutes=30, demand="off")
    result = run(parts, NOW + timedelta(minutes=2))

    assert "Regular DHW requested" in result["reason"]
    assert client.writes[-1] == ("water", "button.regular")
    assert journal["dhw_request"]["entity"] == "button.regular"

    client.current["sensor.mode"]["state"] = "Hot Water"
    result = run(parts, NOW + timedelta(minutes=3))
    assert "running hot water" in result["reason"]
    assert journal["dhw_request"]["observed"]


@pytest.mark.parametrize("trigger_state", ["on", "unavailable"])
def test_legacy_request_releases_owned_inhibit_before_returning(trigger_state):
    parts = deferral_case()
    client, _, _, _, journal = parts
    run(parts)
    assert journal["dhw_deferral"]
    count = len(client.writes)
    client.current["switch.regular"]["state"] = trigger_state
    run(parts, NOW + timedelta(minutes=1))
    assert client.writes[count:] == [("esphome.ftc_deferral", 0)]
    assert journal["dhw_deferral"]["releasing"]


@pytest.mark.parametrize(
    ("target", "drop", "expected"),
    [
        ("50", "6", False),
        ("unavailable", "6", False),
        ("46", "unavailable", False),
        ("46", "10.8", True),
    ],
)
def test_legacy_request_checks_live_cap_and_fahrenheit_differential(
    target, drop, expected
):
    parts = configured()
    client, settings, status, _, _ = parts
    add_water(parts)
    settings["dhw"].update(target_c=46, restart_drop_c=6)
    client.current["sensor.mode"]["state"] = "Idle"
    client.current["binary_sensor.compressor"]["state"] = "off"
    client.current["climate.room"]["attributes"]["temperature"] = 18
    client.current["sensor.tank_target"]["state"] = target
    client.current["sensor.drop"]["state"] = drop
    if drop == "10.8":
        client.current["sensor.drop"]["attributes"] = {"unit_of_measurement": "°F"}
    status["dhw"]["active"] = [True]
    run(parts)
    assert (("water", "switch.regular") in client.writes) is expected


def test_low_tank_releases_deferral_during_staged_handoff():
    parts = deferral_case()
    client, _, status, _, journal = parts
    run(parts)
    assert journal["dhw_deferral"]
    count = len(client.writes)
    client.current["binary_sensor.deferral"]["state"] = "on"
    client.current["binary_sensor.prohibit"]["state"] = "on"
    client.current["sensor.tank"]["state"] = "38"
    status["dhw"]["active"] = [True]
    result = run(parts, NOW + timedelta(minutes=1))
    assert "below the deferral reserve" in result["reason"]
    assert client.writes[count:] == [("esphome.ftc_deferral", 0)]


def test_new_external_button_press_is_recognised_after_an_earlier_owned_request():
    parts = deferral_case()
    client, settings, _, _, journal = parts
    settings["dhw"]["request_entity"] = "button.regular"
    client.current["button.regular"] = {"state": "unknown"}
    run(parts)
    assert journal["dhw_deferral"]
    journal["dhw_request"] = {
        "entity": "button.regular",
        "at": (NOW - timedelta(hours=1)).isoformat(),
        "observed": True,
    }
    count = len(client.writes)
    at = NOW + timedelta(minutes=1)
    client.current["button.regular"]["state"] = at.isoformat()
    assert "recent DHW button press" in run(parts, at)["reason"]
    assert client.writes[count:] == [("esphome.ftc_deferral", 0)]
