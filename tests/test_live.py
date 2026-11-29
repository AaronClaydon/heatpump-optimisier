from datetime import timedelta

import pytest
from test_control import NOW, setup

from heatpump.control import dispatch
from heatpump.live import recover_live


def configured(*, demand="off"):
    client, settings, status, observed = setup(demand=demand)
    zone = settings["zones"][0]
    zone["control"]["actuator"] = "heatmiser_hold"
    zone["rooms"][0].update(target=20, absolute_min=17, maximum=22)
    attrs = client.current["climate.room"]["attributes"]
    attrs.update(hold_on=False, hold_temp=18, hold_time="0:00", preset_mode="home")
    status.update(
        demand=[[True]],
        time_start=[NOW.isoformat()],
        times=[(NOW + timedelta(minutes=30)).isoformat()],
    )
    observed.update(demands={"Room": demand == "on"})
    observed["demand_since"]["Room"] = (NOW - timedelta(hours=1)).isoformat()
    journal = {}
    writes = client.writes

    def hold(entity, target, minutes):
        assert journal["holds"][entity]["expected"] == target
        writes.append(("hold", entity, target, minutes))

    def release(entity):
        assert journal["holds"][entity]["release"]
        writes.append(("release", entity))

    def hot_water(entity):
        assert journal["dhw_request"]["entity"] == entity
        writes.append(("water", entity))

    client.hold_temperature = hold
    client.release_temperature = release
    client.request_hot_water = hot_water
    return client, settings, status, observed, journal


def run(parts, at=NOW):
    return dispatch(*parts, at, lambda _: None)


def report(client, at, *, hold=None, minutes=0, demand="off"):
    for state in client.current.values():
        state["last_reported"] = at.isoformat()
    client.current["climate.room"]["attributes"].update(
        hold_on=hold is not None,
        hold_temp=hold,
        hold_time=f"0:{minutes:02}",
        preset_mode="boost" if hold is not None else "home",
    )
    client.current["binary_sensor.demand"]["state"] = demand


def test_ready_plan_runs_only_current_interval_and_suppresses_identical_writes():
    parts = configured()
    client, _, status, _, journal = parts
    status["model"]["ready"] = False
    assert "passes validation" in run(parts)["reason"]
    assert not client.writes
    status["model"]["ready"] = True
    assert run(parts)["mode"] == "automatic"
    assert client.writes == [("hold", "climate.room", 20, 32)]
    at = NOW + timedelta(minutes=2)
    report(client, at, hold=20, minutes=30, demand="on")
    run(parts, at)
    assert len(client.writes) == 1
    assert journal["holds"]["climate.room"]["observed"]
    at = NOW + timedelta(minutes=30)
    report(client, at, hold=20, minutes=2, demand="on")
    assert run(parts, at)["mode"] == "recovery_pending"
    assert client.writes[-1] == ("release", "climate.room")


def test_heating_hold_buffer_cannot_extend_into_a_peak_window():
    parts = configured()
    client, _, status, _, journal = parts
    peak_start = NOW + timedelta(minutes=31)
    status["peak_periods"] = [{"start": peak_start.isoformat()}]

    assert run(parts)["mode"] == "automatic"
    assert client.writes == [("hold", "climate.room", 20, 31)]
    assert journal["holds"]["climate.room"]["expires"] == peak_start.isoformat()


def test_heating_hold_can_cross_peak_when_the_plan_requires_it():
    parts = configured()
    client, _, status, _, _ = parts
    status["peak_periods"] = [
        {"start": (NOW + timedelta(minutes=31)).isoformat(), "zone_minutes": [30]}
    ]

    assert run(parts)["mode"] == "automatic"
    assert client.writes == [("hold", "climate.room", 20, 32)]


def test_manual_hold_is_preserved_after_restart_and_pauses_reacquisition():
    parts = configured()
    client, settings, status, observed, journal = parts
    run(parts)
    at = NOW + timedelta(minutes=4)
    report(client, at, hold=21, minutes=45)
    assert run(parts, at)["mode"] == "limited"
    assert journal["manual_until"]["climate.room"]
    assert not journal["holds"]
    at += timedelta(minutes=5)
    report(client, at)
    assert run(parts, at)["mode"] == "limited"
    assert len(client.writes) == 1
    settings["mode"] = "shadow"
    assert run(parts, at)["mode"] == "shadow"


@pytest.mark.parametrize(
    ("signal", "value"),
    [
        ("binary_sensor.defrost", "on"),
        ("binary_sensor.defrost", "unavailable"),
        ("sensor.mode", "Legionella Prevention"),
        ("sensor.mode", "Hot Water"),
    ],
)
def test_protected_plant_never_gets_automatic_commands(signal, value):
    parts = configured()
    parts[0].current[signal]["state"] = value
    assert run(parts)["mode"] == "waiting"
    assert not parts[0].writes


def test_ftc_unchanged_flags_are_valid_with_a_recent_temperature_heartbeat():
    parts = configured()
    client = parts[0]
    client.current["binary_sensor.defrost"]["last_reported"] = (
        NOW - timedelta(hours=7)
    ).isoformat()
    assert run(parts)["mode"] == "automatic"
    assert len(client.writes) == 1


def add_flow(parts, target=35):
    client, settings, status, _, _ = parts
    settings["flow"] = {
        "enabled": True,
        "live": True,
        "reference_entity": "climate.shared_flow",
        "mode_entity": "select.ftc_mode",
        "min_c": 25,
        "max_c": 40,
        "min_hold_minutes": 30,
        "max_change_c_per_hour": 4,
    }
    client.current["select.ftc_mode"] = {
        "state": "Heat Flow Temperature",
        "last_reported": NOW.isoformat(),
    }
    client.current["climate.shared_flow"] = {
        "state": "heat",
        "last_reported": NOW.isoformat(),
        "attributes": {
            "temperature": 33,
            "min_temp": 5,
            "max_temp": 60,
            "target_temp_step": 0.1,
            "temperature_unit": "°C",
        },
    }
    client.current["sensor.mode"]["state"] = "Off"
    client.current["binary_sensor.compressor"]["state"] = "off"
    status.update(
        flow={"status": "estimated", "schedule_c": [target]}, demand=[[False]]
    )


def test_shared_flow_is_one_guarded_actuator_and_restores_after_plan_expires():
    parts = configured()
    client, settings, _, _, journal = parts
    add_flow(parts)
    run(parts)
    assert client.writes[0] == ("climate.shared_flow", 35)
    assert journal["flow"]["original"] == 33
    at = NOW + timedelta(minutes=4)
    report(client, at)
    client.current["climate.shared_flow"]["attributes"]["temperature"] = 35
    run(parts, at)
    assert journal["flow"]["observed"]
    run(parts, at)
    assert client.writes.count(("climate.shared_flow", 35)) == 1

    at = NOW + timedelta(minutes=31)
    report(client, at)
    result = recover_live(client, settings, journal, at, lambda _: None)
    assert result["mode"] == "recovery_pending"
    assert client.writes[-1] == ("climate.shared_flow", 33)
    client.current["climate.shared_flow"]["attributes"]["temperature"] = 33
    recover_live(client, settings, journal, at, lambda _: None)
    assert not journal.get("flow")


@pytest.mark.parametrize("driver", ["weather curve", "rate", "compressor"])
def test_ineligible_flow_write_uses_native_target(driver):
    parts = configured()
    client = parts[0]
    add_flow(parts, target=36 if driver == "rate" else 35)
    if driver == "weather curve":
        client.current["select.ftc_mode"]["state"] = "Heat Compensation Curve"
    if driver == "compressor":
        client.current["binary_sensor.compressor"]["state"] = "on"
    run(parts)
    assert all("climate.shared_flow" not in call for call in client.writes)


def add_water(parts):
    client, settings, status, _, _ = parts
    settings["dhw"] = {
        "enabled": True,
        "temperature_entity": "sensor.tank",
        "setpoint_entity": "sensor.tank_target",
        "restart_drop_entity": "sensor.drop",
        "prohibit_entity": "binary_sensor.prohibit",
        "request_entity": "switch.regular",
        "request_max_c": 53,
    }
    for entity, value in (
        ("sensor.tank", "38"),
        ("sensor.tank_target", "46"),
        ("sensor.drop", "6"),
        ("binary_sensor.prohibit", "off"),
        ("switch.regular", "off"),
    ):
        client.current[entity] = {"state": value, "last_reported": NOW.isoformat()}
    status.update(demand=[[True]], dhw={"active": [True]})


def test_dhw_waits_for_space_relay_and_compressor_readback_and_never_bypasses_permit():
    parts = configured(demand="on")
    client, _, status, observed, journal = parts
    add_flow(parts)
    add_water(parts)
    client.current["binary_sensor.compressor"]["state"] = "on"
    client.current["binary_sensor.prohibit"]["state"] = "on"
    assert run(parts)["mode"] == "waiting"
    assert not client.writes

    client.current["binary_sensor.prohibit"]["state"] = "off"
    assert "compressor to stop" in run(parts)["reason"]
    assert client.writes == [("hold", "climate.room", 19, 32)]
    at = NOW + timedelta(minutes=3)
    report(client, at, hold=19, minutes=29)
    observed["demands"]["Room"] = False
    assert "compressor to stop" in run(parts, at)["reason"]
    client.current["binary_sensor.compressor"]["state"] = "off"
    assert "Regular DHW requested" in run(parts, at)["reason"]
    assert client.writes[-1] == ("water", "switch.regular")
    assert len(client.writes) == 2
    assert "clear or confirm" in run(parts, at)["reason"]

    client.current["sensor.mode"]["state"] = "Hot Water"
    status["demand"] = [[True]]
    status["dhw"]["active"] = [False]
    assert "running hot water" in run(parts, at)["reason"]
    assert journal["dhw_request"]["observed"]
    assert len(client.writes) == 2


def test_dhw_refuses_mixed_plant_plan_and_an_excessive_temporary_setpoint():
    parts = configured()
    client, _, status, _, _ = parts
    add_water(parts)
    status["heat"] = [[1.0]]
    assert "conflicting" in run(parts)["reason"]
    status["heat"] = [[0.0]]
    client.current["sensor.drop"]["state"] = "10"
    assert "safe setpoint" in run(parts)["reason"]
    assert not client.writes


def test_automatic_runtime_uses_persisted_validated_model_and_real_solver(
    tmp_path, monkeypatch
):
    from dataclasses import asdict

    from heatpump.model import ZoneModel
    from heatpump.runtime import Runtime

    parts = configured()
    client, settings, _, _, journal = parts
    settings.update(horizon_hours=3, plan_minutes=30)
    settings["zones"][0]["min_off"] = 0
    settings["inputs"]["weather"] = "weather.home"
    settings["inputs"]["tariff_schedule"] = [
        {"start": "00:00", "end": "12:00", "price": 0.2},
        {"start": "12:00", "end": "00:00", "price": 0.2},
    ]
    client.forecast = lambda _: [
        {"datetime": (NOW + timedelta(hours=index)).isoformat(), "temperature": 6}
        for index in range(4)
    ]
    monkeypatch.setattr("heatpump.runtime.now_utc", lambda: NOW)
    app = Runtime(tmp_path, client, settings, automatic=True)
    app.write("settings", app.settings)
    app.write(
        "model",
        {
            "signature": app.signature(app.settings),
            "trained_at": NOW.isoformat(),
            "models": [
                asdict(ZoneModel(loss=0.05, gain=0.4, retention=0, coupling=(0,)))
            ],
            "storage": [0],
            "ready": True,
            "heat_allocation_kw": [3],
        },
    )
    app = Runtime(tmp_path, client, None, automatic=True)
    app.journal = journal
    app.tick()
    result = app.snapshot()["status"]
    assert result["status"] == "optimal", result
    assert result["control"]["mode"] == "automatic", result["control"]
    assert result["heat"][0] == [3]
    assert {round(row[0], 6) for row in result["heat"]} <= {0, 3}
    assert client.writes == [("hold", "climate.room", 20, 32)]
    assert app.read("control", {})["holds"]["climate.room"]["expected"] == 20


def deferral_case():
    parts = configured()
    client, settings, status, _, _ = parts
    add_water(parts)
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
    status["dhw"].update(active=[False], predicted_temperature=[39.5])
    return parts


def test_prohibit_is_locally_timed_and_released_before_dhw_request():
    parts = deferral_case()
    client, _, status, _, journal = parts
    status["demand"] = [[False]]
    client.current["climate.room"]["attributes"]["temperature"] = 18
    client.current["sensor.mode"]["state"] = "Off"
    client.current["binary_sensor.compressor"]["state"] = "off"
    run(parts)
    assert ("esphome.ftc_deferral", 600) in client.writes
    assert journal["dhw_deferral"]
    client.current["binary_sensor.deferral"]["state"] = "on"
    client.current["binary_sensor.prohibit"]["state"] = "on"

    status["dhw"]["active"] = [True]
    result = run(parts, NOW + timedelta(minutes=2))
    assert "release" in result["reason"]
    assert client.writes[-1] == ("esphome.ftc_deferral", 0)
    assert ("water", "switch.regular") not in client.writes

    client.current["binary_sensor.deferral"]["state"] = "off"
    client.current["binary_sensor.prohibit"]["state"] = "off"
    at = NOW + timedelta(minutes=3)
    for entity in ("binary_sensor.deferral", "binary_sensor.prohibit"):
        client.current[entity].update(
            last_changed=at.isoformat(),
            last_updated=at.isoformat(),
            last_reported=at.isoformat(),
        )
    run(parts, at)
    assert "dhw_deferral" not in journal


def test_runtime_can_leave_automatic_after_owned_deferral_ends_with_manual_prohibit(
    tmp_path, monkeypatch
):
    from heatpump.runtime import Runtime

    client, settings, _, _, _ = deferral_case()
    settings["plan_minutes"] = 30
    settings["inputs"]["weather"] = "weather.home"
    monkeypatch.setattr("heatpump.runtime.now_utc", lambda: NOW)
    client.current["binary_sensor.deferral"].update(
        last_changed=NOW.isoformat(), last_updated=NOW.isoformat()
    )
    client.current["binary_sensor.prohibit"]["state"] = "on"
    app = Runtime(tmp_path, client, settings, automatic=True)
    issued = (NOW - timedelta(minutes=15)).isoformat()
    app.save_control(
        {
            "dhw_deferral": {
                "service": "esphome.ftc_deferral",
                "requested": issued,
            }
        }
    )

    app.configure(settings | {"mode": "shadow"})

    assert app.settings["mode"] == "shadow"
    assert not app.journal.get("dhw_deferral")
    assert client.current["binary_sensor.prohibit"]["state"] == "on"
    assert not client.writes


def test_runtime_can_disarm_while_device_watchdog_finishes_a_pending_release(
    tmp_path, monkeypatch
):
    from heatpump.runtime import Runtime

    client, settings, _, _, _ = deferral_case()
    settings["plan_minutes"] = 30
    settings["inputs"]["weather"] = "weather.home"
    monkeypatch.setattr("heatpump.runtime.now_utc", lambda: NOW)
    client.current["binary_sensor.deferral"]["state"] = "on"
    client.current["binary_sensor.prohibit"]["state"] = "on"
    app = Runtime(tmp_path, client, settings, automatic=True)
    app.save_control(
        {
            "dhw_deferral": {
                "service": "esphome.ftc_deferral",
                "requested": (NOW - timedelta(minutes=1)).isoformat(),
            }
        }
    )

    app.configure(settings | {"mode": "shadow"})

    assert app.settings["mode"] == "shadow"
    assert app.journal["dhw_deferral"]["releasing"]
    assert client.writes == [("esphome.ftc_deferral", 0)]


@pytest.mark.parametrize(
    ("risk", "changes"),
    [
        ("low tank", {"sensor.tank": "38"}),
        ("unknown watchdog", {"binary_sensor.deferral": "unavailable"}),
        ("external prohibit", {"binary_sensor.prohibit": "on"}),
    ],
)
def test_dhw_deferral_requires_a_warm_tank_and_its_own_permit(risk, changes):
    parts = deferral_case()
    client = parts[0]
    for entity, value in changes.items():
        client.current[entity]["state"] = value
    run(parts)
    assert not any(write[0] == "esphome.ftc_deferral" for write in client.writes), risk


def test_dhw_deferral_stays_out_of_hygiene_windows_and_releases_on_bad_plan():
    parts = deferral_case()
    client, settings, status, _, journal = parts
    settings["dhw"]["protected_windows"] = [{"start": "12:05", "end": "14:00"}]
    run(parts)
    assert ("esphome.ftc_deferral", 600) not in client.writes
    settings["dhw"]["protected_windows"] = [{"start": "13:00", "end": "14:00"}]
    run(parts)
    assert ("esphome.ftc_deferral", 600) in client.writes

    client.current["binary_sensor.deferral"]["state"] = "on"
    client.current["binary_sensor.prohibit"]["state"] = "on"
    status["status"] = "timeout"
    run(parts, NOW + timedelta(minutes=1))
    assert client.writes[-1] == ("esphome.ftc_deferral", 0)
    assert journal["dhw_deferral"]["releasing"]


def test_shadow_never_touches_prohibit():
    parts = deferral_case()
    client, settings, _, _, _ = parts
    settings["mode"] = "shadow"
    assert run(parts)["mode"] == "shadow"
    assert not client.writes


def test_enabled_dhw_automation_blocks_deferral():
    parts = deferral_case()
    client, settings, _, _, _ = parts
    entity = "automation.old_cosy_schedule"
    settings["dhw"]["deferral"]["conflicting_automations"] = [entity]
    client.current[entity] = {"state": "on"}
    assert "existing hot-water automation" in run(parts)["reason"]
    assert not any(write[0] == "esphome.ftc_deferral" for write in client.writes)
