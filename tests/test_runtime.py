import json
import socket
from datetime import UTC, datetime, timedelta
from http.client import HTTPResponse
from threading import Thread

import numpy as np
import pytest

from heatpump.__main__ import dashboard_handler
from heatpump.coordinator import make_plan
from heatpump.providers import timestamp
from heatpump.runtime import Runtime
from heatpump.simulation import Simulation, demo_settings


@pytest.fixture(scope="module")
def simulated():
    return Simulation(now=datetime(2026, 11, 28, 1, 25, tzinfo=UTC))


def test_rolling_two_zone_plan_and_restart(tmp_path, simulated, monkeypatch):
    now = simulated.anchor
    monkeypatch.setattr("heatpump.runtime.now_utc", lambda: now)
    app = Runtime(tmp_path, simulated, demo_settings() | {"snapshot_days": 7})
    app.tick()
    actual = app.snapshot()["status"]
    assert actual["status"] in ("optimal", "feasible_limit")
    assert not actual["model"]["ready"]
    assert not actual["model"]["control_ready"]
    assert actual["model"]["metrics"]["zones"][1]["holdout_solo_episodes"] == 3
    assert len(actual["times"]) == 48
    assert len(actual["rooms"][0]) == 2
    assert np.all(np.asarray(actual["heat"]).sum(axis=1) <= 5.00001)
    assert actual["cost"] > 0
    assert actual["baseline"]["cost"] > 0
    assert actual["weather_source"] == "weather forecast"
    assert actual["next_actions"]
    changed = demo_settings() | {"snapshot_days": 7}
    changed["zones"][0]["rooms"][0]["target"] = 20.6
    app.configure(changed)
    restarted = Runtime(tmp_path, simulated, None)
    assert restarted.settings["zones"][0]["rooms"][0]["target"] == 20.6
    assert restarted.model["metrics"] == actual["model"]["metrics"]
    assert not restarted.model["ready"]
    app.trigger("reset")
    assert app.read("model", None) == {}


def test_restart_recovers_only_contiguous_thermostat_demand(tmp_path, simulated):
    settings = demo_settings()
    settings["zones"] = [settings["zones"][0]]
    zone = settings["zones"][0]
    entity = zone.get("demand") or zone["climate"]
    now = simulated.anchor
    app = Runtime(tmp_path, simulated, settings)

    for minutes, active in [
        (35, True),
        (25, True),
        (20, True),
        (15, False),
        (10, True),
        (5, True),
    ]:
        at = now - timedelta(minutes=minutes)
        app.sensor_history.record(
            at,
            {
                entity: {
                    "state": "on" if active else "off",
                    "last_updated": at.isoformat(),
                    "attributes": {"hvac_action": "heating" if active else "idle"},
                }
            },
            [entity],
            days=7,
        )

    observed = app.recent_demands(settings, now, 5)
    assert observed["demands"] == {zone["name"]: True}
    assert timestamp(observed["demand_since"][zone["name"]]) == now - timedelta(
        minutes=10
    )
    assert app.recent_demands(settings, now + timedelta(minutes=10), 5)["demands"] == {}


def issue(handler, method, path, body=None, host="localhost"):
    client, server = socket.socketpair()
    thread = Thread(target=handler, args=(server, ("local", 0), None), daemon=True)
    thread.start()
    try:
        payload = b"" if body is None else json.dumps(body).encode()
        headers = (
            f"{method} {path} HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\n"
            f"Content-Length: {len(payload)}\r\nConnection: close\r\n\r\n"
        )
        client.sendall(headers.encode() + payload)
        response = HTTPResponse(client)
        response.begin()
        return response.status, response.read()
    finally:
        client.close()
        thread.join(2)
        server.close()


def test_dashboard_http_and_configuration(tmp_path, simulated):
    app = Runtime(tmp_path, simulated, demo_settings())
    handler = dashboard_handler(app, None)
    status, html = issue(handler, "GET", "/")
    assert status == 200 and b"Comfort settings" in html
    status, content = issue(handler, "GET", "/api/status")
    assert status == 200 and json.loads(content)["demo"]
    assert issue(handler, "GET", "/api/status", host="rebind.example")[0] == 403
    settings = demo_settings()
    settings["zones"][0]["rooms"][0]["target"] = 20.6
    assert issue(handler, "POST", "/api/settings", settings)[0] == 202
    persisted = app.read("settings", None)
    assert persisted["zones"][0]["rooms"][0]["target"] == 20.6
    settings["mode"] = "automatic"
    assert issue(handler, "POST", "/api/settings", settings)[0] == 400
    assert issue(handler, "GET", "/api/status")[0] == 200


def test_stale_room_degrades_and_missing_zone_or_tariff_fail_closed(simulated):
    states = simulated.states()
    now = simulated.anchor
    settings = demo_settings()
    states["sensor.lounge"]["last_reported"] = (now - timedelta(hours=10)).isoformat()
    output = make_plan(simulated, states, settings, {}, {}, now)
    assert output["status"] == "learning"
    assert output["rooms"][0][0]["source"] == "unavailable"
    assert output["thermostats"][0]["current"] is not None
    old = (now - timedelta(hours=10)).isoformat()
    states["sensor.living"]["last_reported"] = old
    states["climate.down"]["last_reported"] = old
    assert (
        make_plan(simulated, states, settings, {}, {}, now)["status"]
        == "data_unavailable"
    )
    states["climate.down"]["last_reported"] = now.isoformat()
    states["sensor.lounge"]["last_reported"] = now.isoformat()
    settings["inputs"].pop("price_entity")
    states.pop("event.tariff")
    assert (
        make_plan(simulated, states, settings, {}, {}, now)["status"]
        == "tariff_unavailable"
    )


def test_energy_totals_split_midnight_and_retain_cost_provenance(tmp_path, simulated):
    app = Runtime(tmp_path, simulated, demo_settings())
    before = timestamp("2026-11-28T23:58:00Z")
    previous = {
        "observed_at": before.isoformat(),
        "energy": {
            "mode": "space",
            "thermal_kw": 3.0,
            "electrical_kw": 1.5,
            "provenance": "measured_power",
            "price": 0.2,
            "band": "cheap",
        },
    }
    current = {"observed_at": (before + timedelta(minutes=5)).isoformat()}
    app.record_energy(previous, current, demo_settings())
    assert app.ledger["2026-11-28"]["space"]["thermal_kwh"] == pytest.approx(0.1)
    assert app.ledger["2026-11-29"]["space"]["cost"]["measured_power"] == pytest.approx(
        0.015
    )


def test_manual_suspend_never_writes(tmp_path, simulated):
    app = Runtime(tmp_path, simulated, demo_settings())
    settings = demo_settings()
    settings["mode"] = "override"
    app.configure(settings)
    app.tick()
    assert app.snapshot()["status"]["status"] == "override"
    assert not hasattr(simulated, "set_temperature")
