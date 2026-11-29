from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from heatpump.coordinator import make_plan
from heatpump.dhw import learn_cylinder, prepare_cylinder, read_cylinder
from heatpump.providers import energy
from heatpump.runtime import Runtime
from heatpump.simulation import Simulation, demo_settings

NOW = datetime(2026, 11, 28, 1, 25, tzinfo=UTC)


def test_joint_runtime_and_disconnected_cylinder(tmp_path, monkeypatch):
    monkeypatch.setattr("heatpump.runtime.now_utc", lambda: NOW)
    demo = Simulation(now=NOW, include_dhw=True)
    settings = demo_settings(include_dhw=True)
    app = Runtime(tmp_path, demo, settings)
    app.tick()
    result = app.status
    tank = result["dhw"]
    assert result["baseline_scope"] == "space_only"
    assert len(tank["predicted_temperature"]) == 48
    assert tank["target"] == 46
    assert tank["cost"] > 0
    assert result["cost"] == pytest.approx(result["space_cost"] + tank["cost"])
    assert result["electrical_kwh"] == pytest.approx(
        result["space_electrical_kwh"] + tank["electrical_kwh"]
    )
    assert np.asarray(result["heat"])[tank["active"]].sum() < 0.001
    assert not hasattr(demo, "set_temperature")
    states = demo.states()
    states["sensor.cylinder"]["state"] = "unavailable"
    states["sensor.mode"]["state"] = "DHW"
    fallback = make_plan(demo, states, settings, app.model, app.observed, NOW)
    assert fallback["dhw"]["status"] == "data_unavailable"
    assert fallback.get("cost") is not None
    assert "baseline_scope" not in fallback
    assert fallback["plant_reserved"][0] is True
    assert sum(fallback["heat"][0]) == pytest.approx(0.0)
    assert sum(map(sum, fallback["heat"][1:])) > 0


def test_configured_draw_uses_first_fold_and_protects_both_folds():
    config = {
        "enabled": True,
        "draws": [{"time": "01:30", "kwh": 1.5}],
        "protected_windows": [{"start": "01:00", "end": "02:00", "days": ["sun"]}],
    }
    reading = {
        "current": 45,
        "target": 46,
        "minimum": 40,
        "hygiene_active": False,
        "active": False,
    }
    starts = [datetime(2026, 10, 25, hour, tzinfo=UTC) for hour in (0, 1, 2)]
    model, _ = prepare_cylinder(
        reading, config, {}, starts, [6, 6, 6], 60, "Europe/London", 5, "shadow"
    )
    assert model["draw_kwh"] == [1.5, 0, 0]
    assert model["blocked"] == [True, True, False]


def test_hygiene_status_protects_cylinder_and_keeps_normal_model_target():
    config = {
        "enabled": True,
        "temperature_entity": "sensor.cylinder",
        "setpoint_entity": "sensor.target",
        "target_c": 46,
    }
    states = {
        "sensor.cylinder": {"state": "56"},
        "sensor.target": {"state": "60"},
        "sensor.mode": {"state": "Legionella Prevention"},
    }
    plant = energy(states, {"mode": "sensor.mode"})
    reading = read_cylinder(states, states, config, plant["mode"])
    assert reading["current"] == 56
    assert reading["target"] == 46
    assert reading["hygiene_active"]
    starts = [NOW + timedelta(minutes=30 * step) for step in range(3)]
    model, _ = prepare_cylinder(
        reading, config, {}, starts, [4] * 3, 30, "Europe/London", 5, "shadow"
    )
    assert model["blocked"] == [True, True, False]
    paused, advisory = prepare_cylinder(
        reading, config, {}, starts, [4] * 3, 30, "Europe/London", 5, "automatic"
    )
    assert paused is None and advisory["status"] == "advisory_paused"


@pytest.mark.parametrize(
    ("current", "next_price", "avoid"),
    [(45, 0.28, True), (40.5, 0.28, False), (45, 0.50, False)],
)
def test_managed_shadow_cycle_waits_through_peak_only_when_warm_and_cheaper_after(
    current, next_price, avoid
):
    starts = [NOW + timedelta(minutes=30 * i) for i in range(3)]
    reading = {
        "current": current,
        "target": 46,
        "minimum": 40,
        "active": False,
        "hygiene_active": False,
        "existing_schedule_prohibits": True,
    }
    model, summary = prepare_cylinder(
        reading,
        {"enabled": True, "request_entity": "button.hot_water"},
        {},
        starts,
        [7] * 3,
        30,
        "Europe/London",
        5,
        "shadow",
        peak_windows=[(starts[0], starts[1] + timedelta(minutes=5))],
        prices=[0.43, 0.37, next_price],
    )
    assert model["regular_cycle"]
    assert model["request_blocked_first"]
    assert model["avoid_peak_starts"] == [avoid, avoid, False]
    assert summary["coasting_through_peak"] is avoid


def test_learning_distinguishes_draws_from_heating_and_cooling():
    starts = datetime(2026, 11, 22, tzinfo=UTC)
    samples = []
    for index in range(6 * 24 * 12 + 1):
        at = starts + timedelta(minutes=5 * index)
        hour = at.hour + at.minute / 60
        recovery = 13 <= hour < 13.5
        temp = 44 - (hour * 0.1) - (5 if 7 <= hour < 13 else 0)
        if recovery:
            temp -= (13.5 - hour) * 10
        samples.append(
            (at, temp, "dhw" if recovery else "idle", 3.5 if recovery else 0.0, None)
        )
    fit = learn_cylinder(samples, {"volume_litres": 190}, "Europe/London", 5)
    assert fit["draw_events"] >= 5
    assert len(fit["hourly_draw_kwh"]) == 24
    assert fit["hourly_draw_kwh"][6] > 0.5
    assert fit["hourly_draw_kwh"][13] == 0
