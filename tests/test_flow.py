import pytest
from test_dhw_mpc import base_dhw
from test_mpc import ZoneModel, call

from heatpump.flow import flow_scenarios


def options(zone_kw=None):
    return {
        "targets_c": [32, 36],
        "zone_kw": zone_kw or [[2], [5]],
        "cop": [[4, 2.5], [4, 2.5]],
    }


def test_low_flow_is_preferred_when_it_can_meet_comfort():
    result = call(flow=options(), low=[18])
    assert result["flow"]["planned_c"] == [32, 32]
    assert result["comfort_degree_hours"] == pytest.approx(0)
    assert result["space_electrical_kwh"] == pytest.approx(
        sum(row[0] for row in result["heat"]) * 0.5 / 4
    )


def test_high_flow_recovers_when_low_flow_cannot_deliver_enough():
    result = call(flow=options(), low=[19])
    assert result["flow"]["planned_c"][0] == 36
    assert result["heat"][0][0] > 2
    assert result["comfort_degree_hours"] == pytest.approx(0)


def test_emergency_peak_heat_uses_flow_dependent_cop():
    result = call(flow=options(), space_peak_fraction=[1, 0], absolute=[18])
    assert result["status"] == "optimal"
    assert result["peak_space_needed"]
    assert result["flow"]["planned_c"][0] == 32
    assert result["heat"][0][0] == pytest.approx(1.625, abs=1e-5)


def test_two_zones_cannot_draw_from_different_flow_targets():
    result = call(
        flow=options([[3, 2], [2, 5]]),
        models=[ZoneModel(coupling=(0.0, 0.0)), ZoneModel(coupling=(0.0, 0.0))],
        temps=[18, 18],
        storage=[0, 0],
        low=[18.2, 19],
        high=[22, 22],
        absolute=[10, 10],
        zone_kw=[3, 5],
        plant_kw=8,
        initial_on=[False, False],
        elapsed=[60, 60],
    )
    assert result["flow"]["planned_c"][0] == 36
    assert result["heat"][0][0] <= 2 + 1e-6
    assert result["heat"][0][1] > 2


def test_dhw_slot_has_no_space_heating_flow_target():
    result = call(flow=options(), dhw=base_dhw(active=True))
    assert result["dhw"]["heat"][0] > 0
    assert result["flow"]["planned_c"][0] is None
    assert result["heat"][0] == [0]
    assert result["flow"]["planned_c"][1] is not None
    assert result["cost"] == pytest.approx(result["space_cost"] + result["dhw"]["cost"])


def test_physical_tradeoff_uses_the_declared_single_reference_entity():
    entity = "climate.flow"
    state = {
        entity: {
            "state": "heat",
            "attributes": {
                "temperature": 34,
                "min_temp": 20,
                "max_temp": 45,
                "temperature_unit": "°C",
                "target_temp_step": 0.1,
            },
        }
    }
    bands, summary = flow_scenarios(
        {"reference_entity": entity},
        state,
        [20, 19],
        [7],
        [3],
        [3, 2],
        33,
    )
    assert summary["reference_c"] == 34
    assert bands["targets_c"] == [[34, 32, 36]]
    reference, lower, higher = bands["zone_kw"][0]
    assert lower[1] < reference[1] < higher[1]
    ref_cop, low_cop, high_cop = bands["cop"][0]
    assert low_cop > ref_cop > high_cop


def test_saved_installation_gets_a_joint_shadow_flow_plan(tmp_path, monkeypatch):
    from datetime import UTC, datetime

    from heatpump.runtime import Runtime
    from heatpump.settings import save_json
    from heatpump.simulation import Simulation, demo_settings

    now = datetime(2026, 11, 29, 0, tzinfo=UTC)
    entity = "climate.shared_flow"

    class WithFlow(Simulation):
        def states(self):
            return super().states() | {
                entity: {
                    "state": "heat",
                    "last_reported": now.isoformat(),
                    "attributes": {
                        "temperature": 34,
                        "min_temp": 20,
                        "max_temp": 45,
                        "temperature_unit": "°C",
                        "target_temp_step": 0.1,
                    },
                },
                "select.mode": {
                    "state": "Heat Compensation Curve",
                    "last_reported": now.isoformat(),
                },
            }

    monkeypatch.setattr("heatpump.runtime.now_utc", lambda: now)
    settings = demo_settings(include_dhw=True)
    save_json(tmp_path / "settings.json", settings)
    seeded = settings | {
        "flow": {
            "enabled": True,
            "reference_entity": entity,
            "mode_entity": "select.mode",
        }
    }
    app = Runtime(
        tmp_path, WithFlow(scenario="mild", now=now, include_dhw=True), seeded
    )
    app.tick()
    result = app.status
    assert result["mode"] == "shadow"
    assert result["flow"]["reference_c"] == 34
    assert result["flow"]["mode"] == "Heat Compensation Curve"
    assert result["flow"]["next"]["target_c"] in [32, 34, 36]
    assert any(result["dhw"]["active"])
    assert all(
        not water or target is None
        for water, target in zip(result["dhw"]["active"], result["flow"]["planned_c"])
    )
    assert result["electrical_kwh"] == pytest.approx(
        result["space_electrical_kwh"] + result["dhw"]["electrical_kwh"]
    )


def scenario_settings(**override):
    state = {
        "state": "heat",
        "attributes": {
            "temperature": 34,
            "min_temp": 20,
            "max_temp": 45,
            "temperature_unit": "°C",
            "target_temp_step": 1,
        },
    }
    inputs = {
        "reference_entity": "climate.flow",
        "mode_entity": "select.mode",
    } | override
    live = {"climate.flow": state, "select.mode": {"state": "Heat Compensation Curve"}}
    return inputs, live


def test_native_grid_reference_bounds_and_emitter_headroom():
    inputs, live = scenario_settings(offsets_c=[-0.3, 0, 0.3])
    result, diagnostics = flow_scenarios(inputs, live, [20], [4], [3], [3], None)
    assert result is None and "increment" in diagnostics["reason"]
    inputs["offsets_c"] = [-1.4, 0, 1.4]
    result, _ = flow_scenarios(inputs, live, [20], [4], [3], [3], None)
    assert result["targets_c"] == [[34, 33, 35]]
    result, diagnostics = flow_scenarios(
        inputs | {"min_c": 35}, live, [20], [4], [3], [3], None
    )
    assert result is None and "outside" in diagnostics["reason"]
    result, diagnostics = flow_scenarios(inputs, live, [32], [4], [3], [3], None)
    assert result is None and "close to room" in diagnostics["reason"]


def test_weather_curve_forms_a_distinct_moving_reference_comparator():
    from heatpump.flow import observed_weather_curve, reference_scenario

    curve = observed_weather_curve(
        [
            (outside, supply)
            for outside, supply in [(2, 38), (4, 36), (6, 34)]
            for _ in range(12)
        ]
    )
    inputs, live = scenario_settings()
    flow, diagnostics = flow_scenarios(
        inputs, live, [20], [2, 6], [3, 3], [3], None, learned_curve=curve
    )
    assert (
        diagnostics["reference_source"]
        == "Weather curve estimated from measured supply"
    )
    assert diagnostics["reference_schedule_c"] == [38, 34]
    fixed = reference_scenario(flow)
    assert fixed["targets_c"] == [[38], [34]]
    result = call(flow=fixed)
    assert result["flow"]["schedule_c"] == [38, 34]
    _, outside_span = flow_scenarios(
        inputs, live, [20], [-5, 6], [3, 3], [3], None, learned_curve=curve
    )
    assert "unverified" in outside_span["reference_source"]


def test_sustained_and_rate_limited_flow_do_not_schedule_instant_changes():
    fixed = call(flow=options() | {"sustained": True}, low=[[19], [18.9]])
    assert len(set(fixed["flow"]["schedule_c"])) == 1

    moving = call(
        flow=options() | {"max_step_c": 4, "initial_c": 32, "hold_steps": 2},
        outdoor=[18, 18],
        low=[[18], [19.85]],
    )
    assert moving["flow"]["schedule_c"] == [36, 36]
    assert moving["flow"]["planned_c"] == [None, 36]
    assert moving["heat"][0] == [0]


def test_moving_flow_can_hold_the_actual_controller_target_in_a_reserved_slot():
    inputs, live = scenario_settings(
        weather_curve=[[2, 38], [6, 36]],
        max_change_c_per_hour=4,
        min_hold_minutes=30,
    )
    flow, summary = flow_scenarios(inputs, live, [18], [2, 6], [3, 3], [4], 37.5)
    assert summary["actual_c"] == 37.5
    assert flow["initial_c"] == 34
    assert 34 in flow["targets_c"][0]

    solution = call(flow=flow, reserved_slots=[True, False], low=[17])
    assert solution["status"] == "optimal"
    assert solution["flow"]["schedule_c"][0] == 34
    assert solution["flow"]["planned_c"][0] is None


def test_negative_tariff_does_not_reward_unneeded_space_heat():
    result = call(
        flow=options(), temps=[18], low=[18], outdoor=[18, 18], price=[-0.3, -0.3]
    )
    assert result["flow"]["planned_c"] == [None, None]
    assert result["space_electrical_kwh"] == 0
    heated = call(flow=options(), price=[-0.3, -0.3])
    assert heated["space_electrical_kwh"] > 0
    assert heated["cost"] == pytest.approx(-0.3 * heated["space_electrical_kwh"])


def test_bad_flow_mode_config_does_not_reach_disk(tmp_path):
    from heatpump.runtime import Runtime
    from heatpump.simulation import demo_settings

    settings = demo_settings()
    app = Runtime(tmp_path, object(), settings)
    app.configure(settings)
    invalid = settings | {
        "flow": {"enabled": True, "reference_entity": "climate.flow", "mode_entity": []}
    }
    with pytest.raises(ValueError, match="operating mode"):
        app.configure(invalid)
    assert app.read("settings", {}) == settings


def test_diagnostic_flow_falls_back_without_publishing_an_action(monkeypatch):
    from datetime import UTC, datetime

    from heatpump.coordinator import fit_history, make_plan
    from heatpump.simulation import Simulation, demo_settings

    now = datetime(2026, 11, 29, 0, tzinfo=UTC)
    sim = Simulation(scenario="mild", now=now)
    settings = demo_settings() | {
        "horizon_hours": 3,
        "flow": {"enabled": True, "reference_entity": "climate.flow"},
    }
    states = sim.states()
    _, flow_states = scenario_settings()
    states["climate.flow"] = flow_states["climate.flow"] | {
        "last_reported": now.isoformat()
    }
    trained = fit_history({}, now, now, settings) | {"ready": True}
    outcomes = {"adaptive": "absolute_minimum_unreachable", "reference": "optimal"}
    calls = []

    def solve(*args, flow, time_limit, **options):
        calls.append((args, options))
        reference = len(flow["targets_c"][0]) == 1
        status = outcomes["reference" if reference else "adaptive"]
        hours = len(args[4])
        return {
            "status": status,
            "cost": 3.5 if reference else 3.0,
            "absolute_degree_hours": 4.0
            if status == "absolute_minimum_unreachable"
            else 0.0,
            "comfort_degree_hours": 0.0,
            "temperature": [[21, 20]] * hours,
            "heat": [[1, 1]] * hours,
            "flow": {"planned_c": [34 if reference else 36] * hours},
            "explanation": status,
        }

    monkeypatch.setattr("heatpump.coordinator.plan", solve)
    result = make_plan(sim, states, settings, trained, {}, now)
    assert calls[0] == calls[1]  # weather, comfort, DHW and building inputs match
    assert result["status"] == "optimal"
    assert result["flow"]["status"] == "reference_plan"
    assert result["flow"]["diagnostic_c"][0] == 36
    assert result["flow"]["diagnostic_floor_degree_hours"] == 4.0
    assert "next" not in result["flow"]

    outcomes["reference"] = "absolute_minimum_unreachable"
    result = make_plan(sim, states, settings, trained, {}, now)
    assert result["flow"]["status"] == "diagnostic"
    assert "next" not in result["flow"]
    assert result["next_actions"] == []

    outcomes.update(adaptive="optimal", reference="optimal")
    result = make_plan(sim, states, settings, trained, {}, now)
    assert result["flow"]["comparison"]["cost_difference"] == 0.5
    assert result["flow"]["next"]["target_c"] == 36

    for zone in settings["zones"]:
        zone["control"] = {"actuator": "heatmiser_hold"}
    result = make_plan(sim, states, settings, trained, {}, now)
    assert result["mode"] == "shadow"
    assert calls[-1][1]["on_off"] is True
