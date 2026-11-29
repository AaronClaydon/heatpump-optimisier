from dataclasses import dataclass

import numpy as np

from heatpump.mpc import plan


@dataclass
class ZoneModel:
    loss: float = 0.05
    gain: float = 0.4
    retention: float = 0.0
    coupling: tuple = (0.0,)
    solar: float = 0.0


def call(**kw):
    args = dict(
        models=[ZoneModel()],
        temps=[18.0],
        storage=[0.0],
        outdoor=[5.0, 5.0],
        solar=[0.0, 0.0],
        price=[0.2, 0.2],
        cop=[3.0, 3.0],
        low=[[19.0], [19.0]],
        high=[[22.0], [22.0]],
        absolute=[[5.0], [5.0]],
        zone_kw=[5.0],
        plant_kw=5.0,
        step_minutes=30,
        min_on=30,
        min_off=30,
        initial_on=[False],
        elapsed=[60],
    )
    args.update(kw)
    return plan(**args)


def test_plan_is_json_native_and_respects_comfort_and_capacity():
    p = call()
    assert p["status"] in ("optimal", "feasible_limit")
    assert np.asarray(p["heat"]).max() <= 5 + 1e-7
    assert np.asarray(p["temperature"]).shape == (2, 1)
    assert isinstance(p["demand"][0][0], bool)
    assert p["baseline"]["cost"] >= 0


def test_negative_tariff_can_heat_before_comfort_requires_it():
    p = call(price=[-1.0, 0.5], high=[[20.0], [20.0]])
    assert p["baseline"]["cost"] < 0
    assert p["cost"] is not None


def test_peak_block_defers_heat_even_when_comfort_target_will_be_missed():
    result = call(price=[0.50, 0.10], space_peak_fraction=[1, 0])

    assert result["status"] == "optimal"
    assert result["demand"] == [[False], [True]]
    assert result["heat"][0] == [0]
    assert result["comfort_degree_hours"] > 0
    assert result["absolute_degree_hours"] == 0


def test_peak_block_allows_current_minimum_run_but_no_extension():
    result = call(
        space_peak_fraction=[1, 1],
        initial_on=[True],
        min_on=60,
        elapsed=[35],
        on_off=True,
    )

    assert result["demand"] == [[True], [False]]
    assert result["heat"] == [[5], [0]]


def test_peak_heat_is_limited_to_what_the_room_floor_needs():
    result = call(
        absolute=[18],
        space_peak_fraction=[1, 0],
        allow_floor_relaxation=True,
    )

    assert result["status"] == "optimal"
    assert result["peak_space_needed"]
    assert np.isclose(result["heat"][0][0], 1.625, atol=1e-5)
    assert np.isclose(result["temperature"][0][0], 18)
    assert result["absolute_degree_hours"] == 0


def test_cost_uses_three_distinct_prices_when_preheating_is_possible():
    result = call(
        models=[ZoneModel(loss=0, gain=1)],
        temps=[19],
        outdoor=[5] * 3,
        solar=[0] * 3,
        price=[0.3, 0.12, 0.48],
        cop=[3] * 3,
        low=[[19], [19], [20]],
        high=[21],
        absolute=[17],
        space_peak_fraction=[0, 0, 1],
    )
    assert np.allclose(result["heat"], [[0], [1], [0]])
    assert np.isclose(result["cost"], 0.02)


def test_peak_heat_compensates_when_preheat_ceiling_is_too_low_to_coast():
    result = call(
        temps=[20],
        models=[ZoneModel(loss=0.1, gain=1)],
        low=[19],
        high=[20],
        absolute=[19],
        space_peak_fraction=[0, 1],
    )
    assert result["status"] == "optimal"
    assert result["peak_space_needed"]
    assert np.allclose(result["temperature"], [[20], [19]], atol=1e-5)
    assert np.allclose(result["heat"], [[1.5], [0.5]], atol=1e-5)


def test_hard_absolute_floor_reports_infeasible_when_unreachable():
    p = call(
        temps=[10],
        outdoor=[-50, -50],
        absolute=[[30], [30]],
        low=[[30], [30]],
        high=[[31], [31]],
        zone_kw=[0],
        plant_kw=0,
    )
    assert p["status"] == "infeasible"
    assert p["cost"] is None


def test_optional_floor_retry_is_explicitly_diagnostic():
    p = call(
        temps=[10],
        outdoor=[-50, -50],
        absolute=[[30], [30]],
        low=[[30], [30]],
        high=[[31], [31]],
        zone_kw=[0],
        plant_kw=0,
        allow_floor_relaxation=True,
    )
    assert p["status"] == "absolute_minimum_unreachable"
    assert p["cost"] is not None
    assert p["absolute_degree_hours"] > 0
    assert "hard-floor dispatch is infeasible" in p["explanation"]


def test_rejects_invalid_forecast_shapes():
    try:
        call(price=[0.2, 0.2, 0.2])
    except ValueError:
        pass
    else:
        raise AssertionError("expected invalid forecast shape")


def test_zone_specific_dwell_and_overlapping_soft_bounds():
    models = [ZoneModel(coupling=(0.0, 0.01)), ZoneModel(coupling=(0.01, 0.0))]
    p = plan(
        models=models,
        temps=[19, 18],
        storage=[20, 0],
        outdoor=[5, 5],
        solar=0,
        price=[0.2, 0.2],
        cop=3,
        low=[[20, 20], [20, 20]],
        high=[[19.5, 21], [19.5, 21]],
        absolute=[[5, 5], [5, 5]],
        zone_kw=[3, 3],
        plant_kw=4,
        step_minutes=30,
        min_on=[60, 30],
        min_off=[30, 60],
        initial_on=[True, False],
        elapsed=[0, 0],
        weights=[[1, 1], [1, 2]],
    )
    assert p["status"] in ("optimal", "feasible_limit")
    assert len(p["heat"]) == 2 and len(p["heat"][0]) == 2
    assert p["demand"][0][0] is True
    assert p["demand"][1][0] is True
    assert p["baseline"]["demand"][0][0] is True
    assert p["baseline"]["demand"][1][0] is True
    assert sum(p["heat"][0]) <= 4 + 1e-7
    assert p["explanation"].startswith("Optimal plan") or p["explanation"].startswith(
        "Feasible plan"
    )


def test_day_horizon_can_switch_on_and_keeps_absolute_floor():
    horizon = 48
    p = plan(
        models=[ZoneModel()],
        temps=[18],
        storage=[0],
        outdoor=[5] * horizon,
        solar=0,
        price=[0.2] * horizon,
        cop=3,
        low=[[19]] * horizon,
        high=[[22]] * horizon,
        absolute=[[5]] * horizon,
        zone_kw=[5],
        plant_kw=5,
        step_minutes=30,
        min_on=[60],
        min_off=[60],
        initial_on=[False],
        elapsed=[120],
        time_limit=5,
    )
    assert p["status"] in ("optimal", "feasible_limit")
    assert any(p["demand"][t][0] for t in range(horizon))
    assert min(row[0] for row in p["temperature"]) >= 5 - 1e-6


def test_underfloor_preheats_and_coasts_through_peak_tariff():
    from heatpump.model import ZoneModel as ThermalZone

    result = plan(
        [ThermalZone(0.025, 0.24, 0.65, (0.0,))],
        [20],
        [0],
        [7] * 16,
        [0] * 16,
        [0.1] * 6 + [0.7] * 5 + [0.2] * 5,
        [3] * 16,
        [19.6],
        [22],
        [17],
        [4],
        4,
        30,
        [30],
        [30],
        [False],
        [60],
    )
    assert result["status"] == "optimal"
    assert sum(row[0] for row in result["heat"][:6]) > 10
    assert sum(row[0] for row in result["heat"][6:11]) < 0.001
    assert min(row[0] for row in result["temperature"]) >= 19.6 - 1e-6
    assert max(row[0] for row in result["temperature"]) <= 22 + 1e-6
    assert result["cost"] < result["baseline"]["cost"]
