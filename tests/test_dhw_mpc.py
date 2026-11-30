from math import isclose

from test_mpc import call


def base_dhw(**updates):
    value = {
        "current": 45.0,
        "target": 50.0,
        "minimum": 40.0,
        "capacity_kwh_c": 3.0,
        "loss": 0.0,
        "ambient": 20.0,
        "draw_kwh": [0.0, 0.0],
        "kw": 3.0,
        "cop": [3.0, 3.0],
        "blocked": [False, False],
    }
    value.update(updates)
    return value


def test_dhw_uses_lower_tariff_slot_and_shared_valve():
    result = call(
        terminal_weight=0.1,
        dhw=base_dhw(minimum=45.5),
        price=[0.1, 0.8],
        low=[[18], [18]],
        outdoor=[18, 18],
    )
    assert result["status"] in ("optimal", "feasible_limit")
    assert result["dhw"]["active"][0]
    assert not result["dhw"]["active"][1]
    assert all(sum(row) == 0 for row in result["heat"])
    assert (
        result["baseline_comparison"]
        == "space_only_baseline_not_comparable_to_joint_cost"
    )


def test_draw_shortfall_is_reported_and_recovery_heats():
    result = call(dhw=base_dhw(current=45, draw_kwh=[24, 0]), price=[0.1, 0.1])
    assert result["dhw"]["predicted_temperature"][0] < 40
    assert result["dhw"]["reserve_shortfall"][0] > 0
    assert result["dhw"]["heat"][1] > 0


def test_blocked_hygiene_slot_reserves_plant_and_disables_dhw():
    result = call(
        dhw=base_dhw(blocked=[True, False]), low=[[18], [18]], outdoor=[18, 18]
    )
    assert not result["dhw"]["active"][0]
    assert result["heat"][0][0] == 0


def test_omitted_dhw_preserves_space_only_result_shape():
    result = call()
    assert "dhw" not in result
    assert "baseline_scope" not in result


def test_large_draw_reports_unserved_water_at_physical_floor():
    result = call(dhw=base_dhw(capacity_kwh_c=0.2, draw_kwh=[40, 0]))
    assert result["dhw"]["unmet_draw_kwh"] > 20
    assert min(result["dhw"]["predicted_temperature"]) >= 7.999


def test_active_cylinder_uses_plant_exclusively_while_room_calls_for_heat():
    result = call(
        dhw=base_dhw(minimum=45.5, active=True),
        initial_on=[True],
        elapsed=[0],
    )
    assert result["status"] == "optimal"
    assert result["dhw"]["heat"][0] > 0
    assert result["demand"][0][0]
    assert result["heat"][0][0] == 0
    assert result["heat"][1][0] > 0
    assert result["dhw"]["heat"][1] == 0


def test_live_regular_dhw_finishes_cycle_before_returning_to_space_heating():
    result = call(
        dhw=base_dhw(
            current=45, minimum=45.5, target=47, capacity_kwh_c=1.5, regular_cycle=True
        ),
        price=[0.1, 0.8],
        low=[[18], [18]],
        outdoor=[18, 18],
        on_off=True,
    )
    assert result["status"] == "optimal"
    assert result["dhw"]["active"] == [True, True]
    assert result["dhw"]["predicted_temperature"][-1] >= 46.5 - 1e-6
    assert all(abs(sum(row)) < 1e-6 for row in result["heat"])


def test_peak_guard_blocks_a_new_start_and_preserves_an_active_cycle():
    args = {"price": [0.43, 0.14], "low": [[18], [18]], "outdoor": [18, 18]}
    tank = base_dhw(minimum=45.4, avoid_peak_starts=[True, False])
    waiting = call(dhw=tank, **args)
    assert waiting["dhw"]["active"] == [False, True]
    running = call(dhw=tank | {"active": True}, **args)
    assert running["dhw"]["active"][0]


def test_diagnostic_infeasible_room_preserves_cylinder_reserve_when_possible():
    result = call(
        outdoor=[0, 0],
        absolute=[22.0],
        low=[22.0],
        allow_floor_relaxation=True,
        dhw=base_dhw(current=39.8, target=41, capacity_kwh_c=0.2, regular_cycle=True),
    )
    assert result["status"] == "absolute_minimum_unreachable"
    assert result["dhw"]["active"][0]
    assert result["dhw"]["reserve_degree_hours"] < 1e-6


def test_emergency_peak_budget_preserves_achievable_dhw_service():
    result = call(
        absolute=[18],
        low=[18],
        space_peak_fraction=[1, 1],
        dhw=base_dhw(current=40.05, loss=0.002),
    )
    assert result["status"] == "optimal"
    assert result["peak_space_needed"]
    assert result["heat"][0][0] > 3
    assert result["heat"][1][0] == 0
    assert result["dhw"]["heat"][1] > 0
    assert result["dhw"]["reserve_degree_hours"] < 1e-6


def test_serviceable_draw_cannot_be_rejected_to_preserve_future_reserve():
    count = 24
    result = call(
        outdoor=[18] * count,
        solar=0,
        price=0.2,
        cop=3,
        low=[18],
        high=[22],
        absolute=[17],
        space_peak_fraction=[1] * count,
        dhw=base_dhw(
            current=40,
            target=45,
            capacity_kwh_c=0.1,
            kw=0.2,
            draw_kwh=[0.2] + [0] * (count - 1),
            blocked=[False] + [True] * (count - 1),
            cop=[3] * count,
        ),
    )
    assert result["status"] == "optimal"
    assert result["dhw"]["unmet_draw_kwh"] == 0
    assert isclose(result["dhw"]["predicted_temperature"][-1], 39)
