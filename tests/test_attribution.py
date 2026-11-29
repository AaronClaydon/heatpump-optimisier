from datetime import UTC, datetime, timedelta

import pytest

from heatpump.coordinator import update_observation, zone_heat_input
from heatpump.simulation import demo_settings

NOW = datetime(2026, 11, 28, 19, tzinfo=UTC)


def model():
    return {
        "trained_at": NOW.isoformat(),
        "models": [{"retention": 0.5}, {"retention": 0.5}],
        "storage": [0.0, 0.0],
        "storage_kw_bounds": [[0.0, 0.0], [0.0, 0.0]],
        "heat_allocation_kw": [4.0, 1.0],
    }


def test_direct_heat_attribution_only_allocates_known_space_heat():
    assert zone_heat_input("space", 5, [True, True], [4, 1], 7.5) == [4, 1]
    assert zone_heat_input("space", 5, [True, None], [4, 1], 7.5) is None
    assert zone_heat_input("space", None, [True, False], [4, 1], 7.5) is None
    assert zone_heat_input("space", 12, [True, False], [4, 1], 7.5) is None
    assert zone_heat_input("space", 5, [False, False], [4, 1], 7.5) is None
    assert zone_heat_input("dhw", 5, [True, True], [4, 1], 7.5) == [0, 0]


def test_live_storage_uses_the_learned_zone_heat_shares():
    previous = {
        "observed_at": NOW.isoformat(),
        "demands": {"Downstairs": True, "Upstairs": True},
        "energy": {"mode": "space", "thermal_kw": 5.0},
    }
    result = update_observation(
        {}, demo_settings(), model(), previous, NOW + timedelta(minutes=5)
    )
    fraction = 1 - 0.5 ** (5 / 30)
    assert result["storage"] == pytest.approx([4 * fraction, fraction])
    low, high = result["storage_kw_bounds"][0]
    assert low == pytest.approx(high)


def test_missing_input_and_restart_gap_widen_the_storage_range():
    settings = demo_settings()
    m = model() | {"storage": [2.0, 0.0], "storage_kw_bounds": [[2.0, 2.0], [0.0, 0.0]]}
    previous = {
        "observed_at": NOW.isoformat(),
        "energy": {"mode": "space", "thermal_kw": None},
        "demands": {"Downstairs": True, "Upstairs": False},
    }
    delayed = update_observation({}, settings, m, previous, NOW + timedelta(minutes=5))
    lo, hi = delayed["storage_kw_bounds"][0]
    assert lo < 2.0 < hi
    restarted = update_observation({}, settings, m, {}, NOW + timedelta(minutes=30))
    assert restarted["storage_kw_bounds"][0] == pytest.approx([1.0, 4.75])
