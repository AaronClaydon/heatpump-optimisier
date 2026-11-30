from datetime import UTC, datetime, timedelta

import pytest

from heatpump.coordinator import fit_history, update_observation, zone_heat_input
from heatpump.simulation import Simulation, demo_settings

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


def test_call_delivery_counts_compressor_idle_and_defrost_time():
    sample = Simulation(now=NOW).states()
    snapshots = []
    for i in range(37):
        at = NOW + timedelta(minutes=5 * i)
        mode = ("Heating", "Idle", "Defrost", "Heating", "Idle", "Idle")[i % 6]
        values = {
            "binary_sensor.up": "on",
            "binary_sensor.down": "off",
            "sensor.mode": mode,
            "binary_sensor.compressor": "off" if mode == "Idle" else "on",
            "binary_sensor.defrost": "on" if mode == "Defrost" else "off",
            "sensor.feed": 32 if mode == "Heating" else 27,
            "sensor.return": 29,
            "sensor.flow": 9,
        }
        states = {
            entity: state
            | {
                "state": str(values.get(entity, state["state"])),
                "last_reported": at.isoformat(),
                "last_updated": at.isoformat(),
            }
            for entity, state in sample.items()
        }
        snapshots.append((at, states))
    trained = fit_history(
        {}, NOW, snapshots[-1][0], demo_settings(), local_snapshots=snapshots
    )
    assert trained["call_delivery_learned"] == [False, True]
    assert trained["heat_allocation_kw"][1] == pytest.approx(1.8819)
    assert trained["call_delivery_kw"][1] == pytest.approx(0.6273)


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
