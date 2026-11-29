from datetime import UTC, datetime, timedelta

import numpy as np

from heatpump import coordinator
from heatpump.simulation import Simulation, demo_settings
from heatpump.ventilation import excluded_intervals

CONTACT = "binary_sensor.window"
START = datetime(2026, 11, 29, 0, 0, tzinfo=UTC)
STEP = timedelta(minutes=15)
FILTER = {"contacts": [CONTACT], "min_open_minutes": 10, "settle_minutes": 15}


def at(minutes):
    return START + timedelta(minutes=minutes)


def state(value, minutes):
    return {"state": value, "last_changed": at(minutes).isoformat()}


def test_opening_duration_uses_change_time_and_filters_through_recovery():
    snapshots = [
        (at(4), {CONTACT: state("on", 1)}),
        (at(9), {CONTACT: state("off", 6)}),  # Brief opening.
        (at(19), {CONTACT: state("on", 18)}),
        (at(24), {CONTACT: state("on", 18)}),  # Same opening, no new event.
        (at(34), {CONTACT: state("off", 32)}),
    ]
    mask = excluded_intervals({}, snapshots, START, 5, STEP, FILTER)
    assert mask == [False, True, True, True, False]


def test_recorder_and_new_snapshots_merge_a_long_opening():
    history = {CONTACT: [state("on", -240)]}
    snapshots = [(at(19), {CONTACT: state("off", 18)})]
    assert excluded_intervals(history, snapshots, START, 4, STEP, FILTER) == [
        True,
        True,
        True,
        False,
    ]


def test_training_masks_whole_intervals_without_removing_archive_data(monkeypatch):
    settings = demo_settings() | {"ventilation": FILTER, "step_minutes": 15}
    client = Simulation(now=START)
    states = client.states()
    snapshots = [
        (
            at(minutes),
            {
                entity: reading | {"last_reported": at(minutes).isoformat()}
                for entity, reading in states.items()
            },
        )
        for minutes in range(0, 76, 5)
    ]
    history = {CONTACT: [state("on", 19), state("off", 33)]}
    captured = []
    original_fit = coordinator.fit

    def observe(temperatures, outdoor, heat, *args, **kwargs):
        captured.append(heat)
        return original_fit(temperatures, outdoor, heat, *args, **kwargs)

    monkeypatch.setattr(coordinator, "fit", observe)
    model = coordinator.fit_history(
        history, START, at(75), settings, local_snapshots=snapshots
    )
    assert CONTACT in coordinator.relevant(settings)
    assert model["opening_filter"]["excluded_intervals"] == 3
    assert np.isfinite(captured[0][0]).all()
    assert np.isnan(captured[0][1:4]).all()
    assert np.isfinite(captured[0][4]).all()
    assert len(snapshots) == 16
