from datetime import UTC, datetime, timedelta

from heatpump import runtime
from heatpump.coordinator import aligned, relevant
from heatpump.runtime import Runtime
from heatpump.simulation import Simulation, demo_settings
from heatpump.snapshots import SnapshotStore

NOW = datetime(2026, 11, 28, 1, 25, tzinfo=UTC)


def test_default_training_sees_snapshots_older_than_a_week(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "now_utc", lambda: NOW)
    settings = demo_settings() | {"recorder_bootstrap": False}
    settings.pop("history_days")
    demo = Simulation(now=NOW)
    app = Runtime(tmp_path, demo, settings)
    for days in (15, 8):
        at = NOW - timedelta(days=days)
        app.sensor_history.record(at, {}, [], days=60)
    original_fit = runtime.fit_history
    windows = []

    def observe_window(history, start, end, settings, *, local_snapshots):
        windows.append((start, [at for at, _ in local_snapshots]))
        return original_fit(
            history, start, end, settings, local_snapshots=local_snapshots
        )

    monkeypatch.setattr(runtime, "fit_history", observe_window)
    app.tick()
    assert app.snapshot()["sensor_history"]["retention_days"] == 14
    assert windows == [(NOW - timedelta(days=14), [NOW - timedelta(days=8), NOW])]
    assert len(app.sensor_history.load(NOW - timedelta(days=30), NOW)) == 2


def test_snapshot_retention_and_restart_keep_only_selected_telemetry(tmp_path):
    database = tmp_path / "sensors.sqlite3"
    store = SnapshotStore(database)
    states = {
        "sensor.room": {
            "state": "20",
            "last_reported": NOW.isoformat(),
            "attributes": {"unit_of_measurement": "°C", "friendly_name": "Bedroom"},
        },
        "sensor.unrelated": {"state": "present"},
    }
    store.record(NOW - timedelta(days=8), states, ["sensor.room"], days=7)
    summary = store.record(NOW, states, ["sensor.room"], days=7)
    assert summary["count"] == 1
    ((at, snapshot),) = SnapshotStore(database).load(NOW - timedelta(days=14), NOW)
    assert at == NOW
    assert snapshot == {
        "sensor.room": {
            "state": "20",
            "last_reported": NOW.isoformat(),
            "attributes": {"unit_of_measurement": "°C"},
        }
    }


def test_local_history_takes_precedence_and_leaves_gaps_open():
    settings = demo_settings()
    entity = "sensor.outdoor"
    past = NOW - timedelta(minutes=5)
    recorder = {entity: [{"state": "99", "last_changed": past.isoformat()}]}
    local = [(NOW, {entity: {"state": "5"}}), (NOW + timedelta(minutes=20), {})]
    times = [past, NOW, NOW + timedelta(minutes=10), NOW + timedelta(minutes=20)]
    assert list(aligned(recorder, times, settings, local)) == [
        ({entity: recorder[entity][0]}, False),
        (local[0][1], True),
        ({}, True),
        ({}, True),
    ]


def test_runtime_trains_from_local_snapshots_when_recorder_is_unavailable(
    tmp_path, monkeypatch
):
    monkeypatch.setattr("heatpump.runtime.now_utc", lambda: NOW)
    demo = Simulation(scenario="mild", now=NOW)

    class UnavailableRecorder:
        states = demo.states
        forecast = demo.forecast
        attempts = 0

        def history(self, *args):
            self.attempts += 1
            raise RuntimeError("Recorder unavailable")

    settings = demo_settings()
    client = UnavailableRecorder()
    app = Runtime(tmp_path, client, settings)
    inputs = relevant(settings)
    start = NOW - timedelta(days=4)
    rows = demo.readings[-(4 * 48 + 1) :]
    for index, row in enumerate(rows):
        at = start + timedelta(minutes=30 * index)
        for substep in range(6 if at < NOW else 1):
            capture_at = at + timedelta(minutes=5 * substep)
            snapshot = {
                entity: state | {"last_reported": capture_at.isoformat()}
                for entity, state in row.items()
            }
            app.sensor_history.record(capture_at, snapshot, inputs, days=7)
    # Reopen the archive as a new worker would after a restart.
    restarted = Runtime(tmp_path, client, settings)
    restarted.tick()
    assert client.attempts == 1
    assert restarted.model["history_source"] == "Local snapshots"
    assert (
        restarted.model["history_start"] == (start + timedelta(minutes=5)).isoformat()
    )
    assert restarted.model["metrics"]["coverage"] > 0.95
    assert restarted.model["ready"]
    assert restarted.snapshot()["sensor_history"]["count"] == 4 * 288 + 1
    restarted.configure(settings | {"recorder_bootstrap": False})
    restarted.tick()
    assert client.attempts == 1
    assert restarted.model["history_source"] == "Local snapshots"


def test_archive_preserves_thermostat_target_hold_preset_and_actual_call(tmp_path):
    store = SnapshotStore(tmp_path / "sensors.sqlite3")
    climate = {
        "state": "heat",
        "attributes": {
            "current_temperature": 20.5,
            "temperature": 21.0,
            "preset_mode": "boost",
            "hold_on": True,
            "hvac_action": "idle",
            "friendly_name": "Private label",
        },
    }
    store.record(NOW, {"climate.room": climate}, ["climate.room"], days=7)
    ((_, states),) = store.load(NOW, NOW)
    assert states["climate.room"]["attributes"] == {
        "current_temperature": 20.5,
        "temperature": 21.0,
        "preset_mode": "boost",
        "hold_on": True,
        "hvac_action": "idle",
    }
