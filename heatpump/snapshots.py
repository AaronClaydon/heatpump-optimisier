"""Bounded, restart-safe archive of the configured Home Assistant inputs."""

import json
import os
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta

ATTRIBUTES = (
    "unit_of_measurement",
    "temperature_unit",
    "current_temperature",
    "hvac_action",
    "temperature",
    "preset_mode",
    "hold_on",
)
STATE_FIELDS = ("state", "last_reported", "last_updated", "last_changed")


class SnapshotStore:
    def __init__(self, path):
        self.path = path
        try:
            os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
        except FileExistsError:
            pass
        with closing(sqlite3.connect(self.path)) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS snapshots "
                "(captured_at INTEGER PRIMARY KEY, states TEXT NOT NULL)"
            )

    def record(self, at, states, entities, *, days):
        selected = {}
        for entity in entities:
            if entity not in states:
                continue
            state = states[entity]
            attrs = state.get("attributes") or {}
            selected[entity] = {key: state[key] for key in STATE_FIELDS if key in state}
            selected[entity]["attributes"] = {
                key: attrs[key] for key in ATTRIBUTES if key in attrs
            }
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.execute(
                "INSERT OR REPLACE INTO snapshots VALUES (?, ?)",
                (
                    int(at.timestamp()),
                    json.dumps(selected, allow_nan=False, separators=(",", ":")),
                ),
            )
            conn.execute(
                "DELETE FROM snapshots WHERE captured_at < ?",
                (int((at - timedelta(days=days)).timestamp()),),
            )
        return self.summary(at, days)

    def load(self, start, end):
        with closing(sqlite3.connect(self.path)) as conn:
            rows = conn.execute(
                "SELECT captured_at, states FROM snapshots "
                "WHERE captured_at BETWEEN ? AND ? ORDER BY captured_at",
                (int(start.timestamp()), int(end.timestamp())),
            )
            return [
                (datetime.fromtimestamp(at, UTC), json.loads(states))
                for at, states in rows
            ]

    def summary(self, now, days):
        with closing(sqlite3.connect(self.path)) as conn:
            count, earliest, latest = conn.execute(
                "SELECT COUNT(*), MIN(captured_at), MAX(captured_at) FROM snapshots "
                "WHERE captured_at BETWEEN ? AND ?",
                (int((now - timedelta(days=days)).timestamp()), int(now.timestamp())),
            ).fetchone()
        return {
            "count": count,
            "retention_days": days,
            "earliest": datetime.fromtimestamp(earliest, UTC).isoformat()
            if earliest is not None
            else None,
            "latest": datetime.fromtimestamp(latest, UTC).isoformat()
            if latest is not None
            else None,
        }
