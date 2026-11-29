"""Replay captured Recorder rows and archived forecasts without a network client."""

import argparse
import json
import os
from datetime import timedelta
from pathlib import Path

from .coordinator import (
    fit_history,
    make_plan,
    relevant,
    state_time,
    update_observation,
)
from .providers import HA, timestamp
from .settings import DEFAULT_HISTORY_DAYS, now_utc, save_json, validate


class ArchivedForecast:
    def __init__(self, rows):
        self.rows = rows

    def forecast(self, _entity):
        return self.rows


def replay(recording, settings):
    settings = validate(settings | {"mode": "shadow"})
    fit_days = timedelta(days=settings.get("history_days", DEFAULT_HISTORY_DAYS))
    train_every = timedelta(hours=settings.get("train_hours", 24))
    training, observed, results = {}, {}, []
    last_timestamp = None
    for frame in recording["frames"]:
        now = timestamp(frame["at"])
        if now is None or (last_timestamp is not None and now <= last_timestamp):
            raise ValueError("Replay frames must have unique, increasing timestamps")
        last_timestamp = now
        trained_at = timestamp(training.get("trained_at"))
        if not trained_at or now - trained_at >= train_every:
            start = now - fit_days
            history = {
                entity: [
                    row
                    for row in rows
                    if (time := state_time(row)) and start <= time <= now
                ]
                for entity, rows in recording.get("history", {}).items()
            }
            training = fit_history(history, start, now, settings)
            observed = {}
        states = {row["entity_id"]: row for row in frame["states"]}
        forecast = ArchivedForecast(frame.get("forecast", []))
        observed = update_observation(states, settings, training, observed, now)
        result = make_plan(forecast, states, settings, training, observed, now)
        results.append(result)
    return results


def capture(client, settings):
    """Build a compact replay input using only configured Home Assistant entities."""
    settings = validate(settings | {"mode": "shadow"})
    now = now_utc()
    history_entities = relevant(settings)
    history = client.history(
        history_entities,
        now - timedelta(days=settings.get("history_days", DEFAULT_HISTORY_DAYS)),
        now,
    )
    inputs = settings["inputs"]
    weather = inputs.get("weather")
    rate_entities = [
        item if isinstance(item, str) else item["entity"]
        for item in inputs.get("tariff_entities", [])
    ]
    entities = set(
        history_entities + rate_entities + [weather, inputs.get("price_entity")]
    )
    entities.update(
        room.get("occupancy") for zone in settings["zones"] for room in zone["rooms"]
    )
    states = [state for entity, state in client.states().items() if entity in entities]
    try:
        forecast = client.forecast(weather) if weather else []
    except (OSError, RuntimeError, ValueError):
        forecast = []
    return {
        "history": history,
        "frames": [{"at": now.isoformat(), "states": states, "forecast": forecast}],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("settings", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--capture",
        action="store_true",
        help="Capture a read-only Home Assistant replay frame",
    )
    args = parser.parse_args()
    settings = json.loads(args.settings.read_text())
    if args.capture:
        if args.recording.exists():
            parser.error("Choose a new recording file")
        token = os.environ.get("HA_TOKEN")
        if file := os.environ.get("HA_TOKEN_FILE"):
            token = Path(file).read_text().strip()
        url = os.environ.get("HA_URL")
        if not url or not token:
            parser.error("Set HA_URL and HA_TOKEN or HA_TOKEN_FILE")
        save_json(args.recording, capture(HA(url, token), settings))
        return
    results = replay(json.loads(args.recording.read_text()), settings)
    output = json.dumps(results, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(output + "\n")
    else:
        print(output)


if __name__ == "__main__":
    main()
