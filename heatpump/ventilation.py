"""Identify training intervals affected by prolonged window or door openings."""

from datetime import timedelta
from math import ceil

from .providers import timestamp


def excluded_intervals(history, snapshots, start, count, step, config):
    excluded = [False] * count
    contacts = config.get("contacts", [])
    if not contacts or not count:
        return excluded
    end = start + count * step
    minimum = timedelta(minutes=config.get("min_open_minutes", 10))
    settle = timedelta(minutes=config.get("settle_minutes", 15))
    events = {entity: {} for entity in contacts}
    for entity in contacts:
        for state in history.get(entity, []):
            at = timestamp(state.get("last_changed") or state.get("last_updated"))
            if at is not None and at <= end:
                events[entity][at] = state.get("state")
    # Recorder and snapshots share the real state-change time. A contact may
    # stay open without another report, so its age is not a freshness limit.
    for captured, states in snapshots:
        for entity in contacts:
            state = states.get(entity)
            if state is None:
                continue
            changed = timestamp(state.get("last_changed"))
            at = changed if changed is not None and changed <= captured else captured
            if at <= end:
                events[entity][at] = state.get("state")

    for changes in events.values():
        opened = None
        for at, state in [*sorted(changes.items()), (end, None)]:
            if state == "on":
                if opened is None:
                    opened = at
                continue
            if opened is not None and at - opened >= minimum:
                first = max(0, (opened - start) // step)
                stop = min(count, ceil((at + settle - start) / step))
                if stop > first:
                    excluded[first:stop] = [True] * (stop - first)
            opened = None
    return excluded
