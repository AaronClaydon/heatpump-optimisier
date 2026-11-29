"""Short, device-timed holds of the FTC's normal DHW permit."""

from datetime import timedelta

from .control import _result_event
from .coordinator import parsed_time
from .dhw import (
    binary,
    cylinder_temperature,
    in_protected_window,
    restart_drop_temperature,
)
from .providers import timestamp

LEASE_SECONDS = 600
RENEW_AFTER = timedelta(minutes=4)
RELEASE_RETRY = timedelta(seconds=45)


def deferral_protection(settings, states, live, now, seconds):
    tank = settings.get("dhw", {})
    conf = tank.get("deferral") or {}
    if any(
        binary(states, entity) is not False
        for entity in conf.get("conflicting_automations", [])
    ):
        return "An existing hot-water automation is enabled or unavailable."
    current = cylinder_temperature(live.get(tank.get("temperature_entity")))
    if current is None or current < tank["minimum_c"] + conf.get(
        "temperature_buffer_c", 1
    ):
        return "The live cylinder temperature is below the deferral reserve or unavailable."
    timezone = settings.get("timezone", "Europe/London")
    if any(
        in_protected_window(now + timedelta(minutes=offset), timezone, tank)
        for offset in range((max(0, seconds) + 59) // 60 + 2)
    ):
        return "A protected hot-water window is starting."
    return None


def recover_deferral(client, settings, live, journal, now, save):
    """Cancel only a deferral requested by this optimiser."""
    record = journal.get("dhw_deferral")
    if not record:
        return True
    tank = settings.get("dhw", {})
    conf = tank.get("deferral") or {}
    service = record["service"]
    if service != conf.get("service"):
        # The original device action still expires on the ESP.
        return False
    active_state = live.get(conf["active_entity"])
    active = binary(live, conf["active_entity"])
    inhibited = binary(live, tank.get("prohibit_entity"))
    observed = timestamp(
        (active_state or {}).get("last_updated")
        or (active_state or {}).get("last_changed")
    )
    releasing = parsed_time(record.get("releasing"))
    requested = parsed_time(record.get("requested"))
    # Older journals predate the explicit duration field. The ESP action caps
    # every lease at LEASE_SECONDS, so use that safe upper bound for them.
    expires = parsed_time(record.get("expires")) or (
        requested + timedelta(seconds=LEASE_SECONDS) if requested is not None else None
    )
    # A false value only confirms the device lease ended if HA observed it
    # after our cancel request, or after the lease's known natural expiry.
    confirmed_end = active is False and (
        (
            observed is not None
            and observed <= now
            and (
                (releasing is not None and observed >= releasing)
                or (expires is not None and observed >= expires)
            )
        )
        # A failed or guarded no-op may never change the sensor timestamp.
        # Once the maximum device lease has elapsed, a current OFF snapshot is
        # sufficient to retire this app-owned journal entry.
        or (expires is not None and now >= expires)
    )
    if confirmed_end:
        journal.pop("dhw_deferral")
        _result_event(
            journal,
            service,
            "dhw_deferral_released",
            now,
            save,
            physical_inhibit=inhibited,
        )
        return True
    if releasing is not None and now - releasing < RELEASE_RETRY:
        return False
    if requested is None:
        return False
    record["releasing"] = now.isoformat()
    _result_event(journal, service, "dhw_deferral_release_requested", now, save)
    try:
        client.set_hot_water_deferral(service, 0)
    except (OSError, RuntimeError, ValueError):
        _result_event(journal, service, "dhw_deferral_release_failed", now, save)
    return False


def apply_deferral(client, settings, status, states, live, journal, now, end, save):
    tank = settings.get("dhw", {})
    if not tank.get("enabled") or not (conf := tank.get("deferral")):
        return None
    service = conf["service"]
    active = binary(live, conf["active_entity"])
    prohibited = binary(live, tank.get("prohibit_entity"))
    record = journal.get("dhw_deferral")
    plan = status.get("dhw", {})
    calls = plan.get("active")
    temperatures = plan.get("predicted_temperature") or []
    current = cylinder_temperature(live.get(tank.get("temperature_entity")))
    target = (
        cylinder_temperature(live.get(tank.get("setpoint_entity")))
        if tank.get("setpoint_entity")
        else tank.get("target_c")
    )
    drop = restart_drop_temperature(live.get(tank.get("restart_drop_entity")))
    if drop is None and not tank.get("restart_drop_entity"):
        drop = tank.get("restart_drop_c", 6)
    seconds = min(LEASE_SECONDS, int((end - now).total_seconds()))
    floor = tank["minimum_c"] + conf.get("temperature_buffer_c", 1)
    protection = deferral_protection(settings, states, live, now, seconds)
    wanted = (
        seconds >= 60
        and not protection
        and isinstance(calls, list)
        and bool(calls)
        and not calls[0]
        and not (plan.get("protected") or [False])[0]
        and current is not None
        and target is not None
        and drop is not None
        and 0.5 <= drop <= 30
        and current <= target - drop + 1.5
        and bool(temperatures)
        and min(current, temperatures[0]) >= floor
    )
    if not wanted or (record and record.get("releasing")):
        if not recover_deferral(client, settings, live, journal, now, save):
            return "Waiting for the FTC to release the hot-water deferral."
        return (
            protection
            if record or (isinstance(calls, list) and calls and not calls[0])
            else None
        )
    if not record and (active is not False or prohibited is not False):
        return "Hot-water deferral is unavailable or the FTC is already prohibited."
    if record:
        requested = parsed_time(record["requested"])
        if now - requested < RENEW_AFTER:
            return (
                "Hot water is deferred."
                if active and prohibited
                else "Waiting for hot-water deferral readback."
            )
        if active is not True or prohibited is not True:
            recover_deferral(client, settings, live, journal, now, save)
            return "The FTC did not confirm the hot-water deferral."
    journal["dhw_deferral"] = {
        "service": service,
        "requested": now.isoformat(),
        "expires": (now + timedelta(seconds=seconds)).isoformat(),
    }
    _result_event(
        journal, service, "dhw_deferral_requested", now, save, seconds=seconds
    )
    try:
        client.set_hot_water_deferral(service, seconds)
    except (OSError, RuntimeError, ValueError):
        _result_event(journal, service, "dhw_deferral_failed", now, save)
        return "The timed hot-water deferral action is unavailable."
    return "Timed hot-water deferral requested."
