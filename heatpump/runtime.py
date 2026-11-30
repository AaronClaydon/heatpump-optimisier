"""Serial scheduling and restart-safe local persistence."""

import json
import logging
from datetime import timedelta
from pathlib import Path
from threading import Event, Lock, Thread

from .coordinator import (
    demand,
    fit_history,
    fresh_states,
    make_plan,
    parsed_time,
    relevant,
    state_time,
    update_observation,
)
from .settings import DEFAULT_HISTORY_DAYS, now_utc, save_json, validate
from .snapshots import SnapshotStore

LOG = logging.getLogger(__name__)


class Runtime:
    def __init__(self, directory, client, initial, *, automatic=False):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.client = client
        self.automatic = automatic and not getattr(client, "demo", False)
        self.lock = Lock()
        self.wakeup = Event()
        self.stopping = Event()
        self.worker = Thread(target=self.run, daemon=True)
        saved_settings = self.read("settings", initial)
        if "flow" not in saved_settings and initial and "flow" in initial:
            saved_settings = saved_settings | {"flow": initial["flow"]}
        if initial:
            seeded_zones = {
                zone.get("climate"): zone
                for zone in initial.get("zones", [])
                if zone.get("climate") and "control" in zone
            }
            saved_settings = saved_settings | {
                "zones": [
                    zone
                    if "control" in zone or zone.get("climate") not in seeded_zones
                    else zone | {"control": seeded_zones[zone["climate"]]["control"]}
                    for zone in saved_settings["zones"]
                ]
            }
            for section, entity, keys in (
                (
                    "flow",
                    "reference_entity",
                    (
                        "live",
                        "min_c",
                        "max_c",
                        "min_hold_minutes",
                        "max_change_c_per_hour",
                    ),
                ),
                ("dhw", "temperature_entity", ("request_entity", "request_max_c")),
            ):
                source, saved = (
                    initial.get(section, {}),
                    saved_settings.get(section, {}),
                )
                if source.get(entity) and source.get(entity) == saved.get(entity):
                    saved_settings[section] = {
                        key: source[key] for key in keys if key in source
                    } | saved
        disarmed = saved_settings.get("mode") == "automatic" and not self.automatic
        if disarmed:
            saved_settings = saved_settings | {"mode": "shadow"}
        self.settings = validate(saved_settings, automatic=self.automatic)
        self.sensor_history = SnapshotStore(self.directory / "sensor-history.sqlite3")
        self.snapshot_summary = self.sensor_history.summary(
            now_utc(), self.settings.get("snapshot_days", DEFAULT_HISTORY_DAYS)
        )
        self.last_snapshot = parsed_time(self.snapshot_summary["latest"])
        self.snapshot_entities = None
        self.model = self.read("model", {})
        if self.model.get("signature") != self.signature(self.settings):
            self.model = {}
        self.status = {} if disarmed or not self.model else self.read("plan", {})
        if (self.status.get("model") or {}).get("signature") != self.model.get(
            "signature"
        ):
            self.status = {}
        self.observed = {}
        self.ledger = self.read("energy", {})
        self.journal = self.read("control", {})
        self.control_recovering = False
        self.catalogue = []
        self.room_history = []
        self.last_plan = None
        self.last_measurement = None
        self.training_attempt = None
        self.force = True
        self.train_requested = False
        self.revision = 0
        self.history_cache = {}
        self.history_end = None
        self.history_entities = []

    def read(self, name, default):
        path = self.directory / f"{name}.json"
        try:
            return json.loads(path.read_text())
        except FileNotFoundError:
            return default

    def write(self, name, value):
        save_json(self.directory / f"{name}.json", value)

    def save_control(self, journal):
        self.write("control", journal)
        self.journal = journal

    def recent_demands(self, settings, now, measure_minutes):
        # Reconstruct the current run from contiguous polls after a restart.
        # A missing sample cannot establish that the relay stayed on or off.
        gap = timedelta(minutes=2 * measure_minutes)
        zones = settings["zones"]
        dwell = max(
            max(zone.get("min_on", 30), zone.get("min_off", 30)) for zone in zones
        )
        snapshots = self.sensor_history.load(now - timedelta(minutes=dwell) - gap, now)
        demands, since = {}, {}
        oldest = now
        for at, states in reversed(snapshots):
            if oldest - at > gap:
                break
            live = fresh_states(states, settings, at)
            for zone in zones:
                name = zone["name"]
                value = demand(live, zone)
                if name not in demands:
                    demands[name] = value
                    since[name] = oldest
                if (
                    value is not None
                    and value == demands[name]
                    and since[name] == oldest
                ):
                    since[name] = at
            oldest = at
        return {
            "demands": demands,
            "demand_since": {name: at.isoformat() for name, at in since.items()},
        }

    @staticmethod
    def signature(settings):
        inputs = settings["inputs"]
        zones = [
            {
                key: zone.get(key)
                for key in (
                    "name",
                    "kind",
                    "climate",
                    "demand",
                    "kw",
                    "thermostat_temperature_sensor",
                    "thermostat_max_age_minutes",
                )
            }
            | {
                "rooms": [
                    (room["sensor"], room.get("max_age_minutes"))
                    for room in zone["rooms"]
                ]
            }
            for zone in settings["zones"]
        ]
        return json.dumps(
            [
                "thermal-validation-v7",
                settings.get("step_minutes", 30),
                settings.get("plant_kw", 5),
                settings.get("room_fresh_minutes", 20),
                settings.get("stale_minutes", 180),
                settings.get("history_days", DEFAULT_HISTORY_DAYS),
                settings.get("snapshot_days", DEFAULT_HISTORY_DAYS),
                settings.get("recorder_bootstrap", True),
                zones,
                relevant(settings),
                {
                    key: inputs.get(key)
                    for key in ("fluid_coefficient", "fixed_flow", "solar_scale")
                },
                *(
                    [settings["ventilation"]]
                    if settings.get("ventilation", {}).get("contacts")
                    else []
                ),
                *(
                    [
                        {
                            key: settings["dhw"].get(key)
                            for key in (
                                "ambient_c",
                                "loss_per_hour",
                                "volume_litres",
                            )
                        }
                    ]
                    if settings.get("dhw", {}).get("enabled")
                    else []
                ),
            ],
            sort_keys=True,
        )

    def configure(self, settings):
        settings = validate(settings, automatic=self.automatic)
        signature = self.signature(settings)
        with self.lock:
            active = self.settings.get("mode") == "automatic"

            def mappings(cfg):
                return (
                    [
                        (zone.get("climate"), zone.get("control"))
                        for zone in cfg["zones"]
                    ],
                    *(cfg.get(key) for key in ("control", "inputs", "flow", "dhw")),
                )

            if active and (
                settings.get("mode") != "automatic"
                or mappings(settings) != mappings(self.settings)
            ):
                from .control import reconcile_owned
                from .live import recover_live

                # Recovery uses the original mappings before mode or entity changes.
                for recover in (reconcile_owned, recover_live):
                    recovery = recover(
                        self.client,
                        self.settings,
                        self.journal,
                        now_utc(),
                        self.save_control,
                    )
                    if recovery["mode"] == "recovery_pending":
                        # The ESP watchdog owns the remaining release and
                        # survives the mode change. Stop issuing new commands
                        # even when its readback is still outstanding.
                        if (
                            recover is recover_live
                            and settings.get("mode") != "automatic"
                            and self.journal.get("dhw_deferral")
                            and not any(
                                self.journal.get(key)
                                for key in ("owned", "holds", "flow")
                            )
                        ):
                            continue
                        # Suspend new commands while the requested exit is waiting
                        # for Home Assistant to acknowledge the restore.
                        self.control_recovering = True
                        raise ValueError(
                            "Control recovery is pending. " + recovery["reason"]
                        )
            self.control_recovering = False
            self.write("settings", settings)
            if signature != self.signature(self.settings):
                self.model = {}
                self.observed = {}
                self.training_attempt = None
                self.room_history = []
            self.settings = settings
            self.revision += 1
            self.force = True
        self.wakeup.set()

    def trigger(self, action):
        with self.lock:
            if action == "reset":
                self.revision += 1
                self.model = {}
                self.observed = {}
                self.write("model", {})
            if action in ("train", "reset"):
                self.train_requested = True
            self.force = True
        self.wakeup.set()

    def snapshot(self):
        with self.lock:
            return {
                "status": self.status,
                "settings": self.settings,
                "entities": self.catalogue,
                "energy_history": self.ledger,
                "room_history": self.room_history,
                "sensor_history": self.snapshot_summary,
                "automatic_available": self.automatic,
                "control_recovery": {
                    "owned": self.journal.get("owned", {}),
                    "holds": self.journal.get("holds", {}),
                    "flow": self.journal.get("flow"),
                    "dhw_deferral": self.journal.get("dhw_deferral"),
                    "events": self.journal.get("events", []),
                },
                "demo": getattr(self.client, "demo", False),
            }

    def training_history(self, entities, start, end):
        if (
            entities != self.history_entities
            or self.history_end is None
            or self.history_end <= start
            or (self.history_cache and self.history_start > start)
        ):
            self.history_cache = {entity: [] for entity in entities}
            cursor = start
        else:
            cursor = self.history_end
        updates = self.client.history(entities, cursor, end)
        merged = {}
        for entity in entities:
            rows = self.history_cache.get(entity, []) + updates.get(entity, [])
            unique = {}
            for row in rows:
                observed = state_time(row)
                if observed is not None and start <= observed <= end:
                    unique[observed] = row
            merged[entity] = [unique[at] for at in sorted(unique)]
        self.history_cache = merged
        self.history_start, self.history_end, self.history_entities = (
            start,
            end,
            entities,
        )
        return merged

    def run(self):
        while not self.stopping.is_set():
            self.wakeup.clear()
            try:
                self.tick()
            except Exception:
                LOG.exception("Optimiser update failed")
                with self.lock:
                    control = {}
                    if self.settings.get("mode") == "automatic":
                        from .live import recover_live

                        control = {
                            "control": recover_live(
                                self.client,
                                self.settings,
                                self.journal,
                                now_utc(),
                                self.save_control,
                            )
                        }
                    self.status = {
                        "status": "unavailable",
                        "mode": self.settings.get("mode", "shadow"),
                        "explanation": "The update failed. Check the container logs and Home Assistant connection.",
                    } | control
                    self.last_measurement = now_utc()
            self.wakeup.wait(20)

    def tick(self):
        now = now_utc()
        with self.lock:
            settings, model, previous = self.settings, self.model, self.observed
            revision = self.revision
            force, self.force = self.force, False
            retrain = self.train_requested
            self.train_requested = False
        mode = settings.get("mode", "shadow")
        if mode in ("disabled", "override"):
            with self.lock:
                self.status = {
                    "status": mode,
                    "mode": mode,
                    "explanation": "Optimisation is suspended.",
                }
            return
        measure_minutes = min(settings.get("measure_minutes", 5), 5)
        plan_due = self.last_plan is None or now - self.last_plan >= timedelta(
            minutes=settings.get("plan_minutes", 60)
        )
        if (
            not force
            and (not plan_due or mode == "learning")
            and self.last_measurement
            and now - self.last_measurement < timedelta(minutes=measure_minutes)
        ):
            return
        self.last_measurement = now
        states = self.client.states()
        now = now_utc()
        self.last_measurement = now
        entities = relevant(settings)
        snapshot_days = settings.get("snapshot_days", DEFAULT_HISTORY_DAYS)
        if (
            self.snapshot_entities != entities
            or self.last_snapshot is None
            or now - self.last_snapshot >= timedelta(minutes=measure_minutes)
        ):
            summary = self.sensor_history.record(
                now, states, entities, days=snapshot_days
            )
            self.last_snapshot = now
            self.snapshot_entities = entities
            with self.lock:
                self.snapshot_summary = summary
        catalogue = sorted(
            entity
            for entity in states
            if entity.split(".")[0]
            in {
                "sensor",
                "binary_sensor",
                "climate",
                "weather",
                "event",
                "input_number",
                "person",
            }
        )
        train_due = (
            self.training_attempt is None
            or now - self.training_attempt
            >= timedelta(hours=settings.get("train_hours", 24))
        )
        trained_at = parsed_time(model.get("trained_at"))
        model_due = trained_at is None or now - trained_at >= timedelta(
            hours=settings.get("train_hours", 24)
        )
        trained = False
        if retrain or (train_due and model_due):
            self.training_attempt = now
            start = now - timedelta(
                days=min(
                    settings.get("history_days", DEFAULT_HISTORY_DAYS), snapshot_days
                )
            )
            local = self.sensor_history.load(start, now)
            history = {}
            recorder_end = local[0][0] if local else now
            use_recorder = settings.get("recorder_bootstrap", True)
            if use_recorder and recorder_end - start > timedelta(minutes=10):
                try:
                    history = self.training_history(entities, start, recorder_end)
                except (OSError, RuntimeError, ValueError) as exc:
                    LOG.warning(
                        "Recorder bootstrap unavailable, training from local snapshots: %s",
                        exc,
                    )
            contacts = set(settings.get("ventilation", {}).get("contacts", []))
            if use_recorder and local and contacts:
                # Older snapshots collected before contact tracking still
                # supply temperatures. Fill their contact history separately.
                first_with_contacts = next(
                    (at for at, states in local if contacts <= states.keys()), now
                )
                if first_with_contacts > recorder_end:
                    try:
                        opening_history = self.client.history(
                            sorted(contacts), recorder_end, first_with_contacts
                        )
                    except (OSError, RuntimeError, ValueError) as exc:
                        LOG.warning("Previous contact history unavailable: %s", exc)
                    else:
                        for entity, events in opening_history.items():
                            history.setdefault(entity, []).extend(events)
            candidate = fit_history(
                history, start, now, settings, local_snapshots=local
            )
            candidate["history_source"] = (
                "Local snapshots and Recorder bootstrap"
                if local and any(history.values())
                else "Local snapshots"
                if local
                else "Recorder"
                if any(history.values())
                else "No history"
            )
            # A degraded retraining result must immediately remove any previous readiness claim.
            model = candidate | {"signature": self.signature(settings)}
            trained = True
        if not previous:
            previous = self.recent_demands(settings, now, measure_minutes)
        observation_seed = (
            {
                key: previous[key]
                for key in ("demands", "demand_since")
                if key in previous
            }
            if trained
            else previous
        )
        observation = update_observation(states, settings, model, observation_seed, now)
        status = None
        if mode == "learning":
            status = {
                "status": "learning",
                "mode": mode,
                "model": model,
                "energy": observation["energy"],
                "explanation": "Collecting data and learning the property’s thermal response.",
            }
        elif force or trained or plan_due:
            status = make_plan(
                self.client,
                states,
                settings,
                model,
                observation,
                now,
                flow_owner=self.journal.get("flow"),
            )
        if status is not None:
            status = status | {"energy": observation["energy"]}
            if "dhw" in observation:
                status["dhw"] = status.get("dhw", {}) | observation["dhw"]
        with self.lock:
            if revision != self.revision:
                return
            self.catalogue = catalogue
            self.observed = observation
            self.record_energy(previous, observation, settings)
            series = observation["room_measurements"]
            cutoff = (now - timedelta(hours=6)).isoformat()
            self.room_history = [
                row for row in self.room_history if row["at"] >= cutoff
            ] + [{"at": now.isoformat(), "rooms": series}]
            if status is None:
                self.status = self.status | {"energy": observation["energy"]}
                if "dhw" in observation:
                    self.status["dhw"] = self.status.get("dhw", {}) | observation["dhw"]
            if mode == "automatic":
                from .control import dispatch, reconcile_owned
                from .live import recover_live

                planning = status if status is not None else self.status
                command_time = now_utc()
                if self.control_recovering:
                    recover = (
                        reconcile_owned if self.journal.get("owned") else recover_live
                    )
                    action = recover(
                        self.client,
                        settings,
                        self.journal,
                        command_time,
                        self.save_control,
                    )
                else:
                    action = dispatch(
                        self.client,
                        settings,
                        planning,
                        observation,
                        self.journal,
                        command_time,
                        self.save_control,
                    )
                if status is not None:
                    status = status | {"control": action}
                elif planning.get("control") != action:
                    self.status = planning | {"control": action}
                    self.write("plan", self.status)
            if trained:
                self.model = model
                self.write("model", model)
            if status is not None:
                self.status = status
                self.write("plan", status)
                self.last_plan = now

    def record_energy(self, previous, current, settings):
        from datetime import timedelta
        from zoneinfo import ZoneInfo

        readings = previous.get("energy", {})
        start = parsed_time(previous.get("observed_at"))
        end = parsed_time(current.get("observed_at"))
        if (
            start is None
            or end is None
            or not 0
            < (end - start).total_seconds()
            <= settings.get("measure_minutes", 5) * 120
        ):
            return
        tz = ZoneInfo(settings.get("timezone", "Europe/London"))
        cutoff = (end.astimezone(tz).date() - timedelta(days=369)).isoformat()
        ledger = {key: value for key, value in self.ledger.items() if key >= cutoff}
        mode = readings.get("mode", "unknown")
        thermal = readings.get("thermal_kw")
        electrical = readings.get("electrical_kw")
        if thermal is None and electrical is None:
            return
        from datetime import datetime, time

        while start < end:
            day = start.astimezone(tz).date()
            midnight = datetime.combine(day + timedelta(days=1), time(), tz).astimezone(
                start.tzinfo
            )
            boundary = min(end, midnight)
            hours = (boundary - start).total_seconds() / 3600
            totals = ledger.setdefault(day.isoformat(), {})
            mode_totals = totals.setdefault(mode, {})
            if thermal is not None:
                mode_totals["thermal_kwh"] = (
                    mode_totals.get("thermal_kwh", 0.0) + thermal * hours
                )
            if electrical is not None:
                electrical_kwh = electrical * hours
                source = readings.get("provenance", "unknown")
                energies = mode_totals.setdefault("electrical_kwh", {})
                energies[source] = energies.get(source, 0.0) + electrical_kwh
                band = readings.get("band", "other")
                by_band = mode_totals.setdefault("tariff_kwh", {})
                by_band[band] = by_band.get(band, 0.0) + electrical_kwh
                if readings.get("price") is not None:
                    cost = mode_totals.setdefault("cost", {})
                    cost[source] = (
                        cost.get(source, 0.0) + electrical_kwh * readings["price"]
                    )
            start = boundary
        self.ledger = ledger
        self.write("energy", ledger)
