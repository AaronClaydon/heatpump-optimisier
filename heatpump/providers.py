"""Home Assistant I/O and normalization helpers for the optimiser."""

from __future__ import annotations

import json
import math
from datetime import datetime, time, timedelta, timezone
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import HTTPRedirectHandler, Request, build_opener
from zoneinfo import ZoneInfo


def timestamp(value) -> datetime | None:
    """Parse an ISO timestamp into aware UTC; naive timestamps are treated as UTC."""
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, (int, float)):
        try:
            parsed = datetime.fromtimestamp(value, timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    elif isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError:
            return None
    else:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def number(state, kind=None) -> float | None:
    """Read numeric HA state and convert supported units to canonical units.

    kind may be temperature/temp, power, flow, or None. Temperature is °C,
    power is kW, and flow is L/min. For None, numeric values are unchanged.
    """
    if isinstance(state, dict):
        raw = state.get("state")
        attrs = state.get("attributes") or {}
        unit = str(attrs.get("unit_of_measurement", "")).strip().lower()
    else:
        raw, unit = state, ""
    try:
        n = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(n):
        return None
    k = (kind or "").lower()
    if k in ("temperature", "temp") or (not k and unit in ("°f", "f", "°c", "c")):
        if unit in ("°f", "f"):
            n = (n - 32) * 5 / 9
    elif k in ("flow", "flow_rate"):
        if unit in ("m³/h", "m3/h"):
            n *= 1000 / 60
    elif k in ("power", "electrical_power", "thermal_power") or (
        not k and unit in ("w", "kw")
    ):
        if unit == "w":
            n /= 1000
    elif k in ("flow", "flow_rate") and unit in ("m³/h", "m3/h"):
        n *= 1000 / 60
    return n


class RejectRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class HA:
    """Small REST client with explicit equipment operations."""

    def __init__(self, url: str, token: str, timeout: float = 20):
        self.url = url.rstrip("/")
        self.token = token
        self.timeout = timeout
        self.opener = build_opener(RejectRedirect())

    def _request(self, method, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = Request(
            self.url + path,
            data=data,
            method=method,
            headers={
                "Authorization": f"Bearer {self.token}",
                "Content-Type": "application/json",
            },
        )
        try:
            with self.opener.open(req, timeout=self.timeout) as response:
                payload = response.read()
        except HTTPError as exc:
            raise RuntimeError(
                f"Home Assistant {method} {path} failed with HTTP {exc.code}"
            ) from exc
        return json.loads(payload) if payload else None

    def states(self) -> dict:
        return {row["entity_id"]: row for row in self._request("GET", "/api/states")}

    def history(self, entity_ids, start, end) -> dict:
        """Fetch entity-filtered history in UTC day chunks; return chronological rows."""
        ids = list(dict.fromkeys(entity_ids))
        result = {entity: [] for entity in ids}
        begin, finish = timestamp(start), timestamp(end)
        if not ids or begin is None or finish is None or finish <= begin:
            return result
        cursor = begin
        while cursor < finish:
            boundary = min(
                finish,
                datetime.combine(
                    cursor.date() + timedelta(days=1), time(), timezone.utc
                ),
            )
            path = (
                f"/api/history/period/{quote(cursor.isoformat(), safe=':-T.')}"
                f"?filter_entity_id={quote(','.join(ids), safe=',_.')}"
                f"&end_time={quote(boundary.isoformat(), safe=':-T.')}&significant_changes_only=0"
            )
            for entity_rows in self._request("GET", path) or []:
                for row in entity_rows:
                    entity = row.get("entity_id")
                    # Recorder includes attribute-only events as last_updated rows.
                    ts = timestamp(row.get("last_updated") or row.get("last_changed"))
                    if entity in result and ts is not None and begin <= ts < finish:
                        result[entity].append(row)
            cursor = boundary
        for entity, rows in result.items():
            rows.sort(
                key=lambda row: (
                    timestamp(row.get("last_updated") or row.get("last_changed"))
                    or datetime.min.replace(tzinfo=timezone.utc)
                )
            )
            unique = {}
            for row in rows:
                key = (
                    row.get("last_updated") or row.get("last_changed"),
                    row.get("state"),
                    json.dumps(row.get("attributes", {}), sort_keys=True, default=str),
                )
                unique[key] = row
            result[entity] = list(unique.values())
        return result

    def forecast(self, weather_entity: str) -> list:
        response = self._request(
            "POST",
            "/api/services/weather/get_forecasts?return_response",
            {
                "entity_id": weather_entity,
                "type": "hourly",
            },
        )
        if not isinstance(response, dict):
            return []
        data = response.get("service_response", response)
        entity = data.get(weather_entity, {}) if isinstance(data, dict) else {}
        rows = entity.get("forecast", []) if isinstance(entity, dict) else []
        return rows if isinstance(rows, list) else []

    def set_temperature(self, entity_id: str, temperature: float):
        return self._request(
            "POST",
            "/api/services/climate/set_temperature",
            {
                "entity_id": entity_id,
                "temperature": temperature,
            },
        )

    def hold_temperature(self, entity_id, temperature, minutes):
        hours, minutes = divmod(minutes, 60)
        return self._request(
            "POST",
            "/api/services/heatmiserneo/hold_on",
            {
                "entity_id": entity_id,
                "hold_temperature": temperature,
                "hold_duration": f"{hours:02}:{minutes:02}:00",
            },
        )

    def release_temperature(self, entity_id):
        return self._request(
            "POST",
            "/api/services/heatmiserneo/hold_off",
            {"entity_id": entity_id},
        )

    def request_hot_water(self, entity_id):
        domain = entity_id.split(".", 1)[0]
        if domain not in ("switch", "button"):
            raise ValueError("Hot-water request must be a switch or button entity")
        return self._request(
            "POST",
            f"/api/services/{domain}/{'turn_on' if domain == 'switch' else 'press'}",
            {"entity_id": entity_id},
        )

    def set_hot_water_deferral(self, service, seconds):
        domain, action = service.split(".", 1)
        return self._request(
            "POST", f"/api/services/{domain}/{action}", {"seconds": seconds}
        )


def _state(states, entity):
    return states.get(entity) if entity else None


def _attrs(state):
    return (state.get("attributes") or {}) if isinstance(state, dict) else {}


def _rate(row, fields=None, unit=""):
    if not isinstance(row, dict):
        return None
    fields = fields or {}
    start = timestamp(row.get(fields.get("start", "start")))
    end = timestamp(row.get(fields.get("end", "end")))
    try:
        value = float(row.get(fields.get("value", "value_inc_vat")))
    except (TypeError, ValueError):
        return None
    if str(unit or "").lower().replace(" ", "") in (
        "p/kwh",
        "pence/kwh",
        "gbp/kwh*100",
    ):
        value /= 100
    return (
        (start, end, value)
        if start and end and end > start and math.isfinite(value)
        else None
    )


def _coverage_value(rates, start, end):
    """Time-weighted price, only when observed intervals cover the whole slot."""
    if not start or not end or end <= start:
        return None
    cursor, weighted = start, 0.0
    for a, b, value in sorted(rates):
        if b <= cursor or a >= end:
            continue
        if a > cursor:
            return None
        stop = min(b, end)
        weighted += (stop - cursor).total_seconds() * value
        cursor = stop
        if cursor >= end:
            return weighted / (end - start).total_seconds()
    return None


def _local_band(dt, schedule, tz):
    local_time = dt.astimezone(tz).time().replace(tzinfo=None)
    for band in schedule:
        st, en = time.fromisoformat(band["start"]), time.fromisoformat(band["end"])
        if (
            (st <= local_time < en)
            if st <= en
            else (local_time >= st or local_time < en)
        ):
            return band.get("band", f"{band['start']}-{band['end']}")
    return None


def peak_tariff_windows(start, end, schedule, timezone_name):
    """Find labelled peak periods in the forecast horizon, on an absolute timeline."""
    if not any(band.get("band") == "peak" for band in schedule):
        return []
    tz = ZoneInfo(timezone_name)
    cursor = timestamp(start)
    end = timestamp(end)
    windows = []
    while cursor < end:
        boundary = min(
            end, cursor.replace(second=0, microsecond=0) + timedelta(minutes=1)
        )
        if _local_band(cursor, schedule, tz) == "peak":
            if windows and windows[-1][1] == cursor:
                windows[-1] = windows[-1][0], boundary
            else:
                windows.append((cursor, boundary))
        cursor = boundary
    return windows


def tariffs(states: dict, config: dict, starts, step_minutes: int) -> tuple[list, str]:
    """Resolve full-slot, time-weighted GBP/kWh, using observed events before recurrence."""
    starts = [timestamp(x) for x in starts]
    cfg = config or {}
    price = _state(states, cfg.get("price_entity"))
    scalar = number(price)
    scalar_unit = (
        str(_attrs(price).get("unit_of_measurement", "")).lower().replace(" ", "")
    )
    if scalar is not None and scalar_unit in ("p/kwh", "pence/kwh"):
        scalar /= 100
    rates = []
    source = (
        "configured tariff entities" if cfg.get("tariff_entities") else "observed rates"
    )
    entities = cfg.get("tariff_entities", [])
    if not entities and cfg.get("price_entity"):
        entities = [cfg["price_entity"]]
    fields = cfg.get("rate_fields")
    for entity in entities:
        state = _state(states, entity) if isinstance(entity, str) else None
        spec = entity if isinstance(entity, dict) else {}
        ent = spec.get("entity", entity) if spec else entity
        state = _state(states, ent) if isinstance(ent, str) else state
        attrs = _attrs(state)
        rows = (
            attrs.get(spec.get("rates_attribute", "rates"), [])
            if spec
            else attrs.get("rates", [])
        )
        for row in rows if isinstance(rows, list) else []:
            parsed = _rate(
                row, spec.get("fields", fields), attrs.get("unit_of_measurement", "")
            )
            if parsed:
                rates.append(parsed)
    schedule = cfg.get("tariff_schedule") or []
    step = timedelta(minutes=step_minutes)
    actual = [_coverage_value(rates, s, s + step) if s else None for s in starts]
    if rates and all(v is not None for v in actual):
        return actual, source
    if not schedule and rates:
        return actual, source
    # Learn recurrence from complete observed local bands, choosing latest date per band.
    recurrence = {}
    if rates and schedule:
        tz = ZoneInfo(cfg.get("timezone", "UTC"))
        daily = {}
        days = {a.astimezone(tz).date() for a, _, _ in rates}
        for day in days:
            for band in schedule:
                key = band.get("band", f"{band['start']}-{band['end']}")
                st, en = (
                    time.fromisoformat(band["start"]),
                    time.fromisoformat(band["end"]),
                )
                start_day = day
                end_day = day + timedelta(days=1) if st > en else day
                local_start = datetime.combine(start_day, st, tzinfo=tz)
                local_end = datetime.combine(end_day, en, tzinfo=tz)
                band_start, band_end = (
                    local_start.astimezone(timezone.utc),
                    local_end.astimezone(timezone.utc),
                )
                band_rates = [
                    (a, b, v) for a, b, v in rates if b > band_start and a < band_end
                ]
                value = _coverage_value(band_rates, band_start, band_end)
                if value is not None:
                    daily.setdefault(key, []).append((day, value))
        for key, observations in daily.items():
            recurrence[key] = max(observations)[1]
    if schedule:
        tz = ZoneInfo(cfg.get("timezone", "UTC"))
        values = dict(recurrence)
        for band in schedule:
            configured = band.get("value_inc_vat", band.get("price"))
            if configured is not None:
                values[band.get("band", f"{band['start']}-{band['end']}")] = float(
                    configured
                )
        observed = sorted(rates)
        out = []
        for i, start in enumerate(starts):
            value = actual[i]
            if value is None and start is not None:
                end = start + step
                cursor, weighted = start, 0.0
                while cursor < end:
                    interval = next(
                        (
                            (stop, price)
                            for left, stop, price in observed
                            if left <= cursor < stop
                        ),
                        None,
                    )
                    if interval is not None:
                        stop, value = interval
                    else:
                        value = values.get(_local_band(cursor, schedule, tz))
                        if value is None:
                            break
                        next_observed = next(
                            (left for left, _, _ in observed if left > cursor), end
                        )
                        next_minute = cursor.replace(
                            second=0, microsecond=0
                        ) + timedelta(minutes=1)
                        stop = min(next_observed, next_minute)
                    stop = min(stop, end)
                    weighted += (stop - cursor).total_seconds() * value
                    cursor = stop
                value = weighted / step.total_seconds() if cursor == end else None
            out.append(value)
        return (
            out,
            "observed rates with tariff recurrence"
            if rates
            else "configured tariff_schedule",
        )
    if scalar is not None and not cfg.get("tariff_entities"):
        return [scalar] * len(starts), "price_entity"
    return [None] * len(starts), "missing"


def forecast_grid(rows, starts, outdoor, unit="°C") -> tuple[list, list, str]:
    """Interpolate forecasts, use observed outdoor values for gaps, normalize solar to 0..1."""
    points = []
    for row in rows or []:
        ts = timestamp(row.get("datetime") or row.get("time"))
        temp = number(
            {
                "state": row.get("temperature"),
                "attributes": {
                    "unit_of_measurement": row.get("temperature_unit", unit)
                },
            },
            "temperature",
        )
        solar = row.get("solar_radiation", row.get("solar_irradiance"))
        try:
            solar = float(solar) if solar is not None else None
            if solar is not None:
                solar_unit = str(
                    row.get(
                        "solar_radiation_unit", row.get("solar_irradiance_unit", "")
                    )
                ).lower()
                if "kw" in solar_unit:
                    solar *= 1000
                solar = min(1.0, max(0.0, solar / 1000 if solar > 1 else solar))
        except (ValueError, TypeError):
            solar = None
        if ts and temp is not None:
            points.append((ts, temp, solar))
    points.sort()
    outdoor_values = (
        outdoor if isinstance(outdoor, (list, tuple)) else [outdoor] * len(starts)
    )
    seeds = [number(v, "temperature") for v in outdoor_values]
    out, sun = [], []
    last = None
    used_fallback = False
    for i, raw in enumerate(starts):
        ts = timestamp(raw)
        exact = next((p for p in points if p[0] == ts), None)
        if exact:
            temp = exact[1]
            solar = exact[2]
        else:
            before = [p for p in points if ts and p[0] <= ts]
            after = [p for p in points if ts and p[0] > ts]
            if before and after:
                a, b = before[-1], after[0]
                f = (ts - a[0]).total_seconds() / (b[0] - a[0]).total_seconds()
                temp = a[1] + f * (b[1] - a[1])
                solar = a[2] if a[2] is not None else b[2]
            elif before and (ts - before[-1][0]).total_seconds() < 3600:
                temp, solar = before[-1][1], before[-1][2]
            else:
                temp = seeds[i] if i < len(seeds) else None
                solar = None
                used_fallback = True
        # The seed is an observed outdoor sensor for this slot; use its value for gaps.
        if not points or temp is None:
            temp = seeds[i] if i < len(seeds) else None
            used_fallback = True
        if temp is not None:
            last = temp
        elif last is not None:
            temp = last
            used_fallback = True
        out.append(temp)
        sun.append(solar if solar is not None else 0.0)
    source = (
        "weather forecast with observed outdoor fallback"
        if points and used_fallback
        else ("weather forecast" if points else "observed outdoor fallback")
    )
    return out, sun, source


def energy(states: dict, config: dict) -> dict:
    """Estimate heat-pump operating state and power, retaining source provenance."""
    cfg = config or {}
    feed = number(_state(states, cfg.get("feed")), "temperature")
    ret = number(_state(states, cfg.get("return")), "temperature")
    flow = number(_state(states, cfg.get("flow")), "flow")
    if flow is None and cfg.get("fixed_flow") is not None:
        flow = float(cfg["fixed_flow"])
    # kW = L/min * delta-C * 4.186 kJ/L/K / 60 seconds per minute.
    thermal = None
    mode_state = _state(states, cfg.get("mode"))
    mode_raw = str(mode_state.get("state", "") if mode_state else "").lower()
    defrost_state = _state(states, cfg.get("defrost"))
    defrost = (
        str(defrost_state.get("state", "") if defrost_state else "").lower()
        in ("on", "true", "1", "defrost")
        or "defrost" in mode_raw
    )
    if (
        feed is not None
        and ret is not None
        and flow is not None
        and -10 <= feed <= 100
        and -10 <= ret <= 100
        and 0 <= flow <= 150
        and abs(feed - ret) <= 35
    ):
        delta = feed - ret
        thermal = (
            flow
            * (delta if defrost else max(0.0, delta))
            * 0.0697
            * float(cfg.get("fluid_coefficient", 1))
        )
    compressor_state = _state(states, cfg.get("compressor"))
    comp_raw = str(
        compressor_state.get("state", "") if compressor_state else ""
    ).lower()
    comp_on = comp_raw in ("on", "true", "1", "heating", "running", "enabled")
    comp_off = comp_raw in ("off", "false", "0", "idle", "stopped", "disabled")
    comp = number(compressor_state)
    if any(
        word in mode_raw
        for word in ("legionella", "disinfection", "steriliz", "sterilis", "hygiene")
    ):
        mode = "hygiene"
    elif defrost:
        mode = "defrost"
    elif any(x in mode_raw for x in ("dhw", "hot water")):
        mode = "dhw"
    elif comp_off or (comp is not None and comp <= 0):
        mode = "idle"
    elif any(x in mode_raw for x in ("heat", "space")):
        mode = "space"
    elif mode_raw in ("idle", "off", "standby", "0"):
        mode = "idle"
    elif thermal is not None and thermal > 0 and (comp_on or not cfg.get("compressor")):
        mode = "space"
    else:
        mode = "unknown"
    measured = number(_state(states, cfg.get("measured_power")), "power")
    reported = number(_state(states, cfg.get("reported_power")), "power")
    cop = number(_state(states, cfg.get("cop")))
    electrical = None
    provenance = "unavailable"
    if measured is not None and measured >= 0:
        electrical, provenance = measured, "measured_power"
    elif reported is not None and reported >= 0:
        electrical, provenance = reported, "reported_power"
    cop = cop if cop is not None and 0 < cop <= 15 else None
    cop_provenance = "reported_cop" if cop is not None else None
    if electrical is None and thermal is not None and mode in ("space", "dhw"):
        if cop is not None:
            electrical, provenance = thermal / cop, "thermal_from_flow_and_reported_cop"
        elif cfg.get("default_cop", 2.5) > 0:
            cop = float(cfg.get("default_cop", 2.5))
            cop_provenance = "default_cop"
            electrical, provenance = thermal / cop, "thermal_from_flow_and_default_cop"
    elif (
        thermal is not None
        and thermal > 0
        and electrical is not None
        and electrical > 0
        and mode in ("space", "dhw")
    ):
        cop = thermal / electrical
        cop_provenance = (
            "calculated_from_measured_power"
            if provenance == "measured_power"
            else "calculated_from_reported_power"
        )
    return {
        "mode": mode,
        "compressor_running": True
        if comp_on or (comp is not None and comp > 0)
        else False
        if comp_off
        else None,
        "compressor_frequency": number(_state(states, cfg.get("compressor_frequency"))),
        "thermal_kw": thermal,
        "electrical_kw": electrical,
        "cop": cop,
        "flow_rate": flow,
        "provenance": provenance,
        "cop_provenance": cop_provenance,
        "flow_temp": feed,
        "return_temp": ret,
    }
