"""Sparse mixed-integer rolling-horizon heat-pump planner."""

from __future__ import annotations

import math
from time import monotonic
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, lil_matrix

from .model import advance


def plan(
    models,
    temps,
    storage,
    outdoor,
    solar,
    price,
    cop,
    low,
    high,
    absolute,
    zone_kw,
    plant_kw,
    step_minutes,
    min_on,
    min_off,
    initial_on,
    elapsed,
    *,
    weights=None,
    time_limit=5,
    cycle_penalty=0.02,
    min_heat_kw=0.1,
    terminal_weight=3.0,
    allow_floor_relaxation=False,
    dhw=None,
    reserved_slots=None,
    space_peak_fraction=None,
    flow=None,
    on_off=False,
) -> dict[str, Any]:
    """Plan zone heat dispatch. Bounds are (horizon, zones); temperatures follow each step."""
    T0 = np.asarray(temps, dtype=float).reshape(-1)
    z = len(T0)
    out = np.asarray(outdoor, dtype=float).reshape(-1)
    h = len(out)
    if z == 0 or h == 0 or len(models) != z:
        raise ValueError("models, temperatures and a non-empty forecast are required")
    reserved = (
        np.zeros(h, dtype=bool)
        if reserved_slots is None
        else np.array(reserved_slots, dtype=bool, copy=True)
    )
    if reserved.shape != (h,):
        raise ValueError("reserved_slots must have one value per step")
    peak_fraction = (
        np.zeros(h)
        if space_peak_fraction is None
        else np.asarray(space_peak_fraction, dtype=float)
    )
    if peak_fraction.shape != (h,) or not np.all(
        (0 <= peak_fraction) & (peak_fraction <= 1)
    ):
        raise ValueError("space_peak_fraction must be between zero and one per step")

    def series(x, name):
        a = np.asarray(x, dtype=float)
        if a.ndim == 0:
            a = np.full(h, float(a))
        elif a.shape == (1,):
            a = np.full(h, float(a[0]))
        if a.shape != (h,) or not np.all(np.isfinite(a)):
            raise ValueError(f"{name} must have one finite value per step")
        return a

    sun, prices, cops = (
        series(solar, "solar"),
        series(price, "price"),
        series(cop, "cop"),
    )
    if np.any(cops <= 0):
        raise ValueError("COP must be positive")

    def hz2(x, name):
        a = np.asarray(x, dtype=float)
        if a.ndim == 1 and a.shape == (z,):
            a = np.tile(a, (h, 1))
        if a.shape != (h, z) or not np.all(np.isfinite(a)):
            raise ValueError(f"{name} must have shape (horizon, zones)")
        return a

    lo, hi, amin = hz2(low, "low"), hz2(high, "high"), hz2(absolute, "absolute")
    caps = np.asarray(zone_kw, dtype=float).reshape(-1)
    if len(caps) != z or np.any(caps < 0) or plant_kw < 0 or step_minutes <= 0:
        raise ValueError("invalid capacity or step duration")
    stored = np.asarray(storage, dtype=float).reshape(-1)
    if len(stored) != z or np.any(stored < 0):
        raise ValueError("storage must be nonnegative per zone")
    if min_heat_kw < 0 or cycle_penalty < 0 or terminal_weight < 0:
        raise ValueError("penalties and minimum heat must be nonnegative")
    if weights is None:
        comfort_weights = np.ones((h, z))
    else:
        comfort_weights = np.asarray(weights, dtype=float)
        if comfort_weights.ndim == 1 and comfort_weights.shape == (z,):
            comfort_weights = np.tile(comfort_weights, (h, 1))
        if (
            comfort_weights.shape != (h, z)
            or np.any(comfort_weights < 0)
            or not np.all(np.isfinite(comfort_weights))
        ):
            raise ValueError(
                "weights must be nonnegative per zone or have shape (horizon, zones)"
            )
    dt = step_minutes / 60
    if on_off and caps.sum() > plant_kw:
        caps = caps * (plant_kw / caps.sum())
    dispatch_caps = caps
    flow_count = 0
    if flow is not None:
        flow_targets = np.asarray(flow["targets_c"], dtype=float)
        flow_caps = np.asarray(flow["zone_kw"], dtype=float)
        flow_cops = np.asarray(flow["cop"], dtype=float)
        if flow_targets.ndim == 1:
            flow_targets = np.tile(flow_targets, (h, 1))
        if flow_caps.ndim == 2:
            flow_caps = np.tile(flow_caps, (h, 1, 1))
        flow_count = flow_targets.shape[-1]
        if (
            flow_targets.shape != (h, flow_count)
            or flow_count < 1
            or flow_caps.shape != (h, flow_count, z)
            or flow_cops.shape != (h, flow_count)
            or not all(
                np.isfinite(values).all()
                for values in (flow_targets, flow_caps, flow_cops)
            )
            or np.any(flow_caps < 0)
            or np.any(flow_cops <= 0)
        ):
            raise ValueError("Invalid shared flow scenarios")
        if on_off:
            total = flow_caps.sum(axis=2, keepdims=True)
            flow_caps = flow_caps * (plant_kw / np.maximum(total, max(plant_kw, 1e-9)))
        dispatch_caps = flow_caps.max(axis=(0, 1))
    flow_changes = flow is not None and "max_step_c" in flow
    # Variable blocks: temperatures, heat, emitter state, on, starts, stops,
    # comfort slacks, and absolute-floor slack (disabled for the hard solve).
    base_nvar = 9 * h * z
    dhw_nvar = 5 * h if dhw is not None else 0
    flow_base = base_nvar + dhw_nvar
    flow_end = flow_base + h * flow_count * (1 + z)
    nvar = flow_end + (h if flow_changes else 0)
    (
        temperature_index,
        heat_index,
        storage_index,
        demand_index,
        start_index,
        stop_index,
        cold_slack_index,
        hot_slack_index,
        floor_slack_index,
    ) = np.arange(base_nvar).reshape(9, h, z)
    if dhw is not None:
        dhw_temperature, dhw_heat, dhw_active, dhw_shortfall, dhw_unmet = np.arange(
            base_nvar, flow_base
        ).reshape(5, h)
        dhw_current = float(dhw["current"])
        dhw_target = float(dhw["target"])
        dhw_minimum = float(dhw["minimum"])
        dhw_capacity = float(dhw["capacity_kwh_c"])
        dhw_loss = float(dhw.get("loss", 0))
        dhw_ambient = float(dhw.get("ambient", 20))
        dhw_draw = np.asarray(dhw.get("draw_kwh", np.zeros(h)), dtype=float)
        dhw_kw = float(dhw["kw"])
        dhw_cop = series(dhw.get("cop", cops), "dhw cop")
        dhw_blocked = np.array(dhw.get("blocked", np.zeros(h)), dtype=bool, copy=True)
        dhw_avoid_starts = np.asarray(
            dhw.get("avoid_peak_starts", np.zeros(h)), dtype=bool
        )
        dhw_active_now = bool(dhw.get("active", False))
        if any(
            values.shape != (h,) for values in (dhw_draw, dhw_blocked, dhw_avoid_starts)
        ):
            raise ValueError(
                "DHW draws, blocked periods and peak flags must have one value per step"
            )
        if (
            not np.all(np.isfinite(dhw_draw))
            or not all(
                math.isfinite(value)
                for value in (
                    dhw_current,
                    dhw_target,
                    dhw_minimum,
                    dhw_capacity,
                    dhw_ambient,
                    dhw_kw,
                )
            )
            or dhw_kw < 0
            or dhw_capacity <= 0
            or not 0 <= dhw_loss <= 1
            or dhw_minimum > dhw_target
            or dhw_minimum < 0
            or np.any(dhw_draw < 0)
            or np.any(dhw_cop <= 0)
        ):
            raise ValueError("invalid DHW parameters")
        if dhw_active_now:
            finish = (
                dhw_current * (1 - dhw_loss)
                + dhw_loss * dhw_ambient
                - dhw_draw[0] / dhw_capacity
            )
            if (
                finish + min(float(min_heat_kw), dhw_kw) * dt / dhw_capacity
                > dhw_target
            ):
                dhw_blocked[0] = True
        reserved |= dhw_blocked
        tank_floor = min(8.0, dhw_current, dhw_ambient)
        tank_ceiling = max(dhw_current, dhw_target, dhw_ambient)
        draw_slots = np.flatnonzero(dhw_draw)
        exhausted = dict(zip(draw_slots, range(nvar, nvar + len(draw_slots))))
        nvar += len(draw_slots)
    c = np.zeros(nvar)
    integrality = np.zeros(nvar, dtype=int)
    lb = np.full(nvar, -np.inf)
    ub = np.full(nvar, np.inf)
    if flow is not None:
        choice_end = flow_base + h * flow_count
        flow_on = np.arange(flow_base, choice_end).reshape(h, flow_count)
        flow_heat = np.arange(choice_end, flow_end).reshape(h, flow_count, z)
        lb[flow_on] = 0
        ub[flow_on] = 1
        integrality[flow_on] = 1
        lb[flow_heat] = 0
        ub[flow_heat] = flow_caps
        # Signed tariffs still determine the reported bill. A nominal energy
        # charge at nonpositive prices avoids optimizing for wasted heat.
        c[flow_heat] = (np.where(prices > 0, prices, 0.001)[:, None] * dt / flow_cops)[
            :, :, None
        ]
        if flow_changes:
            changing = np.arange(flow_end, flow_end + h)
            lb[changing], ub[changing], integrality[changing] = 0, 1, 1
            c[changing] = cycle_penalty
    if dhw is not None:
        for t in range(h):
            # An initially hotter cylinder is valid (for example after hygiene); it
            # can cool naturally, but the optimiser cannot add heat above target.
            lb[dhw_temperature[t]] = tank_floor
            ub[dhw_temperature[t]] = tank_ceiling
            lb[dhw_heat[t]] = 0
            ub[dhw_heat[t]] = dhw_kw
            lb[dhw_active[t]] = 0
            ub[dhw_active[t]] = 1
            integrality[dhw_active[t]] = 1
            lb[dhw_shortfall[t]] = 0
            ub[dhw_shortfall[t]] = np.inf
            lb[dhw_unmet[t]] = 0
            ub[dhw_unmet[t]] = dhw_draw[t]
            if t in exhausted:
                lb[exhausted[t]], ub[exhausted[t]], integrality[exhausted[t]] = 0, 1, 1
            c[dhw_heat[t]] = (
                (max(0.001, prices[t]) if on_off else prices[t]) / dhw_cop[t] * dt
            )
            c[dhw_active[t]] = float(cycle_penalty)
            c[dhw_shortfall[t]] = 10000 * dt * (terminal_weight if t == h - 1 else 1)
            c[dhw_unmet[t]] = 1_000_000
    for t in range(h):
        for j in range(z):
            m = models[j]
            ret = float(m.retention)
            if not 0 <= ret <= 1:
                raise ValueError("retention must be in [0,1]")
            # Cheap, finite temperature envelope for the solver.
            lb[temperature_index[t, j]] = -50
            ub[temperature_index[t, j]] = 100
            lb[heat_index[t, j]] = 0
            ub[heat_index[t, j]] = min(float(dispatch_caps[j]), float(plant_kw))
            lb[storage_index[t, j]] = 0
            ub[storage_index[t, j]] = max(float(dispatch_caps[j]), float(stored[j]))
            for index in (demand_index, start_index, stop_index):
                lb[index[t, j]] = 0
                ub[index[t, j]] = 1
                integrality[index[t, j]] = 1
            if dispatch_caps[j] <= 0 or plant_kw <= 0:
                ub[demand_index[t, j]] = 0
            lb[cold_slack_index[t, j]] = 0
            ub[hot_slack_index[t, j]] = np.inf
            lb[hot_slack_index[t, j]] = 0
            lb[floor_slack_index[t, j]] = 0
            ub[floor_slack_index[t, j]] = 0
            # Large but finite comfort penalties; tariff term is currency per thermal kWh.
            comfort_weight = float(comfort_weights[t, j]) * 10000
            c[cold_slack_index[t, j]] = c[hot_slack_index[t, j]] = comfort_weight * dt
            if t == h - 1:
                c[cold_slack_index[t, j]] = c[hot_slack_index[t, j]] = (
                    comfort_weight * dt * float(terminal_weight)
                )
            if flow is None:
                c[heat_index[t, j]] = (
                    (max(0.001, prices[t]) if on_off else prices[t]) / cops[t] * dt
                )
            c[start_index[t, j]] = float(cycle_penalty)
            c[floor_slack_index[t, j]] = 1_000_000.0 * dt
    A = []
    L = []
    U = []

    def row(items, lower=-np.inf, upper=np.inf):
        A.append(items)
        L.append(lower)
        U.append(upper)

    for t in range(h):
        for j, m in enumerate(models):
            r = float(m.retention)
            loss = float(m.loss)
            gain = float(m.gain)
            solar_gain = float(m.solar)
            coup = tuple(m.coupling)
            # Emitter storage is state at end of interval.
            row(
                {
                    storage_index[t, j]: 1,
                    heat_index[t, j]: -(1 - r),
                    **({storage_index[t - 1, j]: -r} if t else {}),
                },
                r * float(storage[j]) if t == 0 else 0,
                r * float(storage[j]) if t == 0 else 0,
            )
            d = {temperature_index[t, j]: 1, storage_index[t, j]: -gain}
            rhs = loss * out[t] + solar_gain * sun[t]
            if t:
                d[temperature_index[t - 1, j]] = -(1 - loss)
            else:
                rhs += (1 - loss) * T0[j]
            for k in range(z):
                if k == j:
                    continue
                coeff = float(coup[k])
                if t:
                    d[temperature_index[t - 1, k]] = (
                        d.get(temperature_index[t - 1, k], 0) - coeff
                    )
                else:
                    rhs += coeff * T0[k]
                if t:
                    d[temperature_index[t - 1, j]] = (
                        d.get(temperature_index[t - 1, j], 0) + coeff
                    )
                else:
                    rhs -= coeff * T0[j]
            row(d, rhs, rhs)
            qmin = (
                float(dispatch_caps[j])
                if on_off and flow is None
                else min(float(min_heat_kw), float(dispatch_caps[j]))
            )
            row(
                {heat_index[t, j]: 1, demand_index[t, j]: -float(dispatch_caps[j])},
                upper=0,
            )
            qmin_row = {heat_index[t, j]: 1, demand_index[t, j]: -qmin}
            if dhw is not None:
                # The thermostat and dwell state may stay on while the valve
                # diverts all plant output to DHW.
                qmin_row[dhw_active[t]] = qmin
            if reserved[t]:
                qmin_row[demand_index[t, j]] = 0
            row(qmin_row, lower=0)
            row({cold_slack_index[t, j]: 1, temperature_index[t, j]: 1}, lower=lo[t, j])
            row(
                {hot_slack_index[t, j]: 1, temperature_index[t, j]: -1}, lower=-hi[t, j]
            )
            row(
                {temperature_index[t, j]: 1, floor_slack_index[t, j]: 1},
                lower=amin[t, j],
            )
        plant_row = {heat_index[t, j]: 1 for j in range(z)}
        if dhw is not None:
            plant_row[dhw_heat[t]] = 1
        row(plant_row, upper=0.0 if reserved[t] else float(plant_kw))
        if flow is not None:
            # One plant-level choice governs both emitters in the interval.
            row({index: 1 for index in flow_on[t]}, 1, 1)
            if t and flow.get("sustained"):
                for k in range(flow_count):
                    row({flow_on[t, k]: 1, flow_on[0, k]: -1}, 0, 0)
            if flow_changes:
                limit = flow["max_step_c"]
                difference = dict(zip(flow_on[t], flow_targets[t]))
                initial = flow["initial_c"] if t == 0 else 0
                if t:
                    difference.update(zip(flow_on[t - 1], -flow_targets[t - 1]))
                row(difference | {changing[t]: -limit}, upper=initial)
                row(difference | {changing[t]: limit}, lower=initial)
                hold_start = max(0, t + 1 - flow["hold_steps"])
                row({index: 1 for index in changing[hold_start : t + 1]}, upper=1)
                # Reserve a planning interval for the water to reach the new target.
                row(
                    {heat_index[t, j]: 1 for j in range(z)} | {changing[t]: plant_kw},
                    upper=plant_kw,
                )
                if reserved[t]:
                    ub[changing[t]] = 0
                if dhw is not None:
                    row({changing[t]: 1, dhw_active[t]: 1}, upper=1)
            for j in range(z):
                row(
                    {
                        heat_index[t, j]: 1,
                        **{index: -1 for index in flow_heat[t, :, j]},
                    },
                    0,
                    0,
                )
                for k in range(flow_count):
                    row(
                        {flow_heat[t, k, j]: 1, flow_on[t, k]: -flow_caps[t, k, j]},
                        upper=0,
                    )
                if on_off and not reserved[t]:
                    # Binary room calls select the estimated emitter output
                    # of the shared target, subject to a DHW valve diversion.
                    full = float(dispatch_caps[j])
                    delivery = {heat_index[t, j]: 1, demand_index[t, j]: -full} | dict(
                        zip(flow_on[t], -flow_caps[t, :, j])
                    )
                    if dhw is not None:
                        delivery[dhw_active[t]] = full
                    row(delivery, lower=-full)
        if dhw is not None:
            qmin_dhw = min(float(min_heat_kw), dhw_kw)
            for j in range(z):
                row(
                    {heat_index[t, j]: 1, dhw_active[t]: float(dispatch_caps[j])},
                    upper=float(dispatch_caps[j]),
                )
            row({dhw_heat[t]: 1, dhw_active[t]: -dhw_kw}, upper=0)
            row({dhw_heat[t]: 1, dhw_active[t]: -qmin_dhw}, lower=0)
            if reserved[t] or (t == 0 and dhw.get("request_blocked_first")):
                ub[dhw_active[t]] = 0
            if dhw_avoid_starts[t]:
                if t:
                    row({dhw_active[t]: 1, dhw_active[t - 1]: -1}, upper=0)
                elif not dhw_active_now:
                    ub[dhw_active[t]] = 0
            if t == 0 and dhw_active_now and not reserved[t]:
                lb[dhw_active[t]] = ub[dhw_active[t]] = 1
            rhs = dhw_loss * dhw_ambient - dhw_draw[t] / dhw_capacity
            d = {
                dhw_temperature[t]: 1,
                dhw_heat[t]: -dt / dhw_capacity,
                dhw_unmet[t]: -1 / dhw_capacity,
            }
            if t:
                d[dhw_temperature[t - 1]] = -(1 - dhw_loss)
            else:
                rhs += (1 - dhw_loss) * dhw_current
            row(d, rhs, rhs)
            # Reserve comfort may be violated temporarily after a draw; report and
            # price the shortfall explicitly, with terminal recovery weighted more.
            row({dhw_shortfall[t]: 1, dhw_temperature[t]: 1}, lower=dhw_minimum)
            if t in exhausted:
                # Draws precede new heat within a slot. Water can go unserved
                # only once the available tank energy is actually exhausted.
                before_heat = {dhw_unmet[t]: 1 / dhw_capacity}
                immediate = dhw_loss * dhw_ambient - dhw_draw[t] / dhw_capacity
                if t:
                    before_heat[dhw_temperature[t - 1]] = 1 - dhw_loss
                else:
                    immediate += (1 - dhw_loss) * dhw_current
                row(before_heat, lower=tank_floor - immediate)
                row({dhw_unmet[t]: 1, exhausted[t]: -dhw_draw[t]}, upper=0)
                span = tank_ceiling - tank_floor
                row(
                    before_heat | {exhausted[t]: span},
                    upper=tank_floor - immediate + span,
                )
                row(before_heat | {dhw_shortfall[t]: 1}, lower=dhw_minimum - immediate)
            # A protected-cycle temperature above target may cool naturally;
            # discretionary DHW can restart only once it has cooled to target.
            row({dhw_temperature[t]: 1, dhw_active[t]: 150.0}, upper=dhw_target + 150.0)
            if dhw.get("regular_cycle") and (t + 1 == h or not reserved[t + 1]):
                # The FTC finishes a regular cycle at its target. Until the
                # last slot of a cycle, assume it runs at useful output.
                finish = {dhw_temperature[t]: 1, dhw_active[t]: -150.0}
                if t + 1 < h:
                    finish[dhw_active[t + 1]] = 150.0
                    rate = 0.75 * dhw_kw
                    row(
                        {
                            dhw_heat[t]: 1,
                            dhw_active[t]: -rate,
                            dhw_active[t + 1]: -rate,
                        },
                        lower=-rate,
                    )
                row(finish, lower=dhw_target - 0.5 - 150.0)
    # State and switching constraints. u_t-u_(t-1)=start-stop.
    init = np.asarray(initial_on, dtype=int).reshape(-1)
    age = np.asarray(elapsed, dtype=float).reshape(-1)
    on_dwell = np.asarray(min_on, dtype=float)
    off_dwell = np.asarray(min_off, dtype=float)
    if on_dwell.ndim == 0:
        on_dwell = np.full(z, float(on_dwell))
    if off_dwell.ndim == 0:
        off_dwell = np.full(z, float(off_dwell))
    on_dwell = on_dwell.reshape(-1)
    off_dwell = off_dwell.reshape(-1)
    if len(init) != z or len(age) != z or len(on_dwell) != z or len(off_dwell) != z:
        raise ValueError(
            "initial_on, elapsed, min_on and min_off must have one value per zone"
        )
    if np.any(age < 0) or np.any(on_dwell < 0) or np.any(off_dwell < 0):
        raise ValueError("dwell times and elapsed must be nonnegative")
    peak_demand = []
    locked_heat = np.zeros((h, z))
    for j in range(z):
        dwell = on_dwell[j] if init[j] else off_dwell[j]
        locked = min(h, int(math.ceil(max(0.0, dwell - age[j]) / step_minutes)))
        # An existing minimum run may finish. A new run cannot start or
        # extend into blocked space-heating slots to meet comfort targets.
        for t in range(locked, h):
            if peak_fraction[t] and ub[demand_index[t, j]] > 0:
                peak_demand.append(demand_index[t, j])
        for t in range(locked):
            ub[demand_index[t, j]] = lb[demand_index[t, j]] = int(init[j])
            if init[j] and not reserved[t]:
                locked_heat[t, j] = min(dispatch_caps[j], plant_kw)
        for t in range(h):
            d = {demand_index[t, j]: 1, start_index[t, j]: -1, stop_index[t, j]: 1}
            if t:
                d[demand_index[t - 1, j]] = -1
            row(d, float(init[j]) if t == 0 else 0, float(init[j]) if t == 0 else 0)
            # A switch cannot both start and stop in one interval.
            row({start_index[t, j]: 1, stop_index[t, j]: 1}, upper=1)
            for transition_index, dwell, onval in (
                (start_index, on_dwell[j], 1),
                (stop_index, off_dwell[j], 0),
            ):
                steps = max(1, int(math.ceil(float(dwell) / step_minutes)))
                # Starting a run requires its minimum duration, truncated at horizon.
                indices = range(t, min(h, t + steps))
                count = len(list(indices))
                if onval:
                    # A start requires the zone to stay on for its minimum run.
                    row(
                        {
                            **{demand_index[s, j]: 1 for s in indices},
                            transition_index[t, j]: -count,
                        },
                        lower=0,
                    )
                else:
                    # A stop requires the zone to stay off for its minimum rest.
                    row(
                        {
                            **{demand_index[s, j]: -1 for s in indices},
                            transition_index[t, j]: -count,
                        },
                        lower=-count,
                    )
    # Sparse matrix assembly.
    mat = lil_matrix((len(A), nvar), dtype=float)
    for i, r in enumerate(A):
        for k, v in r.items():
            mat[i, k] = v
    constraints = LinearConstraint(mat.tocsr(), L, U)
    if peak_demand:
        # Do not buy a peak-free plan by overheating before the peak. Allow
        # warmth already in the emitters and unavoidable minimum-run heat.
        coasting, emitter = T0, stored
        for t in range(np.flatnonzero(peak_fraction)[-1] + 1):
            coasting, emitter = advance(
                models, coasting, emitter, out[t], locked_heat[t], sun[t]
            )
            ub[hot_slack_index[t]] = np.maximum(
                0, np.maximum(coasting, amin[t]) - hi[t]
            )
    peak_free_ub = ub.copy()
    peak_free_ub[peak_demand] = 0
    hard_budget = float(time_limit) * (0.75 if allow_floor_relaxation else 1.0)
    deadline = monotonic() + float(time_limit)
    res = milp(
        c,
        integrality=integrality,
        bounds=Bounds(lb, peak_free_ub),
        constraints=constraints,
        options={"time_limit": hard_budget},
    )
    peak_needed = res.status == 2 and bool(peak_demand)
    peak_for_tank = False
    peak_limited = False
    service_constraints = (constraints,)
    service_result = None
    water_shortfall = None
    if dhw is not None and peak_demand and (res.x is not None or peak_needed):
        service = np.zeros(nvar)
        service[dhw_shortfall] = dt
        service[dhw_shortfall[-1]] *= max(1, terminal_weight)
        service[dhw_unmet] = 100
        water_shortfall = float(service @ res.x) if res.x is not None else None
        if peak_needed or water_shortfall > 1e-7:
            # Hold room floors hard and establish the achievable tank service
            # before a peak-electricity budget can crowd recovery out.
            service_result = milp(
                service,
                integrality=integrality,
                bounds=Bounds(lb, ub),
                constraints=constraints,
                options={"time_limit": max(0.001, (deadline - monotonic()) * 0.45)},
            )
            if service_result.x is not None:
                best_service = float(service @ service_result.x)
                if peak_needed or best_service < water_shortfall - 1e-7:
                    peak_for_tank = not peak_needed
                    peak_needed = True
                    peak_limited = service_result.status != 0
                    service_constraints += (
                        LinearConstraint(
                            csr_matrix(service.reshape(1, -1)), ub=best_service + 1e-7
                        ),
                    )
                else:
                    service_result = None
    if peak_needed and service_result is not None and service_result.x is None:
        res = service_result
    if peak_needed and (service_result is None or service_result.x is not None):
        # Minimise peak electricity across the shared plant, then optimise
        # cost and comfort while preserving both the rooms and tank service.
        peak_energy = np.zeros(nvar)
        if flow is None:
            peak_energy[heat_index] = (peak_fraction * dt / cops)[:, None]
        else:
            peak_energy[flow_heat] = (peak_fraction[:, None] * dt / flow_cops)[
                :, :, None
            ]
        if dhw is not None:
            peak_energy[dhw_heat] = peak_fraction * dt / dhw_cop
        res = milp(
            peak_energy,
            integrality=integrality,
            bounds=Bounds(lb, ub),
            constraints=service_constraints,
            options={"time_limit": max(0.001, (deadline - monotonic()) * 0.65)},
        )
        if (
            res.x is None
            and service_result is not None
            and service_result.x is not None
        ):
            res = service_result
            peak_limited = True
        if res.x is not None:
            peak_limited |= res.status != 0
            peak_budget = LinearConstraint(
                csr_matrix(peak_energy.reshape(1, -1)),
                ub=float(peak_energy @ res.x) + 1e-6,
            )
            if deadline > monotonic():
                refined = milp(
                    c,
                    integrality=integrality,
                    bounds=Bounds(lb, ub),
                    constraints=(*service_constraints, peak_budget),
                    options={"time_limit": max(0.001, deadline - monotonic())},
                )
                if refined.x is not None:
                    res = refined
                else:
                    peak_limited = True
            else:
                peak_limited = True
    floor_relaxed = False
    if res.status == 2 and allow_floor_relaxation:
        # The second solve is diagnostic only and is explicitly reported as such.
        for t in range(h):
            for j in range(z):
                ub[floor_slack_index[t, j]] = np.inf
        if dhw is not None:
            # Try a diagnostic that still meets the cylinder reserve. It
            # should not sacrifice the whole tank for incremental indoor heat.
            ub[dhw_shortfall] = 0
            res = milp(
                c,
                integrality=integrality,
                bounds=Bounds(lb, ub),
                constraints=constraints,
                options={"time_limit": max(0.001, (deadline - monotonic()) * 0.65)},
            )
            ub[dhw_shortfall] = np.inf
            c[dhw_shortfall] = c[floor_slack_index[0, 0]] * (z + 1)
            c[dhw_shortfall[-1]] *= terminal_weight
        if res.x is None:
            res = milp(
                c,
                integrality=integrality,
                bounds=Bounds(lb, ub),
                constraints=constraints,
                options={"time_limit": max(0.001, deadline - monotonic())},
            )
        floor_relaxed = True

    def baseline_plan():
        bt = np.empty((h, z))
        bq = np.zeros((h, z))
        bu = np.zeros((h, z), bool)
        prev = T0.copy()
        st = stored.copy()
        state = init.copy()
        age_now = age.copy()
        for t in range(h):
            old = prev.copy()
            requested = np.zeros(z, dtype=bool)
            for j, m in enumerate(models):
                want = old[j] < lo[t, j]
                dwell = on_dwell[j] if state[j] else off_dwell[j]
                if age_now[j] < dwell:
                    want = bool(state[j])
                requested[j] = want and caps[j] > 0 and plant_kw > 0
            # Preserve active dwell commitments, then allocate remaining capacity
            # in zone order to thermostat calls that fit.
            plant_busy = reserved[t] or (dhw is not None and dhw_active_now and t == 0)
            remaining = 0.0 if plant_busy else float(plant_kw)
            for j in range(z):
                if requested[j] and state[j] and age_now[j] < on_dwell[j]:
                    amount = min(float(caps[j]), remaining)
                    if amount + 1e-9 >= min(min_heat_kw, float(caps[j])):
                        bq[t, j] = amount
                        remaining -= amount
            for j in range(z):
                if requested[j] and bq[t, j] == 0:
                    amount = min(float(caps[j]), remaining)
                    if amount + 1e-9 >= min(min_heat_kw, float(caps[j])):
                        bq[t, j] = amount
                        remaining -= amount
            bu[t] = requested if plant_busy else bq[t] > 1e-9
            for j in range(z):
                if bu[t, j] == state[j]:
                    age_now[j] += step_minutes
                else:
                    state[j] = bu[t, j]
                    age_now[j] = step_minutes
            for j, m in enumerate(models):
                st[j] = m.retention * st[j] + (1 - m.retention) * bq[t, j]
                prev[j] = (
                    old[j]
                    + m.loss * (out[t] - old[j])
                    + sum(m.coupling[k] * (old[k] - old[j]) for k in range(z) if k != j)
                    + m.gain * st[j]
                    + m.solar * sun[t]
                )
            bt[t] = prev
        return bt, bq, bu

    bt, bq, bu = baseline_plan()

    def metrics(temp, heat, demand):
        discomfort = np.maximum(lo - temp, 0) + np.maximum(temp - hi, 0)
        return float(np.sum(heat * (prices / cops)[:, None]) * dt), float(
            np.sum(discomfort) * dt
        )

    bc, bcomfort = metrics(bt, bq, bu)
    if res.x is None:
        return {
            "status": "infeasible" if res.status == 2 else "timeout",
            "temperature": [],
            "heat": [],
            "demand": [],
            "cost": None,
            "comfort_degree_hours": None,
            "baseline": {
                "cost": bc,
                "comfort_degree_hours": bcomfort,
                "temperature": bt.tolist(),
                "heat": bq.tolist(),
                "demand": bu.tolist(),
            },
            **({"baseline_scope": "space_only"} if dhw is not None else {}),
            "explanation": f"No feasible plan returned ({'infeasible constraints' if res.status == 2 else 'solver time limit or failure'}).",
            "solver_message": str(res.message),
        }
    temp = res.x[temperature_index]
    heat = res.x[heat_index]
    demand = res.x[demand_index] > 0.5
    space_cost, comfort = metrics(temp, heat, demand)
    flow_result = {}
    if flow is not None:
        by_target = np.maximum(0, res.x[flow_heat]).sum(axis=2)
        electrical_by_slot = (by_target / flow_cops).sum(axis=1) * dt
        space_cost = float(electrical_by_slot @ prices)
        space_active = by_target.sum(axis=1) > 1e-6
        if dhw is not None:
            space_active &= res.x[dhw_active] < 0.5
        schedule = [
            float(targets[np.argmax(choice)])
            for targets, choice in zip(flow_targets, res.x[flow_on])
        ]
        flow_result = {
            "flow": {
                "planned_c": [
                    value if active else None
                    for value, active in zip(schedule, space_active)
                ],
                "schedule_c": schedule,
            },
            "space_electrical_kwh": float(electrical_by_slot.sum()),
        }
    dhw_cost = (
        float(np.sum(res.x[dhw_heat] * prices / dhw_cop) * dt)
        if dhw is not None
        else 0.0
    )
    floor_degree_hours = float(
        sum(res.x[floor_slack_index[t, j]] for t in range(h) for j in range(z)) * dt
    )
    status = (
        "absolute_minimum_unreachable"
        if floor_relaxed
        else ("optimal" if res.status == 0 and not peak_limited else "feasible_limit")
    )
    summary = _summary(temp, heat, demand, space_cost, comfort, status, dt)
    if floor_relaxed:
        summary = f"Diagnostic plan relaxes the absolute minimum by {floor_degree_hours:.2f} degree-hours; hard-floor dispatch is infeasible."
    if dhw is not None:
        summary += (
            f" Combined modelled electricity cost {space_cost + dhw_cost:.2f} GBP."
        )
    return {
        "status": status,
        **({"peak_space_needed": True} if peak_needed else {}),
        **({"peak_for_tank": True} if peak_for_tank else {}),
        "temperature": temp.tolist(),
        "heat": heat.tolist(),
        "demand": demand.tolist(),
        "cost": space_cost + dhw_cost,
        "comfort_degree_hours": comfort,
        "absolute_degree_hours": floor_degree_hours,
        "baseline": {
            "cost": bc,
            "comfort_degree_hours": bcomfort,
            "temperature": bt.tolist(),
            "heat": bq.tolist(),
            "demand": bu.tolist(),
        },
        "explanation": summary,
        "solver_message": str(res.message),
        **flow_result,
        **({"baseline_scope": "space_only"} if dhw is not None else {}),
        **(
            {
                "dhw": {
                    "current": dhw_current,
                    "predicted_temperature": res.x[dhw_temperature].tolist(),
                    "heat": res.x[dhw_heat].tolist(),
                    "active": (res.x[dhw_active] > 0.5).tolist(),
                    "cost": dhw_cost,
                    "reserve_shortfall": res.x[dhw_shortfall].tolist(),
                    "reserve_degree_hours": float(np.sum(res.x[dhw_shortfall]) * dt),
                    "unmet_draw_kwh": float(np.sum(res.x[dhw_unmet])),
                },
                "space_cost": space_cost,
                "baseline_comparison": "space_only_baseline_not_comparable_to_joint_cost",
            }
            if dhw is not None
            else {}
        ),
    }


def _summary(temp, heat, demand, cost, comfort, status, dt):
    """Stable human-readable status; retain solver detail separately for diagnostics."""
    active = int(np.count_nonzero(demand))
    label = "Optimal plan" if status == "optimal" else "Feasible plan"
    return (
        f"{label} across {len(temp)} steps; "
        f"{active} zone-step heating decisions, {np.sum(heat) * dt:.2f} kWh thermal, "
        f"modelled cost {cost:.2f}, comfort deviation {comfort:.2f} degree-hours."
    )
