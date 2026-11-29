"""Small, bounded thermal models for replay and rolling optimisation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class ZoneModel:
    loss: float
    gain: float
    retention: float
    coupling: tuple[float, ...]
    solar: float = 0.0


@dataclass(frozen=True)
class FitResult:
    models: tuple[ZoneModel, ...]
    storage: tuple[float, ...]
    metrics: dict
    ready: bool


def advance(models: Sequence[ZoneModel], temps, storage, outdoor, heat, solar):
    """Advance one interval. Heat and storage are thermal kW; temperatures °C."""
    t = np.asarray(temps, dtype=float)
    q = np.asarray(heat, dtype=float)
    s = np.asarray(storage, dtype=float)
    n = len(models)
    if t.shape != (n,) or q.shape != (n,) or s.shape != (n,):
        raise ValueError("temps, heat and storage must have one value per model")
    next_t = np.empty(n, dtype=float)
    next_s = np.empty(n, dtype=float)
    for i, m in enumerate(models):
        next_s[i] = m.retention * s[i] + (1.0 - m.retention) * q[i]
        coupling = sum(m.coupling[j] * (t[j] - t[i]) for j in range(n) if j != i)
        next_t[i] = (
            t[i]
            + m.loss * (float(outdoor) - t[i])
            + coupling
            + m.gain * next_s[i]
            + m.solar * float(solar)
        )
    return next_t, next_s


def _bounded_fit(x, y, upper):
    """Nonnegative least squares with a small pure-NumPy fallback."""
    informed = np.any(np.abs(x) > 1e-9, axis=0)
    coefficients = np.zeros(x.shape[1])
    if not informed.any():
        return coefficients
    x, upper = x[:, informed], upper[informed]
    try:
        from scipy.optimize import lsq_linear

        beta = lsq_linear(x, y, bounds=(np.zeros(x.shape[1]), upper), lsmr_tol="auto").x
    except ImportError:
        # Projected gradient descent, sufficient for the small per-zone systems.
        a = x.T @ x
        b = x.T @ y
        eig = np.linalg.norm(a, 2)
        beta = np.zeros(x.shape[1])
        for _ in range(1200):
            beta = np.clip(beta - (a @ beta - b) / max(eig, 1e-12), 0, upper)
    coefficients[informed] = beta
    return coefficients


def _bound_passive_coefficients(beta, zones):
    """Keep every zone's current-temperature coefficient nonnegative."""
    loss = beta[0]
    coupling = beta[1 : 1 + zones]
    total = loss + coupling.sum()
    if total > 0.95:
        beta = beta.copy()
        beta[: 1 + zones] *= 0.95 / total
    return beta


def _rmse(errors):
    return float(np.sqrt(np.mean(np.square(errors)))) if len(errors) else None


def training_split(rows, step_minutes):
    days_steps = max(1, 24 * 60 // step_minutes)
    # Keep the chronological tail. Grow it towards a full day once there is
    # enough history to reserve one without consuming the initial training day.
    holdout = max(1, rows // 5, min(days_steps, rows - days_steps - 1))
    return min(max(2, rows - holdout), rows - 1)


def fit(
    temperatures, outdoor, heat, solar, kinds, step_minutes, *, room_observations=None
) -> FitResult:
    """Fit bounded models; rows are chronological interval starts.

    Missing observations are NaN. A later chronological tail is reserved for
    multistep validation; no validation observations are used in coefficient fit.
    """
    t = np.asarray(temperatures, dtype=float)
    o, q, sun = (np.asarray(v, dtype=float) for v in (outdoor, heat, solar))
    if t.ndim != 2:
        raise ValueError("temperatures must have shape (n, zones)")
    rows, zones = t.shape
    if o.shape != (rows,) or sun.shape != (rows,) or q.shape != t.shape:
        raise ValueError("outdoor/solar must be (n,), heat must match temperatures")
    if len(kinds) != zones or step_minutes <= 0:
        raise ValueError("one emitter kind per zone and positive step_minutes required")
    # Hold out the final 20%, growing to at least one day when data allows.
    split = training_split(rows, step_minutes)
    full_holdout = rows - split >= 24 * 60 // step_minutes
    models, storage = [], []
    per_zone = []
    dt_scale = step_minutes / 30.0
    for i in range(zones):
        underfloor = (
            "floor" in str(kinds[i]).lower() or "under" in str(kinds[i]).lower()
        )
        retention_ref = (
            np.linspace(0.55, 0.995, 20) if underfloor else np.linspace(0.02, 0.65, 20)
        )
        retention_grid = retention_ref**dt_scale
        default_loss = 0.025 * dt_scale
        default_gain = (0.08 if underfloor else 0.12) * dt_scale
        # Per-step bounds scale with interval duration. The passive terms are
        # subsequently projected together, preserving a nonnegative self term.
        upper = np.array(
            [0.35 * dt_scale]
            + [0.08 * dt_scale] * zones
            + [0.8 * dt_scale, 0.08 * dt_scale]
        )
        best = None
        for retention in retention_grid:
            rows_x, ys = [], []
            state = 0.0
            heating_intervals = 0
            # Storage is initialized at zero for each contiguous usable sequence.
            for k in range(split - 1):
                if not (
                    np.isfinite(t[k, i])
                    and np.isfinite(t[k + 1, i])
                    and np.isfinite(o[k])
                    and np.isfinite(q[k, i])
                    and np.isfinite(sun[k])
                    and np.isfinite(t[k]).all()
                ):
                    state = 0.0
                    continue
                state = retention * state + (1 - retention) * q[k, i]
                features = [o[k] - t[k, i]]
                features.extend(
                    (t[k, j] - t[k, i]) if j != i else 0.0 for j in range(zones)
                )
                features.append(state)
                features.append(sun[k])
                rows_x.append(features)
                ys.append(t[k + 1, i] - t[k, i])
                heating_intervals += q[k, i] > 0.1
            if len(ys) < max(12, zones * 5):
                continue
            if (
                not full_holdout
                and min(heating_intervals, len(ys) - heating_intervals) < 3
            ):
                continue
            x, y = np.asarray(rows_x), np.asarray(ys)
            fit_x, fit_y = x, y
            minimum = np.zeros(x.shape[1])
            if not full_holdout:
                # A partial day cannot reliably separate weather losses from
                # background heat, or identify emitter output from a few
                # calls. Shrink those two coefficients towards their priors
                # rather than swapping the entire model for a default when
                # a small change in sampling puts an estimate on its bound.
                prior = np.zeros((2, x.shape[1]))
                prior[0, 0] = max(1.0, float(np.median(np.abs(x[:, 0])))) * np.sqrt(2)
                prior[1, -2] = max(1.0, float(np.max(x[:, -2]))) * np.sqrt(6)
                fit_x = np.vstack((x, prior))
                fit_y = np.r_[
                    y, prior[0, 0] * default_loss, prior[1, -2] * default_gain
                ]
                # Background gains can make a partial day look loss-free.
                # Keep a conservative positive loss until it can be validated.
                minimum[0] = default_loss * 0.15
            beta = _bound_passive_coefficients(
                minimum + _bounded_fit(fit_x, fit_y - fit_x @ minimum, upper - minimum),
                zones,
            )
            err = float(np.mean((x @ beta - y) ** 2))
            if best is None or err < best[0]:
                best = (err, retention, beta, len(ys))
        if best is None:
            # Conservative 30-minute response priors, duration-scaled for the
            # requested sample interval; these are shadow-plan fallbacks only.
            model = ZoneModel(
                default_loss,
                default_gain,
                (0.74 if underfloor else 0.30) ** dt_scale,
                tuple(0.0 for _ in range(zones)),
                0.0,
            )
            per_zone.append(
                {
                    "samples": 0,
                    "active_samples": 0,
                    "idle_samples": 0,
                    "active_episodes": 0,
                    "idle_episodes": 0,
                    "train_rmse": None,
                    "validation_rmse": None,
                }
            )
        else:
            err, ret, b, count = best
            model = ZoneModel(
                float(b[0]),
                float(b[1 + zones]),
                float(ret),
                tuple(float(b[1 + j]) if j != i else 0.0 for j in range(zones)),
                float(b[-1]),
            )
            per_zone.append(
                {
                    "samples": int(count),
                    "train_rmse": float(np.sqrt(err)),
                    "validation_rmse": None,
                }
            )
        models.append(model)
        # Current state is the last observed command propagated through valid history.
        state = 0.0
        for k in range(rows - 1):
            if np.isfinite(q[k, i]):
                state = model.retention * state + (1 - model.retention) * q[k, i]
        storage.append(float(state))

    # Rolling-origin evaluation: every forecast begins from an observed tail
    # temperature, but uses only known held-out inputs after that origin.
    forecast_steps = {
        "1h": max(1, int(np.ceil(60 / step_minutes))),
        "3h": max(1, int(np.ceil(180 / step_minutes))),
        "6h": max(1, int(np.ceil(360 / step_minutes))),
        "overnight": max(1, int(np.ceil(8 * 60 / step_minutes))),
    }
    state_history = np.zeros((rows, zones), dtype=float)
    for k in range(rows - 1):
        for z, m in enumerate(models):
            if np.isfinite(q[k, z]):
                state_history[k + 1, z] = (
                    m.retention * state_history[k, z] + (1 - m.retention) * q[k, z]
                )
    validation_counts = []
    for i, model in enumerate(models):
        forecasts = {}
        room_series = room_observations[i] if room_observations is not None else {}
        room_scores = {sensor: {} for sensor in room_series}
        validated_runs = {True: set(), False: set()}
        heldout_solo_runs = set()
        run_start = np.arange(rows)
        for k in range(max(1, split), rows):
            if np.isfinite(q[k - 1 : k + 1, i]).all() and (q[k - 1, i] > 0.1) == (
                q[k, i] > 0.1
            ):
                run_start[k] = run_start[k - 1]

        for label, length in forecast_steps.items():
            entries = []
            persistence_errors = []
            solo_forecast_errors = []
            solo_without_heat_errors = []
            room_errors = {sensor: [] for sensor in room_series}
            for origin in range(max(0, split - 1), rows - length):
                if not np.isfinite(t[origin]).all():
                    continue
                pred = t[origin].copy()
                states = state_history[origin].copy()
                qvals = q[origin : origin + length]
                if (
                    not np.isfinite(o[origin : origin + length]).all()
                    or not np.isfinite(sun[origin : origin + length]).all()
                    or not np.isfinite(qvals).all()
                    or not np.isfinite(t[origin + 1 : origin + length + 1]).all()
                ):
                    continue
                for k in range(origin, origin + length):
                    pred, states = advance(models, pred, states, o[k], q[k], sun[k])
                err = float(pred[i] - t[origin + length, i])
                active = bool(np.mean(qvals[:, i]) > 0.1)
                entries.append((err, active))
                persistence_errors.append(t[origin, i] - t[origin + length, i])
                if label == "1h":
                    calls = qvals[:, i] > 0.1
                    if calls.all() or not calls.any():
                        validated_runs[bool(calls[0])].add(int(run_start[origin]))
                    if calls.all() and np.all((qvals > 0.1).sum(axis=1) == 1):
                        heldout_solo_runs.add(int(run_start[origin]))
                        unheated = t[origin].copy()
                        residual = state_history[origin].copy()
                        for k in range(origin, origin + length):
                            unheated_q = q[k].copy()
                            unheated_q[i] = 0.0
                            unheated, residual = advance(
                                models, unheated, residual, o[k], unheated_q, sun[k]
                            )
                        solo_forecast_errors.append(err)
                        solo_without_heat_errors.append(
                            unheated[i] - t[origin + length, i]
                        )
                for sensor, readings in room_series.items():
                    first, last = readings[origin], readings[origin + length]
                    if np.isfinite(first) and np.isfinite(last):
                        # The planner translates zone changes using the room offset at origin.
                        room_errors[sensor].append(
                            float(first + pred[i] - t[origin, i] - last)
                        )
            for sensor, errors in room_errors.items():
                room_scores[sensor][label] = {
                    "samples": len(errors),
                    "rmse": _rmse(errors),
                    "max_error": max(map(abs, errors), default=None),
                    "bias": float(np.mean(errors)) if errors else None,
                    "eligible_zone_forecasts": len(entries),
                }
            es = np.array([x[0] for x in entries], dtype=float)

            def subset_rmse(active):
                selected = [e for e, is_active in entries if is_active == active]
                return (
                    float(np.sqrt(np.mean(np.square(selected)))) if selected else None
                )

            forecasts[label] = {
                "samples": int(len(entries)),
                "rmse": float(np.sqrt(np.mean(np.square(es)))) if len(es) else None,
                "bias": float(np.mean(es)) if len(es) else None,
                "solo_rmse": _rmse(solo_forecast_errors),
                "solo_without_heat_rmse": _rmse(solo_without_heat_errors),
                "persistence_rmse": _rmse(persistence_errors),
                "heating_rmse": subset_rmse(True),
                "cooling_rmse": subset_rmse(False),
            }
        per_zone[i]["forecasts"] = forecasts
        per_zone[i]["rooms"] = room_scores
        per_zone[i]["holdout_solo_episodes"] = len(heldout_solo_runs)
        per_zone[i]["holdout_heating_episodes"] = len(validated_runs[True])
        per_zone[i]["holdout_idle_episodes"] = len(validated_runs[False])
        per_zone[i]["validation_rmse"] = max(
            (v["rmse"] for v in forecasts.values() if v["rmse"] is not None),
            default=None,
        )
        per_zone[i]["validation_steps"] = forecasts["overnight"]["samples"]
        validation_counts.append(forecasts["overnight"]["samples"])
    samples = sum(x["samples"] for x in per_zone)
    coverage = float(np.isfinite(t).sum() / t.size) if t.size else 0.0
    val = [x["validation_rmse"] for x in per_zone if x["validation_rmse"] is not None]
    val_rmse = float(max(val)) if val else None
    # Require multiple independent active and idle runs; raw sample counts
    # overstate evidence when a thermostat has held one state for hours.
    informative = True
    for i in range(zones):
        active_samples = idle_samples = active_episodes = idle_episodes = 0
        previous, run_length = None, 0
        min_episode_steps = max(1, int(np.ceil(30 / step_minutes)))
        for k in range(split - 1):
            valid = (
                np.isfinite(t[k, i])
                and np.isfinite(t[k + 1, i])
                and np.isfinite(q[k, i])
                and np.isfinite(o[k])
            )
            if not valid:
                previous = None
                run_length = 0
                continue
            is_active = q[k, i] > 0.1
            if is_active:
                active_samples += 1
            else:
                idle_samples += 1
            if (
                previous is not None
                and previous != is_active
                and run_length >= min_episode_steps
            ):
                if previous:
                    active_episodes += 1
                else:
                    idle_episodes += 1
                run_length = 0
            if previous is None or previous != is_active:
                run_length = 0
            run_length += 1
            previous = is_active
        if previous is not None and run_length >= min_episode_steps:
            if previous:
                active_episodes += 1
            else:
                idle_episodes += 1
        per_zone[i].update(
            {
                "active_samples": int(active_samples),
                "idle_samples": int(idle_samples),
                "active_episodes": int(active_episodes),
                "idle_episodes": int(idle_episodes),
            }
        )
        # Solo calls distinguish an emitter response from an adjacent zone's heat.
        train_end = max(0, split - 1)
        valid_training = (
            np.isfinite(t[:train_end]).all(axis=1)
            & np.isfinite(t[1:split]).all(axis=1)
            & np.isfinite(o[:train_end])
            & np.isfinite(sun[:train_end])
        )
        training_q = q[:train_end]
        solo = (training_q[:, i] > 0.1) & ((training_q > 0.1).sum(axis=1) == 1)
        solo &= np.isfinite(training_q).all(axis=1) & valid_training
        solo_runs = int(np.count_nonzero(solo & ~np.r_[False, solo][:-1]))
        # A typical observed solo call must produce at least a tenth of a degree
        # of accumulated response in three hours, at the fitted emitter lag.
        length = forecast_steps["3h"]
        effect = (
            float(np.median(training_q[solo, i]))
            * models[i].gain
            * sum(1 - models[i].retention ** k for k in range(1, length + 1))
            if solo.any()
            else 0.0
        )
        scores = per_zone[i]
        scores.update(solo_episodes=solo_runs, solo_heat_response_3h_c=effect)
        forecast = scores["forecasts"]["3h"]
        solo_score = scores["forecasts"]["1h"]
        informative &= (
            solo_score["solo_rmse"] is not None
            and solo_score["solo_rmse"] < solo_score["solo_without_heat_rmse"]
            and scores["holdout_solo_episodes"] >= 3
            and scores["samples"] >= 48
            and solo_runs >= 3
            and effect >= 0.1
            and scores["holdout_heating_episodes"] >= 3
            and scores["holdout_idle_episodes"] >= 3
            and forecast["rmse"] is not None
            and forecast["rmse"] < forecast["persistence_rmse"]
            and all(
                v is not None and v <= 1.5
                for v in (
                    scores["forecasts"]["1h"]["heating_rmse"],
                    scores["forecasts"]["1h"]["cooling_rmse"],
                )
            )
        )
        informative &= (
            active_samples >= 8
            and idle_samples >= 24
            and active_episodes >= 3
            and idle_episodes >= 3
        )
    validation_steps = min(validation_counts, default=0)
    required_validation = min(forecast_steps["overnight"], max(1, rows - split))
    ready = bool(
        samples >= zones * 48
        and full_holdout
        and coverage >= 0.8
        and informative
        and val_rmse is not None
        and val_rmse <= 1.5
        and validation_steps >= required_validation
    )
    return FitResult(
        tuple(models),
        tuple(storage),
        {
            "samples": int(samples),
            "coverage": coverage,
            "validation_rmse": val_rmse,
            "zones": per_zone,
            "validation_split": int(split),
            "step_minutes": int(step_minutes),
        },
        ready,
    )
