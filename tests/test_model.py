import numpy as np

from heatpump.model import ZoneModel, advance, fit, training_split


def test_advance_updates_storage_and_temperature():
    model = ZoneModel(loss=0.02, gain=0.1, retention=0.5, coupling=(0,), solar=0.01)
    temps, storage = advance((model,), [20], [2], 10, [4], 3)
    assert len(storage) == 1
    assert np.isclose(storage[0], 3)
    assert np.isclose(temps[0], 20 + 0.02 * (10 - 20) + 0.1 * 3 + 0.01 * 3)


def test_fit_recovers_bounded_model_and_validates_chronologically():
    rng = np.random.default_rng(12)
    n = 900
    outdoor = 4 + 5 * np.sin(np.arange(n) / 130)
    solar = np.maximum(0, np.sin(np.arange(n) / 40))
    heat = np.zeros((n, 2))
    heat[::6, 0] = 5
    heat[3::9, 1] = 4
    models = (
        ZoneModel(0.012, 0.0018, 0.94, (0, 0.002), 0.001),
        ZoneModel(0.017, 0.0022, 0.25, (0.003, 0), 0.001),
    )
    temps = np.empty((n, 2))
    temps[0] = [19, 18]
    state = np.zeros(2)
    for i in range(n - 1):
        temps[i + 1], state = advance(
            models, temps[i], state, outdoor[i], heat[i], solar[i]
        )
        temps[i + 1] += rng.normal(0, 0.01, 2)
    result = fit(temps, outdoor, heat, solar, ["underfloor", "radiator"], 10)
    assert len(result.models) == 2
    assert 0 <= result.models[0].retention <= 1
    assert 0 <= result.models[1].retention <= 1
    assert result.models[0].retention > result.models[1].retention
    assert result.metrics["validation_split"] < n
    assert result.metrics["validation_rmse"] is not None
    assert result.metrics["zones"][0]["validation_steps"] > 0
    assert isinstance(result.ready, bool)


def test_missing_data_is_reported_and_never_produces_non_json_metrics():
    n = 240
    t = np.full((n, 1), 19.0)
    t[50:60] = np.nan
    q = np.zeros_like(t)
    o = np.full(n, 5.0)
    sun = np.zeros(n)
    result = fit(t, o, q, sun, ["radiator"], 30)
    assert result.metrics["coverage"] < 1
    assert result.metrics["zones"][0]["samples"] > 0
    assert result.ready is False
    assert np.isfinite(result.storage[0])


def test_cold_start_priors_scale_with_step_and_support_shadow_heating():
    t = np.full((3, 1), np.nan)
    q = np.full_like(t, np.nan)
    o = np.full(3, np.nan)
    sun = np.full(3, np.nan)
    half_hour = fit(t, o, q, sun, ["radiator"], 30)
    quarter_hour = fit(t, o, q, sun, ["radiator"], 15)
    hour = fit(t, o, q, sun, ["radiator"], 60)
    assert half_hour.models[0].gain == 0.12
    assert quarter_hour.models[0].gain == 0.06
    assert hour.models[0].gain == 0.24
    assert not half_hour.ready


def test_partial_day_can_fit_a_provisional_model_with_chronological_holdout():
    count = 33
    heat = np.where((np.arange(count) // 4) % 2, 3.0, 0.0)[:, None]
    outdoor = np.full(count, 8.0)
    solar = np.zeros(count)
    actual = ZoneModel(0.02, 0.2, 0.3, (0.0,))
    temperatures = np.empty((count, 1))
    temperatures[0] = 20.0
    storage = [0.0]
    for index in range(count - 1):
        temperatures[index + 1], storage = advance(
            [actual], temperatures[index], storage, outdoor[index], heat[index], 0
        )

    result = fit(temperatures, outdoor, heat, solar, ["radiator"], 30)
    split = result.metrics["validation_split"]
    assert 12 < split < count
    assert result.metrics["zones"][0]["samples"] == split - 1
    assert result.metrics["zones"][0]["forecasts"]["3h"]["samples"] > 0
    assert result.models[0].solar == 0
    assert not result.ready
    assert 98 - training_split(98, 30) >= 48


def test_partial_day_without_observed_heating_keeps_the_default_response():
    count = 33
    result = fit(
        np.full((count, 1), 20.0),
        np.full(count, 8.0),
        np.zeros((count, 1)),
        np.zeros(count),
        ["underfloor"],
        30,
    )
    assert result.metrics["zones"][0]["samples"] == 0
    assert result.models[0].gain == 0.08
    assert not result.ready


def test_validation_reports_multiple_horizons_bias_and_heating_cooling():
    n = 800
    outdoor = 5 + 4 * np.sin(np.arange(n) / 70)
    solar = np.maximum(0, np.sin(np.arange(n) / 25))
    heat = np.zeros((n, 1))
    heat[(np.arange(n) // 15) % 2 == 0, 0] = 1.2
    model = ZoneModel(0.025, 0.13, 0.74, (0,), 0.01)
    temps = np.empty((n, 1))
    temps[0] = 19
    state = np.zeros(1)
    for k in range(n - 1):
        temps[k + 1], state = advance(
            (model,), temps[k], state, outdoor[k], heat[k], solar[k]
        )
    result = fit(temps, outdoor, heat, solar, ["underfloor"], 30)
    zone_metrics = result.metrics["zones"][0]
    forecasts = zone_metrics["forecasts"]
    assert set(forecasts) == {"1h", "3h", "6h", "overnight"}
    for item in forecasts.values():
        assert "bias" in item and "heating_rmse" in item and "cooling_rmse" in item
    assert zone_metrics["active_episodes"] >= 3
    assert zone_metrics["idle_episodes"] >= 3
    # Stability/passivity guard: coefficient on the zone's own temperature
    # cannot become negative, even when fitting a many-zone model.
    fitted = result.models[0]
    assert fitted.loss + sum(fitted.coupling) <= 0.9500001


def test_flat_temperatures_collinear_calls_and_passive_holdout_cannot_pass():
    n = 240
    heat = np.zeros((n, 2))
    heat[:180] = np.repeat([0.0, 2.0], 3)[np.arange(180) % 6, None]
    result = fit(
        np.full((n, 2), 21.0),
        np.full(n, 7.0),
        heat,
        np.zeros(n),
        ["underfloor", "radiator"],
        30,
    )
    assert not result.ready
    for zone in result.metrics["zones"]:
        assert zone["solo_episodes"] == zone["holdout_heating_episodes"] == 0
        assert zone["forecasts"]["overnight"]["rmse"] == 0.0
        assert zone["forecasts"]["overnight"]["persistence_rmse"] == 0.0


def test_room_validation_scores_direct_off_grid_updates_and_gates_unobserved_room():
    n = 400
    heat = np.where((np.arange(n) // 4) % 2, 3.0, 0.0)[:, None]
    outdoor = np.full(n, 8.0)
    solar = np.zeros(n)
    model = ZoneModel(0.02, 0.2, 0.3, (0.0,))
    temperatures = np.empty((n, 1))
    temperatures[0] = 20.0
    storage = [0.0]
    for k in range(n - 1):
        temperatures[k + 1], storage = advance(
            [model], temperatures[k], storage, outdoor[k], heat[k], 0
        )
    positions = np.arange(0.4, n - 1, 2.5)
    fresh = list(
        zip(positions, np.interp(positions, np.arange(n), temperatures[:, 0]) - 0.5)
    )
    result = fit(
        temperatures,
        outdoor,
        heat,
        solar,
        ["radiator"],
        30,
        room_observations=[{"fresh": (fresh, [-0.5] * n), "expired": ([], [None] * n)}],
    )
    assert not result.ready
    rooms = result.metrics["zones"][0]["rooms"]
    assert rooms["fresh"]["3h"]["samples"] > 0
    assert rooms["fresh"]["3h"]["rmse"] < 0.1
    assert rooms["expired"]["3h"]["samples"] == 0
    assert rooms["expired"]["3h"]["rmse"] is None
    observed = fit(
        temperatures,
        outdoor,
        heat,
        solar,
        ["radiator"],
        30,
        room_observations=[{"fresh": (fresh, [-0.5] * n)}],
    )
    assert observed.ready
    action_heat = heat.copy()
    action_heat[observed.metrics["validation_split"] - 1 :: 14] = np.nan
    missing_actions = fit(
        temperatures,
        outdoor,
        heat,
        solar,
        ["radiator"],
        30,
        action_heat=action_heat,
        room_observations=[{"fresh": (fresh, [-0.5] * n)}],
    )
    holdout = missing_actions.metrics["zones"][0]["forecasts"]
    assert holdout["3h"]["action_samples"] > 0
    assert holdout["overnight"]["samples"] > 0
    assert holdout["overnight"]["action_samples"] == 0
    assert not missing_actions.ready


def test_provisional_coupling_is_withheld_without_overnight_evidence():
    n = 80
    outdoor = np.full(n, 5.0)
    solar = np.zeros(n)
    heat = np.zeros((n, 2))
    heat[::3, 0] = 3
    heat[1::4, 1] = 2
    models = (
        ZoneModel(0.007, 0.15, 0.2, (0, 0)),
        ZoneModel(0.008, 0.18, 0.2, (0.06, 0)),
    )
    temperatures = np.empty((n, 2))
    temperatures[0] = [21, 20]
    storage = np.zeros(2)
    for k in range(n - 1):
        temperatures[k + 1], storage = advance(
            models, temperatures[k], storage, outdoor[k], heat[k], 0
        )
    result = fit(temperatures, outdoor, heat, solar, ["radiator"] * 2, 30)
    transfer = result.metrics["zones"][1]["coupling_validation"]
    assert transfer["candidate"][0] > 0.02
    assert transfer["windows"] == 0
    assert not transfer["supported"]
    assert result.models[1].coupling == (0.0, 0.0)


def test_compressor_cycles_cannot_stand_in_for_thermostat_transitions():
    n = 600
    outdoor = 10 + 8 * np.sin(2 * np.pi * np.arange(n) / 48)
    solar = np.zeros(n)
    heat = np.where((np.arange(n) // 4) % 2, 3.0, 0.0)[:, None]
    model = ZoneModel(0.02, 0.1, 0.65, (0.0,))
    temperatures = np.empty((n, 1))
    temperatures[0] = [20.0]
    storage = np.zeros(1)
    for k in range(n - 1):
        temperatures[k + 1], storage = advance(
            [model], temperatures[k], storage, outdoor[k], heat[k], 0
        )
    result = fit(
        temperatures,
        outdoor,
        heat,
        solar,
        ["radiator"],
        30,
        action_heat=np.full_like(heat, 1.5),
        demand_observations=(np.ones_like(heat), np.ones(n, bool), 1),
    )
    stats = result.metrics["zones"][0]
    assert stats["active_episodes"] > 3 and stats["holdout_solo_episodes"] > 3
    assert stats["thermostat_episodes"]["training"] == {"on": 0, "off": 0, "solo": 0}
    assert not result.ready
