from datetime import datetime, timezone

from heatpump.providers import (
    energy,
    forecast_grid,
    number,
    tariff_windows,
    tariffs,
    timestamp,
)


def state(value, unit=None, **attrs):
    attributes = dict(attrs)
    if unit:
        attributes["unit_of_measurement"] = unit
    return {"state": str(value), "attributes": attributes}


def test_timestamp_and_numeric_units():
    assert timestamp("2025-10-26T01:30:00+01:00") == datetime(
        2025, 10, 26, 0, 30, tzinfo=timezone.utc
    )
    assert number(state("32", "°F"), "temperature") == 0
    assert number(state("1200", "W"), "power") == 1.2
    assert number(state("unknown")) is None


def test_tariff_event_rates_and_local_schedule_across_dst():
    starts = ["2025-10-26T00:30:00Z", "2025-10-26T01:30:00Z"]
    states = {
        "sensor.events": state(
            "ready",
            rates=[
                {
                    "start": "2025-10-26T00:00:00Z",
                    "end": "2025-10-26T01:00:00Z",
                    "value_inc_vat": 0.12,
                },
                {
                    "start": "2025-10-26T01:00:00Z",
                    "end": "2025-10-26T02:00:00Z",
                    "value_inc_vat": 0.21,
                },
            ],
        )
    }
    values, source = tariffs(states, {"tariff_entities": ["sensor.events"]}, starts, 30)
    assert values == [0.12, 0.21]
    assert source == "configured tariff entities"
    values, source = tariffs(
        {},
        {
            "timezone": "Europe/London",
            "tariff_schedule": [
                {"start": "01:00", "end": "04:00", "price": 0.3},
            ],
        },
        starts,
        60,
    )
    # Both folds are local 01:30 and therefore receive the configured local band.
    assert values == [0.3, 0.3]
    assert source == "configured tariff_schedule"


def test_forecast_grid_and_fallback():
    starts = ["2025-01-01T00:00:00Z", "2025-01-01T01:00:00Z"]
    out, solar, source = forecast_grid(
        [
            {"datetime": starts[0], "temperature": 5, "solar_radiation": 0},
            {"datetime": starts[1], "temperature": 7, "solar_radiation": 10},
        ],
        starts,
        [None, None],
    )
    assert out == [5, 7] and solar == [0, 0.01] and source == "weather forecast"
    assert forecast_grid([], starts, [3, 4])[0] == [3, 4]
    assert forecast_grid([], starts, 6)[0] == [6, 6]


def test_tariff_events_override_scalar_and_weight_full_slot_including_partial_edges():
    states = {
        "sensor.price": state(99, "p/kWh"),
        "sensor.events": state(
            "ready",
            rates=[
                {
                    "start": "2025-01-01T00:00:00Z",
                    "end": "2025-01-01T00:30:00Z",
                    "value_inc_vat": 10,
                },
                {
                    "start": "2025-01-01T00:30:00Z",
                    "end": "2025-01-01T01:00:00Z",
                    "value_inc_vat": 30,
                },
            ],
            unit_of_measurement="p/kWh",
        ),
    }
    values, source = tariffs(
        states,
        {"price_entity": "sensor.price", "tariff_entities": ["sensor.events"]},
        ["2025-01-01T00:15:00Z"],
        30,
    )
    assert values == [0.2]
    assert source == "configured tariff entities"


def test_variable_tariff_gaps_stay_missing_and_recur_from_latest_complete_local_band():
    cfg = {
        "timezone": "Europe/London",
        "tariff_entities": ["sensor.events"],
        "tariff_schedule": [{"start": "00:00", "end": "01:00", "band": "cheap"}],
    }
    incomplete = {
        "sensor.events": state(
            "ready",
            rates=[
                {
                    "start": "2025-01-02T00:00:00Z",
                    "end": "2025-01-02T00:30:00Z",
                    "value_inc_vat": 0.2,
                },
            ],
        )
    }
    values, _ = tariffs(incomplete, cfg, ["2025-01-03T00:00:00Z"], 30)
    assert values == [None]
    states = {
        "sensor.events": state(
            "ready",
            rates=[
                {
                    "start": "2025-01-02T00:00:00Z",
                    "end": "2025-01-02T00:30:00Z",
                    "value_inc_vat": 0.2,
                },
                {
                    "start": "2025-01-02T00:30:00Z",
                    "end": "2025-01-02T01:00:00Z",
                    "value_inc_vat": 0.4,
                },
            ],
        )
    }
    values, _ = tariffs(states, cfg, ["2025-01-03T00:00:00Z"], 30)
    assert values == [0.3]
    values, _ = tariffs(
        {
            "sensor.events": state(
                "ready",
                rates=[
                    {
                        "start": "2025-01-02T00:00:00Z",
                        "end": "2025-01-02T00:15:00Z",
                        "value_inc_vat": 0.2,
                    },
                ],
            )
        },
        cfg,
        ["2025-01-03T02:00:00Z"],
        30,
    )
    assert values == [None]


def test_energy_prefers_measured_then_reported_power():
    config = {
        "feed": "sensor.feed",
        "return": "sensor.return",
        "flow": "sensor.flow",
        "measured_power": "sensor.measured",
        "reported_power": "sensor.reported",
        "cop": "sensor.cop",
    }
    states = {
        "sensor.feed": state(35, "°C"),
        "sensor.return": state(33, "°C"),
        "sensor.flow": state(9, "L/min"),
        "sensor.measured": state(1200, "W"),
        "sensor.reported": state(2, "kW"),
        "sensor.cop": state(4),
        "sensor.mode": state("heating"),
    }
    config["mode"] = "sensor.mode"
    result = energy(states, config)
    assert result["mode"] == "space"
    assert result["electrical_kw"] == 1.2
    assert result["provenance"] == "measured_power"
    assert result["cop_provenance"] == "calculated_from_measured_power"
    assert result["thermal_kw"] > 1.0


def test_flow_conversion():
    assert abs(number(state(0.54, "m³/h"), "flow") - 9) < 1e-10


def test_energy_unknown_mode_and_zero_meter_are_not_misclassified():
    cfg = {
        "feed": "feed",
        "return": "return",
        "flow": "flow",
        "compressor": "compressor",
        "measured_power": "meter",
    }
    states = {
        "feed": state(35, "°C"),
        "return": state(33, "°C"),
        "flow": state(9, "L/min"),
        "compressor": state("unknown"),
        "meter": state(0, "W"),
    }
    result = energy(states, cfg)
    assert result["mode"] == "unknown"
    assert result["electrical_kw"] == 0
    assert result["provenance"] == "measured_power"


def test_history_keeps_full_states_and_attribute_only_updates():
    from urllib.parse import parse_qs, urlsplit

    from heatpump.providers import HA

    rows = [
        [
            {
                "entity_id": "climate.test",
                "state": "heat",
                "last_changed": "2025-01-01T15:00:00Z",
                "last_updated": "2025-01-02T00:15:00Z",
                "attributes": {"hvac_action": "heating"},
            },
            {
                "entity_id": "climate.test",
                "state": "heat",
                "last_changed": "2025-01-01T15:00:00Z",
                "last_updated": "2025-01-02T00:30:00Z",
                "attributes": {"hvac_action": "idle"},
            },
        ]
    ]

    class Adapter(HA):
        def _request(self, method, path, body=None):
            query = parse_qs(urlsplit(path).query)
            assert method == "GET"
            assert query["end_time"] == ["2025-01-02T01:00:00+00:00"]
            assert query["significant_changes_only"] == ["0"]
            assert "minimal_response" not in query
            assert "no_attributes" not in query
            return rows

    provider = Adapter("http://local.test:8123", "token")
    result = provider.history(
        ["climate.test"], "2025-01-02T00:00:00Z", "2025-01-02T01:00:00Z"
    )
    assert [row["attributes"]["hvac_action"] for row in result["climate.test"]] == [
        "heating",
        "idle",
    ]


def test_tariff_windows_keep_exact_boundaries_and_both_dst_folds():
    span = tariff_windows(
        "2026-11-29T15:39:20Z",
        "2026-11-29T19:09:20Z",
        [
            {"start": "13:00", "end": "16:00", "band": "cheap"},
            {"start": "16:00", "end": "19:00", "band": "peak"},
            {"start": "19:00", "end": "22:00", "band": "standard"},
        ],
        "Europe/London",
    )
    assert span == [
        (timestamp("2026-11-29T15:39:20Z"), timestamp("2026-11-29T16:00Z"), "cheap"),
        (timestamp("2026-11-29T16:00Z"), timestamp("2026-11-29T19:00Z"), "peak"),
        (timestamp("2026-11-29T19:00Z"), timestamp("2026-11-29T19:09:20Z"), "standard"),
    ]
    span = tariff_windows(
        "2026-10-24T23:39Z",
        "2026-10-25T03:09Z",
        [{"start": "01:00", "end": "02:00", "band": "peak"}],
        "Europe/London",
    )
    assert span == [
        (timestamp("2026-10-25T00:00Z"), timestamp("2026-10-25T02:00Z"), "peak")
    ]
