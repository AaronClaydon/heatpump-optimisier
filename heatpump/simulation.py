"""Deterministic two-zone weather and Recorder-style replay."""

from datetime import datetime, timedelta
from math import cos, pi

import numpy as np

from .model import ZoneModel, advance
from .settings import now_utc

MODELS = [
    ZoneModel(0.025, 0.13, 0.74, (0.0, 0.012), 0.11),
    ZoneModel(0.037, 0.23, 0.30, (0.017, 0.0), 0.09),
]
ROOMS = [
    ("sensor.lounge", "sensor.living", "climate.down", "binary_sensor.down"),
    ("sensor.bedroom", "sensor.study", "climate.up", "binary_sensor.up"),
]


def demo_settings(*, include_dhw=False):
    def room(entity, target):
        return {
            "name": entity.split(".")[1].capitalize(),
            "sensor": entity,
            "target": target,
            "absolute_min": 16.0,
            "maximum": 24.0,
            "tolerance": 0.45,
            "max_preheat": 1.15,
        }

    settings = {
        "mode": "shadow",
        "timezone": "Europe/London",
        "plan_minutes": 60,
        "step_minutes": 30,
        "history_days": 12,
        "plant_kw": 5.0,
        "inputs": {
            "outdoor": "sensor.outdoor",
            "weather": "weather.house",
            "mode": "sensor.mode",
            "feed": "sensor.feed",
            "return": "sensor.return",
            "flow": "sensor.flow",
            "compressor": "binary_sensor.compressor",
            "defrost": "binary_sensor.defrost",
            "solar_entity": "sensor.solar",
            "tariff_entities": ["event.tariff"],
            "price_entity": "sensor.price",
            "default_cop": 3.0,
        },
        "zones": [
            {
                "name": "Downstairs",
                "kind": "underfloor",
                "climate": "climate.down",
                "demand": "binary_sensor.down",
                "kw": 3.2,
                "min_on": 60,
                "min_off": 30,
                "rooms": [room("sensor.lounge", 20.5), room("sensor.living", 20.5)],
            },
            {
                "name": "Upstairs",
                "kind": "radiator",
                "climate": "climate.up",
                "demand": "binary_sensor.up",
                "kw": 2.7,
                "min_on": 30,
                "min_off": 30,
                "rooms": [room("sensor.bedroom", 19.5), room("sensor.study", 19.5)],
            },
        ],
    }
    if include_dhw:
        settings["dhw"] = {
            "enabled": True,
            "temperature_entity": "sensor.cylinder",
            "setpoint_entity": "sensor.cylinder_target",
            "prohibit_entity": "binary_sensor.cylinder_prohibit",
            "target_c": 46,
            "volume_litres": 190,
            "kw": 4,
            "draws": [{"time": "07:30", "kwh": 1.65}, {"time": "18:30", "kwh": 1.65}],
        }
    return settings


class Simulation:
    demo = True

    def __init__(self, scenario="winter", now=None, *, include_dhw=False):
        self.scenario = scenario
        self.clock = (lambda: now) if now else now_utc
        self.anchor = self.clock().replace(second=0, microsecond=0)
        self.start = self.anchor - timedelta(days=65)
        self.readings = []
        self.temps, self.storage = np.array([20.7, 19.7]), np.zeros(2)
        self.heating = [False, False]
        self.cylinder = 44.0 if include_dhw else None
        self.dhw_active = False
        self.samples = 0
        self.update()

    def update(self):
        step = timedelta(minutes=30)
        while (when := self.start + self.samples * step) <= self.clock():
            index = self.samples
            outdoor, solar = self.conditions(when)
            for zone, target in enumerate((20.65, 19.65)):
                if self.temps[zone] < target - 0.22:
                    self.heating[zone] = True
                elif self.temps[zone] > target + 0.22:
                    self.heating[zone] = False
            heat = np.array([3.2 * self.heating[0], 2.7 * self.heating[1]])
            heat *= min(1.0, 5.0 / max(0.1, sum(heat)))
            defrost = outdoor < 3 and sum(heat) > 0 and index % 17 == 0
            if defrost:
                heat.fill(0.0)
            tank_heat = self.cylinder_power(when) if self.cylinder is not None else 0.0
            if tank_heat > 0:
                heat.fill(0.0)
                defrost = False
            self.readings.append(
                self.snapshot(
                    when,
                    self.temps,
                    self.heating,
                    sum(heat) + tank_heat,
                    outdoor,
                    solar,
                    defrost,
                    tank_heat,
                )
            )
            if self.cylinder is not None:
                from zoneinfo import ZoneInfo

                local = when.astimezone(ZoneInfo("Europe/London"))
                minute = local.hour * 60 + local.minute
                drawn = (
                    1.65
                    if any(minute <= draw < minute + 30 for draw in (450, 1110))
                    else 0.0
                )
                self.cylinder += (18 - self.cylinder) * 0.006 + (
                    tank_heat * 0.5 - drawn
                ) / 0.221
                if self.cylinder >= 45.8:
                    self.dhw_active = False
            self.temps, self.storage = advance(
                MODELS, self.temps, self.storage, outdoor, heat, solar
            )
            self.samples += 1
        if len(self.readings) > 65 * 48 + 1:
            self.readings = self.readings[-(65 * 48 + 1) :]

    def cylinder_power(self, when):
        if self.cylinder < 40 and self.price(when) <= 0.15:
            self.dhw_active = True
        return (
            min(4.0, max(0.0, (46.0 - self.cylinder) * 0.221 / 0.5))
            if self.dhw_active
            else 0.0
        )

    def conditions(self, when):
        day = (when - self.anchor).total_seconds() / 86400
        hour = when.hour + when.minute / 60
        base = {"mild": 12.0, "freezing": -1.0, "sunny": 7.0, "cold-snap": 4.0}.get(
            self.scenario, 7.0
        )
        if self.scenario == "cold-snap" and day >= 0.3:
            base -= 6
        outdoor = (
            base + 1.8 * cos(2 * pi * (hour - 15) / 24) + 1.6 * cos(2 * pi * day / 5.7)
        )
        solar = max(0.0, cos(2 * pi * (hour - 12) / 24)) * (
            0.95 if self.scenario == "sunny" else 0.45
        )
        return outdoor, solar

    @staticmethod
    def price(when):
        from zoneinfo import ZoneInfo

        hour = when.astimezone(ZoneInfo("Europe/London")).hour
        if 4 <= hour < 7 or 13 <= hour < 16 or hour >= 22:
            return 0.14
        return 0.43 if 16 <= hour < 19 else 0.29

    def snapshot(
        self, when, temps, heating, heat, outdoor, solar, defrost, tank_heat=0.0
    ):
        result = {}
        stamp = when.isoformat()

        def add(entity, value, **attrs):
            result[entity] = {
                "entity_id": entity,
                "state": str(value),
                "attributes": attrs,
                "last_changed": stamp,
                "last_updated": stamp,
                "last_reported": stamp,
            }

        for index, (room1, room2, climate, demand) in enumerate(ROOMS):
            add(room1, round(temps[index] + 0.16, 3), unit_of_measurement="°C")
            add(room2, round(temps[index] - 0.16, 3), unit_of_measurement="°C")
            add(
                climate,
                "heat",
                hvac_action="heating" if heating[index] else "idle",
                temperature=20,
                current_temperature=float(temps[index]),
                temperature_unit="°C",
            )
            add(demand, "on" if heating[index] else "off")
        add("sensor.outdoor", outdoor, unit_of_measurement="°C")
        add("sensor.solar", solar * 1000)
        mode = (
            "Defrost"
            if defrost
            else "DHW"
            if tank_heat
            else "Space Heating"
            if heat
            else "Idle"
        )
        add("sensor.mode", mode)
        add("binary_sensor.defrost", "on" if defrost else "off")
        add("binary_sensor.compressor", "on" if defrost or heat else "off")
        add(
            "sensor.feed",
            31.0 - 2 if defrost else 31.0 + heat / (0.0697 * 9),
            unit_of_measurement="°C",
        )
        add("sensor.return", 31.0, unit_of_measurement="°C")
        add("sensor.flow", 9.0, unit_of_measurement="L/min")
        add("sensor.price", self.price(when), unit_of_measurement="GBP/kWh")
        add("weather.house", "cloudy", temperature_unit="°C", temperature=outdoor)
        if self.cylinder is not None:
            add("sensor.cylinder", round(self.cylinder, 3), unit_of_measurement="°C")
            add("sensor.cylinder_target", 46, unit_of_measurement="°C")
            add(
                "binary_sensor.cylinder_prohibit",
                "off" if self.price(when) <= 0.15 else "on",
            )
        return result

    def states(self):
        self.update()
        states = dict(self.readings[-1])
        first = self.clock().replace(minute=0, second=0, microsecond=0) - timedelta(
            hours=1
        )
        rates = []
        for index in range(104):
            start = first + timedelta(minutes=30 * index)
            rates.append(
                {
                    "start": start.isoformat(),
                    "end": (start + timedelta(minutes=30)).isoformat(),
                    "value_inc_vat": self.price(start),
                }
            )
        states["event.tariff"] = {"state": "published", "attributes": {"rates": rates}}
        return states

    def history(self, entity_ids, start, end):
        return {
            entity: [
                row[entity]
                for row in self.readings
                if entity in row
                and start <= datetime.fromisoformat(row[entity]["last_updated"]) <= end
            ]
            for entity in entity_ids
        }

    def forecast(self, entity):
        first = self.clock().replace(minute=0, second=0, microsecond=0)
        return [
            {
                "datetime": (at := first + timedelta(hours=i)).isoformat(),
                "temperature": self.conditions(at)[0],
                "cloud_coverage": 100 - self.conditions(at)[1] * 100,
                "solar_radiation": self.conditions(at)[1] * 1000,
                "condition": "sunny" if self.conditions(at)[1] > 0.25 else "cloudy",
            }
            for i in range(51)
        ]
