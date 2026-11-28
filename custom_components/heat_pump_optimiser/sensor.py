from datetime import datetime, timedelta
from math import isfinite

from homeassistant.components.sensor import SensorEntity, SensorStateClass
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import UnitOfPower, UnitOfTemperature
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity import DeviceInfo
from homeassistant.helpers.update_coordinator import CoordinatorEntity

from .const import DOMAIN


async def async_setup_entry(
    hass: HomeAssistant, entry: ConfigEntry, async_add_entities
):
    coordinator = hass.data[DOMAIN][entry.entry_id]
    entities = [
        OptimiserSensor(coordinator, entry, "mode", "Mode", lambda s, d: s.get("mode")),
        OptimiserSensor(
            coordinator,
            entry,
            "plan_status",
            "Plan status",
            lambda s, d: s.get("status"),
        ),
        OptimiserSensor(
            coordinator,
            entry,
            "plan_cost",
            "Plan cost",
            lambda s, d: s.get("cost"),
            "GBP",
            SensorStateClass.MEASUREMENT,
        ),
        OptimiserSensor(
            coordinator,
            entry,
            "confidence",
            "Model confidence",
            lambda s, d: (
                "Validated" if (s.get("model") or {}).get("ready") else "Learning"
            ),
        ),
        OptimiserSensor(
            coordinator,
            entry,
            "cop",
            "Estimated COP",
            lambda s, d: (s.get("energy") or {}).get("cop"),
            state_class=SensorStateClass.MEASUREMENT,
        ),
        OptimiserSensor(
            coordinator,
            entry,
            "thermal_power",
            "Thermal output",
            lambda s, d: (s.get("energy") or {}).get("thermal_kw"),
            UnitOfPower.KILO_WATT,
            SensorStateClass.MEASUREMENT,
        ),
        OptimiserSensor(
            coordinator,
            entry,
            "electrical_power",
            "Electrical power",
            lambda s, d: (s.get("energy") or {}).get("electrical_kw"),
            UnitOfPower.KILO_WATT,
            SensorStateClass.MEASUREMENT,
        ),
    ]
    async_add_entities(entities)
    known = set()

    def add_new_zones():
        settings = coordinator.data.get("settings", {})
        zones = settings.get("zones", [])
        added = []
        if settings.get("dhw", {}).get("enabled") and None not in known:
            added.append(CylinderSensor(coordinator, entry))
            known.add(None)
        for zone in zones:
            name = zone["name"]
            if name not in known:
                added.append(ZoneSensor(coordinator, entry, name))
                known.add(name)
        if added:
            async_add_entities(added)

    add_new_zones()
    entry.async_on_unload(coordinator.async_add_listener(add_new_zones))


class OptimiserSensor(CoordinatorEntity, SensorEntity):
    _attr_has_entity_name = True

    def __init__(
        self, coordinator, entry, key, name, getter, unit=None, state_class=None
    ):
        super().__init__(coordinator)
        self._entry = entry
        self._key = key
        self._getter = getter
        self._attr_name = name
        self._attr_unique_id = f"{entry.entry_id}_{key}"
        if unit:
            self._attr_native_unit_of_measurement = unit
        if state_class:
            self._attr_state_class = state_class
        self._attr_device_info = DeviceInfo(
            identifiers={(DOMAIN, entry.entry_id)},
            name="Heat Pump Optimiser Companion",
            manufacturer="Heat Pump Optimiser",
            model="Docker companion",
        )

    @property
    def native_value(self):
        value = self._getter(self.coordinator.data["status"], self.coordinator.data)
        if isinstance(value, float) and not isfinite(value):
            return None
        return value


class CylinderSensor(OptimiserSensor):
    def __init__(self, coordinator, entry):
        super().__init__(
            coordinator,
            entry,
            "dhw_temperature",
            "Hot water cylinder temperature",
            lambda status, _: status.get("dhw", {}).get("observed_current"),
            UnitOfTemperature.CELSIUS,
            SensorStateClass.MEASUREMENT,
        )

    @property
    def extra_state_attributes(self):
        tank = self.coordinator.data["status"].get("dhw", {})
        next_run = tank.get("next_run") or {}
        return {
            "existing_target": tank.get("target"),
            "modelled_reserve": tank.get("minimum"),
            "suggested_start": next_run.get("start"),
            "suggested_stop": next_run.get("stop"),
            "forecast_cost": tank.get("cost"),
            "planning_status": tank.get("status"),
            "recommendation": tank.get("reason"),
        }


class ZoneSensor(OptimiserSensor):
    def __init__(self, coordinator, entry, name):
        super().__init__(
            coordinator,
            entry,
            f"zone_{name}",
            f"{name} current temperature",
            self._zone_value,
            UnitOfTemperature.CELSIUS,
            SensorStateClass.MEASUREMENT,
        )
        self._zone_name = name

    def _index(self, status):
        zones = status.get("zones") or []
        return zones.index(self._zone_name) if self._zone_name in zones else None

    def _zone_value(self, status, _):
        index = self._index(status)
        values = status.get("current") or []
        return values[index] if index is not None and len(values) > index else None

    @property
    def extra_state_attributes(self):
        status = self.coordinator.data["status"]
        index = self._index(status)
        if index is None:
            return {"zone": self._zone_name}
        predictions = status.get("temperature") or []
        times = status.get("times") or []
        forecast = [row[index] for row in predictions if len(row) > index]
        rooms = status.get("rooms") or []
        details = rooms[index] if len(rooms) > index else []
        future = {}
        if forecast and status.get("generated_at"):
            start = datetime.fromisoformat(status["generated_at"])
            timeline = [
                (datetime.fromisoformat(at), value)
                for at, value in zip(times, forecast)
            ]
            for hours in (1, 3, 6):
                target = start + timedelta(hours=hours)
                closest = next((value for at, value in timeline if at >= target), None)
                future[f"predicted_{hours}h"] = closest
        actions = status.get("next_actions") or []
        action = next((item for item in actions if item["zone"] == self._zone_name), {})
        return {
            "zone": self._zone_name,
            "thermostat_temperature": (
                (status.get("thermostats") or [{}] * (index + 1))[index].get("current")
            ),
            **future,
            "predicted_minimum": min(forecast) if forecast else None,
            "planned_start": action.get("start"),
            "planned_stop": action.get("stop"),
            "rooms": [
                {
                    "name": room.get("name"),
                    "current": room.get("current"),
                    "measured": room.get("measured"),
                    "source": room.get("source"),
                    "age_minutes": room.get("age_minutes"),
                    "target": room.get("target"),
                }
                for room in details
            ],
        }
