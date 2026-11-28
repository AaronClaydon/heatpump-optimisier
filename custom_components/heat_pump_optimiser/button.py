import logging

import aiohttp
from homeassistant.components.button import ButtonEntity
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import CONF_URL
from homeassistant.core import HomeAssistant
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.entity import DeviceInfo
from homeassistant.helpers.update_coordinator import CoordinatorEntity

from .const import CONF_PASSWORD, DOMAIN

_LOGGER = logging.getLogger(__name__)


async def async_setup_entry(
    hass: HomeAssistant, entry: ConfigEntry, async_add_entities
):
    coordinator = hass.data[DOMAIN][entry.entry_id]
    async_add_entities(
        [
            OptimiserActionButton(hass, coordinator, entry, "plan", "Request plan"),
            OptimiserActionButton(
                hass, coordinator, entry, "train", "Request training"
            ),
        ]
    )


class OptimiserActionButton(CoordinatorEntity, ButtonEntity):
    _attr_has_entity_name = True

    def __init__(self, hass, coordinator, entry, action, name):
        super().__init__(coordinator)
        self.hass = hass
        self.entry = entry
        self.action = action
        self._attr_name = name
        self._attr_unique_id = f"{entry.entry_id}_{action}"
        self._attr_device_info = DeviceInfo(
            identifiers={(DOMAIN, entry.entry_id)},
            name="Heat Pump Optimiser Companion",
            manufacturer="Heat Pump Optimiser",
            model="Docker companion",
        )

    async def async_press(self):
        session = async_get_clientsession(self.hass)
        password = self.entry.data.get(CONF_PASSWORD)
        auth = aiohttp.BasicAuth("optimiser", password) if password else None
        try:
            async with session.post(
                f"{self.entry.data[CONF_URL]}/api/action",
                json={"action": self.action},
                auth=auth,
                timeout=20,
            ) as response:
                response.raise_for_status()
        except aiohttp.ClientError as err:
            _LOGGER.error("Could not queue optimiser %s action: %s", self.action, err)
            raise
        await self.coordinator.async_request_refresh()
