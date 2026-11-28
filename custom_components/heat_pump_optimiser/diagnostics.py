from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant

from .const import DOMAIN


async def async_get_config_entry_diagnostics(
    hass: HomeAssistant, entry: ConfigEntry
) -> dict:
    coordinator = hass.data[DOMAIN][entry.entry_id]
    status = coordinator.data.get("status", {})
    model = status.get("model") or {}
    return {
        "companion": "Heat Pump Optimiser Companion",
        "available": coordinator.last_update_success,
        "plan_status": status.get("status"),
        "mode": status.get("mode"),
        "generated_at": status.get("generated_at"),
        "model_ready": model.get("ready"),
        "model_samples": model.get("samples"),
        "cost": status.get("cost"),
        "confidence": "validated"
        if model.get("ready")
        else "learning or low confidence",
    }
