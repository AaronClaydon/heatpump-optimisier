from datetime import timedelta

DOMAIN = "heat_pump_optimiser"
CONF_URL = "url"
CONF_PASSWORD = "password"
DEFAULT_SCAN_INTERVAL = timedelta(minutes=1)
PLATFORMS = ("sensor", "button")
