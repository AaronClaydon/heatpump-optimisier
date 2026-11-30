# Heat Pump Optimiser

A local Python service for planning space heating with Home Assistant. It learns a model for each zone from locally saved sensor observations and uses a rolling horizon to compare tariff-aware heating with a conventional thermostat baseline. The dashboard shows recent room temperatures, predicted trajectories, tariff prices, zone heat demand, comfort shortfalls and cost estimates.

The default mode is **Shadow**. Use it for the initial installation and commissioning.

## Run the simulation

Use Python 3.13 with NumPy and SciPy.

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m heatpump --demo
```

Open the dashboard at [localhost:8080](http://localhost:8080). Try changing a room or zone comfort target and selecting **Save comfort settings**. The simulation supports `--scenario mild`, `winter`, `freezing`, `cold-snap`, and `sunny`. Run `python -m heatpump --demo --dhw` with the same environment to include a simulated hot-water cylinder.

## Run against Home Assistant in Docker

1. Use [the included Ecodan and Cosy example](examples/ecodan-cosy.json) as `settings.local.json`. A gitignored copy with the discovered reference installation's entity IDs has been prepared in this workspace. On other installations replace the entity IDs and zone configuration. Confirm that each selected room is actually served by its mapped thermostat.
2. Copy `.env.example` to `.env`. Set `HA_URL` to a local Home Assistant address the container can resolve. Set `HA_TOKEN` to a dedicated Home Assistant long-lived access token. Keep the token in deployment secrets or the gitignored environment file. The connection uses the local API for states, Recorder history, and the response-only hourly forecast action. [Home Assistant authentication](https://developers.home-assistant.io/docs/auth_api/#long-lived-access-token)
3. Start the container with `docker compose up -d --build`. Visit [localhost:8080](http://localhost:8080) on the Docker host. Initial training can take a few minutes while available history is read. Replanning defaults to hourly. Set 15, 30, 60 or 1440 minutes in the dashboard as appropriate for shadow operation.
4. Confirm that the status is **Shadow**. Review model confidence, input sources, the first planned action and both comfort shortfalls before interpreting the modelled cost difference.

Docker Compose stores configuration changes, the latest plan, the fitted model and the energy ledger in the project's `./data` directory on the host. The mounted JSON seeds an empty data directory. Future edits apply through the dashboard. The container runs as UID and GID 10001, which need write access to the directory on Linux. The optimiser captures the configured sensor values roughly every five minutes while running in Shadow, Learning, Assisted or Automatic mode. The snapshots live in `./data/sensor-history.sqlite3` and survive container restarts. It keeps and trains on up to 14 days by default. Recorder can supply older observations within that window while the archive fills. The live room graph collects up to six hours of samples in memory.

To use a token file, mount it into the container with read permission for UID 10001 and set `HA_TOKEN_FILE` to the path inside the container. The default dashboard port binds to loopback. For Home Assistant or another LAN client, set `UI_BIND_ADDRESS` to the Docker host's LAN interface and configure a strong `UI_PASSWORD`. Use a trusted network or HTTPS reverse proxy. The HTTP Basic username is `optimiser`.

## Configure the model

- **Comfort**. A zone can have any number of distinct room sensors. Edit room targets or apply one target to all rooms in a zone. Advanced settings provide per-room `schedule` intervals with local `start` and `target`, `tolerance`, `max_preheat`, `maximum`, `absolute_min`, `priority`, `occupancy` and `unoccupied_setback`. Occupancy is held at its current observed state over the horizon.
- **Temperature inputs**. Each zone blends its thermostat's measured `current_temperature` with the room sensors. Recent measurements get the most weight. Room readings start losing weight after `room_fresh_minutes` (20 by default). A fresh thermostat can estimate a delayed room temperature using a recent paired reading or an offset learned from sensor history. The dashboard shows measurement age and flags estimates. Set `max_age_minutes` on an individual room to match its device's update pattern. The global `stale_minutes` (180 by default) applies when a room has no override. A zone can use a separate `thermostat_temperature_sensor` for the measured temperature, with the climate reading as fallback. Thermostat temperatures expire after 60 minutes by default, or sooner if the global limit is lower. A zone's `thermostat_max_age_minutes` can override that limit. Room-level forecast diagnostics count direct readings at both ends of each evaluated window.
- **Heating**. Set zone emitter type, approximate thermal capacity in kW and minimum on/off duration in minutes. Configure a `demand` binary sensor or use a mapped climate entity's `hvac_action`. On a shared heat source, allocator weights use observed single-zone delivery where there is sufficient data. Check attribution in the model report.
- **Tariff**. Configure published price entities via `tariff_entities`. The reference mapping uses Octopus Energy events with `rates` and VAT-inclusive amounts. Supply field names and the rates attribute for other providers. A recurring schedule can supply explicit prices or infer a band from complete observed intervals. For a variable tariff such as Agile, omit recurrence so missing future prices are flagged. Use `price_entity` alone only for an actually flat tariff.
- **Weather and energy**. Configure `weather` and `outdoor`. A missing hourly forecast falls back to observed outdoor temperature and is labelled accordingly. Configure the hydraulic sensors and optional independent electrical power sensor, reported power, or COP. The estimated cost excludes standing charges. Daily and monthly amounts cover logged intervals and can be incomplete.
- **Learning**. Diagnostics shows the local snapshot count, latest capture, training source and temperature coverage. Use `snapshot_days` to change retention and `history_days` to limit how much of that window to train on. Set `recorder_bootstrap` to `false` for local-only training. The optimiser learns from what it has collected and preserves gaps when your laptop sleeps or Home Assistant is unavailable. Shadow can fit a provisional response from a partial day and identifies zones still using a default response. A ready model needs a chronological holdout of at least one day, repeated active and idle episodes, and usable multi-hour predictions. **Retrain** fits the available observations immediately.

An infeasible minimum-temperature forecast reports the shortfall by zone in °C·h. A temperature 1°C below its minimum for an hour contributes 1 °C·h. Check whether the plan used a provisional thermal response when interpreting a shortfall.

The optimiser first tries to hold the absolute room minimums with preheating and no new space heating during slots that overlap a labelled peak window. It can accept a temporary dip below the comfort target, and an existing call can finish its minimum run. If a peak-free plan cannot hold the room minimums, it minimises predicted peak electricity use while holding them, then considers comfort and overall cost. If no plan can hold the room minimums, the forecast is diagnostic and Automatic falls back to conventional heating. All hours use their actual forecast electricity rate divided by predicted COP. The plan overview shows configured tariff bands and the rate for the selected interval. Intervals crossing a tariff boundary show the time-weighted price used in the solve.

To filter ventilation events, add exterior door and window contact entities to `ventilation.contacts` in Advanced settings. The optimiser archives the contacts with its existing snapshots. It skips any thermal training or validation interval that overlaps an opening of at least `min_open_minutes` (default 10) or the subsequent `settle_minutes` after closure (default 15). Brief openings and periods without contact history remain eligible. Recorder can supply earlier contact events while the archive fills. Diagnostics shows the count of flagged intervals.

### Domestic hot water

The Ecodan profile enables cylinder planning in Shadow, Assisted and Automatic. The forecast shows cylinder temperature, the next heating window, predicted reserve shortfalls, and DHW electricity cost. The joint plan allocates the shared heat pump to either the heating zones or the cylinder in each interval. The conventional baseline covers space heating, so the dashboard omits a joint savings estimate.

The `dhw` settings accept the live cylinder temperature, normal setpoint, restart differential, and current DHW permit status. The planner models an effective tank temperature. It can infer capacity from observed recovery periods and expected draws from repeated temperature drops. Until enough history is available, the dashboard identifies its provisional 190-litre model and insufficient draw history. Set `volume_litres` if you know the capacity. An optional `draws` list with local `time` and thermal `kwh` overrides learned demand. The service reserve defaults to the observed normal target minus the controller's restart differential. It is a planning input for hot-water availability.

Configure `hygiene_entity` if the controller exposes an active status and `protected_windows` with confirmed local `start`, `end`, and optional `days` such as `["sun"]`. An active hygiene cycle or configured window reserves the heat pump in the plan. The forecast does not credit heat from a protected cycle because its delivered energy is uncertain. The reference profile leaves future protection windows empty pending confirmation of the controller's schedule. It reads the existing Cosy permit state; a proposed window can fall outside the current automation schedule. Home Assistant and the FTC7 continue to run that schedule and the hygiene programme. [Ecodan ESPHome control and telemetry](https://github.com/gekkekoe/esphome-ecodan-hp/blob/main/asgard/manual.md)

In Automatic, set `dhw.request_entity` to the Ecodan's **Regular DHW** entity. Older firmware exposes a `switch.*` and newer firmware exposes a `button.*`. The optimiser requests a cycle only when the FTC permits DHW and both space-heating demand and the compressor have stopped. The FTC's operating mode confirms the cycle, and the optimiser pauses space-heating commands while it runs. The normal cylinder target and hygiene programme stay under FTC control. [Ecodan regular DHW behaviour](https://github.com/gekkekoe/esphome-ecodan-hp/blob/main/asgard/manual.md#13-settings--dhw--legionella)

Switch-based firmware can temporarily raise the target to start a regular Eco cycle. Map the live normal setpoint and restart differential, then set `dhw.request_max_c` to the verified ceiling for that temporary target. The example allows up to 53°C with a normal target of 46°C and a 6°C restart differential.

When a regular DHW request entity is configured, Shadow and Assisted model a normal recovery cycle and check the current FTC permit. The planner skips new DHW starts in a labelled peak period when the cylinder is forecast to coast above its reserve with a 1°C margin and useful heat is cheaper just afterwards. Active and protected cylinder programmes retain priority.

#### Let the optimiser defer an early recovery

The optional [Ecodan ESPHome package](examples/ecodan-dhw-deferral.yaml) gives the optimiser temporary control of the **Prohibit DHW** switch. The device starts releasing a deferral after at most ten minutes, or sooner on a low tank temperature, defrost or a protected operating mode. It retains its ownership record until the FTC confirms release. If the serial connection is interrupted, it retries once the FTC can be reached. On reboot it only recovers a deferral the package owned. [Ecodan server control](https://github.com/gekkekoe/esphome-ecodan-hp/blob/main/asgard/manual.md#server-control) · [ESPHome user-defined actions](https://esphome.io/components/api/#user-defined-actions)

Disable the existing Cosy DHW on/off automations, then start with **Prohibit DHW** off and server control enabled. Keep the FTC's hygiene programme enabled and configure its complete schedule in `dhw.protected_windows`. The app will not start a deferral overlapping those windows. Set `dhw.minimum_c` to your minimum service temperature and use the same value for the ESPHome substitution `optimiser_dhw_minimum_c`. With `dhw.deferral.temperature_buffer_c` (default 1°C), the live and predicted tank temperatures must both stay above the floor plus the buffer for the app to keep deferring. Install the package alongside the Ecodan base and server-control packages on the heat pump's ESPHome node.

Add `dhw.deferral` in Advanced settings with the actual ESPHome action and binary sensor IDs from Home Assistant.

```json
{
  "service": "esphome.heatpump_controller_optimiser_dhw_deferral",
  "active_entity": "binary_sensor.heatpump_controller_optimiser_dhw_deferral_active",
  "temperature_buffer_c": 1,
  "conflicting_automations": [
    "automation.heating_cosy_times_dhw_on",
    "automation.heating_cosy_times_dhw_off"
  ]
}
```

For a planned DHW handoff, the optimiser clears space-heating demand and waits for the compressor to stop before releasing its deferral. It then waits for FTC permit readback before sending a regular request. The FTC can start recovery itself once its inhibit clears. The watchdog also releases the deferral when fallback or hygiene protection takes priority. You can leave Automatic while that release is pending on the ESPHome device. Shadow and Assisted issue no control calls.

### Shared flow temperature

Shadow and Assisted can include supply-temperature scenarios in the same solve as space heating and hot water. The FTC7 profile uses `climate.heatpump_controller_zone_1_flow_temp` as the reference for the shared supply. The second climate entity represents the same supply for planning purposes. At each interval the model chooses a single temperature for all active space-heating zones. Hot-water intervals and idle intervals have no space-heating flow target.

The chart compares the selected programme with a reference-flow solve using the same building, weather, tariff, comfort and hot-water inputs. For weather compensation, configure `flow.weather_curve` with outdoor and supply pairs, such as `[[0, 40], [10, 30]]`, using the actual curve for your installation. Otherwise the app can estimate the curve from settled space-heating feed temperatures across enough distinct outdoor temperatures. Until that evidence exists, it labels the comparator as a fixed-temperature reference. Cost differences appear only when both solves meet the floor, have comparable comfort and hot-water service, and the building model is validated.

Lower flow is modelled as using less electrical energy per unit of heat. Emitter and COP responses are estimates. At zero or negative tariffs the space-flow objective retains a small energy penalty to avoid heating just to consume electricity. Forecast bills still use the signed tariff. Native setpoint increments and configured limits restrict the candidates. The default compares sustained targets while transitions are unmeasured. Set both `flow.max_change_c_per_hour` and `flow.min_hold_minutes` to evaluate characterised transitions. The model reserves one interval for settling after a change. If an adaptive solve fails, the app uses a feasible reference plan when available. Infeasible trajectories are labelled as diagnostics and omit the next flow target.

Set `flow.enabled` to `false` for ordinary fixed-flow planning. The mounted profile supplies the new section at startup if the saved settings have none.

In Automatic, `flow.live` enables writes to the shared supply entity while the FTC7 is in **Heat Flow Temperature** mode. The operator selects this mode on the FTC7. The app waits for space-heating demand and the compressor to stop before changing the target. Set explicit equipment-safe `min_c` and `max_c` limits for the shared emitters. The example limits the target to 25–40°C, with a 4°C/hour rate limit and a 30-minute hold. With weather compensation selected, the FTC7 keeps control of flow temperature. [ESPHome Ecodan configuration](https://github.com/gekkekoe/esphome-ecodan-hp/blob/main/asgard/ha-config.md)

### Enable Automatic

1. In `.env`, set `ALLOW_AUTOMATIC=true` and recreate the container with `docker compose up -d --build`. Shadow remains selected until you change the mode.
2. Check the zone thermostat mappings and temperature bounds in Advanced settings. The Ecodan example configures each Heatmiser NeoStat as `control.actuator: "heatmiser_hold"`. When upgrading a saved profile, the container imports missing actuator settings from matching entities in the mounted profile. Existing values take precedence. The Home Assistant token needs permission to call the mapped services.
3. In the dashboard select **Automatic · live equipment control** and confirm. The app reduces a longer planning interval to the planning step. With Automatic armed, commands begin on a feasible current plan as soon as the model passes validation. Select **Heat Flow Temperature** on the FTC7 if you also want the optimiser to set the shared flow target.

Automatic plans on/off thermostat demand using the estimated output of each emitter. It requests only the current interval through Heatmiser timed holds. Actual delivered heat varies with the plant and is used in the next plan. Holds expire on the thermostat and return it to its own schedule if the app stops. Room temperature ceilings, absolute minimums, dwell times, overrides and protected plant operation can defer a command. [Heatmiser thermostat services](https://github.com/MindrustUK/Heatmiser-for-home-assistant/blob/dev/docs/services.md)

Shadow and Assisted use the same on/off zone model when all zones have timed-hold actuators configured. Flow changes are planned from the controller's reported setpoint. Measured water temperature is shown separately.

The app estimates average heat per thermostat call from solo-zone runs, including compressor-off observations. Measured heat allocation while the compressor is running is used separately to fit the thermal response. Readiness checks both observed heat and thermostat demand against held-out temperatures, including three independent overnight demand forecasts. Coupling is used only when separate overnight trials show it improves both on an independently fitted model and on temperature persistence. Each configured room is scored at its real sensor update times, starting from the same fused room offset used for planning. Automatic requires enough independent three-hour forecasts for every room.

The dashboard reports the current control state and any owned targets. Manual overrides take precedence. The app journals actuator requests and readback in `./data/control.json`. Changing away from Automatic first releases its own holds and restores its original flow target when safe. If confirmation is pending, the dashboard asks you to retry the mode change and pauses new commands in the meantime. A hard crash can leave the FTC fixed-flow target at its last bounded value until the app reconnects. The thermostat holds still expire on their own. The FTC retains responsibility for frost protection, compressor protection, defrost and cylinder safety.

## Home Assistant companion

The Docker service owns learning and planning. The optional [HACS companion](custom_components/heat_pump_optimiser) adds sensors and buttons to Home Assistant. To distribute it through HACS, publish this repository, replace the manifest's repository URL and add it as an Integration custom repository. For manual evaluation, copy `custom_components/heat_pump_optimiser` under your Home Assistant configuration directory, restart Home Assistant and add **Heat Pump Optimiser Companion** in **Devices & services**. Configure the reachable dashboard URL and password. [HACS integration requirements](https://www.hacs.xyz/docs/publish/integration/)

An [example Lovelace dashboard](examples/lovelace.yaml) uses the companion entities. Adjust the example IDs to match the entity registry. The Docker dashboard contains the future plan and cost graphs.

## Historical replay and tests

```sh
.venv/bin/python -m heatpump.replay recording.json settings.local.json --output replay.json
.venv/bin/python -m pip install pytest
.venv/bin/python -m pytest -q
```

With the same environment variables as live mode, add `--capture` to write a read-only Recorder and forecast snapshot to a new recording file. A recording contains a `history` mapping from entity IDs to Recorder state rows and an ordered `frames` list. Each frame has an ISO 8601 `at` timestamp, `states` in the usual Home Assistant state format, and optionally an archived hourly `forecast` array as available at that time. Tariff publications belong in each frame's state attributes. Replay fits only on measurements available by that frame. Use archived forecasts for retrospective performance evaluation. Replay without forecasts uses a labelled observed-temperature persistence assumption.

See the [design and commissioning assumptions](docs/design.md).
