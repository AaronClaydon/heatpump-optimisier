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

Docker Compose stores configuration changes, the latest plan, the fitted model and the energy ledger in the project's `./data` directory on the host. The mounted JSON seeds an empty data directory. Future edits apply through the dashboard. The container runs as UID and GID 10001, which need write access to the directory on Linux. The optimiser captures the configured sensor values roughly every five minutes while running in Shadow, Learning, Assisted or Automatic mode. The snapshots live in `./data/sensor-history.sqlite3` and survive container restarts. It keeps seven days by default. Recorder can supply older observations while the archive fills. The live room graph collects up to six hours of samples in memory.

To use a token file, mount it into the container with read permission for UID 10001 and set `HA_TOKEN_FILE` to the path inside the container. The default dashboard port binds to loopback. For Home Assistant or another LAN client, set `UI_BIND_ADDRESS` to the Docker host's LAN interface and configure a strong `UI_PASSWORD`. Use a trusted network or HTTPS reverse proxy. The HTTP Basic username is `optimiser`.

## Configure the model

- **Comfort**. A zone can have any number of distinct room sensors. Edit room targets or apply one target to all rooms in a zone. Advanced settings provide per-room `schedule` intervals with local `start` and `target`, `tolerance`, `max_preheat`, `maximum`, `absolute_min`, `priority`, `occupancy` and `unoccupied_setback`. Occupancy is held at its current observed state over the horizon.
- **Temperature inputs**. Each zone blends its thermostat's measured `current_temperature` with the room sensors. Recent measurements get the most weight. Room readings start losing weight after `room_fresh_minutes` (20 by default). A fresh thermostat can estimate a delayed room temperature using a recent paired reading or an offset learned from sensor history. The dashboard shows measurement age and flags estimates. Set `max_age_minutes` on an individual room to match its device's update pattern. The global `stale_minutes` (180 by default) applies when a room has no override. A zone can use a separate `thermostat_temperature_sensor` for the measured temperature, with the climate reading as fallback. Thermostat temperatures expire after 60 minutes by default, or sooner if the global limit is lower. A zone's `thermostat_max_age_minutes` can override that limit. Room-level forecast diagnostics count direct readings at both ends of each evaluated window.
- **Heating**. Set zone emitter type, approximate thermal capacity in kW and minimum on/off duration in minutes. Configure a `demand` binary sensor or use a mapped climate entity's `hvac_action`. On a shared heat source, allocator weights use observed single-zone delivery where there is sufficient data. Check attribution in the model report.
- **Tariff**. Configure published price entities via `tariff_entities`. The reference mapping uses Octopus Energy events with `rates` and VAT-inclusive amounts. Supply field names and the rates attribute for other providers. A recurring schedule can supply explicit prices or infer a band from complete observed intervals. For a variable tariff such as Agile, omit recurrence so missing future prices are flagged. Use `price_entity` alone only for an actually flat tariff.
- **Weather and energy**. Configure `weather` and `outdoor`. A missing hourly forecast falls back to observed outdoor temperature and is labelled accordingly. Configure the hydraulic sensors and optional independent electrical power sensor, reported power, or COP. The estimated cost excludes standing charges. Daily and monthly amounts cover logged intervals and can be incomplete.
- **Learning**. Diagnostics shows the local snapshot count, latest capture, training source and temperature coverage. Use `snapshot_days` to change retention and `history_days` to limit how much of that window to train on. Set `recorder_bootstrap` to `false` for local-only training. The optimiser learns from what it has collected and preserves gaps when your laptop sleeps or Home Assistant is unavailable. A ready model needs repeated active and idle episodes and usable multi-hour held-out predictions. **Retrain** fits the available observations immediately.

### Domestic hot water

The Ecodan profile enables cylinder planning in Shadow and Assisted. The forecast shows cylinder temperature, the next suggested heating window, predicted reserve shortfalls, and DHW electricity cost. The joint plan allocates the shared heat pump to either the heating zones or the cylinder in each interval. The conventional baseline covers space heating, so the dashboard omits a joint savings estimate.

The `dhw` settings accept the live cylinder temperature, normal setpoint, restart differential, and current DHW permit status. The planner models an effective tank temperature. It can infer capacity from observed recovery periods and expected draws from repeated temperature drops. Until enough history is available, the dashboard identifies its provisional 190-litre model and insufficient draw history. Set `volume_litres` if you know the capacity. An optional `draws` list with local `time` and thermal `kwh` overrides learned demand. The service reserve defaults to the observed normal target minus the controller's restart differential. It is a planning input for hot-water availability.

Configure `hygiene_entity` if the controller exposes an active status and `protected_windows` with confirmed local `start`, `end`, and optional `days` such as `["sun"]`. An active hygiene cycle or configured window reserves the heat pump in the plan. The forecast does not credit heat from a protected cycle because its delivered energy is uncertain. The reference profile leaves future protection windows empty pending confirmation of the controller's schedule. It reads the existing Cosy permit state; a proposed window can fall outside the current automation schedule. Home Assistant and the FTC7 continue to run that schedule and the hygiene programme. [Ecodan ESPHome control and telemetry](https://github.com/gekkekoe/esphome-ecodan-hp/blob/main/asgard/manual.md)

If `./data` already contains saved settings, merge the `dhw` block from the local profile into the dashboard's advanced settings. An empty data directory loads it automatically.

### Shared flow temperature

Shadow and Assisted can include supply-temperature scenarios in the same solve as space heating and hot water. The FTC7 profile uses `climate.heatpump_controller_zone_1_flow_temp` as the reference for the shared supply. The second climate entity represents the same supply for planning purposes. At each interval the model chooses a single temperature for all active space-heating zones. Hot-water intervals and idle intervals have no space-heating flow target.

The chart compares the selected programme with a reference-flow solve using the same building, weather, tariff, comfort and hot-water inputs. For weather compensation, configure `flow.weather_curve` with outdoor and supply pairs, such as `[[0, 40], [10, 30]]`, using the actual curve for your installation. Otherwise the app can estimate the curve from settled space-heating feed temperatures across enough distinct outdoor temperatures. Until that evidence exists, it labels the comparator as a fixed-temperature reference. Cost differences appear only when both solves meet the floor, have comparable comfort and hot-water service, and the building model is validated.

Lower flow is modelled as using less electrical energy per unit of heat. Emitter and COP responses are estimates. At zero or negative tariffs the space-flow objective retains a small energy penalty to avoid heating just to consume electricity. Forecast bills still use the signed tariff. Native setpoint increments and configured limits restrict the candidates. The default compares sustained targets while transitions are unmeasured. Set both `flow.max_change_c_per_hour` and `flow.min_hold_minutes` to evaluate characterised transitions. The model reserves one interval for settling after a change. If an adaptive solve fails, the app uses a feasible reference plan when available. Infeasible trajectories are labelled as diagnostics and omit the next flow target.

Set `flow.enabled` to `false` for ordinary fixed-flow planning. The mounted profile supplies the new section at startup if the saved settings have none.

The FTC7 can run in weather compensation while the app evaluates these scenarios. Later commissioning of live flow control would use the FTC7's fixed-flow heating mode and one climate entity, with verified emitter limits and measured capacity and COP response. Shadow and Assisted produce recommendations; the app leaves configuration of the FTC7 mode to the operator. [FTC heating control modes](https://mitsubishi-les.pl/my-360/en/plyta-ftc/ftc-board/) · [ESPHome Ecodan configuration](https://github.com/gekkekoe/esphome-ecodan-hp/blob/main/asgard/ha-config.md)

### Thermostat control

Shadow and Assisted show recommendations for the two thermostats and cylinder. The solver chooses thermal kW for each emitter. Predicting temperatures from previously delivered heat establishes forecast performance. Applying that power through a thermostat also requires evidence of its temperature step, switching thresholds, delay and delivered output for each combination of zone calls.

**Automatic currently inhibits new thermostat commands.** The installation switches and `control.verified` cannot enable a boost or setback. There is no commissioned model for translating planned kW into achievable setpoints and verifying delivered heat. Equipment and Home Assistant continue to manage switching, frost protection, defrost, weather compensation, DHW and hygiene. Automatic planning reserves observed cylinder cycles and uses space heating only.

The thermal readiness check requires solo-zone heating in training, a measurable fitted response, multiple heating and idle episodes in held-out history, and a three-hour forecast that improves on holding the current temperature. On solo heating windows the forecast must also improve on omitting the new heat. The API exposes per-room errors for forecasts whose start and end have direct, recent sensor updates. A room can have zero eligible endpoints even while the blended zone validates. Room estimates and carried-forward values never count as direct room validation.

For installations upgraded from an earlier controller, Automatic can recover already-owned thermostat targets. It checks the original mapping, safe limits, manual changes, operating mode, defrost, protected cylinder periods and mapped hold signals. Each restore intent and service response is journaled per thermostat. A later target observation confirms recovery. The last 256 events and outstanding ownership are visible in `/api/status` under `control_recovery`. Resolve any outstanding recovery while Automatic is still armed. Changing away from Automatic first attempts recovery using the old mappings. If a thermostat cannot yet confirm restoration, the settings request reports the reason and can be retried. Shadow makes no thermostat calls. Starting the service disarmed preserves any old journal for inspection.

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
