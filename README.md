# Trail Planner

A local map and deterministic terrain router for candidate hiking-trail alignments in British Columbia. The package remains `aco_router`, but version 3 replaces Ant Colony Optimization with A* and construction-aware search.

## Run

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[test]'
.venv/bin/trail-planner serve --config config.ini
```

Open http://127.0.0.1:8765. Set endpoints, select a profile, and **Find route**: the planner returns the alignment that best balances length, gentle grades and ease of construction, followed by every distinct alternative corridor whose cost is within `max_cost_increase_pct` (25%) of it; the shaded overlay is the viable region they came from. **Calibrate weights** runs several short, coarse searches with varied cost weights. Pick the variant that looks best and "Use these settings" copies its values into the form. The server binds only to localhost. Searches run in a worker process; cancellation retains completed candidates. Restarting the server retains saved jobs but does not resume searches.

```bash
.venv/bin/trail-planner search --config config.ini --seconds 60
.venv/bin/trail-planner discover --config config.ini
.venv/bin/trail-planner fetch --config config.ini
.venv/bin/trail-planner benchmark --config config.ini --seconds 1800 [--runs cold,warm] [--profile]
.venv/bin/python benchmarks/legacy_comparison.py --budget 10
.venv/bin/python -m pytest
```

Run statuses: `valid` (a validated route), or `cancelled`, `memory_limit`, `missing_data`, `validation_failed`, `time_limit`, `corridor_exhausted` or `infeasible`. A cancelled or memory-limited run reports that status and keeps its best candidate. The `search` entry records the search outcome and each profile attempt.

Every search acquires its data automatically: LidarBC DEM tiles (nearest the route first, up to `max_download_gb`, default 20 GB), the NRCan MRDEM 30 m DEM where local data leave gaps, and BC water, road and trail layers. Network failures become warnings, and the search uses cached data. `discover` lists LidarBC tiles; `fetch` prefetches everything a search would acquire. With `resolution_m = auto` and `buffer_m = auto` (the defaults), the planner uses the finest data class that covers the endpoints with at least `auto_buffer_min_m` on every side, and the widest buffer (up to `auto_buffer_max_m`) that class covers. Where the route then runs over data at least twice as fine (usually LiDAR), those stretches are re-searched on that data at its own spacing (never finer than `refine_resolution_min_m`) and spliced in where both datasets agree; each route lists the spacing of every stretch. Original `data/`, `output_production/`, `_archive/`, and personal files are preserved. New caches, jobs, exports, and benchmark reports live in `.trail-planner/`.

### Roads and trails (experimental)

Open **Roads and trails** in the map or use `[roads]` in the INI file. Both switches default to off.

- **Use roads for driving** (`use_roads`) compares walking from the original start with a single drive followed by a hike. The start must be within `road_snap_m` (50 m) of an eligible road; roads in reach that meet near the start count as one, and the nearest is used. For an ambiguous start (unconnected roads in reach, such as parallel carriageways) choose an atlas line ID. Select a preferred stop by clicking an eligible road or set `road_stop` to a JSON pair `[longitude, latitude]`. A preferred stop gets tested first when reachable. It cannot override access or terrain checks.
- **Prefer walking on roads** (`prefer_road_walking`) works with either driving setting. Following eligible Digital Road Atlas roads charges half distance and waives grade-squared, ascent and descent costs by default. Physical limits still apply. Skid tracks (`walk_skid_tracks`) cost 95% and retain elevation costs.
- **Use mapped trails (OpenStreetMap)** (`walk_mapped_trails`) is off by default (experimental until calibrated). The planner can follow existing trail geometry and use the terrain solver to connect endpoints and disconnected mapped sections. Existing trails are measured where the DEM permits and reported with warnings when they exceed the selected profile. Terrain connectors must meet that profile. Trails come from the Geofabrik British Columbia extract (about 1.25 GB; refused if larger than `max_download_gb`): the first search that needs them downloads it once and indexes its paths and tracks into `.trail-planner/osm/`; later searches read the index, offline too. To refresh the trails, delete `.trail-planner/osm/`. If the trails are unavailable, the planner still tries the terrain and any enabled Digital Road Atlas routing.
- Use the layer picker for eligible roads, trails, tracks and sampled stops. Blue shows driving, green road walking, purple trails, dashed brown skid tracks and orange bush. Click an atlas feature to exclude driving, remove a walking discount, or block walking along its mapped alignment. IDs in settings are strings. Refreshing requests fresh atlas data on the next search.
- `road_time_limit_s` is the overall mixed-search target. CLI `--seconds` overrides it and the per-corridor cap. Acquisition, compiled field calculations and final validation may finish after cancellation is requested. A mixed result includes `road_search`, a separate `walking_baseline` when feasible, and ordered `legs`. Route-level cost includes driving and transfer. Hiking metrics retain physical distance and ascent alongside the charged terms.

The [BC road atlas](https://catalogue.data.gov.bc.ca/dataset/bb060417-b6e6-4548-b837-f9060d94743e) does not establish current access, parking, direction or condition. Driving assumes two-way travel where unknown. Check all suggested approaches in the field. Search coverage and sampled stops limit the result. No mixed journey is labelled optimal. [Implementation notes and calibration plan](docs/road_and_bush_route_finder_plan.md).

Saved JSON settings work with `--config`. Old ACO configuration is intentionally rejected; migrate using `config.ini.template`. The Python entry point is `find_routes(Settings.from_dict(...))`. ACO classes and pheromone-based result contracts have been retired.

## Model and presets

Profiles are **provisional, editable planning presets**, not ability certifications or formal trail standards:

| Profile | Maximum grade | Sustained threshold | Steep allowance | Recovery | Turn radius | Side slope |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Easy | 10% | 5% | 20 m | 30 m | 10 m | 45% |
| Beginner | 15% | 8% | 40 m | 20 m | 8 m | 65% |
| Reasonably fit | 25% | 12% | 80 m | 15 m | 5 m | 85% |
| Advanced | 35% | 18% | 150 m | 10 m | 3 m | 110% |

Grade uses absolute rise divided by horizontal distance in both directions. Steep distance accumulates above the sustained threshold and resets only after the full recovery distance at or below that threshold. Steep/recovery states are conservatively quantized to one metre at primitive boundaries. Side slope is the terrain gradient perpendicular to travel.

Construction search uses sixteen headings with straight and tangent-continuous cubic turn primitives (22.5°–135°), plus 180° switchbacks onto the nearest parallel leg that the minimum turn radius allows. Each primitive is sampled at intervals no greater than one quarter of a raster cell. This is a discrete alignment model: its optimum is not the optimum over every possible continuous trail. A grid reference mode is available with `construction=false` and `min_turn_radius_m=0`.

If a route finds no solution under the selected profile (proven infeasible, corridors exhausted, or out of time with no candidate), it retries automatically under the next harder profile's preset limits. Each route card names the profile it used. Every route obeys its profile's hard limits. The route minimises one cost:

length + grade weight × integral of squared grade + ascent/descent weights × respective elevation changes + side-slope weight × integrated side slope + curvature weight × integrated absolute curvature + stream-crossing weight × entries into mapped stream cells.

Weights express equivalent length penalties, not monetary estimates. Because grade is squared, a fixed climb is cheapest near 1/√(grade weight): the default 150 favours about 8% on open ground and 11–13% across 30–50% hillsides, where side slope also counts. A switchback costs about 63 m (curvature 20) and a stream crossing 200 m. Each route card breaks its cost into these terms. Stream entries are raster-based crossing proxies and may merge nearby streams. Constraints and metrics are recomputed from geometry before publishing, then every exported WGS84 route is re-checked by an independent validator (`validation.py`: its own reprojection, sampling, grade, steep-run, side-slope, turn-radius and endpoint rules). Routes failing it are shown with their errors and excluded from GPX/GeoJSON. A route may not cross, touch or retrace its own track (a trail junction a hiker would cut through). If the best route does, the crossing cells are excluded and the route is re-solved, and the repaired route carries no optimality claim. Each route lists its sustained steep sections; export geometry is not smoothed. Local distances are ground metres (projected distance divided by the projection scale factor).

## Optimality, resources, and data limits

Each search first screens the whole area: two relaxed Dijkstra fields (cost from the start and to the goal, straight 16-direction steps, no turn radius or steep-run rule, limits slightly loosened) bound what any route through each cell can cost. Every cell through which a route could come within the viability threshold of the first validated route forms the viable region; it is split into distinct corridors (two routes are one corridor when `max_overlap_pct` of each lies within `alternative_separation_m` of the other). Each corridor is searched with the full lattice inside its own band, guided by the screen, with its own `time_limit_s`, then refined on finer data. A final whole-area A* seeded with the best route uses an admissible, consistent lower bound (straight-line length plus the least grade² exposure and net climb a route of that length can have); only when it completes is the best route reported as optimal on the searched grid. The screen's bounds are calibrated rather than proven, so the corridor list is complete only with respect to the screen model. The search core is compiled with Numba; the first run in a new environment spends a few seconds compiling. Weighted candidates never carry an optimality claim or a lower-bound estimate. A resource-limited candidate is explicitly unproven; corridor exhaustion is not global infeasibility. No route inside the selected boundary says nothing about routes outside it.

The time budget applies per profile attempt: each gets the full `time_limit_s`. Data acquisition and preparation are excluded. When a route stops at its time or memory limit, the result recommends a resolution and buffer estimated to finish within the budget. The UI can apply them; the estimate is not a guarantee. Memory defaults to 60% of available RAM, with raster preflight and process RSS checks. Polling is cooperative, so very short time budgets are approximate. Thirty minutes is a target, not a demonstrated guarantee for all 30 km routes.

Missing elevations remain barriers. Bilinear interpolation never bridges NoData; diagonal corner cutting is rejected. Data are warped into a metric CRS only for the selected window. Terrain resolution and original source pixel units are recorded; resampling does not add detail. The supplied example endpoints lie on steep terrain and may be infeasible under the beginner preset.

Sources: [LidarBC](https://lidar.gov.bc.ca/), [BC topographic data](https://www2.gov.bc.ca/gov/content/data/geographic-data-services/topographic-data), and BC OpenMaps WFS. Lake/river polygons block travel; stream crossings receive a construction penalty and map markers. Roads and recreation lines are context only. Unavailable layers are displayed explicitly. Basemap tiles use OpenStreetMap; Leaflet is vendored locally with its license. Soil, vegetation, excavation volume, access rights, and field conditions are outside the model.

## Verification and maintenance

Tests use deterministic raster/vector fixtures and mocked services, covering reference-optimum agreement, endpoints, curved turns, switchbacks, sustained grades, barriers, raster seams, corridors, profiles and cost weights, calibration, exports, cancellation, resource limits, and real worker-process jobs. `tests/test_browser.py` runs the desktop/mobile map workflow and is skipped unless Playwright's Chromium is installed (`python -m playwright install chromium`, or set `PLAYWRIGHT_CHROMIUM_EXECUTABLE`).

The benchmark command runs the cases in `benchmarks/cases.json` (5/15/30 km on local 082F coverage). Each run executes in its own process: a cold run starts from an empty raster/layer cache, a warm run reuses it, and acquired LiDAR tiles are shared. Reports separate acquisition, preparation and search time, and record peak RSS for the whole run, the search outcome, expansions per second and route metrics. Missing coverage or infeasibility is a recorded outcome, not a passed performance target. `benchmarks/legacy_comparison.py` re-runs the retired ACO engine (extracted from commit `f43fd92`) against A* under equal budgets, judged by the independent validator.

Implementation is split by responsibility: settings, geometry/validation, search, geographic data, orchestration/exports, local API, CLI/benchmarks, and a buildless interface. Dependencies and commands live in `pyproject.toml`; `requirements.txt` is a compatibility install entry point.
