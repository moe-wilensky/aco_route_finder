# Gap report 01: `aco_update_20261119.md` vs. current working tree

Date: 2026-11-19. Baseline: uncommitted working tree on `main` (HEAD `f43fd92` still contains the ACO code).
Method: read all of `src/aco_router/`, `tests/`, `pyproject.toml`, config files, README; ran `.venv/bin/python -m pytest` (**31 passed**, 3.6 s); sampled `.trail-planner/benchmarks/` and `.trail-planner/latest/`.

## Summary

The structure the plan asks for is in place. A* with an 8-neighbour reference grid and a 16-heading state lattice has replaced the ACO engines. There is one strict `Settings` model, the three objectives, independent re-validation, a FastAPI/Leaflet local UI with a worker-process job API, LidarBC/WFS data access, and a single CLI. Configuration, packaging and test discovery are consolidated. The small-fixture correctness acceptance is mostly met.

The largest gaps are about **measured quality at real scale**, not features:

1. **No benchmark has produced a route.** Every recorded 5/15/30 km run is `infeasible` or `time_limit` with zero routes. The 30-minute target has never been measured: the longest budget used was 30 s.
2. **The ACO comparison isn't reproducible.** `legacy-comparison.json` exists, but the script that produced it is not in the repo, and the ACO code has been deleted from the tree.
3. **Search performance hasn't been optimised.** The search is pure-Python `heapq`/dict with no Numba, and no profiling is recorded. Ten seconds on a 30 km case expands only about 26k states.
4. **Coarse-to-fine search is narrower than planned.** It finds a single corridor, not several, and builds its coarse terrain by striding (decimating) rather than aggregating.
5. **Some acceptance tests are missing.** There is no planner-level corridor-mode test and no job-cancellation test. Construction-objective and profile behaviour aren't tested, and export coordinates are only checked loosely.

## Status by plan section

Legend: ✅ done · 🟡 partial · ❌ missing

### 1. Correctness and measurable quality

| Plan item | Status | Evidence / gap |
|---|---|---|
| Deterministic synthetic fixtures | ✅ | Inline fixtures in `tests/test_planner.py` (flat, ramps, random blocked grids, two adjacent GeoTIFF tiles). |
| Cached BC benchmark areas recording feasibility, cost, distance, ascent/descent, grades, runtime, peak memory | 🟡 | `benchmark.py` records all of these, but uses **one hard-coded start (−117.9, 49.82) and a due-east line**. Every case is infeasible within 22–79 expansions (start cell trapped under both profiles) or times out with no route. The cases don't measure routing. |
| ACO evaluated through an independent validator | 🟡 | `.trail-planner/benchmarks/legacy-comparison.json`: 3 seeds, 1 s budget, synthetic terrain. ACO is invalid every time ("does not reach exact endpoint cell"); A* is valid and optimal. The harness isn't committed, no BC terrain was used, and ACO is now deleted, so the comparison can't be re-run. |
| Shared terrain/objective model with projected pixel sizes | ✅ | `terrain.py` (`Terrain`, `evaluate_segment`, `objective_cost`); `dx/dy` come from the metric target grid. Minor: the UTM grid-scale factor isn't applied (≤ ~0.04 % distance error). |
| Exact destination cell; snap distances reported | ✅ | `validate_route` requires exact endpoints; `metadata.endpoint_snap_m` is shown in the UI (`app.js:325`). |
| Missing elevation impassable; no mean filling | ✅ | NaN → `blocked`; bilinear sampling refuses blocked corners; NaN gradient rejects the segment. |
| DEM config propagation, bounds checks, projected CRS, raster metadata | ✅ | `geodata.search_bounds/prepare_dem`; non-metre CRS rejected; metadata records CRS, transform, sources, cache key, valid fraction. |
| Distinct outcomes: valid / proven infeasible / missing data / cancelled / resource exhausted | 🟡 | `valid`, `infeasible`, `corridor_exhausted`, `missing_data`, `cancelled`, `time_limit`, `memory_limit` exist. Gaps: an endpoint outside the prepared DEM raises a bare `ValueError` (job → `failed`, CLI → usage error) instead of `missing_data`. A source raster without a CRS is skipped silently. Per-objective outcomes are folded into one overall status: one objective's `time_limit` marks the whole run `time_limit` even when others are valid. |
| **Acceptance:** fixtures with known answers; invalid routes can't be exported | ✅ | Known-optimum, A*-vs-Dijkstra and endpoint tests; `geojson`/`gpx` refuse routes not marked `validated`. |

### 2. Deterministic engine

| Plan item | Status | Evidence / gap |
|---|---|---|
| A* over an implicit graph | ✅ | `search.search`: successors are generated lazily. |
| 8-neighbour reference; A* = Dijkstra on fixtures | ✅ | `construction=False`; `test_astar_matches_dijkstra`, `test_construction_search_and_reference`. |
| Validated A* vs ACO under equal budgets | 🟡 | Synthetic, 1 s only, not reproducible (see §1). |
| State = position, heading, steep run (+ recovery) | ✅ | State tuple `(r, c, heading, steep, recovery)`, conservatively quantised to 1 m. |
| Reusable straight and curved primitives, fully sampled | ✅ | 16 headings, straight plus cubic turns (±1, ±2, ±4 headings), sampled at ≤ ¼ cell, diagonal supercover check. |
| Max grade, turn radius, side slope, steep run with recovery reset | ✅ | `evaluate_segment`, `advance_steep`; there are dilution and recovery tests. |
| Construction proxy: side slope, curvature, stream crossings | ✅ | `objective_cost('construction')`. |
| Independent export validation; no invalidating simplification | 🟡 | `validate_route` recomputes everything from geometry, but through the **same** `evaluate_segment` code the search uses, so it isn't independent of a measurement bug. WGS84 reprojection happens after validation and is checked only at the endpoints. No simplification is applied (✅). |
| Windowed read/reproject; cache by source, extent, CRS, resolution | ✅ | `WarpedVRT` per source into the target window; `.npy` cache keyed on sources, bounds, CRS and resolution. |
| Coarse search proposing **several** corridors, refined and widened | 🟡 | One coarse guide per objective, widened ×1/×2/×4. No alternative corridors. The coarse grid is a stride (`elevation[::factor]`), so thin barriers and NoData can vanish and slopes are distorted. A weighted (w=3) seed search, not in the plan, runs first. |
| Corridor results labelled approximate; optimality only with admissible full search | ✅ | `optimal = corridor is None and heuristic_weight == 1`; UI text "optimality unproven". |
| Configurable boundary, time, memory; 60 % default; sequential alternatives | ✅ | `bounds`/`buffer_m`, `time_limit_s`, `memory_limit_mb`; RSS polled every 64 expansions. |
| CPU baseline; optimise measured bottlenecks with NumPy/Numba; defer GPU | 🟡 | CPU only (✅). No profiling and no Numba. The `lru_cache(8192)` edge cache is small for big grids, and the `costs`/`parents` dicts grow without bound. Throughput is ~2.6k expansions/s (fit-30s, 30 km case). |
| **Acceptance:** exact costs match reference; timeouts keep validated candidates without proof | ✅ (fixture scale) | `test_timeout_keeps_valid_incumbent_without_optimality`, `test_candidate_is_checkpointed_before_proof`. Not shown at BC scale. |

### 3. Profiles and alternatives

| Plan item | Status | Evidence / gap |
|---|---|---|
| Editable `beginner` / `reasonably_fit`, labelled provisional | ✅ | `settings.PROFILES`; notices in the UI, API and result warnings. |
| Meaningful units; internals hidden | ✅ | Coarse factor and corridor width sit under "advanced"; heuristic weight and quantum are not exposed. |
| One configuration model for CLI, UI, saved settings, result metadata | ✅ | `Settings.from_ini/from_dict/to_dict`, used everywhere; `result.settings` holds the fully resolved settings. |
| Shortest / gentler / construction under identical hard constraints | ✅ | `planner.find_routes`. |
| Coefficients explicit and editable; same objective for search, ranking, report, export | 🟡 | Weights are editable. Each route carries only the cost of the objective(s) that found it; routes aren't cross-scored under all three objectives, so the side-by-side comparison lacks comparable costs. |
| Deduplicate identical candidates | ✅ | Coordinate-signature dedup merges `evaluations`. Minor: interim checkpoint IDs can collide with final IDs. |
| Report distance, ascent/descent, max grade, sustained steep sections, min radius, side-slope exposure, crossings, status | 🟡 | All are present except that steep sections are reported only as the single peak length (`max_steep_m`), with no count or locations. |
| **Acceptance:** predictable behaviour when profile/objective changes on fixtures | 🟡 | Only gentler-vs-shortest is tested. No fixture shows the construction objective lowering side slope or curvature, or a route becoming feasible under `reasonably_fit` but not `beginner`. |

### 4. BC data and local map

| Plan item | Status | Evidence / gap |
|---|---|---|
| Local DEMs immediately; extent discovery; cached acquisition; coverage and resolution before search | ✅ | `discover_local`, `discover_lidar`, `acquire_lidar` (1 GB budget, host allow-list); UI shows footprints and resolution. |
| Prefer LiDAR bare-earth | 🟡 | Merge order is "finer overwrites coarser", not "LiDAR first". The LidarBC FeatureServer layers 5/6 aren't confirmed to be bare-earth DEM products (not verified offline). |
| No implied detail from resampling | ✅ | Explicit warning in the results. |
| Water polygons blocked; streams penalised and flagged; roads/trails context only | ✅ | Lakes and rivers → `blocked`; streams → crossing penalty and markers; roads and trails drawn as context only. |
| Unavailable layers shown explicitly | ✅ | Per-layer `status`; failed fetches aren't cached as empty. |
| FastAPI, localhost, buildless HTML/JS, Leaflet | ✅ | `web.py` binds `127.0.0.1` with a trusted-host and same-origin guard; Leaflet is vendored. |
| UI: endpoints, extent, profile, advanced constraints | ✅ | |
| UI: terrain context | ❌ | Only the OSM basemap; no hillshade, slope or DEM overlay. The OSM tiles need internet. |
| UI: background search, progress, cancel, keep latest valid results | ✅ | Spawned process; `result.json` checkpoints. Only one active job at a time (409). |
| UI: side-by-side metrics, elevation/grade profile, GPX/GeoJSON | ✅ | Metric cards and a canvas profile. |
| Quicker previews | 🟡 | Preview = shortest objective only, ≤ 30 s, at the **same** resolution. No coarse preview. |
| Saved settings and provenance | ✅ | Settings export/load; `metadata.sources` in result and GeoJSON. |
| Job API: create, status/results, cancel, export | ✅ | `/api/jobs…` |

### 5. Consolidation and retirement

| Plan item | Status | Evidence / gap |
|---|---|---|
| Keep package name; neutral entry point | ✅ | `aco_router.find_routes`, `trail-planner` script. |
| Preserve `start_lat/start_lon/end_lat/end_lon` | ✅ | |
| One CLI replacing production scripts | ✅ | `cli.py`: `search`, `serve`, `discover`, `fetch`, `benchmark`. |
| ACO result fields replaced; obsolete config rejected | ✅ | `from_ini` rejects `[ACO]` and related sections; `from_dict` rejects unknown keys. Not tested: an obsolete JSON payload. |
| `pyproject.toml`; no `sys.path` edits; tests exclude retired code | ✅ | `testpaths=["tests"]`, `pythonpath=["src"]`; plain `pytest` collects only `tests/`. No `sys.path` edits remain. |
| Updated template and concise README | ✅ | `config.ini.template` == `config.ini` (tested). |
| Remove blanket `*.md` ignore; keep personal ignores | 🟡 | Blanket rule removed. `AGENTS.md` and `CLAUDE.md` are now listed explicitly as ignored, but `AGENTS.md` is the project-facts file. Decide whether it should be tracked. |
| Remove old ACO engines, debug script, duplicated viz, pheromone logging, unused deps | 🟡 | Removed and declared deps trimmed. But (a) the files were **deleted, not moved to `_archive/`**, which conflicts with the standing "archive retired features" preference; they exist only in HEAD `f43fd92` until the deletion is committed. (b) `.venv` still has numba, cupy, gpxpy, matplotlib, geopy and tqdm installed. (c) Removal happened before the BC-scale replacement acceptance (benchmarks) passed, which the plan made a precondition. |
| Preserve DEM caches, outputs, personal settings, `_archive/` | ✅ | `data/`, `output_production/`, `_archive/` untouched; new artefacts go to `.trail-planner/`. |

### Test coverage against the plan's list

| Area | Status |
|---|---|
| Known optimal paths, impossible routes, exact endpoints, NoData, tile boundaries, diagonal barriers, uphill/downhill, steep-run recovery, curved-segment validation, water crossings, memory/time limits | ✅ |
| Switchbacks | 🟡 Primitive tangent continuity only; no search that must switch back up a slope. |
| Cancellation | 🟡 Search-level only; no API job-cancel test or planner-level "cancel keeps candidates" test. |
| Export coordinate accuracy | 🟡 Endpoints only, tolerance 0.00015° (~11–17 m, more than one 10 m cell); interior points aren't checked. |
| Corridor-mode pipeline | ❌ The planner fixture uses `mode='exact'`; `solve_objective` corridor/coarse paths are untested. |
| Mocked external services; tiny local fixtures | ✅ |
| Browser checks | 🟡 `tests/browser_check.py` exists (Playwright), but it's manual and wasn't run for this report. |

### Benchmarks

| Plan item | Status |
|---|---|
| Cached 5/15/30 km cases | 🟡 Present but non-routable (see §1). |
| Cold vs warm recorded separately | 🟡 Both recorded, but "cold" doesn't purge caches (`cache_hit` disambiguates). |
| Acquisition vs search time | 🟡 Preparation and search are split; download/acquisition time isn't part of the benchmark. Peak memory is taken from searches only, not preparation. |
| 30-minute target measured | ❌ The largest budget run is 30 s. |

## Recommended next steps (priority order)

1. **Make the benchmarks routable.** Pick 5/15/30 km endpoint pairs on cached DEM coverage that are feasible under at least `reasonably_fit` (e.g. along existing trail or road corridors), store them as data rather than computing a due-east line, and record a full 1800 s run.
2. **Profile and optimise the search loop** with the measured run: Numba or array-backed open/closed sets, a larger or array-based edge cache, and precomputed primitive footprints. Re-add `numba` to `pyproject.toml` only if it's used.
3. **Restore a reproducible ACO comparison** before committing the deletion. Move the old engines into `_archive/` (per the standing preference) and commit the comparison script alongside `legacy-comparison.json`, or record explicitly that the comparison is closed.
4. **Coarse stage:** aggregate rather than stride (max-pool `blocked`, mean/min elevation), and propose k > 1 corridors.
5. **Fill the test gaps:** corridor pipeline, job cancellation, construction-objective and profile fixtures, interior export accuracy with a tighter tolerance, and an endpoint outside the DEM mapped to a defined outcome.
6. **Smaller items:** a terrain/hillshade overlay; a coarse-resolution preview; cross-objective costs per route; a steep-section list; a LiDAR-first merge priority; a decision on tracking `AGENTS.md`; and updating `AGENTS.md`, which still describes `run_production_route.py`, `config.ini` `[ACO]`, "4 tests" and the GPU path.
