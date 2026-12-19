# Complete the least-effort routing plan (v2)

## Context

`docs/bc_least_effort_routing_plan_v2.md` is built through Phase 4 (last commit 8751eb9). Phases 5 and 6 are partly done and **uncommitted**. Phase 7 (the map UI) has not started. `docs/least_effort_gap_analysis.md` lists what is left; I checked its main findings against the code and the cached data.

What still stops v2 from being complete:
- **The graph allows things it should not.** Walks ford large rivers without a warning, and endpoints are moved for free, even across a barrier.
- **A caller never receives a route before proof.** A time limit returns no geometry (`search.cpp:136`, `engine.py:518`).
- **There is no UI.** Several promised results are also missing: ascent, walking time, ranked parking, accessibility shading, shorter drive, exclusions and profiles.
- **Effort factors are uncalibrated**, and some "optimal" walks fail a fine terrain check.

Outcome: an opt-in "least effort" mode in the existing app whose routes are feasible on the represented data, arrive live, and use factors tested on held-out GPX tracks.

### Your decisions (2026-12-17)
1. **Water.** Assume drivable roads have a bridge, and flag crossings without clear evidence. On foot, streams of magnitude under 100 may be crossed without a documented bridge. The threshold is a setting, to be refined later.
2. **Parking.** Unchanged: a roadside stop on a confirmed road counts as confirmed. The result will say what that rests on.
3. **GPX.** Use `sample_routes/` for calibration, local only.
4. **Order.** Correctness → live delivery → UI → terrain accuracy and calibration.

Added while building A1 (same day):

5. **Shore paths.** A mapped path stays open where it runs no more than 5 m (`[water] shore_m`) inside the mapped outline of a lake or river and crosses no stream that stops a walker. Open ground there stays blocked.
6. **OSM tracks** (`highway=track`) count as drivable roads: an assumed bridge on foot, flagged.
7. **Fords** are ignored: a mapped ford on water that stops a walker is an ordinary road crossing (assumed bridge, flagged) for walkers and cars.
8. **The 20 m bridge rule** (`bridge_match_m`) holds for OSM trails as well as DRA lines. Each piece of the line over water must lie within 20 m of a mapped bridge.

Added while building A2 (same day):

9. **Both ends join alike.** The origin and the destination each join their own cell and every mapped line within 10 m (`[network] endpoint_join_m`, replacing `[drive] destination_snap_m`), by a checked straight walk.
10. **Close ends walk straight.** Origin and destination within that distance of each other are also joined by a checked straight walk.
11. **Car start by road edge.** Every road edge within `origin_snap_m` is tried nearest first (another stretch of the same road counts); the first a straight walk from the origin reaches is the start.
12. **Split at the shore.** Mapped lines (walking and driving) are cut where they enter and leave lake and river polygons, so only the part over water carries a bridge flag; stream crossings stay whole edges. This settles A1's leftover: a destination on a road's dry approach to a bridge now gets its stop.
13. **Steep ends are also reached from the neighbouring cells.** An endpoint that is not its cell's own state also joins the centres of its 8 neighbouring cells by checked straight walks. On ground steeper than the grade limits the own cell's centre can be out of reach of a point beside it (the remote-wilderness gate case).

Added while building A3 (same day):

14. **Exclusions bar cells by their centre.** A cell whose centre lies inside an exclusion is a barrier, as outside a `search_polygon`; mapped paths and roads are cut exactly at the outline and the part inside is dropped.
15. **An endpoint inside an exclusion walks out.** It walks straight to the nearest point of the outline (checked like any straight walk) and goes on from there; only its own walks may cross the cells an exclusion bars.
16. **Excluded ground is not considered.** Being cut off by an exclusion never makes an answer incomplete, as with the BC boundary.

### Please check when approving
- **Your GPX note was cut off** at "assume any segments with speeds above,". I assume you meant above **12 km/h is not on foot**, the value `trip_modes.py` already uses. Correct me if not.
- **Lakes stay blocked on foot.** A river polygon is judged by the largest stream magnitude inside it, and stays blocked if no magnitude is known.
- **Someone walking along a drivable road** also gets the assumed bridge, with the flag. "Drivable" includes the uncertain roads (overgrown, unknown).
- **Commits:** approving this plan approves one local commit per step on `least-effort`. No pushes.

### What I measured for this plan
| Check | Result |
|---|---|
| Stream magnitude | Present on all 13,833 cached streams; 1,168 are ≥ 100 |
| River polygons | 71 of 104 have a largest magnitude < 100, so they open on foot |
| Saved walks that break the new rule | 30 km (Woden 191, Koch 300, Burton 499), remote wilderness (Slocan River 4361), remote drive-walk's walk-only comparison (4401) |
| Road and trail water crossings, 15 km grid | 100 raster hits are only 33 real intersections; an OSM bridge is nearby for 12 of 17 road crossings |
| GPX pool | 55 unique foot tracks: 33 loops or returns, 22 one-way |

## Approach

Keep reverse Dijkstra (J1), eight directions and 10 m. One step per session: failing fixture first → builder, native core, J0 reference and Python replay changed together → checks → `reviewer` → commit. `/code-review high` after each part.

### Part 0 — Preserve the current work
- **0.** Run the full suite with and without the native module, then commit the Phase 5–6 working tree as it is. Everything later is compared with this revision.

### Part A — Correct the graph
- **A1 Water.**
  - New `[water] max_foot_magnitude = 100`. In `geodata.prepare_grid`, load `streams` too and block lakes, streams ≥ the threshold and river polygons whose largest magnitude is ≥ it. A missing stream layer makes cells UNKNOWN, as lakes and rivers do now.
  - Judge network lines by exact geometry (shapely) instead of the midpoint cell. Classes: raster contact only, documented bridge, assumed bridge (drivable road), small stream, blocked. `network.build` drops blocked edges and lists them in its info.
  - Rebuild the OSM vehicle index once (`osm_vehicle.INDEX_VERSION` 2) with `bridge`, `tunnel`, `ford` and `natural=cliff`. An OSM bridge within 20 m documents a DRA crossing. Mapped cliffs become barriers off-trail.
  - Drives and network legs report `assumed_bridges` (points), with a warning.
  - Replay checks the final route line against the raw water layers, so it shares no logic with the builder.
  - Fixtures: the gap analysis example, documented bridge, shoreline road, magnitude 99 and 100, river polygon of each kind, missing layer.
- **A2 Exact endpoints.**
  - The requested points become nodes joined to their cell or a nearby line by a checked, costed movement: no barrier on the way, grade within limits, no joining bridges or tunnels.
  - The car start needs such a walk from the origin. It is charged and exported as the first leg. If it is blocked, try the next road within `origin_snap_m`. Zero remaining walk only when the destination is on an eligible stop.
  - Fixtures: opposite riverbanks, elevated road, parallel roads, two points in one cell, legal drive-only finish.
  - Guard: endpoints already on cell centres must still match `j1_pins.json` exactly. Review every other changed pin individually.
- **A3 Evidence and exclusions.**
  - `parking.evidence`: `documented`, `roadside_confirmed_road` or `roadside_uncertain_road`. Policy unchanged.
  - User exclusion polygons block cells, paths and roads alike.
  - Measure how many km of OSM roads have no DRA match. You chose DRA geometry only in Phase 3, so I will bring you the figure rather than add them.
- **A4 Gate.** Fetch the missing stream layers, run J0 parity for J1–J3, then the ten-case journey gate. Explain every changed route; the three walks above must change.

### Part B — Deliver routes and full results
- **B1 Live routes.** The native search reports each improvement through a throttled callback that also checks for cancel. On a limit it keeps the best feasible path with its lower bound and status `limit`, never `optimal`. `geodata.journey` passes these on with the round and grid they belong to. Test a limit before and just after the first candidate, during driving and during growth.
- **B2 Result fields.** Per leg: ascent, descent, elevation and effort profile, effort components, distance by surface. Walking time from a separate `[time]` speed model, or "unavailable". Named hiking and vehicle profiles. Exports are parsed back and checked for leg order, parking and endpoints.
- **B3 Extra answers from the same search.**
  - Ranked parking, using the existing `probe_states`, marked partial when some stops are unsettled.
  - A shorter-drive alternative: a second drive with a higher time weight on the same `KeptSearch`, reporting shared route and minutes actually saved.
  - An accessibility field that separates unsettled from unreachable.

### Part C — Map UI (Phase 7)
- **C1 Backend.** New job kind `least_effort` in `aco_router/web.py`, reusing `run_job`, status, cancel and export routes. Lazy import: without the native module the option is hidden and everything else works. Keep the last search in a persistent worker so changing only the origin is fast.
- **C2 Frontend.** A mode switch beside trail alignment (default unchanged), in a new `static/least_effort.js`. Shows:
  - live route, journey and comparisons, each with its own status;
  - warnings for assumed bridges, access and parking;
  - ranked parking, shading, profiles, exclusions and limits;
  - an "uncalibrated" label until D4.
- **C3 Compare.** Overlay both engines and an uploaded GPX, scored by one evaluator (`validation.replay_line`, `benchmark.rescore_journey`). Minutes and metres are never mixed.
- **C4 Gate.** Playwright tests for both modes, with and without the native module; cancel, limits and export replay; existing app tests unchanged.

### Part D — Terrain accuracy and calibration (rest of Phase 5)
- **D1 Fine terrain.**
  - First separate the causes on 15 km (166 m failing), Slocan Park and remote wilderness: diagonal sampling, 1–2 m micro-relief, or real steep ground. Measure grade over a walking-scale window, as `aco_router.validation.fine_check` does.
  - Then test a per-step "passable on LiDAR" flag: is there a fine path between neighbouring cells within the grade limit? Built per LiDAR tile in C++ and cached.
  - Adopt it if failures on LiDAR fall to zero or are explained, narrow-pass fixtures survive, and warm time grows by at most 10%.
  - Then re-decide 8 or 16 directions with equal sampling. Close the quadtree as not adopted (up to 40 times slower than uniform8 on 15 km, up to 15 GB; the 17–18% effort penalty was mostly a defect, 1–2% once fixed, see [Phase 5](least_effort_phase5.md)).
- **D2 Missing cases.** Add flat throughput, mixed LiDAR, dense vegetation and GPX reference, with pinned sources.
- **D3 Surfaces.** A per-cell surface class from VRI and fire history, a roughness class from LiDAR, and a stream-crossing cost by magnitude. Factors apply at search time, so calibrating does not rebuild caches.
- **D4 Calibration.**
  - Cut tracks at speeds above the limit, split returns at the far point, and group by area before splitting off a held-out set.
  - Fit the time model from speeds and the effort factors from route choices.
  - On the same graph, no feasible reference may cost less than the optimum. Report held-out agreement separately.
  - Change defaults only if held-out agreement improves; otherwise they stay labelled as hypotheses. I will bring you any change to the magnitude threshold.

### Part E — Performance and closing (rest of Phase 6)
- **E1 Preparation.** Profile first. Warm 15 km spends 7.6 of 14.5 s preparing; repeated DEM discovery and input loading are the known suspects. No GPU, RoutingKit or overlays unless profiling points to them.
- **E2 Final acceptance.** All cases, cold and warm, plus J1 against J2 once on the final graph. Targets from v2: delivered first route under 2 / 5 / 10 s, proof under 30 s, cached driving under 1 s, repeated destination under 2 s, memory under 16 GB. Report misses as misses. Update `AGENTS.md` and mark each v2 item done, rejected with evidence, or open.

## Main files
- `src/least_effort/`: `geodata.py`, `network.py`, `vehicle.py`, `osm_vehicle.py`, `engine.py`, `validation.py`, `results.py`, `settings.py`, `contract.py`, `calibration.py`
- `src/least_effort_cpp/`: `search.cpp`, `core.hpp`, `network.cpp`, `effort.cpp`, `bindings.cpp`
- `src/aco_router/`: `web.py`, `static/index.html`, new `static/least_effort.js`
- `tests/least_effort/` (`reference.py`, `fixtures.py`, `j1_pins.json`), `tests/test_browser.py`, `least_effort.ini` and its template
- Bump `TERRAIN_VERSION`, `NETWORK_VERSION` and `VEHICLE_VERSION` whenever what they cache changes

## Verification
Every step:
- `.venv/bin/pip install ./src/least_effort_cpp`, the CMake build and `ctest`
- `.venv/bin/python -m pytest tests/least_effort`, then the full suite with Chromium, and again without the native module
- Native equals J0 to 1e-9, and every proven journey replays to its own cost

End of each part:
- `python -m least_effort benchmark --engine journey` on the ten cases: replays feasible, walk-only and conservative cost no less than primary, warm equals first run

End to end after Part C:
- `trail-planner serve`: run Slocan Park drive-walk in the new mode, watch the live route, cancel one run, export GPX and check its legs and parking point. Then switch back and confirm trail alignment behaves as before.

## Risks
- **Blocking big streams may leave some walks with no route** where a real bridge is unmapped. Results will name the blocked crossings nearby so you can judge them.
- **BC OpenMaps failed intermittently on 13 December.** A1 and A4 need new stream downloads; missing layers are reported, never treated as dry ground.
- **55 tracks, 24 of them in one area, may be too few** for a firm held-out result. D4 may end with the defaults unchanged.
- **BC recreation trails stay out** as a source: their licence is "Access Only" (`benchmarks/least_effort/sources.json`). OSM trails cover walking.

## Status and handoff

Approved 2026-12-17. Update this list in the same commit as each step.

- [x] **0** Preserve Phase 5–6 work. Done 2026-12-17, committed as it was: fresh native build, `ctest` 1/1, full suite with Chromium 1186 passed, without the native module 579 passed and 607 skipped. The commit that ticks this line is the revision later steps compare with.
- [x] **A1** Water. Done 2026-12-17. Offline journey gate in `.trail-planner/least-effort/benchmarks/a1-20261217/` against the saved J1 routes: every replay and every water check passed, nine of the ten cases kept their routes exactly, and 30 km changed as the rule requires (554.3 → 565.8 min). Its old walk crossed Woden Creek (191) and Koch Creek (300) over open ground; the new one crosses both on forest roads (Woden 278, Koch 273) with assumed bridges, and its road crossing of Burton Creek (499) is now flagged. Remote wilderness and remote drive-walk cannot change before A4: none of their water layers is cached. Checks: `ctest` 1/1, full suite with Chromium 1230 passed, without the native module 597 passed and 633 skipped.
- [x] **A2** Exact endpoints. Done 2026-12-17 (decisions 9–13). Offline journey gate in `.trail-planner/least-effort/benchmarks/a2-20261217/` (`first/` holds a run before the review fixes) against A1's: every replay (max relative error 2.0e-15) and every water check passed, walk-only and conservative cost no less than primary, warm equals first, and all ten cases kept their statuses. Every change lies at a route's ends. Walks now start and end at the requested points instead of their cells' centres (5 km +0.135, 15 km +0.119, 30 km +0.046 min, middle network legs identical; 5 km joins the rail trail about 30 m earlier). Hillside is 1.01 min cheaper (2083.6 m instead of 2087.0 m): the neighbour joins let the walk leave without passing the origin cell's centre on 60–100% ground. Remote wilderness's destination lies 0.49 m from a centre it cannot be reached from (−53%); without decision 13 it was infeasible, now 372.85 min (−0.55). Driving cases keep their drives; the walk to the car is 0–3 mm where the origin is on the road, and the final walks end at the true destinations (Slocan Park −0.126, remote drive-walk −0.065, dense +0.221). Slocan drive-walk parks 10 m further west, directly below the destination (+0.009); Slocan drive is unchanged. `j1_pins.json`: every walk and every pre-A2 journey with centre endpoints unchanged; the driving pins rose by the 5 m walk to the car plus the 10 m ramp the fixtures now start on. Checks: `ctest` 1/1, full suite with Chromium 1315 passed, without the native module 626 passed and 689 skipped.
- [x] **A3** Evidence and exclusions. Done 2026-12-17 (decisions 14–16). Journey parking carries `evidence` (`documented`, `roadside_confirmed_road`, `roadside_uncertain_road`; policy unchanged). `[area] exclusions` (WGS84 rings) bar the cells whose centre they hold, cut paths and roads at their outlines and drop the part inside; an endpoint inside one walks straight to the outline's nearest point, and no other walk enters one. The replay judges all of this with its own shapely code (1e-6 m outline tolerance on both sides). Two choices of mine, not yours: an origin that cannot walk out (blocked, on a bridge, or the nearest outline point outside the grid) is refused with an error; a journey left without any way out is answered infeasible. OSM roads without a DRA match, over the ten gate cases' road areas (union, inside BC, DRA tile gaps left out): of 9,941 km of drivable OSM ways, 746 km (7.5%) have no DRA line within `osm_match_m` (15 m) and 1,127 km (11.3%) no drivable one; mostly tracks (498 km), service (128) and unclassified (90); major roads about 8 km, likely alignment offsets. Nothing was added. Every existing `j1_pins.json` entry is unchanged; 11 exclusion and parking journey fixtures (33 pins) added. No journey gate (the gate cases have no exclusions; A4 runs it). Checks: `ctest` 1/1, full suite with Chromium 1411 passed, without the native module 639 passed and 772 skipped.
- [x] **A4** Gate. Done 2026-12-18. Fetched lakes, rivers and streams for remote wilderness, remote drive-walk and dense logging roads at the 5, 10 and 20 km buffers their growth can use; every request succeeded (5 km: 29/23/17 lakes, 32/31/11 rivers, 1,223/1,211/760 streams). J0 parity for J1–J3 (`test_j1`, `test_j2`, `test_journey`, `test_engine`, `test_water`, `test_vehicle`): 825 passed. Offline journey gate in `.trail-planner/least-effort/benchmarks/a4-20261218/` (dense case with its own config) against A2's: every replay (max relative error 2.0e-15) and every water check passed, walk-only and conservative cost no less than primary, warm equals first. Eight cases keep their routes exactly. Changed: **remote wilderness** 372.85 → 432.85 min (all three journeys, one walk): its A2 walk forded the Slocan River (magnitude 4361, inside a river polygon whose largest stream is 6202) on open ground; it now crosses on the mapped bridge of DRA lines 508944–508946, 22.1 km instead of 18.0 km; still `incomplete_coverage` (missing elevation nearby), no longer for unknown cells. **Remote drive-walk walk-only** 472.23 → 478.84 min: its A2 walk forded the Slocan River (4401) between OSM way 41770760 and DRA 361808; it now stays on the road from DRA 2514891, crossing the Little Slocan (1591) and Slocan (6006) rivers on mapped bridges, 17.0 km instead of 16.2 km. Its primary and conservative journeys keep their drives and walks (the drive polylines gain 4 and 2 vertices where roads are now cut at river outlines, decision 12; same effort); all three are now `optimal` (were `incomplete_coverage` for unknown cells). Dense logging roads keeps its routes; walk-only is now `optimal`, primary and conservative stay `incomplete_coverage` because its DRA vehicle tiles are not cached (as in A2). With 30 km (A1) the three walks the plan named have all changed. 30 km's growth still stops at 5 km: its 10 km water layers were not fetched (not one of the three cases). No code changed. Checks: `ctest` 1/1, full suite with Chromium 1411 passed, without the native module 639 passed and 772 skipped.
- [x] **B1** Live routes. Done 2026-12-18. J1's reverse search reports, at most every `progress_interval_s` (0.25 s), each journey's best so far: the least access + walk over its seeds with a label (settled or not; a label's moves reach the goal at exactly that cost) and a lower bound, min(settled best, last value settled + least access of an unsettled seed); a proven journey is reported once. The same call can cancel (limit `cancelled`). At any limit in the search each unproven journey keeps that candidate: status `limit`, never `optimal`, its legs, `stats.lower_bound_min` and a warning; a journey whose drive stopped early keeps the walk over the stops reached, without a bound. J2/J3 only cancel; single walks are unchanged. `engine.journey(progress=, cancelled=)` delivers Results; `geodata.journey(live=, cancelled=)` tags them with the round, buffer, road margin and grid, and a cancelled grown round keeps the round before. Exports carry `lower_bound_min`; the journey benchmark replays a limit's candidate (`candidate_effort_min`) but judges ordering and warm equality on proven journeys only (review fix). Tests: every expansion limit from 1 to the full search on six fixtures (candidates replay, only improve and stay above the optimum; bounds only rise and stay below it; none before the first), a drive limit, progress (watching changes nothing), cancel and a failing callback, growth rounds and cancel during growth, and a C++ test. Checks: `ctest` 1/1, full suite with Chromium 1423 passed (before the review fixes), least-effort suite after them 1142 passed, without the native module 639 passed and 785 skipped. Not cancellable yet: the drives and the Python coverage checks (a cancel stops the walking search at its first check).
- [x] **B2** Result fields. Done 2026-12-18. Every walk leg gives its heights, profile (3D metres, elevation, effort from the leg's start), ascent, descent, effort components (level, grade, surface, cross slope; they add up to its effort) and walking time; journeys total them with walking metres by surface (terrain or a mapped class). Walking time comes from a separate `[time]` model (Tobler's hiking function with off-network and surface speed factors; a hypothesis until D4), or "unavailable" with `enabled = false`. Named profiles: `[effort] profile` easy/average/fit (pace, grade limits, off-network factor, Tobler's top speed) and `[drive] vehicle` car/high_clearance/four_by_four (rough and poor road speeds); both empty by default. **Assumption to confirm:** a named profile overrides the values given for the keys it sets. Straight walks at the ends now keep a vertex at each cell boundary (same line), so their heights are exact. GeoJSON walk features carry the new fields and GPX points `<ele>`. Tests: each walk leg's split, ascent and length equal `validation.replay_walk`'s (8- and 16-direction grids; review fix: a 16-direction 2:1 move is described in the native four pieces), every journey fixture's legs and totals, Tobler by hand, settings, and JSON/GeoJSON/GPX parsed back for leg order, coordinates, elevations, parking and endpoints on six fixtures. Checks: full suite with the native module and Chromium 1475 passed; without it 641 passed and 834 skipped (no C++ change).
- [x] **B3** Extra answers. Done 2026-12-19. J1's search now reports where it stopped (the last value settled, and whether its heap ran empty), so its distances say which are final. **Ranked parking:** each driving journey lists its five cheapest stops by total effort (walk to the car, drive, parking, walk); the stops' nodes join `probe_states`. It is `partial` when a stop the search did not settle could still rank (with that bound) and always after a drive limit. **Shorter drive:** the journey again on the same `KeptSearch` with `[drive] shorter_drive_weight` (0.25) effort minutes added per driving minute; a uniform scale of the surface fractions would keep each stop's road route and still trade driving against walking, but the added term also prefers faster roads. It is reported at its true effort with minutes saved (all of them when it walks), extra effort, shared driven km and whether it parks at the same place; on `competing` it takes road B (4.92 min) instead of A (7.2 min). `geodata.journey` runs it once after growth on the reported round's kept search, with its own time limit and outside the rounds' times; the strategy benchmark turns it off. **Accessibility:** on request, the effort to the destination on foot from every settled cell, the rest unsettled (at least the last value settled) or unreachable (closed cells, and everything once the heap ran empty). The A* strategies give neither ranking nor field. Exports and the journey gate carry them; the gate replays the alternative. Tests: ranking and field against J0's full reverse search on nine and six fixtures, every 40th expansion limit, a drive limit, a kept second query, the alternative against a fresh weighted search and its replay, a walking alternative, a search stopped before any label, and a C++ check that settled distances equal a full search's. Review fixes: a crash before any label, `complete` after a drive limit, weighted figures left on the alternative, and the alternative's time inside the growth budget. Checks: `ctest` 1/1; full suite with the native module and Chromium 1503 passed; without it 641 passed and 862 skipped; after two review suggestions (free the earlier round's kept search before a grown round searches; the gate's warm latency without the alternative) `test_geodata.py` and `test_benchmark.py` 60 passed.
- [x] **C1** Backend. Done 2026-12-19. The app runs jobs of kind `least_effort` (`POST /api/jobs` with the app's settings, overrides of `least_effort.ini` by section and options) through `run_job`, status, cancel and export as before; `least_effort.service` runs `geodata.journey` with live routes in WGS84 (each journey's best so far, its round) and returns the result with its GeoJSON, the accessibility field as a PNG overlay, `calibrated: false` and `kept_reused`; `journey.geojson` and `journey.gpx` are written beside it for export. Without the native module (`importlib.util.find_spec`, nothing imported) `/api/settings` reports the mode unavailable with the reason and its jobs are refused (409); everything else works. These jobs run in one persistent worker process that keeps the last round's KeptSearch, keyed by the grid and network caches, the destination, strategy and effort settings (not [drive], [time], [search]); a job that changes only the origin starts from it, and the old search is freed before a different one is searched. **This helps only on a fixed area (a drawn area or bounds):** with an automatic or numeric buffer, moving the origin moves the grid, and after growth only the last round is kept. The kept-search context no longer includes the vehicle network's info or the network info's cache hit and timings (a review confirmed the kept labels do not depend on them; documented parking that changes the walking network still refuses reuse). The busy check counts a job active by its status, since the worker outlives its jobs; the worker exits when the server's process is gone. Part B review fix: the shorter-drive alternative no longer reports the weighted search's lower bound (`lower_bound_min` None; a limit's warning gives no number) and says when the primary was not proven. Tests: `test_service.py` (describe, payload, JSON safety, a job's live routes, files and overlay, origin-only reuse equal to a fresh job, the app's worker over three jobs with exports, cancel before the first search, the mode hidden without the engine), the alternative under every 7th expansion limit, and a kept search across vehicle and cache info. Checks: full suite with the native module and Chromium 1513 passed; without it 645 passed and 868 skipped.
- Part B gate (2026-12-19, at C1's commit 6817cad, offline, the ten cases against A4's, dense case with its own config): `.trail-planner/least-effort/benchmarks/b-20261219/`. Every replay (max relative error 2.0e-15) and water check passed, walk-only and conservative cost no less than primary, warm equals first, and every journey of every case has A4's status and effort exactly. The shorter-drive alternative replays to its effort on the five driving cases and finds the primary's own drive on each (0 minutes saved): with `shorter_drive_weight = 0.25` no real case changes its drive. **Latency rose:** warm journeys took 5–18% longer than A4's on nine cases and 52% longer on Slocan Park (109.9 s, was 72.4 s; the alternative another 11.1 s, reported apart). Every primary now runs through a KeptSearch for the alternative (the field path, settle bits, arrays held until the alternative is done); the run also shared the machine with browser tests. Open for E1/E2: keep the search only when the primary drives, or measure the field path's cost alone.
- [x] **C2** Frontend · [x] **C3** Compare · [x] **C4** Gate. Done 2026-12-19, in one commit: the three share `least_effort.js` and the browser tests, and were built and checked together. **C2:** a mode switch above the planner (trail alignment stays the default; the choice is kept across reloads; hidden when the server has no engine) shows each mode's own controls. Journey mode: hiking profile, vehicle, driving, search limit, accessibility shading, and exclusions made from the drawn area. Results: live routes per journey while searching (dashed, with each journey's effort and bound), a card per journey (best, walk only, conservative, shorter drive) with its status (proven, coverage incomplete, best found before a limit with "optimum ≥"), walking distance and time, climb, driving, parking and its evidence, assumed bridges; ranked parking (partial marked); the accessibility shading with legend and toggle; a walking profile (elevation and effort so far); an "Uncalibrated effort model" label and notice; warnings; exports. **C3:** Compare scores the journeys, the last trail alignment and uploaded GPX tracks on the journey's own grid with one evaluator: every walked line by `validation.replay_line`, the trail route (and its drive, from its road records) by `benchmark.rescore_journey`, a journey's drives and parking as the engine rated them. The table gives effort minutes, metres walked and climbed and what the evaluator found wrong (over a limit, on closed cells, off the grid, GPX faster than 12 km/h, the open D4 assumption); the trail engine's own cost stays in its own column in equivalent metres. A walk on a mapped road scores as terrain there, so it can differ from the engine's effort; a journey that walks terrain only scores exactly as the engine costs it (tested). **C4:** browser tests for both modes: a trail search, the switch, cancel, an exclusion the walk goes round, overlay and legend, exports replayed with `replay_line` to the journey's effort, Compare with the trail route and a GPX, a real limit (found by bisection on `max_expansions`), exports belonging to their own job in each mode, a restored trail result switching to trail mode, and, without the native module, the mode hidden and its jobs refused; the two existing browser tests are unchanged. Review fixes: GPX names reached a tooltip as HTML (tooltips are now text nodes); exports and Compare used whichever job ran last; a restored trail result showed under Journey; the trail route's drive was dropped and a drive-only route broke Compare; a GPX mixing times with and without a zone raised. Checks: `ctest` 1/1; full suite with the native module and Chromium 1520 passed; without it 646 passed and 874 skipped.
- Part C review (2026-12-19, C1–C4 together) found two bugs, fixed in the follow-up commit: a blank journey search limit sent `time_limit_s` 0, which the settings refuse (every such job failed with 422; blank now keeps the settings file's limit), and a `least_effort.ini` that does not parse raised configparser errors past `service.describe` (`/api/settings` 500, the whole app failed to load; now the mode is hidden with the reason, and a job gets 422). Compare marks an infeasible line's effort "≥" (it is scored on its feasible pieces only). Left as considerations: the idle worker keeps the last kept search in memory; the "reused" chip can show when only the road margin grew.
- [ ] **C** End to end (`trail-planner serve`, Slocan Park drive-walk by hand) is the user's to run: the browser tests run both modes on synthetic data only.
- [ ] **D1** Fine terrain: first part measured 2026-12-19, the rest waits for your decision. `benchmarks/least_effort/fine_terrain.py` judges each graph step of the primary's terrain legs (Part B gate routes) on the cached 1 m LidarBC tiles (points moved from WGS84 UTM into the tiles' NAD83(CSRS) UTM), against the effort model's grade limits. It counts three causes: **sampling** (the step's grade between its ends passes on the 10 m surface but half-cell pieces of that surface do not), **micro-relief** (on LiDAR the step breaks a limit over 2 m, as `aco_router`'s fine check measures, but not over a walking-scale window) and **steep** (it breaks one over the walking-scale window too). Metres of failing steps, by walking-scale window:

  | Case | Terrain walked (on LiDAR) | Sampling | Micro-relief, 5/10/20 m | Steep, 5/10/20 m |
  |---|---:|---:|---:|---:|
  | 15 km | 9,221 m (6,045 m) | 42 m (3 steps) | 219 / 277 / 310 m | 139 / 77 / 34 m |
  | Slocan Park | 3,638 m (3,635 m) | 14 m (1) | 44 / 173 / 207 m | 163 / 34 / 0 m |
  | Remote wilderness | 9,525 m (5,796 m) | 127 m (9) | 326 / 646 / 823 m | 603 / 278 / 101 m |

  Most of what fails a 2 m check is micro-relief: it passes once grade is measured over 10 m. Sampling on the 10 m surface is small. What is left as steep depends strongly on the window, so the window is the definition of "too steep to walk" and decides which walks are refused. **Your decision is needed before the per-step "passable on LiDAR" flag is built:** over what distance should grade be judged (5, 10 or 20 m; 10 m is my suggestion, about one 10 m cell and a few strides)? The 16-direction question and closing the quadtree follow the flag.
- [ ] **D2** Missing cases · [ ] **D3** Surfaces · [ ] **D4** Calibration
- [ ] **E1** Preparation · [ ] **E2** Final acceptance

Open question, needed before D4: the GPX speed above which a segment is not on foot. The user's note was cut off; 12 km/h is an assumption.

Facts a new session needs:

- Rebuild the native module after every C++ change and before testing (`.venv/bin/pip install ./src/least_effort_cpp`). The installed build matches step 0's sources.
- The full suite takes about 14 min with the native module and 6 min without it. The test count is in `AGENTS.md`.
- Full suite with Chromium: `PLAYWRIGHT_CHROMIUM_EXECUTABLE=$(ls -d ~/.cache/ms-playwright/chromium_headless_shell-1208/*/chrome-headless-shell) .venv/bin/python -m pytest`
- Without the native module, leaving it installed: `.venv/bin/python -c "import sys, pytest; sys.modules['least_effort_native'] = None; sys.exit(pytest.main(sys.argv[1:]))" tests`
- Water data: streams carry `STREAM_MAGNITUDE`; river polygons do not, so take the largest magnitude of the streams that run inside them. `aco_router.geodata.LAYERS` already defines the `streams` layer.
- Water rules live in `src/least_effort/water.py` (the builder) and, independently, `validation.replay_water`. The OSM vehicle index is version 2 (`vehicle-v2`, 19,252 bridges and 5,174 cliffs; rebuilt from the kept extract in 214 s).
- The native module accepts the edge flags `BRIDGE` 1, `TUNNEL` 2 and `ASSUMED_BRIDGE` 32 only (`network.hpp`, `kNetworkFlags`), so a new pedestrian flag needs a C++ change too.
- The December decisions on water crossings (unflagged edges stay walkable) are superseded by decisions 1 and 5–8 above. The parking decision stands.
- Assumed and documented bridges keep the terrain model's heights, so a crossing over a deep creek still pays for the dip.
- A car does not stop over water that stops a walker, so not on an assumed or documented bridge, only on dry ground at its ends (the Phase 3 rule against stops on bridges, applied to the bridges A1 found).
- When the streams are missing, a river polygon stays closed but the answer says so: `grid_info["rivers_unsized"]` makes the answer `incomplete_coverage`. Pass `grid_info` to `engine.walk` and `engine.journey`.
- Water is judged on the walking grid only. The part of a drive outside it is reported (`water_unchecked_m`, with a warning), not judged.
- Water layers are cached for every gate case's first round, and for remote wilderness, remote drive-walk and dense logging roads up to the 20 km buffer (A4). 30 km's 10 and 20 km buffers are not cached, so its growth stops at 5 km with a warning.
- Saved J1 routes to compare with: `.trail-planner/least-effort/benchmarks/strategies-20261215/4g/gate/` and `gate-dense/`.
