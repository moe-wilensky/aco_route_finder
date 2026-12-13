# Least-effort routing in British Columbia

Design proposal · 12 December 2026

## Goal and decisions

Find the easiest outbound journey between arbitrary BC coordinates. A fit hiker can walk the whole way or drive a high-clearance 4×4 once, park, then walk. Walking can switch freely and repeatedly among roads, trails and cross-country terrain. Typical trips involve 5–30 km on foot. Show a useful first result in seconds and continue improving it until the search establishes an optimum or reaches a limit.

Build an independent experimental engine alongside the existing application. Reuse geographic source data and benchmark locations. Leave the existing solver intact. Start without construction geometry, heading history, sampled trailhead shortlists, coarse corridor selection or staged route refinement. Measure three problems separately — missed connections, incorrect effort rankings and excessive runtime.

**Start with a directional raster.** Connect the vehicle and pedestrian networks to the terrain and establish correct access, traversability and effort rankings first. Use reverse Dijkstra as the baseline. Compare three search strategies on one graph, then compare the uniform raster with an adaptive quadtree. Keep the uniform raster as a production candidate if it meets the accuracy and performance targets.

## Journey model

1. Build a directed vehicle network from BC Digital Road Atlas and OpenStreetMap geometry. Preserve source IDs, junctions, bridges, directions, gates, access restrictions, surface and condition. Support rough resource roads. Separate confirmed access from plausible but uncertain access.
2. Build an independent pedestrian network along actual roads, trails, abandoned logging roads and skid tracks. Preserve switchbacks and crossings. Derive grades along each feature, accounting for bridge decks and noisy elevations. Avoid inferring a junction wherever two lines cross in plan view.
3. Connect pedestrian segments to traversable terrain at intersected cells or mesh boundaries. Split at junctions, explicit access points and endpoints. Check the connecting movement for obstacles and charge its actual effort. Prevent shortcuts from elevated bridges into the water or across barriers.
4. Allow a one-way transition from driving to walking at every eligible represented stop. Include documented parking and plausible roadside stops, subject to stopping restrictions. Preserve explicit stops even between grid intersections. Never transfer onto a disconnected road or resume driving after walking.
5. Insert arbitrary endpoints with validated local connections. Enable driving only when the origin has vehicle access. Include a drive to an eligible destination and the walk-only option. Return trips, shuttles and multiple vehicles are outside the initial model.

Run a second, conservative comparison excluding uncertain vehicle access and parking. Flag the relevant segments and stops in the primary result. If no conservative option is found, report the search outcome. A mapped road alone cannot establish current access or parking suitability.

## Joint optimization

Let D(s,p) be weighted driving time from origin s to stop p, P(p) the transfer cost and W(p,g) the least walking effort from p to destination g. Express all terms in equivalent minutes of level walking.

```text
best = min(W(s,g), min over eligible p of [D(s,p) + P(p) + W(p,g)])
```

- Compute one-to-many driving costs and predecessors once per access policy. Start with Dijkstra. Profile road routing separately from walking.
- Run Dijkstra from the destination on reversed pedestrian and terrain edges. When traversing the reversed edge from v to u, charge the original cost of walking u to v. Store the best next movement toward the goal. This preserves the difference between ascent and descent.
- At each settled eligible stop, combine walking effort with its reachable driving and transfer cost. Treat the walking origin as a candidate with zero driving and transfer cost. Publish each improved complete journey. Continue separately if a requested baseline or alternative remains unresolved.
- With nonnegative costs and complete driving labels, stop when the smallest unsettled walking cost cannot beat the best complete journey. Track unresolved tile boundaries too. Expand the domain wherever an exit might improve the result. If coverage or budget prevents proof, state the remaining limitation.
- Reconstruct the drive, transfer and walk using stored paths. Cache settled walking values for repeated origins with the same destination, terrain, policy and effort model. Distinguish unsettled areas on the accessibility map.

This decomposition works because the vehicle is parked once and future walking cost is independent of how the hiker arrived. Verify it against a single graph containing both travel modes and one-way transfers. Any optimality claim applies only to the represented graph, eligible stops, coverage and cost model.

### Joint search strategies to compare

Implement J1–J3 in one engine with shared graph access, edge evaluation, cost storage, priority queue and path reconstruction. Vary the seeds, traversal direction, heuristic and stopping rule. Keep J0 independent so a shared search bug is easier to detect.

Hold the terrain representation, directed edges, stop eligibility, coverage and effort model fixed. If a trip has hard driving time or distance limits, enforce them independently of weighted effort. A cheaper drive to a junction may use more of the available budget. Keep nondominated combinations of cost and constrained resources until the stops are reached. At each stop only the cheapest feasible drive is needed when the remaining journey is independent of the drive.

| ID | Search | How it chooses the transition |
|---|---|---|
| J0 | Unified Dijkstra | Search the small reference graph from s with separate driving and walking states and one-way transfers. Include the option to start on foot. |
| J1 | Reverse Dijkstra | Use the reverse walking calculation above. Settled values support ranked stops, accessibility shading and repeated queries to g. |
| J2 | Forward multi-source A* | Seed one walking queue with s at zero and each reachable stop p at D(s,p) + P(p). Guide all entries toward g with a lower bound on remaining walking effort. |
| J3 | Reverse multi-goal A* | Search from g on reversed walking edges. Guide each expansion toward the cheapest plausible connection to s through any eligible stop or entirely on foot. |

J2 shares one best-cost table and predecessor chain across all sources. When two approaches reach the same walking state, keep the cheaper arrival and its provenance. Retain distinct states wherever future feasibility or cost differs. Reconstruct the drive from the winning seed. A losing seed can disappear before expansion, so compute a requested walking baseline or additional parking options separately if unresolved.

For J3 let L(u,v) bound the effort of walking from u to v from below, including the cheapest permitted road or trail travel. At walking state x use

```text
h(x) = min(L(s,x), min over eligible p of [D(s,p) + P(p) + L(p,x)])
```

The cheapest estimated connection can change at every expansion. Keep competing branches open. A nearby road across a cliff may lose to a distant road with access to a pass. Evaluate each actual transfer with its full cost and continue past the first road if another journey could win. Start with a simple distance bound scaled by a proven minimum effort per metre. Compare spatial indexing and precomputed lower-bound fields against a direct minimum on small cases. A shortlist can overestimate the minimum and invalidate pruning.

### Stopping and performance

For J2 and J3, stop once the smallest live lower bound on a complete journey, including unresolved domain exits, cannot improve the best feasible journey. Reopen improved states if the heuristic is inconsistent. For J1, the smallest unsettled walking cost plus the cheapest feasible driving and transfer cost bounds remaining drive-and-walk options. Apply that extra term only to those options. Resolve or independently bound walking from s before claiming the overall optimum.

Test whether J1 benefits from dense nearby roads and repeated destinations, and whether A* reduces exploration in remote terrain. Include seed preparation, heuristic construction and lookup in timings.

## Terrain representation

Each approach must permit bushwhacking anywhere traversable. A route can leave a road, cross open forest, follow a bench, rejoin a trail and leave it again without prescribed waypoints.

### Uniform directional raster

Represent each traversable cell as one walking state. Compare 8 neighbours with 16 directions using additional longer steps. Evaluate all terrain crossed by each step, including corner contacts with barriers. Use implicit adjacency to avoid storing every edge. Begin at 10 m where supported and use native 30 m coverage elsewhere. Test finer grids in complex terrain.

Reverse Dijkstra gives an exact answer on this graph. Its limitations are directional bias, memory use and the potential loss of narrow passages. Test route simplification only when replay confirms feasibility and acceptable effort. Measure excessive zigzagging before considering any extra turn state.

Use fine LiDAR to describe larger cells without searching the entire region at LiDAR spacing. For a 10 m cell, test elevation variability, maximum local slope, roughness, cliff presence and passable entry and exit locations. Check which entries connect to which exits and in what directions. A mean slope can hide a barrier, while a single steep sample can obscure a usable passage. Compare against fine terrain on narrow passes and broken ground. Subdivide where one cell state would join disconnected areas.

### Adaptive quadtree

Subdivide using elevation variation, directional cost variation, roughness, barriers, vegetation and narrow feature geometry. Experiment with 2, 5, 10 and 20 m cells where source resolution supports them. Connect all resolutions in one search. Validate crossings between unequal cells and internal travel through large cells. Test a fine gully competing directly against a broad valley.

Compare both representations on identical journeys. Measure missed connections, false crossings, effort after independent replay, cells expanded and peak memory. Use the same search strategy to isolate the effects of resolution and topology.

### Independent terrain checks

Use [GRASS GIS r.walk](https://grass.osgeo.org/grass-stable/manuals/r.walk.html) with elevation and friction, alongside r.cost and r.path for comparison and path extraction. Calculate accumulated costs and movement directions. Check whether the chosen formulation models travel toward or away from the destination using an uphill/downhill fixture. Run forward from the origin if needed.

Use this as an independent terrain benchmark. Rasterized trails and bridges require special handling. An accessibility surface is also a useful output of the graph solver. A full surface requires continuing beyond the first proven journey.

Compare feasible routes and effort rankings against known GPX journeys. Investigate differences in connectivity, directional costs and surface assumptions before attributing them to search error. GRASS is a benchmark only.

If grid direction bias materially affects effort or route geometry, first test longer steps, line-of-sight shortcuts and simplification. Replay every changed segment against barriers and directional effort. Revisit anisotropic continuous propagation only if those checks still show a significant deficiency.

## Acceleration driven by profiling

Apply acceleration to either terrain representation. Measure each change against the same unaccelerated queries and check that exact variants preserve costs and connectivity.

- **Terrain.** Cache prepared tiles and settled walking fields first. If repeated terrain exploration dominates, test 1 km tiles with connected components, road and trail links, boundary crossings and reconstructable directional boundary-to-boundary costs. Start with exact overlays or admissible lower bounds. Selected portals can lose the best pass. Invalidate affected summaries when terrain, access or effort changes. Measure build time, disk use and query savings.
- **Roads.** Start with optimized C++ Dijkstra. Evaluate [RoutingKit](https://github.com/RoutingKit/RoutingKit/blob/master/doc/CustomizableContractionHierarchy.md) only if driving accessibility is a measured bottleneck. Verify that any accelerator preserves all eligible stops and resource limits. Defer PHAST, multilevel routing and ALT landmarks until profiling identifies a remaining need.
- **Hardware.** If terrain preparation dominates, test GPU processing of elevation derivatives, roughness, vegetation and directional movement costs. Defer GPU shortest paths and iterative fields until CPU search is a demonstrated bottleneck.

## Effort and feasibility

Use [Minetti et al.](https://pubmed.ncbi.nlm.nih.gov/12183501/) as a starting point for directional walking energy. Sum segment length times metabolic cost at the travel grade times calibrated surface, roughness and cross-slope factors. Normalize against level walking at a reference pace. Keep estimated elapsed time separate. Validate the model's grade range before extrapolating to steep off-trail terrain.

Charge climbing on every walking surface. Allow moderate downhill travel to be economical and steep descents to become expensive. Measure sidehill difficulty separately from along-route grade. Let the optimizer discover traverses and switchbacks by comparing their full costs. Avoid double counting vegetation and surface difficulty.

Initial hypotheses for calibration, not measured coefficients:

| Surface | Factor | Surface | Factor |
|---|---:|---|---:|
| Good walking road | 1.00 | Maintained trail | 1.05 |
| Rough trail | 1.20 | Open abandoned road | 1.25 |
| Alpine meadow | 1.30 | Open forest | 1.50 |
| Logging debris | 2.00 | Dense understory | 2.50 |
| Difficult talus | 3.00 | Dense alder | 4.00 |

Start driving penalties at 10% of paved travel time and 20% of rough road time, interpolating for intermediate conditions. Add five equivalent minutes for parking and transitioning to walking. Calibrate against known choices and test on held-out trips.

Charge increasing effort for steep hiking, dense bush and uneven ground. Block known technical cliffs, prohibited access and unverified major water crossings. Distinguish missing data from confirmed obstacles. Report uncertainty where mapped conditions are unreliable.

## Geographic data and preprocessing

| Input | Use |
|---|---|
| BC Digital Road Atlas, OpenStreetMap, BC recreation trails and user GPS tracks | Connected travel networks, access attributes, missing features and reference routes |
| [MRDEM terrain model](https://open.canada.ca/data/en/dataset/18752265-bda3-498c-a4ba-9dfe68cb98da) and LidarBC | Base elevation and finer terrain statistics |
| [BC Freshwater Atlas](https://nrs.objectstore.gov.bc.ca/itqlyp/FWA_Public/FWA_Delivery.html) | Water barriers, streams and crossing checks |
| [BC vegetation inventory](https://delivery.maps.gov.bc.ca/arcgis/rest/services/whse/bcgw_pub_whse_forest_vegetation/MapServer), satellite land cover, harvesting and fire history | Candidate predictors of understory, open ground, debris and deadfall. Validate before giving them substantial weight. |

Maintain province-wide road connectivity and prepare detailed regional tiles on demand. Derive representative elevations, local slopes, roughness, discontinuities and directional traversability from fine data. Preserve narrow passages, cliffs and water barriers when aggregating. Record source date, resolution, coverage and processing version. Keep preprocessing out of warm queries.

## Architecture and repository layout

Build the new engine in this repository alongside `src/aco_router/`. Keep the existing installation, `trail-planner` command, settings and application usable without compiling the experimental engine. Develop through a separate CLI first. The two engines can coexist long term because constructed trail alignment and least-effort travel have different objectives.

| Proposed location | Responsibility |
|---|---|
| `src/least_effort/` | Python package with `__main__.py` for CLI commands, `settings.py` for independent configuration, `geodata.py` for input adapters, `engine.py` for native calls, `results.py` for output and `validation.py` for independent replay |
| `src/least_effort_cpp/` | Standalone C++20 library built with CMake, organized into terrain, networks, effort, search and routing modules. Keep pybind11 in `bindings.cpp` at the library boundary. |
| `tests/least_effort/` | Offline fixtures, independent Python J0 reference solver, native integration and regression tests |
| `benchmarks/least_effort/` | Python benchmark runner, permanent journey cases and comparisons with the existing engine |
| `data/` and existing download caches | Shared geographic sources |
| `.trail-planner/least-effort/` | Versioned derived terrain, network and search caches isolated from existing planner outputs |

Python handles acquisition, configuration, geographic preparation, benchmarking, validation and the eventual FastAPI integration. C++ owns the graphs, edge costs, searches, reconstruction and performance-critical preprocessing. Pass projected terrain arrays, cell geometry, masks, directed networks, legal transfers, endpoints and explicit effort parameters across the boundary. Specify units, coordinate reference system, missing-data conventions and source IDs. Return ordered legs, costs, progress and proof status through the same result model used by the CLI and web adapter.

Keep the C++ core independent of Python, web frameworks, application settings and cache paths so it can later be extracted or tested alone. Reuse compatible LiDAR, MRDEM, CDED, BC layer and OpenStreetMap acquisition, coverage masks, coordinate transforms and indexes through adapters. Check road classifications, access policies and connectivity before reuse. Key derived products by source version, resolution, processing version and relevant policy or cost inputs.

Implement the new effort model and joint solver independently of the existing construction lattice, steep-run history, corridor screening, staged refinement and per-stop searches. Use the current validator as a reference for test cases. The new Python evaluator must recompute feasibility and effort independently of the native routines.

## Hardware and implementation

Observed workstation resources at planning time include an i7-10700 with 8 cores and 16 logical processors, 23 GiB WSL memory, an RTX 2060 SUPER with 8 GiB VRAM and about 224 GiB free WSL disk space. Target normal working sets below 16 GiB host memory and 6 GiB GPU memory.

A 30 × 30 km area has 9 million cells at 10 m and 900 million at 1 m. At 32 bytes per cell that is 288 MB versus 28.8 GB before queues, networks and extra layers. Track actual peak usage.

- Start with contiguous arrays and implicit terrain neighbours. Profile before testing SIMD, OpenMP, parallel tile preparation or concurrent access-policy queries.
- Use GDAL, GEOS and PROJ for geographic processing. Evaluate GeoPackage, tiled rasters and memory-mapped binary arrays for storage.
- Keep CUDA optional. Measure preprocessing gains against the optimized CPU implementation, including data transfers and startup.

## Interface and results

Accept origin and destination coordinates, vehicle and hiking profiles, effort preferences, access policy, geographic exclusions and time budget. Return ordered legs with geometry, parking, driving and walking times, distance by surface, ascent, effort components, uncertainty, coverage and proof status.

Show the lowest-effort journey, conservative access comparison and walking baseline when available. Offer a shorter-drive alternative using a driving-time preference, and identify shared routes. Display effort and elevation profiles, accessibility shading, ranked parking options, access warnings and interactive exclusions. Support GPX comparison and GPX/GeoJSON export.

Stream feasible and improving routes. Distinguish proven graph optimum, incomplete search, insufficient coverage and exhausted search with no feasible route. A timeout alone cannot prove disconnection.

## Implementation sequence and acceptance

### Phase 0 — Foundation and baseline

Set up the CMake build, pybind11 adapter, configuration and input/output contracts. Verify a small fixture round-trips through Python and C++ and the existing application still runs without the extension. Establish the proposed `python -m least_effort benchmark` command. Record existing engine results, inputs, settings, hardware, runtime and peak memory before algorithm development. Leave the UI unchanged through phase 6.

### Phase 1 — Walking on terrain

Implement eight-direction reverse Dijkstra on a uniform DEM with directional effort, barriers and route reconstruction. Start on flat ground, a uniform slope, a saddle, a narrow pass, a cliff, a single river crossing and a steep shortcut competing with a gentle detour. Verify costs and infeasibility independently, then replay real BC terrain cases before adding networks.

### Phase 2 — Walking on roads and trails

Connect explicit pedestrian networks to terrain. Verify walking along roads, abandoned logging roads and trails, cross-country shortcuts, repeated exits and re-entry, bridge decks and disconnected crossings. Require each transfer to replay as a feasible movement with its own effort.

### Phase 3 — First complete journey

Add directed driving, access policies, parking, hard time and distance limits and the walking-only comparison. Build J0 in Python and extend J1 to combine driving costs with reverse walking. Check them on identical small graphs including a nearby road behind a cliff, an expensive first reachable stop, competing drives under a hard limit, a drive-only finish and a walking-only winner.

### Phase 4 — Search comparison

Add J2 and J3 to the shared engine. Keep the uniform raster and all network inputs fixed. Require J1–J3 to agree with J0 on proven costs within floating-point tolerance or on infeasibility. Allow tied paths to differ. Replay each winning journey independently and test merging walking paths. Compare performance on larger cases using the measurements below.

### Phase 5 — Terrain accuracy and calibration

Compare 8 and 16 directions, LiDAR summaries and adaptive subdivision. Check terrain results against GRASS and calibrate vegetation, surface, roughness and stream-crossing costs against known journeys. For every feasible reference path represented in the same graph, require the proven optimum to cost no more. Report held-out preference agreement separately.

### Phase 6 — Performance

Profile the CPU baseline and test only accelerations that address measured bottlenecks. Record cold preparation, warm latency, time to first result and proof, peak memory, disk usage and any quality loss. Retain the simpler implementation where gains do not justify complexity.

### Phase 7 — Application integration

After the comparison suite passes, add an experimental least-effort option beside trail alignment in the existing FastAPI and Leaflet application. Reuse area drawing and adapt live progress, settings and GPX/GeoJSON exports to ordered journey legs. Preserve the existing default. Later, overlay both routes and compare driving and walking distances, ascent, off-trail distance, estimated walking time, runtime and peak memory. Re-score both journeys with a common evaluator before comparing effort. The existing engine reports equivalent metres and the new engine reports equivalent minutes.

## Permanent benchmarks and acceptance criteria

Keep the Slocan cases, 5, 15 and 30 km journeys and known GPX routes. Include a flat throughput case, dense logging roads, remote wilderness, mixed LiDAR coverage and dense vegetation. Reuse fixed inputs across revisions and separate geographic gaps, connectivity errors, scoring disagreements and search limits.

Include uphill/downhill reversal, switchbacks, steep sidehill travel, narrow passes, cliffs, vegetation detours, bridge-only river crossings, disconnected roads, uncertain parking, arbitrary endpoints, repeated trail exits and re-entry, tile boundaries and timeouts. Include routes that initially head away from the destination to reach easier terrain.

For each strategy record cells expanded, stops seeded and expanded, tiles loaded, peak memory, time to first feasible journey and time to proof. Record best feasible effort at 1, 5, 10 and 30 seconds, including cases with no result yet. Separate cold and warm queries and repeat with changed origins and driving preferences at a fixed destination.

| Warm-query engineering target | Time |
|---|---:|
| Cached driving accessibility | Under 1 s |
| First feasible journey at 5 / 15 / 30 km walking distance | Under 2 / 5 / 10 s |
| Typical local graph optimum | Under 30 s |
| Repeated destination within settled cached coverage | Under 2 s |

These targets remain unverified. Select the production approach using measured feasibility, route quality, latency and resource use. Document unresolved trade-offs before replacing any existing functionality.
