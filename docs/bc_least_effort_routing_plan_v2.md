# Least-effort routing in British Columbia

Implementation plan v2 · 13 December 2026

## Goal and decisions

Find the easiest outbound journey between arbitrary BC coordinates. A fit hiker can walk the whole way or drive a high-clearance 4×4 once, park, then walk any remaining distance. Walking can switch freely and repeatedly among roads, trails and cross-country terrain. Typical trips involve 5–30 km on foot. Show a useful first result in seconds and continue improving it until the search establishes an optimum or reaches a limit.

**Start with a directional raster.** Connect the vehicle and pedestrian networks to the terrain and establish correct access, traversability and effort rankings first. Use reverse Dijkstra as the baseline. Compare three search strategies against an independent reference on one graph, then compare the uniform raster with an adaptive quadtree. Keep the uniform raster as a production candidate if it meets the accuracy and performance targets.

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

## Journey model

1. Build a directed vehicle network from BC Digital Road Atlas and OpenStreetMap geometry. Preserve source IDs, junctions, bridges, directions, gates, access restrictions, surface and condition. Support rough resource roads. Separate confirmed access from plausible but uncertain access.
2. Build an independent pedestrian network along actual roads, trails, abandoned logging roads and skid tracks. Preserve switchbacks and crossings. Derive grades along each feature, accounting for bridge decks and noisy elevations. Avoid inferring a junction wherever two lines cross in plan view.
3. Connect pedestrian segments to traversable terrain at valid crossings with raster or quadtree cells. Split at junctions, explicit access points and endpoints. Check the connecting movement for obstacles and charge its actual effort. Prevent shortcuts from elevated bridges into the water or across barriers.
4. Allow a one-way transition from driving to walking at every eligible represented stop. Include documented parking and plausible roadside stops, subject to stopping restrictions. Preserve explicit stops even between grid intersections. Never transfer onto a disconnected road or resume driving after walking.
5. Insert arbitrary endpoints with validated local connections. Enable driving only when the origin has vehicle access. Include a drive to an eligible destination and the walk-only option. Return trips, shuttles and multiple vehicles are outside the initial model.

Run a second, conservative comparison excluding uncertain vehicle access and parking. Flag the relevant segments and stops in the primary result. If no conservative option is found, report the search outcome. A mapped road alone cannot establish current access or parking suitability.

## Effort and feasibility

Use [Minetti et al.](https://pubmed.ncbi.nlm.nih.gov/12183501/) as a starting point for directional walking energy. Sum segment length times metabolic cost at the travel grade times calibrated surface, roughness and cross-slope factors. Normalize against level walking at a reference pace. Keep estimated elapsed time separate. Validate the model's grade range before extrapolating to steep off-trail terrain.

Charge climbing on every walking surface. Allow moderate downhill travel to be economical and steep descents to become expensive. Measure sidehill difficulty separately from along-route grade. Let the optimizer discover traverses and switchbacks by comparing their full costs. Avoid double counting vegetation and surface difficulty.

For each walking segment, divide its length in metres by the reference level pace in metres per minute. Multiply by the ratio of metabolic cost per metre at the travel grade to that on level ground, then apply the calibrated factors. Sum segment efforts and any explicit crossing costs. Record the reference pace, grade limits and factors in the run settings. Use a separate speed model for elapsed time and report unavailable estimates explicitly.

Treat these surface factors as calibration hypotheses.

| Surface | Factor | Surface | Factor |
|---|---:|---|---:|
| Good walking road | 1.00 | Maintained trail | 1.05 |
| Rough trail | 1.20 | Open abandoned road | 1.25 |
| Alpine meadow | 1.30 | Open forest | 1.50 |
| Logging debris | 2.00 | Dense understory | 2.50 |
| Difficult talus | 3.00 | Dense alder | 4.00 |

Start driving penalties at 10% of paved travel time and 20% of rough road time, interpolating for intermediate conditions. For the initial comparison, charge five equivalent minutes for parking at every driving finish, including a drive-only arrival at an eligible destination. Charge no parking cost for walking only. Calibrate against known choices and test on held-out trips.

Charge increasing effort for steep hiking, dense bush and uneven ground. Block known technical cliffs, prohibited access and unverified major water crossings. Distinguish missing data from confirmed obstacles. Report uncertainty where mapped conditions are unreliable.

## Joint search contract

Let `s` and `g` denote the origin and destination. For each accessible stop `p`, `D(s,p)` is the least feasible weighted driving cost, `P(p)` the parking penalty and `W(p,g)` the least remaining walking effort. Include the actual pedestrian connector in `W`. For a legal stop exactly at `g`, set `W(g,g) = 0`. A nearby road still requires a validated connection. All costs are nonnegative and measured in equivalent minutes of level walking. An unavailable option has infinite cost.

```text
best = min(W(s,g), min over eligible p of [D(s,p) + P(p) + W(p,g)])
```

This split is valid because each journey can park only once and future walking depends solely on the walking state. Preserve separate states for distinct legal movements, including grade-separated crossings. Keep the full graph free of construction heading history, sampled stop shortlists, corridor screening and staged refinement.

### Driving labels and limits

Compute costs and predecessor paths from the origin once per vehicle policy, driving preference and set of limits. Ordinary Dijkstra suffices for a single unconstrained cost. Enforce distance and time caps on actual kilometres and elapsed minutes. Under caps, keep multiple labels at the same vehicle state. Discard a label only when another is no more expensive and uses no more of every constrained resource, with equivalent legal continuations. Merge identical labels. Keep the cheapest feasible arrival per stop for the walking search.

### Joint search strategies to compare

Implement J1–J3 in one engine with shared graph access, edge evaluation, cost storage, priority queue and path reconstruction. Vary the seeds, traversal direction, heuristic and stopping rule. Keep J0 independent so a shared search bug is easier to detect.

In the independent Python reference, include consumed resources in the vehicle state when limits apply. Use small explicit fixtures with exact resource units. Give the origin a zero-cost walking option and each eligible parking transition its full penalty. End at the walking destination so a drive-only journey also pays for parking.

| ID | Search | How it chooses the transition |
|---|---|---|
| J0 | Unified Dijkstra | Search the small reference graph from s with separate driving and walking states and one-way transfers. Include the option to start on foot. |
| J1 | Reverse Dijkstra | Expand from g on reversed walking edges and evaluate each settled stop and the walking origin. Settled values support ranked stops, accessibility shading and repeated queries to g. |
| J2 | Forward multi-source A* | Seed one walking queue with s at zero and each reachable stop p at D(s,p) + P(p). Guide all entries toward g with a lower bound on remaining walking effort. |
| J3 | Reverse multi-goal A* | Search from g on reversed walking edges. Guide each expansion toward the cheapest plausible connection to s through any eligible stop or entirely on foot. |

In both reverse searches, moving from `v` to `u` charges the original effort from `u` to `v`. Store the next movement toward the destination. Combine each candidate with its full access cost and retain the best complete journey. The first road encountered can be expensive to reach by vehicle.

J2 shares one best-cost table and a set of predecessor links across all sources. When two approaches reach the same walking state, keep the cheaper arrival and its provenance. Retain distinct states wherever future feasibility or cost differs. Reconstruct the drive from the winning seed. A losing seed can disappear before expansion, so compute a requested walking baseline or additional parking options separately if unresolved.

### Guidance and stopping

Let `L(u,v)` be a lower bound on walking effort that covers every eligible surface, connector and downhill grade. Use `L(x,g)` for J2. For J3 use the cheapest possible connection from the origin to the current reverse state `x`.

```text
h(x) = min(L(s,x), min over eligible p of [D(s,p) + P(p) + L(p,x)])
```

The cheapest estimated connection can change at every expansion. Keep competing branches open. A nearby road across a cliff may lose to a distant road with access to a pass. Evaluate each actual transfer with its full cost and continue past the first road if another journey could win. Start with a simple distance bound scaled by a proven minimum effort per metre, falling back to zero if necessary. Compare spatial indexing and precomputed lower-bound fields against a direct minimum on small cases. A shortlist can overestimate the minimum and invalidate pruning.

Use the following rules for the primary journey. Continue separately for any unresolved comparison requested by the user.

- **J1.** With complete driving labels, the minimum unsettled walking cost bounds all remaining journeys. Tighten the bound for driving options by adding the smallest feasible driving plus parking cost. Keep the walking origin separate until settled or independently ruled out.
- **J2 and J3.** Use the smallest live queue priority (accumulated cost plus admissible guidance). Reopen improved states when guidance is inconsistent. Verify accelerated bounds against the direct calculation on small graphs.
- **All strategies.** Claim a graph optimum only when a feasible journey costs no more than every remaining lower bound. Account for unresolved driving labels, unloaded stops and exits into unloaded tiles. Expand any potentially competitive region or report incomplete coverage if it cannot be resolved. Claim infeasibility only after exhausting every permitted option with adequate coverage. Scope each claim to the represented graph, policy, stops and cost model.

### Repeated queries

Cache settled J1 values and next movements for a fixed destination, walking graph, coverage, exclusions and effort model. Reuse them for changed driving origins or preferences only while those walking inputs remain valid. Reconnect new endpoints explicitly. Resume from a saved frontier or recompute where needed. Keep unsettled cells distinct from unreachable ones. A full accessibility map requires continuing beyond proof of the winning journey.

## Geographic data and preprocessing

| Input | Use |
|---|---|
| BC Digital Road Atlas, OpenStreetMap, BC recreation trails and user GPS tracks | Connected travel networks, access attributes, missing features and reference routes |
| [MRDEM terrain model](https://open.canada.ca/data/en/dataset/18752265-bda3-498c-a4ba-9dfe68cb98da) and LidarBC | Base elevation and finer terrain statistics |
| [BC Freshwater Atlas](https://nrs.objectstore.gov.bc.ca/itqlyp/FWA_Public/FWA_Delivery.html) | Water barriers, streams and crossing checks |
| [BC vegetation inventory](https://delivery.maps.gov.bc.ca/arcgis/rest/services/whse/bcgw_pub_whse_forest_vegetation/MapServer), satellite land cover, harvesting and fire history | Candidate predictors of understory, open ground, debris and deadfall. Validate before giving them substantial weight. |

Maintain province-wide road connectivity and prepare detailed regional tiles on demand. Derive representative elevations, local slopes, roughness, discontinuities and directional traversability from fine data. Preserve narrow passages, cliffs and water barriers when aggregating. Record source date, resolution, coverage and processing version. Report preparation and cache misses separately from fully warm runs.

## Terrain representation

Each approach must permit bushwhacking anywhere traversable. A route can leave a road, cross open forest, follow a bench, rejoin a trail and leave it again without prescribed waypoints.

### Uniform directional raster

Represent each traversable cell as one walking state. Compare 8 neighbours with 16 directions using additional longer steps. Evaluate all terrain crossed by each step, including corner contacts with barriers. Use implicit adjacency to avoid storing every edge. Choose one spacing per uniform test domain. Start at 10 m where supported or 30 m for coarser coverage. Record native spacing across mixed sources. Test finer grids in complex terrain.

Reverse Dijkstra gives an exact answer on this graph. Its limitations are directional bias, memory use and the potential loss of narrow passages. Test route simplification only when replay confirms feasibility and acceptable effort. Measure excessive zigzagging before considering any extra turn state.

Use fine LiDAR to describe larger cells without searching the entire region at LiDAR spacing. For a 10 m cell, test elevation variability, maximum local slope, roughness, cliff presence and passable entry and exit locations. Check which entries connect to which exits and in what directions. A mean slope can hide a barrier, while a single steep sample can obscure a usable passage. Compare against fine terrain on narrow passes and broken ground. Subdivide where one cell state would join disconnected areas.

### Adaptive quadtree

Subdivide using elevation variation, directional cost variation, roughness, barriers, vegetation and narrow feature geometry. Test 20, 10, 5 and 2.5 m cells in a halving hierarchy where supported. Use a separate 16, 8, 4 and 2 m hierarchy to test a 2 m minimum. Connect all resolutions in one search. Validate crossings between unequal cells and internal travel through large cells. Test a fine gully competing directly against a broad valley.

Compare both representations on identical journeys. Measure missed connections, false crossings, effort after independent replay, cells expanded and peak memory. Use the same search strategy to isolate the effects of resolution and topology.

### Independent terrain checks

Use [GRASS GIS r.walk](https://grass.osgeo.org/grass-stable/manuals/r.walk.html) with elevation and friction, alongside r.cost and r.path for comparison and path extraction. Calculate accumulated costs and movement directions. Check whether the chosen formulation models travel toward or away from the destination using an uphill/downhill fixture. Run forward from the origin if needed.

Compare feasible routes and effort rankings against known GPX journeys. Investigate differences in connectivity, directional costs and surface assumptions before attributing them to search error. Use GRASS only as a terrain benchmark. Compare like surfaces and check rasterized bridges and trails separately.

If grid direction bias materially affects effort or route geometry, first test longer steps, line-of-sight shortcuts and simplification. Replay every changed segment against barriers and directional effort. Keep the original graph path and its proof separate from any simplified geometry. Consider continuous methods only if significant bias persists.

## Interface and results

Accept origin and destination coordinates, vehicle and hiking profiles, effort preferences, access policy, geographic exclusions, hard driving limits and search runtime budget. Return ordered legs with geometry, parking, driving and walking times, distance by surface, ascent, effort components, uncertainty, coverage and proof status.

Show the lowest-effort journey, conservative access comparison and walking baseline when available. Offer a shorter-drive alternative using a separate run with increased driving-time weight, and identify shared routes. Report whether the alternative actually reduces driving time. Mark partial parking rankings and give each comparison its own completion status. Display effort and elevation profiles, accessibility shading, ranked parking options, access warnings and interactive exclusions. Support GPX comparison and GPX/GeoJSON export.

Stream feasible and improving routes. Distinguish proven graph optimum, incomplete search, insufficient coverage and exhausted search with no feasible route. A timeout alone cannot prove disconnection.

## Implementation workflow and acceptance

Develop phases 0–6 through the CLI. Keep fixtures offline and version their source inputs. Each phase adds regression cases for the next. Run the existing application tests alongside native integration tests before enabling the experimental UI.

### Phase 0 — Foundation and baseline

Set up the CMake build, pybind11 adapter, configuration and input/output contracts. Verify a small fixture round-trips through Python and C++ and the existing application still runs without the extension. Establish the proposed `python -m least_effort benchmark` command. Record existing engine results, inputs, settings, hardware, runtime and peak memory before algorithm development. Leave the UI unchanged through phase 6.

### Phase 1 — Walking on terrain

Implement eight-direction reverse Dijkstra on a uniform DEM with directional effort, barriers and route reconstruction. Start on flat ground, a uniform slope, a saddle, a narrow pass, a cliff, a single river crossing and a steep shortcut competing with a gentle detour. Verify costs and infeasibility independently, then replay real BC terrain cases before adding networks.

### Phase 2 — Walking on roads and trails

Connect explicit pedestrian networks to terrain. Verify walking along roads, abandoned logging roads and trails, cross-country shortcuts, repeated exits and re-entry, bridge decks and disconnected crossings. Require each transfer to replay as a feasible movement with its own effort.

### Phase 3 — First complete journey

Add directed driving, access policies, parking, hard time and distance limits and the walking-only comparison. Build J0 in Python with the same limits and transfer rules and extend J1 to combine driving costs with reverse walking. Check them on identical small graphs including a nearby road behind a cliff, an expensive first reachable stop, competing drives under a hard limit, a drive-only finish and a walking-only winner. Verify both access policies and a case where the cheaper drive to a junction exhausts the remaining travel budget.

### Phase 4 — Search comparison

Add J2 and J3 to the shared engine. Keep the uniform raster and all network inputs fixed. Require J1–J3 to agree with J0 on proven costs within floating-point tolerance or on infeasibility. Allow tied paths to differ. Replay each winning journey independently and test merging walking paths. Test J1 on dense roads and repeated destinations and J2/J3 in remote terrain. Compare all three across the same cases.

### Phase 5 — Terrain accuracy and calibration

Compare 8 and 16 directions, LiDAR summaries and adaptive subdivision. Check terrain results against GRASS and calibrate vegetation, surface, roughness and stream-crossing costs against known journeys. For every feasible reference path represented in the same graph, require the proven optimum to cost no more. Report held-out preference agreement separately. Repeat the J0 comparison on small adaptive graphs. Compare different graphs by independent replay and connection quality rather than requiring identical optima.

### Phase 6 — Performance

Profile the CPU baseline and test only accelerations that address measured bottlenecks. Record cold preparation, warm latency, time to first result and proof, peak memory, disk usage and any quality loss. Retain the simpler implementation where gains do not justify complexity.

#### Profiling priorities

Apply acceleration to either terrain representation. Measure each change against the same unaccelerated queries and check that exact variants preserve costs and connectivity.

- **Terrain.** Cache prepared tiles and settled walking fields first. If repeated terrain exploration dominates, test 1 km tiles with connected components, road and trail links, boundary crossings and reconstructable directional boundary-to-boundary costs. Start with exact overlays or admissible lower bounds. Selected portals can lose the best pass. Invalidate affected summaries when terrain, access or effort changes. Measure build time, disk use and query savings.
- **Roads.** Profile the C++ driving solver with and without hard limits. Evaluate [RoutingKit](https://github.com/RoutingKit/RoutingKit/blob/master/doc/CustomizableContractionHierarchy.md) only if driving accessibility is a measured bottleneck. Verify that any accelerator preserves all eligible stops and resource limits.
- **Hardware.** If terrain preparation dominates, test GPU processing of elevation derivatives, roughness, vegetation and directional movement costs. Include startup and transfer time. Keep CUDA optional and defer GPU search until CPU search is a demonstrated bottleneck.

#### Resource budget

The original planning baseline lists an i7-10700 with 8 cores and 16 logical processors, 23 GiB WSL memory, an RTX 2060 SUPER with 8 GiB VRAM and about 224 GiB free WSL disk space. Recheck available resources before timing runs. Target normal working sets below 16 GiB host memory and 6 GiB GPU memory.

A 30 × 30 km area has 9 million cells at 10 m and 900 million at 1 m. At 32 bytes per cell that is 288 MB versus 28.8 GB before queues, networks and extra layers. Track actual peak usage.

- Start with contiguous arrays and implicit terrain neighbours. Profile before testing SIMD, OpenMP, parallel tile preparation or concurrent access-policy queries.
- Use GDAL, GEOS and PROJ for geographic processing. Evaluate GeoPackage, tiled rasters and memory-mapped binary arrays for storage.

### Phase 7 — Application integration

After the comparison suite passes, add an experimental least-effort option beside trail alignment in the existing FastAPI and Leaflet application. Reuse area drawing and adapt live progress, settings and GPX/GeoJSON exports to ordered journey legs. Preserve the existing default. Later, overlay both routes and compare driving and walking distances, ascent, off-trail distance, estimated walking time, runtime and peak memory. Re-score both journeys with a common evaluator before comparing effort. The existing engine reports equivalent metres and the new engine reports equivalent minutes. Verify that disabling the experimental engine restores the original workflow and that exported routes replay with the correct leg order and transfer location.

## Permanent benchmarks and acceptance criteria

Keep the Slocan cases, 5, 15 and 30 km journeys and known GPX routes. Include a flat throughput case, dense logging roads, remote wilderness, mixed LiDAR coverage and dense vegetation. Reuse fixed inputs across revisions and separate geographic gaps, connectivity errors, scoring disagreements and search limits.

Include uphill/downhill reversal, switchbacks, steep sidehill travel, narrow passes, cliffs, vegetation detours, bridge-only river crossings, disconnected roads, uncertain parking, arbitrary endpoints, repeated trail exits and re-entry, tile boundaries and timeouts. Include routes that initially head away from the destination to reach easier terrain.

For each strategy record cells expanded, stops seeded and expanded, tiles loaded, peak memory, time to first feasible journey and time to proof. Record best feasible effort at 1, 5, 10 and 30 seconds, including cases with no result yet. Separate cold and warm queries and repeat with changed origins and driving preferences at a fixed destination. Include driving, seed preparation, heuristic construction and lookup in end-to-end timings. Record the time to a primary result separately from completion of comparisons and accessibility maps.

| Warm-query engineering target | Time |
|---|---:|
| Cached driving accessibility | Under 1 s |
| First feasible journey at 5 / 15 / 30 km walking distance | Under 2 / 5 / 10 s |
| Typical local graph optimum | Under 30 s |
| Repeated destination within settled cached coverage | Under 2 s |

These targets remain unverified. Select the production approach using measured feasibility, route quality, latency and resource use. Document unresolved trade-offs before replacing any existing functionality.
