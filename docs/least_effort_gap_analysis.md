# Least-effort routing gap analysis

17 December 2026 • [Plan v2](bc_least_effort_routing_plan_v2.md) • least-effort branch, 8751eb9 plus the local working tree

**Decision — keep the CLI experimental.** Retain reverse Dijkstra (J1) and eight directions as the comparison baseline. Delay Phase 7 until the graph represents the promised access rules, field validation has credible evidence, and the application can deliver an actual journey within the latency budget. Keep trail alignment as the default.

This review includes uncommitted changes and untracked Phase 5 and 6 code, tests, reports and benchmark tools. Checking out the named commit alone will omit them. References below use working-tree line numbers. Saved measurements describe the revisions and inputs used in those experiments. This review did not repeat long benchmarks or download data.

## Findings in priority order

### 1. Unverified major water crossings can produce an optimal walk without a warning

Plan lines 32–35 and 60. Terrain blocks mapped water. Pedestrian edges survive if their midpoint is inside the area and their nodes are usable. An unflagged edge crossing a water cell is counted during reconstruction and replay. That count does not disqualify the path. See src/least_effort/geodata.py:42–49, network.py:411–435, engine.py:134–155 and 188–189, validation.py:328–335 and 392.

Reproduced with the existing test helpers. Run from the repository root in WSL.

~~~bash
PYTHONPATH=tests/least_effort TRAIL_PLANNER_OFFLINE=1 .venv/bin/python - <<'PY'
from test_network import grid, line, build, np, BARRIER
from test_engine import defaults, Search, engine
mask = np.zeros((12, 12), np.uint8)
mask[:, 4:8] = BARRIER
g = grid(mask=mask)
for net in (None, build([line([[5, 55], [115, 55]])], g, 30)):
    r = engine.walk(g, defaults(), (6, 1), (6, 10), Search(), network=net, fixed_area=True)
    print(r.status, r.warnings, [(leg.on, leg.water_crossings) for leg in r.legs])
PY
~~~

Observed infeasible without the road, then optimal with an empty warning list and one network water crossing. This isolates the graph rule. It does not establish how often real roads lack bridge tags.

**Close when** crossing evidence distinguishes a verified structure, actual unverified water intersection, incidental raster contact and missing information. Block unverified major crossings before search and enforce the same rule independently in replay. Test the example, a verified bridge, a shoreline road and an unknown layer. Audit driving edges too. Preserve outside-area exclusions separately.

### 2. Nearby endpoints can substitute for requested coordinates

Plan lines 34–36 and 64. Defaults allow 50 m origin and 10 m destination snaps (least_effort.ini:28–31). vehicle.py:584–650 selects by proximity. engine.py:413–441 and 459–472 uses a mapped destination node or cell centre, a vehicle start on the road and a walking origin cell. Offsets are recorded. There is no costed, obstacle-checked movement covering each offset. A road across a channel can become a vehicle start. A destination beside a road can become a drive-only finish.

**Close when** exact points connect through feasible local movements, driving requires demonstrated access and only an eligible coincident destination gets zero remaining walk. Test opposite riverbanks, elevated roads, parallel roads, same-cell distinct endpoints and a legal drive-only stop. Replay from requested coordinates and check exported endpoints. Keep any user-selected coordinate correction explicit.

### 3. The conservative comparison inherits parking confidence from roads

Plan lines 35–38. vehicle.py:474–510 and 646–650 can assign PARKING_CONFIRMED from a road without UNCERTAIN. engine.py:469 filters on that assignment. The conservative policy can therefore use an undocumented roadside stop on a confirmed road. Documented parking already has its own attachment code.

**Close when** access and stopping evidence have separate provenance. Preserve plausible roadside stops in primary with a warning. Require affirmative parking evidence for conservative, including snapped destinations. Test the same road with no parking evidence, a permitted stop and a stopping prohibition.

**Combined reproduction for findings 2 and 3.** With the same imports as finding 1, the following fixed-area fixture has a full-width barrier between the origin and a paved local road. The road itself stays clear of the barrier.

~~~python
from least_effort import vehicle as v
mask = np.zeros((12, 100), np.uint8)
mask[5, :] = BARRIER
g = grid(cols=100, mask=mask)
a = line([[5, 45], [995, 45]])
ped = build([a], g, 30)
road = v.RoadLine(a.source_id, a.points, v.classify_dra_vehicle("road", "local", "paved"))
car, _ = v.build([road], (0, 0, 1000, 120), g, ped)
r = engine.journey(g, defaults(), ped, car, (15, 85), (985, 49), fixed_area=True)
print(len(car.parking), r.endpoints)
for t in (r, *r.comparisons.values()):
    print(t.status, t.parking, t.totals, t.warnings)
~~~

Observed zero documented parking vertices. Walk-only was infeasible. Primary and conservative each returned optimal with no warning, 970 m driven, confirmed parking and zero walking. The start moved 40 m across the barrier and the destination moved 4 m. The existing road classification table intentionally allows roadside stops on this road type (tests/least_effort/test_vehicle.py:24–49). The difference from v2 concerns the evidence for confirmation. Preserve eligibility when separating these concepts.

### 4. Graph proof leaves material terrain uncertainty

Plan lines 122–148 and 184. In the saved terrain matrix, 26 of 56 completed trials had positive failed distance on the common terrain-line check, including **8 of 26 marked optimal**. All six 15 km variants had failures. Graph replay and line replay evaluate different movements and surfaces. The common grid can interpolate coarser data and checks terrain portions only. These failures warrant investigation and do not prove real-world impassability.

The [Phase 5 diagnostics](least_effort_phase5.md) show that repairs on the 10 m surface failed to transfer to 2 m. Separate the effects of grade sampling, source resolution, smoothing and diagonal geometry. Validate selected segments against native fine observations and test any changed edge definition in search, independent replay and export. Keep the original graph result separately identifiable. Report unresolved distance and missing coverage per journey.

### 5. First-candidate timing overstates what a caller can receive

Plan lines 7, 150–156 and 217–226. src/least_effort_cpp/src/search.cpp:340–412 and 532 records time and cost improvements. engine.py:510–534 reconstructs only a proven walking result. A limit can leave an improvement trace without usable geometry. strategies.py:95–156 provides benchmark checkpoints. It cannot deliver a route to an interactive caller.

**Close when** a consumer can receive a replayable provisional journey, subsequent improvements and final proof or limit with comparison-specific status. Test a limit immediately after the first candidate, before any candidate, during driving and during area growth. Keep provisional geometry associated with its grid and coverage. Measure time to first delivered geometry, selected-grid proof, coverage decision and comparisons separately.

## Phase-by-phase assessment

| Plan lines | Evidence in this tree | Remaining acceptance work |
|---|---|---|
| 11–28, 162–164 · Foundation | Separate Python CLI, settings, contracts, lazy extension, C++20 core, CMake, bindings, Python replay and baseline records under baseline-20261213. | Preserve the uncommitted source set and record its exact revision for repeatable validation. Before UI enablement run existing application tests with and without the extension. |
| 166–168 · Terrain walking | Directional costs, grade limits, side slope, 8-neighbour search, missing-data handling, barrier corners and fixtures in test_engine.py and fixtures.py. | Resolve the continuous terrain discrepancies above. Grade alone cannot establish every technical cliff or prohibited area. |
| 170–172 · Pedestrian graph | network.py splits lines, handles grade-separated crossings and deck heights, smooths grades and builds connectors. test_network.py and test_engine.py exercise transfers and crossings. | Enforce the water policy. Extend source and access coverage. Check terrain bypasses of area prohibitions independently of blocked network links. |
| 174–176 · Joint journey | drive.cpp, engine.py, tests/least_effort/reference.py and test_journey.py cover nondominated capped driving, parking, walk-only and conservative comparisons, J0 and J1. | Resolve endpoints and parking confidence. Reference parity can accept a policy error shared by both graphs. |
| 178–180 · Strategy comparison | Shared J1–J3, independent J0, replay, repeated-query tests, guidance comparisons and fixed inputs. Phase 4g supports J1. | J3 timed out on Slocan Park and remote drive-walk. Preserve these as limits. Repeat affected comparisons after changing graph semantics. No need to switch algorithms to proceed. |
| 182–184 · Accuracy and calibration | Uniform 8/16, summary reductions, both quadtree hierarchies, small reference comparisons (test_terrain.py:66–119), GRASS direction checks, GPX screening and calibration harness. | Open. Resolve terrain failures, incomplete coverage, memory refusals and independent preference validation. Extend adaptive tests to joint transfers and hard limits where applicable. |
| 186–205 · Performance | [Phase 6](least_effort_phase6.md) profiles six cases and reuses walk inputs on offline uniform road-only growth. All 24 candidate runs matched their baseline checks. | Partial. Recheck repeat latency, larger cases, delivered routes, online-equivalent cache invalidation with fixtures and peak preparation memory. |
| 207–209 · Application | CLI JSON, GPX and GeoJSON in results.py. Separate benchmark viewer. Existing FastAPI/Leaflet remains unchanged as requested through Phase 6. | Deferred. Add opt-in mode, live results and settings, journey export replay, fallback and browser regression tests after comparison gates. Later overlay both engines and rescore using common units. |

## Cross-cutting gaps

- **Geography and provenance** — vehicle.py:6–13 explicitly uses DRA geometry with OSM attributes. OSM-only vehicle roads are absent. geodata.py:201–267 loads DRA and OSM walking features. Dedicated BC recreation trails and user tracks as routing inputs remain open. Regional growth and boundary checks can flag missing coverage. Province-wide connectivity has no demonstrated acceptance result. Add an OSM-only link, unmatched gate, across-tile detour and disconnected parallel-road fixtures. Report source dates, versions, native spacing and gaps consistently. Preserve cache invalidation on policy and source changes.
- **Effort** — least_effort.ini:1–12 and 35–46 implement reference pace, mapped factors, cross-slope, five-minute parking and driving fractions. Off-network terrain uses one factor. Streams are excluded from the water mask (geodata.py:4–7). Vegetation boundaries can guide subdivision. The separate calibration graph models roughness and stream costs. Native journeys lack validated spatial penalties for these variables. Fit vehicle preferences and parking separately. Keep walking duration distinct from equivalent minutes.
- **Reference journeys** — the local trip_modes.json contains 75 screened records and 55 unique foot candidates. Screening provides no reuse authorization, independent grouping, matched feasibility or measured preference agreement. Follow the manifest and geographic holdout protocol in Phase 5. Its 30-journey goal is a local study target. Plan v2 specifies no sample minimum. Report exclusions, group counts, ties and held-out agreement separately from same-graph optimality. Require each feasible represented reference to cost at least the optimum within tolerance.
- **Terrain representation** — adaptive.py retains fine steps and dense backing arrays. The experiment tests reduced connectivity and leaves much of the memory cost intact. The three Slocan windows showed 17–18% effort inflation (1–2% once a reduction defect was fixed, see [Phase 5](least_effort_phase5.md)). Uniform16 reduced worst flat bearing excess from 8.18% to 2.74%, with different sampling rules. Isolate sampling from bearing before promotion. If continuing adaptive work, measure internal entry-to-exit connectivity, narrow passages and exact transfers against full fine graphs. GRASS checks cover synthetic orientation and small terrain windows. Extend checks to matched real tracks and rasterized bridge/trail cases. Test line-of-sight or simplification only with independent segment replay.
- **Results and controls** — engine.py:555–566 and results.py:39–90 expose ordered legs, totals, parking and comparisons. Complete ascent, explicit walking-time availability, terrain surface breakdown, named profiles, exclusions, shorter-drive reweighting and shared-route detection. Add ranked stops with completeness, accessibility shading distinguishing unsettled from unreachable, elevation and effort plots, access warnings and GPX comparison. Validate exported leg order and parking against a parsed round trip.
- **Permanent cases** — benchmarks/least_effort/cases.json:191–195 and 266–282 leave flat throughput, mixed LiDAR, dense vegetation and GPX reference as todo. Ten cases are ready. Synthetic bearings and incidental mixed coverage on the 15 km route provide useful partial evidence. Pin source versions and expected coverage for each missing case. Keep data gaps, connectivity, scoring and limits separate.

## Performance scorecard

Source files under .trail-planner/least-effort/benchmarks/ include perf-20261217/reuse/*.json (warm_median, three subsequent trials), terrain-20261216/matrix.csv and strategies-20261215/4g/*-strategies.json (dense uses retry/). The case names are benchmarks. Verify actual walking distances when stratifying future targets.

| Warm case | First cost candidate | Selected graph proof | All comparisons | Coverage issue in Phase 6 |
|---|---:|---:|---:|---|
| 5 km | 1.345 s | 1.345 s | 1.37 s | None reported |
| 15 km | 4.42 s | 14.43 s | 14.50 s | Terrain-line failures in Phase 5 |
| 30 km | 3.93 s | 3.93 s | 4.12 s | Incomplete |
| Slocan drive-walk | 0.63 s | 1.00 s | 1.01 s | None reported |
| Hillside | 1.02 s | 11.10 s | 11.13 s | Incomplete |
| Remote drive-walk | 1.37 s | 23.98 s | 26.92 s | Incomplete |

- **First journey under 2/5/10 s** — all three internal candidate medians meet the numeric thresholds. Delivered geometry remains unverified. For 15 km the final accepted result took 14.50 s. Earlier Phase 4g times used different instrumentation.
- **Typical graph proof under 30 s** — met across this six-case sample. Three cases retained incomplete coverage. Phase 4g Slocan Park took 70.398 s end to end including preparation and comparisons. That total alone cannot establish proof latency.
- **Cached driving under 1 s** — mixed. Warm driving alone took 0.067 s on Slocan drive-walk and 1.479 s on remote across rounds. Include cached loading separately. The remote solver accounts for under 6% of total time.
- **Repeated destination under 2 s within settled coverage** — unverified. Phase 4g J1 changed-origin times excluding initial and preference trials were 3.86–4.27 s at Slocan Park and 1.55–3.75 s on dense roads. Only one of ten was under 2 s. The records do not isolate queries already inside settled coverage. Tag those queries and measure additional expansions. The preference trial changes parking by five minutes (strategies.py:198–224). Add changed driving weights and caps.
- **Resource budget** — 60 terrain trials yielded 26 optimal, 30 incomplete and four Slocan Park preparation refusals. Peak recorded RSS was 15,090 MiB. The four refusals establish a preparation constraint, no conclusion about existence of a path. Phase 6 reports 523–2,796 MiB RSS and 2.9–58.6 MiB derived storage per case, excluding raw data. Cold preparation still took about 20–244 s with local sources. GPU use is optional.
- **Selection** — Phase 4g recorded seven-case geometric means of 3.864 s J1 and 5.287 s elevation-guided J2 for journey computation. Both J3 configurations hit limits. Keep J1. Continue profiling preparation and repeated loading before adding overlays, RoutingKit or GPU kernels. Those are conditional experiments in the plan. No evidence makes them mandatory.
- **Measurement scope** — strategies.py:95–156 captures 1/5/10/30 s cost checkpoints, expansions, stops, timing and memory. Search and sampled lookup times overlap. geodata.py:562–566 excludes preparation from the search allowance. Expose that distinction to callers. Add accessibility completion timing when the map exists. Keep first-run, local rebuild, warm and live-fetch timing populations distinct.

## Recommended sequence and exit criteria

1. **Correct graph semantics.** Add failing fixtures for findings 1–3 before changing construction. Apply each rule in the builder, independent reference and replay. Version affected caches. Re-run native tests, J0 parity, comparison ordering, coverage and exports. Review changes to pinned results individually.
2. **Establish terrain and preference evidence.** Start with 15 km (165.88 m failed on uniform8 and 88.97 m on uniform16 in the common check) and Slocan Park (4.71 m on each uniform graph). Together they account for all eight optimal trials with failed distance. Resolve coverage in the standard inputs. The wider 30 km diagnostic succeeded with extra data and does not replace the original run. Complete the four missing benchmark categories and held-out analysis.
3. **Deliver provisional geometry and remeasure.** Exercise timeouts and new origins on a frozen source snapshot. Record actual delivery, coverage status, repeated-query settlement and memory. Preserve the simple baseline whenever alternatives fail correctness, quality or practical performance tests.
4. **Enable the experimental application only after comparison review.** Verify both extension states, the unchanged default, cancellation and limits, comparison-specific warnings, export replay and browser behavior. Keep effort units separate until both routes have been scored by a common evaluator.

## Verification during review

- TRAIL_PLANNER_OFFLINE=1 .venv/bin/python -m pytest tests/least_effort -q --disable-warnings — 904 passed, one warning (details suppressed), 514.81 s.
- ctest --test-dir src/least_effort_cpp/build --output-on-failure — 1/1 passed. Used the existing build and installed extension.
- Ran both synthetic reproductions above and checked saved terrain trial counts, six warm performance records and two repeated-origin series. The full legacy application suite, fresh native build, live acquisition and long benchmark reruns were outside this read-only implementation review.
