# Road and bush route finder

## Decision and scope

Add an opt-in **Use roads** mode. Assume one vehicle at the start, one continuous drive to a potential trailhead, then one continuous hike to the destination. Always compete against walking from the original start. Permit a drive to the destination if it is an eligible stopping point. Never resume driving after walking, teleport to a disconnected road, or assume a shuttle. Rank the outbound trip only. Walking preferences can also be enabled independently. Return trips and multiple vehicles remain separate features.

Keep the existing trail planner intact when disabled. Keep physical hiking constraints and construction settings for every walking surface. Apply the following surface policy during search and validation. This is an access-planning tool. A mapped road or suggested stopping point requires field confirmation of access, condition and parking.

## Pedestrian scoring and current implementation

Enable `prefer_road_walking` independently of `use_roads`. A hike can join and leave features repeatedly. Vehicle eligibility never determines pedestrian discounts. The first two columns below describe equivalent cost, not changes to measured terrain.

| Surface | Distance charged | Grade², ascent and descent charged | Selection |
|---|---:|---:|---|
| Eligible paved, loose and rough road | 50% | 0% | Default with preference |
| Mapped trail | 50% | 100% | Separate opt-in |
| Skid track | 95% | 100% | Separate opt-in |
| Seasonal or unknown road | 90% | 100% | Separate opt-ins |
| Overgrown road | 95% | 100% | Separate opt-in |
| Bush | 100% | 100% | Otherwise |

Compute distance and charged exposures on substeps no longer than 2 m, aligned within 30 degrees in either direction and within approximately 5 m of road or 3 m of trail or skid centreline. Stop discounts at the end of the mapped line. Retain physical grade, steep distance, recovery and all existing hard constraints. Side slope, curvature and crossings keep their normal costs. Exempt a seam step only across matching continuous ordinary-road IDs.

The vector index is shared by direct measurement, edge tables and relaxed and lattice fields. The independent export replay checks the raw chords, feature classification and chargeable exposures. For minimum enabled factor r, admissible distance guidance uses r times the larger of straight-line distance and absolute rise divided by the hard grade limit. Elevation penalties cannot be assumed unavoidable. Screening and sampled stop selection remain approximate. A single-piece alignment can also try a rounded centreline detour between nearby route vertices. Extra detours require independent validation and have no optimality claim.

The atlas renderer in the sibling FWA project uses the same MPAR layer and is a field-mapping reference. The local audit found 4,178 distinct IDs in 30 responses with no conflicting duplicate geometries or classifications. Five skid-class lines were present. The separate FTEN recreation layer includes retired and reserve records and is not treated as verified trail geometry. Current preference matching uses MPAR only.

### Offline checks

- `.venv/bin/python benchmarks/road_geometry.py` audits the cached feature inventory.
- `.venv/bin/python benchmarks/road_walking.py` compares grid A* with zero-heuristic searches on a winding 600 m example at six resolutions and measures the validated detour. In the development run both grid searches agreed at each spacing. At 30 m the detour recovered about 630 m of road following versus 300 m for the grid alone.
- `.venv/bin/python benchmarks/road_calibration.py --config config.ini --workers 1 --seconds 60` emits one JSON record per case and variant. `--sweep` adds one-factor sensitivity runs. Cold and warm are consecutive runs with the same local input cache. Check coverage before interpreting results. The two original Slocan origins are off-network at 15 m snap tolerance on cached 2,500 m buffer data. They exercise walking fallback. Neither establishes preference quality for mixed trips.
- For two deliberately on-road samples run `.venv/bin/python benchmarks/road_calibration.py --case slocan-drive,slocan-drive-walk --variants combined --seconds 30`. The runner uses the enclosing 5 km case’s cached layers and local DEMs in a temporary work directory. The start is on atlas line 2532095. One destination is on the network and the other is offset into the surrounding terrain. Both produced validated itineraries locally. The latter cost 306.23 equivalent metres in both runs. These are functional checks, not reviewed access recommendations.

The feature remains experimental. The sections below include release targets. A 48-trip regional review, two held-out networks, route-access verification and field calibration are outstanding. The current graph samples accessible stops using existing endpoints, closest approaches, trail endpoints, preferred stops and progressively closer spacing. It retains a cheapest drive per stop, then tries excluding up to 12 source lines to find additional approaches to competitive stops. This does not enumerate every distinct drive. The connector is fitted to the initial walking segments and the composite is replayed, so a feasible stop can be missed when the selected initial heading fails.

## 1. Establish what the atlas supports

The project already loads [BC Digital Road Atlas master partially attributed roads](https://catalogue.data.gov.bc.ca/dataset/bb060417-b6e6-4548-b837-f9060d94743e) through geodata.LAYERS["roads"] and load_layers. Reuse the paginated OpenMaps WFS and .trail-planner/layers cache. No second province-wide download. See also the [provincial editing standards](https://nrs.objectstore.gov.bc.ca/itqlyp/NGhub_img/documents/DRA_Editing_Standards_for_Contributors.pdf).

One local cached response contains 879 rough, 269 overgrown, 215 loose and 59 unknown resource-road features, plus driveways and even paved trails. Filter FEATURE_TYPE before scoring ROAD_CLASS and ROAD_SURFACE. Use DIGITAL_ROAD_ATLAS_LINE_ID for provenance, retain ROAD_NAME_FULL, acquisition date and raw values, and measure clipped geometry in metres. DATA_CAPTURE_DATE can be null. Surface is a proxy for difficulty. The inspected response lacks reliable direction, turn restrictions, closures, gates, public access and parking information.

The sibling project renders atlas geometry without supplying a vehicle-routing graph. Reuse only verified compatible logic. Inventory all cached combinations, nulls and geometry types. Check whether a richer accessible DRA product supplies junction IDs, directions, structures or restrictions. Record coverage and field semantics. Enforce known restrictions. If direction data remain unavailable, explicitly mark assumed two-way travel and unverified access in every affected result and export. Do not present these as verified driving directions.

**Initial eligibility policy**

- Allow mapped roads in reviewed classes such as highway, arterial, collector, local and resource. Exclude driveways, trails, skid tracks, non-road links, known closures, restricted access, overgrown and seasonal surfaces by default. Unknown class or surface requires explicit exploratory opt-in. Never infer that a trail is drivable from its surface.
- Provide a rough-road toggle and per-run blocked segment IDs for local knowledge. Exclusions are hard constraints and persist through profile escalation. Flag rough and uncertain kilometres separately. Allow an explicit user-confirmed stop, otherwise exclude highway through lanes, bridges and other known unsuitable stops. Label remaining stops as candidates.
- Distinguish a complete empty response from failed, stale or truncated data. Check pagination, deduplicate IDs, surface missing coverage, and support refresh. On failure return the walking result with a warning if feasible. Never conclude no road route exists from missing data.

## 2. Build a separate vector road graph

Implement roads.py using projected polylines, compact adjacency lists, a spatial index and heap-based Dijkstra. Preserve bends and parallel edges. Prefer source junction IDs, otherwise join coincident endpoints within a small surveyed tolerance. Audit endpoint gaps against real examples before widening it. Never connect lines solely because they cross, occupy the same DEM cell or nearly parallel one another. Split only at verified junctions and transfer points. Keep edge directions and use incoming-edge state if turn rules require it.

Project the start onto eligible nearby lines within a configurable tolerance (trial 15 m). Show the offset and require confirmation for ambiguous carriageways or intervening barriers. Treat this solely as location uncertainty. If the start is off-network, offer walking and explain how to set an on-road origin. Preserve the original start for walking. Do not silently add a walk before driving.

A drawn search polygon constrains both legs, including every road segment and connector. Clip without reconnecting disjoint pieces. For automatic bounds, give roads a separate, larger fetch extent so a valley detour can leave the narrow DEM window. Expand tiled coverage while an accessible boundary can still improve the incumbent or qualify as an alternative, subject to distance, download and runtime limits. Use nonnegative drive cost to the boundary as a conservative lower bound. Report clipped searches. Keep foot searches within their declared terrain coverage and flag promising stops beyond it. Avoid loading LiDAR over the driving extent.

Cache normalized graphs by source fingerprint, extent, CRS and topology version. Apply vehicle policy, exclusions and weights at query time. Preserve raw edge attributes for rescoring.

## 3. Score the whole trip

Use equivalent walking metres so the existing terrain cost remains directly comparable. For each validated itinerary minimize

    J = validated_foot_cost + transfer_cost_if_driven
        + sum(edge_length_m × surface_rate × class_factor)
        + long_drive_penalty

The foot cost already includes length, grade, climb, descent, side slope, curvature and stream crossings. Include the actual road-to-foot connector in that validation. Do not charge terrain penalties on the driven geometry. Show actual walking distance independently. Compare only within a hiking profile, escalating only after all viable options at the requested profile have been considered under the existing escalation rules.

**Trial values for calibration, not production defaults**

| Surface | Equivalent walking metres per driven km |
| --- | ---: |
| Paved | 60 |
| Loose | 120 |
| Rough | 300 |
| Unknown, exploratory only | 450 |

Start class factors at 1.0 for highway, arterial and collector, 1.1 for local and 1.25 for resource. Convert the table to rates per metre. Start with 100 equivalent metres per drive for the transition and 100 per additional kilometre beyond 20 km. Test zero surcharge and no class adjustment to detect double-counting of roughness. Keep rates positive and monotone by surface.

For example, an extra 5 km on paved highway must save 300 equivalent walking metres between two driving options below the threshold. The same distance on rough resource road must save 1,875 m. Saving 200 m of easy walking justifies neither. Against walking alone also charge the transition once.

First implement the additive model. A surcharge based on total kilometres makes a single cheapest label per junction insufficient. For that experiment retain nondominated (drive cost, distance) labels per directed state, including partial edges. Discard only when both values are no better. Benchmark label growth and prefer the additive model if held-out results are comparable. Report any approximation or budget cutoff.

## 4. Find good transfer points efficiently

1. Run the walking-only baseline and road reachability under a shared job budget. Reserve time for both. Generate candidates at reachable road ends, eligible junctions, closest approaches to the goal and regular intervals (trial 100 m). Include eligible exact goal projections. Compute partial-edge drive costs from each permitted direction.
2. Compute one backward relaxed walking field from the goal using screen.py on the shared coarse terrain. Rank stops by drive cost plus estimated walking cost. A relaxed field can misjudge steep terrain. Use it only for ordering. Prune only with a safe bound such as drive cost plus the minimum enabled walking rate times straight-line walking distance from the actual transfer, accounting for endpoint tolerance and the alternatives threshold.
3. Preserve geographically diverse approaches by sampling across road branches and valley sides. Include candidates with missing relaxed estimates. Start with 12 diverse stops, then widen in batches and resample promising intervals at 25 m and finally terrain spacing. Test these limits against exhaustive small cases. Mark incomplete whenever time, coverage, sampling or candidate limits may affect the answer.
4. Refactor planner.py to accept a prepared terrain context and variable foot start. Reuse DEM, layers and goal fields. Recompute start-dependent screening and corridors for each contender. Validate the exact transfer to the first lattice point, including grade, water, polygon, heading and steep state. Reject invalid joins or try adjacent cells. Handle a zero-length foot leg explicitly. Do not let a cheap road pixel bypass a cliff or river.
5. Run normal cascade, refinement, loop repair and independent fine checks on competitive foot legs. Re-rank by final cost, widening when an apparent winner fails or becomes expensive. Prefer fully validated solutions over coarse-only suggestions and label the latter separately. Never claim global optimality for a sampled mixed search. Keep the foot solver's own proof scope explicit.
6. Merge alternatives using both driven and walked geometry. Collapse nearby stops on the same road with effectively identical walks. Retain materially different access roads or foot corridors. Apply max_cost_increase_pct to final total cost. When alternatives is false still compare stops internally. Report the walk-only comparator separately even outside the percentage window.

Add a cancellable overall mixed-search deadline and bounded worker pool. Do not multiply the current 1,800-second per-corridor allowance by every sampled stop. Track time, memory, candidate counts, pruning reasons and the best untested bound. A timeout is inconclusive.

## 5. Calibrate before choosing defaults

Create benchmarks/road_cases.json and benchmarks/road_calibration.py. Freeze input snapshots, settings, profile, worker count and solver version. Use the existing 5 km and 15 km Slocan Valley cases as seeds after verifying origins. Add at least 48 real trips across eight or more independent road networks, including other BC regions, plus small synthetic fixtures. Cover 5–30 km hikes, short and long paved detours, parallel loose and rough routes, valley switchbacks, steep final approaches, disconnected spurs, river crossings, unknown and overgrown roads, road-only destinations, off-road starts and cases where walking should win.

**Separate search quality from preference quality.**

- On small networks enumerate all eligible transfer samples at fine spacing and solve the foot legs with generous budgets. Compare the production shortlist against this reference at identical resolution and weights. Record missed winners and percentage excess cost. Include a hand-built exact graph for partial edges, one-way links and distance surcharges.
- For real trips pool diverse feasible options from walking-only, minimum walking, conservative driving and varied rate runs. Keep alternative road paths to each stop. Recompute road paths for each weight set or use a verified Pareto set. Cache validated foot costs by stop, terrain, profile and solver settings. Rerun the full pipeline for finalists.
- Before fitting, have local reviewers compare blinded maps with actual walking distance, elevation gain, terrain difficulty, driving distance by surface and access flags. Record preferred, acceptable, unacceptable and ties, with reasons. Ask explicitly how much extra driving is reasonable to save 250 m, 1 km and 3 km of walking on easy and steep ground. Do not use the candidate objective as its own quality label.
- Reserve two entire networks for final testing before tuning. Use grouped cross-validation on the rest. Sweep surface rates at 0.5×, 1× and 2×, class factors including neutral, transfer costs of 0/100/250 m and surcharge thresholds of 10/20/40 km or disabled. Refine around stable winners. Keep hiking weights fixed. Optimize acceptable first choices per network, then pairwise agreement, worst-group performance and simplicity. Review outliers and sensitivity to ±20% changes.
- Compare against walking alone, shortest walk regardless of drive, and uniform road cost. Report kilometres walked and driven, rough kilometres, excess driving per kilometre of walking saved where positive, reviewer rejection rate, runtime and peak memory. Include individual failures and sample counts. Use actual walking savings as a separate guard against excessive emphasis on terrain penalties.

**Proposed release gates** — zero known restriction or invalid transfer violations, at least 95% of small reference cases within 2% of reference cost, at least 85% acceptable first choices on held-out trips and no reviewer-designated unreasonable detours there. Report uncertainty with the small holdout. If a gate fails, diagnose data, search and preference failures separately. Keep experimental settings opt-in and collect fresh holdouts after retuning. Publish chosen values, break-even examples, case IDs and benchmark results in docs. No fitted defaults are claimed by this plan.

## 6. Integration and delivery order

1. **Data audit and graph.** Add offline fixtures and road graph tests for crossings, disconnected components, clipping, missing attributes, cache failure, closures and deterministic ties. Inspect actual Slocan graph overlays before enabling ranking.
2. **CLI prototype.** Add use_roads = false and validated road settings in settings.py, config.ini and identical config.ini.template. Preserve old saved settings. Add the orchestration above and an independent road replay check in validation.py for continuity, permitted direction, exclusions, bounds, endpoint joins and recomputed cost. Keep the existing objective when preferences are off. Replay the charged walking metrics independently when enabled.
3. **Benchmark and tune.** Run candidate recall first, then preference calibration. Store reproducible reports under .trail-planner/benchmarks. Keep the existing six-weight hiking calibration separate and disable road mode during those runs.
4. **Map and exports.** In web.py and static/ add Use roads, rough-road policy, blocked segments and candidate stop confirmation. Show distinct driving and walking lines, transition marker, walking saved versus baseline, surface breakdown, warnings and search completeness. Expose ordered mode-tagged legs, raw road IDs, cost breakdown, footprint and verification flags in JSON. Export separate named GPX tracks and GeoJSON features per leg plus the stop waypoint. Keep walking-only payloads compatible.
5. **Regression and rollout.** Test CLI/API settings round trips, cancellation, missing data, failed transfers, ranking after refinement, profile escalation, export continuity and browser toggles. Run .venv/bin/python -m pytest offline and repeat fixed-worker cold/warm benchmarks. Require unchanged road-disabled routes, costs and optimality flags. Enable the opt-in feature only after recording calibration results and limitations.
