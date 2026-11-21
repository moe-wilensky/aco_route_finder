# Native-resolution route completeness and optimality

## Summary and correctness contract

- Replace the current “coarse winner, then refine that line” workflow with a resumable adaptive search. The current A* proves only a single-resolution graph optimum; selected-route refinement cannot prove a native-data optimum or find competing fine-scale corridors ([status report](/home/wjgorr/aco_route_finder/docs/route_finder_status_20261120.md:1), [planner.py](/home/wjgorr/aco_route_finder/src/aco_router/planner.py:719), [search.py](/home/wjgorr/aco_route_finder/src/aco_router/search.py:169)).
- Define a viable result as a non-self-touching route satisfying the requested profile inside the proven search domain, with weighted cost no more than 125% of the global optimum.
- Return the cheapest representative of every materially distinct corridor. Two routes share a corridor only when at least 80% of each route lies within 100 m of the other.
- Publish a native-validated best-known route as soon as available, then continue in the background until the lower bound reaches its cost. Only then label it optimal.
- Scope every guarantee to the verified dataset snapshot, requested profile, current weighted objective, bounded domain, and discrete construction graph—not unobserved ground conditions. Distinct equal-cost corridor representatives are all optimal; choose the primary deterministically by coordinate signature.

## Data and native-resolution model

- Limit sources to those already supported: local CDED, LidarBC DTM, NRCan MRDEM as 30 m fallback, BC lakes/rivers/streams, roads, and recreation trails. MRDEM’s 30 m nationwide role is consistent with [NRCan’s product description](https://geo.ca/initiatives/national-elevation-data-strategy/).
- Introduce a source registry containing stable source ID, checksum/version, native grid, valid-data coverage, CRS, vertical datum, units, acquisition date, accuracy metadata, and authoritative role. Stop inferring LiDAR identity from directory location.
- Select elevation per location by declared accuracy, LiDAR status, native spacing, acquisition date, then stable ID. Retain every overlapping source for provenance and seam checks, but use one deterministic surface for cost calculations.
- Normalize vertical datums before combining surfaces. An unknown or untransformable datum, incomplete LiDAR tile, exhausted download allowance, or unavailable required hydrography keeps the result `data_incomplete` and prevents an optimality claim.
- Automatically verify native valid-data coverage for every region whose lower bound could enter the 125% route set. Keep the existing 50 m masks only for availability-map previews.
- Replace monolithic prepared rasters with world-aligned 512 m cached tiles. Each tile retains native elevation, exact source IDs, gradients, barriers, streams, and a quadtree of admissible lower-bound summaries; split LiDAR to its true 1–2 m cells, CDED to its native cells, and MRDEM to 30 m.
- Preserve vector geometry at source detail: compile water and stream features into tiled geometry indexes, cache primitive intersections, and independently validate them against exported geometry. Lakes/rivers remain hard barriers; streams retain the existing crossing penalty.
- Keep roads and trails out of feasibility and the weighted objective, consistent with the selected current objective. Use them to seed early candidates and report proximity, crossings, and reuse opportunities.
- Build explicit seam portals between misaligned source grids. Portals preserve heading and steep/recovery state, use corrected lower-priority elevation, charge any remaining elevation step, and enforce the existing seam tolerances. An unresolved seam is a data conflict, not proof of infeasibility.

## Search, proof, and alternatives

- Define the canonical state as `(source, tile, cell, heading, steep_distance, recovery_distance)`. Disable coarse-source movement wherever verified finer data exist; use seam portals to change source grids.
- Use coarse/quadtree nodes only as optimistic abstractions. They may guide search but cannot reject a corridor unless native connectivity proves it impossible.
- Implement a resumable ARA*/LPA*-style engine:
  - start with weighted ordering for an early incumbent;
  - progressively reduce the weight to 1;
  - lazily split every abstract region whose lower bound can beat the incumbent;
  - reuse `g` values, frontier state, edge measurements, and tile preparation instead of restarting candidate, corridor, and full-domain searches.
- Strengthen the admissible heuristic with Euclidean distance plus unavoidable net ascent/descent and the analytic lower bound for the grade-squared term. Add cached portal/landmark bounds after correctness is established.
- Cache constraint-independent primitive measurements by source version, tile, origin, heading, and primitive. Apply weights and steep-state transitions during expansion. Prune a label only when another label at the same cell/heading has no greater cost, no more steep distance, and at least as much recovery.
- Replace cell-block loop repair with conflict-based branch-and-bound. For each self-cross/touch/retrace, branch by forbidding either conflicting directed primitive; process branches by lower bound until the best conflict-free route is proved.
- Use rounded 8-neighbour results only as native-validated incumbents. They never supply proof.
- For `buffer_m=auto`, expand the tiled domain until the outside-domain lower bound exceeds 125% of the optimum. A drawn polygon, explicit bounds, or numeric buffer remains a hard proof boundary.
- Keep profile searches separate. A timeout is incomplete, not infeasible; harder-profile routes may appear as labelled fallbacks but never replace or compete with the requested-profile result.
- After proving cost `C*`, use Lawler/Yen-style constrained subproblems, accelerated by the 100 m corridor abstraction, to enumerate routes in cost order through `1.25 × C*`. Stop only when every unresolved subproblem’s lower bound exceeds that ceiling; then set `alternatives.complete=true`.

## Interfaces and rollout

- Restore the existing configuration names with new validated semantics:
  - `alternatives = true`
  - `max_cost_increase_pct = 25`
  - `max_overlap_pct = 80`
  - `alternative_separation_m = 100`
  - `proof_policy = continue`
- `resolution_m=auto` invokes adaptive native proof. A numeric resolution retains fixed-grid behavior and can claim optimality only for that grid. `refine_resolution_min_m=2` remains an early-candidate cap; it never limits the proof graph.
- Retain corridor settings only as candidate-ordering controls; changing them must not change a completed proof or alternative set.
- Add a versioned `proof` result containing status, incumbent cost, lower bound, absolute/relative gap, verified data snapshot, domain completeness, unresolved corridor count, and checkpoint information.
- Each route gains `rank`, `corridor_id`, `native_validated`, source-resolution coverage, and proof status. `routes` contains requested-profile routes; harder-profile results move to `fallback_routes`.
- Exports include every accepted corridor route, source-resolution pieces, and proof metadata. The map distinguishes `best known`, `native validated`, `proving`, and `proven optimal`, and plots the bound/gap as work continues.
- Bump the result and raster-cache versions; leave old generated caches readable only by the old engine. Keep the current engine temporarily as a shadow comparator and candidate generator, then make adaptive search the default after parity gates pass.
- Treat the current working tree—not the initial Git commit—as the baseline. Preserve its 88-passing/1-skipped test state and update `AGENTS.md`, configuration templates, and Serena memories when behavior becomes current.

## Test and performance gates

- Differentially compare adaptive A*, mixed-source seams, dominance pruning, and alternatives against exhaustive Dijkstra/path enumeration on tiny randomized graphs.
- Add fixtures for a coarse-hidden LiDAR passage, reversed coarse/native route rankings, 1 m nodata holes, thin water geometry, CDED–LiDAR–MRDEM seams, equal-cost corridors, and automatic domain expansion.
- Prove conflict branching finds the brute-force optimal non-crossing route without blocking nearby narrow passages.
- Verify all viable corridor representatives within 25% are emitted once, overlap classification is deterministic, and completion is withheld until the next lower bound exceeds the ceiling.
- Verify missing data, download caps, offline mode, vertical-datum conflicts, and unavailable hydrography suppress full-data optimality.
- Confirm results are identical across cache state, live view, candidate ordering, worker count, and corridor settings.
- Pin offline 5/15/30 km CDED, mixed-source, and fully LiDAR benchmark cases. Record acquisition, tile preparation, time to first native-valid route, proof time, alternative completion, gap over time, expansions, primitive evaluations, memory, and cache reuse.
- Require time to first validated route within the existing 1,800 s production budget, live-view overhead below 2%, no greater than 10% median regression from the current warm candidate baseline, and a strictly better incumbent or certified gap than uniform native A* at equal time. Correctness and proof labels must never be weakened to meet a runtime target.
