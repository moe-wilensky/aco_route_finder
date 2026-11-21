# Modernize the project into a local trail-alignment planner

## Summary

Build a map-based planner for **5–30 km informal hiking trails in British Columbia**, comparing shortest feasible, gentler walking, and easier-construction alignments.

Replace ACO as the primary engine with deterministic search. Optimize against an explicit terrain model, validate every returned alignment, and distinguish proven optimality within the searched model from a best candidate found within the time budget.

Deliver in stages. Target **30 minutes for detailed searches on the local workstation**, with quicker previews. Favor a small Python application over multiple solver implementations, services, or frontend build systems.

## 1. Establish correctness and measurable quality

- Create deterministic synthetic terrain fixtures and a small set of cached BC benchmark areas. Record feasibility, objective cost, distance, ascent/descent, grades, runtime, and peak memory.
- Evaluate existing ACO results through one independent route validator. Its current scoring, route archive ordering, and endpoint tolerance must not define correctness.
- Establish a shared model for distance, elevation change, along-trail grade, terrain side slope, barriers, and route objectives. Use actual projected pixel dimensions.
- Require routes to reach the selected destination cell; report endpoint snapping distances. Do not silently accept arrival several cells away.
- Treat missing elevation as unknown and impassable by default. Remove map-mean elevation filling.
- Correct DEM configuration propagation, coordinate bounds checking, projected CRS selection, and raster metadata.
- Define separate outcomes for valid route, proven infeasibility within the search domain, missing data, cancelled search, and exhausted resource budget.

**Acceptance:** small fixtures have independently known answers; invalid routes cannot be presented or exported as successful.

## 2. Replace population search with one deterministic engine

- Implement A* over an implicit terrain graph, generating neighbors as needed rather than constructing a full graph or storing thousands of ant paths.
- Begin with an eight-neighbor reference model. Compare A* costs with Dijkstra on small fixtures and compare validated results against ACO under equal runtime budgets.
- Extend the same search engine for construction-aware routing: position, heading, and steep-run state distinguish arrivals that have different feasible continuations.
- Use reusable straight and curved movement segments to represent turns and switchbacks. Sample their entire geometry against terrain and barriers. This adapts established [state-lattice planning](https://publications.ri.cmu.edu/differentially-constrained-motion-planning-with-state-lattice-motion-primitives).
- Enforce maximum local grade, minimum turn radius, maximum side slope, and maximum uninterrupted steep distance. Track steep distance conservatively; reset it only after a configured recovery section below the sustained-grade threshold.
- Treat construction difficulty as a terrain-derived proxy, not an excavation-volume estimate. Penalize steep side slopes, sharp curvature, and proposed stream crossings.
- Validate exported geometry independently. Any simplification must preserve constraints; do not smooth a valid route into an invalid one.

For larger searches:

- Read and reproject only the requested geographic window; cache prepared rasters by source, extent, CRS, and resolution.
- Use coarse searches to propose several corridors, then refine and widen them at finer resolution.
- Label corridor-restricted results as approximate. Claim optimality only when search completes over the stated graph and domain with an admissible heuristic.
- Use a configurable search boundary, time budget, and memory budget. Default memory allowance to 60% of available RAM and run alternative searches sequentially.
- Keep CPU execution as the supported baseline. Optimize measured bottlenecks with the existing NumPy/Numba stack; defer a separate GPU implementation.

**Acceptance:** exact-mode costs match the reference solver; timed-out searches retain validated candidates without claiming proof of optimality.

## 3. Express user goals through profiles and comparable alternatives

Separate **hiking suitability**, **construction constraints**, and **optimization preference**.

- Provide editable `beginner` and `reasonably_fit` starting profiles. Clearly label them provisional planning presets, rather than validated ability classifications.
- Expose meaningful units: grade percentages, steep-section length, recovery length, turn radius, side slope, and search resolution. Hide algorithm internals from the ordinary workflow.
- Use a single configuration model for the CLI, map interface, saved settings, and result metadata.
- Compare three candidates under identical hard constraints:
  - **Shortest feasible:** minimize route length.
  - **Gentler walking:** minimize length plus integrated grade and elevation-change penalties.
  - **Easier construction:** minimize length plus side-slope, curvature, and crossing penalties.
- Keep objective coefficients explicit and editable in advanced settings. Use the same objective for searching, ranking, reporting, and exporting.
- Deduplicate identical candidates; do not manufacture three alternatives when the objectives produce the same alignment.
- Report distance, ascent/descent, maximum grade, sustained steep sections, minimum turn radius, side-slope exposure, stream crossings, and search status. Avoid an unexplained universal “quality” score.

**Acceptance:** changing a profile or objective produces predictable behavior on controlled fixtures, and every result records its fully resolved settings.

## 4. Add BC data and the local interactive map

Use [LidarBC](https://lidar.gov.bc.ca/) for available elevation products and BC [topographic datasets](https://www2.gov.bc.ca/gov/content/data/geographic-data-services/topographic-data) for water and road context.

- Support existing local DEMs immediately. Add extent-based data discovery and cached acquisition; show coverage and source resolution before searching.
- Prefer LiDAR-derived bare-earth elevation where available. Do not imply that resampling coarse elevation creates construction-scale detail.
- Initially integrate water polygons, streams, and available road/trail context. Block lake and wide-water polygons; penalize and flag stream crossings.
- Use roads and trails as contextual overlays initially. Their presence must not automatically establish a usable crossing, public access, or suitable construction.
- Display unavailable layers explicitly. Do not silently interpret missing water coverage as absence of water.
- Defer vegetation-based construction estimates, automated land-access decisions, and user-drawn exclusions.

Build one local Python server using FastAPI, with a buildless HTML/JavaScript interface and Leaflet map. Bind to localhost; no hosted deployment or database.

The interface will provide:

- Clickable endpoints, visible search extent, profile selection, and advanced constraints.
- Data coverage, terrain context, proposed alignments, and flagged crossings.
- Background search, progress, cancellation, and retention of the latest valid results.
- Side-by-side metrics, elevation/grade profiles, and GPX/GeoJSON downloads.
- Saved run settings and source provenance for reproduction.

Use a small job API: create search, inspect status/results, cancel, and download exports. Run CPU-intensive searches in a worker process so the map remains responsive.

## 5. Consolidate, test, and retire obsolete code

- Retain the Python package name initially to avoid unnecessary renaming. Introduce a neutral routing entry point and update bundled consumers together.
- Preserve coordinate keys: `start_lat`, `start_lon`, `end_lat`, `end_lon`.
- Replace the duplicated production scripts with one CLI offering search and local-map commands.
- Replace ACO-specific result fields with objective values, validation metrics, provenance, and search status. Reject obsolete ACO configuration clearly rather than silently ignoring it.
- Centralize packaging and command definitions in `pyproject.toml`; eliminate manual `sys.path` edits and make ordinary test discovery exclude retired material.
- Update the configuration template and concise README. Remove the blanket Markdown ignore rule while retaining explicit ignores for personal files.
- After replacement acceptance tests pass, remove the old ACO engines, ant-debugging script, duplicated visualization code, and pheromone-specific logging. Remove dependencies no longer used.
- Preserve DEM caches, generated outputs, personal settings, and `_archive/`. Do not perform a bulk filesystem cleanup.

Testing must cover known optimal paths, impossible routes, exact endpoints, NoData barriers, tile boundaries, diagonal barrier crossing, uphill/downhill behavior, switchbacks, steep-run recovery, curved-segment validation, water crossings, cancellation, memory/time limits, and export coordinate accuracy. Mock external data services and use tiny local raster/vector fixtures.

Benchmark cached 5, 15, and 30 km cases. Record cold and warm timings separately and distinguish data acquisition from search time. Treat the 30-minute target as an acceptance target to measure, not a guarantee already established.

**Delivery order:** correctness and benchmarks → deterministic routing → construction-aware alternatives → geographic integrations and map → removal of replaced code.

No implementation or tests have been run as part of this planning work.
