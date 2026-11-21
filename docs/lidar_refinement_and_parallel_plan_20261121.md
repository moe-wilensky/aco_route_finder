# Plan: better use of LiDAR, multi-core search and a GPU path

Date: 2026-11-21. Scope: `src/aco_router/` (planner, geodata, search, kernels, screen, validation,
settings, cli/web where noted), tests, benchmarks, `AGENTS.md`, `config.ini` and
`config.ini.template`. This document is self-contained: it restates the evidence, then gives
the changes in the order they should be made.

Order of work: Part A (algorithm fixes), then Part B (CPU cores), then Part C (GPU). Each part
ends with its acceptance checks. Every step must keep the project conventions in `AGENTS.md`.
The ones that matter most here:

- Search costs equal `validate_route` costs. The driver raises `RuntimeError("Search and
  validation cost mismatch")` when they differ by more than `rel_tol=1e-8` (`search.py`, around
  line 308).
- `validation.py` stays independent of `terrain.py` and `kernels.py`.
- Run parameters live in `config.ini` or the settings JSON. `config.ini.template` must be
  identical to `config.ini` (there is a test for this). Unknown keys are rejected.
- The live view must not change the search (tested).
- Optimality is never claimed for band, refined or fallback routes.
- Update `AGENTS.md` (commands, conventions, test count) when behaviour or layout changes. Don't
  commit unless asked.

---

## 0. Evidence: the run this plan is based on

Job `.trail-planner/jobs/f71029fe-d2e8-4633-9b32-0f25b55c0d38/`:

- Endpoints `49.766048,-117.474396` → `49.769512,-117.493771`: 1.4 km apart, climbing 580 m
  (547 m → 1126 m on the LiDAR).
- Settings: `resolution_m = auto`, `buffer_m = auto`, profile `beginner`, `time_limit_s = 1800`,
  `refine_resolution_min_m = 2`, `corridor_width_m = 500`.
- Data: local CDED (23 m) plus one LidarBC 1 m DEM
  (`.trail-planner/downloads/473d12e2be9bd671c7c19f1a.tif`, EPSG:2955).

What happened:

1. **Auto picked 23 m.** `result.auto.reason`: "1 m data does not cover the endpoints with a 500 m
   buffer". Measured: LiDAR covers 98.1% of the 500 m endpoint box, but
   `geodata._fits` requires 100%. So the screen and corridor searches ran on a 23 m grid
   (452×496 cells) over a 5 km buffer.
2. **The 23 m model could not hold the requested profile.** `beginner` and `reasonably_fit` were
   infeasible, so the run escalated to `advanced` (max grade 35%, turn radius 3 m). The 23 m grid
   cannot place switchbacks closer than about 23 m apart, so the escalation may be an artefact
   of the coarse grid. This has not been verified.
3. **Coarse route:** cost 26 960, 4.74 km. 7 of 8 corridors were `corridor_exhausted`, and the
   proof completed. Coarse phase took about 190 s.
4. **Refinement took about 1 600 s.** The whole route lies on LiDAR, so it was one stretch, cut
   into 7 pieces of about 500 m and re-searched at 2.09 m. In all 7 pieces the coarse line breaks
   the 35% grade limit on LiDAR (`coarse_line_on_fine_data = "maximum grade"`). 5 pieces were
   refined (4.6–17 million expansions, 62–208 s each). 2 pieces (1.07–1.73 km and 2.75–3.70 km
   in coarse-route distance) ended with `time_limit` at corridor multipliers ×1, ×2 and ×4, and
   kept the 23 m line.
5. **The final route is reported `valid` but breaks the limit on LiDAR.** It is 5.21 km, cost
   36 704. I re-sampled it on the 1 m LiDAR:
   - The kept-coarse stretch at 1.57–2.23 km reaches 46% over 10 m (68% over 5 m).
   - The kept-coarse stretch at 3.21–4.15 km has 30–45 m above 35%.
   - The refined pieces stay at or below 34% (over 10 m).

   The kept-coarse pieces pass `describe_route` only because they are validated on the 23 m
   terrain.
6. **Wasted time in `_search_piece`:**
   - After a `time_limit` it retries with a ×2 and then a ×4 corridor, but widening cannot fix a
     time-out.
   - The fine window margin is `2 * corridor_width_m` (1 km), and `corridor_mask` widths are
     half-widths, so the ×2 corridor (1 km) already covers the window and ×4 is identical to ×2.
7. **The search is single-threaded and measuring dominates it.** I benchmarked
   `kernels._measure` on a 1 147² LiDAR window at 2.09 m (192 primitives, 25 samples each on
   average):
   - 1.26 million calls/s (793 ns/call).
   - About 12 primitives per expansion, so measuring alone caps the search at about 105 000
     expansions/s. The run achieved 90 000 expansions/s.

   So terrain measuring is most of the A* time. Hardware: 16 logical CPUs, 23 GB RAM,
   NVIDIA RTX 2060 SUPER (8 GB, Windows driver 617.24, visible in WSL via `nvidia-smi`).

Primitive library sizes (`search.packed_library(dx, dx, radius, True)`):

| dx | radius | edges | max per heading | samples per edge (mean / max) |
|---|---|---|---|---|
| 2.09 m | 3 m | 192 | 13 | 25.1 / 56 |
| 5 m | 3 m | 216 | 15 | 13.7 / 24 |
| 10 m | 3 m | 232 | 15 | 12.0 / 24 |
| 23 m | 3 m | 256 | 17 | 10.7 / 24 |

The measuring benchmark script is at
`/tmp/claude-1000/-home-wjgorr-aco-route-finder/81430f1b-92fb-4bc9-b625-b278c648dbe7/scratchpad/bench_measure.py`.
It is temporary, so Step B0 re-creates it in `benchmarks/`.

---

## Part A: algorithm fixes

### A1. Auto resolution: accept near-complete coverage, and screen finer over a wide area

**Problem.** `geodata.resolve_auto` (endpoint-buffer mode) calls `_fits(covered, grid, settings, b)`.
That requires every cell of the endpoint box grown by `b` to be covered. A 2% gap rejects
the LiDAR class, so the whole pipeline drops to 23 m.

**Change.**

1. Give `geodata._fits(covered, grid, settings, buffer, min_share=1.0)` a `min_share` argument.
   It returns `share >= min_share - 1e-9`, where `share` is the covered fraction of the box. It
   stays false when the box leaves the grid.
2. `geodata.uncovered` keeps `min_share=1.0`, so its behaviour is unchanged.
3. In `resolve_auto`, in endpoint-buffer mode (`auto_buf`), a class fits a buffer `b` when both
   hold:
   - the box share is at least `settings.auto_coverage_min_pct/100`;
   - both endpoint cells are covered. Check `covered` at the coverage-grid cells of
     `start_lat/lon` and `end_lat/lon`. Write a helper `_endpoint_cells(grid, settings)`.

   This reuses the existing key `auto_coverage_min_pct` (default 95). No new setting is needed.
4. **Keep the wide search area when the finer class covers less of it** (only when both
   `resolution_m` and `buffer_m` are `auto`):
   - Let the chosen class fix the resolution.
   - Set the buffer to the widest step `b ≤ auto_buffer_max_m` for which the union of **all**
     cached and selected candidates (every class, including MRDEM if allowed) covers at least
     `auto_coverage_min_pct` of the box.
   - Record the chosen class's own widest buffer as `auto["class_buffer_m"]`.
   - The mosaic already fills uncovered cells from coarser tiers. `coarse_grade_margin_pct`
     already tightens limits off LiDAR.
   - Make sure the `max_download_gb` check (`need`) still counts only tiles intersecting the
     final bounds.
5. In `planner.find_routes` (block `if refine_requested:`), the screen grid is
   `max(settings.resolution_m, screen.SCREEN_MIN_M)`, coarsened until `grid_estimate` is at most
   `SCREEN_MAX_CELLS`. Leave this logic as is. With step 4 the LiDAR class gives
   `resolution_m = 1`, so the screen runs at 10 m. For this run, 11.4 × 10.4 km at 10 m is about
   1.19 million cells, under the 4 million cap.
6. Update the `resolve_auto` docstring, the `AGENTS.md` paragraph that starts "`resolution_m`/`buffer_m` may be `auto`",
   and the "reason" strings. For example: "1 m data covers 93% of the endpoints with a 500 m
   buffer (auto_coverage_min_pct = 95)".

**Tests** (`tests/test_planner.py`; reuse the `two_tier` fixture and
`test_auto_resolution_and_buffer_follow_finest_coverage` as models):

- A fine tier covering 98% of the minimum endpoint box, with both endpoints covered, is chosen.
  The buffer comes from the union coverage, and `auto.class_buffer_m` is recorded.
- A fine tier that covers 98% of the box but not an endpoint cell is rejected.
- `uncovered()` is unchanged for a 98% case (still true).
- Adjust existing expectations that assumed 100% coverage. Document each changed assertion in the
  test's docstring.

**Acceptance.** Re-running the evidence case with `trail-planner search` from the project root
(endpoints as in section 0) gives a result with `auto.native_m ≈ 1`, `screen.resolution_m ≈ 10`
and `auto.buffer_m ≥ 4000`.

### A2. Honest status when a stretch stays coarse on data that reject it

**Problem.** In `refine_route`, a piece that times out keeps the coarse line, even when
`_search_piece` measured that line breaking a limit on the fine data. The route is still reported
`validated` and `status = "valid"`. `refine_with_retries` re-solves only for records with status
`"infeasible on finer data"`.

**Change.**

1. **Independent check on the finest data.** Add `validation.fine_check(coordinates_wgs84, raster_path_or_array, transform, crs, limits, lidar=True)`.
   - It lives in `validation.py` and must not import `terrain` or `kernels`. Reuse
     `validation._slope` and the module's own densification.
   - It densifies the exported route to a quarter of the raster spacing, samples the finest
     available tier (bilinear), and reports every run where the grade exceeds `max_grade_pct`, as
     `{from_m, to_m, max_grade_pct, limit}`.
   - Measure grade over `max(2 * raster spacing, 2 m)` to suppress single-pixel noise. This
     window must be a module constant (`FINE_CHECK_WINDOW_M`) and documented.
   - It also reports side-slope breaches the same way.
2. **Call it in `planner.find_routes` → `finish(entry)`**, after `describe_route`, for every
   reported route that has any refinable tier under it.
   - Prepare the fine raster per route window with `prepare_dem(settings, window=…, tiers=[tier key])`
     as `refine_route` already does, at `refine_resolution_min_m`.
   - Store the outcome as `route["fine_check"] = {"passed": bool, "resolution_m": …, "violations": [...]}`.
3. **Reporting.** If `fine_check.passed` is false:
   - Add a warning: "X m of route N breaks max grade on <dataset> (worst Y% at Z km); the
     stretch was kept at the coarse spacing."
   - Set `route["status"] = "valid_coarse_only"`. The validated geometry is exportable but not
     verified on the finest data.
   - `exportable()` keeps accepting it.
   - The web UI must show the status: in `static/` find where `route.status` is rendered and add
     a visible badge or label. The browser test covers rendering of statuses; extend it.
4. **Re-solve trigger.** In `refine_route`, set a piece record's `status` to `"kept coarse (breaks
   limit on finer data)"` when `outcome["status"] != "refined"` and
   `outcome["coarse_line_on_fine_data"] not in ("valid", None)`. Set the stretch record status to
   `"infeasible on finer data"` only when no piece of the stretch was refined. A partly refined
   stretch keeps the new piece-level status.
   - `refine_with_retries` already re-solves around rejected stretches. Extend `rejected` to
     include partly refined stretches with such pieces.
   - Block only those pieces' coarse cells: use the pieces' `from_m`/`to_m`, not the whole
     stretch's.
5. Add `"valid_coarse_only"` wherever statuses are enumerated: grep `"valid"` in `planner.py`,
   `web.py`, `cli.py`, `benchmark.py` and `static/*.js`. The rule in `AGENTS.md` that optimality
   is never claimed for refined routes is unchanged.

**Tests.**

- Adapt `test_refinement_rejects_a_wall_the_coarse_grid_smooths_over`, or add a sibling test. Use
  the `two_tier` fixture with a narrow steep band on the fine tier and a tiny refinement budget
  (`time_limit_s` small enough for the fine piece to time out). Assert
  `route["fine_check"]["passed"] is False`, the status is `valid_coarse_only`, and the warning
  is present.
- `validation.fine_check` unit test: a synthetic plane with a 10 m step-ramp reports one violation
  with the right `from_m`/`to_m`.

### A3. `_search_piece`: don't widen on time-out, and give the time to the search that can use it

**Problem.** `_search_piece` loops `for attempt, multiplier in enumerate((1, 2, 4))` and gives each
attempt `remaining/(3-attempt)`. It moves on whenever `found.metrics is None`, including
`time_limit`. ×4 is pointless because the window margin is `2 * corridor_width_m`.

**Change** (in `planner._search_piece`):

1. Derive the multipliers from the window. The window margin is `margin = 2 * corridor_width_m`
   (see `refine_route`), so use multipliers `(1, 2)`. Assert, or clip, so that no corridor
   exceeds the window. Put the multiplier tuple in a module constant
   `REFINE_CORRIDOR_MULTIPLIERS = (1, 2)` and derive the margin from its maximum
   (`margin = max(REFINE_CORRIDOR_MULTIPLIERS) * corridor_width_m * grid_scale_factor`) so the two
   stay consistent.
2. The first attempt gets the **whole** remaining piece budget, not a third. When the search ends
   with `corridor_exhausted` or `infeasible` (fast, the graph is used up), the next multiplier
   gets what is left.
3. When `found.status` is `time_limit`, `memory_limit` or `cancelled`, stop widening:
   - If the weighted seed (`seed`) found a route, try that route as the piece: same `Piece` and
     `describe_route` acceptance path as the exact search, recorded with `status="refined"` and
     `"weighted": True`.
   - Otherwise return with the reason.
4. Give the seed 30% of the budget as now, with `heuristic_weight=3`. Additionally, when the
   coarse line breaks a limit on fine data (no incumbent), let the exact search start from the
   seed's route, which it does already via `start_route`.

**Tests.**

- With a monkeypatched `search.search` that returns `time_limit`, `_search_piece` calls it once
  per piece for the exact search (plus once for the seed). Assert the call count and the
  multipliers.
- An existing refinement test still passes unchanged.

### A4. Corridor cascade: re-solve the winning corridor end-to-end at an intermediate resolution

**Problem.** Refinement pins each fine piece to coarse vertices, headings and steep states. When
the coarse line is wrong on fine data (all 7 pieces here), those pins force an expensive detour
search per piece, at 2 m, inside a 1–2 km box.

**Design.** Add a pass between the coarse result and `refine_route`: re-solve the corridor once,
start to goal, on an intermediate grid built from the best data, with no pins. Then hand the
intermediate route to the existing `refine_route` as its "coarse" route (refinement already works
for any coarse terrain and metadata). If the intermediate pass fails, fall back to today's
behaviour (refine directly from the coarse route).

**New setting** (in `[planner]`, `Settings` in `settings.py`, `config.ini` and
`config.ini.template`, identical in both):

- `cascade_resolution_m = 5`: the intermediate spacing target, in metres. `0` disables the
  cascade. Validate it as `0` or `≥ refine_resolution_min_m`. Add it next to
  `refine_resolution_min_m` in the validation block of `settings.py` (around line 178).

**Implementation** (new function `planner.cascade_route(...)`, called from `refine_with_retries`
before its first `refine_route`):

1. **Preconditions** (otherwise skip and record `{"status": "skipped", "reason": …}`):
   - `refine_requested`.
   - `settings.cascade_resolution_m > 0`.
   - `n = floor(coarse_res / max(cascade_resolution_m, finest native under the route)) >= 2`,
     where `coarse_res = metadata["resolution_m"]`.
   - At least 30% of the route length lies on a refinable tier. Use `refinable_tiers` and the
     per-vertex `tier_at` logic in `refine_route`; factor that logic into a helper
     `route_tiers(terrain, segments)` and reuse it in both places.
2. **Window.** Use `fine_window(_to_proj(points, metadata), metadata, n, margin)` with
   `points` = all coarse route vertices. Set
   `margin = max(screen.band_width(terrain, settings.alternative_separation_m, 4), 300 m) * grid_scale_factor`
   so the window holds the corridor band the lattice used.
   - Build the DEM with `prepare_dem(settings, cancelled, window={"bounds", "resolution_m": coarse_res/n, "grid_scale_factor"})`
     and **no** `tiers` filter: all tiers, mosaicked, so non-LiDAR cells are present (resampled)
     and keep `coarse_grade_margin_pct`.
   - Build `mid = terrain_with_layers(dem, meta_m, layers, src, settings.search_polygon)`.
   - Catch `MemoryError` and skip with a reason.
3. **Band.** On the mid grid, the band is the union of:
   - the corridor's viable band `entry["solve"]["corridor"]` (coarse mask), upsampled. Write
     `upsample_mask(mask, coarse, fine, offset)` modelled on `upsample_field`; nearest neighbour
     is fine;
   - `screen.route_buffer(coarse_route_points + offset, mid, screen.band_width(mid, settings.alternative_separation_m))`.

   Then AND it with `~mid.blocked`. When `entry["solve"]` has no corridor (proof route), use the
   route buffer alone, ×2.
4. **Endpoints.** `start_m = mid.cell(points[0] + offset)` and `goal_m = mid.cell(points[-1] + offset)`,
   with `offset = frame_offset(metadata, meta_m)`, as `_search_piece` does. Both must satisfy
   `mid.valid_cell`; otherwise skip.
5. **Heuristic** (also see A5): `f = screen.fields(mid_band_terrain, start_m, goal_m, limits, weights)`,
   where `mid_band_terrain = mid.with_blocked(mid.blocked | ~band)`, and
   `h = screen.heuristic_field(f)`. If `f.forward[goal_m]` is not finite, the mid grid shows no
   relaxed route in the band. Widen the band once (route buffer ×4), recompute, and if it is
   still unreachable, record `"infeasible on intermediate data"` and fall back.
6. **Incumbent.** `shifted = [resample(translated(seg, offset), min(mid.dx, mid.dy)/4) for seg in found.segments]`,
   validated with `validate_route(mid, shifted, start_m, goal_m, limits, weights)`. Use it as
   `incumbent` if valid.
7. **Search.** Call `solve_route(mid_band_terrain, start_m, goal_m, route_settings, deadline, cancelled, progress, candidate, stage, live_for(mid, meta_m), corridor=band, h_field=h, incumbent=incumbent)`.
   - Then call `repair_loops(...)` with the same kwargs, exactly as `screen_and_solve.solved_in`
     does.
   - Deadline: `time.monotonic() + settings.time_limit_s`. This is one extra budget; update the
     `budget_note` string in `find_routes` and the `AGENTS.md` sentence on `time_limit_s`.
   - Progress phase: `"cascade: corridor at {res:.3g} m"`. Stage label:
     `"cascade route · cost {cost:.0f}"`.
8. **On success** (`usable(found_m)`):
   - Call `refine_route` with `coarse = {"terrain": mid, "metadata": meta_m, "start": start_m, "goal": goal_m, "native_m": <tier native under most of it>, "label": …}`,
     `segments = found_m.segments` and `h_field = h`.
   - Then `refinable_tiers(meta_m, settings)` gives `n = floor(5 / max(1, 2)) = 2`, so 2.5 m
     pieces. They now refine a line that is already valid at 5 m.
   - The pieces returned by `refine_route` reference `mid`/`meta_m`; `describe_route(pieces, settings, metadata)`
     already handles pieces from different grids via `frame_offset`. If the route has stretches off
     the refinable tiers, they are mid-grid pieces of non-LiDAR data (resampled). That is
     acceptable, and `pieces[].resolution_m` and `native_m` must report it honestly: native = the
     tier's native, resolution = the mid spacing.
9. **On failure,** record why (`time_limit`, `infeasible`, …) and run today's path unchanged.
   The cascade must never make a result worse:
   - if both a cascade-based and a coarse-based refined route exist, report the cheaper validated
     one;
   - if only the coarse-based one exists, report it.
10. **Result record.** `search.cascade = {"status", "resolution_m", "band_km2", "expanded", "runtime_s", "cost", "reason"}`.
    Add a warning when the cascade changed the line by more than `alternative_separation_m` from
    the coarse route ("the intermediate-resolution search moved the route; the coarse corridor was
    only a guide"). Use `screen.same_corridor` to decide.
11. **Optimality.** Never claim it for the cascade (it is a band search).
    `search.coarse_optimal` keeps the pass-1 claim, as today.

**Optional A4b: re-check an escalated profile on the intermediate grid.** If
`route["escalated_from"]` is set, before refinement run `solve_route` on `mid_band_terrain` with
the easier profiles, from the requested one up to the one before the reported one, each with
`min(time_limit_s, 600)`. Use a wider band for this check (route buffer ×4), because an easier
route may need more room.
- If one succeeds, it becomes the route (profile = that profile, `escalated_from` updated) and is
  refined.
- Record each attempt in `search.cascade.profile_checks`.
- Put this behind the same `cascade_resolution_m` switch. Implement it last in Part A, and only if
  A4 is stable.

**Tests.**

- `two_tier` fixture: build a case where the coarse line crosses a fine-only wall (as in
  `test_refinement_rejects_a_wall_the_coarse_grid_smooths_over`). Assert that
  `search.cascade.status == "valid"`, that the final route passes `fine_check`, and that
  `route.pieces[*].resolution_m` are the mid and fine spacings.
- `cascade_resolution_m = 0` reproduces today's result exactly: same coordinates and cost on an
  existing refinement test.
- The cascade never returns a worse cost than the non-cascade path on the same input. Use a
  monkeypatch forcing the cascade search to fail and check the fallback.
- Settings round-trip: the new key in `config.ini` and the template, plus a rejection test for an
  invalid value.

### A5. Heuristic for fine searches computed on the fine grid

**Problem.** `refine_route` gets `h_field` from the pass-1 screen and upsamples it
(`upsample_field`). On steep terrain that field is about 0.77× the lattice cost
(`screen.bound_ratio`), and it reflects the coarse terrain, not the fine.

**Change.**

1. **Pieces.** In `refine_route`, after building `fine_terrain` for a stretch, compute the
   backward relaxed field to each piece's goal on the fine window, bounded to the piece's
   largest corridor:
   - `bt = fine_terrain.with_blocked(fine_terrain.blocked | ~corridor_mask(stretch, …, corridor_width_m * max(REFINE_CORRIDOR_MULTIPLIERS)))`
   - `dist, _ = screen.field(bt, goal_f, limits, weights, reverse=True)`
   - `h = screen.SCREEN_SAFETY * dist` with non-finite values set to 0.

   Move this into `_search_piece` because it needs `goal_f`. Use the larger of this and the
   upsampled pass-1 field (`np.maximum`), so the guide never gets weaker. Cost: one cell Dijkstra
   per piece. At 1 million cells and 16 directions that is a few seconds single-threaded; measure
   it and record it as `outcome["field_s"]`.
2. **Cascade.** A4 step 5 already computes its own field.
3. Since `h_field` is not proven admissible, nothing changes for optimality claims. Pieces never
   claim optimality anyway.

**Test.** On the `two_tier` refinement test, the fine search with the fine-grid field expands no
more states than with the upsampled field alone (`expanded` from the piece record). Assert `<=`
rather than a ratio, to stay robust.

### Part A acceptance

1. `.venv/bin/python -m pytest` passes. Update the test count in `AGENTS.md`.
2. Re-run the evidence case (section 0) with `--seconds 1800`. Record the comparison in
   `.trail-planner/benchmarks/` (benchmark output, not docs). Expected direction (not a hard
   threshold):
   - the screen runs at 10 m;
   - `search.cascade.status == "valid"`;
   - `fine_check.passed == true`, or any violation is reported with status `valid_coarse_only`;
   - total runtime well under the current about 1 800 s;
   - no piece retried after a `time_limit`.
3. `benchmarks/cases.json`: add the evidence case as `"steep_lidar_climb"`, so
   `trail-planner benchmark --cases benchmarks/cases.json` tracks it. Use the endpoints and
   profile from section 0.

---

## Part B: use all CPU cores

Three independent layers. B1 speeds up every search. B2 and B3 run independent searches at the
same time.

### B0. Measuring benchmark (prerequisite)

Add `benchmarks/measure_throughput.py` (cached data only, like the other benchmarks), modelled on
the scratch script described in section 0:

- Arguments: `--resolution 2.09 --radius 3 --side-m 2400 --cells 20000 --backend serial|parallel|cuda`.
- It reads a window around a point on a cached LiDAR GeoTIFF (default: the first LiDAR file in
  `.trail-planner/downloads/`), averages it to the resolution, and computes `gx, gy` with
  `np.gradient`.
- It times `_measure` per call and the edge-table build per cell (B1/C1 once they exist).
- It writes `.trail-planner/benchmarks/measure-*.json`.
- Add its command to `AGENTS.md` → Commands.

### B1. Edge tables: measure each (cell, primitive) once, in parallel, in tiles

**Idea.** `_measure(r, c, e, …)` depends only on the origin cell, the primitive and the terrain
and limits, never on the search state (heading is implied by `e`; steep state doesn't enter). A
search builds a table of `_measure` results for tiles of cells, then A* looks the results up.

**What a table entry holds** (per origin cell and edge `e`):

- `ok`: `uint8` (0 invalid, 1 valid, 255 not yet computed).
- `cost`: `float64`, the weighted step cost computed **exactly** as `astar_chunk` does today, same
  terms, same order:

  ```
  cost = distance
  cost += w_grade*grade_exp + w_ascent*ascent + w_descent*descent
  cost += w_side*side_exp + w_curve*curve + w_cross*crossings
  ```

  Weights and limits are fixed for a search, so the table belongs to one `search()` call.
- `steep_bits`: `uint64`. Bit `i` (for `i in range(n-1)`) is set when sub-step `i` is steeper than
  `limits[SUSTAINED]`, i.e. `abs(z[i+1]-z[i])/dist[i]*100 > limits[SUSTAINED] + 1e-6`, exactly as
  in `astar_chunk`. The maximum samples per edge is 56 at 2.09 m (55 sub-steps), so 64 bits are
  enough. Add an assertion in `search.pack`: `e_len.max() - 1 <= 64`, else use the no-table path.
- `n`: from `e_len[e]`. No need to store it.
- `dist[i]`: per-edge sub-step lengths. Precompute once per library as `e_dist` (flat, aligned
  with `px`). Use `sqrt((px[i]-px[i-1])**2 + (py[i]-py[i-1])**2)` computed **without** the cell
  origin.

  Today the kernel computes `ddx = (px[i]+ox) - (px[i-1]+ox)`, which differs only in the last
  bits, and the cost check tolerance is `rel_tol=1e-8`. To keep one source of truth, change
  `_measure` to use the origin-free difference too, and change `terrain.evaluate_segment` only if
  its results differ beyond tolerance. Run the full test suite to confirm the
  search-vs-validation equality still holds.

**Memory and tiling.**

- 17 bytes per (cell, edge). For a 1.3-million-cell window × 192 edges that is about 4.2 GB, too
  much to allocate up front. So tables are built in **tiles** of `EDGE_TILE = 64` × 64 cells.
- Keep a `tile_index` array (`int32`, one per tile, −1 = not built) and a pool of tile slots,
  each `64*64*E` entries (192 edges: 64·64·192·17 B ≈ 13 MB per tile).
- The pool grows by doubling, like `_Store`. Its bytes count towards the memory limit
  (`process.memory_info().rss` already captures them).
- Cap the pool at `EDGE_TABLE_MAX_MB` (module constant in `search.py`, default 2048 MB, scaled
  down when `memory_limit_mb` is lower). Past the cap, evict the least recently used tile (a
  clock or LRU counter per slot), or stop building and measure directly. Pick the simpler option,
  stop building, unless profiling shows eviction pays.

**Kernel protocol.**

1. Add a status code `NEED_TILES` in `kernels.py`.
2. In `astar_chunk`, before popping, peek at the heap top's key and decode the cell. If its tile
   is not built, write the tile id into a small `pending` array (`int64`, capacity 64) and return
   `NEED_TILES` **without popping**.
   - Optional improvement: also add the tiles of the next few heap entries. Do this only if the
     heap is ordered so peeking is cheap. With a binary heap, only `hk[0]` is cheap, so start with
     that.
3. In `search.search`'s chunk loop, on `NEED_TILES`, call `tables.build(pending_tiles)`, then
   continue the loop. Batch at least 8 tiles per call: the pending tiles plus their 8 neighbours,
   since A* spreads locally.
4. Expansion with tables, inside the `for e in …` loop:
   - `t = tile_index[r // EDGE_TILE, c // EDGE_TILE]`
   - `slot = (t*EDGE_TILE*EDGE_TILE + (r % EDGE_TILE)*EDGE_TILE + c % EDGE_TILE) * E + e`
   - If `ok[slot] == 0`, skip. Otherwise run the steep-run update with
     `bit = (steep_bits[slot] >> i) & 1` and `dist[i] = e_dist[e_start[e]+i]`, then the cost
     `cost[slot]`.
   - Everything after (dominance check, hashing, heuristic, push) is unchanged.
5. **Corridor.** `_measure` rejects a primitive if any sample's nearest cell is outside the
   corridor. The table builder receives the same `corridor`/`use_corridor` and applies the same
   rule, so `ok` already includes it. The table is per `search()` call, so this is safe.
6. **`forbid`** stays in the kernel as today (search-only, checked before the lookup).
7. Keep the old path (`use_tables = False`) for:
   - `relaxed_field`, which uses `_measure` for 16 straight steps and is cheap;
   - grids too small to benefit: `rows*cols < EDGE_TABLE_MIN_CELLS = 20_000`, a constant;
   - the `e_len.max() > 65` case.

**Builder** (new `kernels.build_tiles(tiles, …)`):

- Signature mirrors `_measure`'s inputs, plus the tile list, the output arrays and the slot
  numbers.
- Body: `for k in prange(len(tiles) * EDGE_TILE * EDGE_TILE)` over cells, an inner loop over all
  `E` edges, calling `_measure` (which fills its scratch arrays). Then derive `steep_bits` and
  `cost`.
- Each prange iteration needs private scratch buffers (`z`, `dist`, `wet`, `nr_`, `nc_`). Allocate
  them per thread-chunk, or per iteration with `np.empty(buf)`; measure which is faster.
- Cells outside the grid, or whose edge target is out of range or `blocked`, get `ok = 0`
  (mirror the `nr < 0 … or blocked[nr, nc]` check in `astar_chunk`).
- Decorate with `@njit(parallel=True, cache=True, nogil=True)`.

**Threading layer (read before B2).** Numba's default `workqueue` layer is not thread-safe: two
Python threads calling `parallel=True` functions at once abort the process. Therefore:

- Add `tbb` to the dependencies in `pyproject.toml` (the pip package `tbb`; numba picks it up)
  and set `NUMBA_THREADING_LAYER=tbb` early in `aco_router/__init__.py` (before numba is
  imported), falling back to `omp`.
- At startup, verify with `numba.threading_layer()` after the first parallel call. Log the layer
  in `result.model.threading_layer`.
- If neither `tbb` nor `omp` is available, B2 and B3 must run their workers with the **serial**
  builder (`build_tiles_serial`, same body with `range`).
- Number of threads: `numba.set_num_threads(...)` per worker (see B2).

**New setting** (in `[planner]`, `Settings`, `config.ini` and the template, identical):

- `workers = auto`: the number of CPU threads for searches. `auto` means
  `max(1, psutil.cpu_count(logical=True) - 1)`. An integer ≥ 1 is also accepted. `1` keeps
  everything serial and is the reproducibility baseline.

**Determinism.** Tables change nothing numerically. Expansion order, tie-breaking (`serial`),
results and costs must be identical with and without tables, apart from the last-bit `dist`
change, which is decided once (see above) and is the same in both paths.

**Tests.**

- On every existing search test fixture (`steep_hillside_23m.npz`, the obstacle fixtures):
  `search(..., use_tables=True)` and `use_tables=False` give identical `segments`,
  `objective_cost` and `expanded`. Expose `use_tables` as a private keyword of `search.search` for
  testing, not as a setting.
- A test with `EDGE_TILE` monkeypatched to 8, so the `NEED_TILES` path runs many times.
- A test that the table path respects `corridor` and `forbid`: the same result as the old path on
  a corridor search and on a `repair_loops` case.
- Live view unchanged (existing tests).
- `benchmarks/measure_throughput.py --backend parallel` reports expansions/s before and after.
  Target: at least 3× faster expansions on the 2.09 m LiDAR window with 15 threads (an
  expectation, not a test).

### B2. Corridor searches in parallel

**Where.** `planner.screen_and_solve`, the loop `for c in corridors:`. Each corridor solve is
independent. The exception is the corridor that owns the incumbent (`owner`), which receives
`incumbent=first["found"].segments`. Corridors share nothing else and read terrain only.

**Change.**

1. **Workers.** `W = min(settings.workers, len(corridors))`. If `W == 1`, keep the current loop.
2. **Threads.** Use `concurrent.futures.ThreadPoolExecutor(max_workers=W)`. The Numba kernels
   (`astar_chunk`, `build_tiles*`, `relaxed_field`, `rehash`, `trace`) must be
   `nogil=True`. Add it to their `@njit` decorators. The Python glue in `search.search` runs
   about every 0.1 s and holds the GIL only briefly.
3. **Threads per worker.** Each worker calls `numba.set_num_threads(max(1, settings.workers // W))`
   at the start of its task. This is thread-local in Numba, so set it inside the task.
4. **Memory.**
   - Each worker's `search` gets `memory_limit_mb = settings.memory_limit_mb / W`.
   - `search.search` currently checks process RSS (`process.memory_info().rss`), which counts
     every worker. Change the check to the search's own bytes: `store.nbytes + tables.nbytes`
     plus a fixed overhead.
   - Keep the RSS check as a global safety valve at the full `memory_limit_mb`. When it trips,
     every worker returns `memory_limit`.
   - Share a `threading.Event` that the driver sets when RSS exceeds the limit. Pass it via
     `cancelled=lambda: cancelled() or memory_event.is_set()`, and record `memory_limit` instead
     of `cancelled` in that case.
5. **Same results regardless of scheduling.**
   - Submit tasks in corridor order and collect into a list indexed by corridor id. All later
     steps (dedupe by `same_corridor`, ranking) run on that list exactly as today.
   - Each corridor still gets `deadline = time.monotonic() + time_limit_s` from **its own start**,
     the same per-corridor budget as today.
   - Exact searches are deterministic per corridor, so results don't depend on concurrency
     unless a corridor hits its time limit. In that case results may vary with load; this is
     already true today.
6. **Progress and live view.**
   - Phase string: `"corridors: {done}/{n} solved, {running} running"`.
   - `progress` and `candidate` callbacks are called from worker threads. Make them thread-safe:
     wrap the publish and progress functions in `find_routes` with a `threading.Lock`.
   - The live view shows the lowest-numbered running corridor: pass `live` only to that worker
     and `None` to the others, re-evaluated when a worker finishes. Simplest version: each task
     checks a shared "live owner" id before calling `live`.
   - The live view must not change the search. `live=None` vs a callback is already tested.
7. **The incumbent search and the proof** stay sequential. The incumbent search runs before the
   corridors are known. The proof can use the full `workers` count for its tile builds.
8. **Loop repair inside a corridor** (`repair_loops`) stays inside that corridor's task.

**Tests.**

- `workers=1` vs `workers=4` on a fixture with at least 3 corridors (`obstacle_settings`) give
  identical `routes` (coordinates, costs, ranks) and identical `screen.corridor_results` apart
  from `runtime_s`.
- A test where one corridor's task raises: the exception propagates like today and the job
  fails with a traceback in the diagnostics log. No hung threads; use the executor's context
  manager.
- Settings: `workers = auto` and `workers = 3` parse; `workers = 0` is rejected.

### B3. Refinement pieces in parallel

**Where.** `planner.refine_route`, the loop `for u, v in zip(cuts[:-1], cuts[1:]):` calling
`_search_piece`. With A4 these pieces refine the cascade route.

**Why pieces are independent.** Each piece starts from the route's steep state at `u`
(`states[u]`) and must arrive no worse than `states[v]`. Both come from the route being refined,
not from neighbouring fine pieces. The only coupling is the barrier: today `rest` includes
already accepted fine pieces (`accepted`, `new`) so a splice cannot cross them. The other is the
acceptance check (`describe_route` of the composite).

**Change.**

1. **Parallel phase.** Run all pieces of a stretch in parallel. Each uses as its barrier the
   route being refined outside `[along[u], along[v]]` only, not other pieces' fine geometry.
   - Budget per piece: `share × remaining refinement time`, computed up front from piece lengths.
   - Threads per worker as in B2.
2. **Sequential merge phase,** in `u` order. For each piece that found a route, compose
   `accepted + new + [(u, piece, v)]` and run `describe_route` (validation + `self_crossings`).
   - Accept it if it passes.
   - If it fails because it crosses or touches an already accepted fine piece, re-run that one
     piece sequentially with the current barrier (today's code path), using the remaining budget.
3. The result must equal what sequential refinement would accept, up to the choice of route
   within a piece. Pieces are exact searches, so with enough time that choice is identical, and
   tie-breaking is deterministic.
4. The `checkpoint` and `stage` callbacks run in the merge phase, on the main thread.
5. The live view during the parallel phase shows the first unfinished piece only (same pattern as
   B2).

**Tests.**

- `workers=1` vs `workers=4` on `test_auto_resolution_refines_lidar_stretch_and_reports_pieces`
  and `test_refined_cost_is_pieces_plus_junction_terms` give identical routes and costs.
- A synthetic case where two adjacent fine pieces would cross when searched independently:
  the merge phase re-runs the second piece and the final route has
  `self_crossings == 0`. Build it in the `two_tier` style: pieces short enough that
  detours overlap near a cut vertex.

### Part B acceptance

1. Full test suite green, with the new tests.
2. `trail-planner benchmark --cases benchmarks/cases.json --runs warm --seconds 600` with
   `workers = 1` and `workers = auto`, repeated. Record both in `.trail-planner/benchmarks/`.
   Routes and costs identical (for cases that finish within budget). Wall-clock time lower.
   `AGENTS.md` notes that benchmark numbers depend on `workers`.
3. `AGENTS.md`:
   - `## Stack`: add `tbb`.
   - `## Conventions`: add a paragraph on edge tables (tiles, `NEED_TILES`, exact parity with
     `_measure`), on `workers` and the threading layer, and on parallel corridors and pieces with
     the order-independence rule.
   - The live-view paragraph: one live search at a time.

---

## Part C: GPU path for building edge tables

Only the tile builder (B1) moves to the GPU. A* itself, with its heap and hash table, stays on
the CPU. Searches use the same tables whichever backend built them, so results must be identical
to the CPU builder **bit for bit** in `ok` and `steep_bits`, and within `rel_tol=1e-12` in `cost`.
Use `fma`-free arithmetic (see below) so the results are equal in practice.

### C1. Environment

1. Dependencies: an optional extra in `pyproject.toml`, `gpu = ["numba-cuda[cu12]"]`. On numba 0.63
   the CUDA target is the separate `numba-cuda` package; its `cu12` extra pulls the NVIDIA runtime
   wheels (`nvidia-cuda-runtime-cu12`, `nvidia-cuda-nvrtc-cu12`, `nvidia-nvjitlink-cu12`), so no
   system CUDA toolkit is needed.
   - Install with `.venv/bin/pip install -e '.[test,gpu]'`. Add this to `AGENTS.md` → Commands.
2. **WSL2.** The Windows NVIDIA driver (617.24 here) exposes `/usr/lib/wsl/lib/libcuda.so`. Do
   **not** install a Linux NVIDIA driver inside WSL. Check with
   `.venv/bin/python -c "from numba import cuda; print(cuda.detect())"`.
3. The device is an RTX 2060 SUPER: Turing, compute capability 7.5, 8 GB. FP64 throughput on
   consumer Turing is 1/32 of FP32. The builder's arithmetic is mostly bilinear interpolation, a
   `sqrt` and comparisons, so FP64 is still several times faster than 16 CPU threads for this
   workload. Measure it in C3, and fall back if it isn't. Do **not** switch to FP32: costs must
   match the validator.

### C2. CUDA builder

New module `src/aco_router/gpu.py`. Import it lazily, only when the backend is `cuda`, so the
package imports without `numba-cuda`.

1. **`available() -> bool`.** Wraps `numba.cuda.is_available()` and the import in `try`.
   Caches the result.
2. **Device arrays.** One upload per `search()` call: `elevation`, `blocked`, `streams`,
   `gx`, `gy`, `lidar`, `corridor`, and the library arrays (`e_start`, `e_len`, `px`, `py`,
   `psin`, `pcos`, `pk`, `e_dr`, `e_dc`, `e_dist`), plus `limits` and `weights`.
   - For a 1.3-million-cell window this is about 60 MB, well within 8 GB.
   - Cache the upload by `id(terrain)` and `id(corridor)` for the lifetime of a search.
3. **Kernel `build_tiles_kernel(tiles, slots, …, ok, cost, steep_bits)`.**
   - One thread per (cell, edge) pair: grid `ceil(len(tiles)*64*64*E / 256)` blocks of 256.
   - Each thread runs the body of `_measure` for its pair, with scratch arrays in registers or
     local memory (`cuda.local.array(64, float64)` for `z`, `int64` for `nr_`/`nc_`,
     `uint8` for `wet`), then derives `steep_bits` and `cost` exactly as `build_tiles` does.
   - Write the device function `_measure_dev` as a line-by-line port of `kernels._measure`, with
     the same operation order. Keep the two side by side with a comment
     "mirror of kernels._measure — keep in lockstep" (the same rule as `terrain.py`/`kernels.py`).
   - Disable fused multiply-add so results match the CPU: `@cuda.jit(fastmath=False)`, and where
     a product is added, write it in a way the compiler won't contract (numba-cuda: pass
     `fastmath=False` and verify with the parity test; if contraction still happens, compute the
     product into a separate local variable first).
4. **Batching.** `build(tiles)` gathers at least `GPU_MIN_TILES = 32` tiles per launch: the
   pending tiles plus a ring of neighbours, which amortises launch and copy cost.
   - Results are copied back into the host table pool (the same arrays the CPU builder writes)
     with one `copy_to_host` per array per batch.
   - Use pinned host buffers (`cuda.pinned_array`) for the slot range when the pool is
     allocated.
5. **Backend selection.** New setting in `[planner]`, `Settings`, `config.ini` and the template:
   - `gpu = auto`, or `on` / `off`.
   - `auto` uses CUDA when `gpu.available()` and the grid has at least `GPU_MIN_CELLS = 250_000`
     cells; otherwise it uses the CPU parallel builder.
   - `on` fails the job with a clear error if CUDA is unavailable.
   - `off` never imports `numba.cuda`.
   - Record the backend used in `result.model.edge_tables = {"backend": "cuda"|"cpu", "threads": …, "device": name}`.
6. **Concurrency with B2/B3.** Several worker threads may request tiles at once. Use one CUDA
   stream per worker thread and a `threading.Lock` around the context (numba-cuda contexts are
   per thread; call `cuda.select_device(0)` in each worker). Simplest correct version: a single
   lock around `build()`, which serialises GPU batches across workers. That is fine because a
   batch takes milliseconds.
7. **Failure handling.** Any `CudaSupportError` or launch error during a search logs once to
   `.trail-planner/logs/diagnostics.jsonl` (`source = "server"`), switches that search to the CPU
   builder, and adds a warning "GPU edge tables failed (…); continued on CPU". It never aborts
   the search.

### C3. Tests and benchmark

1. **Parity test** in `tests/test_planner.py`, skipped unless `gpu.available()`
   (`pytest.mark.skipif`). Mark it `gpu` and register the marker in `pyproject.toml`.
   - On `steep_hillside_23m.npz` and on a synthetic 512² grid at 2.09 m (random smooth terrain,
     a fixed seed), build all tiles with the CPU builder and the CUDA builder.
   - Assert `ok` and `steep_bits` are equal, and `cost` is equal within `rel_tol=1e-12`.
2. **Search parity.** `search(..., gpu backend)` equals `search(..., cpu backend)` in
   segments, cost and expanded on the hillside fixture.
3. **Suite rules.**
   - `tests/conftest.py`: default `gpu = off` in test settings so the suite is deterministic on
     machines without CUDA.
   - The GPU tests opt in explicitly.
   - `AGENTS.md`: document how to run them:
     `.venv/bin/python -m pytest -m gpu` (needs the `gpu` extra and a visible device).
4. **Benchmark.** `benchmarks/measure_throughput.py --backend cuda` (from B0) reports tiles/s
   and the end-to-end expansions/s of a 60 s piece search on the LiDAR window, versus
   `--backend parallel`. Then run `trail-planner benchmark` on `steep_lidar_climb` with
   `gpu = off` and `gpu = on`.
   - Keep the GPU path only if it is faster end to end. If it isn't, leave `gpu = auto`
     resolving to CPU by raising `GPU_MIN_CELLS`, and say so in `AGENTS.md`.

### Part C acceptance

1. With `gpu = off`, the suite is green and identical to Part B.
2. With `gpu = on`, the parity tests pass, and the `steep_lidar_climb` benchmark gives identical
   routes and costs to `gpu = off`, with the measured speed-up recorded in
   `.trail-planner/benchmarks/`.
3. `AGENTS.md`:
   - `## Purpose`/`## Stack`: replace "CPU only (Numba); no GPU path" with "CPU (Numba,
     multi-threaded); optional CUDA edge-table builder (`gpu` extra)".
   - `## Conventions`: add the `_measure_dev` lockstep rule and the parity tests.

---

## Summary of new and changed identifiers

| Kind | Name | Where |
|---|---|---|
| setting | `cascade_resolution_m` (default 5; 0 = off) | `[planner]`, `Settings`, config + template |
| setting | `workers` (`auto` or int ≥ 1) | `[planner]`, `Settings`, config + template |
| setting | `gpu` (`auto`/`on`/`off`) | `[planner]`, `Settings`, config + template |
| result | `auto.class_buffer_m` | `geodata.resolve_auto` |
| result | `route.fine_check`, status `valid_coarse_only` | `planner.finish`, `validation.fine_check` |
| result | `search.cascade` (+ optional `profile_checks`) | `planner.cascade_route` |
| result | `model.edge_tables`, `model.threading_layer` | `search.search` / `find_routes` |
| constant | `REFINE_CORRIDOR_MULTIPLIERS = (1, 2)` | `planner.py` |
| constant | `FINE_CHECK_WINDOW_M` | `validation.py` |
| constant | `EDGE_TILE = 64`, `EDGE_TABLE_MAX_MB`, `EDGE_TABLE_MIN_CELLS` | `search.py` / `kernels.py` |
| constant | `GPU_MIN_TILES = 32`, `GPU_MIN_CELLS = 250_000` | `gpu.py` |
| kernel status | `NEED_TILES` | `kernels.py` |
| function | `geodata._fits(..., min_share)`, `_endpoint_cells` | `geodata.py` |
| function | `planner.cascade_route`, `route_tiers`, `upsample_mask` | `planner.py` |
| function | `kernels.build_tiles` (+ `_serial`), `gpu.build_tiles_kernel`, `gpu._measure_dev` | `kernels.py`, `gpu.py` |
| benchmark | `benchmarks/measure_throughput.py`, case `steep_lidar_climb` | `benchmarks/` |

`REMOVED_KEYS` is not affected. No existing key is renamed. `MOSAIC_VERSION` is unchanged unless
an implementation step alters `geodata.mosaic`; A1 and A4 only call `prepare_dem` with new
windows.

## Risks and how the plan handles them

- **A wider screen at 10 m makes the whole-area proof costlier** (about 1.2 million cells instead
  of 224 000). The proof is time-limited and only adds a claim when it completes, so the cost is
  bounded. B1 tables make it faster. Watch `screen.proof.status` in the benchmark.
- **The cascade could move the route away from what the screen proved best.** It is reported as a
  band search (never optimal), warned when it moves the corridor, and A4 step 9 keeps the cheaper
  of cascade and non-cascade results.
- **Edge-table memory.** Tiles with a cap, and the fallback to direct measuring past the cap.
- **Last-bit `dist` differences.** Decided once in B1 for both paths. Guarded by the existing
  search-vs-validation equality check and the new table/no-table parity tests.
- **Thread safety of Numba parallel calls.** `tbb`/`omp` threading layer, or a serial builder in
  workers. Verified at startup and recorded in the result.
- **GPU numerical parity.** `fastmath=False`, parity tests, and automatic fallback to CPU on any
  CUDA error.
