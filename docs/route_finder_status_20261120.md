# Route finder status — 2026-11-20

The state of the trail planner after the dataset-seam, refinement, map and search-graph work of
19–20 November 2026: how it works now, what was tried and measured, what is still wrong, and what
to do next. Nothing below is committed; the working tree holds all of it.

## 1. Current approach

### 1.1 Search

- **Deterministic A\*** over a DEM, in one of two graphs:
  - an 8-neighbour grid (`construction = false`, no turn radius);
  - a 16-heading construction lattice (default) of straight steps, curved turns, 180° switchbacks
    and, since this session, one-step bends.
- The A\* step itself runs in a Numba kernel (`kernels.astar_chunk`). Every search cost must
  equal the cost `terrain.validate_route` computes for the same route; the driver raises an error
  on any mismatch.
- **Hard limits** come from the hiking profile (`easy`, `beginner`, `reasonably_fit`, `advanced`):
  - maximum grade;
  - sustained grade, with a maximum length of steep trail, reset only after `recovery_m` of
    gentler trail;
  - minimum turn radius;
  - maximum side slope.
- A route with no solution retries under the next harder profile.
- **One cost**: length plus six weighted penalties (grade², ascent, descent, side slope, curvature,
  stream crossings), in equivalent metres.
- **Self-crossing**: a route may not cross, touch or retrace itself. `repair_loops` blocks the
  crossing cells and searches again, up to 5 times.
- **Independent export check**: `validation.py` re-measures each route without sharing code with
  the search.
- **Optimality** is claimed only when an unrestricted full-area A\* completes; a repaired or
  refined route never claims it.

### 1.2 Data and resolution (`resolution_m = auto`)

- **Sources**:
  - local CDED `.dem` files (23 m);
  - LidarBC DEM tiles (1–2 m), downloaded automatically;
  - NRCan MRDEM (30 m), used only where local data leave gaps;
  - BC water, road and trail layers.
- **Tiers**: one resolution class of LiDAR or of other data. The mosaic stacks other data before
  LiDAR and coarse before fine.
- **Averaging**: data finer than half a grid cell are averaged into it. The ring of cells only
  partly covered by finer data takes the coarser data instead.
- **Edge correction** (`correct_edges`): near a finer tier's edge, the coarser data beneath are
  shifted toward it, and the shift tapers to zero over `seam_correction_m` (300 m). A tier's own
  data are never altered.
- **Coverage** is measured from each raster's valid-data mask (50 m cells, cached), not from
  footprint metadata.
- **Choosing the resolution** (`resolve_auto`):
  - Without a fixed area, `auto` uses the finest data class that covers the endpoints with at
    least `auto_buffer_min_m`, and the widest buffer that class covers.
  - With a drawn polygon, bounds or a numeric buffer (new this session), it uses the finest class
    covering at least `auto_coverage_min_pct` (95%) of the area, measured inside the polygon.
- **Two passes**:
  1. Search on the chosen grid.
  2. Re-search stretches of the route that lie on data at least 2× finer (normally LiDAR) at
     that data's own spacing, never finer than `refine_resolution_min_m` (2 m), and splice them
     in.
- **How refinement joins the pieces**:
  - Joins are placed where the datasets agree: height within `seam_tolerance_m` (0.5 m), grade
    within `seam_slope_tolerance_pct` (2%), and at least one cell inside the fine data.
  - Stretches are cut into pieces of about 500 m.
  - Each piece keeps the coarse route's heading at both ends and starts from the coarse route's
    steep state. It must arrive in a state no worse than the coarse route had there.
  - A piece that fails stays coarse, so a stretch can be partly refined.
  - If the fine data reject a stretch, pass 1 is re-solved around it, up to 2 times.
  - The height step at each join is charged as ascent or descent.
- `constraints.coarse_grade_margin_pct` (default 0) tightens the grade and side-slope limits off
  LiDAR.

### 1.3 Map (`trail-planner serve`)

- **Endpoints**: set by clicking the map or typing coordinates. Kept in `localStorage`.
- **Search area**: optional rectangle or polygon, with draggable corners. Kept in `localStorage`.
  The controls are now always visible under the coordinates; they were previously in a collapsed
  section.
- **Data availability**:
  - a map overlay of the finest dataset at each point, measured from pixels;
  - per-tier area and share of the search area;
  - gaps, and hatching for tiles not yet downloaded.
- **"What data is here?"** lists the datasets at a clicked point.
- **"Verify coverage"** downloads the tiles not yet downloaded so their gaps become known.
- **Live view**, every 2 s:
  - which parts of the area the search has explored, on a grid of at most 256 × 256 cells;
  - the leading partial route;
  - the intermediate routes of each stage;
  - a phase log.

  Measured overhead is within ±0.6% expansions per second.
- **Per-route sampling line**: which spacing and dataset each stretch of the route was found on.

## 2. Changes explored

### 2.1 Joining datasets of different detail

Approaches compared:

1. Plain mosaic (finest data on top).
2. Transition only where the datasets agree (heights and grades within tolerance) — recommended
   as most faithful to the ground.
3. Combination (implemented):
   - correct the coarse data toward the LiDAR at its edge;
   - search on the coarse data first, then re-search LiDAR stretches at native spacing;
   - join only where the datasets agree;
   - re-solve pass 1 if the LiDAR rejects a stretch.
4. Other ideas tested or built:
   - slopes measured within one dataset only;
   - LiDAR averaged into the coarse pass;
   - a CDED uncertainty margin;
   - a LiDAR holdout test;
   - an MRDEM comparison.

**Holdout test** (`benchmarks/seam_holdout.py`): on 8 tiles, part of each LiDAR tile was hidden
and predicted from the remaining data.

| Measure (within 50 m of the LiDAR edge) | Uncorrected | Corrected (300 m taper) |
|---|---|---|
| Elevation error | 4.71 m | 3.15 m |
| False limit breaks | 5.67% | 4.28% |

- Between 50 and 200 m from the edge the two are about even (2.86% vs 2.68% false breaks, slightly
  favouring uncorrected).
- 200 m and 300 m tapers scored the same, so the default stays 300 m.
- Same-dataset slopes were slightly worse once the edge correction is applied, so they are built
  but off (`geodata.SAME_DATASET_SLOPES = False`).
- At route level the variants barely differ: most of each test route ran over the hidden half,
  where only coarse data exist.

**Decisions made during implementation**:

| Decision | Reason |
|---|---|
| Refinement joins chosen by steep state, not "steep state must be 0" | Requiring 0 blocked almost every stretch on real terrain |
| ~500 m pieces with partial refinement, not 2 km stretches | Long fine searches timed out and took whole stretches with them |
| Earliest agreeing join, not the closest height match | Puts more of the route on LiDAR |
| Coarse line re-measured at the fine spacing | At the coarse spacing, the samples missed steep spots between them |
| Partly covered edge ring dropped from averaged cells | Averaging only the covered part biased those cells |

**Real-data checks**:

- A 7.5 km route crossing a LiDAR edge validated. 1.7 km of its 4.7 km LiDAR stretch was refined
  at 2.09 m, with join steps of 0–0.3 m and grade differences under 2%. The other 3 km stayed
  coarse: on LiDAR the coarse line broke limits there, and the 2 m search found no alternative
  within 300 s.
- The availability map takes about 0.5 s for 128 km².

### 2.2 The "blocked route" (start cell)

The start at 49.766089, -117.474046 fell inside the Slocan River polygon. Water is rasterized with
`all_touched=True` at 23 m. Moving the start about 25–30 m west fixes it. The result warns about a
blocked endpoint cell.

### 2.3 The "infeasible at Advanced" runs (jobs `64a5b217`, `94c3ad89`)

- **The case**: a drawn polygon about 2 × 1.9 km. The destination is 585 m above the start
  (543 → 1128 m), 1.4 km away in a straight line. Half the polygon is steeper than 40%.
- **What the planner did**: `auto` chose 23 m CDED. LiDAR covers 97% of the polygon, but the old
  rule required full coverage of its bounding box. The lattice search declared "infeasible" after
  1.3 M expansions in 7–10 s.

**Diagnosis**:

| Test (same terrain, Advanced limits) | Result |
|---|---|
| Independent check, outside the planner's search: lowest achievable maximum grade on the 8-neighbour grid | 25.8% (limit 35%) |
| Independent steep-state check, 8-neighbour grid | route exists |
| Planner, 8-neighbour grid | valid, 5.1 km, max side slope 96%, no self-crossings |
| Planner, lattice, side-slope limit removed | valid, but crosses one cell steeper than 110% across the slope |
| Planner, lattice, turn radius 0 | infeasible (the old turns were wide regardless) |
| Planner, lattice + one-step bends | reaches the goal: 5.4–5.9 km, max grade 34.9%, side slope 107% |

- **Cause**: the lattice's tightest turn spanned about two cells, roughly 46 m at 23 m spacing,
  whatever `min_turn_radius_m` allowed.
- **Effect**: on steep ground the wide bends kept clipping a band of cells steeper than 110% across
  the slope.
- **Ruled out**: the steep and recovery rules, the grade calculation and water connectivity are
  all correct.

### 2.4 The three fixes implemented

1. **One-step bends** (`search.one_step_turn`).
   - **Change**: every turn of 22.5–135° also gets a cubic bend onto the new heading's own
     neighbouring lattice step. It is kept only if its curvature, checked at 16× the sampling
     density, meets `min_turn_radius_m`. At 23 m with a 3 m radius this adds 80 primitives
     (176 → 256). One-step 90° bends from an axis heading and 135° bends cannot keep a 3 m radius
     at 23 m, so they are left out.
   - **Result**: the lattice reaches the destination on the failing hillside.
2. **Coverage measured inside a fixed area** (`resolve_auto`, `auto_coverage_min_pct = 95`).
   - **Change**: with a drawn polygon, bounds or a numeric buffer, `auto` now picks the finest
     class covering at least that share of the area, measured inside the polygon. Coarser data
     fill the rest.
   - **Result**: for the user's polygon it now picks 1 m LiDAR.
3. **8-direction check** (`planner.grid_check`, `GRID_CHECK_S = 120`).
   - **When it runs**: the lattice search ends infeasible, or its only route crosses itself.
   - **What it does**: an 8-neighbour search under the same limits, with no turn radius.
   - **What it records**: `search.grid_check` and a warning saying whether a route exists on
     the terrain model.
   - **Result**: on the user's job it takes 0.4 s and finds a non-crossing 5.1 km route.

Supporting changes:

- result model version 3.5.0;
- `auto_coverage_min_pct` in both config files;
- AGENTS.md updated;
- four new tests, one using the real failing terrain (`tests/fixtures/steep_hillside_23m.npz`,
  25 KB);
- the refinement wall test's budget raised to 60 s. Its shared 20 s refinement budget could run
  out under full-suite load, and a cut-short attempt rejects nothing.

## 3. Ongoing issues and limitations

| # | Issue | Evidence | Impact |
|---|---|---|---|
| 1 | **Fix 2 sends small LiDAR-covered areas to 1 m, which does not finish** | User's job, `auto` → 1 m: time limit at 1800 s, ~25% explored, 84 M expansions, no route. At 5 m: time limit at 900 s, no route. "Full area" mode has no corridor shortcut | The user's next run takes 30 min and returns no route, where before it failed in seconds |
| 2 | **Lattice routes on this hillside cross themselves; loop repair cannot recover** | 23 m: the best route touches itself at one lattice point. After blocking it, the next route has 33 crossings; the third search is infeasible. Blocking the loop's cells instead behaves the same | Status `validation_failed`; nothing exportable, and LiDAR refinement never starts (it needs a non-crossing pass-1 route) |
| 3 | **The 8-direction route is diagnostic only** | Valid, non-crossing, 5.1 km, 613 m ascent; fails only the turn radius (sharp corners) | A usable line exists but is not offered |
| 4 | **Steep LiDAR stretches often stay coarse** | 3 of 4.7 km in the real refinement run kept at 23 m after the 300 s budget | Refined share is low on steep ground; warned per piece |
| 5 | **23 m terrain smooths slopes** | Benches, gullies and rock bands narrower than ~46 m are invisible | The coarse pass can both miss real obstacles and reject real passages |
| 6 | **Search speed with the larger lattice not benchmarked** | 256 vs 176 primitives at 23 m (+45% edges per expansion) | Expansions per second likely lower; budgets and recommendations may shift |
| 7 | **Fully LiDAR-covered areas also go straight to 1 m** | Already the behaviour before this session (`resolve_auto` picks the finest covering class) | Same timeout risk as #1 for any area entirely inside LiDAR |
| 8 | **Holes in LiDAR tiles not yet downloaded are unknown** | Hatched on the availability map until "Verify coverage" downloads them | Coverage shares can be overstated before verification |
| 9 | **Browser test flaky in the full suite** | `test_map_workflow` map-layer check fails occasionally in the full suite (also before this session's changes); passes 4/4 alone | Noise in test runs |
| 10 | **Holdout shows little route-level difference** | Variants a–e nearly identical at route level | The seam method's benefit on real routes is unproven beyond terrain scores |
| 11 | **Profiles are presets** | Real trails the user has hiked may exceed Advanced's 35% max grade in places | Some "no route" results reflect the limits, not the ground |

## 4. Recommended fixes

In priority order:

1. **Keep two passes for areas covered by LiDAR (fixes #1, #7).** Keep fix 2's polygon-based
   coverage measurement, but do not run pass 1 at LiDAR spacing.
   - Pass 1 runs on the coarsest grid that represents the area. That can be the 23 m data, or
     LiDAR averaged to the coarse spacing; both behave the same once averaged.
   - Then refine the LiDAR stretches at `refine_resolution_min_m`.
   - Pass 1 could also use the budget estimate (`budget_recommendation`), choosing the finest
     spacing expected to finish within `time_limit_s`.
2. **Offer the 8-direction route with rounded corners when the lattice fails (fixes #2, #3).**
   When the lattice ends infeasible or self-crossing and `grid_check` finds a non-crossing route:
   - round each corner to `min_turn_radius_m`. At 23 m spacing a 3 m radius moves the line about
     1 m per corner;
   - re-validate it with the independent check;
   - report it as a fallback (never optimal) and pass it on to LiDAR refinement like any pass-1
     route.
3. **Better loop repair (#2).** Make the repair forbid a crossing vertex as a stopping point
   without blocking the terrain around it. Today a blocked cell also blocks every curve whose
   interpolation touches it, which removes a whole 3 × 3-cell area (~69 m) from narrow passages.
   This needs a search-only mask of forbidden stopping points in the kernel.
4. **Benchmark the new lattice (#6).** Run `trail-planner benchmark --runs warm` on
   `benchmarks/cases.json` against the previous primitive set. Then retune `GRID_CHECK_S` and
   the budget recommendations if expansions per second dropped noticeably.
5. **More refinement budget for steep stretches (#4).** Ideas:
   - give each LiDAR piece its own share of `time_limit_s` instead of one shared deadline;
   - seed the piece search from the 8-direction fine route;
   - use corridor mode for pieces.
6. **Fix the flaky browser test (#9).** Wait for the layer control to render before checking its
   style.
7. **Route-level holdout with LiDAR on both sides (#10).** Choose endpoint pairs whose straight
   line stays within the visible LiDAR, so the joining method affects most of the route.

## 5. State of the working tree

- Tests: 88 pass, excluding the browser test. The browser test passes on its own. Ruff (F rules)
  is clean.
- `config.ini` and `config.ini.template` are identical.
- Nothing is committed. A copy of `src/`, `tests/`, `benchmarks/`, the configs, AGENTS.md and
  pyproject.toml from before the seam work is in this session's scratchpad (`…/scratchpad/backup`).
  The scratchpad is temporary.
- The running `trail-planner serve` must be restarted to pick up the Python changes.
