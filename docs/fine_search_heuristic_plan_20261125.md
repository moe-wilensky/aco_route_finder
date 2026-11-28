# Plan: fine searches that finish (Part E)

Date: 2026-11-25. Run after Part D of `docs/coarse_fine_blockage_plan_20261123.md` (done through
commit aaa0f45). Part C (GPU) comes after Part E.

**Scope:** `src/aco_router/kernels.py`, `search.py`, `planner.py`, `benchmarks/`, tests,
`AGENTS.md`.

Every step keeps the `AGENTS.md` conventions:
- search cost = `validate_route` cost, and `validation.py` stays independent;
- settings only in `config.ini`/settings JSON, with the template identical;
- never claim optimality for band, refined, fallback or fine-data routes;
- update `AGENTS.md` and the test count.

**Selection rule (as in Part D):** only changes that make a large difference to the reported
route, without large extra run time. E1 and E2 are built only if E0 shows they pay.

**Order:** EA (auto search area scaled to the route; its runs are Part E's baseline) → E0
(measure; builds the new field as a library function) → E1 (lattice field for fine pieces)
and/or E2 (steep-state dominance), each only if E0 passes → E3 (the same for the cascade; only
if E0 passes) → Part E acceptance → review.

EA comes first because it changes the search area of every auto run. Doing it last would
invalidate the baselines that E1–E3 are measured against.

**Follow-up (added 2026-11-26, after Part E acceptance):** E4, the pieces that still time out,
measured with E2 on, then build only what its rules pass.

**Second follow-up (added 2026-11-27, after E4):** E5 (edge tables for primitives of more
than 64 sub-steps) → E6 (routes around stretches with no fine route: diagnose, then build only
what passes). E5 comes first because it changes how fast fine pieces search, and E6's
diagnosis must see that speed. Part C is re-scoped after E6.

**Third follow-up (added 2026-11-27, after E6):** the review of E5 that the E6 stop rule left
out → E7 (build edge tables only once a search has run a while) → E8 (re-search a rejected piece
merged with its neighbours: measure, then build only if it passes) → one acceptance for E7 and
E8 → review. E7 comes before E8 because it changes how fast short searches run, and E8's
measurement should see that. Part C stays deferred; switching profile on fine-data blockage is
not built (see "Left out").

**Fourth follow-up (added 2026-11-28, after the E7/E8 stop):** E9 (record what merges and
discarded routes cost, cap a merge's time, reuse a failed span's verdict across routes if the
inputs are identical, break `refine_score` ties by rejected length) → E9 acceptance → the
review over E7, E8 and E9.

---

## Why

After Part D, the 15km-slocan-valley best route and all four 30km-north-west routes still fail
the LiDAR check (`valid_coarse_only`). The cause is pieces kept coarse: a fine search, where the
coarse line breaks a limit, runs out of time without finding a route:
- 15km: 5 `time_limit` pieces;
- 30km: 1 per route;
- hillside-polygon before the validation fix: 2.

The 15km cascade's exact rung also never finishes on its 60 km² band at 5.75 m.

D0b found two reasons, plus a third that follows from the code:

1. **The heuristic is loose.** A fine piece's heuristic is `max(lower_bound, h_field)`, where
   `h_field` is the larger of the upsampled screen field and `planner.piece_field`.
   `piece_field` is `SCREEN_SAFETY` (0.9) × a relaxed cell Dijkstra (`screen.field`):
   - 16 straight steps;
   - no turn radius and no curvature cost;
   - no steep rule;
   - limits loosened by `SCREEN_MARGIN_PCT` (5, 2).

   At the start of the refined pieces it is only 0.49–0.83 of the cost of the route found.
   Where the coarse line breaks a grade limit, the real route needs switchbacks. Their turns
   (curvature weight 20, `min_turn_radius_m`) and extra length are what the relaxed field
   leaves out.
2. **The steep-run state multiplies the state space.**
   - A state is `(cell, heading, steep, recovery)`, with `n_steep = floor(max_steep_m) + 2` and
     `n_rec = floor(recovery_m) + 2` (1 m resolution; 42 × 22 at the default profile).
   - On terrain steeper than `sustained_grade_pct`, almost every step changes the steep state.
     So one `(cell, heading)` can be reached in many steep states.
   - The kernel prunes a steep-run state only when the same cell and heading outside a steep
     run (state 0, 0) is no dearer. It doesn't prune when another *steep* state of the same
     cell and heading has less steep distance, more recovery and lower `g`.
3. **A larger budget isn't the answer.** It would cost run time directly. Both fixes below
   work inside the existing budgets.

---

## EA. Auto search area scaled to the route (first)

**Today.** With `buffer_m = auto` and no drawn area or bounds, `geodata.resolve_auto` tries
margins from `auto_buffer_max_m` (5 000 m) down to `auto_buffer_min_m` (500 m). It keeps the
widest that the data cover to `auto_coverage_min_pct`. The national MRDEM covers everywhere, so
the margin is always 5 000 m, whatever the route's length; the only exception is the
`max_download_gb` fallback.

Part D acceptance shows the cost:

| Case | Straight line | Area | Farthest a reported route goes outside the endpoint box |
|---|---|---|---|
| steep_lidar_climb | 1.4 km | 118 km² | 0.8 km |
| 7km-lidar-edge | 2.5 km | 138 km² | 2.2 km (third alternative) |
| 5km-slocan-valley | 5 km | 177 km² | 0 km |
| 15km-slocan-valley | 15 km | 385 km² | 0.5 km |
| 30km-north-west | 30 km | 476 km² | 3.0 km |

The area costs:
- LiDAR downloads: every tile in it, up to `max_download_gb`;
- mosaic time and memory;
- on steep ground, the whole-area incumbent and proof searches (steep_lidar_climb: 262 s and
  245 s of 1 259 s).

The 5 km margin is not proven necessary either. `area_sufficient` (any route leaving the area
must cost more) holds only on 5km-slocan-valley.

**Change.**
- **New setting `auto_buffer_factor`** (default 1.0). The auto margin's upper limit becomes
  `clamp(auto_buffer_factor × straight-line endpoint distance, auto_buffer_min_m,
  auto_buffer_max_m)`. 0 keeps today's behaviour (the limit is `auto_buffer_max_m`).
  - One helper, e.g. `geodata.auto_buffer_cap(settings)`, replaces every place that uses
    `auto_buffer_max_m` as the auto area: `search_bounds` (discovery and acquisition),
    `resolve_auto`'s margin steps, and its manual-resolution fallback. So discovery, downloads
    and the mosaic all follow the smaller area.
  - Drawn areas, `bounds` and numeric `buffer_m` are unchanged.
  - Add the setting to `Settings`, its validation (≥ 0), `config.ini` and
    `config.ini.template` (identical), and the result's `auto` record (`buffer_cap_m`).
- **With factor 1.0 on the cases above:**
  - every reported route stays inside: 7km-lidar-edge's third alternative, at 2.2 km out on a
    2.5 km margin, has the least room;
  - steep_lidar_climb drops to roughly 15 km², and 7km-lidar-edge shrinks too;
  - 5km, 15km and 30km keep 5 000 m.
- **Warning.** The existing `area_sufficient` warning already says when the area may be
  limiting the route. Make sure it names `auto_buffer_factor` / `buffer_m` as the way to widen
  it when the margin came from the cap.
- **Grid alignment (added after the first EA run).** The whole-area grid's origin is the
  endpoint box's corner minus the margin, so a margin that is not a whole number of cells
  shorter than 5 000 m moves every cell. On 5km-slocan-valley (cap 4 953 m) that moved the 10 m
  grid by about 3.3 m and the proven coarse optimum by +1.2% (8 394.32 → 8 496.33), with the old
  route wholly inside the new area. A 4 990 m margin on the old alignment gave 8 392.61. So:
  - an auto margin set by the cap is widened to the next value that keeps the whole-area grid on
    the lattice the `auto_buffer_max_m` margin gives at the same spacing, i.e.
    `auto_buffer_max_m − R × floor((auto_buffer_max_m − cap) / R)` with `R` the spacing of the
    grid actually prepared (the screen spacing under `resolution_m = auto`). It is at most one
    cell wider than the cap; at cap = `auto_buffer_max_m` nothing changes;
  - apply it where the whole-area grid's bounds are set, once `R` is known; windows (cascade,
    refinement pieces) already take explicit bounds in that frame and need no change;
  - record the margin used (`auto.buffer_m`) next to `buffer_cap_m`.
  This makes EA a change of area only. Moving an endpoint still moves the grid; that ±1–2%
  discretisation effect is inherent and not EA's to fix (see "Left out").

**Tests.**
- `resolve_auto` with factor 1.0 on a short pair gives a margin of the straight-line distance,
  clamped to the minimum and the maximum.
- Factor 0 gives today's margin.
- `search_bounds` for an auto buffer uses the cap.
- A drawn polygon or a numeric `buffer_m` is unaffected.
- Alignment: with a cap below `auto_buffer_max_m`, the prepared grid's cell centres are a
  subset of the factor-0 grid's at the same spacing (non-integer spacings such as 23 m
  included); at the maximum the grids are identical.
- `config.ini` and the template stay identical (existing test).

**Benchmarks: these are Part E's baseline.** All six cases, 600 s, `workers = auto`, one at a
time with the throughput check first. Use a copy of `config.ini` with
`memory_limit_mb = 12000` (this replaces E0d's separate baseline runs), passed with `--config`.
`config.ini` itself is not changed.
- The smaller areas need new mosaics: run each case once as a warm-up and report the second
  (warm) run.
- Report per case: area (km²), margin, downloads, routes (cost, status, fine check and
  violations), `area_sufficient` and edge distance, wall time with phase times (incumbent,
  corridors, proof, cascade, refinement), and peak RSS.
- Compare against Part D acceptance. Explain every changed route:
  - a smaller area can remove alternatives or corridors that lay outside it;
  - a best route that changes to a costlier one is a stop condition, unless the old best route
    lay outside the new area.
- Keep these results as the baseline for E0–E3 and Part E acceptance.
- After the alignment fix, only the cases whose cap is below 5 000 m change (5km-slocan-valley,
  7km-lidar-edge, steep_lidar_climb): re-run those three (warm-up plus 600 s). The first EA run's
  15km, 30km and hillside results stand. 5km-slocan-valley's margin becomes 4 960 m on the old
  lattice, so it should land within about 0.1% of Part D (the 4 990 m diagnostic gave a proven
  coarse optimum of 8 392.61 against 8 394.32); steep and 7km change by area alone, so the
  costlier-route stop rule applies to them as written. A fine-check failure in EA is recorded,
  not a stop: it is E1's target.

### EA results (2026-11-26)

Runs in `.trail-planner/benchmarks/ea-20261125/` (15km, 30km, hillside: first run; 5km, 7km,
steep: `aligned/`, after the alignment fix); `comparison.json`/`.txt` there is Part E's baseline.
600 s warm, `workers = auto`, `memory_limit_mb = 12000`, throughput 1.27–1.30 M calls/s before
each measured run.

| Case | Margin m | Area km² | Wall s | Peak RSS GB | Best route (status, fine check) |
|---|---|---|---|---|---|
| 5km-slocan-valley | 5000 → 4960 | 176.8 → 174.6 | 175 → 187 | 3.8 → 4.1 | 8 587.27 → 8 583.46 (−0.04%), valid, passed |
| 15km-slocan-valley | 5000 | 384.7 | 1 371 → 1 374 | 11.7 → 11.1 | identical, 96 809.19 `valid_coarse_only` (107 violations) |
| 30km-north-west | 5000 | 475.9 | 1 244 → 1 255 | 4.6 | identical (all four routes) |
| hillside-polygon | drawn | 4.0 | 772 → 789 | 6.7 → 6.4 | identical, 36 311.15, valid, passed |
| 7km-lidar-edge | 5000 → 2493 | 137.8 → 45.2 | 18 → 28 | 1.4 → 1.8 | 34 099.79 → 34 587.72 (+1.4%), valid, not checked |
| steep_lidar_climb | 5000 → 1450 | 118.4 → 14.1 | 1 259 → 680 | 11.8 → 11.9 | 30 343.12 → 30 342.85, valid, passed |

- **Alignment fix.** Without it 5km's cap (4 953 m) shifted the 10 m grid ~3.3 m: proven coarse
  optimum 8 394.32 → 8 496.33, best route 8 587.27 → 8 797.66, and steep newly failed the fine
  check. With the margin widened to the `auto_buffer_max_m` lattice (4 960 m), 5km's proof is
  8 392.55 and its best route within 0.1% of Part D; steep's costs return to Part D's and its
  incumbent, corridors and proof take 307 s instead of 918 s.
- **Alternatives.** 5km's second route 9 345.0 → 9 552.72 (valid, fine check passed): a slightly
  different viable region (72 440 → 72 410 cells) gave a different corridor split and corridor 4's
  band search found 8 929.94 instead of 8 854.32. 7km keeps three routes (34 944.77 → 35 053.68;
  36 798.99 → 37 110.03); none of the old ones lay outside the new area (farthest 2 214 m beyond
  the endpoint box, margin 2 493 m).
- **7km's +1.4%: CDED resampling, accepted as noise.** On the same cells and tiers, the cached
  elevations differ between the 5 000 m and 2 493 m grids on 99% of cells (mean 0.18 m, max
  5.5 m); on 5km the CDED cells differ by up to 0.42 m and the LiDAR cells are identical. A single
  CDED sheet warped onto two nested extents of one lattice differs by up to 1.26 m (mean 0.13 m)
  at the default 0.125 px tolerance, 0.29 m at 0.01 px and 0.12 m at 1e-6 px
  (`aligned/diag/elevation-extent-check.json`). So `_read_layer`'s `WarpedVRT` (GDAL's
  approximate transformer) makes CDED values depend on the grid's extent; EA's area does not cause
  it, and the first (unaligned) EA run was 0.2% cheaper on 7km. Left for "An extent-independent
  terrain model" below. In Part E acceptance the extents are fixed, so its stop conditions apply
  as written; a CDED case that moves is first checked for a changed extent or mosaic.

---

## E0. Measure (no change to `find_routes`)

Script `benchmarks/heuristic_check.py`. Use the D0b captures
(`.trail-planner/benchmarks/d0-20261123/refine-failures/*.pkl`), so nothing before refinement
runs. Use `workers = 1`.

### E0a. A no-steep lattice field (library function, used by E1 if built)

`kernels.lattice_field`: a backward Dijkstra from the piece's goal over `(cell, heading)` on the
search's own primitive library (`search.packed_library`).
- It uses the same `_measure` costs and limits (exact limits, no margins), the turn radius and
  the curvature cost. It ignores only the steep rule.
- Start it from the goal cell in the goal heading (all headings when the goal heading is free).
- Limit it to the piece's widest corridor (as `piece_field`). Reuse the edge tables'
  `_measure` outcomes where available.
- Return two fields:
  - `field_cell`: per cell, the minimum over headings, which the kernel's `hfield` can take
    today;
  - `field_state`: per `(cell, heading)`.

Why it is admissible and consistent: it is the exact cost-to-go in the lattice with one
constraint removed (the steep rule), so it never exceeds the true cost. The minimum over
headings per cell keeps that.

**Tests.**
- On the existing small fixtures, `field_cell[start]` ≤ the finished exact search's cost, and
  equals it where the steep rule doesn't bind.
- Consistency: for every edge `(c, h) → (c', h')`, the field at `(c, h)` is at most the edge
  cost plus the field at `(c', h')`.

### E0b. How tight, how fast

For every piece of the three D0b cases (15km, 30km, hillside), record:
- **The cost of the route found:** the refined pieces' final cost. For the `time_limit` pieces,
  the best route from a long offline run: the exact search with `field_cell` as `h_field`, up
  to 600 s per piece. Record "none" if still none.
- **h at the start divided by that cost**, for each candidate:
  - today's heuristic;
  - `piece_field` without `SCREEN_SAFETY` and without margins;
  - `field_cell`;
  - `field_state`, recorded only.
- **The field's build time** (`field_s`) against the piece's budget.
- **A replay of each time-limited piece:**
  - with today's budget and `field_cell` as `h_field` (the larger of it and today's);
  - status, expansions, runtime, and whether a route is found;
  - for refined pieces, the cost against today's (it must match within 1e-6: an admissible
    heuristic doesn't change the exact result).

### E0c. Steep-state multiplicity

For each time-limited piece, run today's search for its budget. Then go through its store
(`_Store.keys`):
- states per `(cell, heading)`;
- the share of steep states (`steep > 0`);
- the share of stored states **dominated** by another stored state of the same
  `(cell, heading)`, i.e. one with `g ≤`, `steep ≤` and `recovery ≥`. This is the order
  `goal_state` already uses for "no worse for any continuation".

That share is an upper bound on what E2 could save.

### E0d. Fixed-memory baseline (done in EA)

`memory_limit_mb` is unset, so the limit depends on the memory free at the start. In Part D that
made the 15km cascade end `memory_limit` on some runs and `time_limit` on others. So every
Part E benchmark uses the config copy with `memory_limit_mb = 12000`, and EA's six runs with it
are the baseline. E0 needs no runs of its own here.

E0a–E0c replay the D0b captures. Their coarse routes come from the old 5 km areas, which
doesn't matter for piece-level measurements: a piece's window is local.

### Go / no-go (record the numbers in a "E0 results" section here)

- **E1 (lattice field for pieces):** build if all three hold:
  - median `field_cell` / cost ≥ 0.9 on refined pieces;
  - median `field_s` ≤ 10% of the piece budget;
  - the replay finds a route on at least 3 of the time-limited pieces (15km has 5, 30km 1).
- **E2 (dominance pruning):** build if, on the time-limited pieces, the median dominated share
  of stored states is ≥ 30%.
- **E3 (cascade):** build if E1 is built and, on the 15km cascade band, `field_cell` builds in
  ≤ 10% of `time_limit_s`. Its value at the start against the weighted route's cost (121 498)
  goes in the record.

### E0 results (2026-11-26)

`benchmarks/heuristic_check.py` on the D0b captures, `workers = 1`, cascade off,
`memory_limit_mb = 12000`; 2 h 08 min, peak RSS 11.9 GB
(`.trail-planner/benchmarks/e0-20261126/heuristic-check-20261126-132843.json`). 37 pieces
(15km 15, 30km 4, hillside 18, over both attempts): 25 refined, 9 time-limited (15km 5, 30km 1,
hillside 3), the rest `validation_failed` or `corridor_exhausted`. Every field completed.

**E0b, tightness** (median h at the start ÷ the refined piece's cost, 25 pieces):

| Heuristic | Median | Quartiles |
|---|---|---|
| today (max of lower bound, upsampled pass 1, `piece_field`) | 0.727 | 0.549 / 0.778 |
| `piece_field` alone | 0.708 | |
| relaxed field without `SCREEN_SAFETY` and margins | 0.787 | |
| `field_cell` | **0.981** | 0.728 / 0.991 |
| `field_state` | 0.981 | (no gain over `field_cell`: not worth a per-state `hfield`) |

On the time-limited pieces, `field_cell` ÷ the best known cost is 0.937 (median). `field_cell`
is below `piece_field` somewhere in the corridor on 3 pieces, so E1 would have had to keep both.
No field value exceeds a route's cost except one `field_state` (15km, 21 501 m: 850.21 against
849.77), where the exact search finished on its incumbent, the coarse line re-measured on the
fine data, which is not a lattice route; the exact search proved no lattice route cheaper, as the
field says.

**E0b, speed.** `field_s` median 39.7 s; **median `field_s` ÷ piece budget 0.90** (37 pieces,
range 0.0–2.89; above 1 on 18). Together 1 567 s against 2 159 s of budget. The field bounded at
1.5 × the start's value: median 0.31 of the budget. A complete field pops ~5.4 M states (median)
of ~17 M in the corridor's box.

**E0b, replays** (today's budget, the field's time counted in it): **0 of 9 time-limited
pieces** found a route. On 4 the field used the whole budget, 2 ended `corridor_exhausted` at once
(field inf at the start), and 3 searched 27–48 s without a route; 11 of the 25 refined pieces
became `time_limit` because the field left no time. Where both exact searches finished (10 pieces) the costs are equal (0 mismatches).
Where the replay's exact search finished and today's did not (3 pieces), it is 19–30% cheaper
(2 659.56 against 3 613.39, 3 365.82 against 4 817.10, 4 688.94 against 5 761.25): today kept the
weighted seed. Long runs (exact, `field_cell`, 600 s) on the 9 time-limited pieces: 2 found a
route (15km 20 397 m: 3 178.55 in 285 s; hillside 1 462 m: 2 307.06 in 5 s), 2 were
`corridor_exhausted` at once (the field is inf at the start: no lattice route in the corridor even
without the steep rule, while today's search spent its budget), and 5 still ended `time_limit`
despite h ≈ 0.94 of the cost.

**E0c, steep-state multiplicity** (today's exact search for its budget, 9 time-limited pieces):
steep states 89–99.5% of the store, 6–56 states per (cell, heading) (mean per piece); **median
dominated share 0.874** (range 0.706–0.940), of which dominated by a steep state 0.856. So the
5 long runs above stall on steep-state copies, not on the heuristic.

**E3 record.** 15km cascade band (5.75 m, 60.2 km², 1.82 M cells): `field_cell` built in 59.1 s
(10% of `time_limit_s` = 60 s; complete, 10.6 M states popped); at the start 97 104 against the
weighted route's 121 498 (0.80) and the screen field's 73 446 (0.60); analytic bound 31 950.

**Decisions** (rules as written):
- **E1: no-go.** Tightness passes (0.981 ≥ 0.9) but build time fails (0.90 > 0.1) and the replay
  found 0 of 9 (< 3).
- **E2: go** (0.874 ≥ 0.3).
- **E3: no-go**: it requires E1 (its build time alone, 59.1 s, would pass).

---

## E1. Lattice field as the fine pieces' heuristic (if E0 passes)

In `_search_piece`, the piece heuristic becomes the larger of today's `piece_h` and
`field_cell`, built once per piece within its corridor.
- **Time:** it counts against the piece's budget (`field_s`). It replaces `piece_field` when
  E0 shows `field_cell` ≥ `piece_field` everywhere it reaches; otherwise both are kept.
- **Seed:** the weighted seed (`REFINE_SEED_WEIGHT`) uses the same heuristic.
- **Exact pieces** keep their result: the heuristic is admissible and consistent, so an exact
  piece that finished before finishes with the same cost (tested).
- **Per-state field:** `field_state` would need the kernel to look up `hfield` by
  `(cell, heading)`. Only build it if E0 shows it is much tighter than `field_cell` (median
  ratio ≥ 0.05 higher) at a small cost.

**Tests.**
- A `two_tier` fixture where the coarse line breaks a grade limit on the fine data and
  today's search can't finish in a monkeypatched small budget: with the lattice field it
  finds a route that validates and passes the fine check.
- Exact pieces that finished before give identical routes and costs (existing refinement
  tests unchanged).

## E2. Steep-state dominance pruning (if E0 passes)

In `kernels.astar_chunk`, before pushing a state `(cell, heading, steep, rec)` with cost `g`:
skip it when a stored state of the same `(cell, heading)` has `g' ≤ g`, `steep' ≤ steep` and
`rec' ≥ rec`. The order is the one `goal_state` uses; today's (0, 0) rule is the special case.
- **Exact:** a dominated state can't reach the goal more cheaply under any continuation, so the
  optimal cost is unchanged. Expansions drop.
- **Cost of the check:** it must stay small. Keep, per `(cell, heading)`, a small bounded list
  of the non-dominated `(steep, rec, g)` entries:
  - a separate hash keyed on `cell × n_heading + heading`, with up to `K` entries (e.g. 4);
  - past `K`, fall back to today's behaviour.

  It is charged to the store's memory accounting (`_Store.nbytes`, the DM pool).
- **Parity:** tables and direct measuring must give identical segments, cost and `expanded`,
  and so must the serial and parallel builders.
- **Results:** routes may differ only in ties, at an equal cost. The proof step's optimality
  claim is unchanged, because pruning by dominance keeps every optimal route class.

**Tests.**
- On the steep hillside fixture (`tests/fixtures/steep_hillside_23m.npz`) and the existing
  steep tests, the cost is identical with and without pruning, and `expanded` is lower or
  equal.
- A crafted case where a steep state is dominated by another steep state (not by (0, 0)):
  pruned.

## E3. The same field for the cascade (if E0 passes)

`cascade_route` guides its band search with `screen.fields`, a relaxed field. When the coarse
line fails on the intermediate grid (no incumbent: the D1 ladder runs), use `field_cell` over
the band instead (the larger of the two).
- It is built once and used by every rung, within the cascade's `time_limit_s`.
- Goal on 15km: the exact rung finishes, or proves the weighted route within the budget,
  instead of ending `memory_limit`/`time_limit`.
- Test: the D1 ladder fixture finishes its exact rung with the new field where it didn't
  before.

---

## Part E acceptance

1. Full suite green.
2. **Benchmarks:** all six cases, 600 s warm, `workers = auto`, with the config copy
   (`memory_limit_mb = 12000`, `auto_buffer_factor` as shipped by EA), one at a time, with the
   throughput check first. Report per case:
   - time-limited and `KEPT_BREAKS` pieces;
   - the fine-check outcome and violations of each reported route;
   - cost and status;
   - cascade status/weighted/used;
   - `field_s` in total;
   - peak RSS;
   - wall time.

   Compare all six against EA's baseline runs. Explain every changed route by its cause. Also
   give the overall change against Part D acceptance (EA plus E1–E3 together).
3. **Targets:**
   - fewer time-limited pieces and fewer reported routes failing the fine check on 15km and
     30km;
   - wall time at most ~10% above the baseline on every case;
   - no case newly failing the fine check;
   - no exact piece costlier than before.
4. `AGENTS.md`: the new script in Commands, the heuristic and dominance conventions, and the
   test count.
5. `/code-review high` over the Part E commits; apply confirmed correctness fixes.

### Part E acceptance results (2026-11-26)

Built: EA and E2 (E1 and E3 no-go, see "E0 results"). Suite 211 passed. 600 s warm,
`workers = auto`, `memory_limit_mb = 12000`, throughput 1.25–1.28 M calls/s before each run
(`.trail-planner/benchmarks/acceptance-e-20261126/`, `comparison.json`/`.txt`). Against EA's
baseline (Part D → EA → Part E):

| Case | Wall s | Peak RSS GB | Best route | Status, fine check (violations) | Time-limited / kept-breaks pieces | Cascade (status, weighted, used) |
|---|---|---|---|---|---|---|
| 5km-slocan-valley | 175 → 187 → 180 | 4.1 → 4.1 | 8 583.46, identical | valid, passed | 0 / 0 | valid, no, yes |
| 15km-slocan-valley | 1 371 → 1 374 → **1 035** | 11.1 → 10.9 | 96 809.19 → **97 480.92** | `valid_coarse_only`, failed (107 → **14**) | 8 / 12 → 8 / 11 | memory_limit, yes, no → **valid, no, yes** |
| 30km-north-west | 1 244 → 1 255 → 1 254 | 4.6 → 4.3 | identical (all four) | `valid_coarse_only`, failed (5; 2, 5, 5) | 1 / 1 | skipped |
| hillside-polygon | 772 → 789 → **266** | 6.4 → 3.0 | 36 311.15 → **30 428.52** | valid, passed | 3 / 3 → 2 / 3 | valid, no, no |
| 7km-lidar-edge | 18 → 28 → 27 | 1.8 → 1.7 | identical (all three) | valid, not checked | – | skipped |
| steep_lidar_climb | 1 259 → 680 → **106** | 11.9 → 2.1 | 30 342.85, identical | valid, passed | 0 / 0 | valid, no, yes |

`field_s` in total (the existing `piece_field`; no lattice field was built): 98, 97, 20, 58, 0,
21 s. Peak RSS at most 10.9 GB.

- **Exact pieces unchanged.** In the refinement attempts the two runs share, every piece refined
  without a weighted seed in both has the same own cost (64 pieces over five cases, 0 differences;
  own cost = its composite cost minus the previous accepted piece's).
- **15km: the cascade now finishes.** Its exact search completes (97 676.92, was `memory_limit`
  on the weighted 121 498) and its refined route (1 rejected stretch) beats the coarse route's
  attempt (2 rejected) by `refine_score`, at +0.7% cost but 14 fine-check violations instead of
  107. The coarse route's attempt itself is cheaper (96 809.19 → 94 895.40): piece 979–1 559 m now
  validates and two pieces' exact searches finish where the weighted seed was kept before.
- **hillside: −16%.** The pass-1 re-solve around the rejected stretch (attempt 1, 0 rejected,
  still the winner) now finds 30 428.52 instead of 36 311.15; Part D's +20% from preferring
  0 rejected stretches is +0.5% over the cascade route (30 273.66) now.
- **Speed.** The lattice searches on steep ground expand far fewer states: steep incumbent,
  corridors, proof and cascade 605 → 58 s, hillside 391 → 37 s, 15km 661 → 341 s.
- **Targets.** Wall time ≤ baseline on every case (−0.1% to −84.5%); no case newly fails the fine
  check; no exact piece costlier. Not met: 15km and 30km keep their time-limited pieces (8 and 1)
  and the same number of routes failing the fine check (1 and 4); 15km's violations fall
  107 → 14.
- **Against Part D (EA plus E2):** 5km −0.04% (alignment), 7km +1.4% (CDED resampling, accepted
  in EA), 15km +0.7% with 14 instead of 107 violations, hillside −16%, steep and 30km identical
  routes; wall time down on every case but 7km (18 → 27 s, in EA: its corridor phase 9 → 21 s).

---

## E4. The pieces that still time out (after E2)

**Why.** After Part E, 15km-slocan-valley keeps 8 time-limited fine pieces and
30km-north-west 1, and they are the cause of both cases' fine-check failures. E0 diagnosed the
pieces before E2. Two of its findings need re-checking with pruning on:
- 2 of 9 pieces had no lattice route in their corridor at all (the field was infinite at the
  start), yet today's search spent its whole budget before the corridor could widen;
- the field bounded at 1.5 × its start value cost a median 0.31 of the piece budget, and the
  full field was too slow (0.90). With E2 the searches it guides are far smaller, so the bounded
  field may now pay where it did not before.

E2 also made edge-table builds a larger share of a fine search (evidence window: 11.5 of 20 s,
was 6.5 s), which matters for Part C.

### E4a. Measure (no change to `find_routes`)

Extend `benchmarks/heuristic_check.py` (or `refine_failures.py`'s capture) so that:
- **Captures** come from the Part E acceptance runs (`.trail-planner/benchmarks/acceptance-e-20261126/`)
  for 15km-slocan-valley, 30km-north-west and hillside-polygon, and hold both refinement
  inputs: the coarse route and, where the cascade ran, its unrefined route. The coarse phase
  and the cascade run once per case at capture; replays never re-run them.
- **Every piece of both attempts is replayed** at `workers = 1` with today's budget (as E0 did;
  report also which pieces were time-limited in the acceptance run at `workers = auto`).

Per piece, record:
1. **today** (E2 on): status, cost, expanded, pruned, runtime, and the edge-table build time
   and its share of the runtime;
2. **reachable**: whether any lattice route joins the piece's start and goal inside its corridor,
   ignoring the steep rule and costs (a flood over `(cell, heading)` on the primitive library with
   `_measure`'s `ok`, using edge tables where they exist), and the check's time. Ignoring the
   steep rule only relaxes the problem, so "unreachable" is proof that no route exists there;
   compare it with `field_cell` being infinite at the start on the same pieces;
3. **bounded field + E2**: today's budget with `lattice_field` bounded at 1.5 × its start value as
   the heuristic (max with today's), the field's time counted in the budget: status, cost,
   runtime;
4. **long** (600 s, E2 on, today's heuristic): status, cost, and the time it found its route.

Also record, over all replayed pieces, the total edge-table build time against the total
search time (Part C's input).

Write an "E4 results" section here with the numbers and the decisions below, and commit.

### E4 go / no-go (each independent)

- **E4b, unreachable corridors fail fast.** Build if at least one time-limited piece is
  unreachable in its corridor **and** the reachability check costs at most 5% of the piece
  budget (median over all pieces). `_search_piece` runs the check before the search; an
  unreachable corridor ends that attempt as `corridor_exhausted` at once, so the existing
  widening through `REFINE_CORRIDOR_MULTIPLIERS` gets the time left. The check never changes a
  reachable piece's search (same cost and `expanded`; tested), and an unreachable verdict must
  agree with a full search ending `corridor_exhausted` on a small fixture (tested). Record the
  check's time in the piece record (`reach_s`) and its outcome.
- **E4c, bounded lattice field (E1 with a bound).** Build if, with the field's time counted,
  it solves at least a third of the time-limited pieces that today's replay does not, **no**
  piece that today's replay refines becomes time-limited or costlier, and exact costs agree
  where both finish. The heuristic is `max(today's, bounded field_cell)` in `_search_piece`; the
  bound is a module constant; `field_s` includes it.
- **Budget (report only).** List the pieces that the long run solves but today's budget does
  not, with the time each needed. Whether to give stuck pieces more time is a policy decision
  for the user: no change in E4.
- **Part C input (report only):** the edge-table build share.

If neither E4b nor E4c passes, stop after the E4 results commit and report.

### E4 results (2026-11-26)

`benchmarks/heuristic_check.py --e4`, one case at a time, throughput 1.25–1.26 M calls/s before each
(`.trail-planner/benchmarks/e4-20261126/`: captures in `captures/`, per case `heuristic-check-e4-*.json`,
merged `e4-summary-20261126-213443.json`). 15km 1 h 29 min (peak RSS 6.0 GB), 30km 19 min (4.4 GB),
hillside 32 min (8.6 GB).

- **Captures match Part E acceptance.** The coarse costs equal the saved proof/corridor costs, and the cascade
  records equal the saved ones (15km 97 676.92, hillside 29 056.82, 30km skipped). At `workers = 1` the replayed
  attempts cost what acceptance's did on hillside (30 273.66, 30 282.20, 30 428.52), 30km (106 696.52,
  108 373.52) and the 15km cascade attempt (97 480.92); 15km's coarse attempt 94 877.20 (acceptance 94 895.40).
- **68 pieces** (15km 36, 30km 4, hillside 28), 10 time-limited at `workers = 1`. Acceptance at
  `workers = auto` had the same 10 plus 15km 20 397–21 501 m, which `workers = 1` refines exactly in 89 s of its
  108 s.

**Why the time-limited pieces are stuck.** "Flood" is `search.reachable` (no steep rule, no costs) in the ×1 and
×2 corridors; "long" is today's exact search for 600 s, widening when a corridor is exhausted.

| Case | Attempt: piece (m) | Budget s | Flood ×1 / ×2 | Long: ×1 / ×2 | Why |
|---|---|---|---|---|---|
| 15km | cascade: 18 210–18 711 | 40 | reachable / reachable | exhausted 75 s / exhausted 166 s | no route in either corridor |
| 15km | cascade: 19 686–20 175 | 46 | reachable / reachable | exhausted 39 / 122 | no route in either |
| 15km | cascade: 21 146–21 638 | 56 | reachable / reachable | exhausted 105 / 259 | no route in either |
| 15km | 0: 496–979 | 30 | reachable / reachable | exhausted 293 / time_limit at 600 | no route in ×1; ×2 stuck at 600 s |
| 15km | 0: 16 570–17 070 | 35 | reachable / reachable | exhausted 168 / time_limit | no route in ×1; ×2 stuck |
| 15km | 0: 17 070–17 669 | 41 | **unreachable (13.5 s) / unreachable (41.9 s)** | exhausted 246 / time_limit | no lattice route in either |
| 15km | 0: 18 356–19 054 | 55 | **unreachable (5.7 s) / unreachable (26.8 s)** | exhausted 133 / time_limit | no lattice route in either |
| 30km | 0: 597–817 | 109 | reachable / reachable | exhausted 150 / time_limit | no route in ×1; ×2 stuck |
| hillside | 0: 1 945–2 431 | 92 | reachable / reachable | exhausted 109 / 230 | no route in either |
| hillside | 0: 2 431–2 912 | 90 | reachable / reachable | exhausted 73 / 221 | no route in either |

- **None of the ten has a route in its corridor.** The exhausted runs had no incumbent, so they prove it
  whatever the heuristic. Today's search spends the whole budget exhausting ×1, which takes 39–293 s
  (1.3–9.8× the budget) even with E2. In ×2, 7 have no route either (5 by the long run, 2 more by the flood) and
  3 are still searching at 600 s. More time does not refine any of them.
- **The flood sees 2 of the 10.** The other 8 are reachable once the steep rule is dropped, so it is the steep
  rule that blocks them.
- **Flood.** 0 contradictions: no unreachable verdict where any search (today's, bounded or long) found a lattice
  route. The bounded field is infinite at the start exactly where the ×2 flood says unreachable (0
  disagreements). Check time: median 0.019 s (median over all pieces 0.04% of the budget; ×2 counted only after
  an unreachable ×1), at most 1.0 s on reachable pieces, 5.7–41.9 s per corridor on the unreachable ones (55 s
  for ×1 + ×2 on 17 070–17 669 m, more than its 41 s budget). Hillside's cascade piece 3 782–4 276 m (today
  `corridor_exhausted` after 69 s) is unreachable in 0.8 s / 4.0 s.
- **Bounded field (E4c).** It solves 0 of the 10. It turns 3 refined pieces into `time_limit`: 15km 19 054–19 644
  and 20 397–21 501, and hillside attempt 1 477–968 m. There the field takes 60, 78 and 32 s of budgets of 46,
  108 and 33 s. It made no piece costlier, and the 50 pieces where both exact searches finished have equal costs.
  Median `field_s` is 0.15 of the budget.
- **Budget (report only).** The long run finds a route that today's budget misses only where today's piece had
  a seed route:
  - 15km 979–1 559 m: today `validation_failed` (3 556.21; refined at acceptance), exact 2 632.93 in 42 s against
    a 35 s budget;
  - 15km 19 054–19 644 m: today the weighted seed 5 137.31, exact 3 752.94 (−27%) in 70 s against 46 s.

  No time-limited piece gets a route with 600 s.
- **Edge-table build share (Part C input).** 324 of 1 227 s of today's piece-search time overall (0.26), all of
  it on hillside: there it is 324 of 529 s (0.61, serial builds at `workers = 1`), and 276 of 667 s in its long
  runs. 15km and 30km (`reasonably_fit`, 5 m turn radius) never use tables: at 2.09 m and 2.875 m their wide turns
  have 94 and 66 sub-steps, over the 64 steep bits, so every edge is measured directly.

**Decisions** (rules as written):
- **E4b: go.** 2 time-limited pieces are unreachable in their corridor (≥ 1), and the check's median is 0.04% of
  the budget (≤ 5%). The expected gain is small: 18 356–19 054 m ends after ~33 s (5.7 + 26.8) instead of 52 s;
  17 070–17 669 m keeps `time_limit`, because ×2's check needs 41.9 s of the 27 s left. The time saved goes to
  later pieces.
- **E4c: no-go.** 0 of 10 solved (< 1/3), and 3 refined pieces lost.
- **Budget:** no change, as planned. A larger budget would not refine any time-limited piece. It would improve the
  two seed-route pieces above, which need 42 s and 70 s against budgets of 35 s and 46 s.
- **Part C:** a faster table builder helps only searches that use tables (hillside-type: `advanced`, 3 m radius).
  Today the stuck pieces on 15km and 30km cannot use tables at all; their limit is exhausting a corridor that has
  no route. A GPU builder would not help them. Tables for them would first need more than 64 sub-steps per
  primitive.
- **Not in E4 (finding).** What would end all ten early is a check that keeps the steep rule but drops costs: a
  costless search over (cell, heading, steep, recovery) that prunes by the (steep, recovery) order alone.

**E4b built** (`planner.REFINE_REACH_CHECK`). The check runs before each corridor's seed and exact search, for
pieces without an incumbent and without a seed route from a narrower corridor. A ruled-out corridor is
`corridor_exhausted` at once; `reach` (status per corridor) and `reach_s` are recorded in the piece record. Suite
219 passed.

Evidence: 15km's refinement replayed at `workers = 1` from the E4a capture with the check on
(`e4-20261126/e4b-replay-15km.json`, script `scripts/e4b_replay.py`), compared search by search with E4a's
"today":
- every search that finished in E4a finishes identically (status, expanded, cost), on all 32 pieces the check
  passed or did not run;
- the attempts cost the same (97 480.92, 94 877.20);
- 18 356–19 054 m ends `corridor_exhausted` after 35 s (check 31.7 s) instead of `time_limit` after 52 s. The time
  saved raises the budgets of the 5 later pieces by 3–9 s, and attempt 0 takes 425 s instead of 444 s;
- 17 070–17 669 m stays `time_limit`: ×1 is ruled out in 13.5 s, and ×2's check runs out of time;
- the 3 pieces that today's search already ended at once (infinite field at the start) are ruled out in 0.02–0.04 s.

### E4 acceptance (only if something was built)

As Part E acceptance: all six cases, 600 s warm, `workers = auto`, the `memory_limit_mb = 12000`
config copy, the throughput check before each run, against the Part E acceptance results.
Targets: fewer time-limited pieces and fewer fine-check violations on 15km and 30km; wall time
at most ~10% above Part E's on every case; no case newly failing the fine check; no exact piece
costlier. Then `/code-review high` over the E4 commits, applying confirmed correctness fixes.

### E4 acceptance results (2026-11-26)

Built: E4b (E4c no-go). Suite 219 passed. 600 s, `workers = auto`, `memory_limit_mb = 12000`, warm caches,
throughput 1.27–1.31 M calls/s before each run (`.trail-planner/benchmarks/e4-20261126/acceptance/`,
`comparison.json`/`.txt`, scripts in `scripts/`). Against Part E acceptance:

| Case | Wall s | Peak RSS GB | Best route | Status, fine check (violations) | Time-limited / kept-breaks pieces | Ruled out by the check | `reach_s` total |
|---|---|---|---|---|---|---|---|
| 5km-slocan-valley | 180 → 175 (−3.0%) | 4.1 → 4.2 | identical (both routes) | valid, passed | 0 / 0 | 0 | 35.5 |
| 15km-slocan-valley | 1 035 → 997 (−3.7%) | 10.9 → 10.9 | identical | `valid_coarse_only`, failed (14) | 8 / 11 → **6 / 10** | 5 | 99.2 |
| 30km-north-west | 1 254 → 1 233 (−1.6%) | 4.3 → 4.3 | identical (all four) | `valid_coarse_only`, failed (5; 2, 5, 5) | 1 / 1 | 0 | 0.7 |
| hillside-polygon | 266 → **206 (−22.6%)** | 3.0 → 4.3 | identical | valid, passed | 2 / 3 | 1 | 49.4 |
| 7km-lidar-edge | 27 → 26 (−3.1%) | 1.7 → 1.7 | identical (all three) | valid, not checked | – | – | 0 |
| steep_lidar_climb | 106 → 102 (−3.8%) | 2.1 → 2.2 | identical | valid, passed | 0 / 0 | 0 | 27.0 |

- **Every reported route is identical**, and so is every exact piece's own cost: 65 pieces were refined by exact
  searches in both runs, 0 are costlier and 0 cheaper.
- **15km: 8 → 6 time-limited pieces, but none of them is on the reported route.** Both changes are in the coarse
  route's attempt, which loses to the cascade attempt as before:
  - 18 356–19 054 m is ruled out in both corridors (36.5 s) instead of timing out at 50 s;
  - 20 397–21 501 m now finishes, refined, after 104.6 s (Part E: `time_limit` after 104.6 s). It is later in
    the same stretch, so its live budget gains the time saved.
  Five pieces in all are ruled out: the 3 that today's search already ended at once, 18 356–19 054 m, and ×1 of
  17 070–17 669 m, whose ×2 check runs out of time, so it stays `time_limit`. The violations stay at 14, because
  the cascade route (1 rejected stretch) still wins.
- **Hillside −22.6%.** The cascade piece 3 782–4 276 m is ruled out at once (`reach_s` 9.2 s, both corridors).
  Part E's search took 69 s to exhaust it. Refinement phase 223 → 167 s.
- **30km unchanged.** Its one time-limited piece is reachable without the steep rule, so the check passes it.
- **Check time on reachable pieces.** The first check of each parallel stretch takes 2–7 s of wall time. A
  diagnostic (`e4-20261126/reach-diag-15km.json`) shows 0.3–0.8 s of it is the thread's own CPU: the lanes start
  together and wait on the GIL during their Python set-up. Later checks take 0.02–0.3 s. This is where 5km's and
  steep's 35.5 s and 27.0 s come from; their walls still fell.
- **Peak RSS.** Hillside's refinement phase peaks at 4.3 GB (Part E 3.0 GB). The flood's arrays (13 bytes per
  (cell, heading) state of the corridor's box: ≥ 185 MB per check there, one check per lane) are not charged to the
  search memory pool. Peak RSS stays at most 10.9 GB.
- **Targets.**
  - Met: wall time ≤ Part E's on every case; no case newly fails the fine check; no exact piece is costlier;
    fewer time-limited pieces on 15km (8 → 6).
  - Not met: 30km's time-limited pieces (1) and the fine-check violations of 15km (14) and 30km (5, 2, 5, 5). The
    pieces behind them have no route in their corridor, as E4a showed, so neither a faster search nor a check that
    drops the steep rule can refine them. That leaves a re-solve that avoids them, or the steep-aware check above,
    which would end them early.

**Review fixes (`/code-review high`, 7 findings, all applied).**
- The flood's heap grows from `search.REACH_HEAP`, and its arrays stay within a quarter of the memory limit or
  the pool's share; otherwise it gives no verdict.
- The check gets at most `planner.REFINE_REACH_SHARE` (0.5) of the piece's time left.
- A box of 2^31 or more states gives no verdict instead of raising.
- start = goal counts as reached.
- Three bookkeeping fixes in `heuristic_check.py --e4`.

Suite 221 passed. Re-runs (`e4-20261126/review/`, throughput 1.28–1.31 M calls/s):
- **15km replay at `workers = 1`.** Finished searches identical, same attempt costs. With the time cap, 18 356–19 054 m
  is `time_limit` again: ×2's check would need 26.8 s of the ~23 s it may now use. So E4b's 17 s saving there is
  gone.
- **15km at 600 s, `workers = auto`.**
  - 974 s (Part E 1 035 s), peak RSS 11.3 GB.
  - Reported route identical (97 480.92, 14 violations).
  - 7 time-limited pieces (Part E 8): 20 397–21 501 m still refines.
  - Exact pieces: 21 compared with Part E, 0 costlier.
  - The losing coarse-route attempt now costs 95 163.01 (Part E 94 895.40): that refined piece replaces a coarse
    line that breaks a limit on the LiDAR.
- **Hillside at 600 s, `workers = auto`.**
  - 212 s (Part E 266 s), route identical.
  - Refinement-phase peak 3.9 GB (4.3 GB before the fix; Part E 3.0 GB).
  - Exact pieces: 22 compared, 0 costlier.

---

## E5. Edge tables for primitives of more than 64 sub-steps

**Why.** E4a found that 15km-slocan-valley's and 30km-north-west's fine pieces
(`reasonably_fit`, 5 m turn radius, on 2.09 m and 2.875 m grids) never use edge tables: their
widest turns have 94 and 66 sub-steps. A table entry holds one `uint64` of steep bits
(`kernels.STEEP_BITS = 64`), so `search` turns tables off ("primitives have more than 64
sub-steps") and measures every edge directly. In B1b, tables ran about 2.8× faster than direct
measuring on the evidence window (parallel builds). The default profile's fine searches, and
the three pieces still searching the ×2 corridor at 600 s, run without that speed-up. Part C's
GPU builder would not help these cases either until tables exist for them.

**Change.**
- Steep bits become `n_words = ceil(max sub-steps / 64)` `uint64` words per (cell, edge):
  `t_bits` gains a word axis, `_build_cells` writes bit `j` to word `j // 64`, and
  `astar_chunk`'s steep update reads it from there. `n_words = 1` must give today's code path
  and tables bit for bit.
- `EDGE_ENTRY_BYTES` becomes per-library (`1 + 8 + 8 × n_words`), used everywhere the pool sizes
  or charges table memory (`_EdgeTables` slots, `nbytes`, the memory pool, `EDGE_TABLE_MAX_MB`).
- The 64-sub-step gate in `search` is removed; keep any other gate, and check that libraries
  this large still fit `EDGE_INDEX_LIMIT`.
- `kernels.build_tiles` and `build_tiles_serial` keep sharing `_build_cells`.

**Tests.**
- Tables and direct measuring give identical segments, cost and `expanded` on a library with
  more than 64 sub-steps (a fixture with a 5 m radius on a ~2 m grid) and on one with more than
  128, serial and parallel builds alike; serial and parallel tables equal bit for bit.
- Existing parity tests unchanged.

**Measure first, then keep or drop.** `benchmarks/measure_throughput.py` on the evidence window
with `--profile reasonably_fit --resolution 2.09` (add whatever option it needs), direct
against tables (serial and parallel), 20 s and 60 s searches: expansions per second including
builds, build time per tile, table MB per tile.
- **Keep** if tables give at least 1.3× direct's expansions per second (builds included) at
  60 s with `workers = auto`, and at least break even at 20 s.
- **Otherwise drop it:** record the numbers in an "E5 results" section, keep the tests only if
  the code stays, revert the change, commit the results, and go on to E6.

**Acceptance (if kept).** All six cases, 600 s warm, `workers = auto`, the
`memory_limit_mb = 12000` config copy, the throughput check before each, against E4's review
re-runs (15km, hillside) and E4 acceptance (others).
- Exact pieces: none costlier, none cheaper (same searches, faster).
- Expected: refinement time down on 15km and 30km; pieces that timed out may now finish (report
  each with its cost).
- Stop conditions as before: wall time more than ~10% above on any case, a case newly failing
  the fine check, peak RSS above ~18 GB.

Write an "E5 results" section and commit.

### E5 results (2026-11-27)

Built (commit d490291): `kernels.steep_words(e_len)` words of steep bits per entry (`t_bits[entry, j // 64]`), entry size
`search.edge_entry_bytes(words)` = 9 + 8 × words bytes for the pool's slots, cap and charge, the 64-sub-step gate removed,
`edge_tables.steep_words` in the record. Tests: two `_table_cases` past one word (`wide_turns_2m`: 5 m radius on 2 m, 99
sub-steps, 2 words; `wide_turns_1m`: 5 m on 1 m, 198, 4 words; the steep rule binds on both), each through the
tables-vs-direct parity test (tiles 64 and 8), the serial-vs-parallel bit-for-bit test (every word holds set bits) and
the one-and-many-threads test, plus a sizing test. Suite 231 passed, 1 skipped. Results in
`.trail-planner/benchmarks/e5-20261127/` (throughput check 1.27–1.31 M calls/s before every run).

**Throughput** (`measure_throughput.py`, evidence window, `--profile reasonably_fit --resolution 2.09`, so 5 m radius:
176 edges, 95 samples at most, 2 words, 17.19 MB per tile; `e5/final/`):

| Backend | Build s/tile | 20 s: direct → tables, exp/s | 60 s: direct → tables, exp/s |
|---|---|---|---|
| parallel (15 threads, `workers = auto`) | 0.083 | 54 786 → 200 079 (**3.65×**) | 55 912 → 209 159 (**3.74×**) |
| serial | 0.776 | 55 100 → 110 349 (2.00×) | 55 577 → 112 258 (2.02×) |

A first version that wrote the bits word by word into the table (`first/`) gave the same search rates but built one-word
tiles 2.5% slower than before; the committed builder keeps a local word and stores it once (one store with one word, as
before). On the one-word library (`advanced`, 3 m) the A/B against the pre-E5 code (`onebit/`) is within noise:
build 0.0683–0.069 → 0.0682–0.0684 s/tile, table search 152 949–154 496 → 150 900–152 064 exp/s.

**Decision: keep** (3.74× ≥ 1.3× at 60 s, 3.65× at 20 s).

**Acceptance** (600 s, warm, `workers = auto`, `memory_limit_mb = 12000`; `acceptance/comparison.json`/`.txt`; against
E4's review re-runs for 15km and hillside and E4 acceptance for the others). "Build share" is the edge-table build time
over the search time of the refinement searches (logged per search; the baseline runs did not log it):

| Case | Wall s | Refinement s | Peak RSS GB | Best route | Fine check (violations) | Time-limited / kept-breaks pieces | Build share |
|---|---|---|---|---|---|---|---|
| 5km-slocan-valley | 175 → 185 (**+5.9%**) | 103 → 114 | 4.2 → 4.1 | identical (both) | passed | 0 / 0 | 315 / 447 s (0.70) |
| 15km-slocan-valley | 974 → **839 (−13.9%)** | 603 → 464 | 11.3 → 10.6 | identical | failed (14) | 7 / 10 → 7 / 10 | 406 / 747 s (0.54) |
| 30km-north-west | 1 233 → 1 231 (−0.2%) | 972 → 968 | 4.3 → 4.3 | identical (all four) | failed (5; 2, 5, 5) | 1 / 1 | 97 / 964 s (0.10) |
| hillside-polygon | 212 → 209 (−1.4%) | 170 → 170 | 3.9 → 4.3 | identical | passed | 2 / 3 | 296 / 558 s (0.53) |
| 7km-lidar-edge | 26 → 26 (−1.2%) | – | 1.7 → 1.7 | identical (all three) | not checked | – | – |
| steep_lidar_climb | 102 → 101 (−0.5%) | 44 → 44 | 2.2 → 2.2 | identical | passed | 0 / 0 | 78 / 129 s (0.60) |

- **Exact pieces unchanged:** 67 pieces refined by exact searches in both runs (5km 11, 15km 23, 30km 1, hillside 22,
  steep 10), 0 costlier and 0 cheaper. Every refinement search of 5km, 15km and 30km now uses tables (two words on the
  `reasonably_fit` grids).
- **15km's refinement is 139 s faster**, but the same 7 pieces time out and the reported route is the same: E4a showed
  they have no route in their corridor, so a faster search only reaches the same end sooner where the budget allows.
- **No time-limited piece finishes.** Two pieces search further: 30km's best route, 597–817 m, now exhausts its ×1
  corridor within the budget (E4a needed 150 s against 109 s) and times out in ×2 (status unchanged, `corridor_multiplier`
  1 → 2); 30km's third route, 2 225–2 317 m, `time_limit` after 2 s → `corridor_exhausted` after 33 s. Both stay kept
  coarse; the routes are identical.
- **5km +5.9%.** Its 24 short refinement searches (127 to 400 k expansions, 4–35 s) now build two-word tiles, on about
  one thread each while 12 lanes run: a 127-expansion search took 10.6 s, 10.2 s of it building. Measuring directly they
  took 2–9 s. Within the 10% rule. A gate that builds tables only once a search has run for a while would recover it (not
  built; see Part C below).
- Stop conditions: none (largest wall increase +5.9%, peak RSS ≤ 10.6 GB, no case newly failing the fine check).

---

## E6. Routes around stretches with no fine route

**Why.** E4a showed that none of the ten time-limited pieces has a valid route on the LiDAR in
its ×1 corridor: 8 are blocked by the steep rule, 2 even without it. In the ×2 corridor 7 have
none, and 3 were still searching at 600 s. So 15km's 14 and 30km's 5 fine-check violations
cannot be fixed by searching the same corridors better; the route must go elsewhere there.

`refine_with_retries` already re-solves pass 1 around rejected stretches, up to
`MAX_REFINE_RETRIES` (2) times, each with a fresh `time_limit_s` for the coarse solve but within
the one refinement deadline. Two things in it may explain why that does not help:
- it blocks only the coarse cells under the rejected pieces' own line, so the re-solved route
  can move one coarse cell over (23 m) and meet the same terrain;
- it runs for the coarse route's attempt only. When the cascade attempt wins (15km), its
  rejected stretch is never re-solved.

### E6a. Diagnose (no change to `find_routes`)

On E5's code (or E4's if E5 was dropped), from captures of 15km-slocan-valley and
30km-north-west (and hillside-polygon as a control), for each attempt:
1. each re-solve: whether it ran, the refinement time left when it started, the pass-1 time,
   how far the re-solved route moves from each blocked stretch (largest and median offset), and
   whether the new route's stretch there is rejected again, and why (no route in the corridor,
   time limit, or validation);
2. for each rejected stretch on the reported route (cascade or coarse attempt): the fine-data
   reachability of the wider area around it (the flood, with and without the steep rule) in
   growing corridors (×2, ×4, ×8 of `corridor_width_m`) between transition points further out
   (up to ~2 km either side), to tell "a fine route exists a little further away" from "no fine
   route crosses this part of the valley under this profile";
3. where a fine route exists in (2), whether a pass-1 re-solve with a **band** blocked (every
   coarse cell within the proven-empty corridor of the rejected pieces, i.e. the widest corridor
   that ended `corridor_exhausted` or was ruled out by the flood) moves the route there, and the
   refined result: rejected stretches, cost, time;
4. the same for the cascade attempt: re-run the cascade with that band blocked (its own
   `time_limit_s`), then refine.

Write an "E6 results" section with a table per rejected stretch, and commit.

### E6 go / no-go (each independent)

- **E6b, block the proven-empty band in the coarse re-solves.** Build if, in (3), it removes at
  least one rejected stretch from 15km's or 30km's reported route (or the attempt that would then
  win), with no other stretch newly rejected and the extra time within the refinement budget.
  Only cells inside a corridor the fine search or flood *proved* empty are blocked; a corridor
  that only timed out keeps today's line block. The re-solve records `blocked_band_m`.
- **E6c, re-solve the cascade route too.** Build if (4) removes a rejected stretch from 15km's
  reported route that E6b alone does not, within one extra `time_limit_s`. The budget rule in
  `AGENTS.md` ("up to … per profile") is updated with it.
- **No fine route in the area (report only).** Where (2) shows no fine route crosses the area
  under the profile even far out, nothing in E6 changes it. Report it with what the user could
  do (a harder profile, different endpoints, or accepting `valid_coarse_only`); whether to
  escalate the profile on fine-data blockage is the user's decision.

If neither passes, stop after the E6 results commit and report.

### E6 results (2026-11-27)

`benchmarks/reroute_check.py` on E5's code (`.trail-planner/benchmarks/e6-20261127/`, throughput 1.28–1.29 M calls/s
before each run). It works from the E4 captures, whose coarse costs and cascade records match the E5 acceptance runs
exactly, so the coarse phase and the cascade did not run again. It replays the best route's refinement at the saved
settings (`workers = auto`); the replay reproduces E5 acceptance's attempt costs and rejected counts on all three cases.
Then:
- probes around each run of rejected pieces (`e6a/`, 15km 44 min, 30km 15 min, hillside 11 min): the flood and a
  weight-10 search with the steep rule, 120 s each, widest corridor first;
- the band re-solves and the banded cascade in three modes (`e6a/bands/`; 15km 36 min). The modes are `proven` (E6b's
  rule), `proven_x1` (×1 bands on proven pieces only, so still only proven cells) and `x1_all` (an upper bound: ×1 for
  every rejected piece).

Peak RSS ≤ 4.6 GB.

**Why today's re-solves do not avoid them.**
- **15km, coarse attempt.** Blocking the coarse cells under the 6 rejected pieces leaves pass 1 no route: the re-solve
  ends `corridor_exhausted` after 7.7 s (464 s of refinement left), so there is never an attempt 1. It is not the band's
  width: the route's screen band (103.6 km²) reaches 146–452 m on either side of the blocked line. On the 23 m lattice
  under the steep rule, those climbs (0.5–1.0 km and 16.6–20.4 km) have no other line once the coarse one is closed.
- **15km, cascade attempt (reported).** Never re-solved (by design today).
- **30km.** The re-solve (line block, 8 cells) moves the route 41 m (median; 39–46 m). Its LiDAR stretch, 0–1 260 m, then
  has no transition point within 0.5 m / 2%, so it is never checked (`no_transition`) and loses to attempt 0 on
  `refine_score` (0 rejected but 1 unmeasured, against 1 rejected).
- **Hillside (control).** The re-solve moves the route 50 m and every piece of attempt 1 refines (0 rejected, as in the
  saved runs).

**Per rejected stretch.** "Probe" is between transitions 0, 1 and 2 km further out, in ×2/×4/×8 corridors (±1/2/4 km):
- "route": the steep-rule search found one;
- "none": the flood or an exhausted search proved there is none;
- "unknown": 120 s without a verdict;
- "no transition": no vertex inside the LiDAR within 500 m of the target agrees with the seam tolerances.

| Case: attempt | Rejected region (m) | Pieces (status, proven ×) | Probe +0 | Probe +1 km | Probe +2 km | E6b band re-solve | E6c banded cascade |
|---|---|---|---|---|---|---|---|
| 15km: cascade (reported) | 18 210–18 711 | time_limit (–) | unknown | no transition (stretch starts 17 715) | no transition | – | no route in 600 s (all modes) |
| 15km: cascade (reported) | 19 197–20 175 | exhausted (×2), time_limit (–) | **none** (×8, even without the steep rule) | unknown (18 184–21 193) | no transition | – | (same run) |
| 15km: cascade (reported) | 21 146–21 638 | time_limit (–) | unknown | **route** in ×2 (20 142–22 643) | route in ×2 (19 133–23 661) | – | (same run) |
| 15km: coarse 0 | 496–979 | time_limit (–) | unknown | unknown (0–2 224) | no transition | no route, 0–7 s (all modes) | – |
| 15km: coarse 0 | 16 570–19 054 | 4 pieces: time_limit (–, ×1, ×1), exhausted (×2) | **none** in ×4, unknown in ×8 | no transition | no transition | (same run) | – |
| 15km: coarse 0 | 19 644–20 397 | exhausted (×2) | **none** (×8) | **route** in ×2 (18 356–21 501) | none (17 317–22 403 includes 17 669–18 356) | (same run) | – |
| 30km: coarse 0 (reported) | 597–817 | time_limit (×1) | unknown | unknown (0–1 957) | no transition (stretch ends 1 260) | no route, 0.5 s (all modes) | – (cascade skipped) |
| hillside: cascade | 3 782–4 276 | exhausted (×2) | none (×8) | route in ×2 (2 776–4 644) | route in ×2 | – | infeasible at once (all modes) |
| hillside: coarse 0 | 1 945–2 912 | 2 × time_limit (–) | unknown | route in ×2 (909–3 943) | route in ×2 | proven modes = today (nothing proven): fixed; `x1_all`: no route | – |

- **Banded re-solves.** E6b's band blocks a piece's ±500 m or ±1 km. A line block alone already disconnects 15km's pass 1,
  so every mode ends `corridor_exhausted` there (0–7 s). On 30km the screen band is only 23–49 m to either side at the
  piece, so the ±500 m band closes it (0.5 s). On hillside, `x1_all`'s ±500 m bands close the 4 km² polygon.
- **Banded cascade.** On 15km it blocks 38 k–118 k intermediate cells. The coarse line no longer holds, so the ladder
  starts at weight 10 and finds no route in 376–447 M expansions (590 s, `time_limit`). On hillside the relaxed fields
  no longer join the endpoints.
- **Fine routes further out.** Where a route exists, it lies between transitions about 1 km further along the same
  route, inside the ×2 corridor: 15km 21 146–21 638 and 19 644–20 397, and both hillside regions. The weight-10 search
  finds it in 2–6 s (15–123 k expansions). In the narrower span it is unknown or none. So these pieces fail because of
  where they start and end (their transition vertices, fixed headings and steep states), not because the valley has no
  line. Elsewhere either no fine route exists near the line (15km 19 197–20 175 and 16 570–19 054: none even without the
  steep rule), or no transition exists further out because the LiDAR stretch ends (15km 18 210–18 711; 30km beyond
  1 260 m).

**Decisions** (rules as written):
- **E6b: no-go.** In (3) no band re-solve removes a rejected stretch from 15km's or 30km's reported route, or from the
  attempt that would win: every re-solve ends without a route.
- **E6c: no-go.** In (4) the banded cascade finds no route on 15km within its `time_limit_s`.
- **No fine route in the area (report only).** 15km's reported stretch keeps 19 197–20 175 m, which has no lattice
  route even without the steep rule within ±4 km between its transitions, and 18 210–18 711 m, which has no transition
  further out. The third region has a route 1 km out, but with only that one fixed the stretch would still be rejected.
  30km's 597–817 m: ×1 is proven empty (E5), and further
  out is unknown, or ends at the LiDAR edge. What the user could do there:
  - a harder profile (escalation on fine-data blockage is the user's decision; not built);
  - different endpoints;
  - accepting `valid_coarse_only`.
- **Not in E6 (finding).** Routes exist 1 km out for 4 of the 9 probed regions (2 of the 7 on 15km and 30km, both on
  hillside). What would use them is a **longer piece**: when a piece is rejected and its neighbours refined, search it again merged with them, between
  transitions ~1 km further out, in place of the failed piece. It needs no pass-1 re-solve and no profile change. It is
  not E6b or E6c, so it is not built.
  - Measured: route existence only, by a weight-10 search. Its cost, the exact search's time and composite validation are
    not measured.
  - Needed before building it: an E7a measurement (exact search with the merged span's budget, `describe_route`
    acceptance, violations before and after).

**Part C after E6 (recommendation).**
- **Which cases build tables.** With E5, every fine search builds tables, including 15km's and 30km's
  `reasonably_fit` pieces (two words). Before E5 those two cases built none.
- **Build share of the refinement searches' time** (E5 acceptance):

  | Case | Build share | Before E5 (E4a, `workers = 1`) |
  |---|---|---|
  | 5km | 0.70 | |
  | 15km | 0.54 | 0 |
  | 30km | 0.10 | 0 |
  | hillside | 0.53 | 0.61 |
  | steep | 0.60 | |

- **Is the CPU builder still the limit?** For parallel refinement lanes, yes. Each lane builds on about one thread
  (0.78 s per two-word tile), and short pieces spend most of their time building. 5km's +5.9% is this: a 127-expansion
  search spent 10.2 of 10.6 s building. For one search on 15 threads, no: builds are 0.083 s per tile, and the A* lookup
  loop (about 200 k exp/s) is the cap.
- **What Part C can and cannot do.** A GPU builder would mainly speed up refinement. The bound is the build share times
  the refinement's share of wall time: about 0.54 × 464 / 839 ≈ 30% on 15km, and ≤ 8% on 30km. It would not change any
  reported route: none of the remaining rejected pieces fails for lack of search speed (E4a, E6a).
- **Recommendation.** Keep Part C a run-time item and make its first step a CPU one: build tables only once a search has
  measured directly for a short time or number of expansions. That recovers the small-search overhead (5km), with no
  hardware dependency. Do the GPU builder only if wall time on long refinements still matters after that, scoped to the
  refinement lanes. For route quality, the next step is the longer-piece measurement (E7a) above, not Part C.

### E6 acceptance (only if something was built)

As E5's acceptance, against E5's results. Targets: fewer rejected stretches and fine-check
violations on 15km and 30km; no exact piece costlier; no case newly failing the fine check.
Wall time: at most ~10% above on cases where no stretch changes; where a rejected stretch is
removed, report the extra time, and stop if any case exceeds ~25%. Then `/code-review high` over
the E5 and E6 commits, applying confirmed correctness fixes.

### Part C after E6

Re-scope Part C (GPU) from E5's and E6's numbers: which cases build tables, the build share of
fine-search time with and without E5, and whether the CPU builder is still the limit. Write the
recommendation into the "E6 results" section; don't start Part C.

---

## E7. Build edge tables only once a search has run a while

**Why.** With E5 every fine search builds tables. A short search in a parallel lane builds them
on about one thread (0.78 s per two-word tile), so it can spend most of its time building:
on 5km-slocan-valley a 127-expansion search took 10.6 s, 10.2 s of it building, where measuring
directly took 2–9 s. 5km's wall time rose 5.9% in E5 acceptance; its build share is 0.70.

**Change.** A search measures every edge directly until it has expanded
`search.EDGE_TABLE_AFTER` states (a module constant, chosen below), then turns tables on for
the rest of the search. Use an expansion count, not a time, so the switch is deterministic.
Tables and direct measuring give identical results, so a search with the switch gives the
same segments, cost and `expanded` as one without (tested, including a switch in the middle of a
search, serial and parallel builds). Record the switch in `edge_tables` (e.g. `after` and
whether tables were used). Grids under `EDGE_TABLE_MIN_CELLS` stay as today.

**Choose the threshold by measurement.** From the E4 captures (5km is needed too: capture it the
same way) replay the refinement of 5km, 15km and hillside at `workers = auto` with thresholds 0
(today), 20 k, 50 k, 100 k and 200 k expansions. Record the refinement phase time and the total
piece-search time per case, and the evidence-window throughput at 20 s and 60 s
(`measure_throughput.py`, `reasonably_fit`, parallel and serial).
- **Pick** the threshold with the lowest summed refinement time over the three cases, provided
  that no case is more than 2% slower than threshold 0 and the evidence window at 60 s loses at
  most 5%.
- If no threshold above 0 meets that, record the numbers in an "E7 results" section, don't
  build it, and go on to E8.

Commit the change with its tests and the numbers ("E7 results").

### E7 results (2026-11-27)

Built: `search.EDGE_TABLE_AFTER` (expansions measured directly before tables come on). Each chunk stops at the count, so
the switch falls exactly on it whatever the timing. `edge_tables` records `after` and `from_expanded`, or
`{used: false, reason: "ended before N expansions", after: N}` when a search ends first. `use_tables = True` (private)
starts tables at once; `tables_after` (private) sets the count. Tests:
- every `_table_cases` case with tables coming on at 0, 1, half and all-but-one of the measured search's expansions,
  on 1 and 4 build threads: same segments, cost, `expanded` and `pruned`;
- a search that ends before the count;
- the default switch;
- the planner parity test again with the switch at half the best route's expansions.

Suite 242 passed (browser test included).

**Sweep** (`benchmarks/table_after.py`, `.trail-planner/benchmarks/e7-20261127/sweep/`; one replay per process, throughput
1.27–1.30 M calls/s before each run). It replays the best route's refinement from captures at the saved settings
(`workers = auto`, `memory_limit_mb = 12000`): 5km is captured from its E5 acceptance run (coarse cost and cascade
match), 15km and hillside use the E4 captures. The replays reproduce E5 acceptance's attempts, rejected counts and
costs on all three cases. "Refinement" is the replay's wall time; "piece search" sums the piece searches' own run times
(lanes overlap):

| Case | Threshold | Refinement s (vs 0) | Piece search s | Build s | Searches with tables |
|---|---|---|---|---|---|
| 5km | 0 | 46.5 | 149.8 | 79.5 | 13 / 13 |
| 5km | 20 k | 44.9 (−3.6%) | 107.1 | 46.8 | 7 / 13 |
| 5km | 50 k | 45.2 (−2.8%) | 97.8 | 29.2 | 4 / 13 |
| 5km | 100 k | 46.9 (+0.8%) | 104.0 | 4.8 | 1 / 13 |
| 5km | 200 k | 46.9 (+0.8%) | 102.7 | 0.0 | 0 / 13 |
| 15km | 0 | 333.6 | 601.2 | 305.5 | 62 / 62 |
| 15km | 20 k | 327.5 (−1.8%) | 549.0 | 216.1 | 40 / 62 |
| 15km | 50 k | 330.0 (−1.1%) | 520.0 | 185.8 | 36 / 62 |
| 15km | 100 k | 331.7 (−0.6%) | 514.6 | 160.1 | 31 / 62 |
| 15km | 200 k | 332.2 (−0.4%) | 480.1 | 106.2 | 24 / 62 |
| hillside | 0 | 167.8 | 538.4 | 283.4 | 50 / 50 |
| hillside | 20 k | 164.5 (−2.0%) | 521.3 | 227.1 | 34 / 50 |
| hillside | 50 k | 162.3 (−3.3%) | 519.4 | 215.2 | 31 / 50 |
| hillside | 100 k | 165.2 (−1.5%) | 536.0 | 205.3 | 28 / 50 |
| hillside | 200 k | 158.9 (−5.3%) | 533.1 | 178.3 | 25 / 50 |

Summed refinement: 0 → 547.9 s, **20 k → 536.8 s**, 50 k → 537.5 s, 100 k → 543.7 s, 200 k → 538.0 s. Every
finished piece search (status, `expanded`, cost) is identical to threshold 0's at every threshold, and the reported
routes are identical.

**Evidence window** (`measure_throughput.py --profile reasonably_fit --resolution 2.09 --table-after N --no-direct`,
`window/`), expansions per second including builds:

| Backend, search | 0 | 20 k | 50 k | 100 k | 200 k |
|---|---|---|---|---|---|
| parallel (15 threads), 20 s | 204 553 | 201 330 (−1.6%) | 197 352 (−3.5%) | 191 854 (−6.2%) | 178 210 (−12.9%) |
| parallel, 60 s | 215 627 | 211 908 (**−1.7%**) | 211 508 (−1.9%) | 203 765 (−5.5%) | 206 272 (−4.3%) |
| serial, 20 s | 108 364 | 109 960 (+1.5%) | 105 359 (−2.8%) | 97 737 (−9.8%) | 89 769 (−17.2%) |
| serial, 60 s | 113 119 | 112 421 (**−0.6%**) | 112 686 (−0.4%) | 110 453 (−2.4%) | 105 412 (−6.8%) |

**Decision (pick rule as written): `EDGE_TABLE_AFTER = 20 000`.**
- Every threshold above 0 is within 2% of threshold 0 on every case.
- 20 k has the lowest summed refinement time: −2.0%, a gain about the size of the run-to-run noise.
- It loses 1.7% (parallel) and 0.6% (serial) on the evidence window at 60 s (≤ 5%).
- It removes 26–41% of the build time in the replays (5km 79.5 → 46.8 s). The piece searches' own time falls more
  (5km −29%) than the refinement's wall time does, because the wall is set by the longest lane and the time-limited
  pieces' budgets.
- Whether 5km's wall time comes back to E4's level is for the E7/E8 acceptance.

---

## E8. Re-search a rejected piece merged with its neighbours

**Why.** E6a found fine routes about 1 km further out, inside the ×2 corridor, for 4 of the 9
rejected regions probed: 15km 21 146–21 638 m (on the reported cascade route) and 19 644–20 397 m
(coarse attempt), and both hillside regions. The pieces fail because of where they start and
end (their transition vertices, fixed headings and steep states), not because the area has no
line. A longer piece between transitions further out can use that room, with no pass-1
re-solve and no profile change.

The largest expected gain is on hillside-polygon. Its cascade attempt costs 29 056.82 but has
one rejected stretch (3 782–4 276 m), so the coarse attempt (30 428.52, 0 rejected) is
reported. If the merged re-search refines that stretch, the cascade attempt wins on
`refine_score`, about 4.5% cheaper. On 15km it would cut violations on the reported route; the
route stays `valid_coarse_only` because 19 197–20 175 m and 18 210–18 711 m have no fine route
nearby (E6a).

### E8a. Measure (no change to `find_routes`)

From the captures (15km, 30km, hillside), replay each attempt's refinement on the current code,
then for every rejected piece (`planner.rejects`, or `KEPT_BREAKS`) with at least one refined
neighbour in the same stretch:
- merge it with 1, then 2 neighbours on each side (only those inside the same stretch, with
  existing transition vertices as the span's ends, at most ~1 km either side of the rejected
  piece);
- run one exact piece search over the span, the same way `_search_piece` runs a piece (fixed
  headings at both ends, the start state of the composite at the span's start, `goal_state`,
  the E4b check, the corridor multipliers). Give it the time the refinement had left at the end
  of that attempt, and record what that was;
- record per span: status, cost against the composite it would replace (refined neighbours +
  the kept-coarse piece), whether the new composite passes `describe_route`, the fine-check
  violations before and after, the time used, and whether the attempt's `refine_score` would
  improve and which attempt would then be reported.

Write an "E8 results" section with a table per rejected piece and commit.

### E8 go / no-go

- **E8b, build it** if at least one span refines a rejected piece into an accepted composite
  (passes `describe_route`, no stretch newly rejected) on any of the three cases, and does it
  within the time the refinement had left. Placement: after a stretch's pieces are merged (serial
  loop and `merge_pieces` alike), for each rejected piece with a refined neighbour and time left
  before the refinement deadline, re-search the smallest span that E8a found to work best
  (a module constant for how many neighbours, `REFINE_MERGE_NEIGHBOURS`, and the ~1 km cap,
  `REFINE_MERGE_SPAN_M`), at most once per rejected piece. Keep the merged result only if the
  composite passes `describe_route` and the stretch's `refine_score` improves; otherwise the
  pieces stay as they were. The span's record says which pieces it replaced (`merged`).
- Otherwise, stop after the E8 results commit and report.

### E8 results (2026-11-28)

`benchmarks/merge_check.py` on E7's code (59a358f), one case per process, throughput 1.28–1.30 M calls/s before each
(`.trail-planner/benchmarks/e8-20261128/e8a/`). The replay is reroute_check's: the E4 captures at the saved settings
(`workers = auto`, `memory_limit_mb = 12000`). On all three cases it reproduces E5 acceptance's attempts exactly: costs,
rejected and unmeasured counts. Each span then runs one `planner._search_piece` on its own:
- its ends are the outer cut vertices;
- every other fine piece of the attempt is part of the barrier and of the composite it must pass;
- its budget is the time the attempt's refinement had left when it ended;
- at most 1 km beyond the rejected piece on either side.

Each composite re-costs to its attempt's cost exactly before the span. Peak RSS ≤ 9.2 GB.

A first 15km run imported the uncommitted E8b code (merges already on inside the replay), so it was set aside
(`e8a/contaminated/`) and re-run on 59a358f.

In the tables, "Viol." is the fine-check violations of the attempt's route, before → after. "Score" is the attempt's
`refine_score` after (unmeasured, rejected stretches).

**hillside-polygon.** Cascade attempt: 30 273.66, 3 violations, score (0, 1), 566 s left. Reported today: attempt 1,
30 428.52, 0 violations.

| Rejected piece (m) | Today | Neighbours | Span (m), pieces | Outcome | Time s | Cost | Viol. | Score | Reported then |
|---|---|---|---|---|---|---|---|---|---|
| 3 782–4 276 | exhausted ×2 (flood: none) | 1 | 3 316–4 644, 3 | **refined** | 7 | 30 327.99 | 3 → 0 | (0, 0) | cascade (−0.33%) |
| | | 2 | 2 851–4 644, 4 | **refined** | 19 | 30 176.59 | 3 → 0 | (0, 0) | cascade (−0.83%) |

Coarse attempt 0: 30 282.20, 3 violations, score (0, 1), 505 s left.

| Rejected piece (m) | Today | Neighbours | Span (m), pieces | Outcome | Time s | Cost | Viol. | Score | Reported then |
|---|---|---|---|---|---|---|---|---|---|
| 1 945–2 431 | time_limit ×1 | 1 | 1 462–2 912, 3 (both rejected) | exhausted ×2 | 464 | – | – | – | – |
| | | 2 | 982–2 912, 4 | exhausted ×2 | 471 | – | – | – | – |
| 2 431–2 912 | time_limit ×1 | 1 | 1 945–3 432, 3 (both rejected) | **refined** | 44 | 30 473.92 | 3 → 0 | (0, 0) | attempt 0 |
| | | 2 | 1 462–3 432, 4 | **refined** | 72 | 30 351.76 | 3 → 0 | (0, 0) | attempt 0 |

**30km-north-west.** Coarse attempt 0, the one reported: 106 696.52, 5 violations, score (0, 1), 481 s left.

| Rejected piece (m) | Today | Neighbours | Span (m), pieces | Outcome | Time s |
|---|---|---|---|---|---|
| 597–817 (the stretch's last piece) | time_limit ×2 | 1 = 2 | 0–817, 2 | time_limit ×2 (×1 exhausted) | 481 (all of it) |

**15km-slocan-valley.** Cascade attempt, the one reported: 97 480.92, 14 violations, score (0, 1), 420 s left. All
four rejected pieces are in one stretch.

| Rejected piece (m) | Today | Neighbours | Span (m), pieces (rejected) | Outcome | Time s | Cost | Viol. | Score |
|---|---|---|---|---|---|---|---|---|
| 18 210–18 711 | time_limit ×1 | 1 | 17 715–19 197, 3 (1) | **refined** | 13 | 97 500.11 | 14 → 13 | (0, 1) |
| | | 2 | 17 715–19 686, 4 (2) | **refined** | 17 | 97 439.86 | 14 → 8 | (0, 1) |
| 19 197–19 686 | exhausted ×2 (flood: none) | 1 | 18 711–20 175, 3 (2) | exhausted ×2 | 309 | – | – | – |
| | | 2 | 18 210–20 662, 5 (3) | **refined** | 23 | 97 279.97 | 14 → 6 | (0, 1) |
| 19 686–20 175 | time_limit ×1 | 1 | 19 197–20 662, 3 (2) | flood: none | 2 | – | – | – |
| | | 2 | 18 711–21 146, 5 (2) | **refined** | 34 | 97 231.33 | 14 → 7 | (0, 1) |
| 21 146–21 638 | time_limit ×1 | 1 | 20 662–22 122, 3 (1) | **refined** | 13 | 97 706.77 | 14 → 8 | (0, 1) |
| | | 2 | 20 175–22 617, 5 (1) | **refined** | 53 | 96 722.70 | 14 → 8 | (0, 1) |

Coarse attempt 0: 93 778.64, 82 violations, score (0, 2), 470 s left. Its pieces 16 570–18 356 have no refined
neighbour.

| Rejected piece (m) | Today | Neighbours | Span (m), pieces (rejected) | Outcome | Time s | Cost | Viol. | Score | Reported then |
|---|---|---|---|---|---|---|---|---|---|
| 496–979 | time_limit ×1 | 1 = 2 | 0–1 559, 3 (1) | **refined** | 70 | 93 875.79 | 82 → 75 | (0, 1) | **attempt 0** |
| 18 356–19 054 | time_limit ×2 | 1 = 2 | 17 669–19 644, 3 (2) | flood: none | 5 | – | – | – | – |
| 19 644–20 397 | exhausted ×2 (flood: none) | 1 = 2 | 19 054–20 397, 2 (1) | time_limit ×2 | 470 (all of it) | – | – | – | – |

**Findings.**
- **Merged spans refine pieces that no single piece could.** 9 accepted spans in all. Each passes `describe_route`,
  none newly rejects a stretch, and each finishes in 7–72 s against budgets of 420–566 s. They include 15km
  19 197–19 686 m and hillside 3 782–4 276 m, whose own corridors the flood proved empty: from transitions further
  out the route can go around.
- **Two neighbours refine more than one.** On 15km's cascade attempt they refine all four rejected pieces (one at a
  time); one neighbour refines two. On hillside both refine the same pieces; two are 0.5% cheaper and take 12–28 s
  longer.
- **15km stays rejected per span.** One span alone leaves the stretch rejected (other rejected pieces remain), so
  the attempt's score stays (0, 1). Its violations drop 14 → 6–8. E8b applies the spans one after another, so
  together they may clear the stretch.
- **Failed spans are expensive.**
  - Spans the flood rules out end in 2–5 s.
  - The others run their whole budget: hillside 464–471 s, 30km 481 s, 15km 309 s and 470 s. In E8b they get the
    serial loop's share instead (span length / (span length + length still to refine)).
- **A tie that reports more violations (open, policy).** On 15km, fixing coarse attempt 0's 496–979 m leaves it with
  one rejected stretch, like the cascade attempt. `refine_score` then breaks the tie by cost and reports attempt 0
  (93 875.79, 75 violations) over the cascade attempt (97 480.92, 14 violations), unless E8b also clears the
  cascade attempt's stretch. `refine_score` counts rejected stretches, not rejected pieces or violations. Changing
  that is the policy question listed under "Left out"; E8b does not change it.

**Decision: E8b go** (rule as written): spans on hillside and 15km refine a rejected piece into an accepted composite,
with no stretch newly rejected, within the time the refinement had left.
- `REFINE_MERGE_NEIGHBOURS = 2`: the span that works best. It refines strictly more than 1 on 15km and the same
  pieces elsewhere. It is still the smallest that does so.
- `REFINE_MERGE_SPAN_M = 1000`.
- The stretch's `refine_score` is taken at piece granularity: (rejected pieces in the stretch, composite cost). A
  merged piece that refines always removes at least one rejected piece, so it always improves; the check is kept
  explicitly.

**E8b built** (`planner.merge_rejected`, `REFINE_MERGE_NEIGHBOURS = 2`, `REFINE_MERGE_SPAN_M = 1000`; `compose` now sorts
its pieces by entry vertex). The merges run after a stretch's pieces (serial loop and `merge_pieces` alike), not when
the stretch was cut short, in route order, at most once per rejected piece. The kept span's record lists the pieces
it replaced (`merged`); every try is in the stretch's `merge_attempts` (`replaces`, `budget_s`, `kept`, status).

Tests (serial and parallel lanes), with a spy that rejects one piece:
- the piece and one, or two, neighbours on each side become one refined piece between the outer cut vertices; the
  route validates and passes the fine check;
- a merged search that fails, and one whose composite fails `describe_route`, leave every record and the route as
  with the merge off.

Suite 245 passed.

Evidence: E7's sweep replay at 20 k with E8b on (`e8b/`, throughput checked before each):
- **hillside.** The cascade attempt's merge (2 851–4 644 m) clears its stretch, so the cascade attempt is reported
  with nothing rejected: 30 176.59 (today 30 428.52, −0.83%). No coarse attempt runs, so refinement takes 52 s
  instead of 164 s.
- **15km.** Three merges in turn (17 715–19 686, 19 686–21 146, 21 146–22 617 m) clear the cascade attempt's stretch:
  0 rejected, 96 605.13 (today 97 480.92, −0.90%). Refinement takes 234 s instead of 327 s.
- **Searches unchanged.** Every finished search that both replays ran is identical in status, `expanded` and cost
  (hillside 17, 15km 32). The only new searches are the merged spans.

---

## E7/E8 acceptance (only if E7 or E8b was built)

All six cases, 600 s warm, `workers = auto`, the `memory_limit_mb = 12000` config copy, the
throughput check before each, against E5 acceptance (or the E5 review re-runs, where they exist).
- Exact pieces: none costlier.
- Routes may change only where E8b refined a rejected piece; explain each, with its
  `refine_score` before and after. Hillside's cascade attempt winning is the expected case.
- Targets: 5km's wall time back to E4's level or below (E7); fewer rejected pieces or
  fine-check violations on at least one case (E8b); no case newly failing the fine check.
- Wall time at most ~10% above E5 acceptance on any case where no route changes; where E8b
  changed the route, report the extra time, and stop if it exceeds ~25%.

Then `/code-review high` over the E7 and E8 commits, applying confirmed correctness fixes.

### E7/E8 acceptance results (2026-11-28): stopped

Built: E7 (`EDGE_TABLE_AFTER = 20 000`) and E8b (`REFINE_MERGE_NEIGHBOURS = 2`). Suite 245 passed. Runs: 600 s warm,
`workers = auto`, `memory_limit_mb = 12000`, throughput 1.29–1.30 M calls/s before each
(`.trail-planner/benchmarks/e8-20261128/acceptance/`, `comparison.json`, `scripts/compare_e8.py`), against E5
acceptance:

| Case | Wall s | Refinement s | Peak RSS GB | Best route | Status, fine check (violations) | Merges kept / tried | Stop rule |
|---|---|---|---|---|---|---|---|
| 5km-slocan-valley | 185 → 183 (−1.6%) | 114 → 116 | 4.1 → 4.0 | identical (both) | valid, passed | 0 / 0 | – |
| 15km-slocan-valley | 839 → **1 273 (+51.8%)** | 464 → 838 (re-solve 42 → 101) | 10.6 → 10.6 | 97 480.92 → **96 605.13** | `valid_coarse_only`, failed (14) → **valid, passed (0)** | 3 / 3 | **> 25%** |
| 30km-north-west | 1 231 → **1 926 (+56.4%)** | 968 → 1 664 | 4.3 → 6.2 | identical (all four) | `valid_coarse_only`, failed (5; 2, 5, 5) | 0 / 3 | **> 10%, route unchanged** |
| hillside-polygon | 209 → 92 (−56.1%) | 170 → 54 | 4.3 → 1.9 | 30 428.52 → **30 176.59** | valid, passed | 1 / 1 | – |
| 7km-lidar-edge | 26 → 27 (+4.7%) | – | 1.7 → 1.8 | identical (all three) | valid, not checked | – | – |
| steep_lidar_climb | 101 → 102 (+0.8%) | 44 → 44 | 2.2 → 2.2 | identical | valid, passed | 0 / 0 | – |

- **Exact pieces.** 36 pieces were refined by exact searches in both runs (5km 11, 15km 9, 30km 1, hillside 5,
  steep 10): 0 costlier, 0 cheaper. No case newly fails the fine check, and peak RSS is at most 10.6 GB.
- **Changed routes**, both from kept merges, with `refine_score` (unmeasured, rejected stretches, not validated, cost):
  - **15km.** Before, the cascade attempt was reported at (0, 1, validated, 97 480.92). The coarse attempt it beat
    scored (0, 2, validated, 93 778.64). After, three merges clear the cascade attempt's stretch: 17 715–19 686,
    19 686–21 146 and 21 146–22 617 m, 11–17 s each against budgets of 372–408 s. It scores (0, 0, validated,
    96 605.13), so it is reported at once and the coarse attempt never runs. The route now passes the fine check:
    0 violations, status `valid`, −0.90%. It is the first time this case passes.
  - **Hillside.** Before, attempt 1 was reported at (0, 0, validated, 30 428.52); the cascade attempt scored (0, 1,
    30 273.66). After, one merge (2 851–4 644 m, 15 s) gives the cascade attempt (0, 0, validated, 30 176.59), which
    is reported (−0.83%). Refinement takes 54 s instead of 170 s.
- **E7.**
  - 5km's refinement searches build tables in 18 of 30 searches (was 30). Build time 315 → 232 s, wall −1.6%.
  - Target not met: 5km's wall time back to E4's level (175 s; now 183 s).
  - Build time falls on every case (15km 406 → 249 s, steep 78 → 60 s).
- **Why the wall time rose (stop).**
  - **30km.** Each of routes 1, 3 and 4 tries one merge, span 0–817 m. Its stretch is at the route's start, so little
    route is left to refine after it, and the share (span length / (span length + length still to refine)) is most
    of the time left: 225–261 s. The span exhausts ×1 and then times out in ×2 with no route, as in E8a. That adds
    226, 223 and 262 s to those routes' attempt 0, about the whole +695 s. The routes are unchanged.
  - **15km.** The best route's own refinement is 81 s faster (329 → 248 s). The rest is in the refinement of the
    alternative (corridor 0) that is then discarded at 31.5% over the best (`screen.discarded`). Its refinement and
    re-solve take 667 s instead of 160 s; its piece searches total 532 s against 144 s. The result keeps no
    refinement records for a discarded route, so this run cannot split that between merges and other changes.
- **Not done (stop rule):** the `/code-review high` over the E7 and E8 commits. No fix was attempted.

---

## E9. Bound the merged re-searches (added 2026-11-28, after the E7/E8 stop)

**Decision.** Keep E7 and E8b. E8b gives the largest route-quality gain of Part E: 15km passes
the fine check for the first time, and hillside is cheaper and 56% faster. Its cost is failed
merges, which use their whole share of the time left. The merges split cleanly by outcome
(E8a and acceptance):
- **every kept merge** took 7–72 s (search time 11–17 s in acceptance);
- **every failed merge** took 223–481 s, because its budget is the serial share
  (span length / (span length + length still to refine)) × time left, and on a route's last
  refinable stretch (30km's 0–817 m) that is nearly all of it.

On 30km all three routes (ranks 1, 3 and 4) tried the same span, 0–817 m, and each spent
223–262 s on it. 15km's +500 s lies in the discarded alternative's refinement, which the
result does not record.

Also record that `merge_attempts[].runtime_s` holds only the last corridor's search time (30km:
69.7 s of a 225 s try), so it understates a try's cost.

### E9a. Record what a merge and a discarded route cost

- Each `merge_attempts[]` entry gets `elapsed_s`: the wall time of the whole try (every corridor,
  `piece_field`, the E4b check). Keep `runtime_s` as it is.
- Each `screen.discarded[]` entry that was refined gets its refinement attempts' summary under
  `refinement` (the same records `routes[].search.refinement` holds), so a discarded route's
  time is visible.
- Re-run 15km-slocan-valley once (600 s, the usual config copy and throughput check) and split
  its discarded alternative's 667 s into merges, piece searches, re-solves and the rest.
- Check whether 30km's three tries of span 0–817 m had identical search inputs: fine grid and
  tier, span cut vertices, headings, start and goal states, and the line the corridor is built
  from.

### E9b. Cap a merge's time

`budget = min(serial share × time left, REFINE_MERGE_MAX_SHARE × time_limit_s)`. Pick
`REFINE_MERGE_MAX_SHARE` from {0.05, 0.10, 0.15}: the smallest whose cap at 600 s is at least
every kept merge's `elapsed_s` in E8a and in the E9a run, with 25% to spare. With today's
numbers (72 s longest kept) that is 0.15 (90 s); record the choice and the numbers.

### E9c. Reuse a failed span's verdict across routes (only if E9a shows identical inputs)

When a merge with exactly the same search inputs (E9a's list, as a key) already failed in this
run, the next route's try records `reused: true` with that verdict and does not search. A kept
merge is never reused as a route (each route re-runs a kept span itself). Tested: identical
inputs reuse; any input that differs searches.

### E9d. Break a tie on rejected stretches by rejected length

`refine_score` becomes (unmeasured stretches, rejected stretches, **rejected length**, not
validated, cost), where rejected length is the summed length (m) of the pieces `rejects` is true
for. In E8a, a refined coarse attempt would have tied with the cascade attempt on rejected
stretches, and the tie by cost would have reported it with 75 fine-check violations instead of
14. Fewer metres that break the profile's limits on the fine data are worth more than a lower
cost. Update `AGENTS.md` and the cascade's docstring where they spell out `refine_score`.

### E9 acceptance

All six cases, 600 s warm, `workers = auto`, the `memory_limit_mb = 12000` config copy, the
throughput check before each, against E5 acceptance (routes and wall time) and the stopped
E7/E8 acceptance (to show what the caps recover).
- Expected: 15km's and hillside's routes as in the E7/E8 acceptance (the kept merges fit the
  cap); 30km's route unchanged.
- Wall time: at most ~10% above E5 acceptance where the route is unchanged, at most ~25% above
  where a merge changed it.
- No exact piece costlier; no case newly failing the fine check; any route that E9d changes is
  explained with its `refine_score` before and after.

Then `/code-review high` over the E7, E8 and E9 commits (b904ea2..HEAD), applying confirmed
correctness fixes, and write "E9 results".

---

## Left out on purpose

- **A larger refinement budget:** direct run-time cost.
- **Switching to a harder profile when the fine data block a stretch** (after E6). It is the
  only change that could make 15km-slocan-valley pass the fine check, but it changes what is
  offered: a route the user's chosen profile does not allow. Today's escalation applies only when
  no route exists at all. Until the user decides otherwise, `valid_coarse_only` and its warning
  remain the honest answer there.
- **Part C (GPU)** (re-scoped in E6): at most ~30% of 15km's wall time and no route changes;
  deferred until wall time on long refinements matters after E7.
- **An adaptive area** (start small, widen and re-run when the best route comes near the edge):
  it fits the area best, but every widening costs a re-run. EA's length-scaled limit covers the
  cases measured, and the `area_sufficient` warning already flags a route that may be limited.
- **Inadmissible "tight" heuristics** (for example a coarser exact search as the estimate):
  they would make exact pieces costlier and are hard to bound.
- **Coarser steep-state resolution** (e.g. 2 m instead of 1 m): it changes what the search
  accepts, so search cost = validate cost would need new rounding rules.
- **Bidirectional search or learned heuristics:** a large design change for an uncertain gain.
- **Using the lattice field in the proof step** (whole-area, optimality claims): out of scope;
  the proof's analytic heuristic stays.
- **Bounding `refine_score`'s extra cost** (hillside +20% in Part D): a policy decision,
  separate from this plan.
- **An extent-independent terrain model** (one step after Part E, if comparability across
  endpoint or area edits matters). Two causes, found in EA:
  - the grid origin follows the endpoint box, so moving an endpoint shifts every cell (fixed
    for the auto margin only, by EA's alignment rule);
  - `geodata._read_layer` warps CDED (lat/lon) through a `WarpedVRT` with GDAL's approximate
    transformer (0.125 px tolerance), whose values depend on the output extent: on the same
    cells, 7km-lidar-edge's elevations differ by up to 5.5 m (mean 0.18 m) between the 5 000 m
    and 2 493 m margins, and its best route by +1.4%. 0.01 px still left 0.29 m; 1e-6 px 0.12 m.
  The fix would snap the grid origin to a lattice fixed in space and make CDED sampling a
  function of the cell's position alone (for example exact per-cell coordinates via pyproj and
  the same resampling), with a `MOSAIC_VERSION` bump. It moves every case once and
  re-baselines everything, so it is not part of Part E, whose comparisons all use EA's extents.
- **GPU (Part C):** after Part E. It mostly speeds up table builds, which are no longer the
  bottleneck.
