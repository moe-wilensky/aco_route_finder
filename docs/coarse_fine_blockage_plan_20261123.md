# Plan: use the fine data where the coarse search fails or misleads (Part D)

Date: 2026-11-23. Run after Part B of `docs/lidar_refinement_and_parallel_plan_20261121.md` is
finished (Part B follow-up and its `/code-review high` included). Part D does not depend on
Part C (GPU); it can run before or after it. It changes *which* route is reported, so doing it
before Part C is recommended. Scope: `src/aco_router/planner.py`, `screen.py`, `benchmarks/`,
tests, `AGENTS.md`. Every step keeps the `AGENTS.md` conventions (search cost =
`validate_route` cost; `validation.py` independent; settings only in `config.ini`/settings
JSON, template identical; never claim optimality for band, refined, fallback or fine-data
routes; update `AGENTS.md` and the test count).

Selection rule: only changes that make a large difference to the reported route in areas with
full coarse and partial fine (LiDAR) coverage, without large extra run time. Steps D2 and D3 are
built only if the D0 measurement shows they pay. What was left out and why is listed at the end.

Order: DM (memory headroom; before D0 so D0b measures with it) → D0 (measure) → D1 (fine
searches that run out of time; the largest gain) → D2 and D3 (only if D0a passes) → D4
(ranking; minor) → Part D acceptance. DM also touches `search.py` and `kernels.py`.

---

## DM. More search states in the same memory (before D0)

Why: the Part B follow-up's growth logs (`.trail-planner/benchmarks/part-b-followup-20261123/rss/*-growth.json`)
show the hash table is nearly all of a search's memory (15km cascade: table ~4.1 GB, heap
~64 MB). A slot is 32 bytes (`keys`, `g`, `parent` int64/float64 and `edge` int64) at a load of
at most 0.5, so 64–128 bytes per state. Since the follow-up's growth check, a search stops
before a doubling that would not fit (old + new ≤ limit). So it ends with its table at 1/3–2/3
of the limit. `memory_limit` comes from two sources:
- parallel tasks, each capped at a fixed `memory_limit_mb / W` (hillside: 3 lane re-runs;
  steep: 2 corridor re-runs);
- single large searches (15km cascade).

None of the changes below changes a route that a search finishes today, or adds run time to a
search that does not hit a memory limit.

1. **One shared memory budget for parallel tasks** (`planner.worker_memory`,
   `parallel_tasks`, `search`). Replace the fixed `memory_limit_mb / W` share with a shared
   pool: a task may grow while the sum of all running tasks' own bytes plus the new arrays
   fits `memory_limit_mb`. The process RSS check (`rss_limit_mb`, `memory_event`) is unchanged.
   - Pass a small shared object (lock plus per-task own bytes) in `run["memory"]`; `search`
     reports its own bytes after each growth and asks the pool before growing.
   - A task that still hits the limit is re-run alone with the full limit, as today
     (`resolved_alone`, piece `rerun: "memory_limit"`). So results still equal
     `workers = 1` unless a piece hits its time limit.
   - Fewer re-runs means less run time.
2. **16-bit edge index** (`_Store.edge`, `kernels.rehash`/`trace`/`astar_chunk`). The library
   has at most ~200 edges (`search.packed_library`), so `edge` fits int16 with the `EMPTY`
   sentinel.
   - That makes a slot 26 bytes instead of 32: 19% more states at any limit.
   - Assert the edge count is below 32767 in `pack`.
   - `parent` stays int64 (it holds the parent key).
3. **Fill the table further instead of stopping.** `astar_chunk` signals `GROW` at load 0.5.
   When the doubling would not fit (the follow-up's check), raise the trigger to load 0.75 for
   the rest of that search instead of stopping with `memory_limit`; stop only when that is
   reached too.
   - That is 1.5× more states before `memory_limit`.
   - Linear-probing lookups get slower near 0.75, but only in a search that would otherwise
     have stopped.
   - Pass the load limit to the kernel as a scalar; the parity tests (tables vs direct, serial
     vs parallel builder) must still pass.
4. Together, 2 and 3 fit about 1.8× more states in the same memory. This will not rescue the
   15km cascade (133 M expansions before the follow-up and still `memory_limit`). It helps the
   moderate cases: lanes, corridors and refinement re-solves.

Not included: heap compaction (the heap is ~1–2% of the store); float32 `g` (breaks search
cost = `validate_route` cost); dropping edge tables under memory pressure (at most a quarter of
the limit, and direct measuring is ~2.8× slower).

Separately, and only a setting: `memory_limit_mb` is still the default 8000 on a 23 GB machine.
Once DM is in, a run with `memory_limit_mb = 12000` (in a copy of `config.ini` passed with
`--config`) shows whether raising the shipped default is safe; item 1 is what lets parallel
tasks use the extra room.

**Tests.**
- Shared pool: two fake tasks, one large and one small, under `parallel_tasks`. The large one
  may grow past `limit / W` while the sum stays under the limit, and stops with
  `memory_limit` when the sum would pass it.
- int16 edges: the existing route and parity tests stay the same. A packed library with
  ≥ 32767 edges raises.
- Load 0.75: with a small `memory_limit_mb` (monkeypatched), a search that today stops at the
  refused doubling expands more states and returns the same route as an unlimited search when
  it finishes. `expanded` is equal to today's when no limit is hit.

**Evidence (in the commit message).** 15km-slocan-valley and hillside-polygon at 600 s warm,
`workers = auto`, one at a time:
- peak RSS per phase and `memory_limit` stops / re-runs, before and after;
- the cascade's expansions on 15km;
- routes and costs against the Part B follow-up runs.

---

## Evidence

Saved results with routes: 42 (`.trail-planner/jobs/*/result.json`, `.trail-planner/benchmarks/`,
including the Part B acceptance runs). They include repeated runs of the same benchmark cases and
results from older code versions, so the counts are rough rates, not independent samples.

| situation | count |
|---|---|
| results with a fine (LiDAR) check | 17 |
| … every reported route fails it | **11** |
| … every reported route passes it | 6 |
| … the best route fails and an alternative passes (D4's case) | **0** |
| best route escalated to a harder profile (D2/D3's case) | **15 of 42** (5 blocked at the screen, 10 at the lattice search) |

Why the best route fails the fine check, in those 11 results:

- 388 of 391 violations lie in stretches kept at the coarse spacing; 3 lie in refined pieces.
- Of the 39 pieces not refined:

  | outcome | count |
  |---|---|
  | `KEPT_BREAKS` after `time_limit` | 25 |
  | `KEPT_BREAKS` after `memory_limit` | 2 |
  | `time_limit` before the search started ("refinement time ran out") | 1 |
  | `KEPT_BREAKS` after `corridor_exhausted` (no fine route in the widest corridor) | 6 |
  | `KEPT_BREAKS` after `validation_failed` (3 side slope, 3 self-crossing of the spliced route) | 6 |

- Also, 3 whole stretches were kept coarse with "no transition point within 0.5 m / 2% agreement".

So the main weakness is not route choice or escalation. Where the coarse line breaks a limit on
the LiDAR, the fine search usually runs out of time before it finds any route (28 of 39 pieces),
and the broken coarse line is kept.

Part B acceptance cases (workers = 1):

| case | requested profile | profile attempts | reported routes and fine check |
|---|---|---|---|
| steep_lidar_climb | beginner | beginner infeasible (screen), reasonably_fit infeasible (screen), advanced valid | 1 route, passed, `escalated_from: beginner` |
| 7km-lidar-edge | beginner | beginner infeasible (screen), reasonably_fit valid | 3 routes, `escalated_from: beginner` |
| 15km-slocan-valley | reasonably_fit | valid | 1 route, fails |
| 30km-north-west | reasonably_fit | valid | 4 routes, all fail |
| hillside-polygon | advanced | valid | 1 route, fails |
| 5km-slocan-valley | reasonably_fit | valid | 2 routes, both pass |

---

## D0. Measure first (no change to find_routes)

### D0a. Would the blockage check (D2) find anything?

Build D2 steps 1 and 2 (below) as library functions (`screen.blockage`, a planner function for
the fine gate) and a script `benchmarks/blockage_check.py` (cached data only, like
`seam_holdout.py`; writes `.trail-planner/benchmarks/blockage-check-*.json`).

- Input: every saved result whose best route has `escalated_from`, deduplicated by endpoints,
  bounds/polygon and requested profile. Rebuild the coarse terrain from the job's
  `settings.json` with `prepare_dem` (offline, cached rasters).
- For each distinct case, record:
  - which line was traced (`minimax_grade`, `no_side_slope`, `relaxed`);
  - the blocking stretches (count, total length, share of the line's length);
  - for each stretch: whether it lies on fine data and whether the fine relaxed field joins it;
  - the gate time.
- Report the shares in a table.

Go or no-go:
- Build **D2** if the gate passes on at least one in three distinct escalated cases.
- Build **D3** if, among the cases where the gate fails, at least one in three has blocking
  stretches totalling at most `LOCAL_ESCALATION_MAX_SHARE` (0.2) of the line.
- Otherwise drop the step, and write the numbers into this file in place of the step.

### D0b. Why do fine searches run out of time?

Script `benchmarks/refine_failures.py`. It re-runs the refinement of the failing best routes of
15km-slocan-valley, 30km-north-west and hillside-polygon, from their saved coarse routes, so
nothing before refinement runs. Use `workers = 1` and the 600 s budget. The Part B follow-up
results (`.trail-planner/benchmarks/part-b-followup-20261123/rss/*-w1-result.json`) already
hold each piece's status, `search_status`, reason and `runtime_s`, and their coarse routes: start
from them and re-run only to add the search statistics below.

For every piece that is not refined, record:
- piece length and fine spacing;
- the coarse line's verdict on the fine data;
- for both the weighted seed and the exact search: corridor multiplier reached, `expanded`,
  `runtime_s`, status, and whether a route was found;
- `field_s`, the heuristic's value at the start against the cost of the best route found (if
  any), and the piece's budget.

Also record whether the retries (re-solves around a rejected stretch, `MAX_REFINE_RETRIES`)
ran, and why they stopped.

For each cascade whose coarse line fails on the intermediate grid (15km-slocan-valley since DM),
also record what D1 item 6 needs. Re-run only the cascade search from the saved run, at weight
3 for 0.3 of `time_limit_s`.

These numbers decide which fixes in D1 are built.

### D0 results (2026-11-23)

Serial `_measure` before each run: 1.32 M calls/s. Results in `.trail-planner/benchmarks/d0-20261123/`.

**D0a** (`blockage-check-20261123-220157.json`, 84 s): 24 escalated results, 4 distinct cases.

| case (requested profile, screen grid) | line | blocking stretches | share of line | on fine data / joined | gate |
|---|---|---|---|---|---|
| 7km-lidar-edge (beginner, 23 m; 10 results) | relaxed | 69 | 28.2% | 0 / 0 | fails |
| job 22cda0ce, 49.70/-117.57 (beginner, 23 m) | relaxed | 49 | 25.1% | 0 / 0 | fails |
| steep_lidar_climb, fixed 23 m (reasonably_fit; 2 results) | relaxed | 1 (23 m) | 0.5% | 1 / 1 | passes (1.5 s), but D2 does not apply |
| steep_lidar_climb (beginner, 10 m; 11 results) | minimax_grade | 70 | 17.0% | 70 / 51 | fails (47 s) |

- D2: no-go (1 of 4; 0 of the 3 auto runs). D3: go by the rule (1 of the 3 failing cases, steep_lidar_climb, at 17% <= 0.2),
  but its minimax line is 11.8 km for a 1.4 km route (MINIMAX ignores length) with 70 stretches, so D3 would cut it into
  ~140 pieces. Decide before building D3; a shorter line (e.g. the requested-limits field where it joins) may be needed.
- On 2 of the 3 "relaxed" lines the relaxed field under the requested limits (no `SCREEN_MARGIN_PCT`) joins the endpoints
  too (`exact_joined`), e.g. job 22cda0ce: its 49 stretches come from the screen margin, and the lattice failure is a
  lattice-only one (turns, steep rule).

**D0b** (`refine-failures-20261123-220426.json`, 38 min): the three failing best routes, refinement replayed at
`workers = 1` from captured coarse routes (coarse costs equal the saved ones). Every piece outcome, attempt count and final
cost equals the Part B follow-up w1 run's. 12 pieces not refined:

| outcome | 15km | 30km | hillside | notes |
|---|---|---|---|---|
| `time_limit`, no route found | 5 | 1 | 2 | budgets 29–105 s; weight-3 seed (0.3 of it) and exact both found nothing |
| `corridor_exhausted` | 2 | – | – | 1 state expanded in every search (×1 and ×2, seed and exact); relaxed field joins in the corridor and the window |
| `validation_failed` | 1 | – | 1 | 15km: spliced route crosses itself (4 segment pairs); hillside: side slope 110% (8.4 points over) |

- Item 1 (weight ladder): the seed again at weight 10 for the same time found a route on 1 of 8 time-limited pieces (15km
  20.4–21.5 km, in 22 s), at weight 5 on 0 of 8. Weak support. The heuristic at a piece's start is 0.49–0.83 of the cost
  of the route later found (refined pieces).
- Item 2 (wider corridor): not supported. Both exhausted pieces stop after one expansion: the pinned start heading and
  steep state leave no successor, which no corridor width changes (a local transition fix, like item 4, would).
- Item 3 (split long pieces): not supported. Time-limited pieces median 493 m (220–1103 m), refined pieces 504 m.
- Item 4 (spliced-route failures): 2 cases, causes above; locations not recorded. No local fix identified yet.
- Item 6 (cascade ladder): supported. 15km-slocan-valley, same 60.2 km² band, no incumbent: weight 3 found a route
  (status valid, cost 121 498 on the 5.75 m grid; it left the coarse corridor) after 10.2 M expansions, 22 s of search,
  33 s in all; the exact search ran 600 s and 148.7 M expansions with none.
- Retries: 15km and hillside ran one re-solve each, which ended `corridor_exhausted` (28 s, 31 s), so one attempt only.
  30km's re-solve found a route whose attempt rejects nothing and wins `refine_score` (108 374 vs 106 697), but its first
  stretch (0–1.26 km) was kept coarse with "no transition point within 0.5 m / 2% agreement", which counts as neither
  rejected nor unmeasured; the reported route then fails the fine check there (10 violations). Not in D1's list: a
  `refine_score` fix (count such stretches) would have kept attempt 0.

---

## D1. Fine searches that run out of time where the coarse line breaks a limit (main change)

Today (`_search_piece`): if the coarse line breaks a limit on the fine data, there is no
incumbent. A weighted search (`REFINE_SEED_SHARE` = 0.3 of the budget at `REFINE_SEED_WEIGHT`
= 3) tries to seed one, then the exact search uses the rest. When neither finds a route, the
broken coarse line is kept (`KEPT_BREAKS`), and that is what fails the fine check.

Candidate fixes. Build those that D0b supports, in this order:

**Scope (decided from the D0 results, 2026-11-23): items 6, 5 and 7 are built; items 1–4 are not.**
- Item 6 (cascade ladder): built. D0b's weight-3 cascade on 15km-slocan-valley found a route in 33 s where the
  exact search found none in 600 s. Built as weights 10, 5, 3, then exact (`planner.CASCADE_LADDER`), with
  three changes from the text below, all from runs on the 15km and hillside cascades:
  - Weighted rungs restart without an incumbent. Seeded, weighted A* stops at once, because `w·h(start)` above
    the incumbent proves it w-suboptimal (true, but useless with this weak heuristic: h(start) is 73 k on 15km),
    or it searches like an exact search. A first build seeded every rung: rungs 5 and 3 expanded 0 states, and
    rung 1.5 then ran 563 s (15km, no cascade route) and 593 s (hillside: the exact cascade route of DM, 29 057
    in 228 s, was lost; the reported route went from 30 274 to 33 278).
  - Only the exact rung is seeded, with the cheapest non-crossing route so far. Once a route exists, a
    weighted rung gets at most `CASCADE_RUNG_SHARE` (0.5) of the time left. The weight-10 route on 15km crosses
    itself (136 597; weight 5: 130 762; weight 3: 121 498, no crossing). When the best route still crosses
    itself after loop repair, the cheapest non-crossing one is used (`uncrossed_fallback`).
  - No 1.5 rung. Unseeded, it found nothing in half the time left on both cases (15km 263 s, hillside 290 s),
    while the seeded exact rung after it reproduced DM's hillside cascade route (29 056.82, 219 s).
- Item 5 (idle threads): built, as planned regardless of D0b.
- Item 7 (new, below): built. D0b found 30km-north-west's re-solve beating attempt 0 although one of its stretches
  was never compared with the LiDAR.
- Outcome (600 s warm, `workers = auto`, `.trail-planner/benchmarks/d1-20261123/comparison.json`): 15km now gets a
  cascade route (121 498, weighted), but 14 of its 17 refined pieces fail the composite check (side slope 1 point over
  85%, item 4's kind), so the coarse route is refined instead: same route as DM, wall 1421 → 1988 s. hillside: same
  route as DM, 693 → 714 s. 30km (item 7): attempt 0 is kept (106 697 instead of 108 374); fine-check violations 10 → 5
  on routes 1, 3 and 4.
- Item 1 (piece weight ladder): not built. Weak support: at weight 10 the seed found a route on 1 of 8 time-limited
  pieces, at weight 5 on none.
- Item 2 (wider corridors): not built. Both exhausted pieces stop after one expansion, which no corridor width
  changes (see "Left out on purpose").
- Item 3 (split long pieces): not built. The time-outs are not concentrated on long pieces (median 493 m, refined
  pieces 504 m).
- Item 4 (spliced-route failures): not built. Two cases with different causes, no local fix identified.

1. **Weight ladder (anytime search).** When the coarse line breaks a limit, run weighted
   searches with falling weights (start at 10, then 5, 3, 1.5, then exact), each using the best
   route found so far as its incumbent, all within the piece's existing budget. When time runs
   out, keep the best route found (`weighted: true`, as today for a seed that was never
   improved).
   - This turns "no route in time, keep the broken line" into "a passable route, perhaps
     slightly costlier".
   - Build it if D0b shows the seed search finding nothing at weight 3 while a much higher
     weight would.
2. **Wider corridors for exhausted pieces.** Add a third multiplier to
   `REFINE_CORRIDOR_MULTIPLIERS` (for example 4), capped by the fine window's margin.
   - Exhausted searches end quickly, so this costs little.
   - Build it if D0b shows `corridor_exhausted` pieces whose fine relaxed field (`piece_field`)
     joins the ends within the wider corridor.
3. **Split a failing piece.** If a piece longer than `REFINE_PIECE_M` / 2 ends `time_limit`
   and its stretch has a vertex near the middle where the two datasets agree, re-search the
   two halves within the time left.
   - Build it if D0b shows time-outs concentrated on long pieces.
4. **Spliced-route failures** (`validation_failed`: side slope at the junction, self-crossing).
   Report the cases from D0b first. A fix belongs here only if it is local, such as a junction
   that has to move by a cell or two.
5. **Give idle threads to the lanes still running** (`workers = auto` only). A parallel lane
   builds edge tables on `workers // W` threads (often 1) for its whole life, even after the
   other lanes have finished. On hillside-polygon (Part B follow-up) a piece that finished in
   48.6 s serially ran out of its 58.4 s budget in a lane and kept its weighted seed, so the
   result differed from `workers = 1` (+0.22%).
   - At each piece start (and at each tile build) set the thread count to `workers // lanes
     still running`; `_EdgeTables` reads it per build instead of fixing it at creation.
   - This costs no wall time. Build it regardless of D0b: it is the one known way the
     parallel run loses to the serial one.
   - Test: with a spy on `search.set_threads`, the last lane running gets all `workers`
     threads; routes still equal `workers = 1` on the existing B3 fixtures.
6. **The same ladder for the cascade when the coarse line does not hold there**
   (`cascade_route`).
   - Evidence (DM, `.trail-planner/benchmarks/dm-memory-20261123/`): on 15km-slocan-valley the
     coarse line breaks the maximum grade on the 5.75 m grid (`coarse_line: "maximum grade"`),
     so the cascade has no incumbent. Its exact search over a 60 km² band then found no route:
     - before DM it stopped `memory_limit` after 249 s and 66 M expansions;
     - since DM it runs its whole `time_limit_s`: 600 s, 149 M expansions, 12.9 GB peak RSS.

     The result is the same either way, the cascade unused. So DM added ~350 s at 600 s per
     corridor, and more at the production 1800 s, until the table reaches load 0.75.
   - Fix: when the coarse line fails on the intermediate grid, run the cascade search as item
     1's ladder (weighted first, then falling weights, each with the best route so far as its
     incumbent), within the cascade's existing `time_limit_s`. A weighted route found this way
     is refined and compared by `refine_score` as today (`search.cascade.weighted: true`).
     Never optimal.
   - This turns a budget spent on nothing into a candidate route. It also ends the search
     early once the exact rung proves the incumbent or runs out of memory.
   - D0b also records, for each cascade without an incumbent: band size, expansions, runtime,
     status, and whether a weight-3 search of the same band finds a route within 0.3 of the
     budget.
   - Build it if that weight-3 search finds a route on 15km-slocan-valley. If no weighted route
     appears either, stop such a cascade after its weight-3 rung instead, so it doesn't spend
     the rest of the budget.
   - Test: a `two_tier` fixture whose coarse line breaks a limit on the intermediate grid and
     whose exact cascade cannot finish in a monkeypatched small budget. With the ladder, the
     cascade returns a weighted route that refines and validates.

7. **Count a stretch kept coarse for "no transition point" as never checked** (`refine_with_retries`,
   `refine_score`). Such a stretch (no vertex near its ends where the datasets agree within
   `seam_tolerance_m` / `seam_slope_tolerance_pct`) is never compared with the fine data, yet it counted as
   neither rejected nor unmeasured, so an attempt could win by rejecting nothing.
   - Evidence (D0b): on 30km-north-west the re-solve scored 0 rejected and won (cost 108 374 vs 106 697),
     but its first stretch (0–1.26 km) had no transition point, and the reported route fails the fine
     check there (10 violations).
   - Fix: the stretch record gets `no_transition: true`, and `refine_score`'s first term (stretches never
     checked on the finer data) counts it like an `unmeasured` stretch.
   - Test: two attempts, the re-solve's stretch with no transition point (forced); the measured attempt wins.

The budgets stay as they are: every fix runs inside the piece's existing time. A route found
this way is never optimal.

**Tests.**
- A `two_tier` fixture where the coarse line breaks a fine-only limit and the exact search
  cannot finish in its budget (monkeypatch a small budget): with the ladder, a weighted route is
  found and kept (`weighted: true`), the route validates and passes the fine check.
- The ladder does not change pieces whose coarse line holds (the existing tests stay the same).
- One test for each further fix that is built.

**Acceptance (in Part D acceptance).** On 15km-slocan-valley, 30km-north-west and
hillside-polygon:
- fewer `KEPT_BREAKS` pieces;
- fewer reported routes failing the fine check;
- wall time at most about 10% higher than in Part B acceptance.

---

## D2. Check the blockage on the fine data before escalating the profile (dropped by D0a)

D0a (`benchmarks/blockage_check.py`, `.trail-planner/benchmarks/d0-20261123/blockage-check-20261123-220157.json`): the gate
passed on 1 of 4 distinct escalated cases (below the one-in-three rule), and that one (reasonably_fit at a fixed 23 m) is a
run D2 would not touch (no refinement without `resolution_m = auto`). On the 3 cases D2 applies to it passed on none:
the blockages of 7km-lidar-edge and the 49.70/-117.57 job lie off the LiDAR (0 of 118 stretches on fine data), and
steep_lidar_climb's lies on it but the fine data join 51 of its 70 stretches, not all. Steps 1 and 2 exist as library
functions (`screen.blockage`, `planner.fine_gate`); D3 uses step 1's blocking stretches.

---

## D3. Loosen the limits only where the route is blocked — not built (D0 results)

Not built (2026-11-23). D3 passed the D0a rule only on steep_lidar_climb (blocking share 17% <= 0.2), and that
case's traced line is an 11.8 km minimax line for a 1.4 km route with 70 blocking stretches: D3 would cut it into
~140 pieces, and a shorter traced line would first need its own design. The section is kept for reference.

Applies when D2 does not produce a route (no LiDAR at the blockage, or the fine data block it
too) and the blocking stretches are short.

**When.** After D2 fails, if the blocking stretches total at most
`LOCAL_ESCALATION_MAX_SHARE` (module constant, start at 0.2) of the traced route's length.
Otherwise escalate globally as today.

**Change.**
1. Cut the traced route at the blocking stretches' ends. Snap the cut points to cells the
   relaxed fields reach, and take the headings from the line's direction.
2. Solve the pieces in order on the coarse grid, in a band around the line.
   - Easy pieces use the requested limits.
   - Blocking pieces use the next profile that the relaxed gate joins (`harder_profile`,
     checked with the same cheap relaxed field).
   - Each piece starts from the previous piece's end state (`search(start_state=…)`,
     `validate_route(...)["end_state"]`), with fixed headings at the cuts, as refinement pieces
     do. `_search_piece` is the model.
3. Give `Piece` an optional `constraints` field (default: the route's). `combine`,
   `describe_route`, `check_route` and the fine check validate each piece under its own
   constraints. `validation.py` receives the constraints per piece and stays independent.
4. Report the route under the requested profile:
   - `status = "valid_with_exceptions"` (exportable, never optimal);
   - `exceptions: [{from_m, to_m, profile, max_grade_pct, max_side_slope_pct}]`;
   - the warning "Meets {profile} except {n} stretch(es) totalling {m} m that need {harder}
     limits";
   - the map draws the exception stretches distinctly, and the UI badge keys on `exceptions`.
5. If any piece fails, escalate globally as today.

**Budget.** The pieces share one `time_limit_s`. When it succeeds, this replaces a full
escalated screen-and-solve.

**Tests.**
- Synthetic coarse terrain with one short steep step near the start and an easy remainder: the
  route meets the requested profile except one exception stretch, and its cost equals
  `validate_route` of the combined pieces.
- Blocking share above `LOCAL_ESCALATION_MAX_SHARE`: global escalation as today.
- `validation.check_route` rejects a route whose exception stretch breaks even the harder limits.

---

## D4. Rank routes by the fine-data evidence first — not built (D0 results)

Not built (2026-11-23): no saved result has the case it handles (0 of 17), and D1 item 7 already keeps a
refinement attempt that never compared a stretch with the fine data from winning. The section is kept for
reference.

No saved result has a best route that fails the fine check next to an alternative that passes
it (0 of 17). This step is kept only because it costs nothing and prevents a clearly wrong
order when that does happen.

**Change** (`planner.find_routes`, the ranking block after `finish`):

1. Sort key: `(not validated, fine_failed, cost)`, where
   `fine_failed = (route.get("fine_check") or {}).get("passed") is False`. A route without fine
   data under it is not a failure.
2. The viability threshold still counts from the cheapest validated route. A route that passes
   the fine check while every cheaper route fails it is kept even beyond
   `max_cost_increase_pct`. It was already refined, so no extra search runs.
3. Cheaper failing routes stay listed after a passing best route, with negative `gap_pct`.
   - `rank` follows the new order.
   - The best route's `search` record, `status`, `optimal` and `result["status"]` come from the
     new best, as today.
4. Warning when the order changed: "The cheapest route breaks a limit on the finer data; the
   cheapest route that passes is listed first (X% costlier)."

**Tests.**
- Two corridors: the cheaper one crosses a fine-only wall (as in
  `test_refinement_rejects_a_wall_the_coarse_grid_smooths_over`), the costlier one is clean.
  The clean one ranks first, the other follows with negative `gap_pct`, and the warning is
  present.
- The clean corridor more than `max_cost_increase_pct` costlier: it is kept and ranked first.
- No change when all routes pass or all fail.

---

## Part D acceptance

1. Full suite green.
2. Benchmarks: all six cases, warm runs, `--seconds 600`, `workers = auto`, one at a time,
   with the throughput check first. Report per case:
   - `KEPT_BREAKS` pieces and fine-check outcomes, against Part B acceptance (D1);
   - profile attempts on steep_lidar_climb and 7km-lidar-edge (D2 and D3 are not built: unchanged);
   - route order and status (D4 is not built: unchanged);
   - peak RSS and `memory_limit` stops / re-runs (DM);
   - wall time against Part B acceptance.
   Cases that D1–D4 do not touch must give the same routes as in Part B.
3. `AGENTS.md`: the D0 scripts in Commands, the conventions for every step that was built, the
   budget note and the test count.

## Part D acceptance results (2026-11-24)

Built: DM, D0 (measurement), D1 items 5, 6 and 7, and two follow-ups from the D1 diagnosis:
- **Validation tie rule** (commit 2945042): `validation.py` now maps a coordinate to its nearest cell by the search's
  round-half-up rule plus `CELL_EPS` = 1e-6 cells. A search point on a cell boundary came back from the WGS84 round trip
  ~1e-10 cells short (15km: col 839.4999999998 for 839.5), so validation judged the neighbouring cell. This was the
  "side slope 1 point over" failure of D1's refined 15km cascade route, and D0b's hillside `validation_failed` piece
  (3 432–3 943 m, 110% + 8.4 points). The D0b 15km self-crossing piece (979–1 559 m) is a geometry failure and remains.
- **Cascade guard** (commit 74924d0): a cascade route that fails `describe_route` unrefined is not refined
  (`used: false`, reason names the errors). Since the tie fix, the 15km weighted cascade route validates unrefined,
  so the guard did not fire on any case.

D2, D3 and D4 are not built. The full suite has 189 tests, all passing.

Benchmarks: 600 s warm, `workers = auto`, one case per process (scratchpad runner `rss_run.py`), each after a serial
`_measure` check (1.29–1.30 M calls/s). Results and scripts are in `.trail-planner/benchmarks/part-d-acceptance-20261124/`
(`comparison.json`, `comparison.txt`). They are compared with Part B acceptance (`part-b-acceptance-20261122/`, auto1 and
auto2, all six cases in one `benchmark` process) and with the DM and D1 runs.

| case | reported routes (cost, status, fine check / violations, `KEPT_BREAKS` in the chosen attempt) | profile attempts | cascade (status, weighted, used) | peak RSS | memory_limit stops / re-runs | wall s (Part B auto1 / auto2 → D) | vs Part B |
|---|---|---|---|---|---|---|---|
| 5km-slocan-valley | 8 587.27 valid, pass, 0; 9 345.00 valid, pass, 0 | reasonably_fit valid | valid, no, used | 3.8 GB | 0 / 0 | 205 / 170 → 175 | identical |
| 15km-slocan-valley | 96 809.19 valid_coarse_only, fail 107 (90 grade + 16 side in kept-coarse pieces, 1 grade refined), 8 (5 time_limit, 2 corridor_exhausted, 1 validation_failed crossing) | reasonably_fit valid | memory_limit (exact rung), weighted 121 498, not used (refined 118 291, 2 rejected: coarse refinement scores the same and is cheaper) | 11.7 GB | cascade's exact rung 1 / 1 merge re-run (crossing piece 979 m, also in DM and D1) | 2 135 / 2 000 → 1 371 | identical |
| 30km-north-west | 106 696.52 vco, fail 5, 1 (time_limit); 109 630.37 vco, fail 2, 0; 110 154.10 vco, fail 5, 1; 112 665.72 vco, fail 5, 1 | reasonably_fit valid | skipped (5% on finer data) | 4.6 GB | 0 / 0 | 1 872 / 1 867 → 1 244 | routes 1, 3, 4 differ (D1 item 7), = D1 |
| hillside-polygon | 36 311.15 valid, pass, 0 | advanced valid | valid, no, not used (refined 30 273.66, 1 rejected) | 6.7 GB | 0 / 0 | 1 576 / 1 565 → 772 | differs (validation fix) |
| 7km-lidar-edge | 34 099.79, 34 944.77, 36 798.99, all valid, no fine data under them, 0 | beginner infeasible, reasonably_fit valid | skipped (23 m grid) | 1.4 GB | 0 / 0 | 18 / 18 → 18 | identical |
| steep_lidar_climb | 30 343.12 valid, pass, 0, `escalated_from: beginner` | beginner infeasible, reasonably_fit infeasible, advanced valid | valid, no, used | 11.8 GB | 0 / 0 | 1 266 / 1 275 → 1 259 | identical |

(vco = `valid_coarse_only`.)

Changes against Part B acceptance, by cause:
- **DM (memory).** Part B's memory re-runs are gone: steep_lidar_climb re-solved corridors 0 and 4 alone, and
  hillside-polygon re-ran 3 pieces after `memory_limit`; neither does now. Peak RSS: steep 14.6 → 11.8 GB, 15km 22.8 →
  11.7 GB. The same routes. 15km's cascade still ends `memory_limit` on some runs (Part B auto2, the cascade-guard run,
  this one) and `time_limit` on others (Part B auto1, DM, D1). With `memory_limit_mb` unset the limit is 0.6 × the
  memory available when the search starts, so it is the run's free memory that decides, not the code.
- **D1 item 7** (30km-north-west). Attempt 0 (106 696.52, one time-limited `KEPT_BREAKS` piece) now beats the re-solve
  (108 374, 0 rejected but its first 1.26 km never compared with the LiDAR). Routes 3 and 4 change the same way (110 315.72
  → 110 154.10, 112 827.34 → 112 665.72). Fine-check violations: 10, 2, 10, 10 → 5, 2, 5, 5. The best route has one
  `KEPT_BREAKS` piece where Part B's had none, but Part B's route had a stretch the LiDAR never checked.
- **D1 item 6** (15km cascade ladder). The cascade now has a route: weight 10 136 597 (it crosses itself), weight 5
  130 762, weight 3 121 498. The exact rung was seeded with the weight-3 route. That route is refined and loses to the
  refined coarse route on cost (same score otherwise), so the report is unchanged.
- **Validation fix** (hillside-polygon). The piece at 3 432 m that failed composite validation in every earlier run
  (`validation_failed`, merge re-run) is refined. Attempt 0 has 2 `KEPT_BREAKS` pieces instead of 3, so the re-solve
  around them blocks fewer cells and finds a route (it ended `corridor_exhausted` in D0b and D1). That re-solve's
  refinement rejects nothing and wins `refine_score`. The reported route goes from 30 206.06 (Part B; 30 273.66 in DM
  and D1), `valid_coarse_only` with 10 (3) fine-check violations, to 36 311.15 `valid`, fine check passed. It is 20.2%
  costlier than Part B. `refine_score` ranks rejected stretches before cost with no bound on the extra cost (see open
  issues). The Step 1 replay (`validation-fix-20261124/`, workers = 1, cascade off) predicted it: attempt 1 with 0
  rejected stretches, 37 363.7.
- **D1 item 5** (threads to the last lanes). No visible route change: the D1 runs already match.
- Wall time is at most Part B's on every case (5km 175 s against 170–205). No case's peak RSS exceeds 11.8 GB.

Against D1's acceptance targets: `KEPT_BREAKS` in the best routes: 15km 8 → 8, 30km 0 → 1 (above), hillside 3 → 0.
Reported routes failing the fine check: 1 → 0 on hillside, unchanged elsewhere (15km 1, 30km 4). Wall time is not
above Part B on any case.

Open issues:
- Fine pieces where the coarse line breaks a limit still run out of time (15km: 5 `time_limit` pieces; 30km: 1 per
  route). D0b measured the heuristic at a piece's start at only 0.49–0.83 of the real cost: a tighter heuristic for
  fine pieces is the next lever.
- `refine_score` prefers 0 rejected stretches at any extra cost (hillside +20%). A bound such as
  `max_cost_increase_pct` would keep the cheaper route when the cleaner one costs much more, but that is a policy decision.
- 15km's two pieces exhausted at their first expansion and its self-crossing spliced piece ("Left out on purpose",
  D1 item 4) remain.
- The 15km cascade spends ~400–600 s and is not used: its weighted route is 25% costlier than the coarse route.

---

## Left out on purpose (small gain or large run time)

- **Pieces exhausted at their first expansion** (D0b: 2 pieces on 15km-slocan-valley, `corridor_exhausted`
  after 1 state in every search, ×1 and ×2 corridor, seed and exact, although the relaxed field joins
  the ends): the pinned start heading and steep state leave no successor, so no corridor width or
  search time helps. A fix would move the transition cut by a cell or two (local, like D1 item 4); left
  out because it is two pieces in one case.

- **Fine checks inside the coarse A\*** (try the fine data on every rejected coarse step):
  thousands of small searches along a steep face; run time grows with no bound.
- **Fine-informed (optimistic) coarse costs:** more coarse routes that the fine data then
  reject, and more retries.
- **Sub-cell roughness or gentle-ground score per coarse cell:** a proxy for what D2's gate
  measures directly and cheaply on the few blocking stretches. It isn't needed once the gate
  exists.
- **A4b** (re-check easier profiles on the intermediate grid after escalating): it overlaps
  D2, runs only after the expensive escalated search, and costs up to 600 s per easier profile.
- **Next-corridor fallback with `alternatives = false`:** with `alternatives = true` (the
  default) every corridor within the threshold is already refined and checked, and D4 uses them.
- **Re-solving corridors the cost threshold dropped when every route fails the fine check:**
  rare and expensive (more corridor solves and refinements). D0's evidence also points to fine
  searches running out of time, not to wrong corridors.
- **More refinement time:** it would help some time-outs, but at a direct run-time cost. D1
  works inside the existing budgets.
- **A 5 m search of the whole area when the coarse search finds nothing:** expensive; D2 is the
  targeted version.
