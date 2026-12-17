# Phase 5 terrain experiments

## Decision

Keep J1 and the existing eight-neighbour default. This is an experimental comparison. The evidence does not yet justify promoting a new representation or calibrated parameters. The map and trail-alignment engine are unchanged.

The uniform 16-direction graph adds the eight signed permutations of (2,1). Each move crosses two intermediate cells. The solver checks both cells, uses a bilinear profile sampled at quarter steps and applies grade and cross-slope costs on each piece. The two off-line samples use a planar continuation if missing. The original eight directions retain their original cost rules. These different sampling conventions can affect rankings independently of bearing.

The reduced graphs use a dense fine raster as backing storage. Summary blocks are 10 m across on a 2.5 m raster. The quadtrees use 20/10/5/2.5 m and 16/8/4/2 m subdivisions. Both quadtree variants use eight directions. A region can merge when relief is at most 4 m, maximum axial grade is at most 20%, and RMS residual from a plane is at most 0.15 m. These are experimental thresholds. Barriers, missing heights, protected endpoints, connectors and optional land-cover boundaries force refinement. Neighbouring leaves in a quadtree differ by at most 2:1 across a shared edge.

Every leaf keeps its fine perimeter. The largest leaves also retain internal diagonals and a cross. Search follows the retained fine steps, so coarse cells cannot create new connections across barriers. This representation can force detours through a leaf, still allocates dense search arrays and can interpolate outside LiDAR. The effort penalties first measured came mostly from a defect (see the correction below). Its cost in time and memory still counts against it. A future experiment should compare exact internal portal-to-portal transfers before expanding the performance matrix.

## Correction, December 17

Four defects affected the results recorded below. All are fixed. The matrix
has not been rerun.

- The cells a reduction leaves out were marked as barriers, which also closed
  every diagonal beside them. Leaf diagonals could not be walked. They are now
  inactive: no path stands on them, but they do not close a diagonal. The
  native extension must be rebuilt.
- Quadtree balancing stopped after three passes and could leave 4:1 neighbours.
- A journey lost its earlier result when a grown reduced grid passed the 16 GiB
  budget. It now keeps the round before, as the other growth limits do.
- The common replay scored route parts outside its grid on clamped edge heights.
  It now counts them (outside_pieces, outside_m) and the leg is not feasible.

The window comparison was repeated with the corrected reduction
(terrain-windows-20261217). Excess is over the full graph with the same
directions. The uniform results are unchanged.

| Window | Reduction | Before | After |
|---|---|---:|---:|
| Slocan 200-200 | Tree 16 | 17.3% | 1.6% |
| Slocan 450-300 | Tree 16 | 17.8% | 1.2% |
| Slocan 540-120 | Tree 16 | 18.0% | 2.1% |
| Synthetic valley, 2.5 m | Tree 20 | 9.4% | 0.5% |
| Synthetic valley, 2.5 m | Summary 8 | 11.5% | 0.0% |
| Synthetic valley, 2.5 m | Summary 16 | 9.3% | 1.1% |

Every summary and tree result in the sections below predates these fixes:
effort, times, replay failures and the Slocan Park refusals. Zero failures on
the common replay did not rule out parts that its grid does not cover, on any
graph.

## Reproduction

Run in the repository virtual environment with the native extension rebuilt. Keep source revisions fixed during trials. The comparison is offline and uses saved Phase 4g inputs. The following runs the six variants for a single case.

```bash
B=.trail-planner/least-effort/benchmarks
.venv/bin/python -m least_effort benchmark --engine terrain --offline \
  --terrain uniform8,uniform16,summary8,summary16,quadtree20,quadtree16 \
  --cases slocan-drive --repeat 5 --seconds 600 \
  --baseline "$B/baseline-20261213/rerun-layers,$B/baseline-20261213" \
  --output "$B/terrain-20261216/slocan-six"
.venv/bin/python -m least_effort benchmark --engine grass --offline
.venv/bin/python benchmarks/least_effort/terrain_windows.py \
  --slocan-grid .trail-planner/least-effort/terrain/1acad8da7b7ad3e6baec5cdc/grid.npz --grass
```

The grid above comes from the quadtree16 trial on Slocan drive. Omit both window options for synthetic fixtures only. The window runner uses exact same-graph comparisons against feasible paths, including replays of reduced paths on the corresponding full fine graph. The separate GRASS command checks orientation on a synthetic slope. GRASS uses unit friction and independent travel costs. Its path geometry is replayed in Python. The absolute GRASS values have different units from the engine.

The terrain benchmark writes a summary, per-variant strategy records with growth, checks, memory and timing, and routes.geojson. Each variant has a cold process and a fresh process for the warm series. The common replay uses the finest accepted backing grid in the run and samples only terrain legs. Inspect barrier samples, unknowns and infeasible pieces before interpreting effort. The common line replay is a diagnostic and cannot certify feasibility at every barrier corner. Same-graph proof and independent graph replay remain separate.

## Evidence from 2026-12-16

- Nine flat bearings at 10 m gave worst distance excess of 8.18% for eight directions and 2.74% for sixteen. The synthetic gully, blocked gully with valley alternative, disconnected ridge and switchbacks produced no false crossings or missed connections in the tested variants.
- In three 100 x 100 Slocan LiDAR windows at 2 m, the quadtree increased effort by 17-18% over full eight-direction search (1.2-2.1% once corrected). All 12 GRASS paths from both methods and travel directions replayed feasibly. The slope fixture gave r.walk costs 232 uphill and 152.002 downhill, while r.cost gave 10 both ways.
- Slocan drive had equal primary effort of 5.191659 minutes across all six variants. The five warm median journey times in command order were 0.036, 0.049, 0.113, 0.215, 0.123 and 0.160 seconds. These runs overlapped other tests. Use the timings as exploratory data.
- The 5 km case used one warm repeat per variant. Primary effort in the same order was 74.999, 74.583, 74.994, 74.929, 74.986 and 74.970 minutes. Journey times were 0.352, 0.772, 5.983, 14.464, 6.728 and 12.184 seconds. No primary terrain leg failed the common 2 m line check.
- On the 15 km case, uniform8 and uniform16 returned 334.457 and 324.980 minutes. The 10 m line replay with half-cell sampling found 14.14 m and 9.43 m of infeasible pieces respectively. Maximum descent grades of 48.69% and 51.42% exceeded the configured 45%. The graph paths replayed exactly. The stricter line checks illustrate how averaging elevation across an edge can hide a steep section. Neither result establishes a feasible continuous route.
- The 30 km case returned 554.322 and 552.588 minutes on the two uniform graphs. Both searches flagged the grid edge. A cheaper route outside the area remains possible. Uniform8 had one infeasible piece on line replay and uniform16 had none. The 15 and 30 km results used one warm repeat. All timings predate the two-ring coverage correction. Fresh uniform16 checks on all four cases preserved accepted costs and coverage after the fix. The strict record comparison flagged the added dem_tiers metadata. Comparing all previously recorded fields passed.
- The 7km-lidar-edge candidate had no cached LiDAR or water layers in the 1 km buffer test. The existing 15km-slocan-valley primary instead traversed both source tiers. The 10 m baseline had 1,394 route vertices on the coarse tier and 1,430 on LiDAR. This counts vertices, including network geometry, not distance.
- The 16 GiB preparation check estimates 64 bytes per fine cell and excludes additional network and temporary storage. Slocan Park's Phase 4g final area would require approximately 37 GiB at 2 m under that estimate. A rejected run provides no evidence of infeasibility.

## Completed matrix, December 16–17

All ten ready cases ran with J1, 600 seconds and one warm repeat per variant.
The 56 completed trials passed the benchmark checks and had equal cold and
warm primary results. Of these, 26 were optimal on their graphs and 30 had
incomplete coverage. Peak recorded RSS was 15,090 MiB. Slocan Park's four
remaining trials exceeded the 16 GiB preparation budget at the final expansion
(401,341,980 cells at 2.5 m or 627,071,654 at 2 m). They have no route result.
Some timings overlap tests. Retain the existing defaults.

The table counts infeasible half-cell pieces on primary terrain legs using
the same grid within each row (2 m, except 10 m for Slocan Park). A dash
marks a memory refusal. No barrier samples were recorded. Zero failures
cannot resolve unknown water coverage or prove continuous feasibility.

| Case | Uniform 8 | Uniform 16 | Summary 8 | Summary 16 | Tree 20 | Tree 16 |
|---|---:|---:|---:|---:|---:|---:|
| 5 km | 0 | 0 | 0 | 0 | 0 | 0 |
| 15 km | 173 | 92 | 32 | 24 | 36 | 6 |
| 30 km | 21 | 0 | 5 | 2 | 5 | 2 |
| Hillside | 171 | 171 | 72 | 65 | 72 | 15 |
| Slocan drive | 0 | 0 | 0 | 0 | 0 | 0 |
| Slocan drive-walk | 0 | 0 | 0 | 0 | 0 | 0 |
| Slocan Park | 1 | 1 | – | – | – | – |
| Dense logging | 11 | 0 | 0 | 0 | 0 | 0 |
| Remote wilderness | 267 | 236 | 116 | 89 | 110 | 24 |
| Remote drive-walk | 0 | 0 | 0 | 0 | 0 | 0 |

Rebuild the CSV with effort, warm journey seconds, memory, coverage and
replay counts from the saved case directories. The remote-wilderness retry
replaces the interrupted batch after rebuilding a truncated cached DEM.
Dense logging uses the Phase 4g dense-tiles.ini configuration.

```bash
T=.trail-planner/least-effort/benchmarks/terrain-20261216
.venv/bin/python benchmarks/least_effort/terrain_matrix.py "$T/matrix" \
  "$T/finish/remote-drive-walk" "$T/finish/slocan-park-drive-walk" \
  "$T/retry" > "$T/matrix.csv"
```

## Grade and coverage follow-up

Run from the project root. The diagnostic needs the saved cold GeoJSON and the accepted grid in the trial's work directory. It checks primary terrain legs on each graph's own backing grid. The matrix also compares different graphs on a common grid.

```bash
T=.trail-planner/least-effort/benchmarks/terrain-20261216
.venv/bin/python benchmarks/least_effort/terrain_diagnostics.py \
  "$T"/long/uniform*/*/*-strategies.json > "$T/diagnostics.json"
.venv/bin/python benchmarks/least_effort/terrain_diagnostics.py \
  "$T"/expanded/check-local/uniform*/*/*-strategies.json > "$T/wider.json"
```

**15 km.** All five failures were ordinary diagonals on the first terrain leg. On a diagonal the bilinear elevation profile can curve between two cell centres. The graph tests the average grade over 14.14 m. Half-cell replay splits that length into three 4.71 m pieces. The extended 2:1 moves introduced no failures here.

| Graph | Edge index from zero | Average descent | Steepest sampled descent |
|---|---:|---:|---:|
| uniform8 | 377 | 28.41% | 45.72% |
| uniform8 | 391 | 38.30% | 48.69% |
| uniform8 | 529 | 36.43% | 47.82% |
| uniform16 | 435 | 44.97% | 51.42% |
| uniform16 | 439 | 41.45% | 47.24% |

For each failed diagonal the diagnostic tests both two-step alternatives via the orthogonal neighbours, using graph replay and line replay. It inserts the cheaper feasible one in a copy of the leg and repeats the full line check. Every primary terrain leg then passed. The graph effort increases by 7.63 and 2.29 equivalent seconds respectively. These are feasible local substitutions under the sampled checks. They give no optimality guarantee under a new grade rule. The experiment leaves the exported routes, graph and J1 pins unchanged.

**Cross-check at 2 m.** The same substitutions increased failed distance
from 165.88 to 167.16 m for uniform8 and 88.97 to 90.14 m for uniform16.
Each gained one failed piece. The local fixes do not transfer to the finer
surface. All six 15 km routes failed this check. The finer backing grid can
include interpolated coarse elevations. This is a sensitivity test, not
independent ground truth.

```bash
.venv/bin/python benchmarks/least_effort/terrain_diagnostics.py \
  --common-grid .trail-planner/least-effort/terrain/0c02f6b1ca7bdcf105da1c88/grid.npz \
  "$T"/matrix/15km-slocan-valley/uniform*/*/*-strategies.json
```

**30 km.** The original walk stayed at least 2.125 km inside the grid. The edge flag concerns a possible cheaper alternative outside it. Growth stopped because the exact 10 km water cache entries were missing. Both directions gave the same sequence of coverage flags.

| Buffer and inputs | DEM valid | Edge | Elevation gap | uniform8 min | uniform16 min |
|---|---:|---|---|---:|---:|
| 5 km, original | 100% | yes | no | 554.321 | 552.588 |
| 10 km, added water | 77.37% | no | yes | 554.332 | 552.610 |
| 10 km, additional local DEMs | 98.50% | no | no | 554.332 | 552.610 |

The last row returned optimal for both graphs. The remaining missing elevations could not affect the proof. Growth changes the grid and network discretization, so the small effort differences between buffers compare different graphs. On the wider grid uniform8 still had one diagonal failure, repairable for 1.26 equivalent seconds, and uniform16 had none.

To repeat, use the terrain command with `--cases 30km-north-west --terrain uniform8,uniform16 --repeat 1` and `--existing-config "$T/expanded/config.ini"` or `"$T/expanded/local.ini"` respectively. Use separate output folders. The isolated work directory holds a copy of cached layers with the 10 km BC OpenMaps lakes and rivers added (272 and 22 features), and links to the original downloads and OSM indexes. The local configuration combines the project DEMs with the neighbouring fwa_map_project CDED GeoTIFFs under data/dem/rasters (082e09_e, 082e16_e, 082k04_w and 082k04_e). The original matrix uses the original data throughout.

## Data and calibration

[Source review](../benchmarks/least_effort/sources.json) records catalogue IDs, licences, exclusions and the VRI sample fingerprint. Fetch a bounded sample explicitly with

```bash
.venv/bin/python -m least_effort.vegetation --bounds -117.50 49.69 -117.49 49.70 --max-mib 8
```

Pass the printed directory to the terrain benchmark with `--vegetation`. The fetch retains whole intersecting polygons. The benchmark uses changes in BC land-cover codes only for subdivision. No understory penalty is inferred from canopy closure. Contains information licensed under the [Open Government Licence - British Columbia](https://www2.gov.bc.ca/gov/content?id=A519A56BC2BF44E4A008B33FCF527F61).

Run `benchmark --engine calibration --offline --references MANIFEST.json` through the least-effort CLI. Use small reference windows. The local JSON list has one record per track with `group` (geographic overlap group), `source`, `attribution`, `licence`, `reuse_verified` set to true after review, and relative paths `grid`, `layers`, `gpx`. A nested `sha256` object maps these three file keys to their SHA-256 hex digests. Keep identifying tracks outside Git.

The grid uses TerrainGrid.save at eight directions. The aligned NPZ layers are surface (integer classes in calibration.FACTORS order, 0-9), roughness (nonnegative), streams and bridges (binary). Supply a single continuous outbound GPX segment with private endpoints removed. Match by rasterization, inspect alignment manually and group overlapping journeys together before fitting. The calibration graph is a small explicit terrain graph. It charges one surface class per sample, roughness off mapped surfaces, and a penalty when entering a stream run without a bridge. This experiment does not fit native network or vehicle costs. Holdout groups never enter training. Agreement with a reference optimum is separate from preference ranking against distinct alternatives. The ranking gives half credit to ties, averages within geographic groups and uses a deterministic group bootstrap when at least two groups have alternatives. The solver can stop early where the best route changes. Its weights are kept when they lower the training loss (`fitted`, `loss`, `prior_loss`), and `converged` and `solver` report how it ended. The command fails only without a fit. Malformed records are listed under `rejected`.

No licensed set of independent local recorded journeys was established. Mapped trails are unsuitable as observed choices. Treat fitted weights as exploratory until the reference set, matching quality and held-out performance have been reviewed. The current target is at least 30 independent journeys. Dense vegetation and preference validation remain open.
