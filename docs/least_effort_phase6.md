# Phase 6 CPU performance, December 17, 2026

Keep J1 and eight directions. Reuse the prepared grid and pedestrian graph
within an offline uniform-grid journey when only the road margin grows.
Attach each vehicle graph to the original pedestrian graph so parking splits
cannot accumulate. A larger walking area always triggers fresh preparation.
Online road fetches can change shared tiles and adaptive reduction depends
on parking, so both still prepare each round. No persistent format changes.

## Measurements

WSL, 23 GiB RAM, 177 GiB disk free, RTX 2060 SUPER idle during the CPU
experiment. Cold means rebuilding derived terrain and networks from local
sources with DEM mosaics available. Each case ran in a separate process.
Warm values are medians of three subsequent runs. Times in seconds include
growth and exclude independent replay. First is the earliest provisional
candidate. Proof is for the selected grid. Total includes comparisons.
RSS is the process high-water mark including replay. Disk counts distinct
derived terrain and network cache files used per case, excluding raw sources.

| Case | Cold prep before → after | Warm prep before → after | Warm total before → after | First | Proof | RSS MiB | Disk MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Slocan drive-walk | 27.0 → 26.1 | 1.34 → 0.89 | 1.45 → 1.01 | 0.63 | 1.00 | 566 | 2.9 |
| Hillside | 216.9 → 225.0 | 11.33 → 9.98 | 12.48 → 11.13 | 1.03 | 11.10 | 2477 | 27.8 |
| Remote drive-walk | 254.9 → 244.1 | 18.07 → 17.33 | 27.63 → 26.92 | 1.37 | 23.98 | 2796 | 58.6 |
| 5 km | 20.0 → 19.9 | 1.06 → 1.03 | 1.40 → 1.37 | 1.35 | 1.35 | 523 | 9.4 |
| 15 km | 85.3 → 79.4 | 7.48 → 7.56 | 14.22 → 14.50 | 4.42 | 14.43 | 883 | 57.4 |
| 30 km | 38.1 → 38.9 | 1.40 → 1.44 | 4.11 → 4.12 | 3.93 | 3.93 | 802 | 22.4 |

The first three cases reused the walk inputs on one, three and one rounds
respectively. The others are controls. One cold run per revision cannot
establish a cold speedup. All 24 candidate runs matched baseline inputs,
status, coverage, exact effort and seeded stop counts across every round
and policy. Proven paths passed graph replay. Hillside, remote and 30 km
still report incomplete coverage. The Phase 5 line-replay caveats remain.
Disk use was unchanged.

The native driving solver took 0.067 s with the 60 km cap and 0.031 s
uncapped on Slocan drive-walk. Remote took 1.479 s and 1.243 s respectively
across all rounds. Removing the cap changed the remote area and added a
fourth round, raising total time to 50.93 s including 37.86 s preparation.
These are different queries. The remote aggregate misses the 1 s driving
target, but driving accounts for under 6% of either total. Defer a road index.

Profiling showed repeated DEM discovery and cached input loading on road
growth. GPU derivatives would leave this work in place. The 15 km case
spent 6.64 s searching across two different grids. Phase 4g already measured
settled-field reuse at fixed destinations. No new persistent field cache,
overlay, GPU dependency or change to access policies was justified here.
The repeated-destination target remains unverified for this revision.

## Reproduction

Use the same offline strategy snapshots and unchanged source data for both
runs. Run the first command on the pre-reuse source with the benchmark
script available, then the comparison on the updated source. Use a fresh
output parent. The recorded runs are under perf-20261217.

```bash
export TRAIL_PLANNER_OFFLINE=1
B=.trail-planner/least-effort/benchmarks
I=$B/strategies-20261215/4g
P=$B/perf-repeat
cases=("$I"/{slocan-drive-walk,hillside-polygon,5km-slocan-valley,15km-slocan-valley,30km-north-west,remote-drive-walk}-strategies.json)
run=(.venv/bin/python benchmarks/least_effort/performance.py --repeat 3)
"${run[@]}" "${cases[@]}" --output "$P/base"
"${run[@]}" "${cases[@]}" --output "$P/reuse" --reference "$P/base"
"${run[@]}" "$I"/{slocan-drive-walk,remote-drive-walk}-strategies.json --output "$P/uncapped" --uncapped
```
