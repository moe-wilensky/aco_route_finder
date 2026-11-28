"""Terrain-measuring throughput: how fast `kernels._measure` scores lattice primitives on LiDAR.

Reads a square window around a point on a cached LiDAR GeoTIFF (cached data only), averages it to
the search resolution, builds the primitive library for that spacing and turn radius, and times
`_measure` over every edge of randomly chosen cells. `calls_per_s / edges_per_heading` is the
expansion rate measuring alone allows. `build` times the edge-table build of a square block of
--build-tiles tiles around the centre with the backend's builder. With --search-seconds > 0 a timed
A* search across the window reports the expansion rate actually reached, once measuring every edge
(`search`) and once with edge tables (`search_tables`; with --table-after N they come on after N expansions, plan
step E7; --no-direct skips `search`).

Backends: `serial` builds tables with kernels.build_tiles_serial (one thread), `parallel` with
kernels.build_tiles on --threads threads (default: workers = auto). `cuda` needs the CUDA builder
(plan step C2). `_measure` per call is always timed on one thread.

Usage (from the project root):
    .venv/bin/python benchmarks/measure_throughput.py [--tif PATH] [--lat LAT --lon LON]
        [--resolution 2.09] [--radius R (default: the profile's)] [--side-m 2400] [--cells 20000] [--profile advanced]
        [--backend serial|parallel|cuda] [--threads N] [--build-tiles 16] [--search-seconds 20] [--table-after N] [--no-direct] [--seed 0]
Writes .trail-planner/benchmarks/measure-<time>.json and prints a summary.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

# aco_router sets the Numba threading-layer default, which Numba reads when it is first imported.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from aco_router import kernels  # noqa: E402
import numba  # noqa: E402
from numba import njit  # noqa: E402
import numpy as np  # noqa: E402
import rasterio  # noqa: E402
from rasterio.enums import Resampling  # noqa: E402
from rasterio.windows import from_bounds  # noqa: E402
from pyproj import Transformer  # noqa: E402
from aco_router.search import EDGE_TILE, build_threads, edge_entry_bytes, measure_args, packed_library, search, set_threads  # noqa: E402
from aco_router.settings import PROFILES, Constraints, Settings, Weights  # noqa: E402
from aco_router.terrain import Terrain  # noqa: E402

WORK_DIR = Path(".trail-planner")
BACKENDS = ("serial", "parallel", "cuda")


def first_lidar(work_dir, side_m):
    """First cached LiDAR GeoTIFF that can hold the window (single LidarBC tiles are about 1.9 x 1.4 km)."""
    for path in sorted((work_dir/"downloads").glob("*.tif")):  # mrdem/ holds the only non-LiDAR downloads
        with rasterio.open(path) as src:
            if min(src.bounds.right-src.bounds.left, src.bounds.top-src.bounds.bottom) >= side_m:
                return path
    raise SystemExit(f"No cached LiDAR GeoTIFF in {work_dir/'downloads'} spans {side_m} m; pass --tif or a smaller --side-m")


def read_window(path, lat, lon, side_m, resolution):
    """Window of side_m around (lat, lon) (tile centre when None), averaged to resolution; NaN = no data."""
    with rasterio.open(path) as src:
        if lat is None or lon is None:
            x, y = (src.bounds.left+src.bounds.right)/2, (src.bounds.bottom+src.bounds.top)/2
        else:
            x, y = Transformer.from_crs(4326, src.crs, always_xy=True).transform(lon, lat)
        size = max(2, int(round(side_m/resolution)))
        half = size*resolution/2
        window = from_bounds(x-half, y-half, x+half, y+half, src.transform)
        dem = src.read(1, window=window, out_shape=(size, size), resampling=Resampling.average,
                       boundless=True, masked=True, fill_value=src.nodata).astype(np.float64)
        to_wgs = Transformer.from_crs(src.crs, 4326, always_xy=True)
        centre = to_wgs.transform(x, y)
    return np.flipud(dem.filled(np.nan)), centre  # row 0 at the south edge, as in prepare_dem


@njit(cache=True)
def measure_all(cells, elevation, blocked, streams, gx, gy, dx, dy, corridor, use_corridor,
                e_start, e_len, px, py, psin, pcos, pk, limits, z, dist, wet, nr_, nc_, lidar):
    """Every edge from every cell, as astar_chunk's expansion loop calls _measure; returns the valid count."""
    valid = 0
    for k in range(cells.shape[0]):
        r, c = cells[k, 0], cells[k, 1]
        for e in range(e_len.shape[0]):
            ok, distance, ascent, descent, side_exp, grade_exp, curve, crossings, n = kernels._measure(
                r, c, e, elevation, blocked, streams, gx, gy, dx, dy, corridor, use_corridor,
                e_start, e_len, px, py, psin, pcos, pk, limits, z, dist, wet, nr_, nc_, lidar)
            if ok:
                valid += 1
    return valid


def time_measure(terrain, arrays, limits, cells):
    buf = int(arrays["e_len"].max())
    scratch = (np.empty(buf), np.empty(buf), np.zeros(buf, np.bool_), np.empty(buf, np.int64), np.empty(buf, np.int64))
    args = (np.ascontiguousarray(terrain.elevation), terrain.blocked, terrain.streams,
            np.ascontiguousarray(terrain.gx), np.ascontiguousarray(terrain.gy), float(terrain.dx), float(terrain.dy),
            np.ones((1, 1), np.bool_), False, arrays["e_start"], arrays["e_len"], arrays["px"], arrays["py"],
            arrays["psin"], arrays["pcos"], arrays["pk"], limits, *scratch, np.ascontiguousarray(terrain.lidar))
    measure_all(cells[:1], *args)  # compile outside the timing
    began = time.perf_counter()
    valid = measure_all(cells, *args)
    elapsed = time.perf_counter()-began
    calls = len(cells)*len(arrays["e_len"])
    return {"calls": calls, "valid": int(valid), "valid_pct": round(100*valid/calls, 2), "elapsed_s": round(elapsed, 3),
            "calls_per_s": round(calls/elapsed), "ns_per_call": round(elapsed/calls*1e9, 1)}


def time_build(terrain, arrays, constraints, weights, count):
    """Edge tables of a square block of about `count` tiles around the window centre, as search builds them."""
    rows, cols = terrain.elevation.shape
    tile_rows, tile_cols = -(-rows//EDGE_TILE), -(-cols//EDGE_TILE)
    side = max(1, min(int(round(count**.5)), tile_rows, tile_cols))
    r0, c0 = (tile_rows-side)//2, (tile_cols-side)//2
    tiles = np.array([(r0+a)*tile_cols+c0+b for a in range(side) for b in range(side)], np.int64)
    edges = len(arrays["e_len"])
    size = len(tiles)*EDGE_TILE*EDGE_TILE*edges
    words = kernels.steep_words(arrays["e_len"])
    out = (np.empty(size, np.uint8), np.empty(size), np.empty((size, words), np.uint64))
    args = measure_args(terrain, arrays, constraints, weights)
    threads = build_threads()
    builder = kernels.build_tiles if threads > 1 else kernels.build_tiles_serial
    builder(tiles[:1], np.zeros(1, np.int64), EDGE_TILE, *out, *args)  # compile outside the timing
    began = time.perf_counter()
    builder(tiles, np.arange(len(tiles), dtype=np.int64), EDGE_TILE, *out, *args)
    elapsed = time.perf_counter()-began
    cells = len(tiles)*EDGE_TILE*EDGE_TILE
    return {"builder": builder.__name__, "threads": threads, "tiles": len(tiles), "cells": cells,
            "elapsed_s": round(elapsed, 3), "s_per_tile": round(elapsed/len(tiles), 4),
            "cells_per_s": round(cells/elapsed), "calls_per_s": round(cells*edges/elapsed), "steep_words": words,
            "mb_per_tile": round(EDGE_TILE*EDGE_TILE*edges*edge_entry_bytes(words)/1024**2, 2),
            "valid_pct": round(100*float(out[0].mean()), 2)}


def time_search(terrain, constraints, weights, seconds, use_tables, tables_after=None):
    """A* between two valid cells near opposite corners, stopped after `seconds` (tables from tables_after expansions)."""
    rows, cols = terrain.elevation.shape
    free = np.argwhere(~terrain.blocked)
    pick = lambda r, c: tuple(int(v) for v in free[np.argmin((free[:, 0]-r)**2+(free[:, 1]-c)**2)])
    start, goal = pick(rows*.2, cols*.2), pick(rows*.8, cols*.8)
    search(terrain, start, goal, constraints, weights, time_limit_s=.5, use_tables=use_tables)  # compile outside the timing
    began = time.monotonic()
    result = search(terrain, start, goal, constraints, weights, time_limit_s=seconds, use_tables=use_tables,
                    tables_after=tables_after if use_tables else None)
    elapsed = time.monotonic()-began
    return {"start": list(start), "goal": list(goal), "status": result.status, "expanded": result.expanded,
            "elapsed_s": round(elapsed, 2), "expansions_per_s": round(result.expanded/elapsed), "edge_tables": result.edge_tables}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--tif", type=Path, help="cached LiDAR GeoTIFF (default: first in .trail-planner/downloads/ spanning --side-m)")
    parser.add_argument("--lat", type=float)
    parser.add_argument("--lon", type=float)
    parser.add_argument("--resolution", type=float, default=2.09)
    parser.add_argument("--radius", type=float, help="min_turn_radius_m of the primitive library (default: the profile's)")
    parser.add_argument("--side-m", type=float, default=2400)
    parser.add_argument("--cells", type=int, default=20000)
    parser.add_argument("--profile", default="advanced", choices=list(PROFILES), help="limits used while measuring")
    parser.add_argument("--backend", default="serial", choices=BACKENDS)
    parser.add_argument("--threads", type=int, help="threads of the parallel backend (default: workers = auto)")
    parser.add_argument("--build-tiles", type=int, default=16, help=f"tiles ({EDGE_TILE}x{EDGE_TILE} cells) in the timed table build")
    parser.add_argument("--search-seconds", type=float, default=20, help="timed A* search; 0 skips it")
    parser.add_argument("--table-after", type=int, help="expansions the tables search measures directly first (E7; default 0)")
    parser.add_argument("--no-direct", action="store_true", help="skip the measured search")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=WORK_DIR/"benchmarks")
    args = parser.parse_args()
    if args.backend == "cuda":
        parser.error("backend cuda needs the CUDA builder (plan step C2)")
    if args.backend == "parallel" and not kernels.threading_layer():
        parser.error("backend parallel needs a Numba threading layer (tbb or omp); none loaded")
    threads = set_threads(1 if args.backend == "serial" else args.threads or Settings().worker_count())

    path = args.tif or first_lidar(WORK_DIR, args.side_m)
    dem, centre = read_window(path, args.lat, args.lon, args.side_m, args.resolution)
    if np.isfinite(dem).mean() < .5:
        raise SystemExit(f"{path}: under half the window has data; pass --lat/--lon inside the tile")
    terrain = Terrain(dem, args.resolution, args.resolution)
    if args.radius is None:
        args.radius = PROFILES[args.profile]["min_turn_radius_m"]
    constraints = Constraints(**{**PROFILES[args.profile], "min_turn_radius_m": args.radius})
    weights = Weights()
    arrays, _, n_heading, max_edges = packed_library(terrain.dx, terrain.dy, args.radius, True)
    limits = np.array([constraints.max_grade_pct, constraints.sustained_grade_pct, constraints.max_steep_m,
                       constraints.recovery_m, constraints.min_turn_radius_m, constraints.max_side_slope_pct,
                       constraints.coarse_grade_margin_pct], float)
    free = np.argwhere(~terrain.blocked)
    rng = np.random.default_rng(args.seed)
    cells = np.ascontiguousarray(free[rng.choice(len(free), min(args.cells, len(free)), replace=False)], np.int64)

    edges = len(arrays["e_len"])
    library = {"edges": edges, "headings": n_heading, "max_per_heading": max_edges,
               "edges_per_heading": round(edges/n_heading, 2),
               "samples_mean": round(float(arrays["e_len"].mean()), 1), "samples_max": int(arrays["e_len"].max())}
    measure = time_measure(terrain, arrays, limits, cells)
    measure["expansions_cap_per_s"] = round(measure["calls_per_s"]/library["edges_per_heading"])
    report = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "tif": str(path), "centre_lonlat": [round(v, 6) for v in centre],
        "window": {"shape": list(dem.shape), "valid_pct": round(100*float(np.isfinite(dem).mean()), 1)},
        "environment": {"cpu_count": os.cpu_count(), "numba": numba.__version__, "threading_layer": kernels.threading_layer(),
                        "threads": threads},
        "library": library, "measure": measure, "build": time_build(terrain, arrays, constraints, weights, args.build_tiles),
        "search": time_search(terrain, constraints, weights, args.search_seconds, False) if args.search_seconds > 0 and not args.no_direct else None,
        "search_tables": time_search(terrain, constraints, weights, args.search_seconds, True, args.table_after) if args.search_seconds > 0 else None,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    out = args.output/f"measure-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(report, indent=1))
    print(f"window {dem.shape[0]}x{dem.shape[1]} at {args.resolution} m, {edges} edges ({library['edges_per_heading']}/heading, "
          f"{library['samples_mean']} samples mean, {library['samples_max']} max)")
    print(f"_measure [{args.backend}]: {measure['calls_per_s']:,} calls/s ({measure['ns_per_call']} ns/call, "
          f"{measure['valid_pct']}% valid) -> at most {measure['expansions_cap_per_s']:,} expansions/s")
    b = report["build"]
    print(f"table build [{b['builder']}, {b['threads']} thread(s), {report['environment']['threading_layer']}]: {b['tiles']} tiles in "
          f"{b['elapsed_s']} s = {b['s_per_tile']} s/tile, {b['calls_per_s']:,} calls/s, {b['steep_words']} steep word(s), "
          f"{b['mb_per_tile']} MB/tile")
    for name, label in (("search", "A* search, measured"), ("search_tables", "A* search, edge tables")):
        if report[name]:
            s, t = report[name], report[name]["edge_tables"]
            built = (f", {t['tiles_built']} tiles built in {t['build_s']} s on {t['threads']} thread(s), "
                     f"{t['tiles_direct']} direct" if t["used"] else "")
            print(f"{label}: {s['expanded']:,} expansions in {s['elapsed_s']} s = {s['expansions_per_s']:,}/s ({s['status']}{built})")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
