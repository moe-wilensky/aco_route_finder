"""Screen recall: does the whole-area screen keep the true best route inside its viable region?

For small square areas inside cached LiDAR tiles, the ground truth is a completed whole-area
lattice A* on the LiDAR at --truth-m spacing (optimal on that grid). The screen (screen.py) then
runs on (a) the LiDAR averaged to --screen-m and (b) the local coarse data alone, LiDAR hidden,
at --coarse-m. With U set to the true optimum's cost, each case records:

- recall: share of the true route's vertices inside the viable region V;
- represented: whether a reported corridor shares a corridor with the true route;
- bound_ratio: SCREEN_SAFETY * F(goal) / true cost; above 1 the screen overestimated (not a bound).

Use it to calibrate screen.SCREEN_MARGIN_PCT and SCREEN_SAFETY: the gate is recall >= 99% and
every true route represented. Cached data only (TRAIL_PLANNER_OFFLINE is set).

Usage (from the project root):
    .venv/bin/python benchmarks/screen_recall.py [--config config.ini] [--tiles 3] [--pairs 2]
        [--side-m 1200] [--truth-m 5] [--screen-m 10] [--coarse-m 23] [--seconds 600] [--profile reasonably_fit]
Writes .trail-planner/benchmarks/screen-recall-<time>.json and prints one line per case.
"""
import argparse
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
import numpy as np
from pyproj import Transformer

os.environ.setdefault("TRAIL_PLANNER_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from aco_router import geodata, screen  # noqa: E402
from aco_router.search import search  # noqa: E402
from aco_router.settings import PROFILES, Constraints, Settings  # noqa: E402
from seam_holdout import candidate_tiles  # noqa: E402


def terrain_for(settings, layers):
    dem, metadata, endpoints, source = geodata.prepare_dem(settings)
    return geodata.terrain_with_layers(dem, metadata, layers, source, None), metadata, endpoints


def cells_of(points_local, meta_from, meta_to, terrain_to):
    local = geodata.from_wgs84(geodata.to_wgs84(points_local, meta_from), meta_to)
    rows = np.clip(np.floor(local[:, 1]/terrain_to.dy+.5).astype(int), 0, terrain_to.elevation.shape[0]-1)
    cols = np.clip(np.floor(local[:, 0]/terrain_to.dx+.5).astype(int), 0, terrain_to.elevation.shape[1]-1)
    return rows, cols, local


def screen_case(terrain, metadata, endpoints, truth_points, truth_meta, cost, settings):
    start, goal = endpoints
    f = screen.fields(terrain, start, goal, settings.constraints, settings.weights)
    if not np.isfinite(f.forward[goal]):
        return {"status": "screen found no route"}
    mask = screen.viable(f, cost, settings.max_cost_increase_pct)
    rows, cols, local = cells_of(truth_points, truth_meta, metadata, terrain)
    corridors, info = screen.corridors(terrain, f, mask, settings.alternative_separation_m, settings.max_overlap_pct)
    shape = screen.route_shape(local, terrain)
    represented = any(screen.same_corridor(shape, c, settings.alternative_separation_m, settings.max_overlap_pct) for c in corridors)
    return {"status": "ok", "resolution_m": float(terrain.dx), "recall": float(mask[rows, cols].mean()), "represented": represented,
            "bound_ratio": float(screen.SCREEN_SAFETY*f.forward[goal]/cost), "corridors": info["corridors"],
            "complete": info["complete"], "viable_area_km2": info["viable_area_km2"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="config.ini")
    parser.add_argument("--tiles", type=int, default=3)
    parser.add_argument("--pairs", type=int, default=2, help="Endpoint pairs per tile")
    parser.add_argument("--side-m", type=float, default=1200, help="Side of each square test area (m)")
    parser.add_argument("--truth-m", type=float, default=5, help="Ground-truth lattice spacing on the LiDAR (m)")
    parser.add_argument("--screen-m", type=float, default=10, help="Screen spacing for the averaged LiDAR (m)")
    parser.add_argument("--coarse-m", type=float, default=23, help="Spacing of the coarse-only screen (local CDED is ~23 m)")
    parser.add_argument("--seconds", type=float, default=600, help="Budget of each ground-truth search")
    parser.add_argument("--profile", default="reasonably_fit")
    args = parser.parse_args(argv)
    base = Settings.from_ini(args.config) if args.config.endswith(".ini") else Settings.from_dict(json.loads(Path(args.config).read_text()))
    base = replace(base, profile=args.profile, constraints=Constraints(**PROFILES[args.profile]), live_view=False, search_polygon=None)
    rng = np.random.default_rng(0)
    cases = []
    for _, tile, wgs in candidate_tiles(base, args.tiles)[:args.tiles]:
        w, s, e, n = wgs
        to_utm = Transformer.from_crs(4326, 32611, always_xy=True)
        to_wgs = Transformer.from_crs(32611, 4326, always_xy=True)
        cx, cy = to_utm.transform((w+e)/2, (s+n)/2)
        half = args.side_m/2
        bounds = list(to_wgs.transform(cx-half, cy-half))+list(to_wgs.transform(cx+half, cy+half))
        for pair in range(args.pairs):
            angle = rng.uniform(0, 2*math.pi)
            r = half*.7
            start, end = to_wgs.transform(cx-r*math.cos(angle), cy-r*math.sin(angle)), to_wgs.transform(cx+r*math.cos(angle), cy+r*math.sin(angle))
            settings = replace(base, bounds=bounds, start_lon=start[0], start_lat=start[1], end_lon=end[0], end_lat=end[1], buffer_m=0.)
            layers = geodata.load_layers(settings, fetch=False)
            case = {"tile": Path(tile).name, "pair": pair, "start": list(start), "end": list(end)}
            truth_t, truth_meta, (ts, tg) = terrain_for(replace(settings, resolution_m=args.truth_m), layers)
            began = time.monotonic()
            truth = search(truth_t, ts, tg, settings.constraints, settings.weights, time_limit_s=args.seconds)
            case["truth"] = {"status": truth.status, "optimal": truth.optimal, "runtime_s": time.monotonic()-began, "expanded": truth.expanded,
                             "cost": truth.metrics["objective_cost"] if truth.metrics else None,
                             "self_crossings": truth.metrics["self_crossings"] if truth.metrics else None}
            if not (truth.optimal and truth.metrics and not truth.metrics["self_crossings"]):
                cases.append(case)
                print(json.dumps(case), flush=True)
                continue
            cost, points = truth.metrics["objective_cost"], truth.metrics["points"]
            averaged = terrain_for(replace(settings, resolution_m=args.screen_m), layers)
            case["lidar_averaged"] = screen_case(*averaged, points, truth_meta, cost, settings)
            with tempfile.TemporaryDirectory(prefix="screen-recall-", dir=base.work_dir) as hidden:
                mrdem = (Path(base.work_dir)/"downloads"/"mrdem").resolve()
                if mrdem.is_dir():
                    (Path(hidden)/"downloads").mkdir()
                    os.symlink(mrdem, Path(hidden)/"downloads"/"mrdem", target_is_directory=True)
                coarse_settings = replace(settings, work_dir=hidden, resolution_m=args.coarse_m)
                try:
                    case["coarse_only"] = screen_case(*terrain_for(coarse_settings, layers), points, truth_meta, cost, settings)
                except geodata.MissingData as exc:
                    case["coarse_only"] = {"status": f"no coarse data cached ({exc})"}
            cases.append(case)
            print(json.dumps(case), flush=True)
    scored = [c for v in ("lidar_averaged", "coarse_only") for c in [x.get(v) for x in cases] if c and c.get("status") == "ok"]
    summary = {"cases": len(cases), "scored": len(scored),
               "min_recall": min((c["recall"] for c in scored), default=None),
               "all_represented": all(c["represented"] for c in scored) if scored else None,
               "max_bound_ratio": max((c["bound_ratio"] for c in scored), default=None),
               "margins_pct": list(screen.SCREEN_MARGIN_PCT), "safety": screen.SCREEN_SAFETY}
    out = Path(base.work_dir)/"benchmarks"/time.strftime("screen-recall-%Y%m%d-%H%M%S.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    geodata.atomic_json(out, {"args": vars(args), "summary": summary, "cases": cases})
    print(json.dumps(summary))
    print(out)


if __name__ == "__main__":
    main()
