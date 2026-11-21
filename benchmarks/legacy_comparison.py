"""Reproducible ACO vs A* comparison under equal wall-clock budgets.

The retired ACO engine is extracted from git history (commit f43fd92) into a temporary
package, so this script does not depend on the untracked `_archive/` copy. Both engines
run on the same 8-neighbour grid and the same hard constraints, and both results are
judged only by the independent export validator (`aco_router.validation`).

Run from the project root:  .venv/bin/python benchmarks/legacy_comparison.py
"""
import argparse
import importlib
import json
import logging
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path
import numpy as np
from pyproj import Transformer
from aco_router.benchmark import case_settings
from aco_router.geodata import atomic_json, load_layers, prepare_dem, terrain_with_layers, to_wgs84
from aco_router.search import search
from aco_router.settings import Settings, Weights
from aco_router.terrain import Terrain
from aco_router.validation import check_export

LEGACY_COMMIT = "f43fd92"
LEGACY_MODULES = ["config.py", "environment.py", "ant.py", "solver.py", "numba_solver.py", "iteration_logger.py"]


def load_legacy(directory):
    """Extract only the CPU/Numba ACO modules (no CuPy GPU path) as package `legacy_aco`."""
    root = Path(directory) / "legacy_aco"
    (root / "core").mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "core" / "__init__.py").write_text("")
    for name in LEGACY_MODULES:
        source = subprocess.run(["git", "show", f"{LEGACY_COMMIT}:src/aco_router/core/{name}"],
                                check=True, capture_output=True, text=True).stdout
        (root / "core" / name).write_text(source)
    sys.path.insert(0, str(directory))
    logging.getLogger("legacy_aco").setLevel(logging.WARNING)
    config = importlib.import_module("legacy_aco.core.config")
    return config, importlib.import_module("legacy_aco.core.environment"), importlib.import_module("legacy_aco.core.solver")


def run_aco(legacy, dem, resolution, start, goal, max_grade, budget_s, num_ants):
    config, environment, solver = legacy
    constraints = config.RouteConstraints(max_segment_grade=max_grade)
    env = environment.Environment(dem, resolution, goal[0], goal[1], constraints)
    aco = solver.ACOSolver(env, config.ACOConfig(num_ants=num_ants, iterations=1), constraints, *start, *goal)
    began, iteration, nearest = time.monotonic(), 0, None
    while time.monotonic() - began < budget_s:
        ants, diversity = aco.run_single_iteration(iteration)
        for ant in ants:
            # Without a successful ant, judge the one that ended closest to the destination.
            if ant.path:
                gap = float(np.hypot(ant.path[-1][0] - goal[0], ant.path[-1][1] - goal[1]))
                if nearest is None or gap < nearest[0]:
                    nearest = (gap, list(ant.path))
        if iteration == 0:
            # Size the adaptive schedule to the budget, as a fixed iteration count would be.
            aco.config.iterations = max(1, int(budget_s / max(time.monotonic() - began, 1e-3)))
        alpha, beta, rho = aco.adapt_parameters(min(iteration, aco.config.iterations - 1), diversity)
        aco.update_pheromones_mmas(ants, rho)
        iteration += 1
    best = aco.best_ant
    path = best.path if best else (nearest[1] if nearest else [])
    return {"iterations": iteration, "runtime_s": time.monotonic() - began,
            "path": [tuple(map(int, p)) for p in path], "reached_goal": bool(best and best.reached_goal),
            "selected": "best successful ant" if best else "ant ending nearest the destination"}


def judge(path_cells, terrain, metadata, settings):
    if not path_cells:
        return {"valid": False, "errors": ["no path"]}
    coordinates = to_wgs84([[c * terrain.dx, r * terrain.dy] for r, c in path_cells], metadata)
    errors = check_export(coordinates, terrain.elevation, terrain.blocked, metadata, settings)
    distance = float(sum(np.hypot((c1 - c0) * terrain.dx, (r1 - r0) * terrain.dy)
                         for (r0, c0), (r1, c1) in zip(path_cells, path_cells[1:])))
    return {"valid": not errors, "errors": errors, "distance_m": distance, "last_cell": list(path_cells[-1])}


def compare(legacy, terrain, metadata, settings, start, goal, budget_s, num_ants):
    limits = replace(settings.constraints, min_turn_radius_m=0)
    # ACO knows only elevation: encode barriers as impassable cliffs.
    dem = np.where(terrain.blocked, 1e6, terrain.elevation).astype(np.float32)
    aco = run_aco(legacy, dem, terrain.dx, start, goal, limits.max_grade_pct / 100, budget_s, num_ants)
    # ACO minimised length, so A* compares on length alone.
    astar = search(terrain, start, goal, limits, Weights(0, 0, 0, 0, 0, 0), construction=False, time_limit_s=budget_s)
    cells = [start] + [terrain.cell(s.points[-1]) for s in astar.segments] if astar.segments else []
    grid = replace(settings, construction=False, constraints=limits)
    return {"budget_s": budget_s,
            "aco": {k: aco[k] for k in ("iterations", "runtime_s", "reached_goal", "selected")} | judge(aco["path"], terrain, metadata, grid),
            "astar": {"status": astar.status, "optimal": astar.optimal, "runtime_s": astar.runtime_s,
                      "expanded": astar.expanded} | judge(cells, terrain, metadata, grid)}


def warm_up(legacy):
    """Compile both engines' Numba code first, so budgets measure search, not JIT time."""
    terrain, metadata, settings, start, goal = synthetic(0, size=12)
    run_aco(legacy, terrain.elevation, terrain.dx, start, goal, .5, 0, 10)
    config, environment, solver = legacy
    constraints = config.RouteConstraints()
    env = environment.Environment(terrain.elevation, terrain.dx, goal[0], goal[1], constraints)
    solver.ACOSolver(env, config.ACOConfig(num_ants=10, iterations=1), constraints, *start, *goal).run_single_iteration(0)
    search(terrain, start, goal, replace(settings.constraints, min_turn_radius_m=0), settings.weights, construction=False)


def synthetic(seed, size=40, resolution=10.):
    rng = np.random.default_rng(seed)
    z = np.cumsum(np.cumsum(rng.normal(0, .3, (size, size)), 0), 1) * .1 + rng.uniform(0, .5, (size, size))
    x0, y0 = 450000., 5500000.
    metadata = {"crs": "EPSG:32611", "transform": [resolution, 0, x0, 0, -resolution, y0], "grid_scale_factor": 1.}
    to_ll = Transformer.from_crs(32611, 4326, always_xy=True)
    start, goal = (2, 2), (size - 3, size - 3)
    (slon, elon), (slat, elat) = to_ll.transform([x0 + (start[1] + .5) * resolution, x0 + (goal[1] + .5) * resolution],
                                                 [y0 - (start[0] + .5) * resolution, y0 - (goal[0] + .5) * resolution])
    settings = Settings.from_dict(dict(start_lat=slat, start_lon=slon, end_lat=elat, end_lon=elon, resolution_m=resolution,
                                       profile="reasonably_fit", construction=False, constraints={"min_turn_radius_m": 0}))
    return Terrain(z, resolution, resolution), metadata, settings, start, goal


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--budget", type=float, default=10, help="Seconds per engine per case")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--ants", type=int, default=200)
    parser.add_argument("--cases", default="benchmarks/cases.json")
    parser.add_argument("--case", default=None, help="BC case name (default: first case)")
    parser.add_argument("--output", default=".trail-planner/benchmarks/legacy-comparison.json")
    args = parser.parse_args(argv)
    report = {"legacy_commit": LEGACY_COMMIT, "validator": "aco_router.validation.check_export", "synthetic": [], "bc": None}
    with tempfile.TemporaryDirectory(prefix="legacy-aco-") as directory:
        legacy = load_legacy(directory)
        warm_up(legacy)
        for seed in range(args.seeds):
            terrain, metadata, settings, start, goal = synthetic(seed)
            report["synthetic"].append({"seed": seed} | compare(legacy, terrain, metadata, settings, start, goal, args.budget, args.ants))
            print(json.dumps(report["synthetic"][-1]), flush=True)
        cases = json.loads(Path(args.cases).read_text())["cases"]
        case = next(c for c in cases if args.case in (None, c["name"]))
        settings = case_settings(Settings.from_ini("config.ini"), case, Path(".trail-planner"))
        settings = replace(settings, construction=False, constraints=replace(settings.constraints, min_turn_radius_m=0))
        dem, metadata, (start, goal) = prepare_dem(settings)
        terrain = terrain_with_layers(dem, metadata, load_layers(settings))
        report["bc"] = {"case": case["name"]} | compare(legacy, terrain, metadata, settings, start, goal, args.budget, args.ants)
        print(json.dumps(report["bc"]), flush=True)
    atomic_json(args.output, report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
