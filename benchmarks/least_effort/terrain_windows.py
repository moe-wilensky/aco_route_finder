"""Phase 5 terrain-only reference windows and directional throughput, entirely offline."""
import argparse
from dataclasses import replace
import hashlib
import math
from pathlib import Path

import numpy as np

from least_effort import benchmark, engine, validation
from least_effort.adaptive import SPACING, reduce_grid
from least_effort.contract import BARRIER, EffortParams, TerrainGrid
from least_effort.grass_check import check
from least_effort.settings import Settings


def fixtures():
    for spacing in (2., 2.5):
        terrain = TerrainGrid(np.zeros((64, 96)), np.zeros((64, 96)), spacing, 0, 160, "EPSG:3005")
        a, b = (24, 2), (24, 93)
        # A one-cell gully and a longer, broad valley crossing a ridge.
        terrain.elevation[:49, 34:61] = 50
        terrain.elevation[24, 34:61] = 0
        yield f"gully-{spacing}", terrain, a, b
        terrain.mask[24, 45] = BARRIER
        yield f"valley-{spacing}", terrain, a, b
        terrain.mask[:, 45] = BARRIER
        yield f"disconnected-{spacing}", terrain, a, b
        terrain.elevation[:] = 0
        terrain.mask[:] = 0
        for i, col in enumerate(range(12, 90, 12)):
            terrain.mask[6 if i%2 else 0:64 if i%2 else 58, col] = BARRIER
        yield f"switchbacks-{spacing}", terrain, a, b


def windows(source):
    for row, col in ((200, 200), (450, 300), (540, 120)):
        if row+100 > source.shape[0] or col+100 > source.shape[1]:
            raise ValueError("expected the 2 m Slocan drive grid")
        sl = np.s_[row:row+100, col:col+100]
        grid = TerrainGrid(source.elevation[sl], source.mask[sl], source.cell_m,
                           source.origin_x+col*source.cell_m, source.origin_y-row*source.cell_m, source.crs)
        yield f"slocan-{row}-{col}", grid, (10, 10), (90, 85)


def measure(grid, a, b, params):
    result = engine.walk(grid, params, a, b, fixed_area=True)
    stats = result.stats
    record = {"status": result.status, "expanded": stats["expanded"], "peak_bytes": stats["peak_bytes"],
              "seconds": stats["runtime_s"], "effort_min": None}
    if stats["search_status"] == "optimal":
        path = stats["cells"]
        replay = validation.replay(grid, path, params)
        if not replay.feasible or not math.isclose(result.effort_min, replay.effort_min, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError("independent replay failed")
        record.update(effort_min=result.effort_min, horizontal_m=replay.horizontal_m, cells=path)
        # Keep this shortcut separate from the proof and only accept a feasible line.
        direct = validation.replay(grid, [a] + validation.line(a, b), params)
        if direct.feasible:
            if direct.effort_min + max(1., direct.effort_min)*1e-9 < result.effort_min:
                raise ValueError("feasible graph reference cheaper than optimum")
            score = validation.replay_line(grid, [grid.centre(*a), grid.centre(*b)], params, grid.cell_m/4)
            if score.feasible and not score.barrier_samples and not score.unknown_samples:
                record["direct_line_min"] = score.effort_min
    elif stats["search_status"] != "exhausted_infeasible":
        raise ValueError(f"unresolved search {stats['search_status']}")
    return record


def compare(grid, a, b, params):
    cases = {}
    for variant in ["uniform8", "uniform16"] + [v for v, m in SPACING.items() if m == grid.cell_m]:
        model = replace(grid, directions=16 if variant in ("summary16", "uniform16") else 8)
        if variant in SPACING:
            model, _ = reduce_grid(model, variant, [a, b])
        row = measure(model, a, b, params)
        if variant in SPACING:
            full = cases[f"uniform{model.directions}"]
            row["missed"] = full["effort_min"] is not None and row["effort_min"] is None
            if row["effort_min"] is not None:
                replay = validation.replay(replace(grid, directions=model.directions), row["cells"], params)
                if not replay.feasible or full["effort_min"] is None or replay.effort_min + 1e-9 < full["effort_min"]:
                    raise ValueError("reduced route violates the full fine graph")
                row["excess_min"] = replay.effort_min - full["effort_min"]
        cases[variant] = row
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slocan-grid", type=Path)
    parser.add_argument("--grass", action="store_true")
    parser.add_argument("--output", type=Path, default=Path(benchmark.OUTPUT_ROOT) / "terrain-windows")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    params = EffortParams.from_settings(Settings())
    flat = TerrainGrid(np.zeros((513, 513)), np.zeros((513, 513)), 10., 0, 5130, "EPSG:3005")
    report = {"flat": [], "windows": {}, "settings": Settings().to_dict()}
    for direction in (8, 16):
        for dr in (0, 32, 64, 96, 128, 160, 192, 224, 256):
            row = measure(replace(flat, directions=direction), (256, 256), (256+dr, 512), params)
            row.pop("cells")
            report["flat"].append(row | {"directions": direction, "dr": dr,
                                         "bias": row["horizontal_m"]/math.hypot(dr, 256)/10 - 1})
    for name, grid, a, b in fixtures():
        report["windows"][name] = compare(grid, a, b, params)
    if args.slocan_grid:
        report["sha256"] = hashlib.sha256(args.slocan_grid.read_bytes()).hexdigest()
        for name, grid, a, b in windows(TerrainGrid.load(args.slocan_grid)):
            report["windows"][name] = compare(grid, a, b, params)
            if args.grass:
                report["windows"][name]["grass"] = check(grid, a, b, params)
    benchmark._atomic_json(args.output / "summary.json", report)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
