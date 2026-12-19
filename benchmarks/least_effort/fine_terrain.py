"""D1 (completion plan): why primary terrain walks fail a fine terrain check. Separates three causes per graph step:

- `sampling`: the 10 m surface itself: the step's grade between its ends passes, but half-cell pieces of the same
  bilinear surface break a limit (a diagonal's profile curves between two cell centres);
- `micro_relief`: on native LiDAR the step breaks a limit over a short window (`--short-m`, 2 m, as
  aco_router.validation.fine_check measures) but not over a walking-scale window (`--walk-m`, 10 m);
- `steep`: on native LiDAR the step breaks a limit over the walking-scale window too.

Each step's metres are counted once per class it shows (a step can be both sampling and steep). Only terrain legs
are judged (network legs follow mapped lines). LiDAR is read from the cached LidarBC tiles
(`<work_dir>/downloads/*.tif` with a `.json` sidecar), bilinear, NaN outside them; a window touching NaN is not
judged. Uses a journey benchmark's output (`<case>-journey.json` and `summary.json`, for the grid and settings).

    .venv/bin/python benchmarks/least_effort/fine_terrain.py .trail-planner/least-effort/benchmarks/b-20261219/gate \\
        --cases 15km-slocan-valley,slocan-park-drive-walk,remote-wilderness [--output FILE]
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import rasterio
import rasterio.windows
from pyproj import Transformer

from least_effort import effort, geodata, validation
from least_effort.contract import EffortParams, TerrainGrid
from least_effort.settings import Settings

STEP_M = .5  # sample spacing along each step


class Lidar:
    """Bilinear samples of the cached LidarBC tiles (1 m, NAD83(CSRS) UTM; points in the grid's CRS are moved into
    each tile's horizontal CRS)."""

    def __init__(self, work_dir, crs):
        from pyproj import CRS
        self.tiles = []
        for path in sorted(Path(work_dir, "downloads").glob("*.tif")):
            if not path.with_suffix(".json").exists():
                continue
            with rasterio.open(path) as src:
                if src.crs is None:
                    continue
                horizontal = CRS.from_user_input(src.crs).sub_crs_list[0] if CRS.from_user_input(src.crs).is_compound \
                    else CRS.from_user_input(src.crs)
                self.tiles.append((path, tuple(src.bounds), src.res,
                                   Transformer.from_crs(crs, horizontal, always_xy=True)))

    def sample(self, gx, gy):
        z = np.full(len(gx), np.nan)
        for path, (w, s, e, n), (rx, ry), move in self.tiles:
            x, y = move.transform(gx, gy)
            inside = (x >= w + rx) & (x <= e - rx) & (y >= s + ry) & (y <= n - ry) & np.isnan(z)
            if not inside.any():
                continue
            with rasterio.open(path) as src:  # only the window the points need
                col, row = ~src.transform * (x[inside], y[inside])
                c_lo, r_lo = int(np.floor(col.min() - .5)) - 1, int(np.floor(row.min() - .5)) - 1
                c_hi, r_hi = int(np.floor(col.max() - .5)) + 3, int(np.floor(row.max() - .5)) + 3
                c_lo, r_lo = max(c_lo, 0), max(r_lo, 0)
                c_hi, r_hi = min(c_hi, src.width), min(r_hi, src.height)
                window = rasterio.windows.Window(c_lo, r_lo, c_hi - c_lo, r_hi - r_lo)
                band = src.read(1, window=window, masked=True).astype(np.float64).filled(np.nan)
            col, row = col - .5 - c_lo, row - .5 - r_lo
            c0, r0 = np.floor(col).astype(int), np.floor(row).astype(int)
            fc, fr = col - c0, row - r0
            ok = (c0 >= 0) & (r0 >= 0) & (c0 + 1 < band.shape[1]) & (r0 + 1 < band.shape[0])
            values = np.full(len(col), np.nan)
            a, b = r0[ok], c0[ok]
            values[ok] = ((band[a, b] * (1 - fc[ok]) + band[a, b + 1] * fc[ok]) * (1 - fr[ok])
                          + (band[a + 1, b] * (1 - fc[ok]) + band[a + 1, b + 1] * fc[ok]) * fr[ok])
            z[np.flatnonzero(inside)] = values
        return z


def window_grades(s, z, half):
    """Grade over a centred window of 2 × half metres at each sample (NaN where the window leaves the line or
    touches a missing height)."""
    lo, hi = s - half, s + half
    ok = (lo >= -1e-9) & (hi <= s[-1] + 1e-9)
    missing = np.r_[0, np.cumsum(~np.isfinite(z))]
    first = np.clip(np.searchsorted(s, lo, side="right") - 1, 0, len(s) - 1)
    last = np.clip(np.searchsorted(s, hi, side="left"), 0, len(s) - 1)
    ok &= missing[last + 1] - missing[first] == 0
    filled = np.where(np.isfinite(z), z, 0.)
    grade = (np.interp(hi, s, filled) - np.interp(lo, s, filled)) / (2 * half)
    return np.where(ok, grade, np.nan)


def breaks(grade, params):
    """Where a signed grade (rise / run) lies outside the effort model's limits."""
    with np.errstate(invalid="ignore"):
        return (grade > params.max_uphill_grade) | (grade < -params.max_downhill_grade)


def leg_steps(points):
    return list(zip(points, points[1:]))


def judge(grid, lidar, params, points, short_m, walk_m):
    """Per graph step of one terrain leg: length, the classes it shows and its worst grades."""
    pts = np.asarray(points, float)
    seg = np.hypot(*np.diff(pts, axis=0).T)
    cum = np.r_[0., np.cumsum(seg)]
    n = max(2, int(math.ceil(cum[-1] / STEP_M)) + 1)
    s = np.linspace(0., cum[-1], n)
    x, y = np.interp(s, cum, pts[:, 0]), np.interp(s, cum, pts[:, 1])
    z = lidar.sample(x, y)
    short, walk = window_grades(s, z, short_m / 2), window_grades(s, z, walk_m / 2)
    out = []
    for k, (a, b) in enumerate(leg_steps(points)):
        length = seg[k]
        if length <= 0:
            continue
        za, zb = validation._bilinear(grid, *a)[0], validation._bilinear(grid, *b)[0]
        ends = (zb - za) / length if math.isfinite(za) and math.isfinite(zb) else math.nan
        pieces = validation.replay_line(grid, [a, b], params, spacing_m=grid.cell_m / 2)
        inside = (s >= cum[k]) & (s <= cum[k + 1])
        judged = np.isfinite(short[inside]) & np.isfinite(walk[inside])
        classes = []
        if pieces.infeasible_pieces and math.isfinite(ends) and effort.grade_feasible(ends, params):
            classes.append("sampling")
        if judged.any():
            fine_short = breaks(short[inside][judged], params).any()
            fine_walk = breaks(walk[inside][judged], params).any()
            if fine_walk:
                classes.append("steep")
            elif fine_short:
                classes.append("micro_relief")
        out.append({"step": k, "length_m": float(length), "lidar": bool(judged.any()), "classes": classes,
                    "grid_grade": ends if math.isfinite(ends) else None,
                    "short_grade_max": float(np.nanmax(np.abs(short[inside]))) if judged.any() else None,
                    "walk_grade_max": float(np.nanmax(np.abs(walk[inside]))) if judged.any() else None,
                    "start": [float(v) for v in a]})
    return out


def case_report(root, name, short_m, walk_m):
    run = json.loads((root / f"{name}-journey.json").read_text())
    summary = next(c for c in json.loads((root / "summary.json").read_text()) if c["case"]["name"] == name)
    settings = summary["settings"]
    effort_settings = Settings.from_dict(settings["least_effort"])
    params = EffortParams.from_settings(effort_settings)
    work_dir = settings["settings"]["work_dir"]
    grid = TerrainGrid.load(Path(work_dir) / "least-effort" / "terrain" / summary["grid"]["cache_key"] / "grid.npz")
    lidar = Lidar(work_dir, grid.crs)
    to_grid = Transformer.from_crs(4326, grid.crs, always_xy=True)
    collection = json.loads((root / f"{name}-journey.geojson").read_text())
    steps = []
    for feature in collection["features"]:
        p = feature["properties"]
        if p.get("journey", "primary") != "primary" or p.get("kind") != "walk" or p.get("on") != "terrain":
            continue
        points = [to_grid.transform(*c[:2]) for c in feature["geometry"]["coordinates"]]
        steps += judge(grid, lidar, params, points, short_m, walk_m)
    total = sum(st["length_m"] for st in steps)
    on_lidar = sum(st["length_m"] for st in steps if st["lidar"])
    by = {c: sum(st["length_m"] for st in steps if c in st["classes"]) for c in ("sampling", "micro_relief", "steep")}
    flagged = [st for st in steps if st["classes"]]
    return {"case": name, "effort_min": run["journeys"]["primary"]["effort_min"] if "journeys" in run else None,
            "limits": {"uphill": params.max_uphill_grade, "downhill": params.max_downhill_grade},
            "terrain_m": total, "lidar_m": on_lidar, "failing_m": by,
            "failing_steps": {c: sum(1 for st in steps if c in st["classes"]) for c in by},
            "steps": flagged}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("gate", help="a journey benchmark's output directory")
    parser.add_argument("--cases", default="15km-slocan-valley,slocan-park-drive-walk,remote-wilderness")
    parser.add_argument("--short-m", type=float, default=2.)
    parser.add_argument("--walk-m", type=float, default=10.)
    parser.add_argument("--output")
    args = parser.parse_args()
    reports = [case_report(Path(args.gate), name, args.short_m, args.walk_m) for name in args.cases.split(",")]
    for r in reports:
        print(f"{r['case']}: terrain {r['terrain_m']:.0f} m, on LiDAR {r['lidar_m']:.0f} m; failing "
              + ", ".join(f"{c} {m:.0f} m ({r['failing_steps'][c]} steps)" for c, m in r["failing_m"].items()))
    if args.output:
        Path(args.output).write_text(json.dumps({"short_m": args.short_m, "walk_m": args.walk_m, "cases": reports}))


if __name__ == "__main__":
    main()
