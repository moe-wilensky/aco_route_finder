"""LiDAR holdout test: how well does each way of joining datasets predict terrain we hid?

For each cached LiDAR tile that overlaps coarser local data, part of the tile is hidden (a
straight north-south cut) and treated as coarse-only. Each mosaic variant is scored against the
hidden LiDAR averaged to the search grid, and short route searches across the cut are re-measured
on the hidden LiDAR at its native spacing.

Variants: (a) hard overwrite, (b) symmetric feather, (c) coarse data corrected toward the LiDAR at
its edge, (d) (c) with slopes taken within one dataset, (e) (c) plus re-searching the LiDAR
stretches at their own spacing (the full pipeline, resolution_m = auto).

Usage (from the project root):
    .venv/bin/python benchmarks/seam_holdout.py [--config config.ini] [--tiles N] [--seconds 60]
        [--pairs 2] [--corrections 100,200,300,500,800] [--routes/--no-routes]
Writes .trail-planner/benchmarks/seam-holdout-<time>.json and prints a summary.
"""
import argparse
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import numpy as np
import rasterio
from rasterio.transform import from_origin
from pyproj import Transformer
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from aco_router import geodata  # noqa: E402
from aco_router.planner import find_routes  # noqa: E402
from aco_router.settings import Settings  # noqa: E402
from aco_router.terrain import source_gradient  # noqa: E402

BANDS_M = ((0, 50), (50, 200), (200, 500))
CHORD_M = 10.  # grades on the hidden LiDAR are measured over 10 m chords (1 m LiDAR noise is not trail grade)


def area_settings(base, bounds_wgs, **extra):
    w, s, e, n = bounds_wgs
    return replace(base, bounds=[w, s, e, n], search_polygon=None, start_lon=(w+e)/2, start_lat=(s+n)/2,
                   end_lon=(w+e)/2+1e-6, end_lat=(s+n)/2, **extra)


def candidate_tiles(base, limit):
    """Cached LiDAR tiles (largest valid area first), using the cached valid-data masks."""
    found = []
    for path in sorted((Path(base.work_dir)/"downloads").glob("*.tif")):
        with rasterio.open(path) as src:
            b = geodata.transform_bounds(src.crs, 4326, *src.bounds, densify_pts=21)
            pixel = [abs(src.transform.a), abs(src.transform.e)]
        mask, _, _ = geodata.source_mask(base, {"path": str(path.resolve()), "mtime_ns": path.stat().st_mtime_ns, "pixel_size_m": pixel})
        if mask.mean() >= .2:
            found.append((float(mask.mean()), str(path.resolve()), list(b)))
    found.sort(reverse=True)
    # Spread the order: fullest, partly covered and in between alternate, so a few tiles span both.
    order = sorted(range(len(found)), key=lambda i: (i % 3, i))
    return [found[i] for i in order]


def grid_for(settings, resolution):
    crs, bounds, _ = geodata.search_bounds(settings)
    width, height = math.ceil((bounds[2]-bounds[0])/resolution), math.ceil((bounds[3]-bounds[1])/resolution)
    return crs, from_origin(bounds[0], bounds[3], resolution, resolution), width, height


def slope_pct(dem, source, res):
    gy, gx = source_gradient(dem, source, res, res)
    return np.hypot(gx, gy)*100


def terrain_scores(settings, tile_path, corrections, limit_pct):
    """Coarse-grid comparison of the variants against the hidden LiDAR, by distance from the cut."""
    sources, _ = geodata.discover_local(settings)
    coarse = [s for s in sources if not s["lidar"]]
    if not coarse:
        return None
    resolution = max(.5, round(min(max(s["pixel_size_m"]) for s in coarse)*2)/2)
    crs, transform, width, height = grid_for(settings, resolution)
    tiers = geodata.source_tiers(coarse)
    base, base_source = geodata.mosaic(coarse, tiers, crs, transform, width, height, resolution, settings.seam_correction_m)
    tile = next(s for s in sources if s["path"] == tile_path)
    lidar = geodata._read_layer([tile], crs, transform, width, height, resolution, lambda: False)
    valid = np.isfinite(lidar) & np.isfinite(base)
    if valid.sum() < 200:
        return None
    cut = int(np.median(np.nonzero(valid)[1]))
    visible, hidden = valid & (np.arange(width)[None, :] < cut), valid & (np.arange(width)[None, :] >= cut)
    distance = distance_transform_edt(~visible)*resolution
    truth_slope = slope_pct(np.where(valid, lidar, np.nan), None, resolution)
    stats = {}
    for tier in tiers:
        members = [s for s in coarse if s["tier"] == tier["index"]]
        layer = geodata._read_layer(members, crs, transform, width, height, resolution, lambda: False)
        both = valid & np.isfinite(layer)
        if both.sum() > 50:
            d = (layer-lidar)[both]
            ds = (slope_pct(layer, None, resolution)-truth_slope)[both & np.isfinite(truth_slope)]
            stats[tier["label"]] = {"cells": int(both.sum()), "median_m": float(np.median(d)), "std_m": float(np.std(d)),
                                    "p5_m": float(np.percentile(d, 5)), "p95_m": float(np.percentile(d, 95)),
                                    "slope_mae_pct": float(np.nanmean(np.abs(ds)))}
    variants = {}
    def score(name, dem, source):
        s = slope_pct(dem, source, resolution)
        out = {}
        for lo, hi in BANDS_M:
            band = hidden & (distance > lo) & (distance <= hi) & np.isfinite(truth_slope) & np.isfinite(s)
            if band.sum() < 10:
                continue
            false = band & (s > limit_pct) & (truth_slope <= limit_pct)
            missed = band & (s <= limit_pct) & (truth_slope > limit_pct)
            out[f"{lo}-{hi} m"] = {"cells": int(band.sum()), "elevation_mae_m": float(np.mean(np.abs(dem-lidar)[band])),
                                   "slope_mae_pct": float(np.mean(np.abs(s-truth_slope)[band])),
                                   "false_breaks_pct": 100*float(false.sum())/band.sum(), "missed_breaks_pct": 100*float(missed.sum())/band.sum()}
        variants[name] = out
    src = np.where(visible, 1, 0).astype(np.int16)
    hard = base.copy(); hard[visible] = lidar[visible]
    score("a hard overwrite", hard, None)
    w = np.clip(distance_transform_edt(visible)*resolution/geodata.FEATHER_M, 0, 1)
    feather = base.copy(); feather[visible] = (w*lidar+(1-w)*base)[visible]
    score("b feather", feather, None)
    for c in corrections:
        corrected, _ = geodata.correct_edges(base, visible, lidar, resolution, c)
        corrected[visible] = lidar[visible]
        score(f"c corrected {c:g} m", corrected, None)
        score(f"d corrected {c:g} m + same-dataset slopes", corrected, src)
    # Endpoint pairs across the cut, on cells where both datasets have values, up to 400 m from it.
    reach = int(400/resolution)
    pairs = []
    for row in np.flatnonzero(valid.any(axis=1)):
        west = np.flatnonzero(valid[row, max(cut-reach, 0):cut])
        east = np.flatnonzero(valid[row, cut:cut+reach])
        if len(west) and len(east) and east[-1]-0 >= reach//2 and cut-max(cut-reach, 0)-west[0] >= reach//2:
            start = transform*(max(cut-reach, 0)+west[0]+.5, row+.5)
            end = transform*(cut+east[-1]+.5, row+.5)
            pairs.append([list(start), list(end)])
    return {"resolution_m": resolution, "cut_column": cut, "pairs": pairs, "visible_cells": int(visible.sum()), "hidden_cells": int(hidden.sum()),
            "difference_to_lidar": stats, "variants": variants, "crs": str(crs), "transform": list(transform)[:6], "cut_x": float((transform*(cut, 0))[0])}


def hidden_tile(tile_path, cut_x, crs, out):
    """Copy of the tile with everything east of cut_x (in the search CRS) set to nodata."""
    with rasterio.open(tile_path) as src:
        z = src.read(1, masked=True).astype(np.float32).filled(np.nan)
        profile = src.profile | {"dtype": "float32", "nodata": -9999., "compress": "deflate"}
        cols = np.arange(src.width)+.5
        xs, ys = src.transform*(cols, np.full(src.width, src.height/2))
        x_search, _ = Transformer.from_crs(src.crs, crs, always_xy=True).transform(xs, ys)
        z[:, np.asarray(x_search) >= cut_x] = np.nan
        with rasterio.open(out, "w", **profile) as dst:
            dst.write(np.where(np.isfinite(z), z, -9999.).astype(np.float32), 1)


class Truth:
    """Bilinear samples of the full LiDAR tile at native spacing."""
    def __init__(self, path):
        with rasterio.open(path) as src:
            self.z = src.read(1, masked=True).astype(np.float64).filled(np.nan)
            self.transform, self.crs = src.transform, src.crs
        self.to = Transformer.from_crs(4326, self.crs, always_xy=True)

    def sample(self, lonlat):
        x, y = self.to.transform(*np.asarray(lonlat, float).T)
        col, row = ~self.transform*(np.asarray(x), np.asarray(y))
        col, row = np.asarray(col)-.5, np.asarray(row)-.5
        c0, r0 = np.floor(col).astype(int), np.floor(row).astype(int)
        fc, fr = col-c0, row-r0
        h, w = self.z.shape
        ok = (c0 >= 0) & (r0 >= 0) & (c0+1 < w) & (r0+1 < h)
        out = np.full(len(col), np.nan)
        c0, r0, fc, fr = c0[ok], r0[ok], fc[ok], fr[ok]
        out[ok] = (self.z[r0, c0]*(1-fc)*(1-fr)+self.z[r0, c0+1]*fc*(1-fr)+self.z[r0+1, c0]*(1-fc)*fr+self.z[r0+1, c0+1]*fc*fr)
        return out


def route_on_truth(coordinates, truth, limits):
    """Length (m) where the 10 m-chord grade on the real LiDAR breaks max_grade_pct, and the worst grade."""
    from pyproj import Geod
    geod = Geod(ellps="WGS84")
    pts = np.asarray(coordinates, float)[:, :2]
    seg = np.array([geod.inv(*pts[i], *pts[i+1])[2] for i in range(len(pts)-1)])
    along = np.r_[0, np.cumsum(seg)]
    s = np.arange(0, along[-1], 1.)
    lon, lat = np.interp(s, along, pts[:, 0]), np.interp(s, along, pts[:, 1])
    z = truth.sample(np.column_stack([lon, lat]))
    known = np.isfinite(z)
    step = int(CHORD_M)
    if known.sum() < step+2:
        return {"known_m": float(known.sum())}
    grade = np.abs(z[step:]-z[:-step])/CHORD_M*100
    ok = known[step:] & known[:-step]
    over = ok & (grade > limits.max_grade_pct)
    return {"known_m": float(ok.sum()), "over_limit_m": float(over.sum()), "worst_grade_pct": float(np.nanmax(np.where(ok, grade, np.nan)))}


def route_scores(base, tile_path, scores, seconds, pairs):
    """Short searches across the cut for each variant, re-measured on the hidden LiDAR."""
    crs = scores["crs"]
    cut_x = scores["cut_x"]
    work = Path(tempfile.mkdtemp(prefix="seam-holdout-", dir=base.work_dir))
    defaults = geodata.MOSAIC_METHOD, geodata.SAME_DATASET_SLOPES
    try:
        data = Path(base.data_dir).resolve()  # every local (non-LiDAR) DEM, read only
        downloads = work/"work"/"downloads"; downloads.mkdir(parents=True)
        hidden_tile(tile_path, cut_x, crs, downloads/"visible.tif")
        mrdem = (Path(base.work_dir)/"downloads"/"mrdem").resolve()
        if mrdem.is_dir():
            os.symlink(mrdem, downloads/"mrdem", target_is_directory=True)
        truth = Truth(tile_path)
        res = scores["resolution_m"]
        to_wgs = Transformer.from_crs(crs, 4326, always_xy=True)
        candidates = scores["pairs"]
        chosen = [candidates[round(i*(len(candidates)-1)/max(pairs-1, 1))] for i in range(pairs)] if len(candidates) >= pairs else candidates
        results = []
        for (sx, y), (ex, _) in chosen:
            start, end = to_wgs.transform(sx, y), to_wgs.transform(ex, y)
            for name, method, same, auto in (("a hard overwrite", "hard", False, False), ("b feather", "feather", False, False),
                                             ("c corrected", "corrected", False, False), ("d corrected + same-dataset slopes", "corrected", True, False),
                                             ("e full pipeline (corrected, refinement)", "corrected", False, True)):
                geodata.MOSAIC_METHOD, geodata.SAME_DATASET_SLOPES = method, same
                w, s, e, n = to_wgs.transform(cut_x-900, y-700)+to_wgs.transform(cut_x+900, y+700)
                settings = replace(base, data_dir=str(data), work_dir=str(work/"work"), start_lon=start[0], start_lat=start[1],
                                   end_lon=end[0], end_lat=end[1], bounds=[w, s, e, n], search_polygon=None, buffer_m="auto",
                                   resolution_m="auto" if auto else res, time_limit_s=seconds, live_view=False)
                began = time.monotonic()
                result = find_routes(settings)
                entry = {"pair_y": float(y), "variant": name, "status": result["status"], "runtime_s": time.monotonic()-began,
                         "error": result.get("error"), "warnings": [w for w in result.get("warnings", []) if "blocked" in w]}
                if result.get("routes"):
                    route = result["routes"][0]
                    entry.update(cost=route["cost"], distance_m=route["metrics"]["distance_m"], validated=route["validated"],
                                 reported_max_grade_pct=route["metrics"]["max_grade_pct"],
                                 refined_m=sum(p["to_m"]-p["from_m"] for p in route.get("pieces", []) if p.get("refined")),
                                 refinement=[{k: v for k, v in st.items() if k in ("status", "reason", "from_m", "to_m")}
                                             for a in (result["search"].get("refinement") or []) for st in a["stretches"]],
                                 resolution_m=result.get("auto", {}).get("resolution_m"), refine=result.get("auto", {}).get("refine"),
                                 on_hidden_lidar=route_on_truth(route["coordinates"], truth, settings.constraints))
                results.append(entry)
                print(json.dumps(entry), flush=True)
        return results
    finally:
        geodata.MOSAIC_METHOD, geodata.SAME_DATASET_SLOPES = defaults
        shutil.rmtree(work, ignore_errors=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="config.ini")
    parser.add_argument("--tiles", type=int, default=3, help="Number of cached LiDAR tiles to test")
    parser.add_argument("--seconds", type=float, default=60, help="Search budget per route")
    parser.add_argument("--pairs", type=int, default=2, help="Endpoint pairs across the cut per tile")
    parser.add_argument("--corrections", default="100,200,300,500,800", help="seam_correction_m values to compare (m)")
    parser.add_argument("--routes", action=argparse.BooleanOptionalAction, default=True, help="Also run route searches")
    args = parser.parse_args(argv)
    os.environ.setdefault("TRAIL_PLANNER_OFFLINE", "1")  # cached data only
    path = Path(args.config)
    base = Settings.from_dict(json.loads(path.read_text())) if path.suffix == ".json" else Settings.from_ini(path)
    corrections = [float(v) for v in args.corrections.split(",")]
    report = {"created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "limit_pct": base.constraints.max_grade_pct, "tiles": []}
    for fraction, tile, bounds in candidate_tiles(base, args.tiles):
        if len(report["tiles"]) >= args.tiles:
            break
        w, s, e, n = bounds
        pad_lon, pad_lat = .006/math.cos(math.radians((s+n)/2)), .006
        settings = area_settings(base, [w-pad_lon, s-pad_lat, e+pad_lon, n+pad_lat], resolution_m="auto", buffer_m="auto")
        scores = terrain_scores(replace(settings, resolution_m=25.), tile, corrections, base.constraints.max_grade_pct)
        if not scores:
            continue
        entry = {"tile": tile, "valid_fraction": fraction, "terrain": scores}
        print(json.dumps({"tile": Path(tile).name, "difference_to_lidar": scores["difference_to_lidar"]}), flush=True)
        if args.routes:
            entry["routes"] = route_scores(base, tile, scores, args.seconds, args.pairs)
        report["tiles"].append(entry)
    # Summary: mean over tiles per variant and band.
    summary = {}
    for entry in report["tiles"]:
        for variant, bands in entry["terrain"]["variants"].items():
            for band, values in bands.items():
                bucket = summary.setdefault(variant, {}).setdefault(band, {k: [] for k in values if k != "cells"})
                for k, v in values.items():
                    if k != "cells":
                        bucket[k].append(v)
    report["summary"] = {v: {b: {k: float(np.mean(x)) for k, x in vals.items()} for b, vals in bands.items()} for v, bands in summary.items()}
    routes = [r for t in report["tiles"] for r in t.get("routes", [])]
    report["route_summary"] = {}
    for r in routes:
        bucket = report["route_summary"].setdefault(r["variant"], {"runs": 0, "found": 0, "over_limit_m": [], "worst_grade_pct": [], "refined_m": []})
        bucket["runs"] += 1
        if "on_hidden_lidar" in r and "over_limit_m" in r["on_hidden_lidar"]:
            bucket["found"] += 1
            bucket["over_limit_m"].append(r["on_hidden_lidar"]["over_limit_m"])
            bucket["worst_grade_pct"].append(r["on_hidden_lidar"]["worst_grade_pct"])
            bucket["refined_m"].append(r.get("refined_m", 0))
    for bucket in report["route_summary"].values():
        for k in ("over_limit_m", "worst_grade_pct", "refined_m"):
            bucket[k] = float(np.mean(bucket[k])) if bucket[k] else None
    out = Path(base.work_dir)/"benchmarks"/f"seam-holdout-{time.strftime('%Y%m%d-%H%M%S')}.json"
    geodata.atomic_json(out, report)
    print(json.dumps({"summary": report["summary"], "route_summary": report["route_summary"]}, indent=1))
    print(f"written {out}")


if __name__ == "__main__":
    main()
