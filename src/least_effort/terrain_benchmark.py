"""Offline terrain trials. Compare costs only between repeats of the same graph."""
import datetime
import json
from pathlib import Path

from . import benchmark, strategies
from .adaptive import SPACING
from .settings import DEFAULT_CONFIG, Settings

VARIANTS = {"uniform8": 8, "uniform16": 16, "summary8": 8, "summary16": 16,
            "quadtree20": 8, "quadtree16": 8}


def compare(config, cases, names, seconds, output, isolate, effort_config, baselines,
            resolution, coarse, repeat, terrain, vegetation):
    from aco_router.settings import Settings as Existing

    variants = list(dict.fromkeys(s.strip() for s in (terrain or "uniform8,uniform16").split(",")))
    if set(variants) - VARIANTS.keys():
        raise ValueError(f"Expected terrain variants from {list(VARIANTS)}")
    options = strategies.options(strategies.J1, None, repeat)
    base = Existing.from_ini(Path(config))
    effort = Settings.from_ini(effort_config or DEFAULT_CONFIG)
    selected = benchmark.load_cases(cases, names)
    root = Path(output or Path(benchmark.OUTPUT_ROOT) / f"terrain-{datetime.date.today():%Y%m%d}")
    root.mkdir(parents=True, exist_ok=True)
    benchmark._atomic_json(root / "run.json", {
        "engine": "terrain", "terrain": variants, "repeat": options["repeat"], "seconds": seconds,
        "git": benchmark._git(), "hardware": benchmark.hardware(root), "strategy": strategies.J1,
        "cases": [case["name"] for case in selected], "fetch": False})
    records = []
    for index, case in enumerate(selected):
        name = case["name"]
        try:
            baseline = benchmark.baseline_result(baselines, name)
        except ValueError:
            baseline = None
        payload = benchmark.journey_payload(base, case, baseline, effort, seconds, resolution, coarse, False)
        record = {"case": case, "errors": [], "warm_median_s": {}, "files": {}}
        offset = index % len(variants)
        fingerprints = {}
        sources = {}
        record["route_sources"] = {}
        for variant in variants[offset:] + variants[:offset]:
            directory = root / variant / name
            directory.mkdir(parents=True, exist_ok=True)
            job = payload | {"directions": VARIANTS[variant], "route_output": str(directory / "routes.geojson")}
            if variant in SPACING:
                job.update(reduction=variant, vegetation=vegetation, resolution_m=SPACING[variant], no_lidar_resolution_m=SPACING[variant])
            _, (result,) = strategies.compare([(case, job)], directory, isolate, **options)
            record["errors"].extend(f"{variant}: {e}" for e in result["errors"])
            record["warm_median_s"][variant] = result["warm_median_s"].get("reverse_dijkstra-none")
            path = directory / result["file"]
            record["files"][variant] = str(path.relative_to(root))
            if not result["errors"]:
                runs = json.loads(path.read_text())["runs"]
                rounds = runs["cold"]["first"]["rounds"]
                first = {k: v for k, v in rounds[0]["fingerprints"].items() if k != "vegetation"}
                accepted = next(r for r in rounds if r["growth"]["used"])
                g = accepted["growth"]
                grid_path = Path(base.work_dir) / "least-effort" / "terrain" / accepted["fingerprints"]["grid"]
                record["route_sources"][variant] = route_sources(directory, grid_path, accepted["tiles"]["dem_tiers"])
                sources[variant] = g["resolution_m"], g["shape"][0]*g["shape"][1], grid_path / "grid.npz"
                if any((r["peak_rss_mb"] or 0) > 16384 for r in runs.values()):
                    record["errors"].append(f"{variant}: process peak exceeded 16 GiB")
                spacing = job["resolution_m"], job["no_lidar_resolution_m"]
                if spacing in fingerprints and first != fingerprints[spacing]:
                    record["errors"].append(f"{variant}: initial source inputs changed")
                fingerprints[spacing] = first
        assess(root, record, sources, effort)
        record["status"] = "error" if record["errors"] else "done"
        records.append(record)
        benchmark._atomic_json(root / "summary.json", records)
    return root, records


def replay_routes(directory, grid, params):
    """Resample terrain legs only. Network bridges and driving keep their own costs. The parts of a leg outside
    the grid are not scored: outside_pieces and outside_m count them, and the leg is not feasible."""
    from dataclasses import asdict
    from pyproj import Transformer
    from .validation import replay_line

    project = Transformer.from_crs("EPSG:4326", grid.crs, always_xy=True)
    data = json.loads((directory / "routes.geojson").read_text())
    checks = {}
    for feature in data["features"]:
        props = feature["properties"]
        if props.get("on") != "terrain":
            continue
        points = [project.transform(*xy) for xy in feature["geometry"]["coordinates"]]
        score = replay_line(grid, points, params, spacing_m=grid.cell_m/2)
        checks.setdefault(props["journey"], []).append(asdict(score) | {"order": props["order"]})
    return checks


def assess(root, record, sources, effort):
    from .contract import EffortParams, TerrainGrid

    if not sources:
        return
    # Cover the most ground among tied resolutions. A leg may still leave this grid (outside_pieces).
    key = min(sources, key=lambda k: (sources[k][0], -sources[k][1]))
    resolution, _, path = sources[key]
    grid = TerrainGrid.load(path)
    params = EffortParams.from_settings(effort)
    record["common_replay"] = {
        "source": key, "resolution_m": resolution, "grid_key": path.parent.name,
        "terrain_legs": {variant: replay_routes((root / record["files"][variant]).parent, grid, params)
                         for variant in sources}}


def route_sources(directory, grid_path, tiers):
    """Classify each primary route vertex using the actual DEM mosaic source index."""
    import numpy as np
    from pyproj import Transformer

    info = json.loads((grid_path / "info.json").read_text())
    source = np.load(grid_path.parents[2] / "rasters" / (info["dem_cache_key"] + "-source.npy"), mmap_mode="r")
    project = Transformer.from_crs("EPSG:4326", info["crs"], always_xy=True)
    data = json.loads((directory / "routes.geojson").read_text())
    with np.load(grid_path / "grid.npz") as grid:
        x, y, cell = (float(grid[k]) for k in ("origin_x", "origin_y", "cell_m"))
    counts = {}
    for feature in data["features"]:
        if feature["properties"].get("journey") != "primary" or feature["geometry"]["type"] != "LineString":
            continue
        for lon, lat in feature["geometry"]["coordinates"]:
            e, n = project.transform(lon, lat)
            r, c = int((y-n)//cell), int((e-x)//cell)
            tier = int(source[r, c]) if 0 <= r < source.shape[0] and 0 <= c < source.shape[1] else -1
            counts[tier] = counts.get(tier, 0) + 1
    return {"tiers": [t | {"vertices": counts.get(t["index"], 0)} for t in tiers],
            "unmapped": counts.get(-1, 0)}
