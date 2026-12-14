"""Benchmark runner: permanent journeys (benchmarks/least_effort/cases.json) through an engine.

Each case runs in a fresh process so peak memory covers that case alone and no in-process cache
carries over. Every case records its inputs, the effective settings, wall time and peak RSS (sampled
by a thread); the run records the hardware. Caches under the config's work_dir are shared (warm data).

- `existing`: `aco_router.planner.find_routes`; records the best route.
- `walk`: the native 8-neighbour least-effort walk (walk journeys only) on the area of the case's
  saved `existing` run (`--baseline`: its endpoints, buffer and polygon) at `resolution_m`, or
  `no_lidar_resolution_m` where that area has no LiDAR. Records cost, expanded cells, preparation and
  search time, then re-scores with `least_effort.validation` the walk's path and the baseline's route
  (rasterised by `cells_from_points`) and measures the walk's zigzag excess: its horizontal length over
  that of `validation.simplify`'s path.
"""
import datetime
import json
import multiprocessing
import os
import platform
import queue as queues
import resource
import shutil
import subprocess
import threading
import time
import traceback
from pathlib import Path

import psutil

CASES = "benchmarks/least_effort/cases.json"
OUTPUT_ROOT = ".trail-planner/least-effort/benchmarks"
ENGINES = ("existing", "walk")
RSS_INTERVAL_S = 0.1
MB = 1024 ** 2
# Best-route fields kept in the summary (the whole result is saved beside it).
# What each journey may use in aco_router, pinned so a config's road or trail switches cannot change a case.
JOURNEYS = {
    "walk": {"use_roads": False, "prefer_road_walking": False, "walk_mapped_trails": False, "walk_skid_tracks": False},
    # road_calibration.py's "combined" variant: drive once, walk on roads, trails, skid tracks and terrain.
    "drive_walk": {"use_roads": True, "prefer_road_walking": True, "walk_mapped_trails": True, "walk_skid_tracks": True},
}
ROUTE_KEYS = ("id", "rank", "validated", "cost", "cost_terms", "optimal", "status", "profile", "escalated_from",
              "mode", "gap_pct", "corridor_id")


def load_cases(path=CASES, names=None):
    """Ready cases in file order, or the named ones; a named 'todo' or unknown case is an error."""
    cases = json.loads(Path(path).read_text())["cases"]
    if not names:
        return [case for case in cases if case["status"] == "ready"]
    by_name = {case["name"]: case for case in cases}
    unknown = [name for name in names if name not in by_name]
    if unknown:
        raise ValueError(f"Unknown benchmark case: {unknown[0]}")
    todo = [name for name in names if by_name[name]["status"] != "ready"]
    if todo:
        raise ValueError(f"Benchmark case {todo[0]} has status {by_name[todo[0]]['status']!r}: it has no inputs yet")
    return [by_name[name] for name in names]


def existing_settings(base, case, seconds=None):
    """aco_router settings for a case: its journey's switches, endpoints, profile and overrides on top of
    base (no search_polygon unless the case has one); seconds sets time_limit_s, and road_time_limit_s
    (the whole run's limit) when the case drives, as `trail-planner search --seconds` does."""
    from dataclasses import replace

    from aco_router.benchmark import case_settings
    settings = case_settings(replace(base, search_polygon=None, **JOURNEYS[case["journey"]]), case, base.work_dir)
    if seconds is not None:
        settings.time_limit_s = float(seconds)
        if settings.use_roads:
            settings.road_time_limit_s = float(seconds)
    settings.validate()
    return settings


def parse_lscpu(text):
    values = dict(line.split(":", 1) for line in text.splitlines() if ":" in line)
    values = {k.strip(): v.strip() for k, v in values.items()}
    number = lambda key: int(values[key]) if values.get(key, "").isdigit() else None
    return {"cpu_model": values.get("Model name"), "sockets": number("Socket(s)"),
            "cores_per_socket": number("Core(s) per socket"), "threads_per_core": number("Thread(s) per core")}


def parse_meminfo(text):
    for line in text.splitlines():
        if line.startswith("MemTotal:"):
            return round(int(line.split()[1]) / 1024)
    return None


def parse_nvidia_smi(text):
    """Rows of `nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits`."""
    gpus = []
    for line in text.strip().splitlines():
        name, memory, driver = (part.strip() for part in line.split(","))
        gpus.append({"name": name, "memory_mb": int(float(memory)), "driver": driver})
    return gpus


def _output(command):
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=30, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None


def hardware(disk_path="."):
    lscpu = _output(["lscpu"])
    smi = shutil.which("nvidia-smi") and _output(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                                                  "--format=csv,noheader,nounits"])
    meminfo = Path("/proc/meminfo")
    return (parse_lscpu(lscpu or "")
            | {"logical_cpus": os.cpu_count(),
               "mem_total_mb": parse_meminfo(meminfo.read_text()) if meminfo.exists() else None,
               "disk_free_gb": round(shutil.disk_usage(disk_path).free / 1024 ** 3, 1),
               "disk_path": str(Path(disk_path).resolve()),
               "gpus": parse_nvidia_smi(smi) if smi else None,
               "kernel": platform.release(), "python": platform.python_version()})


def _git():
    head = _output(["git", "rev-parse", "HEAD"])
    status = _output(["git", "status", "--porcelain"])
    return {"commit": head.strip() if head else None, "dirty": bool(status.strip()) if status is not None else None}


class PeakRSS:
    """The process's largest resident set size (MB) seen by a sampling thread while active."""

    def __init__(self, interval_s=RSS_INTERVAL_S):
        self.interval_s = interval_s
        self.process = psutil.Process()
        self.peak_mb = 0.
        self._stop = threading.Event()

    def _sample(self):
        self.peak_mb = max(self.peak_mb, self.process.memory_info().rss / MB)

    def _run(self):
        while not self._stop.wait(self.interval_s):
            self._sample()

    def __enter__(self):
        self._sample()
        self._thread = threading.Thread(target=self._run, name="rss-sampler", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        self._sample()


def best_route(result):
    routes = result.get("routes") or []
    if not routes:
        return None
    route = routes[0]
    return ({key: route.get(key) for key in ROUTE_KEYS}
            | {"metrics": {k: v for k, v in (route.get("metrics") or {}).items() if k != "profile"},
               "coordinates": route.get("coordinates")})


def measure_case(settings_data, name):
    """find_routes for one case in this process: result, wall time and peak RSS."""
    from aco_router.settings import Settings
    settings = Settings.from_dict(settings_data)
    phase = {"last": None}

    def progress(info):
        if info.get("phase") and info["phase"] != phase["last"]:
            phase["last"] = info["phase"]
            print(f"[{name}] {info['phase']}", flush=True)

    with PeakRSS() as rss:
        began = time.monotonic()
        try:
            result, error = find_routes(settings, progress=progress), None
        except Exception:
            result, error = None, traceback.format_exc()
        wall_s = time.monotonic() - began
    return {"result": result, "error": error, "wall_s": wall_s, "peak_rss_mb": rss.peak_mb,
            "ru_maxrss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}


def find_routes(settings, progress):
    from aco_router.planner import find_routes as run
    return run(settings, progress=progress)


def _replay_record(replay):
    keys = ("feasible", "reason", "failed_step", "effort_min", "level_min", "grade_min", "surface_min", "cross_slope_min",
            "length_m", "horizontal_m", "ascent_m", "descent_m", "max_uphill_grade", "max_downhill_grade",
            "max_cross_slope", "unknown_cells")
    record = {key: getattr(replay, key) for key in keys} | {"cells": len(replay.cells)}
    if not replay.feasible:
        record["effort_min"] = None  # infinite; JSON has no infinity
    if replay.failed_step is not None:
        record["failed_cell"] = replay.cells[replay.failed_step + 1]
    return record


def zigzag(grid, cells, params):
    """The path's horizontal length over that of `validation.simplify`'s path through its cells, and
    the simplified path's replay."""
    import math

    from . import validation
    vertices = validation.simplify(grid, cells, params)
    corners = [tuple(cells[v]) for v in vertices]
    straight = sum(grid.cell_m * math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(corners, corners[1:]))
    path = [corners[0]] + [cell for a, b in zip(corners, corners[1:]) for cell in validation.line(a, b)]
    simple = validation.replay(grid, path, params)
    horizontal = validation.replay(grid, cells, params).horizontal_m
    return {"excess": horizontal / straight if straight else 1., "horizontal_m": horizontal, "simplified_m": straight,
            "vertices": len(vertices), "simplified": _replay_record(simple)}


def _line_record(line):
    from dataclasses import asdict
    return asdict(line)


def rescore(grid, params, cells, baseline_route):
    """On the walk's grid: the walk's path replayed as cells (`walk`) and as a line (`walk_line`), its
    zigzag, and the baseline route rasterised to cells (`baseline_cells`: a strict replay, which stops at the
    first failure; a traverse of a steep side slope rasterises to fall-line steps the route never
    takes) and as a line (`baseline_line`: the like-for-like effort, with its violations counted)."""
    from . import geodata, validation
    out = {}
    if cells:
        out["walk"] = _replay_record(validation.replay(grid, cells, params))
        out["walk_line"] = _line_record(validation.replay_line(grid, [grid.centre(*c) for c in cells], params))
        out["zigzag"] = zigzag(grid, cells, params)
    if baseline_route:
        points = geodata.to_grid_xy(grid, baseline_route)
        rasterised = validation.cells_from_points(grid, points)
        out["baseline_cells"] = _replay_record(validation.replay(grid, rasterised, params)) | {"points": len(baseline_route)}
        out["baseline_line"] = _line_record(validation.replay_line(grid, points, params))
    return out


def measure_walk(payload, name):
    """Grid preparation and the native walk for one case in this process, then the re-scoring."""
    from aco_router.settings import Settings as ExistingSettings

    from . import engine, geodata, results
    from .contract import EffortParams
    from .settings import Settings
    settings = ExistingSettings.from_dict(payload["settings"])
    layer_settings = ExistingSettings.from_dict(payload["layer_settings"]) if payload.get("layer_settings") else None
    effort = Settings.from_dict(payload["least_effort"])
    params = EffortParams.from_settings(effort)
    with PeakRSS() as rss:
        began = time.monotonic()
        print(f"[{name}] preparing the grid at {payload['resolution_m']:g} m", flush=True)
        grid, info = geodata.prepare_grid(settings, payload["resolution_m"], layer_settings)
        if info["lidar_share"] == 0 and payload["no_lidar_resolution_m"] != payload["resolution_m"]:
            print(f"[{name}] no LiDAR: preparing the grid at {payload['no_lidar_resolution_m']:g} m", flush=True)
            grid, info = geodata.prepare_grid(settings, payload["no_lidar_resolution_m"], layer_settings)
        prepared = time.monotonic()
        print(f"[{name}] walking on {grid.shape[0]} x {grid.shape[1]} cells", flush=True)
        result = engine.walk(grid, params, *info["endpoints"], effort.search)
        wall_s = time.monotonic() - began
    print(f"[{name}] re-scoring", flush=True)
    scored = time.monotonic()
    scores = rescore(grid, params, result.stats["cells"], payload.get("baseline_route"))
    return {"result": results.to_json(result), "geojson": results.to_geojson(result), "grid": info, "rescore": scores,
            "prepare_s": prepared - began, "rescore_s": time.monotonic() - scored, "wall_s": wall_s,
            "peak_rss_mb": rss.peak_mb, "ru_maxrss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            "error": None}


MEASURE = {"existing": measure_case, "walk": measure_walk}


def _measure(engine, payload, name):
    try:
        return MEASURE[engine](payload, name)
    except Exception:
        return {"result": None, "error": traceback.format_exc(), "wall_s": None, "peak_rss_mb": None, "ru_maxrss_mb": None}


def _child(queue, payload, name, engine="existing"):
    queue.put(_measure(engine, payload, name))


def _isolated(payload, name, engine="existing"):
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    process = context.Process(target=_child, args=(queue, payload, name, engine), name=f"benchmark-{name}")
    process.start()
    while True:
        try:
            outcome = queue.get(timeout=5)
            break
        except queues.Empty:
            if not process.is_alive():
                try:
                    outcome = queue.get(timeout=1)
                except queues.Empty:
                    outcome = {"result": None, "error": f"case process exited with code {process.exitcode}",
                               "wall_s": None, "peak_rss_mb": None, "ru_maxrss_mb": None}
                break
    process.join()
    return outcome


def _atomic_json(path, value):
    from aco_router.geodata import atomic_json
    atomic_json(path, value)


def baseline_result(directories, name):
    """The case's saved `existing` result: <dir>/<name>-result.json in the first directory that has one."""
    for directory in directories:
        path = Path(directory) / f"{name}-result.json"
        if path.exists():
            return path, json.loads(path.read_text())
    raise ValueError(f"No baseline result for {name} in {', '.join(map(str, directories)) or 'no --baseline directory'}")


def walk_payload(base, case, baseline, effort, seconds=None, resolution_m=10., no_lidar_resolution_m=25.):
    """What measure_walk needs for a case: the baseline run's area (endpoints, buffer, bounds, polygon)
    in today's config, the least-effort settings (seconds sets time_limit_s) and the baseline route."""
    if case["journey"] != "walk":
        raise ValueError(f"The walk engine runs walk journeys only; {case['name']} is {case['journey']}")
    path, result = baseline
    saved = result["settings"]
    buffer_m = (result.get("auto") or {}).get("buffer_m") or saved["buffer_m"]
    settings = replace_settings(existing_settings(base, case), buffer_m=float(buffer_m), bounds=saved.get("bounds"),
                                search_polygon=saved.get("search_polygon"),
                                start_lat=saved["start_lat"], start_lon=saved["start_lon"],
                                end_lat=saved["end_lat"], end_lon=saved["end_lon"], target_crs=saved.get("target_crs"))
    effort = effort.to_dict()
    if seconds is not None:
        effort["search"]["time_limit_s"] = float(seconds)
    route = (result.get("routes") or [{}])[0]
    layer_settings = replace_settings(settings, buffer_m=layer_buffer(result))
    return {"settings": settings.to_dict(), "layer_settings": layer_settings.to_dict(), "least_effort": effort, "resolution_m": float(resolution_m),
            "no_lidar_resolution_m": float(no_lidar_resolution_m), "baseline_route": route.get("coordinates"),
            "baseline": {"file": str(path), "status": result.get("status"), "cost": route.get("cost"),
                         "route_status": route.get("status"), "area": {"buffer_m": buffer_m, "bounds": saved.get("bounds"),
                                                                        "search_polygon": saved.get("search_polygon")}}}


def layer_buffer(result):
    """The margin a saved run fetched its water layers for. `acquire_data` loads them for `resolve_auto`'s
    margin; the planner then widens a margin equal to the cap (`buffer_cap_m`) by less than a cell
    (`aligned_buffer`) and records that as `auto.buffer_m`. A fixed buffer is its own."""
    auto = result.get("auto") or {}
    if "buffer_m" not in auto:
        return float(result["settings"]["buffer_m"])
    cap = auto.get("buffer_cap_m")
    return float(cap if cap is not None and auto["buffer_m"] >= cap - 1e-6 else auto["buffer_m"])


def replace_settings(settings, **values):
    from dataclasses import replace
    settings = replace(settings, **values)
    settings.validate()
    return settings


def _walk_record(case, payload, outcome, root):
    files = {}
    if outcome.get("result") is not None:
        files["walk"] = f"{case['name']}-walk.json"
        _atomic_json(root / files["walk"], {k: v for k, v in outcome.items() if k != "geojson"} | {"payload": {
            k: v for k, v in payload.items() if k != "baseline_route"}})
        features = [f | {"properties": f["properties"] | {"engine": "least_effort"}} for f in outcome["geojson"]["features"]]
        if payload.get("baseline_route"):
            features.append({"type": "Feature", "geometry": {"type": "LineString",
                             "coordinates": [list(p[:2]) for p in payload["baseline_route"]]},
                             "properties": {"engine": "existing", "cost": payload["baseline"]["cost"]}})
        files["geojson"] = f"{case['name']}-walk.geojson"
        _atomic_json(root / files["geojson"], {"type": "FeatureCollection", "features": features})
    result = outcome.get("result") or {}
    stats = result.get("stats") or {}
    scores = outcome.get("rescore") or {}
    pick = lambda record, *keys: {k: record[k] for k in keys} if record else None
    return {"case": case, "engine": "walk", "settings": {k: payload[k] for k in ("settings", "layer_settings", "least_effort",
                                                                                   "resolution_m", "no_lidar_resolution_m")},
            "baseline": payload["baseline"], "status": result.get("status", "error"), "error": outcome["error"],
            "wall_s": outcome["wall_s"], "peak_rss_mb": outcome["peak_rss_mb"], "ru_maxrss_mb": outcome["ru_maxrss_mb"],
            "prepare_s": outcome.get("prepare_s"), "search_s": stats.get("runtime_s"), "rescore_s": outcome.get("rescore_s"),
            "expanded": stats.get("expanded"), "peak_bytes": stats.get("peak_bytes"), "limit": stats.get("limit"),
            "effort_min": result.get("effort_min") if result.get("legs") else None, "coverage": result.get("coverage"),
            "grid": {k: v for k, v in (outcome.get("grid") or {}).items() if k != "endpoints"} or None,
            "walk": pick(scores.get("walk"), "feasible", "effort_min", "length_m", "horizontal_m", "ascent_m", "descent_m"),
            "zigzag": {k: v for k, v in scores["zigzag"].items() if k != "simplified"}
            | {"simplified_effort_min": scores["zigzag"]["simplified"]["effort_min"]} if scores.get("zigzag") else None,
            "walk_line": pick(scores.get("walk_line"), "feasible", "effort_min", "horizontal_m", "infeasible_pieces",
                              "barrier_samples"),
            "baseline_line": pick(scores.get("baseline_line"), "feasible", "effort_min", "length_m", "horizontal_m",
                                  "ascent_m", "descent_m", "max_uphill_grade", "max_downhill_grade", "max_cross_slope",
                                  "infeasible_pieces", "infeasible_m", "barrier_samples", "unknown_samples"),
            "baseline_cells": pick(scores.get("baseline_cells"), "feasible", "reason", "effort_min", "points")
            | ({"failed_cell": scores["baseline_cells"]["failed_cell"]} if "failed_cell" in scores["baseline_cells"] else {})
            if scores.get("baseline_cells") else None,
            "files": files}


def benchmark(engine="existing", config="config.ini", cases=CASES, names=None, seconds=None, output=None,
              isolate=True, *, effort_config=None, baselines=(), resolution_m=10., no_lidar_resolution_m=25.):
    """Run the cases and write <output>/run.json, summary.json and per case: `existing`: <name>-result.json
    (and <name>-routes.geojson when a route validated); `walk`: <name>-walk.json and <name>-walk.geojson
    (the walk and the baseline route). isolate=False (tests) runs in-process."""
    if engine not in ENGINES:
        raise ValueError(f"Unknown engine {engine!r}; choose from {', '.join(ENGINES)}")
    from aco_router.planner import geojson
    from aco_router.settings import Settings

    from .settings import DEFAULT_CONFIG
    from .settings import Settings as EffortSettings
    selected = load_cases(cases, names)
    base = Settings.from_ini(Path(config))
    if engine == "walk":
        effort = EffortSettings.from_ini(effort_config or DEFAULT_CONFIG)
        for case in selected:
            if case["journey"] != "walk":
                raise ValueError(f"The walk engine runs walk journeys only; {case['name']} is {case['journey']}")
        plans = [(case, walk_payload(base, case, baseline_result(baselines, case["name"]), effort, seconds,
                                     resolution_m, no_lidar_resolution_m)) for case in selected]
    else:
        plans = [(case, existing_settings(base, case, seconds)) for case in selected]
    kind = "walk" if engine == "walk" else "baseline"
    root = Path(output or Path(OUTPUT_ROOT) / f"{kind}-{datetime.date.today():%Y%m%d}")
    root.mkdir(parents=True, exist_ok=True)
    _atomic_json(root / "run.json", {
        "engine": engine, "config": str(config), "cases_file": str(cases), "cases": [case["name"] for case in selected],
        "seconds": seconds, "started": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "git": _git(), "hardware": hardware(root), "rss_interval_s": RSS_INTERVAL_S}
        | ({"least_effort_config": str(effort_config or DEFAULT_CONFIG), "baselines": [str(b) for b in baselines],
            "resolution_m": resolution_m, "no_lidar_resolution_m": no_lidar_resolution_m} if engine == "walk" else {}))
    records = []
    if engine == "walk":
        for case, payload in plans:
            outcome = _isolated(payload, case["name"], "walk") if isolate else _measure("walk", payload, case["name"])
            records.append(_walk_record(case, payload, outcome, root))
            _atomic_json(root / "summary.json", records)
        return root, records
    for case, settings in plans:
        data = settings.to_dict()
        outcome = _isolated(data, case["name"]) if isolate else measure_case(data, case["name"])
        result = outcome["result"]
        files = {}
        if result is not None:
            files["result"] = f"{case['name']}-result.json"
            _atomic_json(root / files["result"], result)
            if any(route.get("validated") for route in result.get("routes", [])):
                files["geojson"] = f"{case['name']}-routes.geojson"
                _atomic_json(root / files["geojson"], geojson(result))
        result = result or {}
        records.append({
            "case": case, "engine": engine, "settings": data,
            "status": result.get("status", "error"), "error": outcome["error"],
            "wall_s": outcome["wall_s"], "peak_rss_mb": outcome["peak_rss_mb"], "ru_maxrss_mb": outcome["ru_maxrss_mb"],
            **{key: result.get(key) for key in ("acquisition_s", "preparation_s", "search_s")},
            "warnings": result.get("warnings", []), "route_count": len(result.get("routes", [])),
            "route": best_route(result), "files": files})
        _atomic_json(root / "summary.json", records)
    return root, records
