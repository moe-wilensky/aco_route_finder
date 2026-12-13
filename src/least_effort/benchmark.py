"""Benchmark runner: permanent journeys (benchmarks/least_effort/cases.json) through an engine.

`--engine existing` runs `aco_router.planner.find_routes` per case, each in a fresh process so
peak memory covers that case alone and no in-process cache carries over. Every case records its
inputs, the effective settings, wall time, peak RSS (sampled by a thread) and the best route;
the run records the hardware. Caches under the config's work_dir are shared (warm data).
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
ENGINES = ("existing",)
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


def _child(queue, settings_data, name):
    try:
        outcome = measure_case(settings_data, name)
    except Exception:
        outcome = {"result": None, "error": traceback.format_exc(), "wall_s": None, "peak_rss_mb": None, "ru_maxrss_mb": None}
    queue.put(outcome)


def _isolated(settings_data, name):
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    process = context.Process(target=_child, args=(queue, settings_data, name), name=f"benchmark-{name}")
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


def benchmark(engine="existing", config="config.ini", cases=CASES, names=None, seconds=None, output=None,
              isolate=True):
    """Run the cases and write <output>/run.json, summary.json and per case <name>-result.json
    (and <name>-routes.geojson when a route validated). isolate=False (tests) runs in-process."""
    if engine not in ENGINES:
        raise ValueError(f"Unknown engine {engine!r}; choose from {', '.join(ENGINES)}")
    from aco_router.planner import geojson
    from aco_router.settings import Settings
    selected = load_cases(cases, names)
    base = Settings.from_ini(Path(config))
    plans = [(case, existing_settings(base, case, seconds)) for case in selected]
    root = Path(output or Path(OUTPUT_ROOT) / f"baseline-{datetime.date.today():%Y%m%d}")
    root.mkdir(parents=True, exist_ok=True)
    _atomic_json(root / "run.json", {
        "engine": engine, "config": str(config), "cases_file": str(cases), "cases": [case["name"] for case in selected],
        "seconds": seconds, "started": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "git": _git(), "hardware": hardware(root), "rss_interval_s": RSS_INTERVAL_S})
    records = []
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
