"""Reproducible cached BC cases; budgets are explicit, never implied successes.

Each run executes in a fresh process so peak memory (ru_maxrss) covers preparation
and search, and no in-process cache carries over. A cold run starts from an empty
work directory (raster and layer caches); a warm run reuses it. Data acquisition is
timed separately from preparation and search.
"""
import cProfile
import io
import json
import multiprocessing
import pstats
import resource
import shutil
import time
from pathlib import Path
from .geodata import atomic_json
from .planner import find_routes
from .settings import Settings

TARGET_S = 1800


def case_settings(settings, case, work_dir):
    data = settings.to_dict()
    data.pop("constraints")  # the case profile's defaults apply
    data.update({k: case[k] for k in ("start_lat", "start_lon", "end_lat", "end_lon", "profile")},
                bounds=None, work_dir=str(work_dir))
    data.update(case.get("settings", {}))  # explicit per-case overrides, e.g. buffer_m
    return Settings.from_dict(data)


def _run(queue, settings_data, case, profile_path):
    settings = Settings.from_dict(settings_data)
    began = time.monotonic()
    profiler = cProfile.Profile() if profile_path else None
    if profiler:
        profiler.enable()
    result = find_routes(settings)
    if profiler:
        profiler.disable()
        profiler.dump_stats(profile_path)
        text = io.StringIO()
        pstats.Stats(profiler, stream=text).sort_stats("tottime").print_stats(25)
        Path(profile_path).with_suffix(".txt").write_text(text.getvalue())
    # Acquisition (LiDAR, fallback DEM, layers) now runs inside find_routes and is timed there.
    queue.put({"result": result, "acquisition_s": result.get("acquisition_s"),
               "acquisition": result.get("acquisition", {}) | {"layers": {k: v["status"] for k, v in result.get("layers", {}).items()}},
               "wall_s": time.monotonic() - began,
               "peak_memory_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024})


def benchmark(settings, output=None, cases="benchmarks/cases.json", runs=("cold", "warm"), profile=False, live_views=None):
    """Run every case for each run kind; live_views (e.g. ("off", "on")) repeats each run with the
    live view off and on, so its overhead shows as the runtime difference at identical costs."""
    live_views = live_views or (("on",) if settings.live_view else ("off",))
    root = Path(output or Path(settings.work_dir) / "benchmarks")
    shared = (Path(settings.work_dir) / "downloads").resolve()
    shared.mkdir(parents=True, exist_ok=True)
    reports = []
    for case in json.loads(Path(cases).read_text())["cases"]:
        work = root / case["name"] / "work"
        for run, live in ((run, live) for run in runs for live in live_views):
            if run == "cold":
                shutil.rmtree(work, ignore_errors=True)
            work.mkdir(parents=True, exist_ok=True)
            if not (work / "downloads").exists():
                # Acquired tiles are shared, so a cold run re-prepares but need not re-download.
                (work / "downloads").symlink_to(shared, target_is_directory=True)
            settings_case = case_settings(settings, case, work)
            settings_case.live_view = live == "on"
            tag = f"{case['name']}-{run}" + (f"-live-{live}" if len(live_views) > 1 else "")
            context = multiprocessing.get_context("spawn")
            queue = context.Queue()
            profile_path = str(root / f"{tag}.prof") if profile else None
            process = context.Process(target=_run, args=(queue, settings_case.to_dict(), case, profile_path))
            process.start()
            outcome = queue.get()
            process.join()
            result = outcome["result"]
            atomic_json(root / f"{tag}.json", result)
            record = result.get("search")
            search = record and ({k: record.get(k) for k in ("profile", "status", "optimal", "expanded", "runtime_s")}
                                 | {"expansions_per_s": record["expanded"] / record["runtime_s"] if record["runtime_s"] else None})
            reports.append({
                "case": case["name"], "distance_km": case["distance_km"], "profile": case["profile"], "run": run, "live_view": live,
                "status": result["status"],
                "wall_s": outcome["wall_s"], "acquisition_s": outcome["acquisition_s"], "acquisition": outcome["acquisition"],
                "preparation_s": result.get("preparation_s"), "search_s": result.get("search_s"),
                "budget_s": settings_case.time_limit_s, "target_s": TARGET_S,
                "within_target": bool(result.get("routes")) and search["runtime_s"] <= TARGET_S,
                "recommendation": result.get("recommendation"), "auto": result.get("auto"),
                "cache_hit": result.get("metadata", {}).get("cache_hit"),
                "peak_memory_mb": outcome["peak_memory_mb"], "search": search,
                "routes": [{"id": r["id"], "validated": r["validated"], "cost": r["cost"], "cost_terms": r["cost_terms"],
                            "optimal": r["optimal"], "status": r["status"],
                            "metrics": {k: v for k, v in r["metrics"].items() if k != "profile"}} for r in result.get("routes", [])],
            })
            atomic_json(root / "summary.json", reports)
    return reports
