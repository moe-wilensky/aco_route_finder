"""Benchmark runner: permanent journeys (benchmarks/least_effort/cases.json) through an engine.

Each case runs in a fresh process so peak memory covers that case alone and no in-process cache
carries over. Every case records its inputs, the effective settings, wall time and peak RSS (sampled
by a thread); the run records the hardware. Caches under the config's work_dir are shared (warm data).

- `existing`: `aco_router.planner.find_routes`; records the best route.
- `walk`: the native 8-neighbour least-effort walk (walk journeys only) on the area of the case's
  saved `existing` run (`--baseline`: its endpoints, buffer and polygon) at `resolution_m`, or
  `no_lidar_resolution_m` where that area has no LiDAR, per network mode: `off` (terrain only) and `on`
  (with the pedestrian network from `geodata.prepare_network`, timed built from its sources (cold) and
  loaded from its cache (warm)). Records each walk's effort, coverage, legs, expanded states, time and
  peak RSS and its replay by `validation.replay_walk`, then re-scores with `least_effort.validation` the
  terrain-only walk's path and the baseline's route (rasterised by `cells_from_points`) and measures that
  walk's zigzag excess: its horizontal length over that of `validation.simplify`'s path.
"""
import dataclasses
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

from .contract import SHORTER_DRIVE

CASES = "benchmarks/least_effort/cases.json"
OUTPUT_ROOT = ".trail-planner/least-effort/benchmarks"
ENGINES = ("existing", "walk", "journey", "terrain")
NETWORK_MODES = ("off", "on")  # walk: terrain only, or with the pedestrian network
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

    def reset(self):
        self.peak_mb = self.process.memory_info().rss / MB

    def peak(self):
        self._sample()
        return self.peak_mb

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


def _walk_summary(result, replay):
    """What a walk's legs add up to, and its independent replay (`validation.replay_walk`) against its effort."""
    legs = result.legs
    surfaces = {}
    for leg in legs:
        for name, metres in leg.surfaces.items():
            surfaces[name] = surfaces.get(name, 0.) + metres
    record = {"legs": len(legs), "network_legs": sum(leg.on == "network" for leg in legs),
              "transfers": max(len(legs) - 1, 0), "length_m": sum(leg.length_m for leg in legs),
              "network_m": sum(leg.length_m for leg in legs if leg.on == "network"), "surfaces_m": surfaces,
              "assumed_bridges": sum(len(leg.assumed_bridges) for leg in legs),
              "sources": len({source for leg in legs for source in leg.sources}), "replay": None}
    if replay is not None:
        effort = result.effort_min
        record["replay"] = {"feasible": replay.feasible, "reason": replay.reason, "failed_step": replay.failed_step,
                            "effort_min": None, "length_m": replay.length_m, "rel_diff": None}  # infeasible: no effort
        if replay.feasible:
            record["replay"] |= {"effort_min": replay.effort_min, "rel_diff": abs(replay.effort_min - effort) / effort
                                 if effort else abs(replay.effort_min)}
    return record


def measure_walk(payload, name):
    """Grid preparation, the network (built from its sources, then loaded from the cache) when a walk uses it,
    and the native walk per network mode for one case in this process; each walk replayed, then the
    terrain-only walk and the baseline route re-scored."""
    from aco_router.settings import Settings as ExistingSettings

    from . import engine, geodata, results, validation
    from .contract import EffortParams
    from .settings import Settings
    settings = ExistingSettings.from_dict(payload["settings"])
    layer_settings = ExistingSettings.from_dict(payload["layer_settings"]) if payload.get("layer_settings") else None
    effort = Settings.from_dict(payload["least_effort"])
    params = EffortParams.from_settings(effort)
    modes = payload.get("networks") or ["off"]
    with PeakRSS() as rss:
        began = time.monotonic()
        print(f"[{name}] preparing the grid at {payload['resolution_m']:g} m", flush=True)
        grid, info = geodata.prepare_grid(settings, payload["resolution_m"], layer_settings, water_settings=effort.water)
        if info["lidar_share"] == 0 and payload["no_lidar_resolution_m"] != payload["resolution_m"]:
            print(f"[{name}] no LiDAR: preparing the grid at {payload['no_lidar_resolution_m']:g} m", flush=True)
            grid, info = geodata.prepare_grid(settings, payload["no_lidar_resolution_m"], layer_settings,
                                              water_settings=effort.water)
        prepared = time.monotonic()
        network = net = None
        failed = {}  # mode -> traceback: a failing mode keeps the others' walks
        if "on" in modes:
            print(f"[{name}] building the network", flush=True)
            try:
                timed = []
                for rebuild in (True, False):  # cold: from the sources; warm: from the cache
                    at = time.monotonic()
                    net, net_info = geodata.prepare_network(settings, grid, info, effort.network, layer_settings,
                                                            rebuild=rebuild, water_settings=effort.water)
                    timed.append(time.monotonic() - at)
                network = {"info": net_info, "cold_s": timed[0], "warm_s": timed[1]}
            except Exception:
                failed["on"] = traceback.format_exc()
        walks = {}
        for mode in modes:
            if mode in failed:
                continue
            print(f"[{name}] walking on {grid.shape[0]} x {grid.shape[1]} cells, network {mode}", flush=True)
            try:
                with PeakRSS() as walk_rss:
                    at = time.monotonic()
                    result = engine.walk(grid, params, *info["endpoints"], effort.search, fixed_area=info["fixed_area"], grid_info=info,
                                         time_settings=effort.time,
                                         **({"network": net, "network_info": network["info"]} if mode == "on" else {}))
                    walk_s = time.monotonic() - at
            except Exception:
                failed[mode] = traceback.format_exc()
                continue
            walks[mode] = {"result": result, "wall_s": walk_s, "peak_rss_mb": walk_rss.peak_mb}
        wall_s = time.monotonic() - began
    print(f"[{name}] replaying and re-scoring", flush=True)
    scored = time.monotonic()
    evidence = None
    for mode, walk in list(walks.items()):
        result = walk.pop("result")
        try:
            walked = result.stats["search_status"] == "optimal"
            replay = (validation.replay_walk(grid, net if mode == "on" else None, result.stats["states"], params)
                      if walked else None)
            summary = _walk_summary(result, replay)
            if replay is not None and replay.feasible:
                evidence = evidence or geodata.water_evidence(settings, grid, layer_settings)
                water = validation.replay_water(*evidence, effort.water, grid, replay, result.legs, net)
                summary["replay"]["water"] = dataclasses.asdict(water)
            walk.update(result=results.to_json(result), geojson=results.to_geojson(result), summary=summary)
        except Exception:
            failed[mode] = traceback.format_exc()
            del walks[mode]
    walks |= {mode: {"error": failed[mode]} for mode in modes if mode in failed}
    walks = {mode: walks[mode] for mode in modes}
    cells = walks["off"]["result"]["stats"]["cells"] if "result" in walks.get("off", {}) else []
    scores = rescore(grid, params, cells, payload.get("baseline_route"))
    return {"walks": walks, "network": network, "grid": info, "rescore": scores, "prepare_s": prepared - began,
            "rescore_s": time.monotonic() - scored, "wall_s": wall_s, "peak_rss_mb": rss.peak_mb,
            "ru_maxrss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, "error": None}


def _snapped(context, effort):
    """endpoints.prepare as engine.journey runs it on geodata.journey's last round: the networks with the
    destination's node, joins and stops, the goal, the origin's ways out and the car's start (None without
    driving)."""
    from . import endpoints
    from .contract import EffortParams
    grid, barred, exclusions = context["grid"], None, context.get("exclusions")
    if exclusions:
        grid, barred = exclusions.apply(grid)
    return endpoints.prepare(grid, EffortParams.from_settings(effort), context["network"],
                             context["vehicle"], context["origin"], context["destination"], effort.drive,
                             effort.network.endpoint_join_m, context.get("origin_road_id"), exclusions, barred)


def replay_exclusions(context, journey):
    """validation.replay_journey's exclusions and exit for a journey of geodata.journey (A3): the exclusions'
    region and the origin's way out."""
    exclusions = context.get("exclusions")
    return {"exclusions": exclusions.region if exclusions else None, "exit": journey.stats.get("origin_exit")}


def rescore_journey(grid, params, dparams, baseline):
    """A saved aco_router route re-scored with this engine's model on the journey's grid: its drive leg from its
    edge records (DRA class and surface -> minutes and effort, as vehicle.classify_dra_vehicle and DriveParams
    rate them), its walk by validation.replay_line, plus parking when it drives. None without a route."""
    from . import geodata, validation
    from . import vehicle as vehicles
    route = (baseline or {}).get("route")
    if not route:
        return None
    legs = route.get("legs") or [{"mode": "walk", "coordinates": route.get("coordinates")}]
    drive = {"km": 0., "minutes": 0., "effort_min": 0., "unrated_m": 0.}
    walk, drove = None, False
    for leg in legs:
        if leg.get("mode") == "drive":
            drove = True
            for edge in leg.get("edges") or []:
                kind = vehicles.classify_dra_vehicle("road", edge.get("road_class") or "unknown",
                                                     edge.get("surface") or "unknown")
                metres = float(edge.get("distance_m") or 0.)
                drive["km"] += metres / 1000
                if kind is None:  # a road this engine never drives
                    drive["unrated_m"] += metres
                    continue
                minutes = metres * .06 / dparams.speed_kmh[kind.road_class, kind.surface]
                drive["minutes"] += minutes
                drive["effort_min"] += minutes * dparams.effort[kind.surface]
        elif leg.get("coordinates"):
            points = geodata.to_grid_xy(grid, leg["coordinates"])
            walk = _line_record(validation.replay_line(grid, points, params))
    parking = dparams.parking_min if drove else 0.
    walk_effort = walk["effort_min"] if walk else 0.
    feasible = (walk is None or walk["feasible"]) and not drive["unrated_m"]
    return {"drive": drive if drove else None, "parking_min": parking,
            "walk": {k: walk[k] for k in ("feasible", "effort_min", "horizontal_m", "infeasible_pieces",
                                          "outside_pieces", "barrier_samples")} if walk else None,
            "effort_min": drive["effort_min"] + parking + walk_effort, "feasible": feasible}


_evidence = {}  # grid cache key -> geodata.water_evidence, of the last grid only


def journey_water(context, effort, replayed, legs, ped, vehicle):
    """validation.replay_water of one replayed journey of geodata.journey's context (None for an infeasible replay, and
    for a context without layer_settings: a synthetic grid, with no layers behind it),
    against the cached layers its grid was built from (read once per grid)."""
    from . import geodata, validation
    if not replayed.feasible or "layer_settings" not in context:
        return None
    grid = context["grid"]
    key = context["grid_info"]["cache_key"]
    if key not in _evidence:
        area = context["layer_settings"]
        _evidence.clear()
        _evidence[key] = geodata.water_evidence(area, grid, roads=geodata.road_tiles(
            area, grid.crs, geodata.grid_box(grid), fetch=False))
    return dataclasses.asdict(validation.replay_water(*_evidence[key], effort.water, grid, replayed.walk, legs, ped,
                                                      vehicle, replayed.drive, replayed.origin))


def measure_journey(payload, name):
    """geodata.journey for one case in this process, twice: the first run (fetching what is not cached) and
    again on warm caches (latency); each journey of the first replayed by validation.replay_journey; the
    baseline route re-scored."""
    from aco_router.settings import Settings as ExistingSettings

    from . import engine, geodata, results, validation
    from .contract import DriveParams, EffortParams
    from .settings import Settings
    settings = ExistingSettings.from_dict(payload["settings"])
    layer_settings = ExistingSettings.from_dict(payload["layer_settings"]) if payload.get("layer_settings") else None
    effort = Settings.from_dict(payload["least_effort"])
    params, dparams = EffortParams.from_settings(effort), DriveParams.from_drive(effort.drive)
    say = lambda text: print(f"[{name}] {text}", flush=True)
    # The car starts on the case's road (as the existing run's road_origin_id), else on the nearest one.
    road_id = f"dra:{settings.road_origin_id}" if settings.road_origin_id else None
    with PeakRSS() as rss:
        began = time.monotonic()
        result, context = geodata.journey(settings, effort, payload["resolution_m"], payload["no_lidar_resolution_m"],
                                          layer_settings, fetch=payload["fetch"], origin_road_id=road_id, progress=say)
        first_s = time.monotonic() - began
        say("again on warm caches")
        at = time.monotonic()
        warm, warm_context = geodata.journey(settings, effort, payload["resolution_m"],
                                             payload["no_lidar_resolution_m"], layer_settings,
                                             fetch=payload["fetch"], origin_road_id=road_id)
        warm_s = time.monotonic() - at
    say("replaying")
    journeys = {engine.COMPARISONS[0]: result} | result.comparisons
    warm_journeys = {engine.COMPARISONS[0]: warm} | warm.comparisons
    prepared = _snapped(context, effort)
    ped, vehicle, goal, start = prepared.network, prepared.vehicle, prepared.goal, prepared.start
    records = {}

    def replay_of(one, policy):
        replayed = validation.replay_journey(context["grid"], ped, vehicle, params, dparams, policy,
                                             one.stats["states"], one.stats.get("drive_edges"),
                                             start if one.stats.get("drive_edges") is not None else None,
                                             one.stats.get("stop"), origin=context["origin"], goal=goal,
                                             path=one.stats.get("origin_path"),
                                             **replay_exclusions(context, one))
        return {"feasible": replayed.feasible, "reason": replayed.reason,
                "effort_min": replayed.effort_min if replayed.feasible else None,
                "rel_diff": abs(replayed.effort_min - one.effort_min) / max(one.effort_min, 1e-12)
                if replayed.feasible else None,
                "water": journey_water(context, effort, replayed, one.legs, ped, vehicle)}

    for journey_name, one in journeys.items():
        proven = one.stats["search_status"] == "optimal"
        replay = None
        if proven or one.legs:  # a proven journey, or a limit's best candidate (B1)
            replay = replay_of(one, engine.POLICY[journey_name])
        drive = one.stats.get("drive") or {}
        records[journey_name] = {
            "status": one.status, "search_status": one.stats["search_status"],
            # effort_min: proven only (the gate's ordering and warm checks rest on it); a limit's best journey is
            # candidate_effort_min, an upper bound that depends on timing.
            "effort_min": one.effort_min if proven else None,
            "candidate_effort_min": one.effort_min if not proven and one.legs else None,
            "lower_bound_min": one.stats.get("lower_bound_min"), "totals": one.totals, "parking": one.parking,
            "legs": [{"kind": leg.kind, "on": leg.on, "length_m": leg.length_m, "effort_min": leg.effort_min,
                      "road_ids": leg.road_ids, "assumed_bridges": leg.assumed_bridges} for leg in one.legs],
            "coverage": {k: v for k, v in one.coverage.items() if k != "growth"}, "warnings": one.warnings,
            "expanded": one.stats["expanded"], "peak_bytes": one.stats["peak_bytes"], "search_s": one.stats["runtime_s"],
            "drive_s": drive.get("runtime_s"), "drive_labels": drive.get("labels"),
            "coverage_check": one.stats.get("coverage_check"), "replay": replay,
            # B3: the ranked stops (status, and each option's vertex, total effort and driving minutes)
            "parking_options": {k: v for k, v in one.parking_options.items() if k != "options"}
            | {"options": [{k: o[k] for k in ("rank", "vertex", "effort_min", "driving_min", "parking")}
                           for o in one.parking_options.get("options", [])]} if one.parking_options else None,
            "warm_equal": warm_journeys[journey_name].status == one.status
            and (not proven or warm_journeys[journey_name].effort_min == one.effort_min)}
    # B3: the shorter-drive alternative, replayed at the true drive effort
    alternative = result.alternatives.get(SHORTER_DRIVE)
    shorter = None
    if alternative is not None:
        alt = alternative.get("journey")
        shorter = {k: v for k, v in alternative.items() if k != "journey"} | {
            "effort_min": alt.effort_min if alt is not None and alt.legs else None,
            "driving_min": alt.totals.get("driving_min") if alt is not None else None,
            "replay": replay_of(alt, "primary") if alt is not None and alt.legs else None}
    rounds = context["rounds"]
    last = next(r for r in warm_context["rounds"] if r["used"])  # the round reported
    # warm_s: the journey without its shorter-drive alternative (B3), which is timed apart
    latency = {"warm_s": warm_s - (warm_context.get("shorter_drive_s") or 0.),
               "shorter_drive_s": warm_context.get("shorter_drive_s"), "warm_rounds": len(warm_context["rounds"]),
               "last_round": {k: last[k] for k in ("prepare_s", "journey_s", "time_s")},
               # cached driving: the vehicle network from its cache and the drives
               "driving_s": warm_context["vehicle_info"]["load_s"] + sum(
                   (j.stats.get("drive") or {}).get("runtime_s") or 0. for j in warm_journeys.values())}
    scores = rescore_journey(context["grid"], params, dparams, payload.get("baseline"))
    return {"journeys": records, SHORTER_DRIVE: shorter, "rounds": rounds, "latency": latency, "rescore": scores,
            "result": results.to_json(result), "geojson": results.to_geojson(result),
            "grid": {k: v for k, v in context["grid_info"].items() if k != "endpoints"},
            "network": context["network_info"], "vehicle": context["vehicle_info"],
            "endpoints": result.endpoints, "first_s": first_s, "wall_s": time.monotonic() - began,
            "peak_rss_mb": rss.peak_mb, "ru_maxrss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            "error": None}


def measure_strategy(payload, name):
    from .strategies import measure
    return measure(payload, name)


MEASURE = {"existing": measure_case, "walk": measure_walk, "journey": measure_journey, "strategy": measure_strategy}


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


def walk_payload(base, case, baseline, effort, seconds=None, resolution_m=10., no_lidar_resolution_m=25.,
                 networks=("off",)):
    """What measure_walk needs for a case: the baseline run's area (endpoints, buffer, bounds, polygon)
    in today's config, the least-effort settings (seconds sets time_limit_s), the network modes to walk
    and the baseline route."""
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
            "no_lidar_resolution_m": float(no_lidar_resolution_m), "networks": list(networks),
            "baseline_route": route.get("coordinates"),
            "baseline": {"file": str(path), "status": result.get("status"), "cost": route.get("cost"),
                         "route_status": route.get("status"), "area": {"buffer_m": buffer_m, "bounds": saved.get("bounds"),
                                                                        "search_polygon": saved.get("search_polygon")}}}


def journey_payload(base, case, baseline, effort, seconds=None, resolution_m=10., no_lidar_resolution_m=25.,
                    fetch=True):
    """What measure_journey needs for a case: the area of its saved run when there is one (as walk_payload),
    else the case's own settings (buffer "auto": aco_router's cap), the least-effort settings (seconds sets
    time_limit_s), and the baseline route (its legs) to re-score."""
    if baseline is not None:
        payload = walk_payload(base, case | {"journey": "walk"}, baseline, effort, seconds, resolution_m,
                               no_lidar_resolution_m)
        route = (baseline[1].get("routes") or [None])[0]
        payload["baseline"] |= {"route": {"legs": route.get("legs"), "coordinates": route.get("coordinates"),
                                          "mode": route.get("mode")} if route else None}
    else:
        settings = existing_settings(base, case)
        values = effort.to_dict()
        if seconds is not None:
            values["search"]["time_limit_s"] = float(seconds)
        payload = {"settings": settings.to_dict(), "layer_settings": None, "least_effort": values,
                   "resolution_m": float(resolution_m), "no_lidar_resolution_m": float(no_lidar_resolution_m),
                   "baseline": None}
    payload.pop("baseline_route", None)
    payload.pop("networks", None)
    return payload | {"fetch": bool(fetch)}


def _journey_record(case, payload, outcome, root):
    files = {}
    if outcome.get("result") is not None:
        files["result"] = f"{case['name']}-journey.json"
        _atomic_json(root / files["result"], {k: v for k, v in outcome.items() if k != "geojson"}
                     | {"payload": payload})
        features = [f | {"properties": f["properties"] | {"engine": "least_effort"}}
                    for f in outcome["geojson"].get("features", [])]
        route = ((payload.get("baseline") or {}).get("route") or {})
        for leg in route.get("legs") or [{"mode": "walk", "coordinates": route.get("coordinates")}]:
            if leg.get("coordinates"):
                features.append({"type": "Feature", "geometry": {"type": "LineString", "coordinates": [
                    list(p[:2]) for p in leg["coordinates"]]}, "properties": {"engine": "existing",
                                                                            "kind": leg.get("mode", "walk")}})
        files["geojson"] = f"{case['name']}-journey.geojson"
        _atomic_json(root / files["geojson"], {"type": "FeatureCollection", "features": features})
    journeys = outcome.get("journeys") or {}
    effort = {name: j["effort_min"] for name, j in journeys.items()}
    primary = effort.get("primary")
    ge = lambda name: None if primary is None or effort.get(name) is None else effort[name] >= primary
    shorter = outcome.get(SHORTER_DRIVE)
    replays = [j["replay"] for j in journeys.values() if j["replay"] is not None] + (
        [shorter["replay"]] if shorter and shorter.get("replay") is not None else [])
    checks = {"replays_feasible": all(r["feasible"] for r in replays) if replays else None,
              "water_feasible": all(r["water"] and r["water"]["feasible"] for r in replays) if replays else None,
              "max_replay_rel_diff": max((r["rel_diff"] for r in replays if r["rel_diff"] is not None), default=None),
              "walk_only_ge_primary": ge("walk_only"), "conservative_ge_primary": ge("conservative"),
              "warm_equal": all(j["warm_equal"] for j in journeys.values()) if journeys else None}
    rounds = outcome.get("rounds") or []
    return {"case": case, "engine": "journey", "settings": {k: payload[k] for k in (
                "settings", "layer_settings", "least_effort", "resolution_m", "no_lidar_resolution_m", "fetch")},
            "baseline": {k: v for k, v in (payload.get("baseline") or {}).items() if k != "route"} or None,
            "status": "done" if journeys else "error", "error": outcome["error"], "wall_s": outcome["wall_s"],
            "first_s": outcome.get("first_s"), "peak_rss_mb": outcome["peak_rss_mb"],
            "ru_maxrss_mb": outcome["ru_maxrss_mb"], "checks": checks,
            "journeys": {name: {k: v for k, v in j.items() if k != "legs"} | {"legs": len(j["legs"])}
                         for name, j in journeys.items()},
            SHORTER_DRIVE: shorter,
            "endpoints": outcome.get("endpoints"),
            "growth": [{k: r.get(k) for k in ("buffer_m", "road_margin_m", "shape", "flags", "water_known", "cache_hit",
                                              "prepare_s", "journey_s", "time_s", "used", "stopped")} for r in rounds],
            "latency": outcome.get("latency"), "baseline_rescore": outcome.get("rescore"),
            "grid": outcome.get("grid"), "network": {k: (outcome.get("network") or {}).get(k) for k in (
                "sources", "complete", "cache_key")} if outcome.get("network") else None,
            "vehicle": {k: v for k, v in (outcome.get("vehicle") or {}).items() if k != "km_by_surface"} or None,
            "files": files}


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
    walks = outcome.get("walks") or {}
    if walks:
        files["walk"] = f"{case['name']}-walk.json"
        _atomic_json(root / files["walk"], {k: v for k, v in outcome.items() if k != "walks"} | {
            "walks": {mode: {k: v for k, v in walk.items() if k != "geojson"} for mode, walk in walks.items()},
            "payload": {k: v for k, v in payload.items() if k != "baseline_route"}})
        features = [f | {"properties": f["properties"] | {"engine": "least_effort", "network": mode}}
                    for mode, walk in walks.items() for f in walk.get("geojson", {}).get("features", [])]
        if payload.get("baseline_route"):
            features.append({"type": "Feature", "geometry": {"type": "LineString",
                             "coordinates": [list(p[:2]) for p in payload["baseline_route"]]},
                             "properties": {"engine": "existing", "cost": payload["baseline"]["cost"]}})
        files["geojson"] = f"{case['name']}-walk.geojson"
        _atomic_json(root / files["geojson"], {"type": "FeatureCollection", "features": features})
    scores = outcome.get("rescore") or {}
    pick = lambda record, *keys: {k: record[k] for k in keys} if record else None
    network = outcome.get("network")
    prepare_s = outcome.get("prepare_s")
    records = {}
    for mode, walk in walks.items():
        if "error" in walk:
            records[mode] = {"status": "error", "error": walk["error"]}
            continue
        result, stats = walk["result"], walk["result"]["stats"]
        records[mode] = {
            "status": result["status"], "effort_min": result["effort_min"] if result["legs"] else None,
            "coverage": result["coverage"], "warnings": result["warnings"], "search_s": stats["runtime_s"],
            "expanded": stats["expanded"], "peak_bytes": stats["peak_bytes"], "limit": stats["limit"],
            "limit_phase": stats["limit_phase"], "wall_s": walk["wall_s"], "peak_rss_mb": walk["peak_rss_mb"],
            # The walk on warm data: the grid's preparation from its cache, the network's from its cache, and the
            # walk; None when the grid was built (not cached).
            "latency_s": prepare_s + walk["wall_s"] + (network["warm_s"] if mode == "on" else 0.)
            if outcome["grid"]["cache_hit"] else None,
            **walk["summary"]}
    if "result" in walks.get("off", {}):
        records["off"] |= {
            "walk": pick(scores.get("walk"), "feasible", "effort_min", "length_m", "horizontal_m", "ascent_m", "descent_m"),
            "zigzag": {k: v for k, v in scores["zigzag"].items() if k != "simplified"}
            | {"simplified_effort_min": scores["zigzag"]["simplified"]["effort_min"]} if scores.get("zigzag") else None,
            "walk_line": pick(scores.get("walk_line"), "feasible", "effort_min", "horizontal_m", "infeasible_pieces",
                              "barrier_samples")}
    return {"case": case, "engine": "walk", "settings": {k: payload[k] for k in ("settings", "layer_settings", "least_effort",
                                                                                   "resolution_m", "no_lidar_resolution_m",
                                                                                   "networks")},
            # error: the case failed, or none of its walks came through
            "baseline": payload["baseline"], "status": "done" if any("error" not in w for w in walks.values()) else "error",
            "error": outcome["error"],
            "wall_s": outcome["wall_s"], "peak_rss_mb": outcome["peak_rss_mb"], "ru_maxrss_mb": outcome["ru_maxrss_mb"],
            "prepare_s": prepare_s, "rescore_s": outcome.get("rescore_s"),
            "grid": {k: v for k, v in (outcome.get("grid") or {}).items() if k != "endpoints"} or None,
            "network": network, "walks": records,
            "baseline_line": pick(scores.get("baseline_line"), "feasible", "effort_min", "length_m", "horizontal_m",
                                  "ascent_m", "descent_m", "max_uphill_grade", "max_downhill_grade", "max_cross_slope",
                                  "infeasible_pieces", "infeasible_m", "barrier_samples", "unknown_samples"),
            "baseline_cells": pick(scores.get("baseline_cells"), "feasible", "reason", "effort_min", "points")
            | ({"failed_cell": scores["baseline_cells"]["failed_cell"]} if "failed_cell" in scores["baseline_cells"] else {})
            if scores.get("baseline_cells") else None,
            "files": files}


def benchmark(engine="existing", config="config.ini", cases=CASES, names=None, seconds=None, output=None,
              isolate=True, *, effort_config=None, baselines=(), resolution_m=10., no_lidar_resolution_m=25.,
              networks=("off",), fetch=True, strategies=None, guidance=None, repeat=None, terrain=None, vegetation=None):
    """Run the cases and write <output>/run.json, summary.json and per case: `existing`: <name>-result.json
    (and <name>-routes.geojson when a route validated); `walk`: <name>-walk.json and <name>-walk.geojson
    (a walk per network mode in `networks` and the baseline route). isolate=False (tests) runs in-process."""
    if engine not in ENGINES:
        raise ValueError(f"Unknown engine {engine!r}; choose from {', '.join(ENGINES)}")
    if engine == "terrain":
        from .terrain_benchmark import compare
        if strategies or guidance:
            raise ValueError("terrain comparisons use reverse_dijkstra")
        return compare(config, cases, names, seconds, output, isolate, effort_config, baselines,
                       resolution_m, no_lidar_resolution_m, repeat, terrain, vegetation)
    if terrain is not None:
        raise ValueError("--terrain requires --engine terrain")
    comparison = {}
    if strategies is not None or guidance is not None or repeat is not None:
        from .strategies import options
        if engine != "journey" or not strategies:
            raise ValueError("strategy comparisons require --engine journey --strategy")
        comparison = options(strategies, guidance, repeat)
    networks = list(dict.fromkeys(networks))
    if not networks or set(networks) - set(NETWORK_MODES):
        raise ValueError(f"Network modes must be among {', '.join(NETWORK_MODES)}, not {', '.join(networks) or 'none'}")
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
                                     resolution_m, no_lidar_resolution_m, networks)) for case in selected]
    elif engine == "journey":
        effort = EffortSettings.from_ini(effort_config or DEFAULT_CONFIG)
        plans = []
        for case in selected:
            try:
                baseline = baseline_result(baselines, case["name"])
            except ValueError:
                baseline = None  # no saved run: the case's own area
            plans.append((case, journey_payload(base, case, baseline, effort, seconds, resolution_m,
                                                no_lidar_resolution_m, fetch)))
    else:
        plans = [(case, existing_settings(base, case, seconds)) for case in selected]
    kind = {"existing": "baseline", "journey": "journey"}.get(engine) or ("network" if "on" in networks else "walk")
    if comparison:
        kind = "strategies"
    root = Path(output or Path(OUTPUT_ROOT) / f"{kind}-{datetime.date.today():%Y%m%d}")
    root.mkdir(parents=True, exist_ok=True)
    _atomic_json(root / "run.json", {
        **comparison, "engine": engine, "config": str(config), "cases_file": str(cases),
        "cases": [case["name"] for case in selected],
        "seconds": seconds, "started": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "git": _git(), "hardware": hardware(root), "rss_interval_s": RSS_INTERVAL_S}
        | ({"least_effort_config": str(effort_config or DEFAULT_CONFIG), "baselines": [str(b) for b in baselines],
            "resolution_m": resolution_m, "no_lidar_resolution_m": no_lidar_resolution_m}
           | ({"networks": networks} if engine == "walk" else {"fetch": fetch})
           if engine in ("walk", "journey") else {}))
    records = []
    if comparison:
        from .strategies import compare
        return compare(plans, root, isolate, **comparison)
    if engine == "journey":
        for case, payload in plans:
            outcome = (_isolated(payload, case["name"], "journey") if isolate
                       else _measure("journey", payload, case["name"]))
            records.append(_journey_record(case, payload, outcome, root))
            _atomic_json(root / "summary.json", records)
        return root, records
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
