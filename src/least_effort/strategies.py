"""Offline-comparable journey trials. Timed intervals exclude replay and fingerprinting."""
import math
import resource
import statistics
import time
from dataclasses import replace

from . import benchmark, engine, geodata, validation
from .contract import DriveParams, EffortParams
from .settings import Settings

J1 = "reverse_dijkstra"


def options(strategies, guidance, repeat):
    def parse(value, choices):
        names = list(dict.fromkeys(part.strip() for part in value.split(",")))
        if not set(names) <= set(choices):
            raise ValueError(f"Expected comma-separated names from {choices}")
        return names

    modes = parse("elevation" if guidance is None else guidance, ("flat", "elevation"))
    searches = parse(strategies, (J1, "forward_astar", "reverse_astar"))
    if repeat is not None and repeat < 1:
        raise ValueError("--repeat must be positive")
    return {"variants": [(s, g) for s in searches for g in (["none"] if s == J1 else modes)],
            "repeat": repeat or 5}


def close(a, b):
    if a is None or b is None:
        return a is b
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)


def outcomes(result, context, effort):
    """Replay outside measured intervals using the same endpoint snapping as the journey gate."""
    ped, vehicle, goal, start, origin = benchmark._snapped(context, effort.drive)
    params = EffortParams.from_settings(effort)
    drive = DriveParams.from_drive(effort.drive)
    records = {}
    for name, one in ({"primary": result} | result.comparisons).items():
        stats = one.stats
        proven = stats["search_status"] == "optimal"
        replay = None
        if proven:
            edges = stats.get("drive_edges")
            r = validation.replay_journey(context["grid"], ped, vehicle, params, drive, engine.POLICY[name],
                                          stats["states"], edges, start if edges is not None else None,
                                          stats.get("stop"), origin=origin, goal=goal)
            replay = {"feasible": r.feasible, "reason": r.reason, "effort_min": r.effort_min if r.feasible else None,
                      "matches": r.feasible and close(r.effort_min, one.effort_min)}
        records[name] = {"status": one.status, "search_status": stats["search_status"], "limit": stats["limit"],
                         "effort_min": one.effort_min if proven else None, "replay": replay,
                         "coverage": {k: v for k, v in one.coverage.items() if k != "growth"},
                         "trace": stats["trace"], "stops_seeded": stats["stops_seeded"],
                         "stops_expanded": stats["stops_expanded"], "drive": stats["drive"]}
    return records


def matches(actual, reference):
    for name, one in actual.items():
        other = reference[name]
        if (one["search_status"] == "limit" or (one["replay"] and not one["replay"]["matches"])
                or not close(one["effort_min"], other["effort_min"])
                or any(one[k] != other[k] for k in ("status", "search_status", "coverage"))):
            return False
    return True


def checkpoints(trace):
    return {str(t): next((cost for at, cost in reversed(trace) if at <= t), None) for t in (1, 5, 10, 30)}


def metrics(result, duration, prepare, rss):
    stats = result.stats
    py, native = stats["timing"], stats["native"]
    comparisons = [stats] + [j.stats for j in result.comparisons.values()]
    # J1 does some coverage work during search. Lookup time is sampled in the native core.
    split = {"prepare_s": prepare, "drive_s": py["drive_s"], "seeds_s": py["seeds_s"] + native["seeds_s"],
             "index_s": native["index_s"], "heuristic_s": native["heuristic_s"],
             "coverage_s": py["python_coverage_s"] + native["coverage_s"],
             "reconstruction_s": py["reconstruction_s"] + native["reconstruction_s"]}
    split["search_s"] = max(0., native["total_s"] - sum(native[k] for k in (
        "seeds_s", "index_s", "heuristic_s", "coverage_s", "reconstruction_s")))
    split["journey_s"] = duration
    split["time_s"] = prepare + duration
    counts = {k: native[k] for k in ("cells_expanded", "vertices_expanded", "cells_reopened", "vertices_reopened")}
    counts.update({k: sum(c[k] for c in comparisons) for k in ("stops_seeded", "stops_expanded")})
    peak = max([stats["peak_bytes"]] + [c["drive"]["peak_bytes"] for c in comparisons if c["drive"]])
    offset = prepare + py["walk_start_s"]
    trace = [(offset + at, cost) for at, cost in stats["trace"]]
    proof = native["proof_s"] if stats["search_status"] == "optimal" else None
    return split | counts | {"peak_bytes": peak, "peak_rss_mb": rss, "walk_start_s": offset,
                             "first_s": trace[0][0] if trace else None, "trace": trace,
                             "primary_proof_s": offset + proof if proof is not None else None,
                             "best_effort_min": checkpoints(trace)}


def totals(rounds, elapsed_s):
    """Report elapsed time through acceptance. A new grid resets the provisional incumbent."""
    keys = ("prepare_s", "drive_s", "seeds_s", "index_s", "heuristic_s", "search_s", "coverage_s",
            "reconstruction_s", "journey_s", "time_s", "cells_expanded", "vertices_expanded",
            "cells_reopened", "vertices_reopened", "stops_seeded", "stops_expanded")
    total = {key: sum(r["metrics"][key] for r in rounds) for key in keys}
    for key in ("peak_bytes", "peak_rss_mb"):
        total[key] = max(r["metrics"][key] for r in rounds)
    total["time_s"] = elapsed_s
    total["prepare_s"] = elapsed_s - total["journey_s"]
    trace = []
    total["first_s"] = None
    for row in rounds:
        elapsed = row["start_s"]
        m = row["metrics"]
        if total["first_s"] is None and m["first_s"] is not None:
            total["first_s"] = elapsed + m["first_s"]
        if row["growth"]["used"]:
            proof = m["primary_proof_s"]
            total["primary_proof_s"] = None if proof is None else elapsed + proof
        trace.append((elapsed, None))
        trace.extend((elapsed + at, cost) for at, cost in m["trace"])
    # The accepted round can precede a failed growth attempt.
    accepted = next(r for r in rounds if r["growth"]["used"])
    trace.append((elapsed_s, accepted["journeys"]["primary"]["effort_min"]))
    total["best_effort_min"] = checkpoints(trace)
    return total


def trial(settings, effort, layers, payload, rebuild):
    rounds = []
    excluded = 0.

    def observe(growth, result, context, began):
        nonlocal excluded
        before = time.monotonic()
        peak = rss.peak()
        fingerprints = {k: context[k + "_info"]["cache_key"] for k in ("grid", "network", "vehicle")}
        rounds.append({"growth": growth, "start_s": began - started - excluded,
                       "fingerprints": fingerprints, "tiles": context["tiles"],
                       "metrics": metrics(result, growth["journey_s"], growth["prepare_s"], peak),
                       "journeys": outcomes(result, context, effort)})
        rss.reset()
        excluded += time.monotonic() - before

    road = f"dra:{settings.road_origin_id}" if settings.road_origin_id else None
    with benchmark.PeakRSS() as rss:
        started = time.monotonic()
        _, context = geodata.journey(settings, effort, payload["resolution_m"], payload["no_lidar_resolution_m"],
                                     layers, fetch=payload["fetch"] and rebuild, origin_road_id=road,
                                     rebuild=rebuild, _guidance=payload["guidance"], observe=observe)
        elapsed = time.monotonic() - started - excluded
    total = totals(rounds, elapsed)
    used = next(r for r in rounds if r["growth"]["used"])
    return {"rounds": rounds, "total": total, "accepted_round": used["growth"]["round"],
            "accepted": {k: {field: j[field] for field in ("status", "effort_min", "coverage")}
                         for k, j in used["journeys"].items()}}, context


def repeated(context, effort, guidance, origins):
    """Keep a fixed destination. Time six queries, then check a changed parking penalty separately."""
    grid = context["grid"]
    points = geodata.to_grid_xy(grid, [[lon, lat] for lat, lon in origins])
    kept = engine.native().KeptSearch()
    params = EffortParams.from_settings(effort)
    queries = []
    for i, point in enumerate([context["origin"], *points, context["origin"]]):
        drive = effort.drive
        preference = i == len(points) + 1
        if preference:
            drive = replace(drive, parking_min=drive.parking_min + 5.)
        road = context["origin_road_id"] if not i or preference else None
        args = (grid, params, context["network"], context["vehicle"], point, context["destination"],
                effort.search, drive, context["network_info"], context["vehicle_info"],
                context["grid_info"]["fixed_area"], road)
        began = time.monotonic()
        result = engine.journey(*args, _guidance=guidance, kept=kept)
        duration = time.monotonic() - began
        current = context | {"origin": point, "origin_road_id": road}
        model = replace(effort, drive=drive)
        actual = outcomes(result, current, model)
        fresh = outcomes(engine.journey(*args, _guidance=guidance), current, model)
        queries.append({"origin": point, "parking_min": drive.parking_min, "journey_s": duration,
                        "journeys": actual, "fresh_equal": matches(actual, fresh) and matches(fresh, actual)})
    return {"queries": queries[:-1], "changed_preference": queries[-1],
            "total_s": sum(q["journey_s"] for q in queries[:-1])}


def measure(payload, name):
    from aco_router.settings import Settings as Existing
    settings = Existing.from_dict(payload["settings"])
    layers = Existing.from_dict(payload["layer_settings"]) if payload["layer_settings"] else None
    effort = Settings.from_dict(payload["least_effort"])
    effort = replace(effort, search=replace(effort.search, strategy=payload["strategy"]))
    first, context = trial(settings, effort, layers, payload, payload["cold"])
    warm = []
    for _ in range(payload["repeat"]):
        del context
        run, context = trial(settings, effort, layers, payload, False)
        warm.append(run)
    follow = None
    if warm and payload["origins"]:
        follow = repeated(context, effort, payload["guidance"], payload["origins"])
    median = {}
    if warm:
        for key in first["total"]:
            if key.endswith("_s"):
                values = [r["total"][key] for r in warm]
                median[key] = None if None in values else statistics.median(values)
    return {"strategy": payload["strategy"], "guidance": payload["guidance"], "first": first,
            "warm_median": median,
            "warm": warm, "repeated": follow, "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            "error": None}


def equal_trial(run, baseline):
    if len(run["rounds"]) != len(baseline["rounds"]) or run["accepted_round"] != baseline["accepted_round"]:
        return False
    for row, ref in zip(run["rounds"], baseline["rounds"]):
        stopped = row["growth"].get("stopped")
        if ("time_limit_s" in (stopped or "") or stopped != ref["growth"].get("stopped")
                or row["fingerprints"] != ref["fingerprints"] or row["tiles"] != ref["tiles"]
                or not matches(row["journeys"], ref["journeys"])):
            return False
    return True


def compare(plans, root, isolate, variants, repeat):
    records = []
    for index, (case, payload) in enumerate(plans):
        name = case["name"]
        if case.get("category") == "remote_wilderness":
            payload["least_effort"]["drive"]["enabled"] = False
        order = index % len(variants)
        errors = []
        medians = {}
        runs = {}
        reference = None
        repeats = None
        for i, (strategy, guidance) in enumerate([(J1, "none"), *variants[order:], *variants[:order]]):
            key = f"{strategy}-{guidance}" if i else "cold"
            print(f"[{name}] {key}", flush=True)
            job = payload | {"strategy": strategy, "guidance": guidance, "repeat": repeat if i else 0,
                             "cold": not i, "origins": case.get("repeat_origins", [])}
            outcome = (benchmark._isolated(job, name, "strategy") if isolate
                       else benchmark._measure("strategy", job, name))
            runs[key] = outcome
            if outcome["error"]:
                errors.append(f"{key}: {outcome['error'].strip().splitlines()[-1]}")
                if not i:
                    break
                continue
            if not i:
                reference = outcome["first"]
            for j, run in enumerate([outcome["first"], *outcome["warm"]]):
                if not equal_trial(run, reference):
                    errors.append(f"{key} trial {j}: limit, replay, inputs or journey mismatch")
            if i:
                medians[key] = outcome["warm_median"]["journey_s"]
            follow = outcome["repeated"]
            if follow:
                queries = [*follow["queries"], follow["changed_preference"]]
                if repeats is None:
                    repeats = queries
                for j, (q, ref) in enumerate(zip(queries, repeats, strict=True)):
                    if not q["fresh_equal"] or not matches(q["journeys"], ref["journeys"]):
                        errors.append(f"{key} repeated query {j}: fresh or cross-strategy mismatch")
        filename = f"{name}-strategies.json"
        benchmark._atomic_json(root / filename, {"inputs": payload, "runs": runs})
        records.append({"case": case, "status": "error" if errors else "done", "errors": errors,
                        "warm_median_s": medians, "file": filename})
        benchmark._atomic_json(root / "summary.json", records)
    return root, records
