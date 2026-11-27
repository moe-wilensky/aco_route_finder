"""Refinement failures (Part D, D0b): why do fine searches run out of time?

Starts from saved results (default: the Part B follow-up's workers = 1 runs,
.trail-planner/benchmarks/part-b-followup-20261123/rss/<case>-w1-result.json), which already hold each
piece's status, search_status, reason and runtime_s. Saved results do not keep the coarse route's
segments, so the coarse phase runs once per case (capture: find_routes stopped at the best route's
refine_with_retries call; its inputs are pickled under <output>/refine-failures/ and reused; the coarse
cost is checked against the saved best corridor's) and only the refinement is re-run, at workers = 1,
from that coarse route, with the cascade off (the coarse-route attempts get their own time_limit_s
either way, so their records match the saved run's when no time limit interferes).

For every piece that is not refined it records the piece length and fine spacing, the coarse line's
verdict on the fine data, each weighted seed and exact search (corridor multiplier, expanded,
runtime_s, status, route found, cost), field_s, the heuristic at the start against the best route
found, the piece budget, and (after the replay, so the timings are not disturbed) probes: the seed
search again at each --probe-weights for the seed's time, and for exhausted pieces whether a relaxed
field on the fine data joins the ends within the widest corridor and within the whole fine window. It
records whether the re-solves around rejected stretches (MAX_REFINE_RETRIES) ran and why they stopped.

For each --cascade case it re-runs the cascade search alone from the captured coarse route at
--cascade-weight for --cascade-share of time_limit_s (D1 item 6), with the saved exact cascade
(--cascade-baseline) beside it. Cached data only (TRAIL_PLANNER_OFFLINE is set).

Usage (from the project root):
    .venv/bin/python benchmarks/refine_failures.py [--cases 15km-slocan-valley,30km-north-west,hillside-polygon]
        [--results DIR] [--tag w1] [--capture-workers auto] [--probe-weights 10,5]
        [--cascade 15km-slocan-valley] [--cascade-weight 3] [--cascade-share 0.3]
        [--cascade-baseline .trail-planner/benchmarks/dm-memory-20261123/rss] [--output DIR]
Writes <output>/refine-failures-<time>.json and prints one line per piece that is not refined.
"""
import argparse
from dataclasses import replace
import inspect
import json
import os
from pathlib import Path
import pickle
import sys
import time
import numpy as np

os.environ.setdefault("TRAIL_PLANNER_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from aco_router import planner, screen  # noqa: E402
from aco_router import search as search_module  # noqa: E402
from blockage_check import saved_settings  # noqa: E402

CASES = ("15km-slocan-valley", "30km-north-west", "hillside-polygon")
RESULTS = ".trail-planner/benchmarks/part-b-followup-20261123/rss"
CASCADE_BASELINE = ".trail-planner/benchmarks/dm-memory-20261123/rss"
quiet = lambda *a, **k: None


class Captured(Exception):
    pass


def capture(settings, path, cascade=False):
    """Run find_routes up to the best route's refine_with_retries and pickle its inputs.

    With cascade, the route's cascade (planner.cascade_route with the arguments refine_with_retries gives it) runs
    there too and its (record, intermediate route or None) is kept as "cascade" (its time as "cascade_s"), so a
    replay can refine both inputs without re-running it."""
    real = planner.refine_with_retries
    def stop(terrain, metadata, start, goal, route_settings, found, layers, native, settings_, record, result, *rest, solve=None, winning=True):
        if not winning:
            return real(terrain, metadata, start, goal, route_settings, found, layers, native, settings_, record, result, *rest, solve=solve, winning=winning)
        data = {"terrain": terrain, "metadata": metadata, "start": start, "goal": goal, "route_settings": route_settings,
                "found": found, "layers": layers, "native": native, "settings": settings_, "solve": solve or {}}
        if cascade:
            cancelled, progress, stage, _, live_for = rest[:5]
            began = time.monotonic()
            data["cascade"] = planner.cascade_route(terrain, metadata, start, goal, route_settings, found, layers, solve or {}, cancelled, progress,
                                                    stage, live_for, winning)
            data["cascade_s"] = time.monotonic()-began
        path.write_bytes(pickle.dumps(data))
        raise Captured
    planner.refine_with_retries = stop
    began = time.monotonic()
    try:
        planner.find_routes(settings)
        raise RuntimeError("find_routes finished without refining a route")
    except Captured:
        pass
    finally:
        planner.refine_with_retries = real
    return time.monotonic()-began


class Log:
    """Wraps planner.search, planner._search_piece and planner.refine_route."""

    def __init__(self):
        self.piece, self.attempt, self.mode = None, None, "refine"
        self.pieces, self.resolves, self.cascade_searches = [], [], []
        self.real = {name: getattr(planner, name) for name in ("search", "_search_piece", "refine_route")}
        self.signature = inspect.signature(self.real["_search_piece"])
        self.cascade_weight = self.cascade_time = None

    def __enter__(self):
        planner.search, planner._search_piece, planner.refine_route = self.search, self.search_piece, self.refine_route
        return self

    def __exit__(self, *exc):
        for name, real in self.real.items():
            setattr(planner, name, real)

    def search(self, terrain, start, goal, limits, weights, **kw):
        if self.mode == "cascade":
            kw.update(heuristic_weight=self.cascade_weight, time_limit_s=min(kw["time_limit_s"], self.cascade_time))
        found = self.real["search"](terrain, start, goal, limits, weights, **kw)
        h = kw.get("h_field")
        corridor = kw.get("corridor")
        weight = kw.get("heuristic_weight", 1.)
        rec = {"kind": "seed" if weight > 1 else "exact", "weight": weight, "time_limit_s": kw.get("time_limit_s"), "status": found.status,
               "expanded": found.expanded, "runtime_s": found.runtime_s, "found": found.metrics is not None,
               "cost": found.metrics["objective_cost"] if found.metrics else None, "incumbent": kw.get("incumbent") is not None,
               "h_start": float(h[start]) if h is not None else None, "peak_memory_mb": found.peak_memory_mb,
               "corridor_km2": float(corridor.sum()*terrain.dx*terrain.dy/1e6) if corridor is not None else None}
        if self.piece is not None:
            exact = sum(1 for s in self.piece["searches"] if s["kind"] == "exact")
            rec["corridor_multiplier"] = planner.REFINE_CORRIDOR_MULTIPLIERS[min(exact, len(planner.REFINE_CORRIDOR_MULTIPLIERS)-1)]
            self.piece["searches"].append(rec)
            if rec["kind"] == "seed" and not rec["found"]:
                self.piece["_seed_args"] = (terrain, start, goal, limits, weights, dict(kw))
        elif self.mode == "cascade":
            self.cascade_searches.append(rec)
        else:
            self.resolves.append(rec | {"attempt": self.attempt})
        return found

    def search_piece(self, *args, **kwargs):
        a = self.signature.bind(*args, **kwargs).arguments
        u, v, along = a["u"], a["v"], a["along"]
        piece = {"attempt": self.attempt, "from_m": float(along[u]), "to_m": float(along[v]), "length_m": float(along[v]-along[u]),
                 "fine_m": a["fine_res"], "dataset": a["info"]["label"], "budget_s": None if callable(a["budget"]) else float(a["budget"]),
                 "searches": []}
        self.piece = piece
        began = time.monotonic()
        try:
            outcome = self.real["_search_piece"](*args, **kwargs)
        finally:
            self.piece = None
        piece["wall_s"] = time.monotonic()-began
        piece.update({k: outcome.get(k) for k in ("status", "coarse_line_on_fine_data", "field_s", "reason", "corridor_multiplier", "weighted")})
        piece["refined"] = outcome["status"] == "refined"
        found = [s["cost"] for s in piece["searches"] if s["found"]]
        piece["best_cost"] = min(found) if found else None
        h = [s["h_start"] for s in piece["searches"] if s["h_start"] is not None]
        piece["h_start"] = h[0] if h else None
        if not piece["refined"]:
            fine, offset = a["fine_terrain"], a["offset"]
            line, line_along = a["line"], a["line_along"]
            stretch = line[(line_along >= along[u]-1e-9) & (line_along <= along[v]+1e-9)]+offset
            piece["_field_args"] = (fine, fine.cell(a["points"][u]+offset), fine.cell(a["points"][v]+offset), stretch, a["limits"], a["weights"],
                                    a["settings"].corridor_width_m*max(planner.REFINE_CORRIDOR_MULTIPLIERS))
        self.pieces.append(piece)
        return outcome

    def refine_route(self, *args, **kwargs):
        self.attempt = 0 if self.attempt is None else self.attempt+1
        return self.real["refine_route"](*args, **kwargs)


def probes(piece, weights):
    """After the replay: the seed search again at other weights, and relaxed fields over the piece's fine window."""
    out = {}
    if "_seed_args" in piece:
        terrain, start, goal, limits, w, kw = piece.pop("_seed_args")
        kw.update(progress=quiet, live=None, cancelled=lambda: False, time_up=None)
        out["seed_weights"] = []
        for weight in weights:
            found = search_module.search(terrain, start, goal, limits, w, **(kw | {"heuristic_weight": weight}))
            out["seed_weights"].append({"weight": weight, "time_limit_s": kw["time_limit_s"], "status": found.status, "expanded": found.expanded,
                                        "runtime_s": found.runtime_s, "found": found.metrics is not None,
                                        "cost": found.metrics["objective_cost"] if found.metrics else None})
    if "_field_args" in piece:
        fine, start, goal, stretch, limits, w, width = piece.pop("_field_args")
        if fine.valid_cell(*start) and fine.valid_cell(*goal):
            began = time.monotonic()
            dist, _ = screen.field(fine, goal, limits, w, reverse=True)
            out["field_joins_in_window"] = bool(np.isfinite(dist[start]))
            corridor = planner.corridor_mask(stretch.tolist(), fine.elevation.shape, fine.dx, fine.dy, width)
            dist, _ = screen.field(fine.with_blocked(fine.blocked | ~corridor), goal, limits, w, reverse=True)
            out["field_joins_in_corridor"] = bool(np.isfinite(dist[start]))
            out["field_probe_s"] = time.monotonic()-began
    return out


def retries(record, log, settings):
    """Whether the re-solves around rejected stretches ran, and why they stopped."""
    attempts = record.get("refinement") or []
    coarse = [a for a in attempts if a["attempt"] != "cascade"]
    last = coarse[-1] if coarse else None
    if last is None:
        why = "no refinement attempt"
    elif not last["rejected"]:
        why = "no rejected stretch"
    elif len(coarse) == planner.MAX_REFINE_RETRIES+1:
        why = "MAX_REFINE_RETRIES reached"
    elif log.resolves and log.resolves[-1]["attempt"] == last["attempt"]:
        r = log.resolves[-1]
        why = f"the re-solve found no usable route ({r['status']})" if not r["found"] else "the re-solved route crosses itself"
    else:
        why = "refinement time ran out"
    return {"attempts": len(coarse), "re_solves": len(log.resolves), "stopped": why,
            "re_solve_searches": log.resolves, "attempt_records": [{k: a.get(k) for k in ("attempt", "rejected", "unmeasured", "cost", "validated", "runtime_s")}
                                                                    for a in coarse]}


def saved_pieces(result):
    """Non-refined pieces of the saved best route's reported refinement attempt (keyed by attempt, from_m)."""
    out = {}
    for attempt in (result.get("search") or {}).get("refinement") or []:
        if attempt["attempt"] == "cascade":
            continue
        for stretch in attempt["stretches"]:
            for p in stretch.get("pieces") or []:
                out[(attempt["attempt"], round(p["from_m"], 1))] = p
    return out


def replay(captured, probe_weights):
    route_settings = replace(captured["route_settings"], workers=1, cascade_resolution_m=0)
    settings = replace(captured["settings"], workers=1, cascade_resolution_m=0)
    search_module.set_threads(1)
    record, result = {}, {"warnings": []}
    began = time.monotonic()
    with Log() as log:
        planner.refine_with_retries(captured["terrain"], captured["metadata"], captured["start"], captured["goal"], route_settings, captured["found"],
                                    captured["layers"], captured["native"], settings, record, result, lambda: False, quiet, quiet, quiet,
                                    lambda terrain, metadata: None, None, quiet, solve=captured["solve"], winning=True)
    wall = time.monotonic()-began
    for piece in log.pieces:
        if piece["refined"]:
            piece.pop("_seed_args", None)
        else:
            piece.update(probes(piece, probe_weights))
    return record, log, wall


def cascade_measure(captured, weight, share):
    """The cascade alone from the captured coarse route, its search at `weight` for share x time_limit_s.

    The ladder (planner.CASCADE_LADDER, D1) is replaced by one unseeded rung at `weight` for the measurement, so it
    is one weighted search, as D0b measured it before the ladder existed (a coarse line that holds on the
    intermediate grid still seeds it, and a seeded weighted search stops at once).
    """
    settings = captured["route_settings"]
    search_module.set_threads(settings.worker_count())
    log = Log()
    log.mode, log.cascade_weight, log.cascade_time = "cascade", weight, share*settings.time_limit_s
    began = time.monotonic()
    ladder, planner.CASCADE_LADDER = planner.CASCADE_LADDER, (weight,)
    try:
        with log:
            record, mid = planner.cascade_route(captured["terrain"], captured["metadata"], captured["start"], captured["goal"], settings, captured["found"],
                                                captured["layers"], captured["solve"], lambda: False, quiet, quiet, lambda terrain, metadata: None)
    finally:
        planner.CASCADE_LADDER = ladder
    return {"weight": weight, "time_s": share*settings.time_limit_s, "threads": settings.worker_count(), "record": record,
            "found_route": mid is not None, "searches": log.cascade_searches, "wall_s": time.monotonic()-began}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", default=",".join(CASES))
    parser.add_argument("--results", default=RESULTS, help="Directory of saved <case>-<tag>-result.json files")
    parser.add_argument("--tag", default="w1")
    parser.add_argument("--capture-workers", default="auto", help="workers for the coarse phase of a capture (routes equal workers = 1's)")
    parser.add_argument("--probe-weights", default="10,5")
    parser.add_argument("--cascade", default="15km-slocan-valley", help="Cases whose cascade search is re-run weighted (comma-separated; empty for none)")
    parser.add_argument("--cascade-weight", type=float, default=3.)
    parser.add_argument("--cascade-share", type=float, default=.3)
    parser.add_argument("--cascade-baseline", default=CASCADE_BASELINE, help="Directory of saved <case>-auto-result.json files with the exact cascade")
    parser.add_argument("--no-replay", action="store_true", help="Only the cascade measurement")
    parser.add_argument("--output", default=".trail-planner/benchmarks")
    args = parser.parse_args(argv)
    out = Path(args.output)
    captures = out/"refine-failures"
    captures.mkdir(parents=True, exist_ok=True)
    weights = [float(w) for w in args.probe_weights.split(",") if w]
    cascade_cases = [c for c in args.cascade.split(",") if c]
    report = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "args": vars(args), "cases": {}}
    path = out/f"refine-failures-{time.strftime('%Y%m%d-%H%M%S')}.json"
    for name in dict.fromkeys([c for c in args.cases.split(",") if c]+cascade_cases):
        saved = json.loads((Path(args.results)/f"{name}-{args.tag}-result.json").read_text())
        settings = saved_settings(saved["settings"])
        pickled = captures/f"{name}.pkl"
        entry = report["cases"].setdefault(name, {"source": str(Path(args.results)/f"{name}-{args.tag}-result.json")})
        if not pickled.exists():
            entry["capture_s"] = capture(replace(settings, workers=args.capture_workers if args.capture_workers == "auto" else int(args.capture_workers)), pickled)
        captured = pickle.loads(pickled.read_bytes())
        best = saved["routes"][0]
        saved_cost = next((c["cost"] for c in saved["screen"]["corridor_results"] if c["corridor_id"] == best["corridor_id"]), None)
        proof = (saved["screen"].get("proof") or {}).get("cost")
        cost = captured["found"].metrics["objective_cost"]
        entry["coarse_cost"] = cost
        entry["coarse_matches_saved"] = any(c is not None and abs(c-cost) <= 1e-6*cost for c in (saved_cost, proof))
        print(f"{name}: coarse cost {cost:.2f} (saved {saved_cost}, proof {proof}): {'match' if entry['coarse_matches_saved'] else 'DIFFERS'}", flush=True)
        if name in args.cases.split(",") and not args.no_replay:
            record, log, wall = replay(captured, weights)
            old = saved_pieces(saved)
            failed = [p for p in log.pieces if not p["refined"]]
            for p in failed:
                was = old.get((p["attempt"], round(p["from_m"], 1)))
                p["saved"] = {k: was.get(k) for k in ("status", "search_status", "reason", "runtime_s")} if was else None
                seeds = [s for s in p["searches"] if s["kind"] == "seed"]
                exact = [s for s in p["searches"] if s["kind"] == "exact"]
                probe = ", ".join(f"w{s['weight']:g} {'found' if s['found'] else s['status']} {s['runtime_s']:.0f} s" for s in p.get("seed_weights", []))
                print(f"  {name} attempt {p['attempt']} {p['from_m']:.0f}-{p['to_m']:.0f} m @ {p['fine_m']:g} m: {p['status']} "
                      f"(coarse line {p['coarse_line_on_fine_data']}; budget {p['budget_s'] or 0:.0f} s; "
                      f"seed {[(s['status'], s['found'], round(s['runtime_s'])) for s in seeds]}; exact {[(s['status'], s['found'], s['corridor_multiplier'], round(s['runtime_s'])) for s in exact]}; "
                      f"probes {probe or '-'}; field window/corridor {p.get('field_joins_in_window')}/{p.get('field_joins_in_corridor')})", flush=True)
            entry.update(replay_s=wall, pieces=log.pieces, non_refined=len(failed), retries=retries(record, log, settings),
                         saved_non_refined=sum(1 for p in old.values() if p.get("status") != "refined"),
                         # The saved record's status is KEPT_BREAKS where the coarse line breaks a limit; the search outcome is search_status.
                         same_outcomes_as_saved=all(p["saved"] is not None and (p["saved"]["search_status"] or p["saved"]["status"]) == p["status"] for p in failed)
                         and len(failed) == sum(1 for p in old.values() if p.get("status") != "refined"))
            print(f"  {name}: retries {entry['retries']['stopped']} ({entry['retries']['attempts']} attempts), replay {wall:.0f} s", flush=True)
        if name in cascade_cases:
            baseline = Path(args.cascade_baseline)/f"{name}-auto-result.json"
            exact = json.loads(baseline.read_text())["search"].get("cascade") if baseline.exists() else None
            measured = cascade_measure(captured, args.cascade_weight, args.cascade_share)
            entry["cascade"] = {"exact_baseline": exact, "weighted": measured}
            r = measured["record"]
            print(f"  {name} cascade at weight {args.cascade_weight:g} for {measured['time_s']:.0f} s: {r['status']}, route {measured['found_route']}, "
                  f"cost {r.get('cost')}, band {r.get('band_km2')} km², {r['expanded']} expanded, {r['runtime_s']:.0f} s "
                  f"(exact: {exact and exact.get('status')}, {exact and exact.get('expanded')} expanded, {exact and round(exact.get('runtime_s') or 0)} s)", flush=True)
        path.write_text(json.dumps(report, indent=1, default=str))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
