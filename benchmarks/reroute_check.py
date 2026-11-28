"""Routes around stretches with no fine route (Part E, E6a): why the re-solves do not avoid rejected stretches.

Replays the best route's refinement (planner.refine_with_retries) from captures (refine_failures.capture with the
cascade: the coarse phase and the cascade ran once per case; default the E4 captures, checked against the saved
--results run's coarse and cascade costs; a missing capture is made from that run's settings) at the saved
settings (workers included), and records:
1. each re-solve around rejected stretches (planner.solve_route + repair_loops, as refine_with_retries runs them):
   the refinement time left when it started, its time, status, cost and crossings, how far the re-solved route
   moves from each blocked piece's coarse line (largest and median distance of the blocked line's points from the
   new route) and how the next attempt judged the new route there (its stretches and pieces overlapping the blocked
   piece: status and reason), or why there was no next attempt;
2. probes around each run of rejected pieces (a region) of every attempt, on that stretch's fine data: between
   transition vertices --extensions metres further out on either side (chosen as refine_route chooses them: at
   least one coarse cell inside the fine data, height and grade within the seam tolerances, searched up to
   REFINE_SEARCH_M further; the route's end where the extension passes it), in corridors of --multipliers x
   corridor_width_m around the route between them, with the rest of the route as a barrier: search.reachable
   (no steep rule, no costs) and a weighted search (--probe-weight, the steep rule and the route's steep states
   at both ends, --probe-seconds), widest corridor first (none there is none in a narrower one): "route" (cost),
   "none" (exhausted or unreachable: proven) or "unknown";
3. the coarse route's re-solves again ("band" modes), from the replay's attempt 0 within the replay's refinement
   deadline: each re-solve blocks, for every rejected piece, the coarse cells within corridor_width_m x m of its
   coarse line (planner.corridor_mask), m being the widest corridor its fine search exhausted or the flood ruled
   out ("proven", E6b's rule; a piece without such a proof keeps today's line block), or at least x1 for every
   rejected piece ("x1_all", an upper bound); per attempt: rejected and unmeasured stretches, cost, validated,
   times, the fine check and refine_score;
4. the cascade (planner.cascade_route, its own time_limit_s) re-run with the cascade attempt's rejected pieces'
   bands blocked on the intermediate grid (same modes), then refined with a fresh time_limit_s.
Each case ends with the E6b / E6c numbers (plan, "E6 go / no-go"). Cached data only (TRAIL_PLANNER_OFFLINE is set).

Usage (from the project root):
    .venv/bin/python benchmarks/reroute_check.py [--cases 15km-slocan-valley,30km-north-west,hillside-polygon]
        [--results .trail-planner/benchmarks/e5-20261127/acceptance/rss] [--captures .trail-planner/benchmarks/e4-20261126/captures]
        [--memory-limit 12000] [--probe-memory 6000] [--extensions 0,1000,2000] [--multipliers 2,4,8] [--probe-weight 10]
        [--probe-seconds 120] [--modes proven,proven_x1,x1_all] [--skip-probes] [--output DIR]
Writes <output>/reroute-check-<time>.json (rewritten after every phase) and prints one line per finding.
"""
import argparse
import copy
from dataclasses import replace
import json
import os
from pathlib import Path
import pickle
import resource
import sys
import time
import numpy as np
from rasterio.features import rasterize
from rasterio.transform import Affine
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

os.environ.setdefault("TRAIL_PLANNER_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from aco_router import planner  # noqa: E402
from aco_router import search as search_module  # noqa: E402
from blockage_check import saved_settings  # noqa: E402

CASES = ("15km-slocan-valley", "30km-north-west", "hillside-polygon")
RESULTS = ".trail-planner/benchmarks/e5-20261127/acceptance/rss"
CAPTURES = ".trail-planner/benchmarks/e4-20261126/captures"
quiet = lambda *a, **k: None
never = lambda: False
no_live = lambda terrain, metadata: None


def rel_eq(a, b):
    return a is not None and b is not None and abs(a-b) <= 1e-6*max(1., abs(b))


def load_capture(name, results, captures, memory_mb):
    """The case's capture and the saved run it must match (coarse route cost, cascade status and cost)."""
    from refine_failures import capture
    saved = json.loads((Path(results)/f"{name}-auto-result.json").read_text())
    path = Path(captures)/f"{name}.pkl"
    capture_s = None
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        capture_s = capture(replace(saved_settings(saved["settings"]), memory_limit_mb=memory_mb), path, cascade=True)
    captured = pickle.loads(path.read_bytes())
    best = saved["routes"][0]
    corridor = next((c["cost"] for c in saved["screen"]["corridor_results"] if c["corridor_id"] == best["corridor_id"]), None)
    proof = (saved["screen"].get("proof") or {}).get("cost")
    cost = captured["found"].metrics["objective_cost"]
    record = (captured.get("cascade") or ({}, None))[0]
    want = saved["search"].get("cascade") or {}
    check = {"capture": str(path), "capture_s": capture_s, "coarse_cost": cost, "saved_corridor_cost": corridor, "saved_proof": proof,
             "coarse_matches_saved": rel_eq(cost, corridor) or rel_eq(cost, proof),
             "cascade": {k: record.get(k) for k in ("status", "cost", "weighted")}, "saved_cascade": {k: want.get(k) for k in ("status", "cost", "weighted", "used")},
             "cascade_matches_saved": record.get("status") == want.get("status") and (record.get("cost") == want.get("cost") or rel_eq(record.get("cost"), want.get("cost")))}
    return captured, saved, check


# --- refine_with_retries's own rules (closures there) ---------------------------------------------------------

def rejected_of(records):
    return [r for r in records if r["status"] == "infeasible on finer data" or
            (r["status"] == "partly refined" and any(map(planner.rejects, r.get("pieces", []))))]


def refine_score(records, route):
    return (sum(1 for r in records if r.get("unmeasured") or r.get("no_transition")), len(rejected_of(records)), not route["validated"], route["cost"])


def rejected_pieces(records):
    return [p for r in rejected_of(records) for p in r["pieces"] if planner.rejects(p)]


def proven(piece):
    """The widest corridor multiplier the piece's searches or flood proved empty (0: none). A corridor widens only
    when the narrower one is exhausted or ruled out, so every corridor before the last one searched is proven."""
    mults = planner.REFINE_CORRIDOR_MULTIPLIERS
    status = piece.get("search_status") or piece.get("status")
    last = piece.get("corridor_multiplier")
    m = 0
    for mult, r in zip(mults, piece.get("reach") or []):
        if r != "unreachable":
            break
        m = mult
    if last in mults:
        if status in ("corridor_exhausted", "infeasible") and "reason" in piece and "transition cell" not in (piece.get("reason") or ""):
            m = max(m, last)
        elif mults.index(last) > 0:
            m = max(m, mults[mults.index(last)-1])
    return m


def geometry(coarse, segments, settings):
    """Route vertices and the dense line of an attempt's route in its own grid's frame."""
    terrain = coarse["terrain"]
    points, headings, along, states = planner.route_vertices(terrain, segments, settings.constraints)
    line = np.concatenate([segments[0].points[:1]]+[s.points[1:] for s in segments])
    line_along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    cells, tier_at = planner.route_tiers(terrain, segments)
    return {"points": points, "headings": headings, "along": along, "states": states, "line": line, "line_along": line_along,
            "cells": cells, "tier_at": tier_at}


def sub_line(geo, lo, hi, strict=False):
    """The dense line between lo and hi (m along it); strict: inside them, as refine_with_retries's line block takes it."""
    along = geo["line_along"]
    keep = (along > lo) & (along < hi) if strict else (along >= lo-1e-9) & (along <= hi+1e-9)
    return geo["line"][keep]


def offsets(blocked_points, new_line):
    """Distances (grid units) of a blocked line's points from a new route's line: largest and median."""
    if not len(blocked_points):
        return None
    d, _ = cKDTree(new_line).query(blocked_points)
    return {"max_m": float(d.max()), "median_m": float(np.median(d)), "min_m": float(d.min())}


def judged(next_records, next_geo, piece_points):
    """The next attempt's stretches and pieces overlapping where a blocked piece was (along the new route)."""
    if next_records is None or not len(piece_points):
        return None
    _, idx = cKDTree(next_geo["line"]).query(piece_points[[0, -1]])
    lo, hi = sorted(float(next_geo["line_along"][i]) for i in idx)
    out = []
    for st in next_records:
        if st["to_m"] < lo or st["from_m"] > hi:
            continue
        entry = {k: st.get(k) for k in ("from_m", "to_m", "status", "reason", "no_transition", "unmeasured")}
        entry["pieces"] = [{k: p.get(k) for k in ("from_m", "to_m", "status", "search_status", "reason", "corridor_multiplier", "reach")}
                           for p in st.get("pieces") or [] if not (p["to_m"] < lo or p["from_m"] > hi)]
        out.append(entry)
    return {"along_m": [lo, hi], "stretches": out, "on_fine_data": bool(out)}


def summary_of(records, route, fc=None):
    score = refine_score(records, route)
    out = {"unmeasured": score[0], "rejected": score[1], "validated": route["validated"], "cost": route["cost"],
           "rejected_pieces": [{k: p.get(k) for k in ("from_m", "to_m", "status", "search_status", "corridor_multiplier", "reach")} for p in rejected_pieces(records)],
           "stretches": [{k: st.get(k) for k in ("from_m", "to_m", "status", "no_transition", "unmeasured", "reason")} for st in records]}
    if fc is not None:
        out["fine_check"] = {"passed": fc.get("passed"), "violations": len(fc.get("violations") or [])}
    return out


def check_fine(route, captured, route_settings):
    if not route["validated"]:
        return None
    return planner.fine_check(route, captured["terrain"], captured["metadata"], route_settings, never) or {}


# --- 1. the replay ---------------------------------------------------------------------------------------------

class Replay:
    """Wraps refine_route, cascade_route (the captured cascade), solve_route and repair_loops for one replay."""

    def __init__(self, cascade):
        self.cascade = cascade
        self.attempts, self.resolves, self.in_repair = [], [], False
        self.blocked = None  # the previous re-solve's blocked cells (refine_with_retries's restricted terrain accumulates)
        self.real = {n: getattr(planner, n) for n in ("refine_route", "cascade_route", "solve_route", "repair_loops")}

    def __enter__(self):
        for n in self.real:
            setattr(planner, n, getattr(self, n))
        return self

    def __exit__(self, *exc):
        for n, f in self.real.items():
            setattr(planner, n, f)

    def cascade_route(self, *args, **kwargs):
        record, mid = self.cascade
        return copy.deepcopy(record), mid

    def refine_route(self, coarse, settings, segments, layers, deadline, *rest, **kwargs):
        name = "cascade" if coarse.get("refined") else str(sum(1 for a in self.attempts if a["attempt"] != "cascade"))
        began = time.monotonic()
        pieces, records, warnings_ = self.real["refine_route"](coarse, settings, segments, layers, deadline, *rest, **kwargs)
        self.attempts.append({"attempt": name, "coarse": coarse, "segments": segments, "deadline": deadline, "began": began,
                              "ended": time.monotonic(), "records": records, "pieces": pieces})
        return pieces, records, warnings_

    def solve_route(self, terrain, start, goal, settings, deadline, *args, **kwargs):
        began = time.monotonic()
        found, tried = self.real["solve_route"](terrain, start, goal, settings, deadline, *args, **kwargs)
        if not self.in_repair:
            last = self.attempts[-1]
            self.resolves.append({"after_attempt": last["attempt"], "refine_left_s": last["deadline"]-began, "solve_s": found.runtime_s,
                                  "status": found.status, "cost": found.metrics["objective_cost"] if found.metrics else None,
                                  "crossings": found.metrics["self_crossings"] if found.metrics else None,
                                  "blocked_cells_added": int((terrain.blocked & ~(last["coarse"]["terrain"].blocked if self.blocked is None else self.blocked)).sum())})
            self.blocked = terrain.blocked
        return found, tried

    def repair_loops(self, terrain, start, goal, settings, found, *args, **kwargs):
        began = time.monotonic()
        self.in_repair = True
        try:
            again, repairs = self.real["repair_loops"](terrain, start, goal, settings, found, *args, **kwargs)
        finally:
            self.in_repair = False
        if self.resolves and "repair" not in self.resolves[-1]:
            self.resolves[-1]["repair"] = {"loop_repairs": repairs, "repair_s": time.monotonic()-began, "status": again.status,
                                           "cost": again.metrics["objective_cost"] if again.metrics else None,
                                           "crossings": again.metrics["self_crossings"] if again.metrics else None}
            self.resolves[-1]["_segments"] = again.segments if again.metrics else None
        return again, repairs


def replay(captured, route_settings, settings):
    record, result = {}, {"warnings": []}
    began = time.monotonic()
    with Replay(captured.get("cascade") or ({"status": "skipped", "reason": "not captured"}, None)) as rec:
        pieces = planner.refine_with_retries(captured["terrain"], captured["metadata"], captured["start"], captured["goal"], route_settings,
                                             captured["found"], captured["layers"], captured["native"], settings, record, result, never,
                                             quiet, quiet, quiet, no_live, None, quiet, solve=captured["solve"], winning=True)[0]
    wall = time.monotonic()-began
    route = planner.describe_route(pieces, route_settings, captured["metadata"])
    fc = check_fine(route, captured, route_settings)
    for a in rec.attempts:
        a["geo"] = geometry(a["coarse"], a["segments"], route_settings)
        a["route"] = planner.describe_route(a["pieces"], route_settings, captured["metadata"])
        a["summary"] = summary_of(a["records"], a["route"])
    coarse_attempts = [a for a in rec.attempts if a["attempt"] != "cascade"]
    resolves = []
    for i, r in enumerate(rec.resolves):
        k = int(r["after_attempt"])
        before = coarse_attempts[k]
        after = coarse_attempts[k+1] if k+1 < len(coarse_attempts) else None
        new_segments = r.pop("_segments", None)
        new_line = (after["geo"]["line"] if after else
                    np.concatenate([new_segments[0].points[:1]]+[s.points[1:] for s in new_segments]) if new_segments else None)
        dx = captured["terrain"].dx
        blocked = []
        for p in rejected_pieces(before["records"]):
            pts = sub_line(before["geo"], p["from_m"]+2*dx, p["to_m"]-2*dx)
            blocked.append({"from_m": p["from_m"], "to_m": p["to_m"], "status": p.get("search_status") or p.get("status"),
                            "proven_multiplier": proven(p), "moved": offsets(pts, new_line) if new_line is not None else None,
                            "next_attempt": judged(after["records"] if after else None, after["geo"] if after else None, pts)})
        why = None
        if after is None:
            why = ("the re-solve found no route" if r["status"] not in ("valid",) and r.get("cost") is None else
                   "the re-solved route crosses itself" if (r.get("repair") or {}).get("crossings") else "no next attempt (time or retries)")
        resolves.append(r | {"blocked": blocked, "no_next_attempt": why})
    out = {"wall_s": wall, "cascade": {k: (record.get("cascade") or {}).get(k) for k in ("status", "used", "reason", "cost")},
           "attempts": [{"attempt": a["attempt"], "refine_s": a["ended"]-a["began"], "left_after_s": a["deadline"]-a["ended"]} | a["summary"]
                        for a in rec.attempts],
           "resolves": resolves, "reported": {"cost": route["cost"], "validated": route["validated"],
                                              "fine_check": {"passed": fc.get("passed"), "violations": len(fc.get("violations") or [])} if fc else None}}
    return out, rec.attempts


# --- 2. probes further out -------------------------------------------------------------------------------------

def regions(records):
    """Runs of consecutive rejected pieces in each stretch: (stretch, pieces)."""
    out = []
    for st in records:
        run = []
        for p in st.get("pieces") or []:
            if planner.rejects(p):
                run.append(p)
            elif run:
                out.append((st, run)); run = []
        if run:
            out.append((st, run))
    return out


def transition(geo, coarse, fine, offset, tier, target, side, settings):
    """The vertex refine_route would take as a transition nearest `target` metres along, searching outward up to
    REFINE_SEARCH_M (side -1: entries before it, +1: exits after it); the route's end when target passes it."""
    along, points = geo["along"], geo["points"]
    last = len(points)-1
    if side < 0 and target <= 0:
        return 0, (0., 0.)
    if side > 0 and target >= along[last]:
        return last, (0., 0.)
    terrain = coarse["terrain"]
    inside = distance_transform_edt(np.asarray(terrain.datasets) == tier)*terrain.dx
    order = [j for j in range(last+1) if (along[j] <= target and target-along[j] <= planner.REFINE_SEARCH_M)] if side < 0 else \
            [j for j in range(last+1) if (along[j] >= target and along[j]-target <= planner.REFINE_SEARCH_M)]
    order = sorted(order, key=lambda j: abs(along[j]-target))
    for j in order:
        if inside[geo["cells"][j]] < terrain.dx-1e-9:
            continue
        check = planner._agreement(points[j], along[j], fine, offset, terrain, geo["line"], geo["line_along"], terrain.dx)
        if check and check[0] <= settings.seam_tolerance_m and check[1] <= settings.seam_slope_tolerance_pct:
            return j, check
    return None, None


def probe_region(attempt, captured, route_settings, stretch, run, args):
    coarse, geo = attempt["coarse"], attempt["geo"]
    terrain, metadata = coarse["terrain"], coarse["metadata"]
    settings, limits, weights = route_settings, route_settings.constraints, route_settings.weights
    lo, hi = run[0]["from_m"], run[-1]["to_m"]
    along, last = geo["along"], len(geo["points"])-1
    inner = [t for j, t in enumerate(geo["tier_at"]) if lo <= along[j] <= hi]
    tier = max(set(inner), key=inner.count)
    tiers = planner.refinable_tiers(metadata, settings)
    out = {"attempt": attempt["attempt"], "from_m": lo, "to_m": hi, "pieces": [(p["from_m"], p["to_m"], p.get("search_status") or p.get("status"), proven(p)) for p in run],
           "dataset": metadata["tiers"][tier]["label"] if tier >= 0 else None, "stretch_resolution_m": stretch.get("resolution_m"), "combos": []}
    if tier < 0 or tier not in tiers:
        out["skipped"] = "the region's tier is not refinable"
        return out
    reach_far = max(args.extensions)+planner.REFINE_SEARCH_M
    span_idx = [j for j in range(last+1) if lo-reach_far <= along[j] <= hi+reach_far]
    span = geo["points"][min(span_idx):max(span_idx)+1]
    gsf = metadata.get("grid_scale_factor", 1.)
    margin = max(args.multipliers)*settings.corridor_width_m*gsf
    began = time.monotonic()
    try:
        bounds, fine_res = planner.fine_window(planner._to_proj(span, metadata), metadata, tiers[tier], margin)
        window = {"bounds": bounds, "resolution_m": fine_res, "grid_scale_factor": metadata["grid_scale_factor"]}
        dem, meta_f, _, src = planner.prepare_dem(settings, never, window=window, tiers=[info["key"]])
    except MemoryError as exc:
        out["skipped"] = f"fine window does not fit: {exc}"
        return out
    fine = planner.terrain_with_layers(dem, meta_f, captured["layers"], src, settings.search_polygon)
    offset = planner.frame_offset(metadata, meta_f)
    out.update(fine_m=fine_res, window_cells=int(fine.elevation.size), window_s=time.monotonic()-began,
               fine_data_km2=float((~fine.blocked).sum()*fine.dx*fine.dy/1e6))
    shape = fine.elevation.shape
    for ext in args.extensions:
        u, cu = transition(geo, coarse, fine, offset, tier, lo-ext, -1, settings)
        v, cv = transition(geo, coarse, fine, offset, tier, hi+ext, +1, settings)
        base = {"extension_m": ext, "entry_m": None if u is None else float(along[u]), "exit_m": None if v is None else float(along[v])}
        if u is None or v is None:
            out["combos"].append(base | {"verdict": "no transition", "side": "entry" if u is None else "exit"})
            continue
        start_f, goal_f = fine.cell(geo["points"][u]+offset), fine.cell(geo["points"][v]+offset)
        if not (fine.valid_cell(*start_f) and fine.valid_cell(*goal_f)):
            out["combos"].append(base | {"verdict": "transition cell blocked or without fine data"})
            continue
        lines = [r for r in (geo["line"][geo["line_along"] <= along[u]+1e-9]+offset, geo["line"][geo["line_along"] >= along[v]-1e-9]+offset) if len(r) >= 2]
        restricted = fine
        if lines:
            mask = rasterize([{"type": "LineString", "coordinates": r.tolist()} for r in lines], out_shape=shape,
                             transform=Affine(fine.dx, 0, -fine.dx/2, 0, fine.dy, -fine.dy/2), all_touched=True, dtype="uint8").astype(bool)
            rr, cc = np.ogrid[:shape[0], :shape[1]]
            clear = 1.5*metadata["resolution_m"]/gsf
            for r0, c0 in (start_f, goal_f):
                mask &= np.hypot((rr-r0)*fine.dy, (cc-c0)*fine.dx) > clear
            restricted = fine.with_blocked(fine.blocked | mask)
        stretch_line = sub_line(geo, along[u], along[v])+offset
        h_start = None if u == 0 else search_module.heading_index(geo["headings"][u], fine.dx, fine.dy, settings.construction)
        h_goal = None if v == last else search_module.heading_index(geo["headings"][v], fine.dx, fine.dy, settings.construction)
        # Widest first: no route there means none in a narrower corridor (a subset); a route there is narrowed down.
        none_at = None
        for m in sorted(args.multipliers, reverse=True):
            corridor = planner.corridor_mask(stretch_line.tolist(), shape, fine.dx, fine.dy, settings.corridor_width_m*m)
            row = base | {"multiplier": m, "corridor_km2": float((corridor & ~restricted.blocked).sum()*fine.dx*fine.dy/1e6)}
            if none_at is not None:
                out["combos"].append(row | {"verdict": f"none (none in the wider x{none_at:g} corridor)"})
                continue
            flood = search_module.reachable(restricted, start_f, goal_f, limits, weights, construction=settings.construction, corridor=corridor,
                                            start_heading=h_start, goal_heading=h_goal, time_limit_s=args.probe_seconds, memory_limit_mb=args.probe_memory)
            row["flood"] = {"status": flood.status, "runtime_s": flood.runtime_s}
            if flood.reachable is False:
                out["combos"].append(row | {"verdict": "none (no lattice route even without the steep rule)"})
                print(f"   probe {out['attempt']} {lo:.0f}-{hi:.0f} +{ext:g} x{m:g}: flood unreachable", flush=True)
                none_at = m
                continue
            found = search_module.search(restricted, start_f, goal_f, limits, weights, construction=settings.construction, corridor=corridor,
                                         start_heading=h_start, goal_heading=h_goal, start_state=geo["states"][u],
                                         goal_state=None if v == last else geo["states"][v], heuristic_weight=args.probe_weight,
                                         time_limit_s=args.probe_seconds, memory_limit_mb=args.probe_memory,
                                         rss_limit_mb=max(args.memory_limit, args.probe_memory))
            row["steep_search"] = {"status": found.status, "expanded": found.expanded, "runtime_s": found.runtime_s,
                                   "cost": found.metrics["objective_cost"] if found.metrics else None,
                                   "tables": (found.edge_tables or {}).get("used"), "build_s": (found.edge_tables or {}).get("build_s")}
            if found.metrics is not None:
                row["verdict"] = "route"
                row["route_offset"] = offsets(found.metrics["points"] if "points" in found.metrics else
                                              np.concatenate([s.points for s in found.segments]), stretch_line)
            else:
                row["verdict"] = "none (exhausted with the steep rule)" if found.status in ("infeasible", "corridor_exhausted") else "unknown"
                if row["verdict"].startswith("none"):
                    none_at = m
            print(f"   probe {out['attempt']} {lo:.0f}-{hi:.0f} +{ext:g} x{m:g}: flood {flood.status} ({flood.runtime_s:.1f} s), "
                  f"steep search {found.status} {row['steep_search']['cost']} ({found.runtime_s:.0f} s) -> {row['verdict']}", flush=True)
            out["combos"].append(row)
    return out


# --- 3. coarse re-solves with a band blocked ---------------------------------------------------------------------

def band_multiplier(piece, mode):
    """Corridor multiplier of a rejected piece's band (0: today's line block). proven: the widest corridor proved
    empty (E6b's rule); proven_x1: x1 where some corridor is proved empty (only proven cells, a narrower band);
    x1_all: at least x1 for every rejected piece (an upper bound: E4a found no route in any x1 corridor)."""
    m = proven(piece)
    return {"proven": m, "proven_x1": min(m, 1), "x1_all": max(m, 1), "line": 0}[mode]


def block(restricted, terrain, records, geo, mode, settings, start, goal):
    """refine_with_retries's blocking step with the band rule (mode "line": today's)."""
    blocked = restricted.blocked.copy()
    shape = blocked.shape
    rr, cc = np.ogrid[:shape[0], :shape[1]]
    keep = np.zeros(shape, bool)
    for r0, c0 in (start, goal):
        keep |= np.hypot((rr-r0)*terrain.dy, (cc-c0)*terrain.dx) <= 2*terrain.dx
    bands = []
    for p in rejected_pieces(records):
        m = band_multiplier(p, mode)
        inner = sub_line(geo, p["from_m"]+2*terrain.dx, p["to_m"]-2*terrain.dx, strict=True)
        if m:
            mask = planner.corridor_mask(sub_line(geo, p["from_m"], p["to_m"]).tolist(), shape, terrain.dx, terrain.dy, settings.corridor_width_m*m)
            blocked |= mask
            bands.append({"from_m": p["from_m"], "to_m": p["to_m"], "blocked_band_m": settings.corridor_width_m*m, "cells": int(mask.sum())})
        else:
            for q in inner:
                blocked[terrain.cell(q)] = True
            bands.append({"from_m": p["from_m"], "to_m": p["to_m"], "blocked_band_m": None, "cells": len(inner)})
    return restricted.with_blocked(blocked & ~keep | (restricted.blocked & keep)), bands


def band_attempts(captured, attempts, route_settings, settings, mode):
    """The coarse route's re-solves from the replay's attempt 0, blocking per mode, within the replay's deadline."""
    first = next((a for a in attempts if a["attempt"] == "0"), None)
    if first is None:
        # refine_with_retries returns after a refined cascade route with nothing rejected or unmeasured.
        return [{"skipped": "no coarse attempt"}]
    terrain, start, goal, solve = captured["terrain"], captured["start"], captured["goal"], captured["solve"]
    coarse = {"terrain": terrain, "metadata": captured["metadata"], "start": start, "goal": goal, "native_m": captured["native"]}
    deadline = time.monotonic()+(first["deadline"]-first["ended"])
    restricted, records, geo, out = terrain, first["records"], first["geo"], []
    for k in range(1, planner.MAX_REFINE_RETRIES+1):
        if not rejected_of(records) or time.monotonic() >= deadline:
            break
        restricted, bands = block(restricted, terrain, records, geo, mode, route_settings, start, goal)
        began = time.monotonic()
        solve_deadline = began+settings.time_limit_s
        again, more = planner.solve_route(restricted, start, goal, route_settings, solve_deadline, never, quiet, **solve)
        again, repairs = planner.repair_loops(restricted, start, goal, route_settings, again, more, solve_deadline, never, quiet, quiet, quiet, None, **solve)
        rec = {"attempt": k, "mode": mode, "bands": bands, "refine_left_s": deadline-began, "resolve_s": time.monotonic()-began,
               "status": again.status, "coarse_cost": again.metrics["objective_cost"] if again.metrics else None,
               "crossings": again.metrics["self_crossings"] if again.metrics else None, "loop_repairs": repairs}
        if again.metrics is None or again.metrics["self_crossings"]:
            rec["stopped"] = "no route" if again.metrics is None else "crosses itself"
            out.append(rec)
            print(f"   band {mode} attempt {k}: re-solve {again.status}, {rec['stopped']} ({rec['resolve_s']:.0f} s)", flush=True)
            break
        new_geo = geometry(coarse, again.segments, route_settings)
        rec["moved"] = [b | {"moved": offsets(sub_line(geo, b["from_m"], b["to_m"]), new_geo["line"])} for b in bands]
        clock = time.monotonic()
        pieces, records, _ = planner.refine_route(coarse, route_settings, again.segments, captured["layers"], deadline, never, quiet, quiet, no_live,
                                                  quiet, h_field=solve.get("h_field"))
        route = planner.describe_route(pieces, route_settings, captured["metadata"])
        fc = check_fine(route, captured, route_settings)
        rec.update(refine_s=time.monotonic()-clock, left_after_s=deadline-time.monotonic(), score=list(refine_score(records, route)), **summary_of(records, route, fc))
        rec["_route"], rec["_geo"], rec["_meta"] = (route, records, pieces), new_geo, captured["metadata"]
        out.append(rec)
        print(f"   band {mode} attempt {k}: coarse {rec['coarse_cost']:.2f} -> rejected {rec['rejected']}, unmeasured {rec['unmeasured']}, "
              f"cost {rec['cost']:.2f}, fine check {rec.get('fine_check')}, resolve {rec['resolve_s']:.0f} s + refine {rec['refine_s']:.0f} s", flush=True)
        geo = new_geo
    return out


# --- 4. the cascade with a band blocked --------------------------------------------------------------------------

def cascade_band(captured, attempts, route_settings, settings, mode):
    att = next((a for a in attempts if a["attempt"] == "cascade"), None)
    if att is None:
        return {"skipped": "no cascade attempt"}
    mid, geo = att["coarse"], att["geo"]
    old_meta = mid["metadata"]
    bands = []
    for p in rejected_pieces(att["records"]):
        m = band_multiplier(p, mode)
        pts = sub_line(geo, p["from_m"], p["to_m"]) if m else sub_line(geo, p["from_m"]+2*mid["terrain"].dx, p["to_m"]-2*mid["terrain"].dx, strict=True)
        bands.append({"from_m": p["from_m"], "to_m": p["to_m"], "points": pts, "width": route_settings.corridor_width_m*m})
    if not bands:
        return {"skipped": "the cascade attempt has no rejected piece"}
    real = planner.terrain_with_layers
    ends = geo["line"][[0, -1]]
    def banded(dem, meta, layers, src, polygon):
        t = real(dem, meta, layers, src, polygon)
        off = planner.frame_offset(old_meta, meta)
        mask = np.zeros(t.elevation.shape, bool)
        for b in bands:
            pts = b["points"]+off
            if b["width"]:
                mask |= planner.corridor_mask(pts.tolist(), mask.shape, t.dx, t.dy, b["width"])
            else:
                for q in pts:
                    cell = t.cell(q)
                    if 0 <= cell[0] < mask.shape[0] and 0 <= cell[1] < mask.shape[1]:
                        mask[cell] = True
        rr, cc = np.ogrid[:mask.shape[0], :mask.shape[1]]
        for e in ends+off:
            r0, c0 = t.cell(e)
            mask &= np.hypot((rr-r0)*t.dy, (cc-c0)*t.dx) > 2*captured["terrain"].dx
        b_cells = int((mask & ~t.blocked).sum())
        out["blocked_cells"] = b_cells
        return t.with_blocked(t.blocked | mask)
    out = {"mode": mode, "bands": [{k: b[k] for k in ("from_m", "to_m", "width")} for b in bands]}
    began = time.monotonic()
    planner.terrain_with_layers = banded
    try:
        record, new = planner.cascade_route(captured["terrain"], captured["metadata"], captured["start"], captured["goal"], route_settings,
                                            captured["found"], captured["layers"], captured["solve"], never, quiet, quiet, no_live, True)
    finally:
        planner.terrain_with_layers = real
    out["cascade_s"] = time.monotonic()-began
    out["cascade"] = {k: record.get(k) for k in ("status", "cost", "weighted", "coarse_line", "reason", "moved", "ladder", "band_km2")}
    print(f"   cascade band {mode}: {record.get('status')} {record.get('cost')} ({out['cascade_s']:.0f} s) {record.get('reason') or ''}", flush=True)
    if new is None:
        return out
    new_geo = geometry(new, new["segments"], route_settings)
    out["moved"] = [{"from_m": b["from_m"], "to_m": b["to_m"], "moved": offsets(b["points"]+planner.frame_offset(old_meta, new["metadata"]), new_geo["line"])}
                    for b in bands]
    native = new["native_m"]
    unrefined = planner.describe_route([planner.Piece(new["terrain"], new["metadata"], new["start"], new["goal"], new["segments"], native_m=native,
                                                      dataset="intermediate", resolution_m=new["metadata"]["resolution_m"], refined=True, grid="intermediate")],
                                       route_settings, captured["metadata"])
    out["unrefined_validated"] = unrefined["validated"] and not unrefined["metrics"]["self_crossings"]
    if not out["unrefined_validated"]:
        out["unrefined_errors"] = unrefined.get("validation_errors")
        return out
    clock = time.monotonic()
    pieces, records, _ = planner.refine_route(new, route_settings, new["segments"], captured["layers"], time.monotonic()+settings.time_limit_s, never,
                                              quiet, quiet, no_live, quiet, h_field=new["h_field"])
    route = planner.describe_route(pieces, route_settings, captured["metadata"])
    fc = check_fine(route, captured, route_settings)
    out.update(refine_s=time.monotonic()-clock, score=list(refine_score(records, route)), **summary_of(records, route, fc))
    out["_route"], out["_geo"], out["_meta"] = (route, records, pieces), new_geo, new["metadata"]
    print(f"   cascade band {mode}: refined -> rejected {out['rejected']}, unmeasured {out['unmeasured']}, cost {out['cost']:.2f}, "
          f"fine check {out.get('fine_check')} ({out['refine_s']:.0f} s)", flush=True)
    return out


# --- go / no-go ----------------------------------------------------------------------------------------------------

def proj_lines(records, geo, metadata):
    return [planner._to_proj(sub_line(geo, p["from_m"], p["to_m"]), metadata) for p in rejected_pieces(records)]


def newly_rejected(new_records, new_geo, new_meta, old, width):
    """Rejected pieces of a new attempt more than width (projected m) from every rejected piece of the old one."""
    olds = np.concatenate(old) if old else np.zeros((0, 2))
    tree = cKDTree(olds) if len(olds) else None
    out = []
    for p, line in zip(rejected_pieces(new_records), proj_lines(new_records, new_geo, new_meta)):
        if tree is None or not len(line) or tree.query(line)[0].min() > width:
            out.append((p["from_m"], p["to_m"]))
    return out


def usable(name, route):
    """refine_with_retries's gate: a cascade attempt (today's or banded) competes only when its refined route validates and
    does not cross itself; coarse attempts always compete."""
    return not name.startswith("cascade") or (route["validated"] and not route["metrics"]["self_crossings"])


def go_numbers(attempts, bands, cascades, route_settings, settings):
    """E6b: does a band re-solve remove a rejected stretch from the reported route (or the attempt that would win)?
    E6c: does the banded cascade remove one that E6b alone does not? A go also needs the winner to validate."""
    today = [(tuple(refine_score(a["records"], a["route"])), a["attempt"], a) for a in attempts if usable(a["attempt"], a["route"])]
    winner = min(today, key=lambda t: (t[0], t[1] != "cascade"))
    old = proj_lines(winner[2]["records"], winner[2]["geo"], winner[2]["coarse"]["metadata"])
    out = {"today_winner": winner[1], "today_score": list(winner[0])}
    width = route_settings.corridor_width_m
    def judge(extra):
        # Today's re-solves are what E6b replaces: today's cascade attempt and attempt 0, plus the new attempts.
        pool = [(t[0], t[1], t[2]["records"], t[2]["geo"], t[2]["coarse"]["metadata"]) for t in today if t[1] in ("cascade", "0")]
        for name, x in extra:
            if usable(name, x["_route"][0]):
                pool.append((tuple(x["score"]), name, x["_route"][1], x["_geo"], x["_meta"]))
        best = min(pool, key=lambda t: (t[0], not t[1].startswith("cascade")))
        fresh = newly_rejected(best[2], best[3], best[4], old, width)
        return {"winner": best[1], "score": list(best[0]), "rejected_removed": winner[0][1]-best[0][1], "newly_rejected": fresh,
                "go": best[1] != winner[1] and best[0][0] == 0 and best[0][1] < winner[0][1] and not best[0][2] and not fresh}
    for mode, runs in bands.items():
        extra = [(f"band-{mode}-{r['attempt']}", r) for r in runs if "_route" in r]
        out[f"E6b_{mode}"] = judge(extra)
    for mode, c in cascades.items():
        extra = [(f"band-{mode}-{r['attempt']}", r) for r in bands.get(mode, []) if "_route" in r]
        e6b = judge(extra)
        if "_route" in c:
            extra = extra+[(f"cascade-band-{mode}", c)]
        both = judge(extra)
        out[f"E6c_{mode}"] = both | {"e6b_alone_rejected": e6b["score"][1], "extra_s": c.get("cascade_s", 0)+c.get("refine_s", 0),
                                     "go": both["winner"].startswith("cascade-band") and both["score"][1] < e6b["score"][1] and both["score"][0] == 0
                                     and not both["score"][2]
                                     and c.get("cascade_s", 0) <= settings.time_limit_s and not both["newly_rejected"]}
    return out


def strip(x):
    if isinstance(x, dict):
        return {k: strip(v) for k, v in x.items() if not k.startswith("_")}
    if isinstance(x, list):
        return [strip(v) for v in x]
    return x


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", default=",".join(CASES))
    parser.add_argument("--results", default=RESULTS)
    parser.add_argument("--captures", default=CAPTURES)
    parser.add_argument("--memory-limit", type=float, default=12000)
    parser.add_argument("--probe-memory", type=float, default=6000)
    parser.add_argument("--extensions", default="0,1000,2000")
    parser.add_argument("--multipliers", default="2,4,8")
    parser.add_argument("--probe-weight", type=float, default=10)
    parser.add_argument("--probe-seconds", type=float, default=120)
    parser.add_argument("--modes", default="proven,proven_x1,x1_all")
    parser.add_argument("--skip-probes", action="store_true")
    parser.add_argument("--output", default=".trail-planner/benchmarks")
    args = parser.parse_args(argv)
    args.extensions = [float(v) for v in args.extensions.split(",")]
    args.multipliers = [float(v) for v in args.multipliers.split(",")]
    modes = [m for m in args.modes.split(",") if m]
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir/f"reroute-check-{time.strftime('%Y%m%d-%H%M%S')}.json"
    report = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "args": {k: v for k, v in vars(args).items()}, "cases": {}}
    save = lambda: path.write_text(json.dumps(strip(report), indent=1, default=str))
    for name in [c for c in args.cases.split(",") if c]:
        captured, saved, check = load_capture(name, args.results, args.captures, args.memory_limit)
        print(f"{name}: capture {check}", flush=True)
        case = report["cases"][name] = {"capture": check}
        if not (check["coarse_matches_saved"] and check["cascade_matches_saved"]):
            case["skipped"] = "the capture does not match the saved run"
            print(f"{name}: capture does not match {args.results}; skipped", flush=True)
            save()
            continue
        route_settings = replace(captured["route_settings"], memory_limit_mb=args.memory_limit)
        settings = replace(captured["settings"], memory_limit_mb=args.memory_limit)
        search_module.set_threads(route_settings.worker_count())
        began = time.monotonic()
        case["replay"], attempts = replay(captured, route_settings, settings)
        saved_attempts = [{k: a.get(k) for k in ("attempt", "rejected", "unmeasured", "cost", "validated")} for a in saved["search"].get("refinement") or []]
        case["saved_attempts"] = saved_attempts
        print(f"{name}: replay {case['replay']['wall_s']:.0f} s, attempts "
              f"{[(a['attempt'], a['rejected'], a['unmeasured'], round(a['cost'], 2)) for a in case['replay']['attempts']]} "
              f"(saved {[(a['attempt'], a['rejected'], a['unmeasured'], round(a['cost'], 2)) for a in saved_attempts]}); "
              f"re-solves {[(r['after_attempt'], r['status'], r.get('cost'), r['no_next_attempt']) for r in case['replay']['resolves']]}", flush=True)
        save()
        case["probes"] = []
        if not args.skip_probes:
            for a in attempts:
                for stretch, run in regions(a["records"]):
                    print(f"{name}: probes {a['attempt']} {run[0]['from_m']:.0f}-{run[-1]['to_m']:.0f} m", flush=True)
                    case["probes"].append(probe_region(a, captured, route_settings, stretch, run, args))
                    save()
        bands, cascades = {}, {}
        for mode in modes:
            runs = bands[mode] = band_attempts(captured, attempts, route_settings, settings, mode)
            case.setdefault("band", {})[mode] = runs
            save()
            cascades[mode] = cascade_band(captured, attempts, route_settings, settings, mode)
            case.setdefault("cascade_band", {})[mode] = cascades[mode]
            save()
        case["go"] = go_numbers(attempts, bands, cascades, route_settings, settings)
        case["wall_s"] = time.monotonic()-began
        case["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
        print(f"{name}: go {json.dumps(strip(case['go']), default=str)}", flush=True)
        save()
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
