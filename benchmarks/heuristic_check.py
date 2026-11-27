"""Heuristic check (Part E, E0b/E0c and E3's measurement): how tight and how fast is the lattice field?

Starts from the D0b captures (.trail-planner/benchmarks/d0-20261123/refine-failures/<case>.pkl: the coarse
route and everything refine_with_retries takes), so nothing before refinement runs. It replays the
refinement at workers = 1 with the cascade off, as D0b did ("today"), and right after each piece's search
it replays that piece again with today's budget and arguments, the heuristic raised by
search.lattice_field ("field_cell", over the piece's widest corridor, its time counted in the piece's
budget as E1 would count it: piece_field returns the larger of today's field and field_cell). The replay
runs on a clock that hides its own duration from refine_route, so today's later pieces keep their
budgets and today's outcomes stay those of a plain replay.

Per piece it records today's outcome and the replay's (status, expanded, runtime, route found, cost:
for pieces both refine, equal within 1e-6), the cost of the route found (the refined pieces' search cost;
for today's time-limited pieces the best route of an exact search with field_cell up to --long-seconds),
and h at the start over that cost for today's heuristic, the relaxed field without SCREEN_SAFETY and
margins, field_cell and field_state (the start heading's value), the field's build time (field_s) against
the piece's budget, and the build time and start value of a field bounded at --slack × the start's value.

E0c: each time-limited piece's exact search is run again for its budget and its store is read: states per
(cell, heading), the share of steep states and the share dominated by another stored state of the same
(cell, heading) (no dearer, outside a steep run or with no more steep distance and at least as much
recovery: the order goal_state uses), and the share dominated by a steep state alone (what E2 adds to
today's (0, 0) rule).

E3: for the --cascade cases, the cascade's band (cascade_route up to its first search) and field_cell over
it: build time against time_limit_s and its value at the start against --cascade-cost.

Cached data only (TRAIL_PLANNER_OFFLINE is set). Searches use --memory-limit MB.

Usage (from the project root):
    .venv/bin/python benchmarks/heuristic_check.py [--cases 15km-slocan-valley,30km-north-west,hillside-polygon]
        [--captures .trail-planner/benchmarks/d0-20261123/refine-failures] [--memory-limit 12000]
        [--long-seconds 600] [--slack 1.5] [--cascade 15km-slocan-valley] [--cascade-cost 121498]
        [--cascade-seconds 1800] [--output DIR]
Writes <output>/heuristic-check-<time>.json and prints one line per piece and the go/no-go numbers.
"""
import argparse
from dataclasses import replace
import inspect
import json
import math
import os
from pathlib import Path
import pickle
import statistics
import sys
import time
import numba
import numpy as np

os.environ.setdefault("TRAIL_PLANNER_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from aco_router import planner, screen  # noqa: E402
from aco_router import search as search_module  # noqa: E402
from aco_router.terrain import lower_bound  # noqa: E402

CASES = ("15km-slocan-valley", "30km-north-west", "hillside-polygon")
CAPTURES = ".trail-planner/benchmarks/d0-20261123/refine-failures"
quiet = lambda *a, **k: None

# A clock refine_route and search read (time.monotonic): replays run under `hidden`, which adds their
# duration to the offset afterwards, so the outer refinement sees no time pass.
REAL_MONOTONIC = time.monotonic
OFFSET = [0.]
time.monotonic = lambda: REAL_MONOTONIC()-OFFSET[0]


def hidden(fn):
    began = REAL_MONOTONIC()
    try:
        return fn()
    finally:
        OFFSET[0] += REAL_MONOTONIC()-began


def at(field, cell):
    return None if field is None else float(field[cell])


class Recorder:
    """Wraps planner.search, planner._search_piece and planner.piece_field."""

    def __init__(self, slack):
        self.slack = slack
        self.real = {name: getattr(planner, name) for name in ("search", "_search_piece", "piece_field")}
        self.signature = inspect.signature(self.real["_search_piece"])
        self.pieces, self.log, self.mode, self.stash, self.attempt = [], None, "today", {}, -1
        self.real_refine = planner.refine_route

    def __enter__(self):
        planner.search, planner._search_piece, planner.piece_field = self.search, self.search_piece, self.piece_field
        planner.refine_route = self.refine_route
        return self

    def __exit__(self, *exc):
        for name, real in self.real.items():
            setattr(planner, name, real)
        planner.refine_route = self.real_refine

    def refine_route(self, *args, **kwargs):
        self.attempt += 1
        return self.real_refine(*args, **kwargs)

    def search(self, terrain, start, goal, limits, weights, **kw):
        found = self.real["search"](terrain, start, goal, limits, weights, **kw)
        if self.log is not None:
            weight = kw.get("heuristic_weight", 1.)
            rec = {"kind": "seed" if weight > 1 else "exact", "status": found.status, "expanded": found.expanded, "runtime_s": found.runtime_s,
                   "time_limit_s": kw.get("time_limit_s"), "found": found.metrics is not None, "incumbent": kw.get("incumbent") is not None,
                   "cost": found.metrics["objective_cost"] if found.metrics else None, "corridor_cells": int(kw["corridor"].sum()) if kw.get("corridor") is not None else None}
            self.log.append(rec)
            if self.mode == "today" and rec["kind"] == "exact" and "_exact_args" not in self.current:
                self.current["_exact_args"] = (terrain, start, goal, limits, weights, dict(kw))
        return found

    def piece_field(self, terrain, stretch, goal, width, limits, weights):
        own = self.real["piece_field"](terrain, stretch, goal, width, limits, weights)
        if self.mode == "today":
            self.stash.update(today_own=own, restricted=terrain, stretch=stretch, width=width)
            return own
        corridor = planner.corridor_mask(stretch.tolist(), terrain.elevation.shape, terrain.dx, terrain.dy, width)
        lf = search_module.lattice_field(terrain, goal, limits, weights, corridor=corridor, goal_heading=self.stash["goal_heading"])
        self.stash.update(field=lf, corridor=corridor)
        return np.maximum(own, lf.cell)

    def search_piece(self, *args, **kwargs):
        a = self.signature.bind(*args, **kwargs).arguments
        u, v, along, last = a["u"], a["v"], a["along"], a["last"]
        fine, offset, settings = a["fine_terrain"], a["offset"], a["settings"]
        dx, dy = fine.dx, fine.dy
        start, goal = fine.cell(a["points"][u]+offset), fine.cell(a["points"][v]+offset)
        h_start = None if u == 0 else search_module.heading_index(a["headings"][u], dx, dy, settings.construction)
        h_goal = None if v == last else search_module.heading_index(a["headings"][v], dx, dy, settings.construction)
        piece = {"attempt": self.attempt, "from_m": float(along[u]), "to_m": float(along[v]), "length_m": float(along[v]-along[u]),
                 "fine_m": a["fine_res"], "budget_s": float(a["budget"]), "start_heading": h_start, "goal_heading": h_goal,
                 "start_state": list(a["states"][u]), "today": {"searches": []}, "replay": {"searches": []}}
        self.current, self.stash = piece, {"goal_heading": h_goal}
        # Today's piece, as refine_route runs it.
        self.mode, self.log = "today", piece["today"]["searches"]
        outcome = self.real["_search_piece"](*args, **kwargs)
        piece["today"].update({k: outcome.get(k) for k in ("status", "field_s", "reason", "coarse_line_on_fine_data", "weighted")})
        today_stash = dict(self.stash)

        def again():
            self.mode, self.log = "replay", piece["replay"]["searches"]
            replayed = self.real["_search_piece"](*args, **kwargs)
            piece["replay"].update({k: replayed.get(k) for k in ("status", "field_s", "reason", "weighted")})
            self.measure(piece, start, goal, h_start, today_stash, a)
        self.log = None
        hidden(again)
        self.mode, self.log = "today", None
        self.pieces.append(piece)
        return outcome

    def measure(self, piece, start, goal, h_start, today, a):
        """h at the start of each candidate (after the replay, outside every budget)."""
        restricted, limits, weights = today.get("restricted"), a["limits"], a["weights"]
        lf = self.stash.get("field")
        exact_args = piece.pop("_exact_args", None)
        for side in ("today", "replay"):
            found = [s for s in piece[side]["searches"] if s["found"]]
            piece[side]["exact_finished"] = any(s["kind"] == "exact" and s["status"] == "valid" for s in piece[side]["searches"])
            piece[side]["cost"] = min((s["cost"] for s in found), default=None)
            piece[side]["expanded"] = sum(s["expanded"] for s in piece[side]["searches"])
            piece[side]["runtime_s"] = sum(s["runtime_s"] for s in piece[side]["searches"])
        if restricted is None or lf is None:
            return
        fine = a["fine_terrain"]
        z0, z1 = float(fine.elevation[start]), float(fine.elevation[goal])
        lb = lower_bound(math.hypot((start[0]-goal[0])*fine.dy, (start[1]-goal[1])*fine.dx), z1-z0, weights.grade, weights.ascent, weights.descent, limits.max_grade_pct)
        fine_h = a.get("fine_h")
        upsampled = 0.
        if fine_h is not None and (a["v"] == a["last"] or fine_h[goal] > 0):
            upsampled = max(float(fine_h[start])-float(fine_h[goal]), 0.) if fine_h[start] > 0 else 0.
        corridor = self.stash["corridor"]
        bounded = restricted.with_blocked(restricted.blocked | ~corridor)
        began = time.perf_counter()
        relaxed, _ = screen.field(bounded, goal, limits, weights, reverse=True, margins=(0., 0.))
        relaxed_s = time.perf_counter()-began
        r, c = start[0]-lf.origin[0], start[1]-lf.origin[1]
        state = float(lf.state[r, c, h_start]) if h_start is not None and 0 <= r < lf.state.shape[0] and 0 <= c < lf.state.shape[1] else at(lf.cell, start)
        slack = search_module.lattice_field(restricted, goal, limits, weights, corridor=corridor, goal_heading=self.stash["goal_heading"],
                                            start=start, start_heading=h_start, slack=self.slack)
        piece["h"] = {"lower_bound": lb, "today": max(lb, upsampled, at(today["today_own"], start)),
                      "piece_field": at(today["today_own"], start), "relaxed_no_margin": max(lb, at(relaxed, start)),
                      "field_cell": max(lb, at(lf.cell, start)), "field_state": max(lb, state),
                      "slack_cell": max(lb, at(slack.cell, start))}
        piece["field"] = {"field_s": lf.runtime_s, "popped": lf.popped, "status": lf.status, "states": int(lf.state.size),
                          "corridor_cells": int(corridor.sum()), "relaxed_s": relaxed_s,
                          "slack_s": slack.runtime_s, "slack_popped": slack.popped, "slack_status": slack.status, "slack_bound": slack.bound,
                          "field_ge_piece_field": bool(np.all(lf.cell[corridor] >= today["today_own"][corridor]-1e-9))}
        if piece["today"]["status"] == "time_limit":
            # Kept for the long run and E0c (the restricted grid and today's corridor ×1 exact-search arguments).
            piece["_long"] = (exact_args, lf.cell)


@numba.njit(cache=True)
def _dominated(group, steep, rec):
    """States (sorted by group, g, steep, -rec) dominated by an earlier one of their group: (any, by a steep state)."""
    n = len(group)
    any_, by_steep = 0, 0
    fs = np.empty(n, np.int64)
    fr = np.empty(n, np.int64)
    i = 0
    while i < n:
        m = 0
        free = False
        j = i
        while j < n and group[j] == group[i]:
            s, r = steep[j], rec[j]
            dom_free = free and s > 0
            dom_steep = False
            for k in range(m):
                if fs[k] <= s and fr[k] >= r:
                    dom_steep = True
                    break
            if dom_free or dom_steep:
                any_ += 1
                if dom_steep:
                    by_steep += 1
            elif s == 0:
                free = True
            else:
                fs[m], fr[m] = s, r
                m += 1
            j += 1
        i = j
    return any_, by_steep


def store_stats(store, n_heading, n_steep, n_rec):
    keys = store.keys[store.keys != -1]
    g = store.g[store.keys != -1]
    rec = keys % n_rec
    steep = (keys//n_rec) % n_steep
    group = keys//(n_rec*n_steep)
    order = np.lexsort((-rec, steep, g, group))
    group, steep, rec = group[order], steep[order], rec[order]
    any_, by_steep = _dominated(group, steep, rec)
    _, counts = np.unique(group, return_counts=True)
    return {"states": int(len(keys)), "groups": int(len(counts)), "per_group_mean": float(counts.mean()), "per_group_median": float(np.median(counts)),
            "per_group_p90": float(np.percentile(counts, 90)), "per_group_max": int(counts.max()), "steep_share": float((steep > 0).mean()),
            "dominated_share": any_/len(keys), "dominated_by_steep_share": by_steep/len(keys)}


class Stores:
    """search._Store that remembers the last instance created."""
    last = None

    def __enter__(self):
        real = self.real = search_module._Store
        outer = self

        class Remembered(real):
            def __init__(self, *a, **k):
                super().__init__(*a, **k)
                outer.last = self
        search_module._Store = Remembered
        return self

    def __exit__(self, *exc):
        search_module._Store = self.real


def long_and_dominance(piece, settings, seconds, memory_mb):
    exact, field_cell = piece.pop("_long", (None, None))
    if exact is None:
        return
    terrain, start, goal, limits, weights, kw = exact
    kw = kw | {"progress": quiet, "live": None, "cancelled": lambda: False, "time_up": None, "memory_limit_mb": memory_mb}
    # E0c: today's exact search again for its budget, then its store; without the dominance front (E2), which
    # would otherwise have pruned the dominated states before they are counted.
    with Stores() as stores:
        found = search_module.search(terrain, start, goal, limits, weights, **(kw | {"dominance": False}))
    dims = (16 if settings.construction else 1, int(math.floor(limits.max_steep_m))+2, int(math.floor(limits.recovery_m))+2)
    piece["dominance"] = store_stats(stores.last, *dims) | {"status": found.status, "expanded": found.expanded, "runtime_s": found.runtime_s,
                                                             "time_limit_s": kw["time_limit_s"]}
    stores.last = None
    # The long run: exact, field_cell with today's heuristic, up to `seconds`.
    h = kw.get("h_field")
    h = field_cell if h is None else np.maximum(h, field_cell)
    found = search_module.search(terrain, start, goal, limits, weights, **(kw | {"h_field": h, "time_limit_s": seconds, "incumbent": None}))
    piece["long"] = {"status": found.status, "expanded": found.expanded, "runtime_s": found.runtime_s, "found": found.metrics is not None,
                     "cost": found.metrics["objective_cost"] if found.metrics else None, "seconds": seconds}


def replay_case(captured, slack, memory_mb, long_seconds):
    route_settings = replace(captured["route_settings"], workers=1, cascade_resolution_m=0, memory_limit_mb=memory_mb)
    settings = replace(captured["settings"], workers=1, cascade_resolution_m=0, memory_limit_mb=memory_mb)
    search_module.set_threads(1)
    record, result = {}, {"warnings": []}
    began = REAL_MONOTONIC()
    with Recorder(slack) as rec:
        planner.refine_with_retries(captured["terrain"], captured["metadata"], captured["start"], captured["goal"], route_settings, captured["found"],
                                    captured["layers"], captured["native"], settings, record, result, lambda: False, quiet, quiet, quiet,
                                    lambda terrain, metadata: None, None, quiet, solve=captured["solve"], winning=True)
    wall = REAL_MONOTONIC()-began
    for piece in rec.pieces:
        long_and_dominance(piece, route_settings, long_seconds, memory_mb)
    return rec.pieces, wall, record


class Band(Exception):
    pass


def cascade_band(captured, memory_mb, seconds, cost):
    """cascade_route up to its first band search; then field_cell over the band (complete, up to `seconds`)."""
    settings = replace(captured["route_settings"], memory_limit_mb=memory_mb)
    real = planner.solve_route

    def stop(terrain, start, goal, settings_, deadline, *a, **kw):
        raise Band(terrain, start, goal, kw)
    planner.solve_route = stop
    began = time.perf_counter()
    try:
        planner.cascade_route(captured["terrain"], captured["metadata"], captured["start"], captured["goal"], settings, captured["found"],
                              captured["layers"], captured["solve"], lambda: False, quiet, quiet, lambda terrain, metadata: None)
        return {"error": "cascade_route made no band search"}
    except Band as band:
        terrain, start, goal, kw = band.args
    finally:
        planner.solve_route = real
    prepare_s = time.perf_counter()-began
    limits, weights = settings.constraints, settings.weights
    lf = search_module.lattice_field(terrain, goal, limits, weights, corridor=kw["corridor"], time_limit_s=seconds)
    lb = lower_bound(math.hypot((start[0]-goal[0])*terrain.dy, (start[1]-goal[1])*terrain.dx), float(terrain.elevation[goal]-terrain.elevation[start]),
                     weights.grade, weights.ascent, weights.descent, limits.max_grade_pct)
    out = {"resolution_m": terrain.dx, "band_cells": int(kw["corridor"].sum()), "band_km2": float(kw["corridor"].sum()*terrain.dx*terrain.dy/1e6),
           "prepare_s": prepare_s, "field_s": lf.runtime_s, "status": lf.status, "popped": lf.popped, "states": int(lf.state.size),
           "time_limit_s": settings.time_limit_s, "field_start": float(lf.cell[start]), "screen_start": float(kw["h_field"][start]),
           "lower_bound": lb, "weighted_cost": cost}
    del lf
    sl = search_module.lattice_field(terrain, goal, limits, weights, corridor=kw["corridor"], time_limit_s=seconds, start=start, slack=1.5)
    out.update(slack_s=sl.runtime_s, slack_status=sl.status, slack_start=float(sl.cell[start]), slack_popped=sl.popped)
    return out


def ratio(a, b):
    return None if a is None or b is None or not b else a/b


def summary(cases, cascade):
    refined = [p for c in cases.values() for p in c if p["today"]["status"] == "refined" and p.get("h")]
    limited = [p for c in cases.values() for p in c if p["today"]["status"] == "time_limit"]
    every = [p for c in cases.values() for p in c if p.get("field")]
    med = lambda xs: statistics.median(xs) if xs else None
    out = {"refined_pieces": len(refined), "time_limited_pieces": len(limited)}
    for key in ("today", "piece_field", "relaxed_no_margin", "field_cell", "field_state", "slack_cell"):
        out[f"median_{key}_over_cost_refined"] = med([ratio(p["h"][key], p["today"]["cost"]) for p in refined if p["h"].get(key) is not None])
    cost_of = lambda p: p["today"]["cost"] if p["today"]["status"] == "refined" else (p.get("long") or {}).get("cost")
    out["median_field_cell_over_cost_time_limited"] = med([ratio(p["h"]["field_cell"], cost_of(p)) for p in limited if p.get("h") and cost_of(p)])
    out["median_field_s_over_budget"] = med([p["field"]["field_s"]/p["budget_s"] for p in every if p["budget_s"]])
    out["median_slack_s_over_budget"] = med([p["field"]["slack_s"]/p["budget_s"] for p in every if p["budget_s"]])
    out["median_field_s"] = med([p["field"]["field_s"] for p in every])
    out["time_limited_found_by_replay"] = sum(1 for p in limited if p["replay"]["cost"] is not None)
    # An admissible heuristic leaves an exact search's cost unchanged: compared where both exact searches finished.
    both = [p for p in refined if p["today"]["exact_finished"] and p["replay"]["exact_finished"]]
    out["exact_both_finished"] = len(both)
    out["refined_cost_mismatches"] = [(p["attempt"], p["from_m"], p["today"]["cost"], p["replay"]["cost"]) for p in both
                                      if abs(p["replay"]["cost"]-p["today"]["cost"]) > 1e-6*max(1., p["today"]["cost"])]
    out["refined_exact_only_in_replay"] = [(p["attempt"], p["from_m"], p["today"]["cost"], p["replay"]["cost"]) for p in refined
                                           if p["replay"]["exact_finished"] and not p["today"]["exact_finished"]]
    out["refined_not_refined_by_replay"] = [(p["attempt"], p["from_m"], p["replay"]["status"]) for p in refined if p["replay"]["status"] != "refined"]
    out["median_dominated_share_time_limited"] = med([p["dominance"]["dominated_share"] for p in limited if p.get("dominance")])
    out["median_dominated_by_steep_share_time_limited"] = med([p["dominance"]["dominated_by_steep_share"] for p in limited if p.get("dominance")])
    out["field_ge_piece_field_everywhere"] = all(p["field"]["field_ge_piece_field"] for p in every)
    e1 = (out["median_field_cell_over_cost_refined"] or 0) >= .9 and (out["median_field_s_over_budget"] or math.inf) <= .1 and out["time_limited_found_by_replay"] >= 3
    e2 = (out["median_dominated_share_time_limited"] or 0) >= .3
    e3 = e1 and bool(cascade) and all(c.get("field_s", math.inf) <= .1*c.get("time_limit_s", 0) for c in cascade.values())
    out["go"] = {"E1": e1, "E2": e2, "E3": e3}
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", default=",".join(CASES))
    parser.add_argument("--captures", default=CAPTURES)
    parser.add_argument("--memory-limit", type=float, default=12000)
    parser.add_argument("--long-seconds", type=float, default=600)
    parser.add_argument("--slack", type=float, default=1.5)
    parser.add_argument("--cascade", default="15km-slocan-valley")
    parser.add_argument("--cascade-cost", type=float, default=121498)
    parser.add_argument("--cascade-seconds", type=float, default=1800)
    parser.add_argument("--output", default=".trail-planner/benchmarks")
    args = parser.parse_args(argv)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    path = out/f"heuristic-check-{time.strftime('%Y%m%d-%H%M%S')}.json"
    report = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "args": vars(args), "cases": {}, "cascade": {}}
    for name in [c for c in args.cases.split(",") if c]:
        captured = pickle.loads((Path(args.captures)/f"{name}.pkl").read_bytes())
        pieces, wall, record = replay_case(captured, args.slack, args.memory_limit, args.long_seconds)
        report["cases"][name] = pieces
        report.setdefault("replay_s", {})[name] = wall
        for p in pieces:
            h = p.get("h") or {}
            cost = p["today"]["cost"] if p["today"]["status"] == "refined" else (p.get("long") or {}).get("cost")
            print(f"{name} a{p['attempt']} {p['from_m']:.0f}-{p['to_m']:.0f} m: today {p['today']['status']} {p['today']['cost']} | "
                  f"replay {p['replay']['status']} {p['replay']['cost']} ({p['replay']['runtime_s']:.0f} s, {p['replay']['expanded']} exp) | "
                  f"budget {p['budget_s']:.0f} s, field {p.get('field', {}).get('field_s', 0):.1f} s / slack {p.get('field', {}).get('slack_s', 0):.1f} s | "
                  f"h/cost today {ratio(h.get('today'), cost)} field {ratio(h.get('field_cell'), cost)} state {ratio(h.get('field_state'), cost)} | "
                  f"long {(p.get('long') or {}).get('status')} {(p.get('long') or {}).get('cost')} | dominated {(p.get('dominance') or {}).get('dominated_share')}",
                  flush=True)
        path.write_text(json.dumps(report, indent=1, default=str))
    for name in [c for c in args.cascade.split(",") if c]:
        captured = pickle.loads((Path(args.captures)/f"{name}.pkl").read_bytes())
        search_module.set_threads(1)
        report["cascade"][name] = cascade_band(captured, args.memory_limit, args.cascade_seconds, args.cascade_cost)
        print(f"{name} cascade band: {report['cascade'][name]}", flush=True)
        path.write_text(json.dumps(report, indent=1, default=str))
    report["summary"] = summary(report["cases"], report["cascade"])
    path.write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report["summary"], indent=1, default=str))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
