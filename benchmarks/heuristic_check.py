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
import copy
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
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


# --- E4a: the pieces that still time out (after E2) -------------------------------------------------

E4_RESULTS = ".trail-planner/benchmarks/acceptance-e-20261126/rss"
E4_CAPTURES = ".trail-planner/benchmarks/e4-20261126/captures"


def e4_capture(name, results, captures, memory_mb):
    """The case's capture (refine_failures.capture with the cascade): the coarse phase and the cascade run once, as in
    the saved run (its settings, workers included); both are checked against the saved result."""
    from refine_failures import capture
    from blockage_check import saved_settings
    saved = json.loads((Path(results)/f"{name}-auto-result.json").read_text())
    path = Path(captures)/f"{name}.pkl"
    path.parent.mkdir(parents=True, exist_ok=True)
    capture_s = None
    if not path.exists():
        settings = replace(saved_settings(saved["settings"]), memory_limit_mb=memory_mb)
        capture_s = capture(settings, path, cascade=True)
    captured = pickle.loads(path.read_bytes())
    best = saved["routes"][0]
    corridor = next((c["cost"] for c in saved["screen"]["corridor_results"] if c["corridor_id"] == best["corridor_id"]), None)
    proof = (saved["screen"].get("proof") or {}).get("cost")
    cost = captured["found"].metrics["objective_cost"]
    record, mid = captured.get("cascade") or ({}, None)
    want = saved["search"].get("cascade") or {}
    check = {"capture_s": capture_s, "cascade_s": captured.get("cascade_s"), "coarse_cost": cost, "saved_corridor_cost": corridor, "saved_proof": proof,
             "coarse_matches_saved": any(c is not None and abs(c-cost) <= 1e-6*cost for c in (corridor, proof)),
             "cascade": {k: record.get(k) for k in ("status", "cost", "weighted", "coarse_line", "resolution_m", "band_km2", "runtime_s")},
             "saved_cascade": {k: want.get(k) for k in ("status", "cost", "weighted", "coarse_line", "used")},
             "cascade_matches_saved": record.get("status") == want.get("status") and (
                 record.get("cost") == want.get("cost") or (record.get("cost") and want.get("cost") and abs(record["cost"]-want["cost"]) <= 1e-6*want["cost"])),
             "cascade_route": mid is not None}
    return captured, saved, check


def saved_piece_outcomes(saved):
    """(attempt, from_m) -> the saved run's piece record (every refinement attempt of the best route)."""
    out = {}
    for attempt in (saved.get("search") or {}).get("refinement") or []:
        for stretch in attempt["stretches"]:
            for p in stretch.get("pieces") or []:
                out[(str(attempt["attempt"]), round(p["from_m"], 1))] = p
    return out


class E4Recorder:
    """Wraps planner.search, _search_piece, piece_field, refine_route and cascade_route (which returns the captured
    cascade) for the E4a replay. Each piece runs as refine_route runs it ("today"); then, on the hidden clock, the
    reachability flood in each corridor (search.reachable) and the piece again with the bounded lattice field
    ("bounded": max of today's field and lattice_field bounded at `slack` × its start value, built in the piece's
    time as E4c would)."""

    def __init__(self, slack, cascade, reach_seconds=math.inf):
        self.slack, self.cascade, self.reach_seconds = slack, cascade, reach_seconds
        self.real = {name: getattr(planner, name) for name in ("search", "_search_piece", "piece_field", "refine_route", "cascade_route")}
        self.signature = inspect.signature(self.real["_search_piece"])
        self.pieces, self.log, self.mode, self.stash, self.attempt, self.count = [], None, "today", {}, None, -1
        self.lattice_routes = []

    def __enter__(self):
        planner.search, planner._search_piece, planner.piece_field = self.search, self.search_piece, self.piece_field
        planner.refine_route, planner.cascade_route = self.refine_route, self.cascade_route
        return self

    def __exit__(self, *exc):
        for name, real in self.real.items():
            setattr(planner, name, real)

    def cascade_route(self, *args, **kwargs):
        record, mid = self.cascade
        return copy.deepcopy(record), mid

    def refine_route(self, coarse, *args, **kwargs):
        if coarse.get("refined"):
            self.attempt = "cascade"
        else:
            self.count += 1
            self.attempt = str(self.count)
        return self.real["refine_route"](coarse, *args, **kwargs)

    def search(self, terrain, start, goal, limits, weights, **kw):
        found = self.real["search"](terrain, start, goal, limits, weights, **kw)
        if self.log is not None:
            weight = kw.get("heuristic_weight", 1.)
            inc = kw.get("incumbent")
            # A route the lattice found (not the coarse line re-measured on the fine data, which is no lattice route).
            lattice = found.metrics is not None and (found.segments is not inc or any(r is inc for r in self.lattice_routes))
            if lattice:
                self.lattice_routes.append(found.segments)
            tables = found.edge_tables or {}
            # The corridor the caller (_search_piece) searches: with REFINE_REACH_CHECK a ruled-out corridor runs no search.
            multiplier = sys._getframe(1).f_locals.get("multiplier", 1)
            rec = {"kind": "seed" if weight > 1 else "exact", "multiplier_index": planner.REFINE_CORRIDOR_MULTIPLIERS.index(multiplier),
                   "status": found.status, "expanded": found.expanded, "pruned": found.pruned, "runtime_s": found.runtime_s,
                   "build_s": tables.get("build_s", 0.), "tables": bool(tables.get("used")), "tiles_built": tables.get("tiles_built", 0),
                   "time_limit_s": kw.get("time_limit_s"), "found": found.metrics is not None, "lattice": lattice, "incumbent": inc is not None,
                   "cost": found.metrics["objective_cost"] if found.metrics else None, "peak_memory_mb": found.peak_memory_mb,
                   "corridor_cells": int(kw["corridor"].sum()) if kw.get("corridor") is not None else None}
            self.log.append(rec)
            if self.mode == "today" and rec["kind"] == "exact" and "_exact_args" not in self.current:
                self.current["_exact_args"] = (terrain, start, goal, limits, weights, dict(kw))
        return found

    def piece_field(self, terrain, stretch, goal, width, limits, weights):
        own = self.real["piece_field"](terrain, stretch, goal, width, limits, weights)
        if self.mode == "today":
            self.stash.update(restricted=terrain, stretch=stretch, width=width)
            return own
        corridor = planner.corridor_mask(stretch.tolist(), terrain.elevation.shape, terrain.dx, terrain.dy, width)
        lf = search_module.lattice_field(terrain, goal, limits, weights, corridor=corridor, goal_heading=self.stash["goal_heading"],
                                         start=self.stash["start"], start_heading=self.stash["start_heading"], slack=self.slack)
        self.stash["field"] = lf
        return np.maximum(own, lf.cell)

    def search_piece(self, *args, **kwargs):
        a = self.signature.bind(*args, **kwargs).arguments
        u, v, along, last = a["u"], a["v"], a["along"], a["last"]
        fine, offset, settings = a["fine_terrain"], a["offset"], a["settings"]
        start, goal = fine.cell(a["points"][u]+offset), fine.cell(a["points"][v]+offset)
        h_start = None if u == 0 else search_module.heading_index(a["headings"][u], fine.dx, fine.dy, settings.construction)
        h_goal = None if v == last else search_module.heading_index(a["headings"][v], fine.dx, fine.dy, settings.construction)
        piece = {"attempt": self.attempt, "from_m": float(along[u]), "to_m": float(along[v]), "length_m": float(along[v]-along[u]),
                 "fine_m": a["fine_res"], "budget_s": float(a["budget"]), "start_heading": h_start, "goal_heading": h_goal,
                 "today": {"searches": []}, "bounded": {"searches": []}}
        self.current, self.stash = piece, {"goal_heading": h_goal, "start": start, "start_heading": h_start}
        self.mode, self.log = "today", piece["today"]["searches"]
        outcome = self.real["_search_piece"](*args, **kwargs)
        piece["today"].update({k: outcome.get(k) for k in ("status", "field_s", "reason", "coarse_line_on_fine_data", "weighted", "corridor_multiplier")})
        today = dict(self.stash)
        self.log = None

        def measure():
            restricted = today.get("restricted")
            if restricted is None:
                return  # returned before searching (a transition cell without fine data)
            # The reachability flood in each corridor the piece may search (today's first, then the wider ones).
            piece["reach"] = []
            for multiplier in planner.REFINE_CORRIDOR_MULTIPLIERS:
                corridor = planner.corridor_mask(today["stretch"].tolist(), restricted.elevation.shape, restricted.dx, restricted.dy,
                                                 settings.corridor_width_m*multiplier)
                r = search_module.reachable(restricted, start, goal, a["limits"], a["weights"], construction=settings.construction,
                                            corridor=corridor, start_heading=h_start, goal_heading=h_goal, time_limit_s=self.reach_seconds)
                piece["reach"].append({"multiplier": multiplier, "reachable": r.reachable, "status": r.status, "popped": r.popped,
                                       "reach_s": r.runtime_s, "corridor_cells": int(corridor.sum())})
            # Today's budget again with the bounded lattice field (its time counted in the piece's budget).
            self.mode, self.log = "bounded", piece["bounded"]["searches"]
            replayed = self.real["_search_piece"](*args, **kwargs)
            piece["bounded"].update({k: replayed.get(k) for k in ("status", "field_s", "reason", "weighted", "corridor_multiplier")})
            lf = self.stash.get("field")
            if lf is not None:
                # The start state's value (its fixed heading, else the cheapest), as the flood starts there.
                r, c = start[0]-lf.origin[0], start[1]-lf.origin[1]
                inside = 0 <= r < lf.state.shape[0] and 0 <= c < lf.state.shape[1]
                value = float(lf.cell[start]) if h_start is None else float(lf.state[r, c, h_start]) if inside else math.inf
                piece["bounded"]["lattice_field"] = {"status": lf.status, "runtime_s": lf.runtime_s, "popped": lf.popped, "bound": lf.bound,
                                                     "start_value": value, "inf_at_start": not math.isfinite(value)}
            piece["_long"] = (today["stretch"], settings.corridor_width_m)
        hidden(measure)
        self.mode, self.log = "today", None
        for side in ("today", "bounded"):
            searches = piece[side]["searches"]
            piece[side]["exact_finished"] = any(s["kind"] == "exact" and s["status"] == "valid" for s in searches)
            piece[side]["cost"] = min((s["cost"] for s in searches if s["found"]), default=None)
            for key in ("expanded", "pruned", "runtime_s", "build_s"):
                piece[side][key] = sum(s[key] for s in searches)
        t = piece["today"]
        t["build_share"] = t["build_s"]/t["runtime_s"] if t["runtime_s"] else None
        self.pieces.append(piece)
        return outcome


def e4_long(piece, seconds, memory_mb):
    """Today's exact search (its heuristic and incumbent) for up to `seconds`, widening the corridor as _search_piece
    does when one is exhausted; when it found its first route (candidate) and whether that is a lattice route."""
    exact = piece.pop("_exact_args", None)
    stretch, width = piece.pop("_long", (None, None))
    t = piece["today"]
    if t["status"] == "refined" and t["exact_finished"] and not t.get("weighted"):
        piece["long"] = {"skipped": "today's exact search finished"}
        return
    if exact is None or stretch is None:
        piece["long"] = {"skipped": "today ran no exact search"}
        return
    terrain, start, goal, limits, weights, kw = exact
    inc = kw.get("incumbent")
    base = kw | {"progress": quiet, "live": None, "cancelled": lambda: False, "time_up": None, "memory_limit_mb": memory_mb}
    used, runs = 0., []
    for multiplier in planner.REFINE_CORRIDOR_MULTIPLIERS:
        corridor = planner.corridor_mask(stretch.tolist(), terrain.elevation.shape, terrain.dx, terrain.dy, width*multiplier)
        began, first = REAL_MONOTONIC(), []
        found = search_module.search(terrain, start, goal, limits, weights,
                                     **(base | {"corridor": corridor, "time_limit_s": max(0., seconds-used),
                                                "candidate": lambda s, m: first.append(REAL_MONOTONIC()-began)}))
        runs.append({"multiplier": multiplier, "status": found.status, "expanded": found.expanded, "pruned": found.pruned, "runtime_s": found.runtime_s,
                     "build_s": (found.edge_tables or {}).get("build_s", 0.), "found": found.metrics is not None,
                     "lattice": found.metrics is not None and found.segments is not inc,
                     "cost": found.metrics["objective_cost"] if found.metrics else None,
                     "first_found_s": used+first[0] if first else None, "peak_memory_mb": found.peak_memory_mb})
        used += found.runtime_s
        if found.status not in ("corridor_exhausted", "infeasible") or used >= seconds:
            break
    last = runs[-1]
    piece["long"] = {"seconds": seconds, "status": last["status"], "found": last["found"], "cost": last["cost"], "runtime_s": used,
                     "first_found_s": next((r["first_found_s"] for r in runs if r["first_found_s"] is not None), None),
                     "lattice_route": any(r["lattice"] for r in runs), "incumbent": inc is not None,
                     "incumbent_cost": validate_cost(terrain, inc, start, goal, limits, weights, kw.get("start_state", (0, 0))) if inc is not None else None,
                     "runs": runs}


def validate_cost(terrain, segments, start, goal, limits, weights, start_state):
    from aco_router.terrain import validate_route
    return validate_route(terrain, segments, start, goal, limits, weights, start_state)["objective_cost"]


def e4_replay(captured, slack, memory_mb, long_seconds):
    route_settings = replace(captured["route_settings"], workers=1, memory_limit_mb=memory_mb)
    settings = replace(captured["settings"], workers=1, memory_limit_mb=memory_mb)
    search_module.set_threads(1)
    record, result = {}, {"warnings": []}
    began = REAL_MONOTONIC()
    with E4Recorder(slack, captured.get("cascade") or ({"status": "skipped", "reason": "not captured"}, None), long_seconds) as rec:
        planner.refine_with_retries(captured["terrain"], captured["metadata"], captured["start"], captured["goal"], route_settings, captured["found"],
                                    captured["layers"], captured["native"], settings, record, result, lambda: False, quiet, quiet, quiet,
                                    lambda terrain, metadata: None, None, quiet, solve=captured["solve"], winning=True)
    wall = REAL_MONOTONIC()-began
    for piece in rec.pieces:
        e4_long(piece, long_seconds, memory_mb)
    attempts = [{k: a.get(k) for k in ("attempt", "rejected", "unmeasured", "cost", "validated", "runtime_s")} for a in record.get("refinement") or []]
    return rec.pieces, wall, attempts, {k: (record.get("cascade") or {}).get(k) for k in ("status", "used", "reason")}


def e4_summary(cases):
    """The E4 go/no-go numbers (plan, "E4 go / no-go") over every replayed piece of every case."""
    pieces = [p | {"case": name} for name, c in cases.items() for p in c["pieces"]]
    med = lambda xs: statistics.median(xs) if xs else None
    key = lambda p: (p["case"], p["attempt"], round(p["from_m"]), round(p["to_m"]))
    limited = [p for p in pieces if p["today"]["status"] == "time_limit"]
    searched = [p for p in pieces if p.get("reach")]
    # E4b: the check runs before every attempt: today's corridor, and the wider one when that is unreachable.
    def check_s(p):
        total = 0.
        for r in p["reach"]:
            total += r["reach_s"]
            if r["reachable"] is not False:
                break
        return total
    rel = lambda a, b: abs(a-b) > 1e-6*max(1., abs(b))
    mismatch = []
    for p in pieces:
        for i, r in enumerate(p.get("reach") or []):
            if r["reachable"] is False:
                solved = [s for side in ("today", "bounded") for s in p[side]["searches"] if s["multiplier_index"] == i and s["lattice"]]
                long_runs = [x for x in (p.get("long") or {}).get("runs", []) if x["multiplier"] == r["multiplier"] and x["lattice"]]
                if solved or long_runs:
                    mismatch.append(key(p)+(r["multiplier"],))
    field_vs_reach = [key(p)+(p["bounded"]["lattice_field"]["inf_at_start"], p["reach"][-1]["reachable"]) for p in searched
                      if p["bounded"].get("lattice_field") and p["bounded"]["lattice_field"]["status"] in ("complete", "bounded")
                      and p["bounded"]["lattice_field"]["inf_at_start"] != (p["reach"][-1]["reachable"] is False)]
    unreachable_limited = [key(p) for p in limited if p.get("reach") and p["reach"][0]["reachable"] is False]
    e4b_cost = med([check_s(p)/p["budget_s"] for p in searched if p["budget_s"]])
    # The rule's median is over all pieces; _search_piece runs the check only without an incumbent.
    e4b_cost_checked = med([check_s(p)/p["budget_s"] for p in searched if p["budget_s"] and p["today"].get("coarse_line_on_fine_data") != "valid"])
    stuck = [p for p in limited if p["today"]["cost"] is None]
    solved_bounded = [key(p) for p in stuck if p["bounded"]["status"] == "refined"]
    refined = [p for p in pieces if p["today"]["status"] == "refined"]
    lost = [key(p)+(p["bounded"]["status"],) for p in refined if p["bounded"]["status"] == "time_limit"]
    costlier = [key(p)+(p["today"]["cost"], p["bounded"]["cost"]) for p in refined if p["bounded"]["status"] == "refined"
                and p["bounded"]["cost"] is not None and p["bounded"]["cost"] > p["today"]["cost"]*(1+1e-6)]
    exact_both = [p for p in pieces if p["today"]["exact_finished"] and p["bounded"]["exact_finished"]]
    exact_mismatch = [key(p)+(p["today"]["cost"], p["bounded"]["cost"]) for p in exact_both if rel(p["bounded"]["cost"], p["today"]["cost"])]
    budget = [key(p)+(p["budget_s"], p["long"].get("first_found_s"), p["long"].get("runtime_s"), p["long"].get("cost"))
              for p in pieces if p["today"]["cost"] is None and (p.get("long") or {}).get("found") and p["long"].get("lattice_route")]
    build = sum(p["today"]["build_s"] for p in pieces)
    run = sum(p["today"]["runtime_s"] for p in pieces)
    long_build = sum(x["build_s"] for p in pieces for x in (p.get("long") or {}).get("runs", []))
    long_run = sum(x["runtime_s"] for p in pieces for x in (p.get("long") or {}).get("runs", []))
    out = {"pieces": len(pieces), "searched": len(searched), "time_limited": [key(p) for p in limited],
           "time_limited_at_acceptance": [key(p) for p in pieces if (p.get("saved") or {}).get("status_or_search") == "time_limit"],
           "unreachable_time_limited": unreachable_limited, "median_check_over_budget": e4b_cost, "median_check_over_budget_without_incumbent": e4b_cost_checked,
           "median_check_s": med([check_s(p) for p in searched]), "max_check_s": max((check_s(p) for p in searched), default=None),
           "reach_contradictions": mismatch, "field_inf_vs_reach_disagree": field_vs_reach,
           "stuck": [key(p) for p in stuck], "solved_by_bounded": solved_bounded, "refined_lost_by_bounded": lost,
           "refined_costlier_by_bounded": costlier, "exact_both_finished": len(exact_both), "exact_mismatches": exact_mismatch,
           "median_bounded_field_s_over_budget": med([p["bounded"]["field_s"]/p["budget_s"] for p in searched if p["budget_s"] and p["bounded"].get("field_s") is not None]),
           "budget_report": budget, "edge_table_build_s": build, "search_s": run, "build_share": build/run if run else None,
           "long_build_share": long_build/long_run if long_run else None}
    out["go"] = {"E4b": bool(unreachable_limited) and e4b_cost is not None and e4b_cost <= .05,
                 "E4c": bool(stuck) and len(solved_bounded) >= len(stuck)/3 and not lost and not costlier and not exact_mismatch}
    return out


def e4_main(args):
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if args.e4_summary:
        cases = {}
        for f in args.e4_summary.split(","):
            cases.update(json.loads(Path(f).read_text())["cases"])
        summary = e4_summary(cases)
        path = out/f"e4-summary-{time.strftime('%Y%m%d-%H%M%S')}.json"
        path.write_text(json.dumps({"sources": args.e4_summary.split(","), "summary": summary}, indent=1, default=str))
        print(json.dumps(summary, indent=1, default=str))
        print(f"wrote {path}")
        return
    import resource
    report = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "args": vars(args), "cases": {}}
    path = out/f"heuristic-check-e4-{time.strftime('%Y%m%d-%H%M%S')}.json"
    for name in [c for c in args.cases.split(",") if c]:
        captured, saved, check = e4_capture(name, args.results, args.captures, args.memory_limit)
        print(f"{name}: capture {check}", flush=True)
        pieces, wall, attempts, cascade = e4_replay(captured, args.slack, args.memory_limit, args.long_seconds)
        old = saved_piece_outcomes(saved)
        for p in pieces:
            was = old.get((p["attempt"], round(p["from_m"], 1)))
            p["saved"] = None if was is None else {"status": was.get("status"), "search_status": was.get("search_status"), "runtime_s": was.get("runtime_s"),
                                                    "status_or_search": was.get("search_status") or was.get("status"), "cost": was.get("cost")}
            r = p.get("reach") or []
            print(f"{name} {p['attempt']} {p['from_m']:.0f}-{p['to_m']:.0f} m @{p['fine_m']:g}: budget {p['budget_s']:.0f} s | today {p['today']['status']} "
                  f"{p['today']['cost']} ({p['today']['runtime_s']:.0f} s, {p['today']['expanded']} exp, build {p['today']['build_share']}) | "
                  f"saved {(p['saved'] or {}).get('status_or_search')} | reach {[(x['reachable'], round(x['reach_s'], 1)) for x in r]} | "
                  f"bounded {p['bounded'].get('status')} {p['bounded'].get('cost')} field {p['bounded'].get('field_s')} | "
                  f"long {(p.get('long') or {}).get('status') or (p.get('long') or {}).get('skipped')} {(p.get('long') or {}).get('cost')} "
                  f"first {(p.get('long') or {}).get('first_found_s')}", flush=True)
        report["cases"][name] = {"capture": check, "replay_s": wall, "attempts": attempts, "cascade": cascade, "pieces": pieces,
                                 "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}
        path.write_text(json.dumps(report, indent=1, default=str))
    report["summary"] = e4_summary(report["cases"])
    path.write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report["summary"], indent=1, default=str))
    print(f"wrote {path}")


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
    parser.add_argument("--e4", action="store_true", help="E4a instead: captures from --results, replay with reach, bounded field and long runs")
    parser.add_argument("--results", default=E4_RESULTS, help="E4a: directory of saved <case>-auto-result.json files to capture from")
    parser.add_argument("--e4-summary", default="", help="E4a: comma-separated heuristic-check-e4-*.json files to summarise together")
    args = parser.parse_args(argv)
    if args.e4:
        if args.captures == CAPTURES:
            args.captures = E4_CAPTURES
        return e4_main(args)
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
