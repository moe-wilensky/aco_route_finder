"""Merged re-search of rejected pieces (Part E, E8a): does a longer piece, between transitions further out, refine them?

Replays the best route's refinement (planner.refine_with_retries, as benchmarks/reroute_check.py replays it: from
captures made by refine_failures.capture with the cascade, checked against the saved --results run, at the saved
settings, workers included) and logs every planner._search_piece call with its stretch's context. Then, per attempt,
for every rejected piece (planner.rejects: KEPT_BREAKS, infeasible, corridor_exhausted) with at least one refined
neighbour in its stretch, it merges the piece with --neighbours (1, then 2) pieces on each side (only pieces of the
same stretch, ends at its existing cut vertices, at most --span-m beyond the rejected piece on either side) and runs
one planner._search_piece over the span, exactly as refinement runs a piece (fixed headings at both ends, the coarse
route's steep state at the span's start, goal_state, the E4b check, the corridor multipliers, piece_field), against
the attempt's final route: every other fine piece of the attempt is part of the barrier and of the composite it must
pass describe_route with. Its budget is the time the attempt's refinement had left when it ended (recorded as
budget_s). The spans run one at a time after the replay, on the run's threads.

Per span: the pieces it replaces (status), status, cost of the new composite against the attempt's route, whether the
composite passes describe_route (the search's acceptance), the fine check's violations before and after, the time used,
the attempt's refine_score before and after, and which attempt refine_with_retries would then report. Per case the E8b
numbers (plan, "E8 go / no-go"): spans that refine a rejected piece into an accepted composite with no stretch newly
rejected within budget_s. Cached data only (TRAIL_PLANNER_OFFLINE is set).

Usage (from the project root):
    .venv/bin/python benchmarks/merge_check.py [--cases 15km-slocan-valley,30km-north-west,hillside-polygon]
        [--results .trail-planner/benchmarks/e5-20261127/acceptance/rss] [--captures .trail-planner/benchmarks/e4-20261126/captures]
        [--memory-limit 12000] [--neighbours 1,2] [--span-m 1000] [--output DIR]
Writes <output>/merge-check-<time>.json (rewritten after every span) and prints one line per span.
"""
import argparse
import copy
from dataclasses import replace
import inspect
import json
import os
from pathlib import Path
import resource
import sys
import threading
import time
import numpy as np

os.environ.setdefault("TRAIL_PLANNER_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from aco_router import planner  # noqa: E402
from aco_router import search as search_module  # noqa: E402
from reroute_check import Replay, check_fine, load_capture, never, no_live, quiet, refine_score, rejected_of, strip  # noqa: E402

CASES = ("15km-slocan-valley", "30km-north-west", "hillside-polygon")
RESULTS = ".trail-planner/benchmarks/e5-20261127/acceptance/rss"
CAPTURES = ".trail-planner/benchmarks/e4-20261126/captures"
CONTEXT = ("points", "headings", "states", "line", "line_along", "along", "last", "fine_terrain", "meta_f", "offset", "settings", "limits",
           "weights", "compose", "segments", "metadata", "info", "fine_res", "fine_h")


class Calls:
    """Logs every planner._search_piece call: its attempt (the refine_route call running), stretch context and outcome."""

    def __init__(self, replay):
        self.replay, self.calls, self.lock = replay, [], threading.Lock()
        self.real = planner._search_piece
        self.signature = inspect.signature(self.real)

    def __enter__(self):
        planner._search_piece = self.search_piece
        return self

    def __exit__(self, *exc):
        planner._search_piece = self.real

    def search_piece(self, *args, **kwargs):
        a = self.signature.bind(*args, **kwargs).arguments
        attempt = len(self.replay.attempts)
        outcome = self.real(*args, **kwargs)
        with self.lock:
            self.calls.append({"attempt": attempt, "stretch": id(a["fine_terrain"]), "u": a["u"], "v": a["v"], "outcome": outcome,
                               "context": {k: a.get(k) for k in CONTEXT}})
        return outcome


def sorted_compose(compose):
    """refine_route's compose with the extra (entry, piece, exit) triples in route order (a merged span may lie before them)."""
    return lambda accepted, cursor, extra=(), tail=True: compose(accepted, cursor, sorted(extra, key=lambda t: t[0]), tail)


def stretches_of(calls, records):
    """Per stretch record with pieces: its context, cut vertices of each piece and the piece kept for each refined one."""
    out = []
    groups = {}
    for c in calls:
        groups.setdefault(c["stretch"], []).append(c)
    for rec in records:
        if not rec.get("pieces"):
            continue
        group = next((g for g in groups.values() if any(abs(float(c["context"]["along"][c["u"]])-rec["pieces"][0]["from_m"]) < 1e-6 for c in g)), None)
        if group is None:
            continue
        ctx = group[0]["context"]
        along = np.asarray(ctx["along"])
        index = lambda m: int(np.argmin(np.abs(along-m)))
        pieces = []
        for p in rec["pieces"]:
            u, v = index(p["from_m"]), index(p["to_m"])
            last = [c for c in group if c["u"] == u and c["v"] == v]
            piece = last[-1]["outcome"].get("piece") if last and p.get("status") == "refined" else None
            pieces.append({"record": p, "u": u, "v": v, "piece": piece})
        out.append({"record": rec, "context": ctx, "pieces": pieces})
    return out


def report_winner(attempts, scores):
    """refine_with_retries's choice: the coarse attempts' best by refine_score (the first on ties; an attempt with nothing
    rejected ends the retries), then the cascade attempt when its route validates uncrossed and scores no worse. scores:
    {attempt name: (score, usable)}; a cascade attempt with 0 unmeasured and 0 rejected is reported at once."""
    names = [a["attempt"] for a in attempts]
    if "cascade" in scores:
        s, ok = scores["cascade"]
        if ok and not s[0] and not s[1]:
            return "cascade"
    best = None
    for n in names:
        if n == "cascade":
            continue
        s, _ = scores[n]
        if best is None or s < scores[best][0]:
            best = n
        if not s[1]:
            break  # no rejected stretch: no re-solve, so no later attempt
    if "cascade" in scores and scores["cascade"][1] and (best is None or scores["cascade"][0] <= scores[best][0]):
        return "cascade"
    return best


def usable(route):
    return route["validated"] and not route["metrics"]["self_crossings"]


def spans(st, neighbours, span_m):
    """(lo, hi, rejected index) spans of piece indices per rejected piece with a refined neighbour, deduplicated."""
    ps = st["pieces"]
    along = np.asarray(st["context"]["along"])
    out, seen = [], set()
    for i, p in enumerate(ps):
        if not planner.rejects(p["record"]):
            continue
        near = [j for j in (i-1, i+1) if 0 <= j < len(ps)]
        if not any(ps[j]["record"].get("status") == "refined" for j in near):
            continue
        for k in neighbours:
            lo, hi = max(0, i-k), min(len(ps)-1, i+k)
            while lo < i and along[ps[i]["u"]]-along[ps[lo]["u"]] > span_m+1e-6:
                lo += 1
            while hi > i and along[ps[hi]["v"]]-along[ps[i]["v"]] > span_m+1e-6:
                hi -= 1
            if (lo, hi) == (i, i) or (lo, hi) in seen:
                continue
            seen.add((lo, hi))
            out.append((lo, hi, i, k))
    return out


def merged_records(records, st, lo, hi, outcome):
    """The attempt's stretch records with pieces lo..hi of st replaced by the merged piece's record."""
    out = copy.deepcopy(records)
    at = next(i for i, r in enumerate(records) if r is st["record"])
    rec = out[at]
    merged = {k: outcome.get(k) for k in ("from_m", "to_m", "status", "cost", "corridor_multiplier", "reach")} | {"merged": [lo, hi]}
    rec["pieces"] = rec["pieces"][:lo]+[merged]+rec["pieces"][hi+1:]
    failed = [p for p in rec["pieces"] if p.get("status") != "refined"]
    rec["status"] = "refined" if not failed else "partly refined"
    return out


def run_span(a, st, lo, hi, triples, budget_s, captured, route_settings):
    ctx, ps = st["context"], st["pieces"]
    u, v = ps[lo]["u"], ps[hi]["v"]
    others = [t for t in triples if not (t[0] >= u and t[2] <= v)]
    began = time.monotonic()
    outcome = planner._search_piece(u, v, ctx["points"], ctx["headings"], ctx["states"], ctx["line"], ctx["line_along"], ctx["along"], ctx["last"],
                                    ctx["fine_terrain"], ctx["meta_f"], ctx["offset"], ctx["settings"], ctx["limits"], ctx["weights"], [], others, 0,
                                    sorted_compose(ctx["compose"]), ctx["segments"], ctx["metadata"], budget_s, never, quiet, no_live, ctx["info"],
                                    ctx["fine_res"], ctx["fine_h"], None)
    used = time.monotonic()-began
    row = {"replaces": [{k: p["record"].get(k) for k in ("from_m", "to_m", "status", "search_status", "corridor_multiplier")} for p in ps[lo:hi+1]],
           "from_m": float(ctx["along"][u]), "to_m": float(ctx["along"][v]), "length_m": float(ctx["along"][v]-ctx["along"][u]),
           "budget_s": budget_s, "used_s": used, "status": outcome["status"], "reason": outcome.get("reason"),
           "corridor_multiplier": outcome.get("corridor_multiplier"), "weighted": outcome.get("weighted", False), "reach": outcome.get("reach"),
           "reach_s": outcome.get("reach_s"), "field_s": outcome.get("field_s"), "expanded": outcome.get("expanded"),
           "search_s": outcome.get("runtime_s"), "coarse_line_on_fine_data": outcome.get("coarse_line_on_fine_data"),
           "accepted": outcome["status"] == "refined", "within_budget": used <= budget_s+1.}
    if outcome.get("piece") is None:
        return row, None
    new_triples = sorted(others+[(u, outcome["piece"], v)], key=lambda t: t[0])
    route = planner.describe_route(ctx["compose"]([], 0, new_triples), route_settings, captured["metadata"])
    row["passes_describe_route"] = usable(route)
    row["cost"] = route["cost"]
    return row, (route, merged_records(a["records"], st, lo, hi, outcome))


def check_attempt(a, calls, captured, route_settings, args, emit):
    """Every span of one attempt; returns the attempt's record."""
    mine = [c for c in calls if c["attempt"] == a["index"]]
    sts = stretches_of(mine, a["records"])
    triples = sorted([(p["u"], p["piece"], p["v"]) for st in sts for p in st["pieces"] if p["piece"] is not None], key=lambda t: t[0])
    budget_s = max(0., a["deadline"]-a["ended"])
    out = {"attempt": a["attempt"], "budget_s": budget_s, "spans": []}
    if not mine:
        out["skipped"] = "no fine piece searched"
        return out
    compose = mine[0]["context"]["compose"]
    before = planner.describe_route(compose([], 0, triples), route_settings, captured["metadata"])
    fc = check_fine(before, captured, route_settings)
    out["route"] = {"cost": before["cost"], "attempt_cost": a["route"]["cost"], "same_as_attempt": abs(before["cost"]-a["route"]["cost"]) <= 1e-6*max(1., before["cost"]),
                    "validated": before["validated"], "fine_check": {"passed": fc.get("passed"), "violations": len(fc.get("violations") or [])} if fc else None,
                    "score": list(refine_score(a["records"], a["route"]))}
    out["rejected_pieces"] = [{k: p["record"].get(k) for k in ("from_m", "to_m", "status", "search_status", "corridor_multiplier", "reach")}
                              | {"refined_neighbour": any(0 <= j < len(st["pieces"]) and st["pieces"][j]["record"].get("status") == "refined" for j in (i-1, i+1))}
                              for st in sts for i, p in enumerate(st["pieces"]) if planner.rejects(p["record"])]
    for st in sts:
        for lo, hi, i, k in spans(st, args.neighbours, args.span_m):
            row, new = run_span(a, st, lo, hi, triples, budget_s, captured, route_settings)
            row |= {"rejected": [st["pieces"][i]["record"]["from_m"], st["pieces"][i]["record"]["to_m"]], "neighbours": k,
                    "pieces_replaced": hi-lo+1}
            if new is not None:
                route, records = new
                fc_new = check_fine(route, captured, route_settings)
                score = refine_score(records, route)
                old_rejected = {(r["from_m"], r["to_m"]) for r in rejected_of(a["records"])}
                row.update(fine_check_after={"passed": fc_new.get("passed"), "violations": len(fc_new.get("violations") or [])} if fc_new else None,
                           score_after=list(score), score_improves=score < tuple(out["route"]["score"]),
                           newly_rejected=[(r["from_m"], r["to_m"]) for r in rejected_of(records) if (r["from_m"], r["to_m"]) not in old_rejected],
                           stretch_rejected_after=any(r for r in rejected_of(records) if r["from_m"] == st["record"]["from_m"]))
                row["_route"] = route
                row["_records"] = records
            out["spans"].append(row)
            emit(a, row)
    return out


def winners(attempts, checked):
    """Which attempt is reported today and with each accepted span (alone) applied to its attempt."""
    scores = {a["attempt"]: (tuple(refine_score(a["records"], a["route"])), usable(a["route"])) for a in attempts}
    today = report_winner(attempts, scores)
    out = {"today": today, "today_score": list(scores[today][0]) if today else None, "with_span": []}
    for c in checked:
        for row in c["spans"]:
            if "_route" not in row or not row.get("passes_describe_route"):
                continue
            s = dict(scores)
            s[c["attempt"]] = (tuple(row["score_after"]), usable(row["_route"]))
            w = report_winner(attempts, s)
            row["reported_then"] = w
            out["with_span"].append({"attempt": c["attempt"], "span": [row["from_m"], row["to_m"]], "neighbours": row["neighbours"], "winner": w,
                                     "score": list(s[w][0]) if w else None})
    return out


def go(checked):
    """E8b: at least one span refines a rejected piece into an accepted composite (passes describe_route, no stretch newly
    rejected) within the time the refinement had left."""
    hits = [{"attempt": c["attempt"], "span": [r["from_m"], r["to_m"]], "neighbours": r["neighbours"], "used_s": r["used_s"], "budget_s": r["budget_s"],
             "score_improves": r.get("score_improves"), "cost": r.get("cost"), "attempt_cost": c["route"]["cost"]}
            for c in checked for r in c["spans"]
            if r["accepted"] and r.get("passes_describe_route") and not r.get("newly_rejected") and r["within_budget"]]
    return {"spans_refined": hits, "go": bool(hits)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", default=",".join(CASES))
    parser.add_argument("--results", default=RESULTS)
    parser.add_argument("--captures", default=CAPTURES)
    parser.add_argument("--memory-limit", type=float, default=12000)
    parser.add_argument("--neighbours", default="1,2")
    parser.add_argument("--span-m", type=float, default=1000)
    parser.add_argument("--output", default=".trail-planner/benchmarks")
    args = parser.parse_args(argv)
    args.neighbours = [int(k) for k in args.neighbours.split(",") if k]
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir/f"merge-check-{time.strftime('%Y%m%d-%H%M%S')}.json"
    report = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "args": vars(args), "cases": {}}
    save = lambda: path.write_text(json.dumps(strip(report), indent=1, default=str))
    for name in [c for c in args.cases.split(",") if c]:
        captured, saved, check = load_capture(name, args.results, args.captures, args.memory_limit)
        case = report["cases"][name] = {"capture": check}
        print(f"{name}: capture {check}", flush=True)
        if not (check["coarse_matches_saved"] and check["cascade_matches_saved"]):
            case["skipped"] = "the capture does not match the saved run"
            save()
            continue
        route_settings = replace(captured["route_settings"], memory_limit_mb=args.memory_limit)
        settings = replace(captured["settings"], memory_limit_mb=args.memory_limit)
        search_module.set_threads(route_settings.worker_count())
        began = time.monotonic()
        record, result = {}, {"warnings": []}
        rec = Replay(captured.get("cascade") or ({"status": "skipped", "reason": "not captured"}, None))
        with rec, Calls(rec) as log:
            pieces = planner.refine_with_retries(captured["terrain"], captured["metadata"], captured["start"], captured["goal"], route_settings,
                                                 captured["found"], captured["layers"], captured["native"], settings, record, result, never,
                                                 quiet, quiet, quiet, no_live, None, quiet, solve=captured["solve"], winning=True)[0]
        reported = planner.describe_route(pieces, route_settings, captured["metadata"])
        for i, a in enumerate(rec.attempts):
            a["index"] = i
            a["route"] = planner.describe_route(a["pieces"], route_settings, captured["metadata"])
        saved_attempts = [{k: a.get(k) for k in ("attempt", "rejected", "unmeasured", "cost", "validated")} for a in saved["search"].get("refinement") or []]
        case["replay"] = {"wall_s": time.monotonic()-began, "reported_cost": reported["cost"], "cascade_used": (record.get("cascade") or {}).get("used"),
                          "attempts": [{"attempt": a["attempt"], "refine_s": a["ended"]-a["began"], "left_after_s": a["deadline"]-a["ended"],
                                        "score": list(refine_score(a["records"], a["route"]))} for a in rec.attempts],
                          "saved_attempts": saved_attempts, "calls": len(log.calls)}
        print(f"{name}: replay {case['replay']['wall_s']:.0f} s, attempts {[(x['attempt'], x['score'][:2], round(x['score'][3], 2), round(x['left_after_s'])) for x in case['replay']['attempts']]} "
              f"(saved {[(x['attempt'], x['unmeasured'], x['rejected'], round(x['cost'], 2)) for x in saved_attempts]})", flush=True)
        save()
        def emit(a, row):
            print(f"   {name} {a['attempt']}: span {row['from_m']:.0f}-{row['to_m']:.0f} m (x{row['neighbours']}, {row['pieces_replaced']} pieces, rejected "
                  f"{row['rejected'][0]:.0f}-{row['rejected'][1]:.0f}): {row['status']} in {row['used_s']:.0f}/{row['budget_s']:.0f} s, "
                  f"describe_route {row.get('passes_describe_route')}, cost {row.get('cost')}, score {row.get('score_after')}, "
                  f"fine check {row.get('fine_check_after')}", flush=True)
            save()
        case["attempts"] = []
        for a in rec.attempts:
            case["attempts"].append(check_attempt(a, log.calls, captured, route_settings, args, emit))
            save()
        case["winners"] = winners(rec.attempts, case["attempts"])
        case["go"] = go(case["attempts"])
        case["wall_s"] = time.monotonic()-began
        case["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
        print(f"{name}: winners {json.dumps(case['winners'], default=str)}; go {json.dumps(case['go'], default=str)}", flush=True)
        save()
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
