"""Deferred edge-table builds (Part E, E7): how many expansions should a search measure directly first?

Replays the best route's refinement (planner.refine_with_retries, cascade attempt included: the captured cascade is
returned, never re-run) from captures (refine_failures.capture with the cascade; each case's capture is looked up in
every --captures directory in turn and, when missing, made in the first from the saved --results run's settings, then
checked against that run's coarse and cascade costs) at the saved settings (workers included) with
search.EDGE_TABLE_AFTER set to each --thresholds value, and records per replay:
- the refinement phase time (the replay's wall time) and the attempts (rejected, unmeasured, cost, validated);
- every piece search (planner.search called from planner._search_piece): attempt, span, kind (seed when weighted),
  corridor multiplier, status, expanded, cost, runtime_s, whether tables were used, build_s and the threshold;
- the total piece-search time and build time.
One replay per process (--thresholds with a single value), so a runner can check throughput between them; --summary
A.json,B.json merges replays into table-after-summary-*.json: per case and threshold the refinement time and piece-search
time against threshold 0, the finished searches that differ from threshold 0 (status, expanded or cost), and the pick rule
(plan, E7: lowest summed refinement time with no case more than 2% slower than 0; the evidence window is measured apart,
measure_throughput.py --table-after). Cached data only (TRAIL_PLANNER_OFFLINE is set).

Usage (from the project root):
    .venv/bin/python benchmarks/table_after.py --cases 5km-slocan-valley [--thresholds 0,20000,50000,100000,200000]
        [--results .trail-planner/benchmarks/e5-20261127/acceptance/rss]
        [--captures .trail-planner/benchmarks/e7-20261127/captures,.trail-planner/benchmarks/e4-20261126/captures]
        [--memory-limit 12000] [--output DIR]
    .venv/bin/python benchmarks/table_after.py --summary A.json,B.json,... [--output DIR]
Writes <output>/table-after-<case>-<threshold>-<time>.json per replay.
"""
import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import resource
import sys
import threading
import time

os.environ.setdefault("TRAIL_PLANNER_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from aco_router import planner  # noqa: E402
from aco_router import search as search_module  # noqa: E402
from reroute_check import Replay, load_capture, never, no_live, quiet, summary_of  # noqa: E402

CASES = ("5km-slocan-valley", "15km-slocan-valley", "hillside-polygon")
RESULTS = ".trail-planner/benchmarks/e5-20261127/acceptance/rss"
CAPTURES = ".trail-planner/benchmarks/e7-20261127/captures,.trail-planner/benchmarks/e4-20261126/captures"
THRESHOLDS = (0, 20_000, 50_000, 100_000, 200_000)
SLOWER_PCT = 2.


class Pieces:
    """Logs every planner.search call made inside planner._search_piece (per thread: parallel lanes)."""

    def __init__(self, replay):
        self.replay, self.local, self.searches = replay, threading.local(), []
        self.real = {n: getattr(planner, n) for n in ("search", "_search_piece")}

    def __enter__(self):
        planner.search, planner._search_piece = self.search, self.search_piece
        return self

    def __exit__(self, *exc):
        for n, f in self.real.items():
            setattr(planner, n, f)

    def search_piece(self, u, v, points, headings, states, line, line_along, along, *args, **kwargs):
        self.local.piece = (len(self.replay.attempts), float(along[u]), float(along[v]))
        self.local.exact = 0
        try:
            return self.real["_search_piece"](u, v, points, headings, states, line, line_along, along, *args, **kwargs)
        finally:
            self.local.piece = None

    def search(self, terrain, start, goal, limits, weights, **kw):
        found = self.real["search"](terrain, start, goal, limits, weights, **kw)
        piece = getattr(self.local, "piece", None)
        if piece is not None:
            weight = kw.get("heuristic_weight", 1.)
            kind = "seed" if weight > 1 else "exact"
            mults = planner.REFINE_CORRIDOR_MULTIPLIERS
            mult = mults[min(self.local.exact, len(mults)-1)]
            if kind == "exact":
                self.local.exact += 1
            tables = found.edge_tables or {}
            self.searches.append({"attempt_index": piece[0], "from_m": piece[1], "to_m": piece[2], "kind": kind, "weight": weight,
                                  "corridor_multiplier": mult, "incumbent": kw.get("incumbent") is not None, "status": found.status,
                                  "expanded": found.expanded, "pruned": found.pruned,
                                  "cost": found.metrics["objective_cost"] if found.metrics else None, "runtime_s": found.runtime_s,
                                  "tables": bool(tables.get("used")), "build_s": tables.get("build_s", 0.), "after": tables.get("after"),
                                  "tables_reason": tables.get("reason"), "thread": threading.current_thread().name})
        return found


def run_case(name, threshold, args):
    # A missing capture is made in the first directory.
    d = next((d for d in args.captures if (Path(d)/f"{name}.pkl").exists()), args.captures[0])
    captured, saved, check = load_capture(name, args.results, d, args.memory_limit)
    out = {"case": name, "threshold": threshold, "capture": check, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    if not (check["coarse_matches_saved"] and check["cascade_matches_saved"]):
        out["skipped"] = "the capture does not match the saved run"
        return out
    route_settings = replace(captured["route_settings"], memory_limit_mb=args.memory_limit)
    settings = replace(captured["settings"], memory_limit_mb=args.memory_limit)
    search_module.set_threads(route_settings.worker_count())
    search_module.EDGE_TABLE_AFTER = threshold
    record, result = {}, {"warnings": []}
    rec = Replay(captured.get("cascade") or ({"status": "skipped", "reason": "not captured"}, None))
    began = time.monotonic()
    with rec, Pieces(rec) as log:
        pieces = planner.refine_with_retries(captured["terrain"], captured["metadata"], captured["start"], captured["goal"], route_settings,
                                             captured["found"], captured["layers"], captured["native"], settings, record, result, never,
                                             quiet, quiet, quiet, no_live, None, quiet, solve=captured["solve"], winning=True)[0]
    wall = time.monotonic()-began
    route = planner.describe_route(pieces, route_settings, captured["metadata"])
    names = []
    for a in rec.attempts:
        a["route"] = planner.describe_route(a["pieces"], route_settings, captured["metadata"])
        names.append(a["attempt"])
    for s in log.searches:
        s["attempt"] = names[s.pop("attempt_index")] if s["attempt_index"] < len(names) else "running"
    saved_attempts = [{k: a.get(k) for k in ("attempt", "rejected", "unmeasured", "cost", "validated")} for a in saved["search"].get("refinement") or []]
    out.update(wall_s=wall, workers=route_settings.worker_count(), cascade_used=(record.get("cascade") or {}).get("used"),
               attempts=[{"attempt": a["attempt"], "refine_s": a["ended"]-a["began"]} | summary_of(a["records"], a["route"]) for a in rec.attempts],
               saved_attempts=saved_attempts, reported={"cost": route["cost"], "validated": route["validated"]},
               searches=log.searches, piece_search_s=sum(s["runtime_s"] for s in log.searches),
               build_s=sum(s["build_s"] for s in log.searches), tables_used=sum(s["tables"] for s in log.searches),
               peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    return out


def key(s):
    return (s["attempt"], round(s["from_m"], 3), round(s["to_m"], 3), s["kind"], s["corridor_multiplier"])


def summary(paths, out_dir):
    runs = [json.loads(Path(p).read_text()) for p in paths]
    cases = {}
    for r in runs:
        cases.setdefault(r["case"], {})[r["threshold"]] = r
    table, sums = {}, {}
    for name, by in cases.items():
        base = by.get(0)
        rows = table[name] = {}
        for t, r in sorted(by.items()):
            row = {"refine_s": r.get("wall_s"), "piece_search_s": r.get("piece_search_s"), "build_s": r.get("build_s"),
                   "searches": len(r.get("searches") or []), "tables_used": r.get("tables_used"), "reported_cost": (r.get("reported") or {}).get("cost"),
                   "attempts": [(a["attempt"], a["rejected"], a["unmeasured"], a["cost"]) for a in r.get("attempts") or []]}
            if base and t != 0 and "wall_s" in r:
                row["refine_vs_0_pct"] = 100*(r["wall_s"]/base["wall_s"]-1)
                row["piece_search_vs_0_pct"] = 100*(r["piece_search_s"]/base["piece_search_s"]-1) if base["piece_search_s"] else None
                done = {key(s): s for s in base["searches"] if s["status"] != "time_limit"}
                diff = []
                for s in r["searches"]:
                    b = done.get(key(s))
                    if b and s["status"] != "time_limit" and (s["status"], s["expanded"], s["cost"]) != (b["status"], b["expanded"], b["cost"]):
                        diff.append({"key": key(s), "base": (b["status"], b["expanded"], b["cost"]), "now": (s["status"], s["expanded"], s["cost"])})
                row["finished_differ"] = diff
                row["compared"] = sum(1 for s in r["searches"] if s["status"] != "time_limit" and key(s) in done)
            rows[t] = row
            sums.setdefault(t, 0.)
            sums[t] += r.get("wall_s") or 0.
    complete = [t for t in sums if all(t in by for by in cases.values())]
    ok = [t for t in complete if t != 0 and all(table[n][t].get("refine_vs_0_pct", 0.) <= SLOWER_PCT for n in cases)]
    pick = min(ok, key=lambda t: sums[t]) if ok else None
    report = {"cases": table, "summed_refine_s": {t: sums[t] for t in complete}, "passing_2pct": ok,
              "pick_before_window_check": pick if pick is not None and sums[pick] < sums.get(0, float("inf")) else None,
              "note": "the pick still needs the evidence window at 60 s to lose at most 5% (measure_throughput.py --table-after)"}
    path = Path(out_dir)/f"table-after-summary-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(report, indent=1, default=str))
    for name, rows in table.items():
        for t, row in rows.items():
            print(f"{name} {t}: refine {row['refine_s']:.1f} s ({row.get('refine_vs_0_pct', 0):+.1f}%), piece search {row['piece_search_s']:.1f} s, "
                  f"build {row['build_s']:.1f} s, tables {row['tables_used']}/{row['searches']}, differ {len(row.get('finished_differ') or [])}")
    print(f"summed {report['summed_refine_s']}; passing {ok}; pick {report['pick_before_window_check']}; wrote {path}")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", default=",".join(CASES))
    parser.add_argument("--thresholds", default=",".join(map(str, THRESHOLDS)))
    parser.add_argument("--results", default=RESULTS)
    parser.add_argument("--captures", default=CAPTURES)
    parser.add_argument("--memory-limit", type=float, default=12000)
    parser.add_argument("--summary")
    parser.add_argument("--output", default=".trail-planner/benchmarks")
    args = parser.parse_args(argv)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.summary:
        return summary([p for p in args.summary.split(",") if p], out_dir)
    args.captures = [d for d in args.captures.split(",") if d]
    for name in [c for c in args.cases.split(",") if c]:
        for threshold in [int(t) for t in args.thresholds.split(",") if t]:
            out = run_case(name, threshold, args)
            path = out_dir/f"table-after-{name}-{threshold}-{time.strftime('%Y%m%d-%H%M%S')}.json"
            path.write_text(json.dumps(out, indent=1, default=str))
            print(f"{name} {threshold}: refine {out.get('wall_s', 0):.1f} s, piece search {out.get('piece_search_s', 0):.1f} s, "
                  f"build {out.get('build_s', 0):.1f} s, attempts {[(a['attempt'], a['rejected'], a['unmeasured'], round(a['cost'], 2)) for a in out.get('attempts', [])]} "
                  f"(saved {[(a['attempt'], a['rejected'], a['unmeasured'], round(a['cost'] or 0, 2)) for a in out.get('saved_attempts', [])]}); wrote {path}", flush=True)


if __name__ == "__main__":
    main()
