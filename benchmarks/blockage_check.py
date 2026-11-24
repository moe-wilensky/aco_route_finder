"""Blockage check (Part D, D0a): would checking the blockage on the fine data (D2) find anything?

Input: every saved result whose best route has `escalated_from` (.trail-planner/jobs/*/result.json and
benchmark outputs under .trail-planner/benchmarks/), deduplicated by endpoints, bounds/polygon and
requested profile (the newest result of each). For each distinct case the coarse terrain is rebuilt
from the result's settings as find_routes builds it (acquire_data and prepare_dem on cached data, the
screen spacing under resolution_m = auto), and under the requested profile:

- screen.blockage traces the candidate line (minimax_grade, no_side_slope or relaxed) and its blocking
  stretches (runs of steps breaking the requested limits);
- planner.fine_gate checks each stretch on the refinable data under it (relaxed field, requested limits).

Go or no-go (docs/coarse_fine_blockage_plan_20261123.md): D2 if the gate passes on at least one in three
distinct cases; D3 if, among the cases where it fails, at least one in three has blocking stretches
totalling at most LOCAL_ESCALATION_MAX_SHARE of the line. Cached data only (TRAIL_PLANNER_OFFLINE is set).

Usage (from the project root):
    .venv/bin/python benchmarks/blockage_check.py [--results DIR ...] [--output DIR]
Writes .trail-planner/benchmarks/blockage-check-<time>.json and prints one line per case.
"""
import argparse
from dataclasses import fields as dataclass_fields, replace
import json
import os
from pathlib import Path
import sys
import time
import numpy as np

os.environ.setdefault("TRAIL_PLANNER_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from aco_router import planner, screen  # noqa: E402
from aco_router.geodata import acquire_data, prepare_dem, terrain_with_layers  # noqa: E402
from aco_router.settings import AUTO, Constraints, Settings, Weights  # noqa: E402

# D3's threshold: blocking stretches at most this share of the traced line.
LOCAL_ESCALATION_MAX_SHARE = .2
ROOTS = (".trail-planner/jobs", ".trail-planner/benchmarks")


def saved_settings(data):
    """Settings of a saved result, dropping keys an older version wrote that the model no longer has."""
    keep = lambda cls, d: {k: v for k, v in (d or {}).items() if k in {f.name for f in dataclass_fields(cls)}}
    out = keep(Settings, data)
    out["constraints"], out["weights"] = keep(Constraints, data.get("constraints")), keep(Weights, data.get("weights"))
    if out.get("work_dir") and not Path(out["work_dir"]).exists():
        out.pop("work_dir")
    return Settings.from_dict(out)


def case_key(settings):
    s = settings
    return json.dumps([[round(s.start_lat, 6), round(s.start_lon, 6), round(s.end_lat, 6), round(s.end_lon, 6)],
                       s.bounds, s.search_polygon, s.profile])


def escalated_results(roots):
    """{case key: [(mtime, path, result summary)]} for saved results whose best route escalated."""
    cases = {}
    for root in roots:
        for path in sorted(Path(root).rglob("*.json")):
            if "cache" in path.parts or path.stat().st_size < 1000:
                continue
            raw = path.read_bytes()
            if b'"escalated_from"' not in raw:
                continue
            try:
                result = json.loads(raw)
            except ValueError:
                continue
            if not isinstance(result, dict) or not result.get("routes") or not result["routes"][0].get("escalated_from"):
                continue
            try:
                settings = saved_settings(result["settings"])
            except (ValueError, TypeError) as exc:
                print(f"skipped {path}: {exc}")
                continue
            attempts = (result.get("search") or {}).get("profile_attempts") or []
            cases.setdefault(case_key(settings), []).append((path.stat().st_mtime, str(path), {
                "settings": result["settings"], "escalated_from": result["routes"][0]["escalated_from"],
                "reported_profile": result["routes"][0].get("profile"),
                "attempts": [{"profile": a["profile"], "status": a["status"], "screen_blocked": bool(a.get("diagnosis"))} for a in attempts]}))
    return cases


def check_case(settings):
    """Rebuild the coarse terrain of a run and check its blockage under the requested profile."""
    requested = settings
    began = time.monotonic()
    settings, layers, acquisition = acquire_data(settings)
    refine_requested = requested.resolution_m == AUTO
    if refine_requested:
        settings = replace(settings, resolution_m=float(planner.screen_resolution(settings)))
    dem, metadata, (start, goal), source = prepare_dem(settings)
    terrain = terrain_with_layers(dem, metadata, layers, source, settings.search_polygon)
    tiers = planner.refinable_tiers(metadata, settings)
    record = {"resolution_m": float(terrain.dx), "grid": list(terrain.elevation.shape), "refinable_tiers": {str(k): v for k, v in tiers.items()},
              "d2_applies": bool(refine_requested and settings.cascade_resolution_m and tiers), "prepare_s": time.monotonic()-began}
    if not (terrain.valid_cell(*start) and terrain.valid_cell(*goal)):
        return record | {"status": "endpoint blocked"}
    clock = time.monotonic()
    forward = screen.field(terrain, start, settings.constraints, settings.weights)
    record["screen_joined"] = bool(np.isfinite(forward[0][goal]))
    # Joined under the requested limits too (no SCREEN_MARGIN_PCT): a "relaxed" line's stretches then come from the margin alone.
    exact, _ = screen.field(terrain, start, settings.constraints, settings.weights, margins=screen.EXACT_MARGINS)
    record["exact_joined"] = bool(np.isfinite(exact[goal]))
    blocked = screen.blockage(terrain, start, goal, settings.constraints, settings.weights, forward=forward)
    record["blockage_s"] = time.monotonic()-clock
    record |= {k: blocked[k] for k in ("line", "length_m", "blocking_m", "share")}
    record["stretches"] = [{k: s[k] for k in ("from_m", "to_m", "limit")} for s in blocked["stretches"]]
    if blocked["line"] is None:
        return record | {"status": "no line"}
    gate = planner.fine_gate(terrain, metadata, settings, layers, blocked)
    record |= {"status": "checked", "gate": gate}
    return record


def summarise(records):
    cases = [r for r in records if r.get("status") == "checked"]
    passed = [r for r in cases if r["gate"]["passed"]]
    failed = [r for r in records if r not in passed]
    local = [r for r in failed if r.get("stretches") and r["share"] <= LOCAL_ESCALATION_MAX_SHARE]
    stretches = [s for r in cases for s in r["gate"]["stretches"]]
    return {"distinct_cases": len(records), "checked": len(cases), "gate_passed": len(passed), "gate_failed": len(failed),
            "d2_go": len(records) > 0 and 3*len(passed) >= len(records),
            "short_blockage_among_failed": len(local), "d3_go": len(failed) > 0 and 3*len(local) >= len(failed),
            "no_blocking_stretch": sum(1 for r in cases if not r["stretches"]),
            "exact_limits_join": sum(1 for r in cases if r.get("exact_joined")),
            "stretches": len(stretches), "stretches_on_fine_data": sum(1 for s in stretches if s["on_fine_data"]),
            "stretches_joined": sum(1 for s in stretches if s["joined"]),
            "lines": {k: sum(1 for r in cases if r["line"] == k) for k in ("minimax_grade", "no_side_slope", "relaxed")},
            "max_gate_s": max((r["gate"]["gate_s"] for r in cases), default=0.)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", nargs="*", default=list(ROOTS), help="Directories searched for saved results")
    parser.add_argument("--output", default=".trail-planner/benchmarks")
    args = parser.parse_args(argv)
    cases = escalated_results(args.results)
    records = []
    for key, found in cases.items():
        found.sort()
        _, path, saved = found[-1]
        settings = saved_settings(saved["settings"])
        record = {"case": json.loads(key), "results": [p for _, p, _ in found], "source": path, "requested_profile": settings.profile,
                  "reported_profile": saved["reported_profile"], "attempts": saved["attempts"], "resolution_setting": settings.resolution_m}
        try:
            record |= check_case(settings)
        except (FileNotFoundError, MemoryError) as exc:
            record |= {"status": "error", "error": str(exc)}
        records.append(record)
        gate = record.get("gate") or {}
        print(f"{settings.profile:>14} {path}: {record.get('status')}, line {record.get('line')}, "
              f"{len(record.get('stretches') or [])} stretches {record.get('blocking_m', 0):.0f} m ({100*record.get('share', 0):.1f}%), "
              f"on fine {sum(1 for s in gate.get('stretches', []) if s['on_fine_data'])}, joined {sum(1 for s in gate.get('stretches', []) if s['joined'])}, "
              f"gate {'pass' if gate.get('passed') else 'fail'} in {gate.get('gate_s', 0):.1f} s", flush=True)
    summary = summarise(records)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    path = out/f"blockage-check-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps({"summary": summary, "local_escalation_max_share": LOCAL_ESCALATION_MAX_SHARE, "cases": records}, indent=1, default=str))
    print(json.dumps(summary, indent=1))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
