"""Offline Phase 6 comparison using the input snapshots from strategy benchmarks."""
import argparse
import json
from pathlib import Path

from least_effort import benchmark, strategies


def cache_bytes(trial, work):
    """Logical size of distinct derived cache entries used across all growth rounds."""
    roots = {work / "least-effort" / folder / row["fingerprints"][key]
             for row in trial["rounds"]
             for key, folder in (("grid", "terrain"), ("network", "network"), ("vehicle", "vehicle"))}
    return sum(path.stat().st_size for root in roots for path in root.iterdir() if path.is_file())


def check(outcome, reference):
    for trial in [outcome["first"], *outcome["warm"]]:
        if not strategies.equal_trial(trial, reference):
            raise ValueError("input, replay, limit or journey mismatch")
        for row, ref in zip(trial["rounds"], reference["rounds"], strict=True):
            for key, journey in row["journeys"].items():
                for field in ("status", "coverage", "effort_min", "stops_seeded"):
                    if journey[field] != ref["journeys"][key][field]:
                        raise ValueError(f"{key} {field} changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--uncapped", action="store_true")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("repeat must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    for path in args.inputs:
        name = path.stem.removesuffix("-strategies")
        payload = json.loads(path.read_text())["inputs"]
        payload.update(fetch=False, strategy=strategies.J1, guidance="none", origins=[],
                       cold=True, repeat=args.repeat)
        if args.uncapped:
            payload["least_effort"]["drive"].update(max_drive_km=0, max_drive_min=0)
        print(name, flush=True)
        report = benchmark._isolated(payload, name, "strategy")
        if report["error"]:
            raise RuntimeError(report["error"])
        report["inputs"] = payload
        report["cache_bytes"] = cache_bytes(report["first"], Path(payload["settings"]["work_dir"]))
        filename = name + ".json"
        benchmark._atomic_json(args.output / filename, report)
        check(report, report["first"])
        if args.reference:
            other = json.loads((args.reference / filename).read_text())
            if other["inputs"] != payload:
                raise ValueError("different benchmark inputs")
            check(report, other["first"])


if __name__ == "__main__":
    main()
