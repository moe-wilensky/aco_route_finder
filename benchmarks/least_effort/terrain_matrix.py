"""Collect one six-variant terrain run per ready case, retaining failed trials."""
import argparse
import csv
import json
from pathlib import Path
import sys

from least_effort.benchmark import load_cases
from least_effort.terrain_benchmark import VARIANTS


def rows(roots, cases):
    for case in cases:
        name = case["name"]
        matches = [root / name if root.name != name else root for root in roots]
        matches = [directory for directory in matches if (directory / "summary.json").is_file()]
        if len(matches) != 1:
            raise ValueError(f"{name}: expected one completed case directory, found {matches}")
        directory, = matches
        run = json.loads((directory / "run.json").read_text())
        record, = json.loads((directory / "summary.json").read_text())
        if (record["case"] != case or set(record["files"]) != set(VARIANTS)
                or run["repeat"] != 1 or run["seconds"] != 600 or run["fetch"]
                or run["strategy"] != "reverse_dijkstra"):
            raise ValueError(f"{name}: incompatible matrix inputs")
        common = record.get("common_replay", {})
        for variant in VARIANTS:
            path = directory / record["files"][variant]
            runs = json.loads(path.read_text())["runs"]
            errors = [e for e in record["errors"] if e.startswith(variant + ":")]
            row = dict(case=name, variant=variant, status="error", effort_min=None,
                       grid_edge=None, elevation_gap=None, stop=None,
                       warm_s=record["warm_median_s"].get(variant),
                       peak_rss_mb=max((r["peak_rss_mb"] for r in runs.values()
                                        if r.get("peak_rss_mb") is not None), default=None),
                       common_m=common.get("resolution_m"), terrain_legs=None,
                       failed_pieces=None, failed_m=None, outside_m=None, barrier_samples=None, unknown_samples=None,
                       error=" | ".join(errors), trial=str(path))
            if errors and all("exceeds 16 GiB planning budget" in e for e in errors):
                row["status"] = "memory_budget"
            if not errors:
                cold = runs["cold"]["first"]
                primary = cold["accepted"]["primary"]
                warm, = runs["reverse_dijkstra-none"]["warm"]
                if warm["accepted"]["primary"] != primary:
                    raise ValueError(f"{name}/{variant}: cold and warm primary differ")
                legs = common["terrain_legs"][variant].get("primary", [])
                row.update(status=primary["status"], effort_min=primary["effort_min"],
                           grid_edge=primary["coverage"]["grid_edge"],
                           elevation_gap=primary["coverage"]["elevation_gap"],
                           stop=cold["rounds"][-1]["growth"].get("stopped"),
                           terrain_legs=len(legs), failed_pieces=sum(l["infeasible_pieces"] for l in legs),
                           failed_m=sum(l["infeasible_m"] for l in legs),
                           # None: recorded before uncovered parts were counted.
                           outside_m=sum(l["outside_m"] for l in legs) if all("outside_m" in l for l in legs) else None,
                           barrier_samples=sum(l["barrier_samples"] for l in legs),
                           unknown_samples=sum(l["unknown_samples"] for l in legs))
            yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    data = list(rows(parser.parse_args().roots, load_cases()))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(data[0]))
    writer.writeheader()
    writer.writerows(data)
