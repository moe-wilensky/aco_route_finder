"""CLI: `python -m least_effort info|benchmark|walk` (later: route)."""
import argparse
import json
import sys
from pathlib import Path

from . import benchmark, engine, results
from .contract import EffortParams, TerrainGrid
from .settings import DEFAULT_CONFIG, Settings


def _point(text):
    try:
        x, y = (float(v) for v in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected X,Y in the grid's CRS, not {text!r}") from None
    return x, y


def walk(args, parser):
    try:
        settings = Settings.from_ini(args.config)
        grid = TerrainGrid.load(args.grid)
    except (OSError, KeyError, ValueError) as exc:
        parser.error(f"cannot read --config/--grid: {exc}")
    rows, cols = grid.shape
    cells = []
    for name, point in (("--from", args.start), ("--to", args.end)):
        cell = grid.cell(*point)
        if not (0 <= cell[0] < rows and 0 <= cell[1] < cols):
            parser.error(f"{name} {point[0]},{point[1]} lies outside the grid")
        cells.append(cell)
    try:
        result = engine.walk(grid, EffortParams.from_settings(settings), *cells, settings.search)
    except (RuntimeError, ValueError) as exc:  # native engine missing, or inputs outside its contract
        parser.error(str(exc))
    if args.output:
        out = Path(args.output)
        out.mkdir(parents=True, exist_ok=True)
        (out / "result.json").write_text(json.dumps(results.to_json(result) | {"settings": settings.to_dict()}, indent=2))
        (out / "route.geojson").write_text(json.dumps(results.to_geojson(result)))
        (out / "route.gpx").write_text(results.to_gpx(result))
    stats = {k: v for k, v in result.stats.items() if k != "cells"}
    print(json.dumps({"status": result.status, "effort_min": result.effort_min if result.legs else None,
                      "length_m": result.legs[0].length_m if result.legs else None} | stats))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m least_effort", description="Experimental least-effort journey engine")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("info", help="settings and native engine status")
    bench = commands.add_parser("benchmark", help="run the permanent benchmark journeys through an engine")
    bench.add_argument("--engine", choices=benchmark.ENGINES, required=True)
    bench.add_argument("--existing-config", default="config.ini", help="aco_router config for --engine existing")
    bench.add_argument("--cases-file", default=benchmark.CASES)
    bench.add_argument("--cases", help="comma-separated case names (default: every ready case)")
    bench.add_argument("--seconds", type=float, help="time_limit_s per case (default: the config's)")
    bench.add_argument("--output", help=f"output directory (default: {benchmark.OUTPUT_ROOT}/baseline-<date>)")
    walker = commands.add_parser("walk", help="least-effort walk off any network on a prepared grid (.npz)")
    walker.add_argument("--grid", required=True, help="TerrainGrid.save .npz")
    walker.add_argument("--from", dest="start", type=_point, required=True, help="X,Y in the grid's CRS")
    walker.add_argument("--to", dest="end", type=_point, required=True, help="X,Y in the grid's CRS")
    walker.add_argument("--output", help="directory for result.json, route.geojson and route.gpx")
    args = parser.parse_args(argv)
    if args.command == "walk":
        return walk(args, parser)
    if args.command == "benchmark":
        names = [name.strip() for name in args.cases.split(",")] if args.cases else None
        try:
            root, records = benchmark.benchmark(args.engine, args.existing_config, args.cases_file, names,
                                                args.seconds, args.output)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        for record in records:
            print(json.dumps({"case": record["case"]["name"], "status": record["status"], "wall_s": record["wall_s"],
                              "peak_rss_mb": record["peak_rss_mb"]}))
        print(root.resolve())
        return 0
    if args.command == "info":
        settings = Settings.from_ini(args.config)
        info = {"settings": settings.to_dict(), "native": engine.available()}
        if not info["native"]:
            info["install"] = engine.INSTALL
        json.dump(info, sys.stdout, indent=2)
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
