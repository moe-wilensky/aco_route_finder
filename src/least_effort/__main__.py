"""CLI: `python -m least_effort info|benchmark` (later: walk, route)."""
import argparse
import json
import sys

from . import benchmark, engine
from .settings import DEFAULT_CONFIG, Settings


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
    args = parser.parse_args(argv)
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
