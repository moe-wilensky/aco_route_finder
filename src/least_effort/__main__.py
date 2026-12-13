"""CLI: `python -m least_effort info` (later: benchmark, walk, route)."""
import argparse
import json
import sys

from . import engine
from .settings import DEFAULT_CONFIG, Settings


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m least_effort", description="Experimental least-effort journey engine")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("info", help="settings and native engine status")
    args = parser.parse_args(argv)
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
