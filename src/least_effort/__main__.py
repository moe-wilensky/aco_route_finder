"""CLI: `python -m least_effort info|benchmark|walk|journey`."""
import argparse
import json
import sys
from pathlib import Path

from . import benchmark, engine, results
from .contract import EffortParams, Network, TerrainGrid
from .settings import DEFAULT_CONFIG, Settings


def _point(text):
    try:
        x, y = (float(v) for v in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected X,Y in the grid's CRS, not {text!r}") from None
    return x, y


def _latlon(text):
    try:
        lat, lon = (float(v) for v in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected LAT,LON in decimal degrees, not {text!r}") from None
    return lat, lon


def _summary(result):
    """A journey's printed summary: status, effort, totals, the stop and its parking, coverage flags, warnings."""
    proven = result.stats["search_status"] == "optimal"
    parking = result.parking or {}
    return {"status": result.status, "effort_min": result.effort_min if proven else None, "totals": result.totals,
            "stop": {"parking": parking.get("parking"), "point": parking.get("point")} if parking else None,
            "legs": [{"kind": leg.kind, "on": leg.on, "length_m": leg.length_m, "effort_min": leg.effort_min}
                     for leg in result.legs],
            "coverage": {k: v for k, v in result.coverage.items() if k != "growth"}, "warnings": result.warnings,
            # B3: the ranked stops and the shorter-drive alternative (without its journey)
            "parking_options": result.parking_options or None,
            "alternatives": {name: {k: v for k, v in one.items() if k != "journey"}
                             for name, one in result.alternatives.items()} or None}


def journey(args, parser):
    from dataclasses import replace

    from aco_router.settings import Settings as ExistingSettings

    from . import geodata
    try:
        settings = Settings.from_ini(args.config)
        existing = ExistingSettings.from_ini(args.existing_config)
        existing = replace(existing, start_lat=args.start[0], start_lon=args.start[1], end_lat=args.end[0],
                           end_lon=args.end[1])
        existing.validate()
    except (OSError, KeyError, ValueError) as exc:
        parser.error(f"cannot read --config/--existing-config or the endpoints: {exc}")
    try:
        result, context = geodata.journey(existing, settings, args.resolution, args.no_lidar_resolution,
                                          fetch=not args.offline, origin_road_id=args.origin_road,
                                          progress=lambda text: print(f"[journey] {text}", file=sys.stderr, flush=True))
    except (RuntimeError, ValueError) as exc:  # native engine missing, endpoints off the data
        parser.error(str(exc))
    if args.output:
        out = Path(args.output)
        out.mkdir(parents=True, exist_ok=True)
        (out / "result.json").write_text(json.dumps(results.to_json(result) | {
            "settings": settings.to_dict(), "existing_settings": existing.to_dict(),
            "grid": {k: v for k, v in context["grid_info"].items() if k != "endpoints"},
            "network": context["network_info"], "vehicle": context["vehicle_info"]}, indent=2))
        (out / "journey.geojson").write_text(json.dumps(results.to_geojson(result)))
        (out / "journey.gpx").write_text(results.to_gpx(result))
    journeys = {engine.COMPARISONS[0]: result} | result.comparisons
    print(json.dumps({"journey": args.policy} | _summary(journeys[args.policy])
                     | {"others": {name: {"status": j.status, "effort_min": _summary(j)["effort_min"]}
                                   for name, j in journeys.items() if name != args.policy},
                        "growth": [{k: r.get(k) for k in ("buffer_m", "road_margin_m", "shape", "time_s", "used",
                                                          "stopped")} for r in context["rounds"]]}))
    return 0


def walk(args, parser):
    try:
        settings = Settings.from_ini(args.config)
        grid = TerrainGrid.load(args.grid)
        network = Network.load(args.network) if args.network else None
        # geodata.prepare_network caches the network's info (its sources' status) beside it.
        info_path = Path(args.network).with_name("info.json") if args.network else None
        network_info = json.loads(info_path.read_text()) if info_path and info_path.exists() else None
        if network_info is not None and not (
                isinstance(network_info, dict) and {"sources", "complete"} <= set(network_info)
                and isinstance(network_info["sources"], dict)
                and all(isinstance(record, dict) for record in network_info["sources"].values())):
            raise ValueError(f"{info_path} is not a network's info (sources by name, and complete)")
        # Likewise prepare_grid caches the grid's info (its obstacle sources) beside it.
        beside = Path(args.grid).with_name("info.json")
        grid_info = json.loads(beside.read_text()) if beside.exists() else None
        if grid_info is not None and not isinstance(grid_info, dict):
            raise ValueError(f"{beside} is not a grid's info")
    except (OSError, KeyError, ValueError) as exc:
        parser.error(f"cannot read --config/--grid/--network: {exc}")
    rows, cols = grid.shape
    cells = []
    for name, point in (("--from", args.start), ("--to", args.end)):
        cell = grid.cell(*point)
        if not (0 <= cell[0] < rows and 0 <= cell[1] < cols):
            parser.error(f"{name} {point[0]},{point[1]} lies outside the grid")
        cells.append(cell)
    try:
        result = engine.walk(grid, EffortParams.from_settings(settings), *cells, settings.search, network=network,
                             network_info=network_info, fixed_area=args.fixed_area, grid_info=grid_info,
                             time_settings=settings.time)
    except (RuntimeError, ValueError) as exc:  # native engine missing, or inputs outside its contract
        parser.error(str(exc))
    if args.output:
        out = Path(args.output)
        out.mkdir(parents=True, exist_ok=True)
        (out / "result.json").write_text(json.dumps(results.to_json(result) | {"settings": settings.to_dict()}, indent=2))
        (out / "route.geojson").write_text(json.dumps(results.to_geojson(result)))
        (out / "route.gpx").write_text(results.to_gpx(result))
    stats = {k: v for k, v in result.stats.items() if k not in ("cells", "states")}
    walked = result.stats["search_status"] == "optimal"  # optimal, or incomplete_coverage with the walk kept
    print(json.dumps({"status": result.status, "effort_min": result.effort_min if walked else None,
                      "length_m": sum(leg.length_m for leg in result.legs) if walked else None} | stats
                     | {"coverage": result.coverage, "warnings": result.warnings}))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m least_effort", description="Experimental least-effort journey engine")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("info", help="settings and native engine status")
    bench = commands.add_parser("benchmark", help="run the permanent benchmark journeys through an engine")
    bench.add_argument("--engine", choices=(*benchmark.ENGINES, "grass", "calibration"), required=True)
    bench.add_argument("--vegetation", help="cached VRI directory for terrain subdivision")
    bench.add_argument("--references", help="licensed reference window manifest for calibration")
    bench.add_argument("--terrain", help="comma-separated terrain variants: uniform8,uniform16,summary8,summary16,quadtree20,quadtree16")
    bench.add_argument("--strategy", help="journey comparison: comma-separated search strategies")
    bench.add_argument("--guidance", help="comma-separated A* guidance modes (default elevation)")
    bench.add_argument("--repeat", type=int, help="warm trials per strategy (default 5)")
    bench.add_argument("--existing-config", default="config.ini", help="aco_router config for --engine existing")
    bench.add_argument("--cases-file", default=benchmark.CASES)
    bench.add_argument("--cases", help="comma-separated case names (default: every ready case)")
    bench.add_argument("--seconds", type=float, help="time_limit_s per case (default: the config's)")
    bench.add_argument("--output", help=f"output directory (default: {benchmark.OUTPUT_ROOT}/<baseline|walk|network|"
                                        "journey>-<date>; network when a walk uses the network)")
    bench.add_argument("--baseline", help="walk, journey: comma-separated directories of saved existing runs "
                                          "(<case>-result.json); the first holding a case gives its area and route "
                                          "(journey: a case without one uses its own area)")
    bench.add_argument("--resolution", type=float, default=10., help="walk, journey: grid spacing (m)")
    bench.add_argument("--no-lidar-resolution", type=float, default=25.,
                       help="walk, journey: spacing where the area has no LiDAR")
    bench.add_argument("--network", default="off", help="walk: comma-separated network modes to walk: off (terrain "
                                                        "only) and/or on (with mapped roads and trails)")
    bench.add_argument("--offline", action="store_true", help="journey: cached data only (no layer, road or OSM "
                                                              "downloads)")
    walker = commands.add_parser("walk", help="least-effort walk on a prepared grid (.npz), optionally with a network")
    walker.add_argument("--grid", required=True, help="TerrainGrid.save .npz")
    walker.add_argument("--network", help="Network.save .npz built on that grid (default: none); an info.json beside "
                                          "it (geodata.prepare_network's) gives its sources' status")
    walker.add_argument("--from", dest="start", type=_point, required=True, help="X,Y in the grid's CRS")
    walker.add_argument("--to", dest="end", type=_point, required=True, help="X,Y in the grid's CRS")
    walker.add_argument("--output", help="directory for result.json, route.geojson and route.gpx")
    walker.add_argument("--fixed-area", action="store_true", help="the grid is the area the walk may use: a walk "
                                                                  "leaving it is not considered (grid_edge not judged)")
    trip = commands.add_parser("journey", help="least-effort journey (drive, park, walk) between two points on BC data, "
                                               "with the walk-only and conservative comparisons")
    trip.add_argument("--from", dest="start", type=_latlon, required=True, help="origin LAT,LON")
    trip.add_argument("--to", dest="end", type=_latlon, required=True, help="destination LAT,LON")
    trip.add_argument("--existing-config", default="config.ini", help="aco_router config: data and work directories, "
                                                                      "the area's buffer, bounds or polygon")
    trip.add_argument("--policy", choices=engine.COMPARISONS, default="primary", help="the journey printed in full")
    trip.add_argument("--resolution", type=float, default=10., help="grid spacing (m)")
    trip.add_argument("--no-lidar-resolution", type=float, default=25., help="spacing where the area has no LiDAR")
    trip.add_argument("--origin-road", help="Digital Road Atlas line (dra:<id>) the car starts on")
    trip.add_argument("--offline", action="store_true", help="cached data only (no layer, road or OSM downloads)")
    trip.add_argument("--output", help="directory for result.json, journey.geojson and journey.gpx")
    args = parser.parse_args(argv)
    if args.command == "walk":
        return walk(args, parser)
    if args.command == "journey":
        return journey(args, parser)
    if args.command == "benchmark":
        names = [name.strip() for name in args.cases.split(",")] if args.cases else None
        try:
            if args.vegetation and args.engine != "terrain":
                raise ValueError("--vegetation requires --engine terrain")
            if args.engine == "calibration":
                from .calibration import benchmark as calibration_benchmark
                return calibration_benchmark(args.references, args.output, args.config)
            if args.references:
                raise ValueError("--references requires --engine calibration")
            if args.engine == "grass":
                from .grass_check import benchmark as grass_benchmark
                if names or args.terrain or args.strategy or args.repeat:
                    raise ValueError("GRASS runs the fixed directional fixture")
                return grass_benchmark(args.output, args.config)
            baselines = [d.strip() for d in args.baseline.split(",")] if args.baseline else []
            root, records = benchmark.benchmark(args.engine, args.existing_config, args.cases_file, names,
                                                args.seconds, args.output, effort_config=args.config,
                                                baselines=baselines, resolution_m=args.resolution,
                                                no_lidar_resolution_m=args.no_lidar_resolution,
                                                networks=[m.strip() for m in args.network.split(",")],
                                                fetch=not args.offline, strategies=args.strategy,
                                                guidance=args.guidance, repeat=args.repeat, terrain=args.terrain, vegetation=args.vegetation)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        for record in records:
            if args.strategy or args.engine == "terrain":
                print(json.dumps({"case": record["case"]["name"], "status": record["status"],
                                  "warm_median_s": record["warm_median_s"], "errors": record["errors"]}))
                continue
            print(json.dumps({"case": record["case"]["name"], "status": record["status"], "wall_s": record["wall_s"],
                              "peak_rss_mb": record["peak_rss_mb"]}
                             | ({"walks": {mode: ({"status": walk["status"],  # its traceback is in summary.json
                                                  "error": walk["error"].strip().splitlines()[-1]}
                                                 if walk["status"] == "error" else
                                                 {k: walk[k] for k in ("status", "effort_min", "expanded")})
                                           for mode, walk in record["walks"].items()}}
                                if args.engine == "walk" else {})
                             | ({"journeys": {name: {k: j[k] for k in ("status", "effort_min")}
                                              for name, j in record["journeys"].items()},
                                 "checks": record["checks"], "rounds": len(record["growth"])}
                                if args.engine == "journey" else {})))
        print(root.resolve())
        return int((bool(args.strategy) or args.engine == "terrain") and any(r["status"] != "done" for r in records))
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
