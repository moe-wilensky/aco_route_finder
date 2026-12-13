"""One command for routing, local maps, data acquisition and benchmarks."""
import argparse
import json
from pathlib import Path
from .settings import Settings
from .geodata import acquire_data, atomic_json, discover_local, discover_lidar, search_bounds
from .planner import find_routes, geojson, gpx


def main(argv=None):
    parser = argparse.ArgumentParser(description="Local terrain and trail-alignment planner")
    parser.add_argument("command",choices=["search","serve","discover","fetch","benchmark"])
    parser.add_argument("--config",default="config.ini",help="INI or saved JSON settings")
    parser.add_argument("--port",type=int,default=8765)
    parser.add_argument("--seconds",type=float,help="Override the per-route search budget")
    parser.add_argument("--output",help="Output directory; defaults to WORK_DIR/latest")
    parser.add_argument("--cases",default="benchmarks/cases.json",help="Benchmark case file")
    parser.add_argument("--runs",default="cold,warm",help="Benchmark runs, comma separated (cold, warm)")
    parser.add_argument("--profile",action="store_true",help="Write cProfile output for each benchmark run")
    parser.add_argument("--live-view",help="Benchmark with the live view off, on, or both (off,on); default: the configured live_view")
    args = parser.parse_args(argv)
    try:
        path = Path(args.config)
        settings = Settings.from_dict(json.loads(path.read_text())) if path.suffix==".json" else Settings.from_ini(path)
        if args.seconds is not None:
            settings.time_limit_s=args.seconds
            if settings.use_roads:
                settings.road_time_limit_s=args.seconds
            settings.validate()
        if args.command=="serve":
            import uvicorn
            from .web import create_app
            uvicorn.run(create_app(settings),host="127.0.0.1",port=args.port)
        elif args.command=="discover":
            local,skipped = discover_local(settings)
            print(json.dumps({"local":local,"skipped":skipped,"lidar":discover_lidar(search_bounds(settings)[2])},indent=2))
        elif args.command=="fetch":
            # Prefetch everything a search would acquire: LiDAR, fallback DEM and BC layers.
            resolved,layers,info = acquire_data(settings,progress=lambda info:print(json.dumps(info),flush=True))
            print(json.dumps(info|{"resolution_m":resolved.resolution_m,"buffer_m":resolved.buffer_m,
                                   "layers":{name:layer["status"] for name,layer in layers.items()}},indent=2))
        elif args.command=="benchmark":
            from .benchmark import benchmark
            runs = [run.strip() for run in args.runs.split(",")]
            if set(runs)-{"cold","warm"}:
                raise ValueError("--runs accepts cold and warm")
            live = [value.strip() for value in args.live_view.split(",")] if args.live_view else None
            if live and set(live)-{"off","on"}:
                raise ValueError("--live-view accepts off and on")
            print(json.dumps(benchmark(settings,args.output,args.cases,runs,args.profile,live),indent=2))
        else:
            output = Path(args.output or Path(settings.work_dir)/"latest")
            # Live-view snapshots and stage routes are for the map; the terminal gets the rest.
            report = lambda info:print(json.dumps({k:v for k,v in info.items() if k not in ("live","stage")}),flush=True) if set(info)-{"live","stage"} else None
            result = find_routes(settings,progress=report,publish=lambda result:atomic_json(output/"result.json",result))
            atomic_json(output/"result.json",result)
            atomic_json(output/"settings.json",result['settings'])
            validated = [r for r in result.get("routes",[]) if r.get("validated")]
            if validated:
                atomic_json(output/"routes.geojson",geojson(result))
                (output/"routes.gpx").write_bytes(gpx(result))
            print(f"{result['status']}: {len(validated)} validated route(s); {output.resolve()}")
            if result.get("recommendation"):
                r = result["recommendation"]
                print(f"Recommended to finish within budget (estimate): resolution_m = {r['resolution_m']:g}, buffer_m = {r['buffer_m']:g} ({r['reason']})")
            return 0 if validated else 2
    except (ValueError,OSError) as exc:
        parser.error(str(exc))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
