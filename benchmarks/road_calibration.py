"""Run a fixed-worker offline comparison. Emit JSON lines, never infer reviewer preferences."""
import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import time
import tempfile

os.environ["TRAIL_PLANNER_OFFLINE"] = "1"
from aco_router.geodata import cache_key, atomic_json, load_layers, search_bounds, LAYERS
from aco_router.planner import find_routes
from aco_router.settings import Settings


def reference(s, seconds):
    """Exhaustive lattice-level reference for a drive-then-walk trip, independent of mixed.plan's sampling.

    Drive costs: Dijkstra over every eligible line densified to <= 1 m (endpoints within 0.5 m joined, never
    interior crossings), from the origin snap. Every stop-eligible densified point gives its cell the cheapest
    drive cost + transfer. Each stop cell (and the origin cell, cost 0) is then solved alone by a whole-area,
    weight-1 lattice A*; the reference is the minimum of offset + walking cost over completed searches.
    The road-to-cell-centre connector is not charged (the multi-source search's lattice quantity).
    """
    import math
    import numpy as np
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import cKDTree
    from aco_router.geodata import acquire_data, prepare_dem, terrain_with_layers, from_wgs84
    from aco_router.road_walking import projected_lines
    from aco_router.roads import vehicle, domain
    from aco_router.search import search
    from aco_router.settings import point_in_polygon
    began = time.monotonic()
    s,layers,_ = acquire_data(s)
    dem,meta,(start,goal),source = prepare_dem(s)
    terrain = terrain_with_layers(dem,meta,layers,source,s.search_polygon,s)
    ring = domain(s,meta,0. if not s.bounds else None)
    lines = []
    for props,pts in projected_lines(layers.get("roads",{}).get("features",[]),meta,s):
        info = vehicle(props,s)
        if not info:
            continue
        pts = pts[np.r_[True,np.linalg.norm(np.diff(pts,axis=0),axis=1)>1e-6]]
        if len(pts) < 2:
            continue
        along = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1))]
        d = np.linspace(0.,along[-1],max(2,int(math.ceil(along[-1]))+1))
        lines.append((info,np.column_stack([np.interp(d,along,pts[:,0]),np.interp(d,along,pts[:,1])])))
    xy = np.vstack([p for _,p in lines])
    first = np.cumsum([0]+[len(p) for _,p in lines])
    rows, cols, costs = [], [], []
    for (info,p),o in zip(lines,first):
        mid = (p[:-1]+p[1:])/2
        inside = np.array([not ring or point_in_polygon(*m,ring) for m in mid])
        step = np.linalg.norm(np.diff(p,axis=0),axis=1)*info[3]
        a, b = np.arange(o,o+len(p)-1)[inside], np.arange(o+1,o+len(p))[inside]
        if info[5] != "reverse":
            rows += [a]; cols += [b]; costs += [step[inside]]
        if info[5] != "forward":
            rows += [b]; cols += [a]; costs += [step[inside]]
    ends = np.concatenate([[o,o+len(p)-1] for (_,p),o in zip(lines,first)])
    for i,j in cKDTree(xy[ends]).query_pairs(.5):
        rows += [[ends[i],ends[j]]]; cols += [[ends[j],ends[i]]]; costs += [[1e-12,1e-12]]
    n = len(xy)
    graph = coo_matrix((np.concatenate(costs),(np.concatenate(rows),np.concatenate(cols))),shape=(n,n)).tocsr()
    origin_xy = from_wgs84([(s.start_lon,s.start_lat)],meta)[0]
    snaps = [o+int(np.argmin(np.linalg.norm(p-origin_xy,axis=1))) for (info,p),o in zip(lines,first)
             if (not s.road_origin_id or info[0]==s.road_origin_id)]
    snaps = [k for k in snaps if np.linalg.norm(xy[k]-origin_xy) <= s.road_snap_m]
    if not snaps:
        return dict(status="off_network")
    origin = min(snaps,key=lambda k:np.linalg.norm(xy[k]-origin_xy))
    drive = dijkstra(graph,indices=origin)
    stops = {}
    for (info,p),o in zip(lines,first):
        if not info[4]:
            continue
        for k in range(o,o+len(p)):
            if not math.isfinite(drive[k]) or (ring and not point_in_polygon(*xy[k],ring)):
                continue
            cell = terrain.cell(xy[k])
            if terrain.valid_cell(*cell):
                cost = float(drive[k])+s.road_transfer_cost_m
                if cost < stops.get(cell,(math.inf,))[0]:
                    stops[cell] = (cost,float(drive[k]),xy[k].tolist())
    sources = [(tuple(start),0.,0.,None)]+[(c,v[0],v[1],v[2]) for c,v in sorted(stops.items())]
    solved = []
    for cell,offset,driven,point in sources:
        found = search(terrain,cell,goal,s.constraints,s.weights,construction=s.construction,time_limit_s=seconds,
                       memory_limit_mb=s.memory_limit_mb or 4000)
        walk = found.metrics["objective_cost"] if found.metrics else None
        solved.append(dict(cell=list(cell),offset=offset,drive_cost=driven,road_point=point,status=found.status,
                           optimal=found.optimal,walk_cost=walk,total=offset+walk if walk is not None else None,
                           expanded=found.expanded))
    complete = [x for x in solved if x["optimal"] and x["total"] is not None]
    best = min(complete,key=lambda x:x["total"],default=None)
    off_goal = min((x for x in complete if x["cell"]!=list(goal)),key=lambda x:x["total"],default=None)
    return dict(status="complete" if all(x["optimal"] or x["status"] in ("infeasible",) for x in solved) else "incomplete",
                resolution_m=float(terrain.dx),grid=list(terrain.elevation.shape),stops=len(sources)-1,
                best=best,best_excluding_goal_cell=off_goal,walk_only=solved[0],runtime_s=time.monotonic()-began,
                sources=solved)


def variants(base, sweep):
    for mode,drive,prefer,trails,skid in [
        ("bush",False,False,False,False), ("roads",False,True,False,False),
        ("trails",False,True,True,False), ("skid",False,True,True,True),
        ("drive",True,False,False,False), ("combined",True,True,True,True)]:
        s = replace(base,use_roads=drive,prefer_road_walking=prefer,walk_mapped_trails=trails,walk_skid_tracks=skid)
        yield mode,s
    if not sweep:
        return
    for keys,values in [
        (("walk_paved_factor","walk_loose_factor","walk_rough_factor"),(.35,.5,.65,.8,1.)),
        (("walk_road_elevation_factor",),(0.,.25,.5,1.)),
        (("walk_trail_factor",),(.35,.5,.65,.8)),
        (("walk_skid_factor",),(.90,.95,.98,1.)),
        (("road_transfer_cost_m",),(0,100,250))]:
        for v in values:
            yield f"{keys[0]}-{v}",replace(s,**dict.fromkeys(keys,v))
    for scale in (.5,1.,2.):
        yield f"drive-{scale}",replace(s,**{k:v*scale for k,v in vars(s).items()
                                             if k.startswith("road_") and k.endswith("_rate") and "long" not in k})
    for km in (10,20,40):
        yield f"long-{km}",replace(s,road_long_drive_threshold_km=km,road_long_drive_rate=.1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases",type=Path,default=Path(__file__).with_name("road_cases.json"))
    parser.add_argument("--config",default="config.ini")
    parser.add_argument("--seconds",type=float,default=60)
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--sweep",action="store_true")
    parser.add_argument("--case",help="Comma-separated case names")
    parser.add_argument("--variants",help="Comma-separated variant names")
    parser.add_argument("--runs",default="cold,warm")
    parser.add_argument("--reference",action="store_true",
                        help="Also compute the exhaustive lattice-level reference (every stop cell solved alone) per driving variant")
    args = parser.parse_args()
    base = Settings.from_ini(args.config)
    def configure(case):
        overrides = {k:v for k,v in case.items() if k in vars(base)}
        return replace(base,**overrides,constraints=None,workers=args.workers,live_view=False,
                       time_limit_s=args.seconds,road_time_limit_s=args.seconds,road_refresh=False,
                       bounds=None,search_polygon=None)
    cases = {c["name"]:c for c in json.loads(args.cases.read_text())["cases"]}
    for case in cases.values():
        if args.case and case["name"] not in args.case.split(","):
            continue
        config = configure(case)
        # A contained test window can use full, unclipped records from a cached larger request.
        source = configure(cases[case["source_case"]]) if case.get("source_case") else config
        w,south,e,n = search_bounds(source)[2]
        box = search_bounds(config)[2]
        if not (w<=box[0] and south<=box[1] and e>=box[2] and n>=box[3]):
            raise ValueError("Benchmark source does not cover the requested bounds")
        with tempfile.TemporaryDirectory() as root:
            for key,layer in load_layers(source,fetch=False).items():
                if layer["status"]=="available":
                    atomic_json(Path(root)/"layers"/(cache_key([LAYERS[key],box])+".json"),layer)
            run_case(case,replace(config,work_dir=root),args)


def run_case(case,config,args):
    for name,s in variants(config,args.sweep):
        if args.variants and name not in args.variants.split(","):
            continue
        if args.reference and s.use_roads:
            print(json.dumps(dict(case=case["name"],variant=name,run="reference",
                                  reference=reference(s,max(args.seconds,600.)))),flush=True)
        for run in args.runs.split(","):
            start = time.monotonic()
            result = find_routes(s)
            route = next((r for r in result["routes"] if r["validated"]),{})
            m = route.get("metrics",{})
            layer = result.get("layers",{}).get("roads",{})
            drive = next((l for l in route.get("legs",[]) if l["mode"]=="drive"),{})
            print(json.dumps(dict(case=case["name"],network=case["network"],variant=name,run=run,
                                  seconds=time.monotonic()-start,settings=s.to_dict(),
                                  version=result["model"]["version"],status=result["status"],mode=route.get("mode"),
                                  source=cache_key(layer),coverage=layer.get("status","unavailable"),
                                  cost=route.get("cost"),profile=route.get("profile"),
                                  walking={k:v for k,v in m.items() if k.endswith("_m")},
                                  driving=drive.get("surfaces_m",{}),search=result.get("road_search"),
                                  peak_memory_mb=result.get("search",{}).get("peak_memory_mb"),
                                  screen=screen_summary(result.get("screen") or {}))),flush=True)


def screen_summary(screen):
    """Search effort of the (last) walking pipeline: proof and corridor expansions and times."""
    proof = screen.get("proof") or {}
    corridors = screen.get("corridor_results") or []
    return dict(proof={k:proof.get(k) for k in ("status","optimal","expanded","runtime_s")},
                corridor_expanded=sum(c.get("expanded") or 0 for c in corridors),
                corridor_runtime_s=sum(c.get("runtime_s") or 0 for c in corridors),fields_s=screen.get("fields_s"))

if __name__=="__main__":
    main()
