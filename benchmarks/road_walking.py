"""Offline fixed-worker road recovery and A* versus Dijkstra at several resolutions."""
from dataclasses import replace
import json
import tempfile
import numpy as np
from aco_router.geodata import to_wgs84
from aco_router.road_walking import build
from aco_router.planner import follow_features, Piece
from aco_router.search import search, set_threads
from aco_router.settings import Settings
from aco_router.terrain import Terrain


def measure(dx):
    s = Settings(prefer_road_walking=True,workers=1)
    limits = replace(s.constraints,min_turn_radius_m=0)
    n = round(600/dx)
    row = round(100/dx)
    t = Terrain(np.zeros((2*row+1,n+1)),dx,dx)
    meta = dict(transform=[dx,0,500000,0,-dx,5500000],crs="EPSG:32611")
    # The valley road bends, so entry/exit, alignment and actual recovery vary with resolution.
    xy = [[0,row*dx],[150,row*dx],[225,row*dx+50],[375,row*dx+50],[450,row*dx],[n*dx,row*dx]]
    f = dict(properties=dict(FEATURE_TYPE="Road",ROAD_CLASS="resource",ROAD_SURFACE="rough",
                              DIGITAL_ROAD_ATLAS_LINE_ID="test"),
             geometry=dict(type="LineString",coordinates=to_wgs84(xy,meta)))
    with tempfile.TemporaryDirectory() as root:
        t.walk = build([f],meta,t,replace(s,work_dir=root))
    a,b = to_wgs84([[0,row*dx],[n*dx,row*dx]],meta)
    s = replace(s,start_lon=a[0],start_lat=a[1],end_lon=b[0],end_lat=b[1],resolution_m=dx,constraints=limits)
    result = dict(resolution_m=dx)
    for name,heuristic in (("astar",True),("reference",False)):
        r = search(t,(row,0),(row,n),limits,s.weights,construction=False,heuristic=heuristic,
                   time_limit_s=60,threads=lambda:1)
        result[name] = dict(status=r.status,expanded=r.expanded,seconds=r.runtime_s)
        if r.metrics:
            result[name].update(cost=r.metrics["objective_cost"],road_m=r.metrics["road_walk_m"],
                                bush_m=r.metrics["bush_walk_m"])
    if r.metrics:
        from aco_router.terrain import validate_route
        piece = Piece(t,meta,(row,0),(row,n),r.segments,resolution_m=dx)
        improved = follow_features(piece,s,lambda:False)
        m = validate_route(t,improved.segments,piece.start,piece.goal,limits,s.weights)
        result.update(detour_cost=m["objective_cost"],detour_road_m=m["road_walk_m"])
    return result


if __name__=="__main__":
    set_threads(1)
    for dx in (30,23,10,5,2,1):
        print(json.dumps(measure(dx)),flush=True)
