"""Vehicle travel on DRA source polylines. Never infer junctions from interior crossings."""
from dataclasses import dataclass
from collections import defaultdict
import heapq
import math
import numpy as np
from scipy.spatial import cKDTree
from .road_walking import attributes, projected_lines, policy
from .geodata import from_wgs84
from .settings import point_in_polygon


def vehicle(props, s):
    kind, cls, surface = attributes(props)
    fid = str(props.get("DIGITAL_ROAD_ATLAS_LINE_ID") or "")
    if not fid or fid in s.road_blocked_ids or kind not in ("road", "bridge"):
        return
    if str(props.get("ACCESS", "")).lower() in ("restricted","closed","private"):
        return
    if cls not in ("highway","arterial","collector","local","resource"):
        if cls not in ("unknown","unclassified") or not s.allow_unknown_roads:
            return
    if surface not in ("paved","loose","rough","unknown"):
        return
    if (surface == "rough" and not s.allow_rough_roads) or (surface == "unknown" and not s.allow_unknown_roads):
        return
    factor = s.road_local_factor if cls == "local" else (
        s.road_resource_factor if cls in ("resource","unknown","unclassified") else 1.)
    direction = str(props.get("DIRECTION") or "").lower()
    if direction not in ("", "forward","reverse","both"):
        return
    return fid, surface, cls, factor*getattr(s, f"road_{surface}_rate"), kind == "road" and cls != "highway", direction


@dataclass
class Edge:
    a: int
    b: int
    points: np.ndarray
    length: float
    info: tuple
    interval: tuple
    source: np.ndarray
    source_props: dict


def project(points, target):
    delta = np.diff(points, axis=0)
    squares = (delta**2).sum(axis=1)
    t = np.clip(((target-points[:-1])*delta).sum(axis=1)/squares, 0, 1)
    xy = points[:-1]+delta*t[:,None]
    error = np.linalg.norm(xy-target, axis=1)
    i = error.argmin()
    lengths = np.sqrt(squares)
    return float(error[i]), float(lengths[:i].sum()+t[i]*lengths[i]), xy[i]


def domain(s, meta, margin=None):
    ring = s.search_polygon
    if not ring and s.bounds:
        w,a,e,b = s.bounds
        ring = [(w,a),(e,a),(e,b),(w,b)]
    if not ring and margin is not None:
        from .geodata import search_bounds
        from rasterio.transform import Affine
        _,(w,b,e,n),_ = search_bounds(s)
        x,y = Affine(*meta["transform"])*(.5,.5)
        k = meta.get("grid_scale_factor",1.)
        return [[(a-x)/k,(y-c)/k] for a,c in ((w-margin,b-margin),(e+margin,b-margin),
                                               (e+margin,n+margin),(w-margin,n+margin))]
    return from_wgs84(ring, meta).tolist() if ring else None


def cuts(points, along, ring):
    """Add every polygon crossing before retaining interior parts."""
    if not ring:
        return []
    out = []
    for a,b in zip(ring, ring[1:]+ring[:1]):
        u,v = np.subtract(b,a)
        dx,dy = np.diff(points,axis=0).T
        x,y = (a-points[:-1]).T
        det = dx*v-dy*u
        with np.errstate(divide="ignore",invalid="ignore"):
            t = (x*v-y*u)/det
            q = (x*dy-y*dx)/det
        ok = (t>0)&(t<1)&(q>=0)&(q<=1)
        out.extend((along[:-1]+t*np.diff(along))[ok])
    return out


def at(points, along, d):
    return np.array([np.interp(d,along,axis) for axis in points.T])


def graph(features, meta, s, cancelled, spacing=100., margin=None, trail_entries=()):
    start, goal = from_wgs84([(s.start_lon,s.start_lat),(s.end_lon,s.end_lat)], meta)
    ring = domain(s, meta, margin)
    paths, snaps, seen = [], [], set()
    nearest = (math.inf, None)  # eligible road closest to the start, for the off-network message
    source = [(vehicle(p,s),line,p) for p,line in projected_lines(features,meta,s)]
    trail_ends = list(trail_entries) + [point for info,line,props in source if not info and
                  (policy(props,s) or (None,))[0] in ("trail","skid") for point in (line[0],line[-1])]
    trails = cKDTree(trail_ends) if trail_ends else None
    stop = from_wgs84([s.road_stop],meta)[0] if s.road_stop else None
    source = [(info,line,p) for info,line,p in source if info]
    if not source:
        return None, "No eligible driving roads"
    for info,pts,props in source:
        if cancelled():
            raise InterruptedError
        key = info[0], pts.tobytes()
        if key in seen or not np.isfinite(pts).all():
            continue
        seen.add(key)
        pts = pts[np.r_[True,np.linalg.norm(np.diff(pts,axis=0),axis=1)>1e-6]]
        if len(pts)<2:
            continue
        err,d,xy = project(pts,start)
        if (not ring or point_in_polygon(*xy,ring)) and (not s.road_origin_id or info[0] == s.road_origin_id):
            nearest = min(nearest,(err,info[0]))
            if err <= s.road_snap_m:
                snaps.append((err,len(paths),d,xy))
        paths.append((pts, info, props))
    if not snaps:
        if nearest[1] is None:
            return None, "Start is off the eligible network. Set an on-road origin."
        return None, (f"Start is off the eligible network: the nearest eligible road (atlas line {nearest[1]}) is "
                      f"{nearest[0]:.0f} m away, beyond road_snap_m = {s.road_snap_m:g} m. Move the start onto that road "
                      "or raise road_snap_m.")
    err,k,d0,xy = min(snaps)
    # Roads in reach that meet at an endpoint within road_snap_m of the start are one place (a junction beside
    # the start): the nearest is used. Others, such as parallel carriageways or roads across a river, need a choice.
    group = {i:i for _,i,_,_ in snaps}
    def root(i):
        while group[i] != i:
            i = group[i]
        return i
    ends = {i:[p for p in (paths[i][0][0],paths[i][0][-1]) if np.linalg.norm(p-start) <= s.road_snap_m] for i in group}
    for i in group:
        for j in group:
            if i < j and any(np.linalg.norm(p-q) <= .5 for p in ends[i] for q in ends[j]):
                group[root(j)] = root(i)
    if any(np.linalg.norm(other-xy)>.5 and root(i)!=root(k) for _,i,_,other in snaps):
        return None, "Ambiguous starting road. Select an atlas line ID from "+", ".join(paths[i][1][0] for _,i,_,_ in snaps)
    endpoints = np.array([pt for pts,_,_ in paths for pt in (pts[0],pts[-1])])
    tree = cKDTree(endpoints)
    # Direct, deterministic representatives prevent transitive joining of endpoint chains.
    reps = {}
    for i,pt in enumerate(endpoints):
        if i not in reps:
            for j in tree.query_ball_point(pt,.5):
                reps.setdefault(j,i)
    nodes = list(endpoints)
    graph = defaultdict(list)
    stops = {}
    origin = None
    for i,(pts,info,props) in enumerate(paths):
        if cancelled():
            raise InterruptedError
        along = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1))]
        length = along[-1]
        boundaries = cuts(pts,along,ring)
        samples = [0.,length,project(pts,goal)[1],*boundaries,*np.arange(spacing,length,spacing)]
        preferred = None
        if stop is not None and info[4]:
            error,position,_ = project(pts,stop)
            if error<=5:
                preferred = position
                samples.append(position)
        mapped_entries = set()
        if trails is not None and info[4]:
            centre = (pts.min(axis=0)+pts.max(axis=0))/2
            for idx in trails.query_ball_point(centre,np.linalg.norm(np.ptp(pts,axis=0))/2+150):
                error,position,_ = project(pts,trail_ends[idx])
                if error <= (150. if idx < len(trail_entries) else 5.):
                    samples.append(position)
                    if idx < len(trail_entries):
                        mapped_entries.add(position)
        coarse = set(samples)
        medium = set(np.arange(25.,length,25.))
        if margin is not None:
            samples.extend(medium)
            if s.resolution_m < 25:
                samples.extend(np.arange(s.resolution_m,length,s.resolution_m))
        if i == k:
            samples.append(d0)
        prev = None
        for d in sorted(set(samples)):
            if prev is not None and d-prev < 1e-7:
                if i == k and abs(d-d0)<1e-7:
                    origin = a
                continue
            p = at(pts,along,d)
            if d < 1e-7 or length-d < 1e-7:
                b = reps[2*i+int(d>length/2)]
            else:
                b = len(nodes)
                nodes.append(p)
            if i == k and abs(d-d0)<1e-7:
                origin = b
            if prev is not None and (not ring or point_in_polygon(*at(pts,along,(prev+d)/2),ring)):
                part = np.vstack((nodes[a],pts[(along>prev+1e-7)&(along<d-1e-7)],nodes[b]))
                size = float(np.linalg.norm(np.diff(part,axis=0),axis=1).sum())
                if size > 1e-7 and a != b:
                    interval = (float(prev/length),float(d/length))
                    if info[5] != "reverse":
                        graph[a].append(Edge(a,b,part,size,info,interval,pts,props))
                    if info[5] != "forward":
                        graph[b].append(Edge(b,a,part[::-1],size,info,interval[::-1],pts,props))
                    if info[4]:
                        for index,position in ((a,prev),(b,d)):
                            stage = 0 if position in coarse else 1 if position in medium else 2
                            if trail_entries:
                                stage = 0 if position in mapped_entries else stage+1
                            if preferred is not None and abs(position-preferred)<1e-6:
                                stage = -1
                            stops[index] = min(stops.get(index,stage),stage)
                    if len(nodes)*2048 > (s.memory_limit_mb or 1024)*1024**2*.15:
                        raise MemoryError("Road graph memory allowance reached")
            prev,a = d,b
    return (graph,nodes,origin,stops,float(np.linalg.norm(nodes[origin]-start))), None


def surcharge(distance, s):
    return max(0., distance-1000*s.road_long_drive_threshold_km)*s.road_long_drive_rate


def reachable(network, s, cancelled, *, exclude=None):
    graph,nodes,origin,stops,offset = network
    heap = [(0.,0.,origin,0)]
    labels = [(None,None)]
    fronts = defaultdict(dict)
    fronts[origin][0] = (0.,0.)
    best = {}
    frontier = {}
    limited = False
    while heap:
        if cancelled():
            raise InterruptedError
        cost,d,u,key = heapq.heappop(heap)
        if key not in fronts[u]:
            continue
        frontier[u] = min(cost,frontier.get(u,math.inf))
        if u != origin and u in stops and labels[key][1].info[4]:
            total = cost+surcharge(d,s)
            if u not in best or total < best[u][0]:
                best[u] = (total,key)
        for edge in graph[u]:
            if edge.info[0] == exclude:
                continue
            nd = d+edge.length
            nc = cost+edge.info[3]*edge.length
            if nd > s.road_max_drive_km*1000:
                limited = True
                continue
            front = fronts[edge.b]
            if any(c<=nc and dist<=nd for c,dist in front.values()):
                continue
            for j in [j for j,(c,dist) in front.items() if nc<=c and nd<=dist]:
                del front[j]
            j = len(labels)
            if j*512 > (s.memory_limit_mb or 1024)*1024**2*.1:
                raise MemoryError("Road label budget reached")
            labels.append((key,edge))
            front[j] = (nc,nd)
            heapq.heappush(heap,(nc,nd,edge.b,j))

    def path(node):
        key = best[node][1]
        edges = []
        while key:
            key,edge = labels[key]
            edges.append(edge)
        return edges[::-1]
    path.reachable_cost = frontier
    return best,path,limited
