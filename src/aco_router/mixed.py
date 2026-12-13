"""Bounded drive-then-walk searches over one prepared terrain."""
from dataclasses import replace
import math
import time
import numpy as np

from . import roads, screen, validation, geodata
from .geodata import from_wgs84, to_wgs84, cache_key
from .settings import harder_profile, Constraints, PROFILES
from .terrain import straight, bezier, validate_route, InvalidRoute


def connect(pieces, stop, settings):
    """Fit a physical transfer to the first piece. The composite is validated again end to end."""
    p = pieces[0]
    terrain = p.terrain
    xy = from_wgs84([stop],p.metadata)[0]
    start = (xy[1]/terrain.dy, xy[0]/terrain.dx)
    spacing = min(terrain.dx, terrain.dy)/4
    if not p.segments:
        raise InvalidRoute("empty transfer")
    head = p.segments[0]
    if np.linalg.norm(head.points[0]-xy)<1e-7:
        return pieces
    for i in range(min(4,len(p.segments)+1)):
        end = head.points[0] if not i else p.segments[i-1].points[-1]
        angle = head.headings[0] if not i else p.segments[i-1].headings[-1]
        if np.linalg.norm(end-xy)<1e-7:
            continue
        try:
            connector = (bezier(xy,end,math.atan2(*(end-xy)[::-1]),angle,spacing)
                         if settings.constraints.min_turn_radius_m else straight(xy,end,spacing))
            segments = [connector]+p.segments[i:]
            validate_route(terrain,segments,start,p.goal,settings.constraints,settings.weights)
            return [replace(p,start=start,segments=segments),*pieces[1:]]
        except InvalidRoute:
            continue
    raise InvalidRoute("no feasible transfer")


def driving_leg(edges, meta, settings, cost):
    totals = {}
    records = []
    for e in edges:
        fid,surface,cls,rate,_,direction = e.info
        totals[surface] = totals.get(surface,0.)+e.length
        records.append(dict(id=fid, surface=surface, road_class=cls, interval=e.interval,
                            distance_m=e.length, direction_assumed=not direction))
    xy = np.vstack([edges[0].points[:1]]+[e.points[1:] for e in edges])
    return dict(mode="drive", coordinates=to_wgs84(xy,meta), distance_m=sum(totals.values()),
                surfaces_m=totals, edges=records, cost=cost, access_verified=False,
                direction_assumed=any(r["direction_assumed"] for r in records))


def itinerary(route, drive, s):
    route = dict(route, optimal=False)
    legs = []
    costs = {"walking":route["cost"],"driving":0., "transfer":0.}
    if drive:
        legs.append(drive)
        costs.update(driving=drive["cost"],transfer=s.road_transfer_cost_m)
        route["transfer"] = dict(coordinates=drive["coordinates"][-1],parking_verified=False)
        route["id"] = cache_key([route["id"],drive["edges"]])[:12]
    if route["metrics"]["distance_m"]:
        legs.append(dict(mode="walk",coordinates=route["coordinates"],cost=route["cost"],
                         cost_terms=route["cost_terms"],metrics=route["metrics"]))
    route.update(mode="walk" if not drive else ("drive_walk" if len(legs)>1 else "drive"),
                 legs=legs, trip_cost=costs, cost=sum(costs.values()))
    if drive:
        route["cost_terms"] = dict(route["cost_terms"],driving=costs["driving"],transfer=costs["transfer"])
    return route


def drive_only(stop, terrain, goal, s):
    from .planner import cost_terms
    metrics = validate_route(terrain,[],goal,goal,s.constraints,s.weights)
    for k in ("points","end_state","crossing_points","self_crossing_points"):
        metrics.pop(k,None)
    return dict(id="destination",validated=True,cost=0.,status="valid",profile=s.profile,
                pieces=[],coordinates=[stop],metrics=metrics,cost_terms=cost_terms(metrics,s.weights),
                crossings=[],self_crossings=[],corridor_id=None)


def rank(route):
    fine = route.get("fine_check") or {}
    m = route["metrics"]
    return (fine.get("passed") is False,m.get("elevation_unknown_m",0)>0,route["cost"],m["distance_m"],m.get("bush_walk_m",0),
            route["legs"][0]["distance_m"] if route["mode"]!="walk" else 0.,route["id"])


def distinct(a,b,meta,s,terrain):
    if a["mode"] != b["mode"]:
        return True
    for x,y in zip(a["legs"],b["legs"]):
        if not screen.same_corridor(screen.route_shape(from_wgs84(x["coordinates"],meta),terrain),
                                    screen.route_shape(from_wgs84(y["coordinates"],meta),terrain),
                                    s.alternative_separation_m,s.max_overlap_pct):
            return True
    return False


def plan(s, terrain, meta, goal, start, layers, foot, began, cancelled, progress, escalate, session, downloaded,
         trail_entries=(), mapped_trails=False):
    deadline = began+s.road_time_limit_s
    done = lambda: cancelled() or time.monotonic()>=deadline
    data = layers.get("roads",{})
    report = dict(complete=False, coverage=data.get("status","unavailable"), tested=0, pruned=0,
                  rejected=0, outside=0, unreachable=0, sampled=0, attempts=[], origin_offset_m=None)
    original = s.profile
    notes = ["Experimental sampled driving search. Road access, condition and parking are unverified. "
             "Assume two-way travel where direction is unavailable."]
    network = None
    features = list(data.get("features",[]))
    allowance = [s.max_download_gb*1e9-downloaded]
    seen = set()
    margin = 0.
    provider = session or geodata.default_session()
    cap = 0. if s.bounds else 1000*s.road_max_expansion_km
    if getattr(provider,"offline",False):
        report["cache_only"] = True
    options = {}
    while True:
        progress({"phase":"walking comparator","profile":s.profile})
        report["unreachable"] = 0
        if network is None and features and not done():
            # Do not spend only the comparator share when no driving origin is possible.
            try:
                network, reason = roads.graph(features,meta,s,done,trail_entries=trail_entries)
                if reason:
                    notes.append(reason)
                    features = []
                network = None
            except (InterruptedError, MemoryError):
                features = []
                report["interrupted"] = True
        limit = min(deadline,time.monotonic()+s.road_time_limit_s*.2) if features else deadline
        baseline = foot(s,start,abort=lambda: cancelled() or time.monotonic()>=limit)
        access = {}
        results = [(itinerary(r,None,s),baseline) for r in baseline["routes"] if r["validated"]]
        comparator = min((r for r,_ in results),key=rank,default=None)
        try:
            if features and not done() and network is None:
                progress({"phase":"building driving network"})
                margin = min(cap,5000.)
                while True:
                    failures = geodata.road_tiles(s,features,provider,done,allowance,margin,seen) if margin else []
                    if failures:
                        report["coverage"] = "partial"
                        notes.append("Incomplete driving tiles. Routes use available features only.")
                    network,reason = roads.graph(features,meta,s,done,margin=margin,trail_entries=trail_entries)
                    if reason:
                        notes.append(reason)
                        break
                    options,path,limited = roads.reachable(network,s,done)
                    report.update(origin_offset_m=network[-1],sampled=len(options),distance_limited=limited,
                                  expansion_m=margin,tiles=len(seen))
                    if s.bounds:
                        break
                    box = np.asarray(roads.domain(s,meta,margin))
                    frontier = [cost for node,cost in path.reachable_cost.items()
                                if np.min(np.abs(box-network[1][node])) < .01]
                    report["frontier_clipped"] = bool(frontier)
                    if not frontier or margin>=cap or failures:
                        break
                    if comparator and min(frontier)>comparator["cost"]*(1+s.max_cost_increase_pct/100):
                        break
                    margin = min(cap,margin+10000.)
            if options and not done():
                progress({"phase":"ranking access points"})
                reverse = screen.field(terrain,goal,s.constraints,s.weights,reverse=True)
                terrain.reverse_cache = (goal,s.constraints,s.weights,reverse)
                target = from_wgs84([(s.end_lon,s.end_lat)],meta)[0]
                minimum = terrain.walk.minimum if terrain.walk else 1.
                if s.walk_mapped_trails:
                    minimum = min(minimum,s.walk_trail_factor)
                candidates = []
                skipped, selected_skipped = 0, False
                for node,(cost,_) in options.items():
                    xy = network[1][node]
                    cell = terrain.cell(xy)
                    direct = np.linalg.norm(xy-target)<1e-4
                    if not direct and not terrain.valid_cell(*cell):
                        report["outside"] += 1
                        continue
                    if not direct and not mapped_trails and not np.isfinite(reverse[0][cell]):
                        # The relaxed backward field loosens every limit, so a stop it cannot join to the goal has
                        # no walking route either (the screen's own "no route" test). Mapped trails may exceed the
                        # profile (advisory), so with them every stop is still tried.
                        skipped += 1
                        selected_skipped |= network[3][node] < 0
                        continue
                    lower = cost+s.road_transfer_cost_m+minimum*math.hypot(xy[0]-goal[1]*terrain.dx,xy[1]-goal[0]*terrain.dy)
                    score = cost+(0. if direct else reverse[0][cell])
                    candidates.append((score,lower,node,cell,direct))
                report["unreachable"] = skipped  # this profile's pass, like sampled and outside
                if skipped and not candidates:
                    notes.append(f"None of the {skipped} parking spots found can reach the destination on foot under "
                                 f"{s.profile}; no walking search was run from them.")
                # Round-robin across 500 m regions.
                groups = {}
                for candidate in sorted(candidates):
                    key = tuple(network[1][candidate[2]]//500)
                    groups.setdefault(key,[]).append(candidate)
                queue = sorted((network[3][c[2]],i,c) for g in groups.values() for i,c in enumerate(g))
                bounds = np.minimum.accumulate([c[1] for _,_,c in reversed(queue)])[::-1]
                report["best_untested_bound"] = float(bounds[0]) if queue else None
                report["remaining"] = len(queue)
                if queue:
                    report["candidate_points"] = to_wgs84([network[1][c[2]] for _,_,c in queue[:1000]],meta)
                if selected_skipped:
                    notes.append(f"The selected stop cannot reach the destination on foot under {s.profile}.")
                elif s.road_stop and not any(stage<0 for stage,_,_ in queue):
                    notes.append("Selected stop was not reachable on an eligible road within 5 m.")
                for j,(_,_,(_,lower,node,cell,direct)) in enumerate(queue):
                    if done():
                        break
                    report["remaining"] -= 1
                    report["best_untested_bound"] = float(bounds[j+1]) if j+1<len(queue) else None
                    good = [r["cost"] for r,_ in results if not any(rank(r)[:2])]
                    if good and network[3][node]>=0 and not direct and lower>min(good)*(1+s.max_cost_increase_pct/100):
                        report["pruned"] += 1
                        continue
                    report["tested"] += 1
                    progress({"phase":f"checking transfer {j+1} of {len(queue)}"})
                    edges = path(node)
                    cost = options[node][0]
                    if not validation.check_drive(edges,cost,s,network[1][network[2]],roads.domain(s,meta,margin)):
                        report["rejected"] += 1
                        continue
                    drive = driving_leg(edges,meta,s,cost)
                    drive["selected_stop"] = network[3][node]<0
                    stop = drive["coordinates"][-1]
                    if direct and terrain.valid_cell(*goal):
                        result = baseline
                        routes = [drive_only(stop,terrain,goal,s)]
                    else:
                        if cell == goal:
                            # Approach the snapped goal with a real, measurable connector.
                            cell = next(((goal[0]+a,goal[1]+b) for a,b in ((1,0),(-1,0),(0,1),(0,-1))
                                         if terrain.valid_cell(goal[0]+a,goal[1]+b)),None)
                            if cell is None:
                                continue
                        share = (deadline-time.monotonic())/min(12,len(queue)-j)
                        until = min(deadline,time.monotonic()+max(.01,share))
                        config = replace(s,start_lon=stop[0],start_lat=stop[1],time_limit_s=min(s.time_limit_s,max(.01,share)))
                        result = foot(config,cell,stop,lambda: done() or time.monotonic()>=until)
                        routes = [r for r in result["routes"] if r["validated"] and
                                  np.allclose(r["coordinates"][0],stop,atol=1e-9,rtol=0)]
                    if not routes:
                        report["rejected"] += 1
                    for r in routes:
                        trip = itinerary(r,drive,s)
                        if results and rank(trip)>=min(rank(t) for t,_ in results):
                            if not s.alternatives:
                                continue
                        results.append((trip,result))
                        if s.alternatives:
                            access[trip["id"]] = (node,r)
                    if results:
                        # Only the winning foot search needs its dense overlay and job diagnostics.
                        winner = min(results,key=lambda pair:rank(pair[0]))[0]
                        results = [(trip,record if trip is winner else None) for trip,record in results]
        except (InterruptedError,MemoryError) as exc:
            notes.append(str(exc) or "Driving search interrupted")
            report["interrupted"] = True
        report["attempts"].append(dict(profile=s.profile,baseline=baseline["status"],validated=len(results),
                                       unreachable=report["unreachable"]))
        harder = harder_profile(s.profile)
        if results or done() or not harder or baseline["status"] not in escalate or report.get("interrupted"):
            break
        limits = Constraints(**PROFILES[harder])
        if not s.construction:
            limits = replace(limits,min_turn_radius_m=0.)
        s = replace(s,profile=harder,constraints=limits)
    results.sort(key=lambda pair:rank(pair[0]))
    best = results[0][1] if results else baseline
    # Reroute around source lines on competitive drives. Reuse the independently validated
    # walk at the same exact node. Never let this optional pass consume the base search.
    if s.alternatives and access and network and not done():
        ceiling = results[0][0]["cost"]*(1+s.max_cost_increase_pct/100)
        ids = {}
        for trip,_ in results:
            if trip["cost"]<=ceiling and trip["id"] in access:
                for edge in trip["legs"][0]["edges"]:
                    ids.setdefault(edge["id"],set()).add(trip["id"])
        tried_ids = set()
        alternatives = {}
        try:
            for fid,trip_ids in list(ids.items())[:12]:
                if done():
                    break
                tried_ids.add(fid)
                other,alternative_path,_ = roads.reachable(network,s,done,exclude=fid)
                for key in sorted(trip_ids):
                    node,walk = access[key]
                    if node not in other:
                        continue
                    cost = other[node][0]
                    if cost+walk["cost"]+s.road_transfer_cost_m > ceiling:
                        continue
                    edges = alternative_path(node)
                    if not validation.check_drive(edges,cost,s,network[1][network[2]],roads.domain(s,meta,margin)):
                        continue
                    drive = driving_leg(edges,meta,s,cost)
                    trip = itinerary(walk,drive,s)
                    alternatives[trip["id"]] = trip
        except (InterruptedError,MemoryError):
            report["interrupted"] = True
        report.update(detour_trials=len(tried_ids),detour_candidates=len(alternatives))
        results.extend((trip,None) for trip in alternatives.values())
        results.sort(key=lambda pair:rank(pair[0]))
    output = dict(best, routes=[],walking_baseline=comparator,road_search=report,
                  warnings=best["warnings"]+notes,total_s=time.monotonic()-began)
    output["search"] = dict(best.get("search",{}),optimal=False)
    if results and results[0][0]["mode"]=="drive":
        output.pop("screen",None)
        output["search"] = dict(optimal=False,status="drive",profile=s.profile)
    if report.get("interrupted"):
        output["warnings"].append("Road search interrupted before completing its candidate set.")
    output["model"] = dict(output["model"],budget=f"{s.road_time_limit_s:g} s overall mixed search")
    if not options:
        output["warnings"].append("No eligible reachable stops found in available coverage. Walking comparator only.")
    if report.get("frontier_clipped"):
        output["warnings"].append("Reachable roads cross the coverage boundary. Other approaches may exist.")
    for r,_ in results:
        gap = 100*(r["cost"]/max(results[0][0]["cost"],1e-12)-1)
        if gap > s.max_cost_increase_pct+1e-8 or any(not distinct(r,t,meta,s,terrain) for t in output["routes"]):
            continue
        r.update(rank=len(output["routes"])+1,gap_pct=gap)
        if s.profile != original:
            r["escalated_from"] = original
        if comparator:
            r["walking_saved_m"] = comparator["metrics"]["distance_m"]-r["metrics"]["distance_m"]
        output["routes"].append(r)
        if not s.alternatives:
            break
    report["termination"] = "cancelled" if cancelled() else "time_limit" if done() else "sampled"
    output["status"] = (report["termination"] if done() else
                        ("valid_coarse_only" if rank(results[0][0])[0] else "valid") if results else "inconclusive")
    return output
