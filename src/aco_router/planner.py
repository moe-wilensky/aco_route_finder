"""The public routing entry point and common output formats."""
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from dataclasses import dataclass, replace
import heapq
import math
import threading
import time
import xml.etree.ElementTree as ET
import numpy as np
import psutil
from scipy.ndimage import distance_transform_edt
from rasterio.features import rasterize
from rasterio.transform import Affine
from .geodata import MRDEM_PRODUCT as MRDEM_LABEL, acquire_data, aligned_buffer, grid_estimate, prepare_dem, search_bounds, terrain_with_layers, to_wgs84, from_wgs84, cache_key, polygon_mask, _png
from .search import MemoryPool, SearchResult, search, heading_index, decimate, primitive_keys, reachable, set_threads
from .settings import AUTO, PROFILES, Constraints, harder_profile
from . import road_walking
from .terrain import InvalidRoute, Terrain, advance_steep, bezier, lower_bound, straight, resample, translated, evaluate_segment, self_crossings, steep_sections, validate_route
from . import kernels, screen, validation

# Route outcomes that move a route up to the next harder hiking profile.
ESCALATE = ("infeasible", "corridor_exhausted", "time_limit")
# Re-searches (branches forbidding one pass through a self-crossing) before a crossing route is reported as invalid.
MAX_LOOP_REPAIRS = 16
# Above this many self-crossings, repair also tries branches that forbid one pass at every crossing.
BULK_CROSSINGS = 3
# Budget (s, at most time_limit_s) of the 8-neighbour check run when the lattice search finds no route.
GRID_CHECK_S = 120
# Grid spacings offered by budget recommendations (metres).
NICE_RESOLUTIONS_M = (.5, 1, 2, 5, 10, 15, 20, 25, 30, 40, 50, 75, 100, 150, 200)


def corridor_mask(points, shape, dx, dy, width):
    line = {"type":"LineString","coordinates":points}
    line_mask = rasterize([line],out_shape=shape,transform=Affine(dx,0,-dx/2,0,dy,-dy/2),all_touched=True,dtype="uint8")
    return distance_transform_edt(~line_mask.astype(bool),sampling=(dy,dx)) <= width


def coarsen(terrain, factor):
    """Aggregate factor x factor blocks: any barrier or unknown cell blocks the block."""
    shape = terrain.elevation.shape
    rows, cols = (-(-n//factor)*factor for n in shape)
    pad = ((0,rows-shape[0]),(0,cols-shape[1]))
    blocks = lambda a: a.reshape(rows//factor,factor,cols//factor,factor)
    z = blocks(np.pad(terrain.elevation,pad,constant_values=np.nan))
    finite = np.isfinite(z)
    count = finite.sum(axis=(1,3))
    with np.errstate(invalid="ignore", divide="ignore"):
        elevation = np.where(finite,z,0).sum(axis=(1,3))/count
    blocked = blocks(np.pad(terrain.blocked,pad,constant_values=True)).any(axis=(1,3)) | (count==0)
    streams = blocks(np.pad(terrain.streams,pad,constant_values=False)).any(axis=(1,3))
    if (count==0).any() and (count>0).any():
        # Guidance only: give unknown blocks their nearest known elevation so slopes beside
        # them stay defined. They remain blocked, so no route may enter them.
        _,(rows_,cols_) = distance_transform_edt(count==0,return_indices=True)
        elevation = elevation[rows_,cols_]
    return Terrain(elevation,terrain.dx*factor,terrain.dy*factor,blocked,streams)


def solve_route(terrain,start,goal,settings,deadline,cancelled,progress,candidate=lambda segments,metrics:None,
                stage=lambda label,points:None,live=None,forbid=None,corridor=None,h_field=None,incumbent=None,memory=None,heuristic_weight=1.):
    """One A* attempt until deadline: inside `corridor` (a screen band) guided by h_field, or over
    the whole area. Only a completed whole-area search with the analytic heuristic (no h_field)
    is optimal. memory (parallel corridors) overrides search's memory_limit_mb and adds rss_limit_mb,
    memory_event, memory_pool and threads. heuristic_weight > 1 (the cascade's ladder) is weighted A*.
    Returns (result, attempt records)."""
    result = search(terrain,start,goal,settings.constraints,settings.weights,construction=settings.construction,
                    time_limit_s=max(0.,deadline-time.monotonic()),cancelled=cancelled,
                    progress=progress,candidate=candidate,live=live,forbid=forbid,corridor=corridor,h_field=h_field,incumbent=incumbent,
                    heuristic_weight=heuristic_weight,**({"memory_limit_mb":settings.memory_limit_mb}|(memory or {})))
    phase = "corridor" if corridor is not None else "full domain"
    return result,[{"phase":phase,"status":result.status,"expanded":result.expanded}]


# The first incumbent is searched in a band this wide (m, at least 3 cells) around the best relaxed
# route, widened by these factors, then over the whole area guided by the screen.
INCUMBENT_BAND_M = 200
INCUMBENT_WIDEN = (1, 4)


def usable(found):
    return found.metrics is not None and not found.metrics["self_crossings"]


def corridor_workers(settings, count):
    """Parallel tasks (corridor bands, refinement lanes) run at once: min(workers, count), or 1 unless the Numba
    threading layer is thread-safe (tbb or omp; workqueue aborts the process when called from several Python threads)."""
    if kernels.threading_layer() not in ("tbb","omp"):
        return 1
    return max(1,min(settings.worker_count(),count))


def screen_and_solve(terrain, start, goal, settings, cancelled, progress, candidate, stage, live):
    """Screen the whole area (screen.py), then solve each distinct viable corridor in its own band.

    1. Relaxed fields F, B; no finite F at the goal means no route (with a diagnosis).
    2. Incumbent U: lattice A* in a band around the best relaxed route (widened, then whole area).
    3. Viable region V and its corridors; each corridor's band is solved with a fresh
       time_limit_s, guided by the screen (h_field), with loop repair inside the band.
    4. Proof: whole-area A* with the analytic heuristic, seeded with the best route, for another
       time_limit_s. If it completes without finding better, the best route is optimal on this
       grid; a cheaper non-crossing route it finds is added as a corridor the screen missed.

    Returns (solved, record): solved lists {"found","repairs","attempts","corridor"} (corridor
    None when a route lies outside every listed corridor).
    """
    began = time.monotonic()
    shape = terrain.elevation.shape
    record = {"resolution_m":float(terrain.dx),"safety":screen.SCREEN_SAFETY,"margins_pct":list(screen.SCREEN_MARGIN_PCT),
              "threshold_pct":settings.max_cost_increase_pct,"separation_m":settings.alternative_separation_m,"overlap_pct":settings.max_overlap_pct}
    if not terrain.valid_cell(*start) or not terrain.valid_cell(*goal):
        nodata = any(not np.isfinite(terrain.elevation[p]) for p in (start,goal)
                     if 0<=p[0]<shape[0] and 0<=p[1]<shape[1])
        record.update(status="missing_data" if nodata else "infeasible")
        return [], record
    progress({"phase":"screening: relaxed cost fields over the whole area"})
    f = screen.fields(terrain,start,goal,settings.constraints,settings.weights)
    record["fields_s"] = time.monotonic()-began
    if not np.isfinite(f.forward[goal]):
        record.update(status="infeasible",diagnosis=screen.diagnose(terrain,start,goal,settings.constraints,settings.weights)|
                      {"nearest_reachable":screen.nearest_reachable(f.forward,goal,terrain)})
        return [], record
    h_field = screen.heuristic_field(f)
    best_points = screen.to_points(screen.trace(f.forward_parent,goal)[::-1],terrain)
    stage("screen: best relaxed route",best_points)
    def solved_in(corridor,deadline,incumbent=None,label="",run=None):
        # run (a parallel corridor task) replaces cancelled, progress and live and adds the memory split.
        run = run or {}
        cancelled_, progress_, live_ = run.get("cancelled",cancelled), run.get("progress",progress), run.get("live",live)
        progress_({"phase":label})
        found,attempts = solve_route(terrain,start,goal,settings,deadline,cancelled_,progress_,candidate,stage,live_,
                                     corridor=corridor,h_field=h_field,incumbent=incumbent,memory=run.get("memory"))
        found,repairs = repair_loops(terrain,start,goal,settings,found,attempts,deadline,cancelled_,progress_,candidate,stage,live_,
                                     corridor=corridor,h_field=h_field,memory=run.get("memory"))
        return {"found":found,"repairs":repairs,"attempts":attempts,"solve":{"corridor":corridor,"h_field":h_field}}
    deadline = time.monotonic()+settings.time_limit_s
    width = max(INCUMBENT_BAND_M,3*max(terrain.dx,terrain.dy))
    for factor in INCUMBENT_WIDEN+(None,):
        band = corridor_mask(best_points.tolist(),shape,terrain.dx,terrain.dy,width*factor) & ~terrain.blocked if factor else None
        first = solved_in(band,deadline,label=f"incumbent: band of {width*factor:.0f} m" if factor else "incumbent: whole area")
        if usable(first["found"]) or first["found"].status in ("cancelled","memory_limit") or time.monotonic() >= deadline or cancelled():
            break
    if not usable(first["found"]):
        record.update(status=first["found"].status)
        return [first|{"corridor":None}], record
    upper = first["found"].metrics["objective_cost"]
    mask = screen.viable(f,upper,settings.max_cost_increase_pct)
    progress({"phase":"screening: corridors of the viable region"})
    corridors, info = screen.corridors(terrain,f,mask,settings.alternative_separation_m,settings.max_overlap_pct,
                                       screen.MAX_CORRIDORS if settings.alternatives else 1)
    relaxed = screen.SCREEN_SAFETY*float(f.forward[goal])
    record.update(info,status="screened",upper_bound=upper,relaxed_bound=relaxed,bound_ratio=relaxed/upper,screen_s=time.monotonic()-began,
                  viable_mask=mask)
    for c in corridors:
        stage(f"corridor {c['id']+1} of {len(corridors)} (screen)",c["points"])
    owner = next((c for c in corridors if screen.same_corridor(screen.route_shape(first["found"].metrics["points"],terrain),c,
                                                               settings.alternative_separation_m,settings.max_overlap_pct)),None)
    def solve_corridor(c,run=None):
        # Each corridor gets time_limit_s from its own start.
        deadline = time.monotonic()+settings.time_limit_s
        incumbent = first["found"].segments if c is owner and not first["repairs"] else None
        entry = solved_in(c["band"],deadline,incumbent,f"corridor {c['id']+1} of {len(corridors)}",run)
        stopped = (run or {}).get("cancelled",cancelled)
        if entry["found"].metrics is None and entry["found"].status=="corridor_exhausted" and time.monotonic() < deadline and not stopped():
            # The relaxed route ignores turns and the steep rule; give the lattice room around it.
            wider = c["band"] | (screen.route_buffer(c["points"],terrain,screen.band_width(terrain,settings.alternative_separation_m,4)) & ~terrain.blocked)
            entry = solved_in(wider,deadline,incumbent,f"corridor {c['id']+1} of {len(corridors)} (wider band)",run)
            entry["widened"] = True
        # Recorded before the owner's entry may become `first`, so parallel_corridors re-solves a memory-limited owner too.
        # A task that ends after the shared RSS trip may have skipped its wider band or loop repair: re-solved as well.
        limited = {"memory_limited":True} if entry["found"].status=="memory_limit" or memory_tripped(run) else {}
        if c is owner and not usable(entry["found"]):
            entry = first
        return entry|{"corridor":c}|limited
    workers = corridor_workers(settings,len(corridors))
    record["corridor_workers"] = workers
    if workers == 1:
        solved = []
        for c in corridors:
            if cancelled():
                break
            solved.append(solve_corridor(c))
    else:
        solved = parallel_corridors(corridors,solve_corridor,settings,workers,cancelled,progress,live)
    if owner is None or not any(e["corridor"] is owner for e in solved):
        # The incumbent lies outside every listed corridor, or the run stopped before its corridor was solved.
        solved.insert(0,first|{"corridor":owner})
    # Solved bands can converge on the same line (a widened band reaches a neighbour's); keep the cheapest
    # result of each corridor by the same overlap rule the screen uses.
    kept = []
    for e in sorted((e for e in solved if usable(e["found"])),key=lambda e:e["found"].metrics["objective_cost"]):
        shape_ = screen.route_shape(e["found"].metrics["points"],terrain)
        twin = next((k for k in kept if screen.same_corridor(shape_,k["shape"],settings.alternative_separation_m,settings.max_overlap_pct)),None)
        if twin is None:
            kept.append(e|{"shape":shape_})
        else:
            e["duplicate_of"] = twin["corridor"]["id"] if twin.get("corridor") else None
    record["corridor_results"] = [{"corridor_id":e["corridor"]["id"] if e.get("corridor") else None,
                                   "screen_bound":e["corridor"]["bound"] if e.get("corridor") else None,"status":e["found"].status,
                                   "cost":e["found"].metrics["objective_cost"] if e["found"].metrics else None,
                                   "self_crossings":e["found"].metrics["self_crossings"] if e["found"].metrics else None,
                                   "expanded":e["found"].expanded,"runtime_s":e["found"].runtime_s,"loop_repairs":e["repairs"],
                                   "widened":e.get("widened",False),"duplicate_of":e.get("duplicate_of"),
                                   "resolved_alone":e.get("resolved_alone")} for e in solved]
    solved = [e for e in solved if "duplicate_of" not in e]
    best = min((e for e in solved if usable(e["found"])),key=lambda e:e["found"].metrics["objective_cost"],default=None)
    if best is not None and not cancelled():
        progress({"phase":"proof: whole-area A* seeded with the best route"})
        proof = search(terrain,start,goal,settings.constraints,settings.weights,construction=settings.construction,
                       time_limit_s=settings.time_limit_s,memory_limit_mb=settings.memory_limit_mb,cancelled=cancelled,progress=progress,
                       candidate=candidate,live=live,incumbent=None if best["repairs"] else best["found"].segments)
        cost = best["found"].metrics["objective_cost"]
        record["proof"] = {"status":proof.status,"optimal":proof.optimal,"expanded":proof.expanded,"runtime_s":proof.runtime_s,
                           "lower_bound":proof.lower_bound,"cost":proof.metrics["objective_cost"] if proof.metrics else None}
        if proof.metrics is not None and proof.metrics["objective_cost"] < cost*(1-1e-9):
            if usable(proof):
                # A cheaper line: it improves the corridor it shares, or is one the screen missed.
                shape_ = screen.route_shape(proof.metrics["points"],terrain)
                twin = next((e for e in solved if usable(e["found"]) and screen.same_corridor(
                    shape_,screen.route_shape(e["found"].metrics["points"],terrain),settings.alternative_separation_m,settings.max_overlap_pct)),None)
                entry = {"found":proof,"repairs":0,"attempts":[{"phase":"proof","status":proof.status,"expanded":proof.expanded}],
                         "solve":{"h_field":h_field}|({"corridor":twin["solve"].get("corridor")} if twin else {})}
                if twin is not None:
                    record["proof"]["improved_corridor"] = twin["corridor"]["id"] if twin.get("corridor") else None
                    solved[solved.index(twin)] = entry|{"corridor":twin.get("corridor")}
                else:
                    record["missed_by_screen"] = True
                    solved.append(entry|{"corridor":None})
            else:
                record["proof"]["note"] = "the unrestricted optimum crosses itself"
        elif proof.optimal and not best["repairs"]:
            best["found"].optimal = True
    record["total_s"] = time.monotonic()-began
    return solved, record


def memory_tripped(run):
    """True when run (a parallel task's, parallel_tasks) has seen the shared RSS valve trip: whatever the task
    finished with may have been cut short by it, so it is re-done alone with the full limit."""
    return bool(run) and run["memory"]["memory_event"].is_set()


def worker_memory(settings, workers):
    """(memory pool, rss_limit_mb) of parallel tasks (corridors or refinement lanes): one MemoryPool of the full
    limit shared by their searches' own arrays (each edge-table pool still capped by its share, limit / workers),
    and the full limit for the process RSS."""
    return MemoryPool(settings.memory_limit_mb,settings.memory_limit_mb/workers), settings.memory_limit_mb


def parallel_tasks(items, solve, settings, workers, cancelled, progress, live, phase, name):
    """solve(item, run) for every item on `workers` threads (corridor_workers); returns (entries, memory_event):
    entries in item order, None for a task that never started.

    Each task builds edge tables on its share of the threads, settings.worker_count() // min(workers, tasks
    not yet finished), set when it starts and before each tile build (search's threads), so the last tasks
    running take over the threads the finished ones leave idle; their searches share worker_memory's pool (a
    search grows while all running searches' own arrays fit the limit), and an RSS trip sets memory_event,
    which stops every task with memory_limit.
    run = {"cancelled": also true after the trip or another task's failure, "memory": search's memory
    arguments and threads, "progress": with any phase replaced by phase(done tasks, running focus keys), "live": called
    only while this task's focus is the lowest running one (None without live), "focus": focus(key) sets
    what the task works on (default its index)}. A task that raises stops the others; the exception
    propagates once every thread has stopped (threads named name-…)."""
    lock, abort, memory_event = threading.Lock(), threading.Event(), threading.Event()
    state = {"running":{},"done":0,"left":len(items)}
    def threads():
        with lock:
            left = state["left"]
        return max(1,settings.worker_count()//max(1,min(workers,left)))
    pool, rss_mb = worker_memory(settings,workers)
    memory = {"memory_limit_mb":pool.limit_mb,"rss_limit_mb":rss_mb,"memory_event":memory_event,"memory_pool":pool,"threads":threads}
    stopped = lambda: cancelled() or abort.is_set() or memory_event.is_set()
    def status():
        with lock:
            done, running = state["done"], sorted(state["running"].values())
        return phase(done,running)
    def task(i, item):
        try:
            return started(i,item)
        finally:
            with lock:
                state["left"] -= 1
    def started(i, item):
        set_threads(threads())  # per Python thread in Numba
        if stopped():
            return None
        def focus(key):
            with lock:
                state["running"][i] = key
        def live_(visits, points):
            with lock:
                first = state["running"].get(i)==min(state["running"].values())
            if first:
                live(visits,points)
        focus(i)
        report = lambda info: progress(info|{"phase":status()} if "phase" in info else info)
        run = {"cancelled":stopped,"memory":memory,"progress":report,"live":live_ if live else None,"focus":focus}
        try:
            progress({"phase":status()})
            return solve(item,run)
        finally:
            with lock:
                del state["running"][i]
                state["done"] += 1
            progress({"phase":status()})
    with ThreadPoolExecutor(max_workers=workers,thread_name_prefix=name) as pool:
        futures = [pool.submit(task,i,item) for i,item in enumerate(items)]
        try:
            wait(futures,return_when=FIRST_EXCEPTION)
            failed = next((f for f in futures if f.done() and not f.cancelled() and f.exception()),None)
            if failed is not None:
                failed.result()  # raises it
            return [f.result() for f in futures], memory_event
        except BaseException:
            abort.set()
            for f in futures:
                f.cancel()
            raise


def parallel_corridors(corridors, solve_corridor, settings, workers, cancelled, progress, live):
    """solve_corridor(c, run) for every corridor on `workers` threads (parallel_tasks); entries in corridor order.

    The live view follows the lowest-numbered running corridor. Afterwards, in corridor order, every
    corridor whose search ended memory_limit, or that the RSS trip kept from starting, is re-solved
    alone with the full memory_limit_mb and a fresh time_limit_s (resolved_alone: "memory_limit" or
    "not_started"), as a serial run would have searched it. Only a cancel drops corridors.
    """
    entries, memory_event = parallel_tasks(corridors,solve_corridor,settings,workers,cancelled,progress,live,
                                           lambda done,running: f"corridors: {done}/{len(corridors)} solved, {len(running)} running","corridor")
    for i,(c,entry) in enumerate(zip(corridors,entries)):
        if cancelled():
            break
        if entry is None and not memory_event.is_set():
            continue  # never started: cancelled
        if entry is None or entry.get("memory_limited"):
            progress({"phase":f"corridor {c['id']+1} of {len(corridors)}: re-solved alone after the memory limit"})
            entries[i] = solve_corridor(c)|{"resolved_alone":"not_started" if entry is None else "memory_limit"}
    return [e for e in entries if e is not None]


def exit_bound(terrain, start, goal, weights, margin=0., max_grade_pct=math.inf):
    """Lower bound on the cost of any route that leaves the searched rectangle.

    A route touching the boundary is at least as long as the shortest start-boundary-goal path
    (by reflection, clamped to each side); terrain.lower_bound turns that length and the net rise
    into a bound on its cost. If this bound exceeds a proven optimum, enlarging the search area
    cannot produce a cheaper route. margin evaluates a rectangle grown on every side.
    """
    rows, cols = terrain.elevation.shape
    s, g = np.array([start[1]*terrain.dx+margin,start[0]*terrain.dy+margin]), np.array([goal[1]*terrain.dx+margin,goal[0]*terrain.dy+margin])
    extent = ((cols-1)*terrain.dx+2*margin,(rows-1)*terrain.dy+2*margin)
    bound = math.inf
    for axis in (0,1):
        other = 1-axis
        for value in (0.,extent[axis]):
            mirrored = g.copy(); mirrored[axis] = 2*value-g[axis]
            step = mirrored[axis]-s[axis]
            t = (value-s[axis])/step if step else 0.
            point = np.empty(2); point[axis] = value
            point[other] = min(max(s[other]+t*(mirrored[other]-s[other]),0.),extent[other])
            bound = min(bound,float(np.linalg.norm(point-s)+np.linalg.norm(g-point)))
    rise = float(terrain.elevation[goal])-float(terrain.elevation[start])
    return lower_bound(bound,rise,weights.grade,weights.ascent,weights.descent,max_grade_pct,terrain.walk.minimum if terrain.walk else 0.)


def proving_margin(terrain, start, goal, weights, cost):
    """Smallest growth on every side for which exit_bound reaches cost (bisection; bound is monotone)."""
    low, high = 0., max(1.,cost)
    if exit_bound(terrain,start,goal,weights)>=cost:
        return 0.
    for _ in range(50):
        middle = (low+high)/2
        low, high = (low,middle) if exit_bound(terrain,start,goal,weights,middle)>=cost else (middle,high)
    return high


def edge_distance(points, terrain):
    points = np.asarray(points,float)
    rows, cols = terrain.elevation.shape
    return float(min(points[:,0].min(),points[:,1].min(),(cols-1)*terrain.dx-points[:,0].max(),(rows-1)*terrain.dy-points[:,1].max()))


def cost_terms(metrics, weights):
    """The route cost split into its length and each weighted penalty (equivalent metres)."""
    return {"distance":metrics.get("weighted_distance_m", metrics["distance_m"]),"grade":weights.grade*metrics.get("charged_grade_exposure_m", metrics["grade_exposure_m"]),"ascent":weights.ascent*metrics.get("charged_ascent_m", metrics["ascent_m"]),
            "descent":weights.descent*metrics.get("charged_descent_m", metrics["descent_m"]),"side_slope":weights.side_slope*metrics["side_exposure_m"],
            "curvature":weights.curvature*metrics["curvature_rad"],"stream_crossing":weights.stream_crossing*metrics["stream_crossings"]}


@dataclass
class Piece:
    """A stretch of a route searched on one raster; consecutive pieces share their junction vertex."""
    terrain: Terrain
    metadata: dict
    start: tuple
    goal: tuple
    segments: list
    dataset: str = ""
    native_m: float = 0.
    resolution_m: float = 0.
    refined: bool = False
    # Grid it was searched on: "coarse" (pass 1), "intermediate" (the cascade's mosaic of all tiers) or "fine" (one tier alone).
    grid: str = "coarse"
    seam_slope_diff_pct: float | None = None
    # Steep state (steep, recovery) the piece was searched from; combine chains the actual states.
    start_state: tuple = (0, 0)


def frame_offset(meta_from, meta_to):
    """Shift from one grid's local metres to another's (same CRS and grid scale factor)."""
    a = Affine(*meta_from["transform"])*(.5,.5)
    b = Affine(*meta_to["transform"])*(.5,.5)
    k = meta_to.get("grid_scale_factor",1.)
    return np.array([(a[0]-b[0])/k,(b[1]-a[1])/k])


ADDITIVE = ("distance_m","ascent_m","descent_m","side_exposure_m","grade_exposure_m","curvature_rad","stream_crossings")


def combine(pieces, settings, frame):
    """Validate each piece and join them: sums, maxima, one profile, self-crossings in frame metres.

    A junction's elevation step counts as ascent or descent and is charged like any climb, so the
    composite cost is the sum of the piece costs plus those terms.
    """
    parts, state = [], (0, 0)
    for p in pieces:
        # Each piece continues from the steep state the previous one ended in.
        parts.append(validate_route(p.terrain,p.segments,p.start,p.goal,settings.constraints,settings.weights,tuple(state)))
        state = parts[-1]["end_state"]
    metrics = {k:sum(m[k] for m in parts) for k in ADDITIVE}
    cost = sum(m["objective_cost"] for m in parts)
    w = settings.weights
    profile, frame_points, seams, coordinates, crossings = [], [], [], [], []
    along = 0.
    for i,(piece,m) in enumerate(zip(pieces,parts)):
        road_walking.accumulate(metrics,m,along)
        coords = to_wgs84(m["points"],piece.metadata)
        points = np.asarray(m["points"],float)+frame_offset(piece.metadata,frame)
        samples = [[d+along,z,g] for d,z,g in m["profile"]]
        step = 0.
        if i:
            step = samples[0][1]-profile[-1][1]
            metrics["ascent_m"] += max(step,0.); metrics["descent_m"] += max(-step,0.)
            factor = 1.
            if "surface_segments" in metrics:
                left = parts[i-1].get("surface_segments", [])
                right = m.get("surface_segments", [])
                if left and right and left[-1]["id"] == right[0]["id"]:
                    factor = max(left[-1]["elevation_factor"],right[0]["elevation_factor"])
                metrics["charged_ascent_m"] += factor*max(step,0.)
                metrics["charged_descent_m"] += factor*max(-step,0.)
            cost += factor*(w.ascent*max(step,0.)+w.descent*max(-step,0.))
            samples, points = samples[1:], points[1:]
        seams.append(step)
        coordinates.append(coords)
        profile += samples
        frame_points += points.tolist()
        crossings += to_wgs84(m["crossing_points"],piece.metadata) if m["crossing_points"] else []
        along += m["distance_m"]
    radii = [m["min_turn_radius_m"] for m in parts if m["min_turn_radius_m"] is not None]
    distances = np.diff([p[0] for p in profile]) if len(profile)>1 else np.array([])
    grades = np.array([p[2] for p in profile[1:]])/100
    loops = self_crossings(frame_points)
    metrics.update(max_grade_pct=max(m["max_grade_pct"] for m in parts),max_side_slope_pct=max(m["max_side_slope_pct"] for m in parts),
                   max_steep_m=max(m["max_steep_m"] for m in parts),min_turn_radius_m=min(radii) if radii else None,
                   steep_sections=steep_sections(distances,grades,settings.constraints),self_crossings=len(loops),profile=profile)
    if "surface_segments" in metrics:
        metrics["elevation_cost_saved_m"] = sum(getattr(w,k)*(metrics[v]-metrics["charged_"+v])
            for k,v in (("ascent","ascent_m"),("descent","descent_m"),("grade","grade_exposure_m")))
    return metrics,cost,coordinates,crossings,loops,seams,frame_points


def describe_route(pieces, settings, frame=None):
    """Validate geometry (one piece or several), export it, and check the export independently."""
    pieces = [pieces] if isinstance(pieces,Piece) else pieces
    frame = frame or pieces[0].metadata
    metrics,cost,per_piece,crossings,loops,seams,_ = combine(pieces,settings,frame)
    coordinates = per_piece[0]+[p for coords in per_piece[1:] for p in coords[1:]]
    errors = validation.check_route([{"coordinates":coords,"elevation":p.terrain.elevation,"blocked":p.terrain.blocked,"metadata":p.metadata,
                                      "source":p.terrain.source,"lidar":p.terrain.lidar,"walk":p.terrain.walk} for p,coords in zip(pieces,per_piece)],settings,metrics)
    # "profile": the hard limits this geometry was validated against.
    route = {"id":cache_key([[round(v,8) for v in p] for p in coordinates])[:12],"profile":settings.profile,"validated":not errors,"coordinates":coordinates,
             "crossings":crossings,"self_crossings":to_wgs84(loops,frame) if loops else [],"metrics":metrics,
             "cost":cost,"cost_terms":cost_terms(metrics,settings.weights)}
    along, summary = 0., []
    for piece,step,coords in zip(pieces,seams,per_piece):
        length = sum(float(np.linalg.norm(np.diff(s.points,axis=0),axis=1).sum()) for s in piece.segments)
        summary.append({"from_m":along,"to_m":along+length,"dataset":piece.dataset,"native_m":piece.native_m,"resolution_m":piece.resolution_m,
                        "refined":piece.refined,"grid":piece.grid,"seam_step_m":step,"seam_slope_diff_pct":piece.seam_slope_diff_pct})
        along += length
    route["pieces"] = summary
    if errors:
        route["validation_errors"] = errors
    return route


def tier_summary(terrain, metadata, points):
    """Datasets under a coarse route's vertices: labels (finest first) and the coarse class spacing."""
    tiers = metadata.get("tiers") or []
    if terrain.datasets is None or not tiers:
        present = metadata.get("tiers_present") or []
        return ", ".join(tiers[i]["label"] for i in present if i < len(tiers)) or "elevation"
    found = sorted({int(terrain.datasets[terrain.cell(p)]) for p in points} - {-1}, key=lambda i:tiers[i]["native_m"])
    return ", ".join(tiers[i]["label"] for i in found) or "elevation"


def sampling_note(route):
    """'Elevation sampling varies along the route: …' when pieces differ in spacing, the one spacing otherwise; None without pieces."""
    pieces = route.get("pieces") or []
    if not pieces:
        return None
    if len({p["resolution_m"] for p in pieces}) < 2:
        return f"Elevation sampling is {pieces[0]['resolution_m']:g} m; finer output geometry does not create finer terrain information."
    totals = {}
    for p in pieces:
        key = (p["resolution_m"],p["dataset"])
        totals[key] = totals.get(key,0.)+p["to_m"]-p["from_m"]
    parts = [f"{length/1000:.1f} km at {res:.3g} m ({label})" for (res,label),length in sorted(totals.items())]
    return "Elevation sampling varies along the route: "+", ".join(parts)+"."


def nice_resolution(value, native=0.):
    """Smallest offered grid spacing at or above value and the native data pixel."""
    value = max(value,native)
    return next((r for r in NICE_RESOLUTIONS_M if r >= value-1e-9),math.ceil(value))


def memory_recommendation(settings, native=0.):
    """Resolution whose prepared raster fits the memory preflight in prepare_dem."""
    _,bounds,_ = search_bounds(settings)
    area = (bounds[2]-bounds[0])*(bounds[3]-bounds[1])
    cells = settings.memory_limit_mb*1024**2*.6/32
    return {"resolution_m":nice_resolution(1.1*math.sqrt(area/cells),native),"buffer_m":settings.buffer_m,"estimate":True,
            "reason":"the elevation raster does not fit the memory budget at this resolution"}


def budget_recommendation(settings, record, cost, h0, extent, native=0.):
    """Resolution and buffer that should let an unfinished route search finish within its budget.

    A* progress is estimated from how far the lower bound has climbed from the straight-line
    distance h0 towards the incumbent cost (0.25 when no candidate exists). Work is assumed
    proportional to the number of cells, (W+2b)(H+2b)/resolution^2, where W x H is the endpoint box.
    The buffer shrinks first (only when the area was proven sufficient), then resolution coarsens.
    """
    expanded, runtime = record.get("expanded") or 0, record.get("runtime_s") or 0
    if not expanded or not runtime:
        return None
    bound = record.get("lower_bound")
    progress = .25
    if cost is not None and bound is not None and cost > h0:
        progress = min(max((bound-h0)/(cost-h0),.05),1.)
    needed = expanded/progress
    capacity = expanded/runtime*settings.time_limit_s
    if record.get("status")=="memory_limit" and record.get("peak_memory_mb"):
        capacity = min(capacity,expanded*settings.memory_limit_mb/record["peak_memory_mb"])
    factor = max(1.5*needed/capacity,1.5)
    width,height = extent
    buffer = settings.buffer_m
    if not settings.bounds and record.get("area_sufficient") and record.get("edge_distance_m") is not None:
        buffer = max(settings.auto_buffer_min_m,math.ceil((settings.buffer_m-record["edge_distance_m"]/2)/100)*100)
        buffer = min(buffer,settings.buffer_m)
        factor /= (width+2*settings.buffer_m)*(height+2*settings.buffer_m)/((width+2*buffer)*(height+2*buffer))
    resolution = settings.resolution_m if factor <= 1 else nice_resolution(settings.resolution_m*math.sqrt(factor),native)
    if resolution == settings.resolution_m and factor > 1:
        resolution = nice_resolution(settings.resolution_m*1.01,native)
    return {"resolution_m":resolution,"buffer_m":buffer,"estimate":True,
            "reason":f"the search stopped at {record.get('status')} "+("with its proof nearly complete" if progress >= .95 else
                                                                      f"after an estimated {progress*100:.0f}% of the search")}


def _passes(segments, point, tol=1e-4):
    """Runs of consecutive segment indices whose geometry passes through point (one run per pass)."""
    point = np.asarray(point,float)
    hits = []
    for i,segment in enumerate(segments):
        a, b = segment.points[:-1], segment.points[1:]
        d = b-a
        t = np.clip(np.einsum("ij,ij->i",point-a,d)/np.maximum(np.einsum("ij,ij->i",d,d),1e-18),0,1)
        if np.min(np.linalg.norm(a+t[:,None]*d-point,axis=1)) <= tol:
            hits.append(i)
    runs = []
    for i in hits:
        if runs and i == runs[-1][-1]+1:
            runs[-1].append(i)
        else:
            runs.append([i])
    return runs


def repair_loops(terrain, start, goal, settings, found, attempts, deadline, cancelled, progress, candidate, stage=lambda label,points:None, live=None, **solve):
    """Branch and bound on self-crossings by forbidding the primitives of one pass.

    Exact non-crossing is path-dependent and cannot be part of the A* state. For a route's first
    crossing, one branch forbids the primitives of the earlier pass through it and the other those
    of the later pass (search-only: the terrain stays open, so narrow passages survive). Branches
    are re-solved cheapest parent first, up to MAX_LOOP_REPAIRS re-solves within the route's
    deadline; a branch whose parent costs at least the best non-crossing route found is pruned.
    A repaired route is optimal only for the restricted graph, so it never claims optimality.
    solve (corridor, h_field) is passed to every re-solve.
    """
    if found.metrics is None or not found.metrics["self_crossings"]:
        return found, 0
    heap, serial, best, repairs = [(found.metrics["objective_cost"],0,frozenset(),found)], 1, None, 0
    while heap and repairs < MAX_LOOP_REPAIRS and time.monotonic() < deadline and not cancelled():
        cost,_,forbidden,result = heapq.heappop(heap)
        if best is not None and cost >= best.metrics["objective_cost"]:
            break
        keys = primitive_keys(terrain,result.segments,settings.constraints,settings.construction)
        # Branch on the first crossing: forbid its earlier or its later pass. With many crossings (a retraced
        # leg touches at every sample) two more branches forbid that pass at every crossing at once.
        points = result.metrics["self_crossing_points"]
        branches = []
        for group in ([points[:1]]+([points] if len(points) > BULK_CROSSINGS else [])):
            for pick in (0,-1):
                chosen = frozenset(keys[i] for point in group for runs in [_passes(result.segments,point)] if runs for i in runs[pick])
                if chosen and chosen not in branches:
                    branches.append(chosen)
        branches.sort(key=len,reverse=True)  # the bulk branches first
        stage(f"self-crossing route before repair {repairs+1}",result.metrics["points"])
        for branch in branches:
            if repairs >= MAX_LOOP_REPAIRS or time.monotonic() >= deadline or cancelled():
                break
            repairs += 1
            progress({"phase":"removing self-crossing","repair":repairs})
            child,more = solve_route(terrain,start,goal,settings,deadline,cancelled,progress,candidate,stage,live,forbid=forbidden|branch,**solve)
            attempts += [a|{"loop_repair":repairs} for a in more]
            if child.metrics is None:
                continue
            if not child.metrics["self_crossings"]:
                if best is None or child.metrics["objective_cost"] < best.metrics["objective_cost"]:
                    best = child
            else:
                heapq.heappush(heap,(child.metrics["objective_cost"],serial,forbidden|branch,child))
                serial += 1
    if best is None:
        return found, repairs
    best.optimal = False
    return best, repairs


# --- Variable resolution: re-search stretches on finer data ------------------------------
# Transition vertices are looked for within this distance of a fine stretch's ends (metres).
REFINE_SEARCH_M = 500
# Fine stretches are cut into pieces of about this length at vertices where the datasets agree (metres).
REFINE_PIECE_M = 500
# Times pass 1 is re-solved around a stretch the finer data show infeasible.
MAX_REFINE_RETRIES = 2
# Piece corridor half-widths, in corridor_width_m; the fine window's margin is the largest, so none exceeds it.
REFINE_CORRIDOR_MULTIPLIERS = (1, 2)
# Without a valid coarse line, a weighted search (this share of the time, this heuristic weight) seeds the exact one.
REFINE_SEED_SHARE = .3
REFINE_SEED_WEIGHT = 3
# Search outcomes after which a wider corridor cannot help.
REFINE_STOP_STATUSES = ("time_limit", "memory_limit", "cancelled")
# A piece without a route to start from first checks that any lattice route joins its ends in the corridor
# (search.reachable: no costs, no steep rule); when none does, that corridor is exhausted at once (E4b). The check
# gets at most REFINE_REACH_SHARE of the piece's time left, so the searches keep the rest when it gives no verdict.
REFINE_REACH_CHECK = True
REFINE_REACH_SHARE = .5
# After a stretch's pieces, each rejected piece (rejects) with a refined neighbour in the stretch is searched once more
# merged with up to REFINE_MERGE_NEIGHBOURS pieces on either side (no more than REFINE_MERGE_SPAN_M beyond it on each
# side), between the stretch's existing cut vertices further out, replacing them only when it refines (E8b). 0: off.
REFINE_MERGE_NEIGHBOURS = 2
REFINE_MERGE_SPAN_M = 1000
# Status of a piece left at the coarse spacing although the fine data show its coarse line breaking a limit.
KEPT_BREAKS = "kept coarse (breaks limit on finer data)"
# coarse_line_on_fine_data of a coarse line that holds on the fine data but ends where no continuation is safe; not a limit break.
WORSE_STATE = "arrives in a worse steep state"


def coarse_line_breaks(outcome):
    """True when a piece's coarse line broke a limit on the fine data (InvalidRoute), not merely its steep state."""
    return outcome.get("coarse_line_on_fine_data") not in ("valid",WORSE_STATE,None)


def rejects(piece):
    """True when the finer data reject a piece record: its coarse line breaks a limit there, or no fine route exists."""
    return piece.get("status") in (KEPT_BREAKS,"infeasible","corridor_exhausted")


def route_vertices(terrain, segments, limits, start_state=(0, 0)):
    """Segment-boundary vertices: local points, headings, along distance, and steep state (steep, recovery)."""
    points = [segments[0].points[0]]+[s.points[-1] for s in segments]
    headings = [segments[0].headings[0]]+[s.headings[-1] for s in segments]
    along, states = [0.], [tuple(start_state)]
    steep, recovery = start_state
    for segment in segments:
        m = evaluate_segment(terrain,segment,limits)
        steep,recovery,_ = advance_steep(m,limits,steep,recovery)
        along.append(along[-1]+m["distance_m"]); states.append((steep,recovery))
    return np.asarray(points,float),headings,np.asarray(along),states


def route_tiers(terrain, segments):
    """Cells and dataset (mosaic tier) index, -1 when unknown, of a route's segment-boundary vertices."""
    points = [segments[0].points[0]]+[s.points[-1] for s in segments]
    cells = [terrain.cell(p) for p in points]
    return cells, [int(terrain.datasets[c]) if terrain.datasets is not None else -1 for c in cells]


def majority_native(metadata, tier_at, default):
    """Native spacing of the dataset under most of the given vertices (default when none is known)."""
    present = [t for t in tier_at if t >= 0]
    return metadata["tiers"][max(sorted(set(present)),key=present.count)]["native_m"] if present else default


def refinable_tiers(metadata, settings):
    """{tier index: n} for datasets under the coarse grid that are at least 2x finer (n = coarse/fine cells)."""
    coarse = metadata["resolution_m"]
    found = {}
    for tier in metadata.get("tiers") or []:
        if tier["index"] in (metadata.get("tiers_present") or []):
            n = int(math.floor(coarse/max(tier["native_m"],settings.refine_resolution_min_m)+1e-9))
            if n >= 2:
                found[tier["index"]] = n
    return found


def fine_window(points_proj, metadata, n, margin):
    """Window bounds and spacing of a fine grid whose cell centres include every coarse cell centre."""
    t = Affine(*metadata["transform"])
    coarse = abs(t.a)
    fine = coarse/n
    offset = fine/2 if n % 2 == 0 else 0.
    x0, y0 = t.c+offset, t.f-offset
    left = x0+math.floor((points_proj[:,0].min()-margin-x0)/fine)*fine
    right = x0+math.ceil((points_proj[:,0].max()+margin-x0)/fine)*fine
    top = y0-math.floor((y0-points_proj[:,1].max()-margin)/fine)*fine
    bottom = y0-math.ceil((y0-points_proj[:,1].min()+margin)/fine)*fine
    meta_bounds = metadata["bounds"]
    # Stay inside the search area (whole fine cells, same alignment).
    left = max(left,x0+math.ceil((meta_bounds[0]-x0)/fine-1e-9)*fine)
    right = min(right,x0+math.floor((meta_bounds[2]-x0)/fine+1e-9)*fine)
    top = min(top,y0-math.ceil((y0-meta_bounds[3])/fine-1e-9)*fine)
    bottom = max(bottom,y0-math.floor((y0-meta_bounds[1])/fine+1e-9)*fine)
    return (left,bottom,right,top),fine


def _to_proj(points, metadata):
    t = Affine(*metadata["transform"])
    origin = t*(.5,.5)
    k = metadata.get("grid_scale_factor",1.)
    points = np.asarray(points,float)
    return np.column_stack([origin[0]+points[:,0]*k,origin[1]-points[:,1]*k])


def _polyline_at(points, along, s):
    """Point at along-distance s on a polyline (clamped)."""
    s = min(max(s,0.),along[-1])
    i = int(np.searchsorted(along,s,side="right"))-1
    i = min(max(i,0),len(points)-2)
    span = along[i+1]-along[i]
    t = 0. if span<=0 else (s-along[i])/span
    return points[i]+t*(points[i+1]-points[i])


def _agreement(vertex, s, fine, offset, coarse, line, line_along, step):
    """(height difference, grade difference %) between coarse and fine data at a vertex; None if unsampled."""
    try:
        zc = coarse.sample(vertex[None])[0][0]
        zf = fine.sample((vertex+offset)[None])[0][0]
        diff = 0.
        for direction in (-1,1):
            q = _polyline_at(line,line_along,s+direction*step)
            length = float(np.linalg.norm(q-vertex))
            if length < 1e-6:
                continue
            gc = (coarse.sample(q[None])[0][0]-zc)/length
            gf = (fine.sample((q+offset)[None])[0][0]-zf)/length
            diff = max(diff,abs(gc-gf)*100)
    except InvalidRoute:
        return None
    return abs(float(zf-zc)),diff


def refine_route(coarse, settings, segments, layers, deadline, cancelled, progress, stage, live_for, checkpoint, h_field=None):
    """Pass 2: re-search each stretch of the coarse route that lies on finer data, on that data alone.

    coarse = {"terrain", "metadata", "start", "goal", "native_m"} (and "refined": True when that grid is
    itself a re-search, the cascade's intermediate grid). Stretches are runs of
    route vertices whose coarse cell came from a refinable tier. Each is entered and left at
    transition vertices inside the fine data where the two grids agree in height
    (seam_tolerance_m) and along-route grade (seam_slope_tolerance_pct). Headings are fixed at both
    ends so tangents stay continuous; a piece starts from the coarse route's steep state and must
    arrive in one no worse, so the rest of the route stays valid. A piece is accepted when the
    composite route passes describe_route; otherwise the coarse stretch is kept. With more than one
    piece and corridor_workers > 1 a stretch's pieces are searched at once against the coarse route
    (parallel_pieces) and merged in order (merge_pieces); workers = 1 runs them one after another.
    Returns (pieces, records, warnings).
    """
    terrain, metadata = coarse["terrain"], coarse["metadata"]
    limits, weights = settings.constraints, settings.weights
    tiers = refinable_tiers(metadata,settings)
    points, headings, along, states = route_vertices(terrain,segments,limits)
    last = len(points)-1
    line = np.concatenate([segments[0].points[:1]]+[s.points[1:] for s in segments])
    line_along = np.r_[0,np.cumsum(np.linalg.norm(np.diff(line,axis=0),axis=1))]
    cells, tier_at = route_tiers(terrain,segments)
    coarse_step = terrain.dx
    inside = {t:distance_transform_edt(np.asarray(terrain.datasets)==t)*terrain.dx for t in set(tier_at) if t in tiers} if terrain.datasets is not None else {}
    def coarse_piece(i, j):
        return Piece(terrain,metadata,cells[i],cells[j],segments[i:j],dataset=tier_summary(terrain,metadata,points[i:j+1]),
                     native_m=majority_native(metadata,tier_at[i:j+1],coarse["native_m"]),resolution_m=metadata["resolution_m"],
                     refined=coarse.get("refined",False),grid="intermediate" if coarse.get("refined") else "coarse")
    def compose(accepted, cursor, extra=(), tail=True):
        """accepted pieces (ending at vertex cursor), then extra (entry, piece, exit) in route order with coarse gaps, then the coarse rest."""
        pieces = list(accepted)
        position = cursor
        for entry,piece,exit_ in sorted(extra,key=lambda t:t[0]):
            if entry > position:
                pieces.append(coarse_piece(position,entry))
            pieces.append(piece); position = exit_
        if tail and position < last:
            pieces.append(coarse_piece(position,last))
        return pieces
    # Runs of vertices on one refinable tier.
    runs, i = [], 0
    while i <= last:
        t = tier_at[i]
        j = i
        while j+1 <= last and tier_at[j+1]==t:
            j += 1
        if t in tiers and j > i:
            runs.append((t,i,j))
        i = j+1
    records, warnings_, accepted, cursor = [], [], [], 0
    total = sum(along[b]-along[a] for _,a,b in runs) or 1.
    remaining_length = total
    for tier,a,b in runs:
        info = metadata["tiers"][tier]
        n = tiers[tier]
        km = f"{along[a]/1000:.2f}–{along[b]/1000:.2f} km"
        record = {"from_m":float(along[a]),"to_m":float(along[b]),"dataset":info["label"],"native_m":info["native_m"],"status":"kept coarse"}
        records.append(record)
        if cancelled() or time.monotonic() >= deadline:
            # Unknown, not accepted: the finer data were never compared with this stretch (refine_score).
            record.update(unmeasured=True,reason="refinement time ran out before the stretch was checked")
            warnings_.append(f"{info['label']} stretch at {km} kept at {metadata['resolution_m']:g} m: {record['reason']}.")
            continue
        def inside_ok(j):
            return tier in inside and inside[tier][cells[j]] >= coarse_step-1e-9
        entries = [a] if a==0 else [j for j in range(a,b+1) if along[j]-along[a] <= REFINE_SEARCH_M and inside_ok(j)]
        exits = [last] if b==last else [j for j in range(b,a-1,-1) if along[b]-along[j] <= REFINE_SEARCH_M and inside_ok(j)]
        if not entries or not exits or max(exits) <= min(entries):
            record["reason"] = "no route vertex at least one cell inside the finer data near the stretch ends"
            warnings_.append(f"{info['label']} stretch at {km} kept at {metadata['resolution_m']:g} m: {record['reason']}.")
            continue
        progress({"phase":f"refining {info['label']} stretch {km}"})
        # The widest piece corridor (a half-width) fits inside the window.
        margin = max(REFINE_CORRIDOR_MULTIPLIERS)*settings.corridor_width_m*metadata.get("grid_scale_factor",1.)
        span = points[min(entries):max(exits)+1]
        try:
            bounds,fine_res = fine_window(_to_proj(span,metadata),metadata,n,margin)
            window = {"bounds":bounds,"resolution_m":fine_res,"grid_scale_factor":metadata["grid_scale_factor"]}
            dem,meta_f,_,src = prepare_dem(settings,cancelled,window=window,tiers=[info["key"]])
        except MemoryError:
            record["reason"] = "the fine grid does not fit the memory budget"
            warnings_.append(f"{info['label']} stretch at {km} kept at {metadata['resolution_m']:g} m: {record['reason']}.")
            continue
        fine_terrain = terrain_with_layers(dem,meta_f,layers,src,settings.search_polygon,settings)
        offset = frame_offset(metadata,meta_f)
        fine_h = upsample_field(h_field,terrain,fine_terrain,offset) if h_field is not None else None
        def choose(candidates):
            for j in candidates:
                check = _agreement(points[j],along[j],fine_terrain,offset,terrain,line,line_along,coarse_step)
                if check and check[0] <= settings.seam_tolerance_m and check[1] <= settings.seam_slope_tolerance_pct:
                    return j,check
            return None,None
        entry,entry_check = (a,(0.,0.)) if a==0 else choose(entries)
        exit_,exit_check = (last,(0.,0.)) if b==last else choose(exits)
        record.update(transition_steps_m=[c[0] if c else None for c in (entry_check,exit_check)],
                      transition_slope_diff_pct=[c[1] if c else None for c in (entry_check,exit_check)])
        if entry is None or exit_ is None or exit_ <= entry:
            # Never compared with the finer data either (refine_score counts it with the unmeasured stretches).
            record["no_transition"] = True
            record["reason"] = f"no transition point within {settings.seam_tolerance_m:g} m / {settings.seam_slope_tolerance_pct:g}% agreement"
            warnings_.append(f"{info['label']} stretch at {km} kept at {metadata['resolution_m']:g} m: {record['reason']}.")
            continue
        # Cut the stretch into pieces of about REFINE_PIECE_M at vertices where the datasets agree, so
        # each fine search stays small and a piece that fails keeps only itself at the coarse spacing.
        checks = {entry:entry_check,exit_:exit_check}
        cuts = [entry]
        spacing = (along[exit_]-along[entry])/math.ceil((along[exit_]-along[entry])/REFINE_PIECE_M-1e-9)
        for j in range(entry+1,exit_):
            if along[j]-along[cuts[-1]] >= spacing and along[exit_]-along[j] >= spacing/2 and inside_ok(j):
                check = _agreement(points[j],along[j],fine_terrain,offset,terrain,line,line_along,coarse_step)
                if check and check[0] <= settings.seam_tolerance_m and check[1] <= settings.seam_slope_tolerance_pct:
                    cuts.append(j); checks[j] = check
        cuts.append(exit_)
        record.update(from_m=float(along[entry]),to_m=float(along[exit_]),resolution_m=fine_res,pieces=[])
        new, cut_short = [], False
        def search_piece(u, v, budget, new_, run=None):
            return _search_piece(u,v,points,headings,states,line,line_along,along,last,fine_terrain,meta_f,offset,settings,limits,weights,
                                 accepted,new_,cursor,compose,segments,metadata,budget,cancelled,progress,live_for,info,fine_res,fine_h,run)
        def keep(u, v, outcome):
            piece_record = {k:v_ for k,v_ in outcome.items() if k!="piece"}
            if outcome["status"]!="refined" and coarse_line_breaks(outcome):
                piece_record.update(search_status=outcome["status"],status=KEPT_BREAKS)
            record["pieces"].append(piece_record)
            if outcome.get("piece") is None:
                return
            outcome["piece"].seam_slope_diff_pct = max(checks[u][1],checks[v][1])
            new.append((u,outcome["piece"],v))
            stage(f"{info['label']} piece {along[u]/1000:.2f}–{along[v]/1000:.2f} km at {fine_res:.3g} m",
                  to_wgs84([p for s in outcome["piece"].segments for p in s.points[::4]],meta_f))
        pairs = list(zip(cuts[:-1],cuts[1:]))
        workers = corridor_workers(settings,len(pairs))
        if workers == 1:
            for u,v in pairs:
                if cancelled() or time.monotonic() >= deadline:
                    cut_short = True
                    break
                share = (along[v]-along[u])/max(remaining_length,1e-9)
                budget = max(0.,deadline-time.monotonic())*min(share,1.)
                remaining_length = max(remaining_length-(along[v]-along[u]),1e-9)
                keep(u,v,search_piece(u,v,budget,new))
        else:
            # The stretch gets its serial share of the time left; the pieces run at once, each against the
            # coarse route only, then are merged in order (merge_pieces).
            length = along[exit_]-along[entry]
            stretch_end = time.monotonic()+max(0.,deadline-time.monotonic())*min(length/max(remaining_length,1e-9),1.)
            remaining_length = max(remaining_length-length,1e-9)
            record["piece_workers"] = workers
            outcomes = parallel_pieces(pairs,[along[v]-along[u] for u,v in pairs],search_piece,settings,workers,deadline,stretch_end,cancelled,
                                       progress,live_for(fine_terrain,meta_f),f"refining {info['label']} stretch {km}",later_m=remaining_length)
            cut_short = merge_pieces(pairs,outcomes,search_piece,keep,lambda u,piece,v: compose(accepted,cursor,new+[(u,piece,v)]),
                                     new,settings,metadata,stretch_end,cancelled)
        if REFINE_MERGE_NEIGHBOURS and not cut_short:
            merge_rejected(record,pairs,new,checks,search_piece,along,deadline,remaining_length,cancelled,progress,
                           lambda u,v,piece: stage(f"{info['label']} merged piece {along[u]/1000:.2f}–{along[v]/1000:.2f} km at {fine_res:.3g} m",
                                                   to_wgs84([p for s in piece.segments for p in s.points[::4]],meta_f)))
        failed = [o for o in record["pieces"] if o.get("status")!="refined"]
        if cut_short:
            record["unmeasured"] = True
        if new:
            record["status"] = "refined" if not failed else "partly refined"
            accepted = compose(accepted,cursor,new,tail=False)
            cursor = new[-1][2]
            checkpoint(compose(accepted,cursor))
        else:
            record["status"] = "infeasible on finer data" if any(map(rejects,failed)) else "kept coarse"
        if failed or cut_short:
            reasons = sorted({o.get("reason") or o.get("status") for o in failed})
            if cut_short:
                reasons.append("refinement time ran out before every piece was checked")
            record["reason"] = "; ".join(reasons)
            done = f": {len(new)} of {len(cuts)-1} pieces refined, the rest" if new else ""
            warnings_.append(f"{info['label']} stretch at {km}{done} kept at {metadata['resolution_m']:g} m: {record['reason']}.")
    return compose(accepted,cursor),records,warnings_


def fine_gate(terrain, metadata, settings, layers, blocked, cancelled=lambda:False):
    """Do the finer data join each blocking stretch of a coarse line (screen.blockage) under the requested limits?

    A stretch is on fine data when every cell from its entry to its exit came from one refinable tier
    (refinable_tiers). For those, a relaxed field (screen.field, requested limits, no margin loosening)
    runs on that tier alone, in a window around the stretch sized as refinement sizes it (fine_window,
    margin the widest piece corridor), from the stretch's entry cell; the stretch is joined when it
    reaches the exit cell. The gate passes when there is at least one stretch and every one is on fine
    data and joined. Returns {"passed", "stretches": [{from_m, to_m, limit, on_fine_data, joined,
    resolution_m, field_s, reason}], "gate_s"}."""
    began = time.monotonic()
    tiers = refinable_tiers(metadata,settings)
    limits, weights = settings.constraints, settings.weights
    margin = max(REFINE_CORRIDOR_MULTIPLIERS)*settings.corridor_width_m*metadata.get("grid_scale_factor",1.)
    records = []
    for stretch in blocked["stretches"]:
        cells = blocked["cells"][stretch["first"]:stretch["last"]+2]
        tier_at = {int(terrain.datasets[c]) if terrain.datasets is not None else -1 for c in cells}
        record = {k:stretch[k] for k in ("from_m","to_m","limit")}|{"on_fine_data":len(tier_at)==1 and tier_at <= set(tiers),"joined":None}
        records.append(record)
        if not record["on_fine_data"]:
            record["reason"] = "not on one finer dataset"
            continue
        tier = tier_at.pop()
        points = screen.to_points(cells,terrain)
        clock = time.monotonic()
        try:
            bounds,fine_res = fine_window(_to_proj(points,metadata),metadata,tiers[tier],margin)
            window = {"bounds":bounds,"resolution_m":fine_res,"grid_scale_factor":metadata["grid_scale_factor"]}
            dem,meta_f,_,src = prepare_dem(settings,cancelled,window=window,tiers=[metadata["tiers"][tier]["key"]])
        except MemoryError:
            record.update(reason="the fine grid does not fit the memory budget",field_s=time.monotonic()-clock)
            continue
        fine = terrain_with_layers(dem,meta_f,layers,src,settings.search_polygon,settings)
        offset = frame_offset(metadata,meta_f)
        a, b = fine.cell(points[0]+offset), fine.cell(points[-1]+offset)
        record["resolution_m"] = fine_res
        if not (fine.valid_cell(*a) and fine.valid_cell(*b)):
            record.update(joined=False,reason="an entry or exit cell has no fine data or is blocked",field_s=time.monotonic()-clock)
            continue
        dist,_ = screen.field(fine,a,limits,weights,margins=screen.EXACT_MARGINS)
        record.update(joined=bool(np.isfinite(dist[b])),field_s=time.monotonic()-clock)
    passed = bool(records) and all(r["on_fine_data"] and r["joined"] for r in records)
    return {"passed":passed,"stretches":records,"gate_s":time.monotonic()-began}


def upsample_field(field, coarse, fine, offset):
    """A coarse-grid field bilinearly sampled at each fine cell centre (fine local = coarse local + offset);
    0 wherever any surrounding coarse value is 0 (unreached), so it never raises a heuristic there."""
    from scipy.ndimage import map_coordinates
    rows, cols = np.mgrid[:fine.elevation.shape[0],:fine.elevation.shape[1]]
    y = (rows*fine.dy-offset[1])/coarse.dy
    x = (cols*fine.dx-offset[0])/coarse.dx
    values = map_coordinates(field,[y,x],order=1,mode="nearest")
    unreached = map_coordinates((field <= 0).astype(float),[y,x],order=1,mode="nearest") > 0
    return np.where(unreached,0.,values)


def upsample_mask(mask, coarse, fine, offset):
    """A coarse-grid mask at each fine cell centre (nearest coarse cell; fine local = coarse local + offset); False outside it."""
    r = np.floor((np.arange(fine.elevation.shape[0])*fine.dy-offset[1])/coarse.dy+.5).astype(int)
    c = np.floor((np.arange(fine.elevation.shape[1])*fine.dx-offset[0])/coarse.dx+.5).astype(int)
    rows, cols = (r >= 0) & (r < mask.shape[0]), (c >= 0) & (c < mask.shape[1])
    out = np.zeros(fine.elevation.shape,bool)
    out[np.ix_(rows,cols)] = np.asarray(mask,bool)[np.ix_(r[rows],c[cols])]
    return out


def piece_field(terrain, stretch, goal, width, limits, weights):
    """SCREEN_SAFETY x the relaxed cost to goal over terrain within width of stretch (0 where unreached)."""
    bounded = terrain.with_blocked(terrain.blocked | ~corridor_mask(stretch.tolist(),terrain.elevation.shape,terrain.dx,terrain.dy,width))
    dist,_ = screen.field(bounded,goal,limits,weights,reverse=True)
    h = screen.SCREEN_SAFETY*dist
    h[~np.isfinite(h)] = 0.
    return h


def parallel_pieces(pairs, lengths, search_piece, settings, workers, deadline, stretch_end, cancelled, progress, live, label, later_m=0.):
    """Parallel phase of a stretch: its pieces (pairs of cut vertices) dealt round-robin into `workers` lanes
    (piece i to lane i mod workers) on parallel_tasks, each lane running its pieces in order, every piece
    against the coarse route only (search_piece(u, v, budget, [], run): no other fine piece in its barrier or
    composite check). Budgets are the serial loop's, evaluated live: with D the refinement time left when
    the stretch starts (to deadline), piece i may run (D - T_before_i) x l_i / (L_from_i + later_m) seconds,
    where L_from_i is the length of pieces i, i+1, ..., later_m the length still to refine after this
    stretch, and T_before_i sums the runtimes of pieces 0..i-1 (the elapsed time of those still running, 0
    for those not started). So the stretch's pieces together never exceed its serial share (to
    stretch_end), and with later_m = 0 piece i gets (B - T_before_i) x l_i / L_from_i of the stretch's time B.
    budget is a callable giving the piece's start plus that allowance now, so a piece stops (time_limit)
    once the earlier pieces have used what the serial loop would have left it; a piece whose allowance is
    already used up when its lane reaches it is not started. A piece that ends after the shared RSS trip is
    marked memory_limited (merge_pieces re-runs it). Returns the outcomes in piece order, None for a piece
    never started (cancel, the refinement deadline, no allowance left, or the RSS trip)."""
    outcomes = [None]*len(pairs)
    time_s = max(0.,deadline-time.monotonic())
    after = np.cumsum(np.asarray(lengths,float)[::-1])[::-1]+later_m
    started, finished = [None]*len(pairs), [None]*len(pairs)
    def piece_end(i):
        now = time.monotonic()
        used = sum((finished[j] or now)-started[j] for j in range(i) if started[j] is not None)
        return min(started[i]+max(0.,time_s-used)*min(lengths[i]/max(after[i],1e-9),1.),stretch_end)
    def lane(mine, run):
        for i in mine:
            if run["cancelled"]() or time.monotonic() >= deadline:
                return
            started[i] = time.monotonic()
            if piece_end(i) <= started[i]:
                started[i] = None  # the serial loop would have left it no time
                continue
            run["focus"](i)
            try:
                outcomes[i] = search_piece(*pairs[i],lambda i=i: piece_end(i),[],run)
                if memory_tripped(run):
                    outcomes[i]["memory_limited"] = True
            finally:
                finished[i] = time.monotonic()
    phase = lambda done,running: f"{label}: {sum(o is not None for o in outcomes)}/{len(pairs)} pieces searched, {len(running)} running"
    parallel_tasks([list(range(m,len(pairs),workers)) for m in range(workers)],lane,settings,workers,cancelled,progress,live,phase,"piece")
    return outcomes


def merge_rejected(record, pairs, new, checks, search_piece, along, deadline, later_m, cancelled, progress, stage):
    """E8b, after a stretch's pieces (serial loop or merge_pieces): each rejected piece (rejects) with a refined neighbour
    in the stretch, in route order and at most once each, is searched again merged with up to REFINE_MERGE_NEIGHBOURS
    pieces on either side (none more than REFINE_MERGE_SPAN_M beyond it), as one piece between the outer cut vertices
    (search_piece with the stretch's other fine pieces as `new`: barrier and composite), on the serial loop's share of
    the time left, span length / (span length + later_m). When it refines (its composite passed describe_route) and the
    stretch then has fewer rejected pieces, it replaces the pieces it spans (its record's merged lists them, and `new`
    holds it in their place); otherwise they stay as they were. Every try is recorded in record["merge_attempts"]."""
    cuts = list(pairs)
    tried = set()
    while True:
        pieces = record["pieces"]
        todo = [i for i,p in enumerate(pieces) if rejects(p) and cuts[i] not in tried
                and any(0 <= j < len(pieces) and pieces[j].get("status")=="refined" for j in (i-1,i+1))]
        if not todo or cancelled() or time.monotonic() >= deadline:
            return
        i = todo[0]
        tried.add(cuts[i])
        lo, hi = max(0,i-REFINE_MERGE_NEIGHBOURS), min(len(pieces)-1,i+REFINE_MERGE_NEIGHBOURS)
        while lo < i and along[cuts[i][0]]-along[cuts[lo][0]] > REFINE_MERGE_SPAN_M+1e-6:
            lo += 1
        while hi > i and along[cuts[hi][1]]-along[cuts[i][1]] > REFINE_MERGE_SPAN_M+1e-6:
            hi -= 1
        if lo == hi:
            continue
        u, v = cuts[lo][0], cuts[hi][1]
        others = [t for t in new if not (t[0] >= u and t[2] <= v)]
        length = along[v]-along[u]
        budget = max(0.,deadline-time.monotonic())*min(length/max(length+later_m,1e-9),1.)
        progress({"phase":f"re-searching {along[u]/1000:.2f}–{along[v]/1000:.2f} km as one piece around a rejected piece"})
        outcome = search_piece(u,v,budget,others)
        replaced = [{k:p.get(k) for k in ("from_m","to_m","status")} for p in pieces[lo:hi+1]]
        before = sum(map(rejects,pieces))
        after = before-sum(map(rejects,pieces[lo:hi+1]))
        kept = outcome.get("piece") is not None and outcome["status"]=="refined" and after < before
        record.setdefault("merge_attempts",[]).append({k:outcome.get(k) for k in ("from_m","to_m","status","reason","corridor_multiplier",
                                                                                   "expanded","runtime_s","reach","weighted")}
                                                      | {"replaces":replaced,"budget_s":budget,"kept":kept})
        if not kept:
            continue
        piece = outcome["piece"]
        piece.seam_slope_diff_pct = max(checks[u][1],checks[v][1])
        record["pieces"][lo:hi+1] = [{k:x for k,x in outcome.items() if k!="piece"}|{"merged":replaced}]
        cuts[lo:hi+1] = [(u,v)]
        new[:] = sorted(others+[(u,piece,v)],key=lambda t:t[0])
        stage(u,v,piece)


def merge_pieces(pairs, outcomes, search_piece, keep, composite, new, settings, metadata, stretch_end, cancelled):
    """Merge phase of a parallel stretch, in piece order. A piece found against the coarse route is kept when
    composite(u, piece, v) (the pieces accepted so far, `new`, plus this one) passes describe_route. A piece
    that fails it, one whose composite check already failed against the coarse route, one that hit its
    shared memory pool's limit or ended after the RSS trip (memory_limited, even when its incumbent was accepted) and one
    never started are re-run as the serial loop runs them (search_piece with `new`: today's barrier and
    acceptance) on the time left before stretch_end; their records carry rerun: "merge", "memory_limit" or
    "not_started". Without time left, a memory-limited piece keeps what it found (merge-checked), a piece
    that fails the merge stays coarse and a piece never started is skipped, as the serial loop stops at
    its deadline. keep(u, v, outcome) records each piece as the serial loop does.
    Returns cut_short: a piece was never searched (no time left, or a cancel)."""
    cut_short = False
    time_left = lambda: not cancelled() and time.monotonic() < stretch_end
    for (u,v),outcome in zip(pairs,outcomes):
        rerun, reason = None, None
        if outcome is None:
            if not time_left():
                cut_short = True
                continue
            rerun = "not_started"
        elif outcome.pop("memory_limited",False) and time_left():
            rerun = "memory_limit"
        elif outcome.get("piece") is not None:
            route = describe_route(composite(u,outcome["piece"],v),settings,metadata)
            if route["validated"] and not route["metrics"]["self_crossings"]:
                outcome["cost"] = route["cost"]
            else:
                rerun, reason = "merge", "; ".join(route.get("validation_errors") or ["the spliced route crosses itself"])
        elif outcome["status"]=="validation_failed":
            rerun = "merge"  # checked against the coarse neighbours only
        if rerun=="not_started" or (rerun is not None and time_left()):
            outcome = search_piece(u,v,max(0.,stretch_end-time.monotonic()),new)|{"rerun":rerun}
        elif reason is not None:
            outcome = {k:x for k,x in outcome.items() if k not in ("piece","cost","weighted")}
            outcome.update(status="validation_failed",reason=reason+"; no time left to re-run the piece")
        keep(u,v,outcome)
    return cut_short


def _search_piece(u, v, points, headings, states, line, line_along, along, last, fine_terrain, meta_f, offset, settings, limits, weights,
                  accepted, new, cursor, compose, segments, metadata, budget, cancelled, progress, live_for, info, fine_res, fine_h=None, run=None):
    """Search one fine piece between coarse vertices u and v, widening its corridor when it is exhausted; accept it only if the composite validates.

    fine_h (the screen's cost-to-goal upsampled to the fine grid) guides it: the cost from x to the piece's end
    v is at least B(x) - B(v), so max(0, fine_h - fine_h[v]) is the screen's estimate. The larger of that
    and piece_field (the relaxed field on the fine data itself) is the heuristic. run (a parallel lane,
    parallel_tasks) replaces cancelled, progress and live and adds the memory split. budget is the piece's
    time in seconds, or (parallel_pieces) a callable giving the monotonic time it must stop by, which may move
    earlier while the piece runs: the searches then stop with time_limit once it has passed. Without an incumbent
    (the coarse line breaks a limit on the fine data, and no seed route in a narrower corridor), each corridor is
    first checked by search.reachable (REFINE_REACH_CHECK, at most REFINE_REACH_SHARE of the time left and a quarter
    of the memory share; its time is reach_s, its outcome per corridor reach): when no lattice route joins the ends
    there, even without the steep rule, the corridor is corridor_exhausted without a search and the next one gets
    the time left; without a verdict the searches run as before."""
    run = run or {}
    cancelled, progress = run.get("cancelled",cancelled), run.get("progress",progress)
    live = run["live"] if "live" in run else live_for(fine_terrain,meta_f)
    start_f, goal_f = fine_terrain.cell(points[u]+offset), fine_terrain.cell(points[v]+offset)
    outcome = {"from_m":float(along[u]),"to_m":float(along[v]),"status":"not searched"}
    if not (fine_terrain.valid_cell(*start_f) and fine_terrain.valid_cell(*goal_f)):
        outcome.update(status="infeasible",reason="a transition cell has no fine data or is blocked")
        return outcome
    # The rest of the route is a barrier (search only), so the splice cannot cross it.
    lo, hi = along[u], along[v]
    rest = [line[line_along <= lo+1e-9]+offset, line[line_along >= hi-1e-9]+offset]
    for p in accepted:
        rest.append(np.concatenate([s.points for s in p.segments])+frame_offset(p.metadata,meta_f))
    for _,p,_ in new:
        rest.append(np.concatenate([s.points for s in p.segments])+frame_offset(p.metadata,meta_f))
    shape = fine_terrain.elevation.shape
    dx, dy = fine_terrain.dx, fine_terrain.dy
    lines = [{"type":"LineString","coordinates":r.tolist()} for r in rest if len(r) >= 2]
    restricted = fine_terrain
    if lines:
        mask = rasterize(lines,out_shape=shape,transform=Affine(dx,0,-dx/2,0,dy,-dy/2),all_touched=True,dtype="uint8").astype(bool)
        rr, cc = np.ogrid[:shape[0],:shape[1]]
        clear = 1.5*metadata["resolution_m"]/metadata.get("grid_scale_factor",1.)
        for r0,c0 in (start_f,goal_f):
            mask &= np.hypot((rr-r0)*dy,(cc-c0)*dx) > clear
        restricted = fine_terrain.with_blocked(fine_terrain.blocked | mask)
    stretch = line[(line_along >= lo-1e-9) & (line_along <= hi+1e-9)]+offset
    h_start = None if u==0 else heading_index(headings[u],dx,dy,settings.construction)
    h_goal = None if v==last else heading_index(headings[v],dx,dy,settings.construction)
    if callable(budget):
        deadline, time_up = budget, lambda: time.monotonic() >= budget()
    else:
        stop_at = time.monotonic()+budget
        deadline, time_up = (lambda: stop_at), None
    piece_h = None
    if fine_h is not None and (v == last or fine_h[goal_f] > 0):
        piece_h = np.where(fine_h > 0, np.maximum(fine_h-fine_h[goal_f], 0.), 0.)
    # The relaxed cost-to-goal on the fine data within the widest corridor; never weaker than the pass-1 guide.
    clock = time.monotonic()
    own = piece_field(restricted,stretch,goal_f,settings.corridor_width_m*max(REFINE_CORRIDOR_MULTIPLIERS),limits,weights)
    outcome["field_s"] = time.monotonic()-clock
    if own is not None:
        piece_h = own if piece_h is None else np.maximum(piece_h,own)
    # The coarse stretch re-measured on the fine data: when it holds there it is the incumbent to beat;
    # when it breaks a limit, the finer data have shown the coarse line is not buildable as drawn.
    # Re-sampled at the fine spacing, so its checks see the fine terrain between coarse samples.
    shifted = [resample(translated(seg,offset),min(dx,dy)/4) for seg in segments[u:v]]
    # Start from the coarse route's steep state at u; arrive no worse than its state at v.
    start_state, goal_state = states[u], (None if v==last else states[v])
    incumbent = None
    try:
        end = validate_route(restricted,shifted,start_f,goal_f,limits,weights,start_state)["end_state"]
        if goal_state is None or end[0]==0 or (end[0] <= goal_state[0] and end[1] >= goal_state[1]):
            incumbent = shifted
    except InvalidRoute as exc:
        outcome["coarse_line_on_fine_data"] = str(exc)
    outcome.setdefault("coarse_line_on_fine_data","valid" if incumbent else WORSE_STATE)
    seed = None
    def accept(segments_, **extra):
        piece = Piece(fine_terrain,meta_f,start_f,goal_f,segments_,dataset=info["label"],native_m=info["native_m"],resolution_m=fine_res,
                      refined=True,grid="fine",start_state=start_state)
        route = describe_route(compose(accepted,cursor,list(new)+[(u,piece,v)]),settings,metadata)
        if route["validated"] and not route["metrics"]["self_crossings"]:
            outcome.update(status="refined",cost=route["cost"],**extra)
            outcome["piece"] = piece
            return True
        outcome.update(status="validation_failed",reason="; ".join(route.get("validation_errors") or ["the spliced route crosses itself"]))
        return False
    # Each attempt gets all the time left: only an exhausted corridor (fast) moves on to a wider one.
    for multiplier in REFINE_CORRIDOR_MULTIPLIERS:
        remaining = max(0.,deadline()-time.monotonic())
        if cancelled() or remaining <= 0:
            outcome.setdefault("reason","refinement time ran out")
            if outcome["status"]=="not searched":
                outcome["status"] = "time_limit"
            return outcome
        corridor = corridor_mask(stretch.tolist(),shape,dx,dy,settings.corridor_width_m*multiplier)
        progress({"phase":f"refining {info['label']} {along[u]/1000:.2f}–{along[v]/1000:.2f} km at {fine_res:.3g} m"+(f" (×{multiplier} corridor)" if multiplier>1 else "")})
        if REFINE_REACH_CHECK and incumbent is None and (seed is None or seed.metrics is None):
            # No route known in this corridor: a search could spend all its time exhausting one that holds none.
            reach = reachable(restricted,start_f,goal_f,limits,weights,construction=settings.construction,corridor=corridor,start_heading=h_start,
                              goal_heading=h_goal,time_limit_s=remaining*REFINE_REACH_SHARE,cancelled=cancelled,time_up=time_up,
                              memory_limit_mb=settings.memory_limit_mb,memory_pool=(run.get("memory") or {}).get("memory_pool"))
            outcome["reach_s"] = outcome.get("reach_s",0.)+reach.runtime_s
            outcome.setdefault("reach",[]).append(reach.status)
            if reach.reachable is False:
                outcome.update(status="corridor_exhausted",corridor_multiplier=multiplier)
                outcome.setdefault("expanded",0)
                outcome.setdefault("runtime_s",0.)
                continue
            remaining = max(0.,deadline()-time.monotonic())
        args = dict(construction=settings.construction,cancelled=cancelled,progress=progress,
                    corridor=corridor,start_heading=h_start,goal_heading=h_goal,start_state=start_state,goal_state=goal_state,
                    live=live,h_field=piece_h,time_up=time_up,**({"memory_limit_mb":settings.memory_limit_mb}|(run.get("memory") or {})))
        fresh = None
        if incumbent is None and (seed is None or seed.metrics is None):
            # A quick weighted search supplies an incumbent that prunes the exact corridor search.
            seed = search(restricted,start_f,goal_f,limits,weights,time_limit_s=remaining*REFINE_SEED_SHARE,
                          heuristic_weight=REFINE_SEED_WEIGHT,**args)
            fresh = seed
        start_route = incumbent if incumbent is not None else (seed.segments if seed is not None and seed.metrics else None)
        found = search(restricted,start_f,goal_f,limits,weights,time_limit_s=max(0.,remaining-(fresh.runtime_s if fresh else 0.)),incumbent=start_route,**args)
        outcome.update(status=found.status,expanded=found.expanded+(fresh.expanded if fresh else 0),
                       runtime_s=found.runtime_s+(fresh.runtime_s if fresh else 0.),corridor_multiplier=multiplier)
        stopped = found.status in REFINE_STOP_STATUSES
        if run and "memory_limit" in (found.status,getattr(fresh,"status",None)):
            # On a parallel lane's share of the memory: merge_pieces re-runs it with the full limit, even when its incumbent is accepted.
            outcome["memory_limited"] = True
        # A search stopped before improving on the weighted seed it started from returns the seed's route.
        weighted = stopped and seed is not None and found.segments is seed.segments
        if found.metrics is not None and accept(found.segments,**({"weighted":True} if weighted else {})):
            return outcome
        if stopped:
            break  # widening cannot fix a time-out
    if "reason" not in outcome:
        outcome["reason"] = ("the finer data show no route within the corridor" if outcome["status"] in ("infeasible","corridor_exhausted")
                             else f"the fine search ended with {outcome['status']}")
        if coarse_line_breaks(outcome):
            outcome["reason"] += f" (the coarse line breaks a limit there: {outcome['coarse_line_on_fine_data']})"
        elif outcome.get("coarse_line_on_fine_data")==WORSE_STATE:
            outcome["reason"] += " (the coarse line holds there but arrives in a worse steep state)"
    return outcome


def live_snapshot(visits, points, terrain, metadata):
    """Explored-area heat map (PNG data URL) and the leading partial route, in WGS84, for the live view."""
    import base64
    rows, cols = terrain.elevation.shape
    v_rows, v_cols = visits.shape
    t = Affine(*metadata["transform"])
    transform = Affine(t.a*cols/v_cols,0,t.c,0,t.e*rows/v_rows,t.f)
    seen = visits > 0
    level = np.zeros(visits.shape)
    if seen.any():
        level[seen] = np.log1p(visits[seen])/np.log1p(visits.max())
    rgba = np.zeros((4,)+visits.shape,np.uint8)
    rgba[0], rgba[1], rgba[2] = 230, (180-120*level).astype(np.uint8), 40
    rgba[3] = np.where(seen,60+140*level,0).astype(np.uint8)
    image = _png(rgba,transform,metadata["crs"])
    return {"visits":{"url":"data:image/png;base64,"+base64.b64encode(image["png"]).decode(),"bounds":image["bounds"]},
            "frontier":to_wgs84(points,metadata),"expanded":int(visits.sum())}


def _serialised(callback):
    lock = threading.Lock()
    def call(*args):
        with lock:
            return callback(*args)
    return call


def screen_resolution(settings):
    """Spacing (m) of the whole-area screen and corridor searches under resolution_m = auto: the resolved
    resolution, at least SCREEN_MIN_M, coarsened until the grid has at most SCREEN_MAX_CELLS cells."""
    screen_m = max(settings.resolution_m,screen.SCREEN_MIN_M)
    while grid_estimate(replace(settings,resolution_m=screen_m))["cells"] > screen.SCREEN_MAX_CELLS:
        screen_m = nice_resolution(screen_m*1.25)
    return screen_m


def area_warning(settings, requested, auto, edge, margin):
    """The warning for a route whose search area is not proven large enough (settings resolved, requested as asked);
    when the auto margin is the cap (geodata.auto_buffer_cap), it names the setting that widens it."""
    if settings.search_polygon or settings.bounds:
        return (f"The drawn search area may be limiting the route: it comes within {edge:.0f} m of the area's edge, and a "
                "completed search could not rule out a better route outside it.")
    text = (f"Search area not proven large enough; the route comes within {edge:.0f} m of its edge. Growing the area by about "
            f"{math.ceil(margin/100)*100:.0f} m on every side (buffer_m ≈ {math.ceil((settings.buffer_m+margin)/100)*100:.0f}) would let a completed search rule out a better route outside it.")
    cap = auto.get("buffer_cap_m")
    if requested.buffer_m==AUTO and cap is not None and settings.buffer_m >= cap-1e-6:
        if cap <= settings.auto_buffer_min_m+1e-6 and cap < settings.auto_buffer_max_m-1e-6:
            text += (f" The automatic margin was held at auto_buffer_min_m = {settings.auto_buffer_min_m:g} m (auto_buffer_factor = "
                     f"{settings.auto_buffer_factor:g} × the endpoint distance is shorter); raise auto_buffer_min_m or auto_buffer_factor, or set buffer_m, to widen it.")
        elif cap < settings.auto_buffer_max_m-1e-6:
            text += (f" The automatic margin was capped at {cap:.0f} m by auto_buffer_factor = {settings.auto_buffer_factor:g} × the endpoint distance; "
                     "raise auto_buffer_factor or set buffer_m to widen it.")
        else:
            text += f" The automatic margin was capped at auto_buffer_max_m = {settings.auto_buffer_max_m:g} m; raise it or set buffer_m to widen it."
    return text


def find_routes(settings, *, cancelled=lambda:False, progress=lambda x:None, publish=lambda x:None, session=None,
                min_resolution_m=None, escalate=ESCALATE):
    """One validated route minimising the weighted cost; it escalates to a harder profile when none is found.

    min_resolution_m coarsens the resolved resolution to at least that value (never finer than the
    data); escalate lists the search statuses that retry under a harder profile. With
    resolution_m = auto (and no min_resolution_m), stretches on data at least 2x finer than the
    search grid are re-searched at that data's spacing (refine_route).
    """
    settings.validate()
    requested = settings
    # Parallel corridor tasks (parallel_corridors) report from their own threads.
    progress, publish = _serialised(progress), _serialised(publish)
    settings = replace(settings,memory_limit_mb=settings.memory_limit_mb or psutil.virtual_memory().available*.6/1024**2)
    began = time.monotonic()
    user_cancelled = cancelled
    if settings.use_roads:
        cancelled = lambda: user_cancelled() or time.monotonic() >= began+settings.road_time_limit_s
    threads = set_threads(settings.worker_count())
    refine_requested = requested.resolution_m==AUTO and not min_resolution_m
    phases = ["whole-area screen: relaxed forward/backward cost fields","incumbent: lattice A* in a band around the best relaxed route",
              "viable region and distinct corridors (alternatives)","lattice A* per corridor band, guided by the screen (never claims optimality)",
              "whole-area A* proof seeded with the best route (optimal only if it completes)"]
    if refine_requested:
        if settings.cascade_resolution_m:
            phases.append("cascade: the best route's corridor re-solved start to goal on an intermediate grid of about "
                          f"{settings.cascade_resolution_m:g} m from the best data (never claims optimality)")
        phases.append("re-search of stretches on finer data at their own spacing (never claims optimality)")
    profiles = list(PROFILES)
    attempts_max = len(profiles)-profiles.index(settings.profile)
    budget_note = (f"time_limit_s per corridor and for the proof of each profile attempt; at most {screen.MAX_CORRIDORS if settings.alternatives else 1} "
                   f"corridors, {attempts_max} profile attempt(s)")
    if refine_requested:
        budget_note += (("; the intermediate-resolution cascade of the best route's corridor adds one more time_limit_s" if settings.cascade_resolution_m else "")+
                        f"; refinement adds up to one more time_limit_s, and each of up to {MAX_REFINE_RETRIES} re-solves around a stretch "
                        "the finer data reject adds one more")
    result = {"status":"preparing","settings":requested.to_dict(),"model":{"version":"4.0.0","graph":"16-heading state lattice" if settings.construction else "8-neighbor grid","steep_state_quantum_m":1,"phases":phases,"validator":validation.VERSION,
              "budget":budget_note,"threading_layer":kernels.threading_layer(),"threads":threads},
              "routes":[],"warnings":["Hiking profiles are provisional planning presets; alignments require field assessment."]}
    native = 0.
    try:
        progress({"phase":"preparing data"})
        settings,layers,acquisition = acquire_data(settings,cancelled=cancelled,progress=progress,session=session)
        native = acquisition["auto"].get("native_m") or 0.
        if min_resolution_m and settings.resolution_m < min_resolution_m:
            settings = replace(settings,resolution_m=float(min_resolution_m))
            acquisition["auto"]["resolution_m"] = settings.resolution_m
        if refine_requested:
            # The whole-area screen and corridor searches run on a grid of at least SCREEN_MIN_M and at most
            # SCREEN_MAX_CELLS cells; finer data are averaged into it and re-searched per stretch.
            screen_m = screen_resolution(settings)
            if screen_m != settings.resolution_m:
                acquisition["auto"]["screen_from_m"] = settings.resolution_m
                settings = replace(settings,resolution_m=float(screen_m))
                acquisition["auto"]["resolution_m"] = settings.resolution_m
        cap = acquisition["auto"].get("buffer_cap_m")
        if requested.buffer_m==AUTO and cap is not None and abs(settings.buffer_m-cap) < 1e-6:
            # A margin set by the cap keeps the whole-area grid on the auto_buffer_max_m margin's cells (aligned_buffer).
            settings = replace(settings,buffer_m=aligned_buffer(settings,settings.resolution_m))
            acquisition["auto"]["buffer_m"] = settings.buffer_m
        result.update(auto=acquisition["auto"],acquisition={k:v for k,v in acquisition.items() if k not in ("auto","warnings")})
        result["warnings"] += acquisition["warnings"]
        result["acquisition_s"] = time.monotonic()-began
        progress({"phase":"preparing elevation"})
        dem,metadata,(start,goal),source = prepare_dem(settings,cancelled)
        if cancelled():
            raise InterruptedError("Cancelled")
        terrain = terrain_with_layers(dem,metadata,layers,source,settings.search_polygon,settings)
    except FileNotFoundError as exc:
        return result | {"status":"missing_data","error":str(exc)}
    except MemoryError as exc:
        return result | {"status":"memory_limit","error":str(exc),"recommendation":memory_recommendation(settings,native)}
    except InterruptedError:
        return result | {"status":"cancelled" if user_cancelled() else "time_limit"}
    if settings.use_roads or settings.prefer_road_walking or settings.road_walk_blocked_ids:
        from .roads import vehicle
        # Annotate only the result copy, keeping cached source attributes policy-independent.
        atlas = layers.get("roads",{})
        enriched = []
        for feature in atlas.get("features",[]):
            props = feature.get("properties") or {}
            driving = vehicle(props,settings)
            walk = road_walking.policy(props,replace(settings,walk_mapped_trails=False))
            enriched.append(dict(feature,properties=dict(props,drivable=bool(driving),
                                 stop_candidate=bool(driving and driving[4]),
                                 walk_policy=walk,blocked_drive=str(props.get("DIGITAL_ROAD_ATLAS_LINE_ID")) in settings.road_blocked_ids)))
        if atlas:
            layers = dict(layers,roads=dict(atlas,features=enriched))
    if settings.road_walk_blocked_ids and layers.get("roads",{}).get("status")!="available":
        return result | {"status":"missing_data","error":"Cannot enforce blocked pedestrian IDs without current road coverage"}
    if settings.prefer_road_walking:
        layer = layers.get("roads",{})
        result["walking_coverage"] = dict(status=layer.get("status","unavailable"),
                                          retrieved_at=layer.get("retrieved_at"),features=len(layer.get("features",[])))
        result["warnings"].append("Mapped alignments and access are unverified. Walking discounts affect cost only. Check actual ascent and grade.")
    network = None
    if settings.walk_mapped_trails and not cancelled():
        from . import hybrid, osm
        trails = layers.get("osm_trails")
        if trails is None:
            progress({"phase":"loading OpenStreetMap trails"})
            trails = osm.load(settings, session, cancelled=cancelled, progress=progress)
        layers = dict(layers, osm_trails=trails)
        if trails["status"] == "available":
            network = hybrid.Network(trails, layers.get("roads", {}).get("features", []), metadata,
                                     settings, terrain, cancelled)
        result["mapped_trails"] = {"coverage": trails["status"], "ways": len(trails["features"]),
                                   "reason": trails.get("reason")}
        if trails["status"] != "available":
            reason = trails.get("reason") or "No data was returned"
            result["warnings"].append(f"OpenStreetMap trails unavailable ({reason}). Using the available terrain and road data.")
        elif not network.has_trails:
            result["warnings"].append("No eligible OpenStreetMap trails in the search area.")
    def foot(config, cell, stop=None, abort=cancelled):
        seed = dict(result, warnings=list(result["warnings"]), routes=[], model=dict(result["model"]))
        mapped = None
        if network is not None and network.completed and not abort():
            progress({"phase":"joining mapped trails across terrain gaps"})
            origin = stop if stop is not None else (config.start_lon, config.start_lat)
            endpoints = from_wgs84([origin, (config.end_lon, config.end_lat)], metadata)
            report = dict(seed["mapped_trails"])
            seed["mapped_trails"] = report
            mapped = hybrid.route(network, terrain, metadata, config, *endpoints, abort, report=report)
            if mapped and not settings.use_roads:
                publish(seed | {"status":"searching", "routes":[dict(mapped, rank=1, gap_pct=0.)], "layers":layers})
        out = _foot(config, requested, terrain, metadata, cell, goal, layers, source, native,
                    seed, began, refine_requested, abort, progress, (lambda _: None) if settings.use_roads else publish,
                    () if settings.use_roads or mapped else escalate, stop)
        if mapped is None:
            return out
        out["warnings"].append("Mapped trails were searched with sampled terrain connections. The combined search cannot prove optimality.")
        priority = lambda route: ((route.get("fine_check") or {}).get("passed") is False,
                                  route["metrics"].get("elevation_unknown_m", 0.) > 0., route["cost"])
        candidates = sorted([mapped, *[r for r in out["routes"] if r["id"]!=mapped["id"]]], key=priority)
        best = candidates[0]
        ceiling = best["cost"]*(1+config.max_cost_increase_pct/100)
        out["routes"], shapes = [best], []
        if config.alternatives and len(candidates)>1:
            shapes.append(screen.route_shape(from_wgs84(best["coordinates"],metadata),terrain))
            for route in candidates[1:]:
                if route["cost"] > ceiling+1e-8:
                    continue
                shape = screen.route_shape(from_wgs84(route["coordinates"],metadata),terrain)
                if any(screen.same_corridor(shape,other,config.alternative_separation_m,config.max_overlap_pct)
                       for other in shapes):
                    continue
                shapes.append(shape)
                out["routes"].append(route)
        for rank, route in enumerate(out["routes"], 1):
            route.update(rank=rank, gap_pct=max(0., 100*(route["cost"]-best["cost"])/max(best["cost"], 1e-12)),
                         optimal=False)
        if best is mapped:
            out["warnings"] = [("Terrain-only comparison. "+warning
                                if warning.startswith(("Under ", "An 8-direction grid search", "No route under"))
                                else warning) for warning in out["warnings"] if not warning.startswith("Optimality holds")]
            out.update(status="cancelled" if user_cancelled() else "valid",
                       search=dict(out.get("search", {}), status="valid", optimal=False, method="mapped_trails"))
        else:
            out["search"]["optimal"] = False
        return out
    if settings.use_roads:
        from .mixed import plan
        return plan(settings, terrain, metadata, goal, start, layers, foot, began, user_cancelled, progress, escalate,
                    session, acquisition.get("lidar",{}).get("downloaded_bytes",0),
                    trail_entries=[network.points[node] for node in network.tips if node[0]=="osm"]
                    if network is not None and network.completed else (),
                    mapped_trails=network is not None and bool(network.completed))
    return foot(settings, start)


def located(diagnosis, terrain, metadata):
    """The infeasibility diagnosis with its nearest reachable cell's WGS84 [lon, lat] added."""
    near = (diagnosis or {}).get("nearest_reachable")
    if near and "coordinates" not in near:
        r,c = near["cell"]
        near["coordinates"] = [float(v) for v in to_wgs84([[c*terrain.dx,r*terrain.dy]],metadata)[0]]
    return diagnosis


def _foot(settings, requested, terrain, metadata, start, goal, layers, source, native,
          result, began, refine_requested, cancelled, progress, publish, escalate, stop):
    result.update(metadata=metadata,layers=layers,preparation_s=time.monotonic()-began,status="searching")
    result.setdefault("auto",{})["availability"] = [{"tier":t["index"],"label":t["label"],"native_m":t["native_m"],"lidar":t["lidar"],
                                                     "fraction":float((np.asarray(source)==t["index"]).mean())} for t in metadata["tiers"]
                                                    if t["index"] in metadata["tiers_present"]]
    if result.get("auto",{}).get("dataset") not in (None,"manual"):
        auto = result["auto"]
        result["warnings"].append(f"Automatic terrain: {auto['dataset']} → resolution {settings.resolution_m:g} m, buffer {settings.buffer_m:g} m.")
    unavailable = [name for name,layer in layers.items() if name!="osm_trails" and layer["status"]!="available"]
    if unavailable:
        result["warnings"].append("Unavailable geographic layers: "+", ".join(unavailable)+". Routes are evaluated only against loaded data.")
    if metadata.get("skipped_sources"):
        result["warnings"].append("Skipped elevation sources: "+"; ".join(f"{s['path']} ({s['reason']})" for s in metadata["skipped_sources"]))
    if any(t["label"]==MRDEM_LABEL for t in metadata["tiers"] if t["index"] in metadata["tiers_present"]):
        result["warnings"].append("The national 30 m DEM fills gaps in finer data; where it meets CDED both are coarse, and the join is corrected but not verified ground.")
    inside_area = polygon_mask(settings.search_polygon,metadata,terrain.elevation.shape) if settings.search_polygon else None
    blocked_endpoint = False
    for label,cell in (("Start",start),("End",goal)):
        if terrain.blocked[cell]:
            blocked_endpoint = True
            reason = ("unknown elevation" if not np.isfinite(terrain.elevation[cell]) else
                      "the drawn search area's edge (its cell centre lies outside)" if inside_area is not None and not inside_area[cell] else
                      "mapped water or another barrier")
            result["warnings"].append(f"{label} cell is blocked by {reason}; move the endpoint.")
    sampling_warning = sampling_note({"pieces":[{"resolution_m":settings.resolution_m}]})
    result["warnings"].append(sampling_warning)
    if settings.resolution_m > 10:
        result["warnings"].append(f"Optimality holds for this {settings.resolution_m:g} m terrain model only: benches, gullies and rock bands narrower than "
                                  f"about {2*settings.resolution_m:g} m are invisible. Re-check a chosen corridor at 5–10 m with LiDAR before relying on it.")
    publish(result)
    def stage(label, coordinates):
        progress({"stage":{"label":label,"coordinates":[[round(x,7),round(y,7)] for x,y in decimate(coordinates)]}})
    local_stage = lambda label,points: stage(label,to_wgs84(points,metadata)) if len(points) else None
    def live_for(grid_terrain, grid_metadata):
        if not settings.live_view:
            return None
        return lambda visits,points: progress({"live":live_snapshot(visits,points,grid_terrain,grid_metadata)})
    coarse_live = live_for(terrain,metadata)
    search_began = time.monotonic()
    h0 = math.hypot((goal[0]-start[0])*terrain.dy,(goal[1]-start[1])*terrain.dx)
    extent = (abs(goal[1]-start[1])*terrain.dx,abs(goal[0]-start[0])*terrain.dy)
    route_settings = settings
    tried = []
    coarse_label = lambda segments: tier_summary(terrain,metadata,[s.points[0] for s in segments]+[segments[-1].points[-1]]) if segments else ""
    while True:
        progress({"phase":"searching","profile":route_settings.profile})
        def publish_candidate(segments,metrics,route_settings=route_settings):
            # Checkpoints keep the newest valid geometry even if the worker exits.
            route = describe_route(Piece(terrain,metadata,start,goal,segments,dataset=coarse_label(segments),native_m=native,
                                         resolution_m=settings.resolution_m),route_settings)
            stage(f"candidate · cost {route['cost']:.0f} ({route_settings.profile})",route["coordinates"])
            if route["validated"]:
                publish(result | {"routes":[route | {"optimal":False,"status":"searching"}]})
        # Every corridor (and the proof) of each profile attempt gets the full time_limit_s.
        solved,screened = screen_and_solve(terrain,start,goal,route_settings,cancelled,progress,publish_candidate,local_stage,coarse_live)
        primary = min((e for e in solved if usable(e["found"])),key=lambda e:e["found"].metrics["objective_cost"],default=solved[0] if solved else None)
        found = primary["found"] if primary else SearchResult(screened["status"])
        tried.append({"profile":route_settings.profile,"status":found.status,"expanded":sum(e["found"].expanded for e in solved),
                      "runtime_s":screened.get("total_s"),"loop_repairs":sum(e["repairs"] for e in solved),"corridors":len(solved),
                      "diagnosis":located(screened.get("diagnosis"),terrain,metadata)})
        harder = harder_profile(route_settings.profile)
        if found.metrics is not None or found.status not in escalate or blocked_endpoint or harder is None or cancelled():
            break
        progress({"phase":f"no route under {route_settings.profile}; trying {harder}"})
        limits = Constraints(**PROFILES[harder])
        if not settings.construction:
            limits = replace(limits,min_turn_radius_m=0)  # grid search has no turn constraint
        route_settings = replace(route_settings,profile=harder,constraints=limits)
    mask = screened.pop("viable_mask",None)
    result["screen"] = screened
    if mask is not None:
        result["screen"]["overlay"] = viable_overlay(mask,metadata)
    diagnosis = screened.get("diagnosis")
    if diagnosis:
        needed = diagnosis["min_max_grade_pct"]
        result["warnings"].append(f"Under {route_settings.profile} no line joins the endpoints even with relaxed turns: " + (
            f"the gentlest possible route needs a maximum grade of at least {needed:.1f}% (limit {route_settings.constraints.max_grade_pct:g}%)."
            if needed is not None else "barriers or side slopes separate them at every grade."
            if not diagnosis["reachable_without_side_slope_limit"] else "the side-slope limit separates them."))
        near = diagnosis.get("nearest_reachable")
        if near:
            result["warnings"].append(f"The closest point the screen reaches from the start under {route_settings.profile} is "
                                      f"{near['distance_m']:.0f} m from the destination, at {near['elevation_m']:.0f} m elevation "
                                      f"({near['coordinates'][1]:.5f}, {near['coordinates'][0]:.5f}): moving the destination there"
                                      +(", or a harder profile," if harder_profile(route_settings.profile) else "")+" may give a route.")
    record = {"profile":route_settings.profile,"status":found.status,"optimal":found.optimal,"expanded":found.expanded,"runtime_s":found.runtime_s,
              "peak_memory_mb":found.peak_memory_mb,"lower_bound":found.lower_bound,"corridor_attempts":primary["attempts"] if primary else [],
              "profile_attempts":tried}
    result["search"] = record
    # Whether the best route's search looked edges up in tables (search.EDGE_TILE) or measured them.
    result["model"]["edge_tables"] = found.edge_tables
    unusable = found.status=="infeasible" if found.metrics is None else bool(found.metrics["self_crossings"])
    if unusable and settings.construction and not blocked_endpoint and not cancelled():
        record["grid_check"],grid_route = grid_check(terrain,start,goal,route_settings,cancelled,progress)
        result["warnings"].append(grid_check_warning(record["grid_check"],route_settings,settings.resolution_m))
        rounded = grid_fallback(terrain,start,goal,route_settings,grid_route,cancelled)
        record["grid_check"]["fallback"] = rounded is not None
        if rounded is not None:
            found = SearchResult("grid_fallback",segments=rounded[0],metrics=rounded[1])
            primary = {"found":found,"repairs":primary["repairs"] if primary else 0,"attempts":[],"corridor":None,"solve":{}}
            solved = [primary]
            # Dropped below if the cascade's intermediate-resolution route replaces the fallback.
            fallback_warning = (f"Reported route: the 8-direction route with its corners rounded to {route_settings.constraints.min_turn_radius_m:g} m "
                                "and re-validated. It is a fallback, not an optimised trail alignment.")
            result["warnings"].append(fallback_warning)
    status = found.status
    cost = None

    def finish(entry, winning):
        """Route dict for one corridor's result: refinement on finer data, validation and its warnings.
        Only the winning route (the cheapest coarse candidate) runs the cascade; alternatives refine from their coarse route."""
        found, repairs, warnings_ = entry["found"], entry["repairs"], []
        own = {"warnings":warnings_}
        corridor_record = {}
        coarse_piece = Piece(terrain,metadata,start,goal,found.segments,dataset=coarse_label(found.segments),native_m=native,resolution_m=settings.resolution_m)
        pieces = [coarse_piece]
        refined = False
        if (refine_requested and refinable_tiers(metadata,route_settings) and found.segments and not found.metrics["self_crossings"]
                and found.status not in ("cancelled","memory_limit") and not cancelled()):
            pieces,refined = refine_with_retries(terrain,metadata,start,goal,route_settings,found,layers,native,settings,corridor_record,own,
                                                 cancelled,progress,stage,local_stage,live_for,coarse_live,publish,solve=entry.get("solve"),
                                                 winning=winning)
        if len(pieces)==1 and pieces[0].terrain.walk and not cancelled():
            improved = follow_features(pieces[0],route_settings,cancelled)
            if improved is not pieces[0]:
                pieces = [improved]
                corridor_record["centreline_detour"] = True
        if stop is not None:
            from .mixed import connect
            pieces = connect(pieces, stop, route_settings)
        route = describe_route(pieces,route_settings,metadata)
        if stop is None and refined and not route["validated"]:
            pieces, refined = [coarse_piece], False
            route = describe_route(pieces,route_settings,metadata)
            warnings_.append("The refined route failed the export check; the coarse route is reported instead.")
        cascade = corridor_record.get("cascade") or {}
        # A used cascade route replaces the rounded 8-direction fallback: a lattice route, so plainly valid (never optimal).
        fallback = found.status=="grid_fallback" and not (cascade.get("used") and refined)
        route.update(optimal=found.optimal and route["validated"] and not refined and not corridor_record.get("centreline_detour"),
                     status="valid" if found.status=="grid_fallback" and not fallback else found.status,
                     corridor_id=entry["corridor"]["id"] if entry.get("corridor") else None,search=corridor_record)
        if found.status=="grid_fallback" and not fallback:
            route["optimal"] = False
            warnings_.append(f"The coarse lattice found no route, but the {cascade['resolution_m']:.3g} m intermediate-resolution lattice did; "
                             "that route is reported. Optimality is not proven.")
        if refine_requested and route["validated"] and not cancelled():
            check = fine_check(route,terrain,metadata,route_settings,cancelled)
            if check:
                route["fine_check"] = check
                if not check["passed"]:
                    # Breaks a limit on the finest data: never optimal; a plain "valid" becomes exportable-but-unverified.
                    route["optimal"] = False
                    if route["status"]=="valid":
                        route["status"] = "valid_coarse_only"
        if refined:
            corridor_record["coarse_optimal"] = found.optimal
            note = sampling_note(route)
            if note:
                route["sampling_note"] = note
        if route_settings.profile != settings.profile:
            route["escalated_from"] = settings.profile
        if repairs:
            route["loop_repairs"] = repairs
            warnings_.append("The route crossed its own track; " + (
                f"a non-crossing route was found after {repairs} re-search(es) that forbid one pass through a crossing. Optimality is not proven."
                if found.status!="grid_fallback" and not found.metrics["self_crossings"] else
                f"{repairs} re-search(es) could not remove the crossing; the rounded 8-direction route is reported instead."
                if fallback else f"{repairs} re-search(es) could not remove the crossing; the intermediate-resolution route is reported instead."
                if found.status=="grid_fallback" else f"{repairs} re-search(es) could not remove the crossing, so the route is not exportable."))
        route["warnings"] = warnings_
        return route

    candidates = sorted((e for e in solved if e["found"].metrics is not None),key=lambda e:(not usable(e["found"]),e["found"].metrics["objective_cost"]))
    routes = []
    for i,entry in enumerate(candidates):
        if i and (cancelled() or not usable(entry["found"])):
            continue
        progress({"phase":f"finishing route {i+1} of {len(candidates)}"})
        try:
            routes.append(finish(entry,winning=i==0))
        except InvalidRoute:
            if stop is None:
                raise
    if routes:
        # Rank by validated cost; alternatives must be validated and within the viability threshold of the best.
        routes.sort(key=lambda r:(not r["validated"],r["cost"]))
        best_cost = routes[0]["cost"]
        keep, discarded = [routes[0]], []
        for route in routes[1:]:
            gap = (route["cost"]/best_cost-1)*100
            if route["validated"] and gap <= settings.max_cost_increase_pct+1e-9:
                keep.append(route)
            else:
                discarded.append({"corridor_id":route["corridor_id"],"cost":route["cost"],"validated":route["validated"],"gap_pct":gap})
        result["screen"]["discarded"] = discarded
        for rank,route in enumerate(keep,1):
            route.update(rank=rank,gap_pct=(route["cost"]/best_cost-1)*100)
        best = keep[0]
        best_entry = next(e for e in candidates if e["found"].metrics["objective_cost"] is not None and
                          (e.get("corridor") or {}).get("id")==best["corridor_id"])
        found = best_entry["found"]
        # The reported route's claim: refined routes and routes failing the fine check are never optimal (coarse_optimal keeps pass 1's).
        record.update(best.pop("search"),optimal=best["optimal"],status=found.status,loop_repairs=best_entry["repairs"])
        if found.status=="grid_fallback" and best["status"]!="grid_fallback":
            result["warnings"].remove(fallback_warning)
        for route in keep[1:]:
            # Alternatives keep only their refinement records (with each attempt's runtime_s).
            refinement = route.pop("search",{}).get("refinement")
            if refinement is not None:
                route["search"] = {"refinement":refinement}
        result["warnings"] += best.pop("warnings")
        for route in keep:
            result["warnings"] += fine_check_warnings(route)
        if best.pop("sampling_note",None):
            result["warnings"] = [sampling_note(best) if w==sampling_warning else w for w in result["warnings"]]
        if best.get("escalated_from"):
            result["warnings"].append(f"No route under {settings.profile} ({tried[0]['status']}); found under {route_settings.profile}. "
                                      "Escalated searches use that profile's preset limits, not custom constraint overrides.")
        if len(keep) > 1:
            result["warnings"].append(f"{len(keep)-1} alternative corridor(s) within {settings.max_cost_increase_pct:g}% of the best route's cost are listed after it.")
        if not result["screen"].get("complete",True):
            result["warnings"].append(f"More than {screen.MAX_CORRIDORS} distinct corridors are viable; only the cheapest by the screen were searched "
                                      f"({result['screen']['unrepresented_area_km2']:.2f} km² of the viable region unrepresented).")
        if result["screen"].get("missed_by_screen"):
            result["warnings"].append("The whole-area proof found a cheaper route outside every screened corridor; it is reported, and the screen margins may need recalibration.")
        result["routes"] = keep
        cost = best["cost"]
        if found.status not in ("cancelled","memory_limit"):
            # A best route that breaks a limit on the finest data makes the run valid_coarse_only too.
            status = ("valid_coarse_only" if best["status"]=="valid_coarse_only" else "valid") if best["validated"] else "validation_failed"
        bound, edge = exit_bound(terrain,start,goal,route_settings.weights,max_grade_pct=route_settings.constraints.max_grade_pct), edge_distance(found.metrics["points"],terrain)
        best["area_sufficient"] = bool(bound>=found.metrics["objective_cost"])
        record.update(exit_lower_bound=bound,edge_distance_m=edge,area_sufficient=best["area_sufficient"])
        if not best["area_sufficient"]:
            margin = proving_margin(terrain,start,goal,settings.weights,found.metrics["objective_cost"])
            record["proving_margin_m"] = margin
            result["warnings"].append(area_warning(settings,requested,result.get("auto",{}),edge,margin))
    elif len(tried) > 1:
        result["warnings"].append(f"No route under any profile from {settings.profile} to {route_settings.profile} ("+", ".join(f"{t['profile']}: {t['status']}" for t in tried)+").")
    if found.status in ("time_limit","memory_limit") and not found.optimal:
        recommendation = budget_recommendation(settings,record,cost,h0,extent,native)
        if recommendation:
            result["recommendation"] = recommendation
            result["warnings"].append(f"The search did not finish within its {settings.time_limit_s:g} s budget. Estimated to finish: resolution_m={recommendation['resolution_m']:g}, "
                                      f"buffer_m={recommendation['buffer_m']:g} ({recommendation['reason']}; an estimate, not a guarantee).")
    # An interrupted run reports the interruption; a completed candidate stays in routes.
    result["status"] = status
    result["search_s"] = time.monotonic()-search_began
    result["total_s"] = time.monotonic()-began
    return result


# Longest side (pixels) of the viable-region overlay.
OVERLAY_SIDE = 1000


def viable_overlay(mask, metadata):
    """The viable region as a translucent PNG data URL with WGS84 bounds, like the live view."""
    import base64
    step = max(1,math.ceil(max(mask.shape)/OVERLAY_SIDE))
    small = mask[::step,::step]
    t = Affine(*metadata["transform"])
    transform = Affine(t.a*step,0,t.c,0,t.e*step,t.f)
    rgba = np.zeros((4,)+small.shape,np.uint8)
    rgba[0], rgba[1], rgba[2] = 214, 120, 30
    rgba[3] = np.where(small,90,0).astype(np.uint8)
    image = _png(rgba,transform,metadata["crs"])
    return {"url":"data:image/png;base64,"+base64.b64encode(image["png"]).decode(),"bounds":image["bounds"]}


def grid_check(terrain, start, goal, route_settings, cancelled, progress):
    """8-neighbour search under the same limits, without a turn radius.

    Run when the lattice search exhausts its graph, or its only route crosses itself: it tells
    "this terrain model has no route" from "the lattice's turns could not form one". Diagnostic
    only; its route is not reported.
    """
    progress({"phase":"no route found; checking with an 8-direction grid search"})
    found = search(terrain,start,goal,replace(route_settings.constraints,min_turn_radius_m=0),route_settings.weights,construction=False,
                   time_limit_s=min(GRID_CHECK_S,route_settings.time_limit_s),memory_limit_mb=route_settings.memory_limit_mb,cancelled=cancelled)
    return {"status":found.status,"length_m":found.metrics["distance_m"] if found.metrics else None,
            "self_crossings":found.metrics["self_crossings"] if found.metrics else None,"expanded":found.expanded,"runtime_s":found.runtime_s}, found


# Fallback corners are rounded slightly wider than min_turn_radius_m, so the cubic's peak curvature stays inside it.
ROUNDING_MARGIN = 1.05
# Grade/side-slope tightening (percentage points) of the 8-direction re-searches tried when a rounded
# route breaks a limit: rounding moves the line up to a metre, which can reach a steeper sample.
FALLBACK_MARGINS_PCT = (1, 2, 4)


def grid_fallback(terrain, start, goal, route_settings, grid_route, cancelled):
    """Rounded 8-direction route meeting every limit, or None. When rounding breaks a grade or
    side-slope limit, the 8-direction search is repeated under limits tightened by each of
    FALLBACK_MARGINS_PCT (within GRID_CHECK_S), and its rounded route is validated against the real ones."""
    limits = route_settings.constraints
    deadline = time.monotonic()+min(GRID_CHECK_S,route_settings.time_limit_s)
    for margin in (0,)+FALLBACK_MARGINS_PCT:
        if margin:
            if cancelled() or time.monotonic() >= deadline:
                return None
            tight = replace(limits,min_turn_radius_m=0,max_grade_pct=limits.max_grade_pct-margin,
                            sustained_grade_pct=max(limits.sustained_grade_pct-margin,0),max_side_slope_pct=limits.max_side_slope_pct-margin)
            grid_route = search(terrain,start,goal,tight,route_settings.weights,construction=False,time_limit_s=deadline-time.monotonic(),
                                memory_limit_mb=route_settings.memory_limit_mb,cancelled=cancelled)
        if grid_route.metrics is None:
            return None
        if grid_route.metrics["self_crossings"]:
            continue
        rounded = round_corners(terrain,start,goal,grid_route.segments,limits,route_settings.weights)
        if rounded is not None and not rounded[1]["self_crossings"]:
            return rounded
    return None


def round_corners(terrain, start, goal, segments, limits, weights):
    """Turn an 8-direction route into one meeting min_turn_radius_m: straight legs joined by arcs.

    Collinear grid steps are merged into legs; each corner is replaced by a cubic approximating a
    circular arc of radius min_turn_radius_m*ROUNDING_MARGIN (tangent length R*tan(turn/2), arm
    4/3*R*tan(turn/4)), which must fit within half of each adjacent leg. Returns (segments,
    metrics) from validate_route, or None when a corner cannot be rounded or the rounded line
    breaks a limit. Never optimal: it is a fallback for when the lattice finds no usable route.
    """
    points = [segments[0].points[0]]+[s.points[-1] for s in segments]
    legs = [np.asarray(points[0],float)]
    for p in points[1:]:
        p = np.asarray(p,float)
        if len(legs) >= 2:
            a, b = legs[-2], legs[-1]
            if abs((b-a)[0]*(p-b)[1]-(b-a)[1]*(p-b)[0]) < 1e-9 and np.dot(b-a,p-b) > 0:
                legs[-1] = p
                continue
        legs.append(p)
    radius = limits.min_turn_radius_m*ROUNDING_MARGIN
    spacing = min(terrain.dx,terrain.dy)/4
    out, cursor = [], legs[0]
    for i in range(1,len(legs)-1):
        a, b, c = legs[i-1], legs[i], legs[i+1]
        h0, h1 = math.atan2(*(b-a)[::-1]), math.atan2(*(c-b)[::-1])
        turn = abs(math.atan2(math.sin(h1-h0),math.cos(h1-h0)))
        if radius <= 0 or turn < 1e-9:
            continue
        if turn > math.radians(170):
            return None
        tangent = radius*math.tan(turn/2)
        if tangent > min(np.linalg.norm(b-a),np.linalg.norm(c-b))/2:
            return None
        p0, p1 = b-tangent*(b-a)/np.linalg.norm(b-a), b+tangent*(c-b)/np.linalg.norm(c-b)
        if np.linalg.norm(p0-cursor) > 1e-9:
            out.append(straight(cursor,p0,spacing))
        out.append(bezier(p0,p1,h0,h1,spacing,arm=4/3*radius*math.tan(turn/4)))
        cursor = p1
    if radius <= 0:
        out = [straight(legs[i],legs[i+1],spacing) for i in range(len(legs)-1)]
    elif np.linalg.norm(legs[-1]-cursor) > 1e-9:
        out.append(straight(cursor,legs[-1],spacing))
    try:
        return out, validate_route(terrain,out,start,goal,limits,weights)
    except InvalidRoute:
        return None


def follow_features(piece, settings, cancelled):
    """Try real centreline detours between nearby vertices on a single-grid hiking alignment.

    These are extra candidates outside the finite lattice. Round all joins and validate
    the complete route including steep state. Never feed the result back as a proof.
    """
    from scipy.spatial import cKDTree
    from .roads import project
    terrain = piece.terrain
    if not terrain.walk or not piece.segments:
        return piece
    original = [piece.segments[0].points[0]]+[seg.points[-1] for seg in piece.segments]
    tree = cKDTree(original)
    best = validate_route(terrain,piece.segments,piece.start,piece.goal,settings.constraints,settings.weights)
    winner = piece
    radius = max(10.,2*max(terrain.dx,terrain.dy))
    for points in terrain.walk.paths:
        if cancelled():
            break
        distances, indices = tree.query(points,distance_upper_bound=radius)
        near = indices[np.isfinite(distances)]
        if len(near)<2:
            continue
        a,b = int(near.min()),int(near.max())
        if b-a < 2:
            continue
        line = points[np.r_[True,np.linalg.norm(np.diff(points,axis=0),axis=1)>1e-6]]
        if len(line)<2:
            continue
        _,first,p = project(line,original[a])
        _,last,q = project(line,original[b])
        along = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(line,axis=0),axis=1))]
        inside = line[(along>min(first,last)+1e-6)&(along<max(first,last)-1e-6)]
        if first>last:
            inside = inside[::-1]
        via = [*original[:a+1]]
        if np.linalg.norm(p-via[-1])>1e-5:
            via.append(p)
        via.extend(inside)
        if np.linalg.norm(q-original[b])>1e-5:
            via.append(q)
        via.extend(original[b:])
        if any(np.linalg.norm(x-y)<1e-6 for x,y in zip(via,via[1:])):
            continue
        segments = [straight(x,y,max(terrain.dx,terrain.dy)) for x,y in zip(via,via[1:])]
        candidate = round_corners(terrain,piece.start,piece.goal,segments,settings.constraints,settings.weights)
        if not candidate or candidate[1]["self_crossings"] or candidate[1]["objective_cost"]>=best["objective_cost"]-1e-6:
            continue
        trial = replace(piece,segments=candidate[0])
        if describe_route(trial,settings)["validated"]:
            best,winner = candidate[1],trial
    return winner


def grid_check_warning(check, route_settings, resolution_m):
    profile = route_settings.profile
    if check["status"]=="valid":
        crossing = " (it crosses itself too)" if check.get("self_crossings") else ""
        return (f"No usable route was found under {profile}, but an 8-direction grid search (straight steps, no turn radius) found one of "
                f"{check['length_m']/1000:.1f} km{crossing} within the same grade, steep-section and side-slope limits: a route probably exists that "
                "the trail search's turns could not form here. Try a finer resolution_m or a wider search area.")
    if check["status"]=="infeasible":
        return (f"An 8-direction grid search under the same limits also found no route, so this {resolution_m:g} m terrain model has none "
                f"under {profile}. Finer data, a wider search area or other endpoints may change that.")
    return f"An 8-direction grid search under the same limits did not finish ({check['status']}), so it is unknown whether a route exists."


# The cascade runs when at least this share of the route's length lies on refinable data.
CASCADE_MIN_SHARE = .3
# Smallest margin (m) of the cascade's window around the coarse route.
CASCADE_MARGIN_M = 300
# Heuristic weights of the cascade's anytime ladder, used when the coarse line does not hold on the
# intermediate grid (no incumbent): weighted A* at falling weights, then exact seeded with the best route.
# A single exact search there can spend its whole time_limit_s without finding a route. No 1.5 rung: on
# 15km-slocan-valley and hillside-polygon it found nothing in half the time left (263 s, 290 s).
CASCADE_LADDER = (10, 5, 3, 1)
# Once the ladder has a route, a weighted rung may use at most this share of the cascade's time left.
CASCADE_RUNG_SHARE = .5


def cascade_route(terrain, metadata, start, goal, settings, found, layers, solve, cancelled, progress, stage, live_for, winning=True):
    """Re-solve a corridor's route start to goal on an intermediate grid of about cascade_resolution_m (A4).

    The grid holds every dataset (mosaicked, so non-LiDAR cells keep coarse_grade_margin_pct) at
    coarse/n with n = floor(coarse / max(cascade_resolution_m, finest native under the route)) >= 2,
    in a window around the route, so its cell centres include the coarse ones. The search runs in
    the corridor's band (upsampled) plus a buffer around the coarse route, guided by relaxed fields
    on the intermediate data, with the coarse line as incumbent when it holds there; no vertex,
    heading or steep state is pinned. When the coarse line does not hold there, the search is the
    CASCADE_LADDER: weighted A* at falling weights, each restarted without an incumbent (once a route
    exists, for at most CASCADE_RUNG_SHARE of the time left), then exact with the cheapest route that
    does not cross itself (else the cheapest) as its incumbent, for the rest of the time; a memory
    limit, a cancel or a band without any route stops it. When the best route still crosses itself after
    loop repair, the cheapest non-crossing route any rung found is used (uncrossed_fallback). weighted:
    true when the reported route comes from a weighted rung that the exact rung did not complete on. It is a band search and never claims optimality. Only the
    winning route runs it (winning=False skips it: alternatives refine from their coarse route).
    Returns (record, coarse) where coarse is the dict refine_route takes (with "segments" and
    "h_field"), or None when the cascade is skipped or finds no usable route.
    """
    began = time.monotonic()
    record = {"status":"skipped","resolution_m":None,"band_km2":None,"expanded":0,"runtime_s":0.,"cost":None,"reason":None,"used":False,
              "weighted":False}
    def stop(reason, status="skipped"):
        record.update(status=status,reason=reason,runtime_s=time.monotonic()-began)
        return record, None
    if not settings.cascade_resolution_m:
        return stop("cascade_resolution_m = 0")
    if not winning:
        return stop("alternatives refine from their coarse route")
    segments = found.segments
    coarse_res = metadata["resolution_m"]
    _, tier_at = route_tiers(terrain,segments)
    natives = [metadata["tiers"][t]["native_m"] for t in set(tier_at) if t >= 0]
    n = int(math.floor(coarse_res/max(settings.cascade_resolution_m,min(natives,default=coarse_res))+1e-9))
    if n < 2:
        return stop(f"the {coarse_res:g} m grid is less than twice the intermediate spacing")
    tiers = refinable_tiers(metadata,settings)
    lengths = [float(np.linalg.norm(np.diff(s.points,axis=0),axis=1).sum()) for s in segments]
    share = sum(l for k,l in enumerate(lengths) if tier_at[k] in tiers and tier_at[k+1] in tiers)/max(sum(lengths),1e-9)
    if share < CASCADE_MIN_SHARE:
        return stop(f"{share*100:.0f}% of the route lies on finer data (at least {CASCADE_MIN_SHARE*100:.0f}% needed)")
    line = np.concatenate([segments[0].points[:1]]+[s.points[1:] for s in segments])
    separation = settings.alternative_separation_m
    margin = max(screen.band_width(terrain,separation,4),CASCADE_MARGIN_M)*metadata.get("grid_scale_factor",1.)
    try:
        bounds,mid_res = fine_window(_to_proj(line,metadata),metadata,n,margin)
        window = {"bounds":bounds,"resolution_m":mid_res,"grid_scale_factor":metadata["grid_scale_factor"]}
        dem,meta_m,_,src = prepare_dem(settings,cancelled,window=window)
    except MemoryError:
        return stop("the intermediate grid does not fit the memory budget")
    except InterruptedError:
        return stop("cancelled","cancelled")
    record["resolution_m"] = mid_res
    mid = terrain_with_layers(dem,meta_m,layers,src,settings.search_polygon,settings)
    offset = frame_offset(metadata,meta_m)
    start_m, goal_m = mid.cell(line[0]+offset), mid.cell(line[-1]+offset)
    if not (mid.valid_cell(*start_m) and mid.valid_cell(*goal_m)):
        return stop("an endpoint cell has no data or is blocked on the intermediate grid","infeasible")
    corridor = (solve or {}).get("corridor")
    viable = upsample_mask(corridor,terrain,mid,offset) if corridor is not None else np.zeros(mid.elevation.shape,bool)
    limits, weights = settings.constraints, settings.weights
    # The corridor's band and the cells near the coarse route (twice as wide without a band); once wider
    # when the relaxed fields cannot join the endpoints in it.
    for factor in ((1. if corridor is not None else 2.),4.):
        band = (viable | screen.route_buffer(line+offset,mid,screen.band_width(mid,separation,factor))) & ~mid.blocked
        banded = mid.with_blocked(mid.blocked | ~band)
        f = screen.fields(banded,start_m,goal_m,limits,weights)
        if np.isfinite(f.forward[goal_m]):
            break
    else:
        return stop("infeasible on intermediate data: the relaxed fields do not join the endpoints in the band","infeasible")
    record["band_km2"] = float(band.sum()*mid.dx*mid.dy/1e6)
    h = screen.heuristic_field(f)
    # The coarse line re-measured on the intermediate data is the incumbent when it holds there.
    shifted = [resample(translated(seg,offset),min(mid.dx,mid.dy)/4) for seg in segments]
    incumbent = None
    try:
        validate_route(banded,shifted,start_m,goal_m,limits,weights)
        incumbent = shifted
        record["coarse_line"] = "valid"
    except InvalidRoute as exc:
        record["coarse_line"] = str(exc)
    mid_stage = lambda label,points: stage(label,to_wgs84(points,meta_m)) if len(points) else None
    candidate = lambda segments_,metrics: mid_stage(f"cascade route · cost {metrics['objective_cost']:.0f}",metrics["points"])
    live = live_for(mid,meta_m)
    progress({"phase":f"cascade: corridor at {mid_res:.3g} m"})
    # One time_limit_s for the whole cascade: preparing the grid and the relaxed fields count against it.
    deadline = began+settings.time_limit_s
    ladder = CASCADE_LADDER if incumbent is None else (1,)
    attempts, rungs, origin, uncrossed, best, exact_done = [], [], {}, {}, None, False
    def seen(segments_, metrics, weight):
        # Weighted routes often cross themselves: keep the cheapest one that does not (the exact rung's incumbent).
        origin[id(segments_)] = weight
        if not metrics["self_crossings"] and metrics["objective_cost"] < uncrossed.get("cost",math.inf):
            uncrossed.update(cost=metrics["objective_cost"],segments=segments_,metrics=metrics)
        candidate(segments_,metrics)
    for weight in ladder:
        now = time.monotonic()
        if rungs and (cancelled() or now >= deadline):
            break
        if rungs:
            progress({"phase":f"cascade: corridor at {mid_res:.3g} m, weight {weight:g}"})
        # A weighted rung restarts without an incumbent: seeded, it would stop at once (w x h(start) above the
        # incumbent proves it w-suboptimal) or search like an exact one. Once a route exists it gets at most
        # CASCADE_RUNG_SHARE of the time left, so the exact rung, seeded with the best route, keeps the rest.
        seed = incumbent if weight==1 and len(ladder)==1 else (uncrossed.get("segments",best.segments if best else None) if weight==1 else None)
        until = deadline if weight==1 or best is None else now+(deadline-now)*CASCADE_RUNG_SHARE
        found_w,tried = solve_route(banded,start_m,goal_m,settings,until,cancelled,progress,lambda s_,m,w=weight: seen(s_,m,w),mid_stage,live,
                                    corridor=band,h_field=h,incumbent=seed,heuristic_weight=weight)
        attempts += tried
        rungs.append({"weight":weight,"seeded":seed is not None,"status":found_w.status,"expanded":found_w.expanded,"runtime_s":found_w.runtime_s,
                      "cost":found_w.metrics["objective_cost"] if found_w.metrics else None})
        if weight==1 or (found_w.metrics is not None and (best is None or found_w.metrics["objective_cost"] < best.metrics["objective_cost"])):
            best = found_w  # the exact rung's result holds its incumbent when it found nothing cheaper
        exact_done = weight==1 and found_w.status=="valid"
        if found_w.status in ("memory_limit","cancelled") or (best is None and found_w.status in ("infeasible","corridor_exhausted")):
            break  # a lower weight needs more memory; or the band holds no route at all
    found_m = best if best is not None else found_w
    found_m,repairs = repair_loops(banded,start_m,goal_m,settings,found_m,attempts,deadline,cancelled,progress,candidate,mid_stage,live,
                                   corridor=band,h_field=h)
    fallback = False
    if len(ladder) > 1:
        record["ladder"] = rungs
        if not usable(found_m) and uncrossed:
            # The best route crosses itself and no repair fixed it in time: the cheapest one that does not.
            found_m, exact_done, fallback = replace(found_m,segments=uncrossed["segments"],metrics=uncrossed["metrics"]), False, True
            record["uncrossed_fallback"] = True
    found_m.optimal = False
    # A route from a weighted rung is weighted unless the exact rung completed on it (or a loop repair replaced it;
    # loop_repairs still counts the repairs tried when the fallback then discards their route).
    record["weighted"] = origin.get(id(found_m.segments)) not in (None,1) and not exact_done and (fallback or not repairs)
    record.update(status=found_m.status,expanded=sum(a["expanded"] for a in attempts),loop_repairs=repairs,runtime_s=time.monotonic()-began)
    if not usable(found_m):
        record["reason"] = ("its only route crosses itself" if found_m.metrics is not None else
                            f"no route on the intermediate data ({found_m.status})")
        return record, None
    record["cost"] = found_m.metrics["objective_cost"]
    mid_stage(f"cascade route · cost {record['cost']:.0f}",found_m.metrics["points"])
    record["moved"] = not screen.same_corridor(screen.route_shape(found.metrics["points"],terrain),
                                               screen.route_shape(np.asarray(found_m.metrics["points"])-offset,terrain),
                                               separation,settings.max_overlap_pct)
    _, mid_tiers = route_tiers(mid,found_m.segments)
    return record, {"terrain":mid,"metadata":meta_m,"start":start_m,"goal":goal_m,"refined":True,"segments":found_m.segments,"h_field":h,
                    "native_m":majority_native(meta_m,mid_tiers,coarse_res)}


def refine_with_retries(terrain, metadata, start, goal, route_settings, found, layers, native, settings, record, result,
                        cancelled, progress, stage, local_stage, live_for, coarse_live, publish, solve=None, winning=True):
    """Refine the coarse route; if finer data reject a stretch, re-solve pass 1 around it and refine again.

    First, for the winning route only, the cascade (cascade_route, its own time_limit_s) re-solves it on an intermediate
    grid; when it finds one, that route is refined instead and reported if the refined route
    validates and the finer data reject none of it. Otherwise (skipped, no route, an intermediate route that fails
    validation before refinement and so is not refined, or a refined route that fails validation) the coarse
    route is refined as before; when the refined cascade
    route validates but has rejected stretches, the coarse route is refined too, with its own
    time_limit_s, and the better of the two by the score below is kept (the cascade never makes a
    result worse). Refining the coarse route: each re-solve blocks the coarse cells under the rejected pieces
    (search only) and gets a fresh time_limit_s; refinement shares one time_limit_s across all
    attempts. The attempt with the fewest stretches never checked on the finer data (time ran out, or no
    transition point), then the fewest
    rejected stretches, then validated, then the lowest cost wins (refine_score). solve
    (corridor, h_field) keeps the cascade and the re-solves inside the route's corridor.
    Returns (pieces, refined).
    """
    solve = solve or {}
    def checkpoint(pieces):
        route = describe_route(pieces,route_settings,metadata)
        if route["validated"]:
            publish(result | {"routes":[route | {"optimal":False,"status":"refining"}]})
    def rejected_of(records):
        """Stretches the finer data reject, wholly or in some pieces."""
        return [r for r in records if r["status"]=="infeasible on finer data" or
                (r["status"]=="partly refined" and any(map(rejects,r.get("pieces",[]))))]
    def refine_score(records, route):
        """Lower is better: stretches never checked on the finer data (unknown: time ran out before them, or no
        transition point where the datasets agree; so an attempt cannot win by rejecting nothing), then
        rejected stretches, then not validated, then cost."""
        return (sum(1 for r in records if r.get("unmeasured") or r.get("no_transition")),len(rejected_of(records)),
                not route["validated"],route["cost"])
    record["cascade"],mid = cascade_route(terrain,metadata,start,goal,route_settings,found,layers,solve,cancelled,progress,stage,live_for,winning)
    refine_deadline = time.monotonic()+settings.time_limit_s
    attempts, cascaded = [], None
    if mid is not None:
        cascade = record["cascade"]
        unrefined = describe_route([Piece(mid["terrain"],mid["metadata"],mid["start"],mid["goal"],mid["segments"],native_m=mid["native_m"],
                                          dataset=tier_summary(mid["terrain"],mid["metadata"],[s.points[0] for s in mid["segments"]]+[mid["segments"][-1].points[-1]]),
                                          resolution_m=mid["metadata"]["resolution_m"],refined=True,grid="intermediate")],route_settings,metadata)
        if not unrefined["validated"] or unrefined["metrics"]["self_crossings"]:
            # Refining cannot repair the stretches left on the intermediate grid: refine the coarse route instead.
            cascade["used"] = False
            cascade["reason"] = ("the intermediate route failed validation before refinement ("
                                 + "; ".join(unrefined.get("validation_errors") or ["it crosses itself"]) + "); the coarse route was refined instead")
            mid = None
        else:
            publish(result | {"routes":[unrefined | {"optimal":False,"status":"refining"}]})
    if mid is not None:
        progress({"phase":"refining the cascade route on finer data"})
        clock = time.monotonic()
        pieces,records,warnings_ = refine_route(mid,route_settings,mid["segments"],layers,refine_deadline,cancelled,progress,stage,live_for,
                                                checkpoint,h_field=mid["h_field"])
        route = describe_route(pieces,route_settings,metadata)
        score = refine_score(records,route)
        attempts.append({"attempt":"cascade","stretches":records,"unmeasured":score[0],"rejected":score[1],"cost":route["cost"],
                         "validated":route["validated"],"runtime_s":time.monotonic()-clock})
        if route["validated"] and not route["metrics"]["self_crossings"]:
            if cascade["moved"]:
                warnings_.insert(0,f"The {cascade['resolution_m']:.3g} m intermediate search moved the route more than "
                                   f"{settings.alternative_separation_m:g} m from the coarse corridor; the coarse corridor was only a guide.")
            if not score[0] and not score[1]:
                cascade["used"] = True
                record["refinement"] = attempts
                result["warnings"] += warnings_
                return pieces,True
            # The finer data reject part of it, or never checked part of it: refine the coarse route too (its own
            # time_limit_s) and keep the better of the two.
            cascaded = (score,pieces,warnings_)
            refine_deadline = time.monotonic()+settings.time_limit_s
        else:
            cascade["reason"] = ("the refined intermediate route failed validation" if not route["validated"] else
                                 "its route crosses itself once refined") + "; the coarse route was refined instead"
            # The coarse route gets its own refinement budget, as when the cascade is skipped.
            refine_deadline = time.monotonic()+settings.time_limit_s
    coarse = {"terrain":terrain,"metadata":metadata,"start":start,"goal":goal,"native_m":native}
    restricted, segments = terrain, found.segments
    best = None
    for attempt in range(MAX_REFINE_RETRIES+1):
        progress({"phase":"refining stretches on finer data"+(f" (re-solve {attempt})" if attempt else "")})
        clock = time.monotonic()
        pieces,records,warnings_ = refine_route(coarse,route_settings,segments,layers,refine_deadline,cancelled,progress,stage,live_for,checkpoint,
                                                h_field=solve.get("h_field"))
        rejected = rejected_of(records)
        route = describe_route(pieces,route_settings,metadata)
        score = refine_score(records,route)
        attempts.append({"attempt":attempt,"stretches":records,"unmeasured":score[0],"rejected":len(rejected),"cost":route["cost"],
                         "validated":route["validated"],"runtime_s":time.monotonic()-clock})
        if best is None or score < best[0]:
            best = (score,pieces,warnings_)
        if not rejected or attempt==MAX_REFINE_RETRIES or cancelled() or time.monotonic() >= refine_deadline:
            break
        # Block the coarse cells under the rejected stretches and solve pass 1 again.
        blocked = restricted.blocked.copy()
        rr, cc = np.ogrid[:blocked.shape[0],:blocked.shape[1]]
        keep = np.zeros(blocked.shape,bool)
        for r0,c0 in (start,goal):
            keep |= np.hypot((rr-r0)*terrain.dy,(cc-c0)*terrain.dx) <= 2*terrain.dx
        line = np.concatenate([s.points for s in segments])
        along = np.r_[0,np.cumsum(np.linalg.norm(np.diff(line,axis=0),axis=1))]
        for piece in (p for r in rejected for p in r["pieces"] if rejects(p)):
            inner = line[(along > piece["from_m"]+2*terrain.dx) & (along < piece["to_m"]-2*terrain.dx)]
            for p in inner:
                blocked[terrain.cell(p)] = True
        restricted = restricted.with_blocked(blocked & ~keep | (restricted.blocked & keep))
        progress({"phase":f"re-solving the coarse route around {len(rejected)} stretch(es) the finer data reject"})
        deadline = time.monotonic()+settings.time_limit_s
        again,more = solve_route(restricted,start,goal,route_settings,deadline,cancelled,progress,stage=local_stage,live=coarse_live,**solve)
        again,_ = repair_loops(restricted,start,goal,route_settings,again,more,deadline,cancelled,progress,lambda s,m:None,local_stage,coarse_live,**solve)
        if again.metrics is None or again.metrics["self_crossings"]:
            break
        segments = again.segments
    if cascaded is not None:
        # By refine_score: fewest unchecked stretches, then rejected ones, then validated, then the lower cost (the cascade wins ties).
        if cascaded[0] <= best[0]:
            best = cascaded
            record["cascade"]["used"] = True
        else:
            record["cascade"]["reason"] = "the finer data reject or never checked part of the refined intermediate route, and refining the coarse route scores better"
    score,pieces,warnings_ = best
    record["refinement"] = attempts
    result["warnings"] += warnings_
    return pieces,any(p.refined for p in pieces)


def fine_check(route, terrain, metadata, settings, cancelled):
    """Independent check of a reported route on each refinable dataset under it (validation.fine_check).

    Every run of route vertices whose coarse cell came from a refinable tier is checked on that tier
    alone, in a window around the run: a run inside pieces searched on that tier alone (grid "fine")
    at the spacing those pieces were searched at (route["pieces"] resolution_m, e.g. 2.5 m after a 5 m
    cascade), any other run (coarse pieces, pieces kept on the cascade's intermediate grid) at the
    tier's refinement spacing. Each stretch and violation records that spacing and whether it lies
    in a refined piece. Returns {passed, resolution_m, stretches, violations} (metres along the
    route), or None when no refinable data lie under the route.
    """
    tiers = refinable_tiers(metadata,settings)
    if not tiers or terrain.datasets is None:
        return None
    coords = route["coordinates"]
    distance = [p[0] for p in route["metrics"]["profile"]]
    local = from_wgs84(coords,metadata)
    rows, cols = terrain.elevation.shape
    tier_at = []
    for p in local:
        r, c = terrain.cell(p)
        tier_at.append(int(terrain.datasets[min(max(r,0),rows-1),min(max(c,0),cols-1)]))
    k = metadata.get("grid_scale_factor",1.)
    coarse = abs(Affine(*metadata["transform"]).a)
    pieces = route.get("pieces") or []
    def searched(d, t):
        """Spacing a vertex at distance d on tier t was searched at: that of its piece when it was searched on
        tier t's resolution class alone (grid "fine", native within x1.1), else None."""
        piece = next((p for p in pieces if d < p["to_m"]), pieces[-1]) if pieces else None
        if not piece or piece.get("grid")!="fine" or t not in tiers:
            return None
        native = metadata["tiers"][t]["native_m"]
        return piece["resolution_m"] if max(piece["native_m"],native) <= 1.1*min(piece["native_m"],native) else None
    spacing_at = [searched(d,t) for d,t in zip(distance,tier_at)]
    stretches, violations = [], []
    i, last = 0, len(coords)-1
    while i <= last:
        t, j = tier_at[i], i
        while j < last and tier_at[j+1]==t and spacing_at[j+1]==spacing_at[i]:
            j += 1
        if t in tiers and not cancelled():
            a, b = max(i-1,0), min(j+1,last)  # include the segments into and out of the run
            info = metadata["tiers"][t]
            n = tiers[t]
            if spacing_at[i]:
                m = round(coarse/spacing_at[i])
                if m >= 1 and abs(coarse/m-spacing_at[i]) <= 1e-6*coarse:  # the pieces' grid is the coarse grid split m ways
                    n = m
            stretch = {"dataset":info["label"],"from_m":float(distance[a]),"to_m":float(distance[b]),"refined":spacing_at[i] is not None}
            try:
                bounds,fine_res = fine_window(_to_proj(local[a:b+1],metadata),metadata,n,2*terrain.dx*k)
                window = {"bounds":bounds,"resolution_m":fine_res,"grid_scale_factor":metadata["grid_scale_factor"]}
                dem,meta_f,_,_ = prepare_dem(settings,cancelled,window=window,tiers=[info["key"]])
            except (MemoryError,InterruptedError) as exc:
                stretch["unchecked"] = "the fine grid does not fit the memory budget" if isinstance(exc,MemoryError) else "cancelled"
            else:
                stretch["resolution_m"] = fine_res
                for v in validation.fine_check(coords[a:b+1],np.asarray(dem),meta_f,settings.constraints,lidar=info["lidar"]):
                    violations.append({"dataset":info["label"]} | v | {"from_m":v["from_m"]+distance[a],"to_m":v["to_m"]+distance[a],
                                                                     "refined":stretch["refined"],"resolution_m":fine_res})
            stretches.append(stretch)
        i = j+1
    if not stretches:
        return None
    spacing = [s["resolution_m"] for s in stretches if "resolution_m" in s]
    return {"passed":not violations,"resolution_m":min(spacing) if spacing else None,"stretches":stretches,"violations":violations}


def fine_check_warnings(route):
    """One warning per limit a route breaks on finer data (route["fine_check"])."""
    check = route.get("fine_check") or {}
    out = []
    for key,name in (("max_grade_pct","max grade"),("max_side_slope_pct","max side slope")):
        for refined in (False,True):
            found = [v for v in check.get("violations",[]) if key in v and bool(v.get("refined")) == refined]
            if found:
                worst = max(found,key=lambda v:v[key])
                datasets = ", ".join(sorted({v["dataset"] for v in found}))
                length = sum(v["to_m"]-v["from_m"] for v in found)
                cause = (f"the piece was refined at {worst['resolution_m']:.3g} m but breaks the limit on the finer data" if refined
                         else "the stretch was kept at the coarse spacing")
                out.append(f"{max(length,1):.0f} m of route {route.get('rank',1)} breaks {name} on {datasets} (worst {worst[key]:.0f}% at "
                           f"{worst['from_m']/1000:.2f} km); {cause}.")
    return out


def exportable(result):
    routes = [route for route in result.get("routes",[]) if route.get("validated")]
    if not routes:
        raise ValueError("No validated route available for export")
    return routes


def walking_features(route):
    """Split exported chords at actual match boundaries without changing track continuity."""
    if route.get("walk_sections"):
        profile = route["metrics"]["profile"]
        distances = np.array([sample[0] for sample in profile])
        for section in route["walk_sections"]:
            first = np.searchsorted(distances, section["from_m"]-1e-7)
            last = np.searchsorted(distances, section["to_m"]+1e-7)
            yield section, [list(point)+([height] if height is not None else [])
                            for point, (_, height, _) in zip(route["coordinates"][first:last], profile[first:last])]
        return
    profile = np.array(route["metrics"]["profile"])
    xy = np.asarray(route["coordinates"])
    dist = profile[:,0]
    for run in route["metrics"].get("surface_segments", []):
        a,b = run["start_m"],run["end_m"]
        steps = np.r_[a,dist[np.searchsorted(dist,a+1e-7):np.searchsorted(dist,b-1e-7)],b]
        points = np.column_stack([np.interp(steps,dist,col) for col in (*xy.T,profile[:,1])])
        yield run, points.tolist()


def geojson(result):
    features = []
    for route in exportable(result):
        if route.get("transfer"):
            leg = route["legs"][0]
            features.append(dict(type="Feature", geometry=dict(type="LineString",coordinates=leg["coordinates"]),
                                 properties=dict(route_id=route["id"],**{k:v for k,v in leg.items() if k!="coordinates"})))
            features.append(dict(type="Feature", geometry=dict(type="Point",coordinates=route["transfer"]["coordinates"]),
                                 properties=dict(mode="stop",parking_verified=False,route_id=route["id"])))
            if route["mode"] == "drive":
                continue
        if route.get("walk_sections") or route["metrics"].get("surface_segments"):
            for run,coords in walking_features(route):
                if run.get("source")=="osm_trail":
                    from .osm import ATTRIBUTION, COPYRIGHT
                    run = dict(run, attribution=ATTRIBUTION, copyright=COPYRIGHT)
                features.append(dict(type="Feature",geometry=dict(type="LineString",coordinates=coords),
                                     properties=dict(run,route_id=route["id"],rank=route.get("rank"),cost=route["cost"])))
            continue
        coordinates = [p+[route["metrics"]["profile"][i][1]] for i,p in enumerate(route["coordinates"])]
        geometry = {"type":"LineString","coordinates":coordinates} if len(coordinates)>1 else {"type":"Point","coordinates":coordinates[0]}
        features.append({"type":"Feature","geometry":geometry,"properties":{"id":route["id"],"metrics":{k:v for k,v in route["metrics"].items() if k!="profile"},
                         **{key:route.get(key) for key in ("cost","cost_terms","optimal","status","profile","escalated_from","rank","corridor_id","gap_pct")}}})
    return {"type":"FeatureCollection","features":features,"settings":result.get("settings"),"provenance":result.get("metadata"),"warnings":result.get("warnings",[])}


def gpx(result):
    root = ET.Element("gpx",version="1.1",creator="Trail Planner",xmlns="http://www.topografix.com/GPX/1/1")
    for route in exportable(result):
        if route.get("transfer"):
            lon,lat = route["transfer"]["coordinates"]
            wp = ET.SubElement(root,"wpt",lat=str(lat),lon=str(lon))
            ET.SubElement(wp,"name").text = f"Candidate stop {route['rank']} (parking unverified)"
    for route in exportable(result):
        if route.get("transfer"):
            drive = ET.SubElement(root,"trk")
            ET.SubElement(drive,"name").text = f"Drive {route['rank']} (unverified)"
            ET.SubElement(drive,"desc").text = "Access and parking unverified. Check directions and road conditions."
            segment = ET.SubElement(drive,"trkseg")
            for lon,lat in route["legs"][0]["coordinates"]:
                ET.SubElement(segment,"trkpt",lat=str(lat),lon=str(lon))
            if route["mode"]=="drive":
                continue
        trk = ET.SubElement(root,"trk")
        rank = route.get("rank")
        ET.SubElement(trk,"name").text = ("Trail alignment" if not rank or rank==1 else f"Alternative {rank-1} (+{route['gap_pct']:.1f}% cost)")+(
            f" ({route['profile']})" if route.get("escalated_from") else "")
        if route.get("walk_sections"):
            from .osm import ATTRIBUTION, COPYRIGHT
            ET.SubElement(trk,"desc").text = "Existing trails and terrain-validated connectors. "+ATTRIBUTION+" "+COPYRIGHT
        else:
            ET.SubElement(trk,"desc").text = "Validated against the recorded terrain model. "+"; ".join(result.get("warnings",[]))
        if route.get("walk_sections") or route["metrics"].get("surface_segments"):
            for run,coords in walking_features(route):
                seg = ET.SubElement(trk,"trkseg")
                for j,(lon,lat,*height) in enumerate(coords):
                    pt = ET.SubElement(seg,"trkpt",lat=str(lat),lon=str(lon))
                    if height:
                        ET.SubElement(pt,"ele").text = str(height[0])
                    if not j:
                        ET.SubElement(pt,"name").text = run.get("source", run.get("surface"))
                        if run.get("warnings"):
                            ET.SubElement(pt,"desc").text = ". ".join(run["warnings"])
            continue
        seg = ET.SubElement(trk,"trkseg")
        for (lon,lat),(_,height,_) in zip(route["coordinates"],route["metrics"]["profile"]):
            pt = ET.SubElement(seg,"trkpt",lat=str(lat),lon=str(lon))
            ET.SubElement(pt,"ele").text = str(height)
    return ET.tostring(root,encoding="utf-8",xml_declaration=True)
