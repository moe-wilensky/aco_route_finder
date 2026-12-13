"""A* on implicit grid/state-lattice graphs with bounded resources."""
from dataclasses import dataclass, field
from functools import lru_cache
import math
import threading
import time
import numba
import numpy as np
import psutil
from . import kernels
from . import road_walking
from .terrain import straight, bezier, translated, validate_route, lower_bound

# Seconds between live-view snapshots (explored-area counts and the leading partial route).
LIVE_VIEW_S = 2.
# Explored-area grid: at most this many cells per side.
VISITS_SIDE = 256
# Points kept in a live-view partial route.
FRONTIER_POINTS = 500
# Edge tables (kernels.build_tiles, or build_tiles_serial on one thread): cells per tile side,
# the pool cap (scaled down to a quarter of a lower memory limit; past it tiles are measured
# directly), the smallest grid that uses them and the expansions a search measures directly before
# it turns them on (plan step E7: a short search spends most of its time building tiles).
EDGE_TILE = 64
EDGE_TABLE_MAX_MB = 2048
EDGE_TABLE_MIN_CELLS = 20_000
EDGE_TABLE_AFTER = 20_000


def edge_entry_bytes(n_words):
    """Bytes per (cell, edge): ok uint8, cost float64, n_words uint64 words of steep bits (kernels.steep_words)."""
    return 1+8+8*n_words


# Hash-table load (states / slots) at which the store doubles; once a doubling would not fit the memory
# limit, the table fills to TABLE_LOAD_FULL instead (slower probing) before the search stops.
TABLE_LOAD = .5
TABLE_LOAD_FULL = .75
# Initial slots of the steep-state dominance front (one per (cell, heading) holding a steep-run state).
FRONT_SLOTS = 1<<10
# _Store.edge is int16 with the EMPTY (-1) sentinel: a library has fewer edges than this.
EDGE_INDEX_LIMIT = np.iinfo(np.int16).max


def set_threads(workers):
    """Threads the edge-table builder uses in the calling thread (numba.set_num_threads is per thread):
    workers, at most NUMBA_NUM_THREADS, or 1 without a threading layer. Returns the count set."""
    if not kernels.threading_layer():
        return 1
    threads = max(1, min(int(workers), numba.config.NUMBA_NUM_THREADS))
    numba.set_num_threads(threads)
    return threads


def build_threads():
    """Threads an edge-table build in the calling thread runs on (1: build_tiles_serial)."""
    return numba.get_num_threads() if kernels.threading_layer() else 1


class MemoryPool:
    """One budget for the own arrays (hash table, heap, edge tables) of searches running side by side
    (planner.parallel_tasks): a search may grow while every running search's own bytes plus the new arrays
    fit limit_mb. share_mb (limit_mb / tasks) still caps each search's edge-table pool."""
    def __init__(self, limit_mb, share_mb):
        self.limit_mb, self.share_mb = limit_mb, share_mb
        self._lock = threading.Lock()
        self._own = {}

    def report(self, token, own_mb):
        """Record a running search's own MiB (after each growth, and every chunk)."""
        with self._lock:
            self._own[token] = own_mb

    def request(self, token, own_mb, extra_mb):
        """True, and own + extra reserved for token, when it fits beside the other searches' bytes."""
        with self._lock:
            others = sum(mb for t,mb in self._own.items() if t is not token)
            if others+own_mb+extra_mb > self.limit_mb:
                return False
            self._own[token] = own_mb+extra_mb
            return True

    def release(self, token):
        with self._lock:
            self._own.pop(token,None)

    @property
    def used_mb(self):
        with self._lock:
            return sum(self._own.values())


@dataclass
class SearchResult:
    status: str
    segments: list = field(default_factory=list)
    metrics: dict | None = None
    optimal: bool = False
    expanded: int = 0
    runtime_s: float = 0
    peak_memory_mb: float = 0
    lower_bound: float | None = None
    edge_tables: dict | None = None
    table_load: float = TABLE_LOAD
    pruned: int = 0


@lru_cache(maxsize=64)
def one_step_turn(dx, dy, offset, heading0, heading1, spacing, radius):
    """The tightest cubic from a cell onto the neighbouring lattice step offset, or None.

    Arms grow from 5% to 50% of the chord; the first whose curvature (checked at 16x the
    sampling density) respects radius is kept, so the bend hugs the grid corner.
    """
    dr,dc = offset
    chord = math.hypot(dc*dx,dr*dy)
    for share in np.linspace(.05,.5,19):
        dense = bezier((0,0),(dc*dx,dr*dy),heading0,heading1,spacing/16,arm=share*chord)
        if not radius or dense.curvature.max() <= 1/radius+1e-9:
            return bezier((0,0),(dc*dx,dr*dy),heading0,heading1,spacing,arm=share*chord)
    return None


def primitives(dx, dy, radius):
    """Small reusable library: straight, 22.5-135 degree turns and 180 degree switchbacks.

    Without switchbacks, reversing direction takes two 90 degree turns (legs at least two cells
    apart); a closer return leg was then only reachable by a loop that crossed its own track.
    Each turn comes twice: a wide one (footprint of two or more cells) and, where radius allows,
    a one-step bend onto the new heading's own lattice step. Without the one-step bends the
    tightest turn was about two cells whatever min_turn_radius_m allowed, so on coarse grids
    (23 m) over steep ground the search could not follow lines a plain 8-neighbour grid found.
    """
    # Sixteen rational headings reduce contour-following bias without a dense graph.
    offsets = [(0,1),(1,2),(1,1),(2,1),(1,0),(2,-1),(1,-1),(1,-2),
               (0,-1),(-1,-2),(-1,-1),(-2,-1),(-1,0),(-2,1),(-1,1),(-1,2)]
    library = [[] for _ in offsets]
    spacing = min(dx,dy)/4
    angles = [math.atan2(dr*dy,dc*dx) for dr,dc in offsets]
    for heading,(dr,dc) in enumerate(offsets):
        library[heading].append((dr,dc,heading,straight((0,0),(dc*dx,dr*dy),spacing)))
        for turn in (-6,-4,-2,-1,1,2,4,6):
            end_heading = (heading+turn)%len(offsets)
            a,b = angles[heading], angles[end_heading]
            # Increase footprint until the complete sampled curve respects radius.
            for scale in (2,4,8,16):
                length = max(dx,dy,radius)*scale
                delta = length*(np.array([math.cos(a),math.sin(a)])+np.array([math.cos(b),math.sin(b)]))/2
                cc,rr = int(round(delta[0]/dx)),int(round(delta[1]/dy))
                if not (rr or cc):
                    continue
                segment = bezier((0,0),(cc*dx,rr*dy),a,b,spacing)
                if not radius or segment.curvature.max() <= 1/radius+1e-9:
                    library[heading].append((rr,cc,end_heading,segment))
                    break
            step = offsets[end_heading]
            if all((e[0],e[1],e[2]) != (*step,end_heading) for e in library[heading]):
                segment = one_step_turn(dx,dy,step,a,b,spacing,radius)
                if segment is not None:
                    library[heading].append((*step,end_heading,segment))
        # Switchbacks: reverse onto a parallel leg offset to either side by a multiple of the
        # perpendicular lattice vector. Arms of 0.75 x width maximise the cubic's minimum radius
        # (about 0.95 x half-width); the narrowest width meeting min_turn_radius is kept.
        reverse = (heading+len(offsets)//2)%len(offsets)
        for side in (-1,1):
            for scale in (1,2,3,4,6,8,12,16,24,32):
                rr,cc = side*dc*scale,-side*dr*scale
                width = math.hypot(cc*dx,rr*dy)
                segment = bezier((0,0),(cc*dx,rr*dy),angles[heading],angles[reverse],spacing,arm=.75*width)
                if not radius or segment.curvature.max() <= 1/radius+1e-9:
                    library[heading].append((rr,cc,reverse,segment))
                    break
    return library


@lru_cache(maxsize=16)
def packed_library(dx, dy, radius, construction):
    """Flat arrays for the kernel plus the Segment for each global edge index."""
    if construction:
        library = primitives(dx,dy,radius)
    else:
        spacing = min(dx,dy)/4
        library = [[(dr,dc,0,straight((0,0),(dc*dx,dr*dy),spacing)) for dr in (-1,0,1) for dc in (-1,0,1) if dr or dc]]
    return pack(library)


def pack(library):
    """Kernel arrays for a library (per heading: (dr, dc, next heading, Segment)) and the Segment of each global edge."""
    edges = [edge for heading in library for edge in heading]
    if len(edges) >= EDGE_INDEX_LIMIT:
        raise ValueError(f"a library of {len(edges)} edges does not fit the int16 edge index (at most {EDGE_INDEX_LIMIT-1})")
    lengths = np.array([len(e[3].points) for e in edges],np.int64)
    h_count = np.array([len(h) for h in library],np.int64)
    points = np.concatenate([e[3].points for e in edges])
    headings = np.concatenate([e[3].headings for e in edges])
    return dict(
        h_start=np.r_[0,np.cumsum(h_count)[:-1]].astype(np.int64), h_count=h_count,
        e_dr=np.array([e[0] for e in edges],np.int64), e_dc=np.array([e[1] for e in edges],np.int64),
        e_nh=np.array([e[2] for e in edges],np.int64),
        e_start=np.r_[0,np.cumsum(lengths)[:-1]].astype(np.int64), e_len=lengths,
        px=np.ascontiguousarray(points[:,0]), py=np.ascontiguousarray(points[:,1]),
        psin=np.sin(headings), pcos=np.cos(headings),
        pk=np.concatenate([e[3].curvature for e in edges]).astype(np.float64),
    ), [e[3] for e in edges], len(library), int(h_count.max())


class _Store:
    """Kernel-owned hash table (26 bytes a slot: key, g, parent key, int16 edge), heap and steep-state
    dominance front (kernels.astar_chunk; 8 + FRONT_K × 8 bytes a slot: (cell, heading) key, then per entry
    int32 steep × n_rec + rec and float32 g), each grown by doubling when its load would pass self.load
    (TABLE_LOAD, or TABLE_LOAD_FULL once raised)."""
    def __init__(self, capacity=1<<16, front=None):
        self.keys = np.full(capacity,kernels.EMPTY,np.int64)
        self.g = np.full(capacity,np.inf)
        self.parent = np.full(capacity,kernels.EMPTY,np.int64)
        self.edge = np.full(capacity,kernels.EMPTY,np.int16)
        self.hf, self.hg = np.empty(capacity), np.empty(capacity)
        self.hk, self.hs = np.empty(capacity,np.int64), np.empty(capacity,np.int64)
        self.fkeys, self.fsr, self.fg = self._front(front or FRONT_SLOTS)
        # False once a front doubling would not fit a memory limit: the front then only prunes, it never stops a search.
        self.front_open = True
        self.load = TABLE_LOAD

    @staticmethod
    def _front(size):
        return np.full(size,kernels.EMPTY,np.int64),np.full((size,kernels.FRONT_K),-1,np.int32),np.zeros((size,kernels.FRONT_K),np.float32)

    def table_full(self, count, max_edges):
        """True when one more expansion could pass the table's load (as astar_chunk tests it)."""
        return count+max_edges > len(self.keys)*self.load

    def front_full(self, front_count, max_edges):
        return self.front_open and front_count+max_edges > len(self.fkeys)*self.load

    def growth(self, count, heap_n, max_edges, front_count=0):
        """Bytes grow() would allocate now (the old arrays stay alive while they are copied)."""
        heap = heap_n+max_edges > len(self.hf)
        return 2*sum(a.nbytes for a in ((self.keys,self.g,self.parent,self.edge) if self.table_full(count,max_edges) else ())+
                     ((self.hf,self.hg,self.hk,self.hs) if heap else ())+
                     ((self.fkeys,self.fsr,self.fg) if self.front_full(front_count,max_edges) else ()))

    def grow(self, count, heap_n, max_edges, front_count=0):
        if self.table_full(count,max_edges):
            size = len(self.keys)*2
            new = (np.full(size,kernels.EMPTY,np.int64),np.full(size,np.inf),np.full(size,kernels.EMPTY,np.int64),np.full(size,kernels.EMPTY,np.int16))
            kernels.rehash(self.keys,self.g,self.parent,self.edge,*new)
            self.keys,self.g,self.parent,self.edge = new
        if self.front_full(front_count,max_edges):
            new = self._front(len(self.fkeys)*2)
            kernels.rehash_front(self.fkeys,self.fsr,self.fg,*new)
            self.fkeys,self.fsr,self.fg = new
        if heap_n+max_edges > len(self.hf):
            extra = len(self.hf)
            self.hf,self.hg = np.r_[self.hf,np.empty(extra)],np.r_[self.hg,np.empty(extra)]
            self.hk,self.hs = np.r_[self.hk,np.empty(extra,np.int64)],np.r_[self.hs,np.empty(extra,np.int64)]

    def insert(self, key, g):
        slot = kernels.find(self.keys,key)
        self.keys[slot], self.g[slot] = key, g

    @property
    def nbytes(self):
        return sum(a.nbytes for a in (self.keys,self.g,self.parent,self.edge,self.hf,self.hg,self.hk,self.hs,self.fkeys,self.fsr,self.fg))


class _EdgeTables:
    """Per-search tables of _measure outcomes for tiles of EDGE_TILE x EDGE_TILE cells.

    index holds each tile's pool slot (kernels.TILE_MISSING until built, kernels.TILE_DIRECT once
    the pool is full). The pool grows by doubling up to cap_mb and the grid's tile count; freeze() stops
    it where it is (a growth that would cross a memory limit). Each tile is built on the calling thread's
    build_threads() at that build (kernels.build_tiles), serially on one; both give the same entries bit
    for bit. threads records the most any build used.
    """
    def __init__(self, shape, n_edges, tile, cap_mb, n_words=1):
        self.tile = tile
        self.index = np.full((-(-shape[0]//tile),-(-shape[1]//tile)),kernels.TILE_MISSING,np.int32)
        self.per_slot = tile*tile*n_edges
        self.n_words = n_words
        self.entry_bytes = edge_entry_bytes(n_words)
        self.max_slots = int(cap_mb*1024**2//(self.per_slot*self.entry_bytes))
        self.ok = np.empty(0,np.uint8)
        self.cost = np.empty(0)
        self.bits = np.empty((0,n_words),np.uint64)
        self.used = self.direct = 0
        self.build_s = 0.
        self.threads = build_threads()

    def _slots(self):
        """Pool slots after the next doubling: at least 8, at most the cap and the grid's tiles."""
        return min(self.max_slots,self.index.size,max(self.used+1,2*self.used,8))

    def growth(self):
        """Bytes the next build would allocate for a larger pool (the old pool stays alive while it is copied)."""
        if self.used >= self.max_slots or self.used < len(self.ok)//self.per_slot:
            return 0
        return self._slots()*self.per_slot*self.entry_bytes

    def freeze(self):
        """Keep the pool at its size: this and every later unbuilt tile is measured directly (TILE_DIRECT)."""
        self.max_slots = self.used

    def build(self, tile_id, measure_args):
        """Build tile_id alone (its neighbours too cost more than they save on 1-15 threads: A* never
        reaches many of them, and one 9-tile call is ~5.6 s, uninterruptible, on one thread); past
        the cap, mark it direct."""
        if self.used >= self.max_slots:
            self.index.flat[tile_id] = kernels.TILE_DIRECT
            self.direct += 1
            return
        if self.used == len(self.ok)//self.per_slot:
            extra = self._slots()*self.per_slot-len(self.ok)
            self.ok = np.concatenate([self.ok,np.empty(extra,np.uint8)])
            self.cost = np.concatenate([self.cost,np.empty(extra)])
            self.bits = np.concatenate([self.bits,np.empty((extra,self.n_words),np.uint64)])
        threads = build_threads()
        self.threads = max(self.threads,threads)
        builder = kernels.build_tiles if threads > 1 else kernels.build_tiles_serial
        began = time.perf_counter()
        builder(np.array([tile_id],np.int64),np.array([self.used],np.int64),self.tile,self.ok,self.cost,self.bits,*measure_args)
        self.build_s += time.perf_counter()-began
        self.index.flat[tile_id] = self.used
        self.used += 1

    def record(self):
        return {"used":True,"tile":self.tile,"threads":self.threads,"steep_words":self.n_words,"tiles_built":self.used,"tiles_direct":self.direct,
                "build_s":round(self.build_s,3),"pool_mb":round(self.nbytes/1024**2,1)}

    @property
    def nbytes(self):
        return len(self.ok)*self.entry_bytes


def measure_args(terrain, arrays, limits, weights, corridor=None):
    """What kernels.build_tiles(_serial) take after the table arrays: terrain, corridor, library (pack), limits, weights."""
    c, w = limits, weights
    return (np.ascontiguousarray(terrain.elevation),terrain.blocked,terrain.streams,np.ascontiguousarray(terrain.gx),
            np.ascontiguousarray(terrain.gy),float(terrain.dx),float(terrain.dy),
            np.ascontiguousarray(corridor,dtype=bool) if corridor is not None else np.ones((1,1),bool),corridor is not None,
            arrays["e_dr"],arrays["e_dc"],arrays["e_start"],arrays["e_len"],arrays["px"],arrays["py"],arrays["psin"],arrays["pcos"],arrays["pk"],
            road_walking.pack(terrain, np.array([c.max_grade_pct,c.sustained_grade_pct,c.max_steep_m,c.recovery_m,c.min_turn_radius_m,c.max_side_slope_pct,c.coarse_grade_margin_pct],float)),
            np.array([w.grade,w.ascent,w.descent,w.side_slope,w.curvature,w.stream_crossing],float),
            np.ascontiguousarray(terrain.lidar))


def heading_index(angle, dx, dy, construction=True):
    """Nearest of the 16 lattice headings to angle (radians, x east / y south); -1 in grid mode."""
    if not construction:
        return -1
    offsets = [(0,1),(1,2),(1,1),(2,1),(1,0),(2,-1),(1,-1),(1,-2),(0,-1),(-1,-2),(-1,-1),(-2,-1),(-1,0),(-2,1),(-1,1),(-1,2)]
    angles = [math.atan2(dr*dy,dc*dx) for dr,dc in offsets]
    return int(min(range(16),key=lambda i:abs(math.atan2(math.sin(angle-angles[i]),math.cos(angle-angles[i])))))


def decimate(points, limit=FRONTIER_POINTS):
    points = np.asarray(points,float)
    if len(points) <= limit:
        return points
    keep = np.unique(np.r_[np.linspace(0,len(points)-1,limit).round().astype(int),len(points)-1])
    return points[keep]


def primitive_keys(terrain, segments, limits, construction=True):
    """Kernel key (start cell * edge count + edge) of each route segment, for search(forbid=...).

    Each segment is matched to the library primitive it was translated from."""
    _, library, _, _ = packed_library(terrain.dx,terrain.dy,limits.min_turn_radius_m,construction)
    cols = terrain.elevation.shape[1]
    keys = []
    for segment in segments:
        r, c = terrain.cell(segment.points[0])
        relative = segment.points-np.array([c*terrain.dx,r*terrain.dy])
        match = [e for e,shape in enumerate(library) if len(shape.points)==len(relative)
                 and np.allclose(shape.points,relative,atol=1e-6) and np.allclose(shape.headings,segment.headings,atol=1e-9)]
        if len(match) != 1:
            raise ValueError("segment is not a library primitive")
        keys.append((r*cols+c)*len(library)+match[0])
    return keys


def search(terrain, start, goal, limits, weights, *,
           construction=True, time_limit_s=1800, memory_limit_mb=None,
           cancelled=lambda:False, progress=lambda info:None, corridor=None,
           heuristic=True, incumbent=None, candidate=lambda segments,metrics:None, heuristic_weight=1.,
           start_heading=None, goal_heading=None, start_state=(0, 0), goal_state=None, live=None, forbid=None, h_field=None, use_tables=None,
           rss_limit_mb=None, memory_event=None, memory_pool=None, time_up=None, threads=None, dominance=True, tables_after=None):
    """A* from start to goal cells.

    start_heading/goal_heading (lattice heading indices) fix the direction at either end;
    start_state (steep, recovery) is the steep state carried in, and goal_state requires an
    arrival state no worse than it, so a route piece joins its neighbours with continuous tangents
    and without worsening the steep state the rest of the route was validated with. forbid lists
    primitive keys (primitive_keys) the search may not use. h_field (cells) raises the heuristic to
    at least its value (screen.heuristic_field); it is not proven admissible, so a search using it
    never claims optimality. live(visits, partial_points) is called at
    most every LIVE_VIEW_S with the explored-area counts and the leading partial route.
    use_tables (private, for tests) forces edge tables on or off; by default grids of at least
    EDGE_TABLE_MIN_CELLS use them once the search has expanded EDGE_TABLE_AFTER states (measuring every edge
    directly until then; tables_after, private, overrides the count, which is 0 when use_tables is True). Either
    way the search is identical (result.edge_tables says which ran, after the count and from_expanded where the
    tables came on).
    memory_limit_mb bounds the search's own arrays (hash table, heap and edge tables); the process
    RSS is checked against rss_limit_mb (default memory_limit_mb), a safety valve for searches that
    run side by side: when it trips, memory_event (a threading.Event shared by them) is set, and
    every search that sees it set stops with memory_limit. Before the hash table, heap or edge-table
    pool grows, the search checks that its own arrays plus the new ones (both alive while the old are
    copied) fit memory_limit_mb (with memory_pool, a MemoryPool shared by searches side by side: that
    every running search's own arrays plus the new ones fit the pool's limit) and that the RSS plus the
    new ones stays under rss_limit_mb. Otherwise a pool growth freezes the pool (the tiles it cannot
    hold are measured directly, so the search goes on unchanged), and a hash-table doubling is replaced
    by filling the table to TABLE_LOAD_FULL (result.table_load); the search stops with memory_limit only
    when that is reached too, or the heap cannot grow. Neither changes the expansions, only when the
    search stops. time_up() true also ends it with time_limit (a budget that changes while it runs,
    e.g. a parallel refinement piece's). threads() (planner.parallel_tasks: the workers' share of the tasks
    still running) sets the calling thread's edge-table build threads before each tile build; the tables,
    and so the search, are the same on any count.
    The kernel skips a steep-run state that another stored state of its cell and heading dominates (no
    more steep distance, at least as much recovery, no dearer: kernels.astar_chunk's front); the optimal
    cost is unchanged and result.pruned counts the states skipped. dominance (private, for tests) False
    keeps only the (0, 0) rule, as before the front.
    """
    began = time.monotonic()
    process = psutil.Process()
    memory_limit_mb = memory_limit_mb or psutil.virtual_memory().available*.6/1024**2
    rss_limit_mb = rss_limit_mb or memory_limit_mb
    result = SearchResult("infeasible")
    if not math.isfinite(heuristic_weight) or heuristic_weight<1:
        raise ValueError("heuristic_weight must be finite and at least one")
    if not terrain.valid_cell(*start) or not terrain.valid_cell(*goal):
        return SearchResult("missing_data" if any(not np.isfinite(terrain.elevation[p]) for p in (start,goal) if 0<=p[0]<terrain.elevation.shape[0] and 0<=p[1]<terrain.elevation.shape[1]) else "infeasible")
    if not construction and limits.min_turn_radius_m:
        raise ValueError("Grid search requires min_turn_radius_m=0; use construction search for turn constraints")
    if incumbent is not None:
        result.metrics = validate_route(terrain,incumbent,start,goal,limits,weights,start_state)
        result.segments = incumbent
    if start == goal:
        return SearchResult("valid",metrics=validate_route(terrain,[],start,goal,limits,weights,start_state),optimal=corridor is None)
    arrays, segments, n_heading, max_edges = packed_library(terrain.dx,terrain.dy,limits.min_turn_radius_m,construction)
    rows, cols = terrain.elevation.shape
    dims = np.array([cols,n_heading,int(math.floor(limits.max_steep_m))+2,int(math.floor(limits.recovery_m))+2],np.int64)
    if float(rows)*cols*dims[1]*dims[2]*dims[3] >= 2**62:
        raise ValueError("State space too large to index; increase resolution_m or reduce the extent")
    def unpack(key):
        rest = key//(dims[2]*dims[3])//dims[1]
        return int(rest//cols), int(rest%cols)
    store = _Store()
    scalars = np.zeros(9)
    scalars[kernels.BEST] = result.metrics["objective_cost"] if result.metrics else math.inf
    scalars[kernels.BEST_KEY] = -1
    z_goal = float(terrain.elevation[goal])
    hfield = np.ascontiguousarray(h_field,dtype=float) if h_field is not None else np.zeros((1,1))
    h = lambda row,col: heuristic_weight*max(lower_bound(math.hypot((row-goal[0])*terrain.dy,(col-goal[1])*terrain.dx),z_goal-float(terrain.elevation[row,col]),
                                                         weights.grade,weights.ascent,weights.descent,limits.max_grade_pct,terrain.walk.minimum if terrain.walk else 0.),
                                             float(hfield[row,col]) if h_field is not None else 0.) if heuristic else 0.
    seeds = [start_heading] if construction and start_heading is not None and start_heading >= 0 else range(n_heading)
    s0, r0 = (int(v) for v in start_state)
    if not (0 <= s0 < dims[2] and 0 <= r0 < dims[3]):
        raise ValueError("start_state outside the steep-state range")
    h0 = h(*start)
    # An infinite heuristic (a complete lattice field, lattice_field) means the goal cannot be reached from the
    # start: no seed is pushed, so the search ends exhausted instead of popping f = inf as a proof.
    seeds = [] if h0 == math.inf else list(seeds)
    for i,heading in enumerate(seeds):
        key = (((start[0]*cols+start[1])*n_heading+heading)*dims[2]+s0)*dims[3]+r0
        store.insert(key,0.)
        store.hf[i],store.hg[i],store.hk[i],store.hs[i] = h0,0.,key,i
    scalars[kernels.HEAP_N] = scalars[kernels.COUNT] = scalars[kernels.SERIAL] = len(seeds)
    goal_h = goal_heading if construction and goal_heading is not None and goal_heading >= 0 else -1
    forbid = np.unique(np.asarray(list(forbid) if forbid is not None else [],np.int64))
    visits = np.zeros((min(rows,VISITS_SIDE),min(cols,VISITS_SIDE)) if live else (1,1),np.int32)
    def path_to(key):
        parents, edges = kernels.trace(store.keys,store.parent,store.edge,int(key))
        path = []
        for parent,edge in zip(parents,edges):
            r,col = unpack(int(parent))
            path.append(translated(segments[edge],(col*terrain.dx,r*terrain.dy)))
        return path
    last_live = began
    args = measure_args(terrain,arrays,limits,weights,corridor)
    elevation,_,_,gx,gy,_,_,mask,*_,limit_array,weight_array,lidar = args
    n_edges = len(arrays["e_len"])
    if use_tables is False or (use_tables is None and rows*cols < EDGE_TABLE_MIN_CELLS):
        tables, reason = None, "off" if use_tables is False else f"grid under {EDGE_TABLE_MIN_CELLS} cells"
    else:
        share_mb = memory_pool.share_mb if memory_pool is not None else memory_limit_mb
        tables, reason = _EdgeTables((rows,cols),n_edges,EDGE_TILE,min(EDGE_TABLE_MAX_MB,share_mb/4),kernels.steep_words(arrays["e_len"])), None
    # Tables come on once the search has expanded `after` states; until then every edge is measured. Chunks stop at
    # the count, so the switch does not depend on timing (and, tables being exact, never changes the search).
    after = int(tables_after if tables_after is not None else 0 if use_tables else EDGE_TABLE_AFTER) if tables else 0
    switched_at = None
    e_dist = kernels.edge_dists(arrays["px"],arrays["py"],arrays["e_start"],arrays["e_len"]) if tables else np.zeros(1)
    pending = np.full(64,-1,np.int64)
    no_index = np.zeros((1,1),np.int32)
    peak = 0.
    last_report = began
    budget = 1024
    token = object()
    def fits(own, extra):
        """Whether extra MiB of new arrays keep the RSS under rss_limit_mb and the own arrays (with a pool, every
        running search's) under memory_limit_mb; with a pool the growth is reserved."""
        if process.memory_info().rss/1024**2+extra > rss_limit_mb:
            return False
        return memory_pool.request(token,own,extra) if memory_pool is not None else own+extra <= memory_limit_mb
    try:
        while True:
            now = time.monotonic()
            rss = process.memory_info().rss/1024**2
            peak = max(peak,rss)
            if rss >= rss_limit_mb and memory_event is not None:
                memory_event.set()
            if memory_event is not None and memory_event.is_set():
                result.status = "memory_limit"; break
            if cancelled():
                result.status = "cancelled"; break
            own = (store.nbytes+(tables.nbytes if tables else 0))/1024**2
            if memory_pool is not None:
                memory_pool.report(token,own)
            timed_out = now-began >= time_limit_s or (time_up is not None and time_up())
            if timed_out or own >= memory_limit_mb or rss >= rss_limit_mb:
                result.status = "time_limit" if timed_out else "memory_limit"; break
            if now-last_report >= .5:
                best = scalars[kernels.BEST]
                progress({"expanded":result.expanded,"elapsed_s":now-began,"memory_mb":peak,"candidate_cost":None if best==math.inf else best})
                last_report = now
            if live and now-last_live >= LIVE_VIEW_S and scalars[kernels.HEAP_N] > 0:
                # The heap top is the partial route A* currently rates best.
                partial = path_to(store.hk[0])
                points = np.concatenate([p.points for p in partial]) if partial else np.array([[start[1]*terrain.dx,start[0]*terrain.dy]])
                live(visits.copy(),decimate(points))
                last_live = time.monotonic()
            tick = time.monotonic()
            if tables and switched_at is None and result.expanded >= after:
                switched_at = result.expanded
            tabled = switched_at is not None
            chunk = budget if tabled or not tables else max(1,min(budget,after-result.expanded))
            status = kernels.astar_chunk(chunk,store.keys,store.g,store.parent,store.edge,store.hf,store.hg,store.hk,store.hs,scalars,
                                         elevation,terrain.blocked,terrain.streams,gx,gy,float(terrain.dx),float(terrain.dy),mask,corridor is not None,
                                         arrays["h_start"],arrays["h_count"],arrays["e_dr"],arrays["e_dc"],arrays["e_nh"],arrays["e_start"],arrays["e_len"],
                                         arrays["px"],arrays["py"],arrays["psin"],arrays["pcos"],arrays["pk"],limit_array,weight_array,
                                         goal[0],goal[1],float(heuristic_weight),bool(heuristic),dims,max_edges,float(store.load),
                                         int(goal_h),int(goal_state[0]) if goal_state is not None else -1,
                                         int(goal_state[1]) if goal_state is not None else 0,visits,lidar,forbid,hfield,h_field is not None,
                                         tabled,tables.tile if tables else 1,tables.index if tables else no_index,
                                         tables.ok if tables else np.zeros(1,np.uint8),tables.cost if tables else np.zeros(1),
                                         tables.bits if tables else np.zeros((1,1),np.uint64),e_dist,pending,
                                         store.fkeys,store.fsr,store.fg,bool(dominance),store.front_open)
            result.expanded = int(scalars[kernels.EXPANDED])
            result.pruned = int(scalars[kernels.PRUNED])
            result.lower_bound = float(scalars[kernels.LOWER]) if heuristic_weight==1 and h_field is None and result.expanded else None
            # Growing allocates the new arrays while the old ones are alive: if that would cross a limit, measure the
            # remaining tiles directly instead of growing the pool, and fill the hash table further instead of doubling it.
            if status == kernels.NEED_TILES:
                extra = tables.growth()/1024**2
                if extra and not fits(own,extra):
                    tables.freeze()
                if threads is not None:
                    set_threads(threads())
                # A chunk cut short by a missing tile says nothing about the chunk budget.
                tables.build(pending[0],args)
            else:
                # Aim for ~0.1 s per chunk so time, memory and cancellation stay responsive.
                elapsed = time.monotonic()-tick
                budget = int(min(max(budget*(2 if elapsed<.05 else .5 if elapsed>.2 else 1),256),1<<22))
            if status == kernels.GROW:
                count, heap_n = int(scalars[kernels.COUNT]), int(scalars[kernels.HEAP_N])
                front_count = int(scalars[kernels.FRONT_COUNT])
                extra = store.growth(count,heap_n,max_edges,front_count)/1024**2
                if extra and not fits(own,extra) and store.front_full(front_count,max_edges):
                    # The front only prunes: freeze it (its entries keep pruning) rather than raise the load or stop for it.
                    store.front_open = False
                    extra = store.growth(count,heap_n,max_edges,front_count)/1024**2
                if extra and not fits(own,extra):
                    if store.load < TABLE_LOAD_FULL and store.table_full(count,max_edges):
                        store.load = TABLE_LOAD_FULL
                        extra = store.growth(count,heap_n,max_edges,front_count)/1024**2
                    if extra and not fits(own,extra):
                        result.status = "memory_limit"; break
                store.grow(count,heap_n,max_edges,front_count)
            elif status == kernels.IMPROVED:
                path = path_to(scalars[kernels.BEST_KEY])
                # Validation reruns on geometry, never trusting accumulated search scores.
                metrics = validate_route(terrain,path,start,goal,limits,weights,start_state)
                cost = scalars[kernels.BEST]
                if not math.isclose(metrics["objective_cost"],cost,rel_tol=1e-8):
                    raise RuntimeError("Search and validation cost mismatch")
                result.segments,result.metrics = path,metrics
                candidate(path,metrics)
                progress({"candidate_cost":cost,"expanded":result.expanded})
            elif status == kernels.PROVED:
                result.status = "valid"
                result.optimal = corridor is None and heuristic_weight==1 and h_field is None
                break
            elif status == kernels.EXHAUSTED:
                result.status = "valid" if result.metrics else "infeasible"
                result.optimal = result.metrics is not None and corridor is None and heuristic_weight==1 and h_field is None
                break
    finally:
        if memory_pool is not None:
            memory_pool.release(token)
    if corridor is not None and result.status=="infeasible":
        result.status = "corridor_exhausted"
    if tables and switched_at is None:
        tables, reason = None, f"ended before {after} expansions"
    result.edge_tables = (tables.record() | {"after":after,"from_expanded":switched_at} if tables else
                          {"used":False,"reason":reason} | ({"after":after} if reason.startswith("ended") else {}))
    result.table_load = store.load
    result.runtime_s = time.monotonic()-began
    result.peak_memory_mb = max(peak,process.memory_info().rss/1024**2)
    return result


def _cropped(terrain, arrays, limits, weights, corridor):
    """measure_args cropped to the corridor's bounding box plus two cells (so _measure reads the same cells as on
    the whole grid; the whole grid without a corridor): ((r0, c0), crop slices, shape, (elevation, blocked, streams,
    gx, gy, dx, dy, corridor mask, use_mask, limits, weights, lidar)), or None for an empty corridor."""
    rows, cols = terrain.elevation.shape
    r0, c0, r1, c1 = 0, 0, rows, cols
    if corridor is not None:
        rr, cc = np.nonzero(corridor)
        if not len(rr):
            return None
        r0, c0 = max(int(rr.min())-2,0), max(int(cc.min())-2,0)
        r1, c1 = min(int(rr.max())+3,rows), min(int(cc.max())+3,cols)
    crop = (slice(r0,r1),slice(c0,c1))
    shape = (r1-r0,c1-c0)
    args = measure_args(terrain,arrays,limits,weights,corridor)
    elevation,blocked,streams,gx,gy,dx,dy,mask,use_mask = args[:9]
    limit_array, weight_array, lidar = args[-3:]
    if terrain.walk:
        limit_array[8:10] = c0*dx, r0*dy
    sub = lambda a: np.ascontiguousarray(a[crop])
    elevation, blocked, streams, gx, gy, lidar = map(sub,(elevation,blocked,streams,gx,gy,lidar))
    mask = sub(mask) if use_mask else mask
    return (r0,c0), crop, shape, (elevation,blocked,streams,gx,gy,dx,dy,mask,use_mask,limit_array,weight_array,lidar)


@dataclass
class LatticeField:
    """search.lattice_field's outcome: cell (the grid's shape) is the minimum over headings, state
    ((rows, cols, headings) of the cropped window at origin) the per-(cell, heading) cost-to-go."""
    cell: np.ndarray
    state: np.ndarray
    origin: tuple
    status: str
    popped: int = 0
    bound: float = math.inf
    runtime_s: float = 0.


# Popped states per lattice_field chunk (a chunk returns for the time and cancellation checks).
LATTICE_FIELD_CHUNK = 1<<16


def lattice_field(terrain, goal, limits, weights, *, construction=True, corridor=None, goal_heading=None,
                  max_cost=math.inf, time_limit_s=math.inf, cancelled=lambda:False, start=None, start_heading=None, slack=None):
    """The cost from every (cell, heading) to goal on this search's own lattice (packed_library, the same
    _measure costs and limits, turn radius and curvature cost, within corridor), without the steep-run
    rule: kernels.lattice_field, a backward Dijkstra seeded at the goal cell in goal_heading (every heading
    when it is None, as search's goal test). Its only relaxation is that one rule, so it never exceeds
    the cost any search on the same terrain, corridor (or a narrower one) and limits finds from that state,
    and per state it is consistent (at most edge cost plus its value at the edge's end state).

    It stops when the next state costs more than max_cost, after time_limit_s or when cancelled; every
    state not popped then gets the heap top's value (a lower bound on its cost: still admissible and
    consistent), so `bound` is that value (inf when the graph is exhausted: unreached states cost inf).
    With start and slack, max_cost becomes slack × the start's value (in start_heading, else the cheapest
    heading) once the start is popped (checked between chunks of LATTICE_FIELD_CHUNK states).
    With a corridor the work is cropped to the corridor's bounding box plus two cells (so _measure reads the
    same cells as on the whole grid); cells outside it are inf in `cell`.
    """
    began = time.monotonic()
    arrays, _, n_heading, _ = packed_library(terrain.dx,terrain.dy,limits.min_turn_radius_m,construction)
    rows, cols = terrain.elevation.shape
    window = _cropped(terrain,arrays,limits,weights,corridor)
    if window is None:
        return LatticeField(np.full((rows,cols),np.inf),np.full((0,0,n_heading),np.inf),(0,0),"infeasible",runtime_s=time.monotonic()-began)
    (r0, c0), crop, shape, (elevation,blocked,streams,gx,gy,dx,dy,mask,use_mask,limit_array,weight_array,lidar) = window
    n = shape[0]*shape[1]*n_heading
    if n >= np.iinfo(np.int32).max:
        raise ValueError("lattice_field: too many states for an int32 heap")
    # Edges into each heading (by end heading), and each edge's start heading.
    e_nh, h_start, h_count = arrays["e_nh"], arrays["h_start"], arrays["h_count"]
    e_src = np.repeat(np.arange(len(h_count)),h_count).astype(np.int64)
    p_edge = np.argsort(e_nh,kind="stable").astype(np.int64)
    p_count = np.bincount(e_nh,minlength=n_heading).astype(np.int64)
    p_start = np.r_[0,np.cumsum(p_count)[:-1]].astype(np.int64)
    dist = np.full(n,np.inf)
    heap = np.empty(n,np.int32)
    pos = np.full(n,kernels.LF_OUT,np.int32)
    scalars = np.zeros(3)
    gr, gc = goal[0]-r0, goal[1]-c0
    status = "infeasible"
    if 0 <= gr < shape[0] and 0 <= gc < shape[1] and terrain.valid_cell(*goal):
        heads = [goal_heading] if construction and goal_heading is not None and goal_heading >= 0 else range(n_heading)
        for i,h in enumerate(heads):
            s = (gr*shape[1]+gc)*n_heading+h
            dist[s], heap[i], pos[s] = 0., s, i
        scalars[kernels.LF_SIZE] = len(heads)
        watch = None
        if start is not None and slack is not None and 0 <= start[0]-r0 < shape[0] and 0 <= start[1]-c0 < shape[1]:
            base = ((start[0]-r0)*shape[1]+start[1]-c0)*n_heading
            watch = [base+start_heading] if construction and start_heading is not None and start_heading >= 0 else list(range(base,base+n_heading))
        while True:
            done = [s for s in watch] if watch is not None else []
            done = [s for s in done if pos[s] == kernels.LF_DONE]
            if done:
                # The first start state popped is the cheapest (Dijkstra order).
                max_cost, watch = min(max_cost,slack*float(min(dist[s] for s in done))), None
            if cancelled():
                status = "cancelled"; break
            if time.monotonic()-began >= time_limit_s:
                status = "time_limit"; break
            code = kernels.lattice_field(LATTICE_FIELD_CHUNK,float(max_cost),dist,heap,pos,scalars,elevation,blocked,streams,gx,gy,dx,dy,mask,use_mask,
                                         p_start,p_count,p_edge,e_src,arrays["e_dr"],arrays["e_dc"],arrays["e_start"],arrays["e_len"],
                                         arrays["px"],arrays["py"],arrays["psin"],arrays["pcos"],arrays["pk"],limit_array,weight_array,lidar,n_heading)
            if code == kernels.EXHAUSTED:
                status = "complete"; break
            if code == kernels.PROVED:
                status = "bounded"; break
    size = int(scalars[kernels.LF_SIZE])
    bound = float(dist[heap[0]]) if size and status != "infeasible" else math.inf
    if size:
        # Not popped: at least the heap top's cost.
        dist[pos != kernels.LF_DONE] = bound
    state = dist.reshape(shape[0],shape[1],n_heading)
    cell = np.full((rows,cols),np.inf)
    cell[crop] = state.min(axis=2)
    return LatticeField(cell,state,(r0,c0),status,int(scalars[kernels.LF_POPPED]),bound,time.monotonic()-began)


@dataclass
class Reach:
    """search.reachable's outcome: reachable is True (a lattice route joins the states), False (none does, even
    without the steep rule) or None (no verdict: status time_limit, cancelled, memory_limit or too_large)."""
    reachable: bool | None
    status: str
    popped: int = 0
    runtime_s: float = 0.


# reachable's arrays may use at most this share of its memory limit (a pool's share, as the edge tables).
REACH_MEMORY_SHARE = .25
# Initial heap entries of reachable (doubled as needed: each state is pushed once, so it never holds more than the box's).
REACH_HEAP = 1<<16


def reachable(terrain, start, goal, limits, weights, *, construction=True, corridor=None, start_heading=None, goal_heading=None,
              time_limit_s=math.inf, cancelled=lambda:False, time_up=None, memory_limit_mb=None, memory_pool=None):
    """Whether any route on this search's own lattice (packed_library, within corridor) joins start in start_heading
    (every heading when None) to goal in goal_heading (any when None), ignoring costs and the steep-run rule:
    kernels.reach_flood, a flood over (cell, heading) following every edge astar_chunk would measure as ok,
    nearest the goal first. Leaving out the steep rule and the arrival state only relaxes the search's graph, so
    False proves that search (same terrain, corridor, limits and end headings) ends infeasible or
    corridor_exhausted (as search, start == goal is reached). Cropped to the corridor's box as lattice_field is;
    checked for time (time_limit_s, or time_up() true, as search) and cancellation between chunks of
    LATTICE_FIELD_CHUNK states. Its arrays (a byte per state of the box, and a heap that doubles from REACH_HEAP)
    stay within REACH_MEMORY_SHARE of memory_limit_mb (memory_pool's share_mb when given; by default 0.6 × the
    memory available, as search), else it gives no verdict (memory_limit); so does a box of 2^31 states or more
    (too_large)."""
    began = time.monotonic()
    if not terrain.valid_cell(*start) or not terrain.valid_cell(*goal):
        return Reach(False,"unreachable",runtime_s=time.monotonic()-began)
    if start == goal:
        return Reach(True,"reached",runtime_s=time.monotonic()-began)
    arrays, _, n_heading, max_edges = packed_library(terrain.dx,terrain.dy,limits.min_turn_radius_m,construction)
    window = _cropped(terrain,arrays,limits,weights,corridor)
    if window is None:
        return Reach(False,"unreachable",runtime_s=time.monotonic()-began)
    (r0, c0), _, shape, (elevation,blocked,streams,gx,gy,dx,dy,mask,use_mask,limit_array,_,lidar) = window
    sr, sc, gr, gc = start[0]-r0, start[1]-c0, goal[0]-r0, goal[1]-c0
    if not (0 <= sr < shape[0] and 0 <= sc < shape[1] and 0 <= gr < shape[0] and 0 <= gc < shape[1]):
        return Reach(False,"unreachable",runtime_s=time.monotonic()-began)
    n = shape[0]*shape[1]*n_heading
    if n >= np.iinfo(np.int32).max:
        return Reach(None,"too_large",runtime_s=time.monotonic()-began)
    limit_mb = memory_pool.share_mb if memory_pool is not None else memory_limit_mb or psutil.virtual_memory().available*.6/1024**2
    cap = limit_mb*REACH_MEMORY_SHARE*1024**2
    heap_bytes = lambda size: size*12  # float64 key + int32 state
    # Each state is pushed at most once, so n + max_edges entries always satisfy the kernel's GROW test.
    most = n+max_edges
    size = min(most,max(REACH_HEAP,n_heading+max_edges))
    if n+heap_bytes(size) > cap:
        return Reach(None,"memory_limit",runtime_s=time.monotonic()-began)
    seen = np.zeros(n,np.uint8)
    hk, hs = np.empty(size), np.empty(size,np.int32)
    heads = [start_heading] if construction and start_heading is not None and start_heading >= 0 else range(n_heading)
    for i,h in enumerate(heads):
        s = (sr*shape[1]+sc)*n_heading+h
        seen[s], hk[i], hs[i] = 1, 0., s
    scalars = np.array([len(heads),0.])
    goal_h = goal_heading if construction and goal_heading is not None and goal_heading >= 0 else -1
    while True:
        if cancelled():
            status = "cancelled"; break
        if time.monotonic()-began >= time_limit_s or (time_up is not None and time_up()):
            status = "time_limit"; break
        code = kernels.reach_flood(LATTICE_FIELD_CHUNK,seen,hk,hs,scalars,elevation,blocked,streams,gx,gy,dx,dy,mask,use_mask,
                                   arrays["h_start"],arrays["h_count"],arrays["e_dr"],arrays["e_dc"],arrays["e_nh"],arrays["e_start"],
                                   arrays["e_len"],arrays["px"],arrays["py"],arrays["psin"],arrays["pcos"],arrays["pk"],limit_array,lidar,
                                   n_heading,gr,gc,int(goal_h),max_edges)
        if code == kernels.GROW:
            # The old heap stays alive while it is copied.
            grown = min(most,2*len(hk))
            if n+heap_bytes(len(hk)+grown) > cap:
                status = "memory_limit"; break
            hk, hs = np.r_[hk,np.empty(grown-len(hk))], np.r_[hs,np.empty(grown-len(hs),np.int32)]
            continue
        if code == kernels.IMPROVED:
            status = "reached"; break
        if code == kernels.EXHAUSTED:
            status = "unreachable"; break
    verdict = {"reached":True,"unreachable":False}.get(status)
    return Reach(verdict,status,int(scalars[kernels.RF_POPPED]),time.monotonic()-began)
