"""Whole-area screening: relaxed cost fields, the viable region and its distinct corridors.

The screen grid is the pass-1 search grid (finer data averaged in, never finer than
SCREEN_MIN_M under resolution_m = auto). Two relaxed Dijkstra fields cover the whole area:
F (cost from the start) and B (cost to the goal), with straight 16-direction steps between cell
centres, no turn radius, no steep-run rule and grade/side-slope limits loosened by
SCREEN_MARGIN_PCT. Steps are sampled exactly as the lattice samples a straight primitive.
Scaled by SCREEN_SAFETY they serve as lower bounds on lattice costs; that
is calibrated (benchmarks/seam_holdout.py --routes), not proven. A route of cost at most
(1 + max_cost_increase_pct/100) * U, where U is the best validated route, can only pass cells with
SCREEN_SAFETY * (F + B) within that ceiling: the viable region V.

Corridors partition V. Cells are taken cheapest first; the best relaxed route through a cell
(forward tree to it, backward tree from it) becomes a corridor unless it shares one with an
accepted corridor, i.e. at least max_overlap_pct of each lies within alternative_separation_m of
the other. Either way every cell of V within alternative_separation_m of that route counts as
represented, so when the loop ends every viable cell is near a corridor or near a variant of one.
"""
import math
from dataclasses import dataclass, replace
from functools import lru_cache
import numpy as np
from scipy.ndimage import binary_dilation
from scipy.spatial import cKDTree
from . import kernels
from .search import pack
from .terrain import straight

# Loosening (percentage points) of grade and side-slope limits in the relaxed fields: (non-LiDAR, LiDAR).
SCREEN_MARGIN_PCT = (5., 2.)
# Relaxed costs times this bound lattice costs (sampling, curves and the steep rule differ).
SCREEN_SAFETY = .9
# Finest automatic screen spacing (m) and largest screen grid (cells).
SCREEN_MIN_M = 10.
SCREEN_MAX_CELLS = 4_000_000
# Corridors searched in detail; more viable corridors are reported as truncated.
MAX_CORRIDORS = 8
# Cells added around a corridor's share of V so lattice curves have room (cells).
BAND_PAD_CELLS = 2
# A band always holds every cell within this many separations of its route (at least BAND_MIN_CELLS):
# near the shared endpoints the share of V nearest a route is only a sliver.
BAND_BUFFER = 1.
BAND_MIN_CELLS = 3


@dataclass
class Fields:
    forward: np.ndarray
    backward: np.ndarray
    forward_parent: np.ndarray
    backward_parent: np.ndarray

    @property
    def through(self):
        """Relaxed cost of the best route through each cell."""
        return self.forward + self.backward


@lru_cache(maxsize=16)
def straight_library(dx, dy):
    """The 16 straight steps of kernels.DIRS16, sampled like the lattice's straight primitives."""
    spacing = min(dx, dy)/4
    arrays, _, _, _ = pack([[(int(dr), int(dc), 0, straight((0, 0), (dc*dx, dr*dy), spacing))] for dr, dc in kernels.DIRS16])
    return tuple(arrays[k] for k in ("e_start", "e_len", "px", "py", "psin", "pcos", "pk"))


def _arrays(terrain, limits, weights, margins):
    c = limits
    # _measure tightens non-LiDAR limits by MARGIN: raise both limits by the LiDAR margin and set MARGIN
    # so non-LiDAR ends at limit + non-LiDAR margin - coarse_grade_margin_pct.
    from .road_walking import pack
    other, lidar = margins
    limit_array = np.array([c.max_grade_pct+lidar, c.sustained_grade_pct, c.max_steep_m, c.recovery_m, 0.,
                            c.max_side_slope_pct+lidar, c.coarse_grade_margin_pct+lidar-other], float)
    weight_array = np.array([weights.grade, weights.ascent, weights.descent, weights.side_slope, weights.curvature,
                             weights.stream_crossing], float)
    return (np.ascontiguousarray(terrain.elevation), np.ascontiguousarray(terrain.blocked), np.ascontiguousarray(terrain.streams),
            np.ascontiguousarray(terrain.gx), np.ascontiguousarray(terrain.gy), np.ascontiguousarray(terrain.lidar),
            float(terrain.dx), float(terrain.dy), pack(terrain, limit_array), weight_array, *straight_library(float(terrain.dx), float(terrain.dy)))


def field(terrain, source, limits, weights, reverse=False, mode=kernels.SUM, margins=SCREEN_MARGIN_PCT):
    """(dist, parent) of one relaxed Dijkstra from source (see kernels.relaxed_field)."""
    dist = np.full(terrain.elevation.shape, np.inf)
    parent = np.full(terrain.elevation.shape, -1, np.int8)
    if terrain.valid_cell(*source):
        kernels.relaxed_field(*_arrays(terrain, limits, weights, margins), int(source[0]), int(source[1]), bool(reverse), mode, dist, parent)
    return dist, parent


def fields(terrain, start, goal, limits, weights):
    forward, fp = field(terrain, start, limits, weights)
    cache = getattr(terrain, "reverse_cache", None)
    if cache is not None and cache[:3] == (goal, limits, weights):
        backward, bp = cache[3]
    else:
        backward, bp = field(terrain, goal, limits, weights, reverse=True)
    return Fields(forward, backward, fp, bp)


def trace(parent, cell):
    """Cells from cell back to the field's source along its tree."""
    cells = [tuple(cell)]
    while parent[cells[-1]] >= 0:
        d = kernels.DIRS16[parent[cells[-1]]]
        cells.append((cells[-1][0]-int(d[0]), cells[-1][1]-int(d[1])))
    return cells


def via_route(f, cell):
    """Best relaxed route start -> cell -> goal, as cells."""
    return trace(f.forward_parent, cell)[::-1] + trace(f.backward_parent, cell)[1:]


def to_points(cells, terrain):
    return np.array([[c*terrain.dx, r*terrain.dy] for r, c in cells], float)


def viable(f, upper, pct):
    return SCREEN_SAFETY*f.through <= (1+pct/100)*upper


def heuristic_field(f):
    """SCREEN_SAFETY * B as an A* heuristic; cells the relaxation cannot reach get 0 (the analytic bound applies)."""
    h = SCREEN_SAFETY*f.backward
    h[~np.isfinite(h)] = 0.
    return h


def _densify(points, step):
    out = [points[0]]
    for a, b in zip(points[:-1], points[1:]):
        n = max(1, int(math.ceil(np.linalg.norm(b-a)/step)))
        out.extend(a+(b-a)*t for t in np.arange(1, n+1)/n)
    return np.asarray(out)


def route_shape(points, terrain):
    """A route (local points) in the form same_corridor compares."""
    dense = _densify(np.asarray(points, float), min(terrain.dx, terrain.dy)/2)
    return {"dense": dense, "tree": cKDTree(dense)}


def share_within(points, tree, separation):
    """Share of a densified polyline's points within separation of another route (its KD-tree)."""
    distance, _ = tree.query(points, distance_upper_bound=separation+1e-9)
    return float(np.mean(np.isfinite(distance)))


def same_corridor(a, b, separation, overlap_pct):
    """Two routes share a corridor when at least overlap_pct of each lies within separation of the other."""
    t = overlap_pct/100
    return share_within(a["dense"], b["tree"], separation) >= t and share_within(b["dense"], a["tree"], separation) >= t


def corridors(terrain, f, mask, separation, overlap_pct, limit=MAX_CORRIDORS):
    """Distinct corridors of the viable region `mask` (module docstring) and a completeness record.

    Returns (corridors, record). Each corridor holds its relaxed route (cells, local points), its
    relaxed bound (SCREEN_SAFETY * cost) and its band: the cells of V nearer its route than any
    other corridor's plus every cell within band_width(...) of the route, padded by BAND_PAD_CELLS.
    """
    rows, cols = np.nonzero(mask)
    through = f.through[rows, cols]
    order = np.argsort(through, kind="stable")
    rows, cols, through = rows[order], cols[order], through[order]
    xy = np.column_stack([cols*terrain.dx, rows*terrain.dy])
    index = {(int(r), int(c)): i for i, (r, c) in enumerate(zip(rows, cols))}
    tree = cKDTree(xy) if len(xy) else None
    covered = np.zeros(len(xy), bool)
    accepted, variants, truncated = [], 0, False
    for i in range(len(xy)):
        if covered[i]:
            continue
        cells = via_route(f, (int(rows[i]), int(cols[i])))
        points = to_points(cells, terrain)
        route = route_shape(points, terrain) | {"cells": cells, "points": points, "bound": float(SCREEN_SAFETY*through[i]),
                                                "via": (int(rows[i]), int(cols[i]))}
        dense = route["dense"]
        if any(same_corridor(route, other, separation, overlap_pct) for other in accepted):
            variants += 1
        elif len(accepted) >= limit:
            truncated = True
            break
        else:
            accepted.append(route)
        near = tree.query_ball_point(dense, separation)
        covered[np.unique(np.concatenate([np.asarray(n, np.int64) for n in near]))] = True
        for cell in cells:
            j = index.get(cell)
            if j is not None:
                covered[j] = True
    # Bands: each viable cell goes to the nearest corridor route.
    shape = terrain.elevation.shape
    if accepted:
        distances = np.column_stack([a["tree"].query(xy)[0] for a in accepted]) if len(xy) else np.zeros((0, len(accepted)))
        owner = np.argmin(distances, axis=1) if len(xy) else np.zeros(0, int)
        for k, route in enumerate(accepted):
            band = np.zeros(shape, bool)
            band[rows[owner == k], cols[owner == k]] = True
            band |= route_buffer(route["points"], terrain, band_width(terrain, separation))
            band = binary_dilation(band, iterations=BAND_PAD_CELLS) & ~terrain.blocked
            route["band"] = band
    cell_area = terrain.dx*terrain.dy
    record = {"viable_cells": int(len(xy)), "viable_area_km2": len(xy)*cell_area/1e6, "corridors": len(accepted), "variants": variants,
              "complete": not truncated, "unrepresented_area_km2": float((~covered).sum()*cell_area/1e6) if truncated else 0.,
              "touches_edge": bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())}
    for k, route in enumerate(accepted):
        route["id"] = k
    return accepted, record


def band_width(terrain, separation, factor=1.):
    return factor*max(BAND_BUFFER*separation, BAND_MIN_CELLS*max(terrain.dx, terrain.dy))


def route_buffer(points, terrain, width):
    """Cells within width (m) of a route given as local points."""
    from scipy.ndimage import distance_transform_edt
    line = np.zeros(terrain.elevation.shape, bool)
    dense = _densify(np.asarray(points, float), min(terrain.dx, terrain.dy)/2)
    rows = np.clip(np.round(dense[:, 1]/terrain.dy).astype(int), 0, line.shape[0]-1)
    cols = np.clip(np.round(dense[:, 0]/terrain.dx).astype(int), 0, line.shape[1]-1)
    line[rows, cols] = True
    return distance_transform_edt(~line, sampling=(terrain.dy, terrain.dx)) <= width


def diagnose(terrain, start, goal, limits, weights):
    """Why the relaxed fields cannot join the endpoints: the smallest maximum grade a route needs
    (barriers and side-slope limit kept; None if barriers or side slopes separate them), and whether
    dropping the side-slope limit joins them."""
    grade, _ = field(terrain, start, replace(limits, max_grade_pct=1e9), weights, mode=kernels.MINIMAX)
    no_side, _ = field(terrain, start, replace(limits, max_side_slope_pct=1e9), weights)
    needed = grade[goal]
    # MINIMAX ignores the grade limit, so a finite value means only the grade limit separates the endpoints.
    return {"min_max_grade_pct": float(needed*100) if np.isfinite(needed) else None,
            "reachable_without_side_slope_limit": bool(np.isfinite(no_side[goal]))}


def nearest_reachable(forward, goal, terrain):
    """The cell of the relaxed forward field closest (straight line) to goal: where the screen can still get to
    when it cannot reach the goal. The relaxed limits are loosened, so a route there is likely, not proven."""
    rows, cols = np.nonzero(np.isfinite(forward))
    if not len(rows):
        return None
    distance = np.hypot((rows-goal[0])*terrain.dy, (cols-goal[1])*terrain.dx)
    i = int(distance.argmin())
    cell = (int(rows[i]), int(cols[i]))
    return {"cell": list(cell), "distance_m": float(distance[i]), "elevation_m": float(terrain.elevation[cell])}


# Requested limits, not loosened: what a lattice route under the profile must meet.
EXACT_MARGINS = (0., 0.)
_DIRECTION = {(int(dr), int(dc)): d for d, (dr, dc) in enumerate(kernels.DIRS16)}


def step_limits(terrain, cells, limits, weights):
    """For each straight step between consecutive cells of a field's line (DIRS16 neighbours): None when
    _measure accepts it under the requested limits (no SCREEN_MARGIN_PCT loosening), else what it breaks:
    "max_grade", "max_side_slope", both joined by "+", or "barrier" (blocked or unknown ground)."""
    arrays = _arrays(terrain, limits, weights, EXACT_MARGINS)
    (elevation, blocked, streams, gx, gy, lidar, dx, dy, limit_array, _, e_start, e_len, px, py, psin, pcos, pk) = arrays
    n = int(e_len.max())
    z, dist, wet = np.empty(n), np.empty(n), np.zeros(n, bool)
    nr_, nc_ = np.empty(n, np.int64), np.empty(n, np.int64)
    corridor = np.ones((1, 1), bool)
    loose = {"max_grade": kernels.MAX_GRADE, "max_side_slope": kernels.MAX_SIDE}
    def ok(r, c, d, relax=()):
        array = limit_array.copy()
        for key in relax:
            array[loose[key]] = 1e9
        return kernels._measure(r, c, d, elevation, blocked, streams, gx, gy, dx, dy, corridor, False,
                                e_start, e_len, px, py, psin, pcos, pk, array, z, dist, wet, nr_, nc_, lidar)[0]
    out = []
    for (r, c), (r2, c2) in zip(cells[:-1], cells[1:]):
        d = _DIRECTION[(r2-r, c2-c)]
        if ok(r, c, d):
            out.append(None)
        else:
            out.append(next(("+".join(relax) for relax in (("max_grade",), ("max_side_slope",), ("max_grade", "max_side_slope"))
                             if ok(r, c, d, relax)), "barrier"))
    return out


def blockage(terrain, start, goal, limits, weights, forward=None):
    """Where the requested limits block the coarse grid: a candidate line and its blocking stretches.

    The line is the best relaxed route (forward field traced from the goal, kind "relaxed") when the
    relaxed fields join the endpoints (forward = that field's (dist, parent), else it is computed), else
    the line of the field that drops the violated limit, as in diagnose: the gentlest-maximum-grade
    route ("minimax_grade") or the route without the side-slope limit ("no_side_slope"); None when
    neither joins them. Blocking stretches are runs of the line's steps that break the requested limits
    (step_limits), each {"from_m", "to_m", "first", "last" (step indices), "limit"}. A lattice-only
    failure can have none; then the whole line is the candidate."""
    dist, parent = forward if forward is not None else field(terrain, start, limits, weights)
    kind = "relaxed"
    if not np.isfinite(dist[goal]):
        kind = None
        for name, relaxed, mode in (("minimax_grade", replace(limits, max_grade_pct=1e9), kernels.MINIMAX),
                                    ("no_side_slope", replace(limits, max_side_slope_pct=1e9), kernels.SUM)):
            dist, parent = field(terrain, start, relaxed, weights, mode=mode)
            if np.isfinite(dist[goal]):
                kind = name
                break
    if kind is None:
        return {"line": None, "cells": [], "along_m": [], "length_m": 0., "stretches": [], "blocking_m": 0., "share": 0.}
    cells = trace(parent, goal)[::-1]
    points = to_points(cells, terrain)
    along = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    broken = step_limits(terrain, cells, limits, weights)
    stretches, i = [], 0
    while i < len(broken):
        if broken[i] is None:
            i += 1
            continue
        j, kinds = i, set()
        while j < len(broken) and broken[j] is not None:
            kinds.update(broken[j].split("+"))
            j += 1
        stretches.append({"from_m": float(along[i]), "to_m": float(along[j]), "first": i, "last": j-1, "limit": "+".join(sorted(kinds))})
        i = j
    blocking = sum(s["to_m"]-s["from_m"] for s in stretches)
    return {"line": kind, "cells": cells, "along_m": along.tolist(), "length_m": float(along[-1]), "stretches": stretches,
            "blocking_m": float(blocking), "share": float(blocking/along[-1]) if along[-1] > 0 else 0.}
