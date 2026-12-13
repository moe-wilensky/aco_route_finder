"""Metric terrain sampling and independent, full-geometry route validation."""
from dataclasses import dataclass
import math
from . import road_walking
import numpy as np
from .settings import Weights


class InvalidRoute(ValueError):
    pass


@dataclass
class Segment:
    # Local metric coordinates: x east, y south, origin at cell (0, 0) centre.
    points: np.ndarray
    headings: np.ndarray
    curvature: np.ndarray
    # How the samples were made, so they can be regenerated at another spacing (resample):
    # ("straight", start, end) or ("bezier", start, end, heading0, heading1, arm); None = unknown.
    shape: tuple | None = None


def translated(segment, offset):
    """The same segment moved by offset (its shape moves with it)."""
    offset = np.asarray(offset, float)
    shape = segment.shape
    if shape is not None:
        shape = (shape[0], np.asarray(shape[1])+offset, np.asarray(shape[2])+offset) + tuple(shape[3:])
    return Segment(segment.points+offset, segment.headings, segment.curvature, shape)


def resample(segment, spacing):
    """The same curve sampled at about spacing; samples define what the terrain checks see."""
    kind, start, end, *rest = segment.shape
    if kind == "straight":
        return straight(start, end, spacing)
    heading0, heading1, arm = rest
    return bezier(start, end, heading0, heading1, spacing, arm)


def source_gradient(elevation, source, dy, dx):
    """(gy, gx) as np.gradient, but differencing only between cells of the same source.

    Where a neighbour comes from another dataset, the one-sided difference to the same-source
    neighbour is used, and 0 when neither neighbour on that axis shares the source. A height step
    between datasets therefore never reads as slope. validation._slope mirrors this rule.
    """
    z = np.asarray(elevation, np.float32)
    if source is None:
        return np.gradient(z, dy, dx)
    src = np.asarray(source)
    out = []
    for axis, step in ((0, dy), (1, dx)):
        zz, ss = np.moveaxis(z, axis, -1), np.moveaxis(src, axis, -1)
        g = np.zeros(zz.shape)
        same_r = ss[..., 1:] == ss[..., :-1]          # cell i and i+1 share a source
        forward = (zz[..., 1:]-zz[..., :-1])/step       # one-sided difference i -> i+1
        left, right = np.zeros(zz.shape, bool), np.zeros(zz.shape, bool)
        right[..., :-1], left[..., 1:] = same_r, same_r
        fwd, bwd = np.zeros(zz.shape), np.zeros(zz.shape)
        fwd[..., :-1], bwd[..., 1:] = forward, forward
        central = np.zeros(zz.shape)
        central[..., 1:-1] = (zz[..., 2:]-zz[..., :-2])/(2*step)
        both = left & right
        g = np.where(both, central, np.where(right, fwd, np.where(left, bwd, 0.)))
        out.append(np.moveaxis(g, -1, axis).astype(np.float32))
    return out[0], out[1]


@dataclass
class Terrain:
    elevation: np.ndarray
    dx: float
    dy: float
    blocked: np.ndarray | None = None
    streams: np.ndarray | None = None
    # Per-cell dataset index (slopes difference within one dataset only); None = one dataset.
    source: np.ndarray | None = None
    # Cells with LiDAR data; constraints.coarse_grade_margin_pct tightens limits elsewhere. None = all LiDAR.
    lidar: np.ndarray | None = None
    # Dataset (mosaic tier) index per cell, -1 = none; used to find stretches on finer data. None = unknown.
    datasets: np.ndarray | None = None
    walk: object = None

    def __post_init__(self):
        self.elevation = np.asarray(self.elevation, dtype=np.float32)
        if self.elevation.ndim != 2 or min(self.elevation.shape) < 2:
            raise ValueError("Terrain must be at least 2 by 2")
        if not (math.isfinite(self.dx) and math.isfinite(self.dy) and self.dx > 0 and self.dy > 0):
            raise ValueError("Pixel dimensions must be finite positive metres")
        shape = self.elevation.shape
        self.blocked = np.zeros(shape, bool) if self.blocked is None else np.asarray(self.blocked, bool)
        self.streams = np.zeros(shape, bool) if self.streams is None else np.asarray(self.streams, bool)
        if self.blocked.shape != shape or self.streams.shape != shape:
            raise ValueError("Layer shape mismatch")
        if self.source is not None:
            self.source = np.asarray(self.source)
            if self.source.shape != shape:
                raise ValueError("Layer shape mismatch")
            if (self.source == self.source.flat[0]).all():
                self.source = None
        self.lidar = np.ones(shape, bool) if self.lidar is None else np.asarray(self.lidar, bool)
        if self.lidar.shape != shape:
            raise ValueError("Layer shape mismatch")
        self.blocked = self.blocked | ~np.isfinite(self.elevation)
        self.gy, self.gx = source_gradient(self.elevation, self.source, self.dy, self.dx)

    def with_blocked(self, blocked):
        """Same terrain with a different barrier mask (search-only restrictions); slopes are reused."""
        copy = object.__new__(Terrain)
        copy.__dict__.update(self.__dict__)
        copy.reverse_cache = None
        copy.blocked = np.asarray(blocked, bool) | ~np.isfinite(self.elevation)
        return copy

    def cell(self, point):
        x, y = point
        return int(math.floor(y / self.dy + .5)), int(math.floor(x / self.dx + .5))

    def valid_cell(self, row, col):
        return 0 <= row < self.elevation.shape[0] and 0 <= col < self.elevation.shape[1] and not self.blocked[row, col]

    def sample(self, points):
        """Bilinear elevation with no interpolation across unknown data."""
        points = np.asarray(points)
        x, y = points[:, 0] / self.dx, points[:, 1] / self.dy
        rows, cols = self.elevation.shape
        if np.any((x < -1e-7) | (y < -1e-7) | (x > cols-1+1e-7) | (y > rows-1+1e-7)):
            raise InvalidRoute("outside terrain")
        x, y = np.clip(x, 0, cols-1), np.clip(y, 0, rows-1)
        c0, r0 = np.floor(x).astype(int), np.floor(y).astype(int)
        c1, r1 = np.minimum(c0+1, cols-1), np.minimum(r0+1, rows-1)
        fx, fy = x-c0, y-r0
        z = np.zeros(len(x))
        for rr, cc, weight in ((r0,c0,(1-fx)*(1-fy)), (r0,c1,fx*(1-fy)), (r1,c0,(1-fx)*fy), (r1,c1,fx*fy)):
            active = weight > 1e-9
            if np.any(self.blocked[rr[active],cc[active]]):
                raise InvalidRoute("unknown elevation or barrier")
            z[active] += self.elevation[rr[active],cc[active]] * weight[active]
        rr, cc = np.floor(y+.5).astype(int), np.floor(x+.5).astype(int)
        # Supercover rule: a diagonal cannot cut between blocked adjacent cells.
        for i in range(1, len(rr)):
            if rr[i] != rr[i-1] and cc[i] != cc[i-1]:
                if self.blocked[rr[i],cc[i-1]] or self.blocked[rr[i-1],cc[i]]:
                    raise InvalidRoute("diagonal barrier crossing")
        return z, rr, cc


def straight(start, end, spacing):
    start, end = np.array(start, float), np.array(end, float)
    n = max(1, int(math.ceil(np.linalg.norm(end-start)/spacing)))
    points = np.linspace(start, end, n+1)
    heading = math.atan2(*(end-start)[::-1])
    return Segment(points, np.full(n+1, heading), np.zeros(n+1), ("straight", start, end))


def bezier(start, end, heading0, heading1, spacing, arm=None):
    """Cubic primitive with tangent continuity at lattice-state boundaries (arm defaults to chord/3)."""
    a, d = np.asarray(start,float), np.asarray(end,float)
    arm = np.linalg.norm(d-a) / 3 if arm is None else arm
    b = a + arm*np.array([math.cos(heading0),math.sin(heading0)])
    c = d - arm*np.array([math.cos(heading1),math.sin(heading1)])
    n = max(4, int(math.ceil((np.linalg.norm(b-a)+np.linalg.norm(c-b)+np.linalg.norm(d-c))/spacing)))
    while True:
        t = np.linspace(0,1,n+1)[:,None]
        points = (1-t)**3*a + 3*(1-t)**2*t*b + 3*(1-t)*t*t*c + t**3*d
        # Uniform t does not give uniform steps: refine until no chord exceeds spacing, so every check
        # (and the independent validator, which densifies to a quarter cell) sees the same samples.
        chord = float(np.linalg.norm(np.diff(points,axis=0),axis=1).max())
        if chord <= spacing*(1+1e-9):
            break
        n = int(math.ceil(n*chord/spacing))+1
    deriv = 3*(1-t)**2*(b-a)+6*(1-t)*t*(c-b)+3*t*t*(d-c)
    second = 6*(1-t)*(c-2*b+a)+6*t*(d-2*c+b)
    speed = np.linalg.norm(deriv,axis=1)
    if np.any(speed < 1e-9):
        raise InvalidRoute("degenerate primitive")
    curvature = np.abs(deriv[:,0]*second[:,1]-deriv[:,1]*second[:,0])/speed**3
    return Segment(points, np.arctan2(deriv[:,1],deriv[:,0]), curvature, ("bezier", a, d, heading0, heading1, arm))


def evaluate_segment(terrain, segment, limits):
    """Return physical measurements; no search state or heuristic is consulted."""
    z, rr, cc = terrain.sample(segment.points)
    distances = np.linalg.norm(np.diff(segment.points,axis=0),axis=1)
    if np.any(distances <= 1e-10):
        raise InvalidRoute("zero-length segment")
    dz = np.diff(z)
    grades = np.abs(dz)/distances
    # Side slope is perpendicular to travel, rather than along-trail grade.
    gx, gy = terrain.gx[rr,cc], terrain.gy[rr,cc]
    side = np.abs(-gx*np.sin(segment.headings)+gy*np.cos(segment.headings))
    if not np.all(np.isfinite(side)):
        raise InvalidRoute("unknown adjacent slope")
    # Off LiDAR, the grade and side-slope limits tighten by coarse_grade_margin_pct (step i ends at sample i+1).
    margin = np.where(terrain.lidar[rr,cc], 0., limits.coarse_grade_margin_pct)
    if np.any(grades*100 > limits.max_grade_pct-margin[1:]+1e-6):
        raise InvalidRoute("maximum grade")
    if np.any(side*100 > limits.max_side_slope_pct-margin+1e-6):
        raise InvalidRoute("maximum side slope")
    kmax = float(segment.curvature.max(initial=0))
    if limits.min_turn_radius_m and kmax > 1/limits.min_turn_radius_m+1e-8:
        raise InvalidRoute("minimum turn radius")
    wet = terrain.streams[rr,cc]
    crossings = np.flatnonzero(wet[1:] & ~wet[:-1])+1
    return {
        **(road_walking.measure(terrain.walk, segment.points, distances, dz) if terrain.walk else {}),
        "distance_m": float(distances.sum()),
        "ascent_m": float(np.maximum(dz,0).sum()),
        "descent_m": float(np.maximum(-dz,0).sum()),
        "max_grade_pct": float(grades.max(initial=0)*100),
        "max_side_slope_pct": float(side.max(initial=0)*100),
        "side_exposure_m": float(np.sum((side[1:]+side[:-1])/2*distances)),
        "grade_exposure_m": float(np.sum(grades*grades*distances)),
        "curvature_rad": float(np.sum((segment.curvature[1:]+segment.curvature[:-1])/2*distances)),
        "max_curvature": kmax,
        "stream_crossings": len(crossings),
        "crossing_points": segment.points[crossings].tolist(),
        "distances": distances, "grades": grades, "elevations": z,
    }


def advance_steep(measurements, limits, steep=0., recovery=0., quantum=1.):
    """Conservative finite state: round steep up, recovery down at each primitive."""
    peak = steep
    for distance, grade in zip(measurements["distances"],measurements["grades"]):
        if grade*100 > limits.sustained_grade_pct+1e-6:
            steep += float(distance)
            recovery = 0.
            peak = max(peak, steep)
            if steep > limits.max_steep_m+1e-7:
                raise InvalidRoute("maximum sustained steep distance")
        elif steep:
            recovery += float(distance)
            if recovery+1e-7 >= limits.recovery_m:
                steep = recovery = 0.
    rounded = math.ceil(max(0,steep-1e-8)/quantum)
    if rounded*quantum > limits.max_steep_m+1e-7:
        raise InvalidRoute("maximum sustained steep distance (conservative rounding)")
    return rounded, math.floor((recovery+1e-8)/quantum), peak


def steep_sections(distances, grades, limits):
    """Sustained-steep sections, ending only after a full recovery (as advance_steep)."""
    sections, current, steep, recovery, along = [], None, 0., 0., 0.
    for distance, grade in zip(distances, grades):
        if grade*100 > limits.sustained_grade_pct+1e-6:
            if current is None:
                current = {"start_m": along, "end_m": along, "length_m": 0., "max_grade_pct": 0.}
            steep += float(distance)
            recovery = 0.
            current.update(end_m=along+float(distance), length_m=steep, max_grade_pct=max(current["max_grade_pct"], float(grade*100)))
        elif steep:
            recovery += float(distance)
            if recovery+1e-7 >= limits.recovery_m:
                sections.append(current)
                current, steep, recovery = None, 0., 0.
        along += float(distance)
    if current is not None:
        sections.append(current)
    return sections


def self_crossings(points):
    """Points where the polyline crosses, touches or retraces itself (adjacent segments excluded).

    A trail through its own track is a junction where a hiker would cut the loop, so such a route
    is not a usable alignment. Segments are bucketed on a grid of twice the longest segment, so
    only nearby pairs are tested.
    """
    p = np.asarray(points, float)
    if len(p) < 4:
        return []
    a, b = p[:-1], p[1:]
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    size = max(float((hi-lo).max()), 1e-6)*2
    buckets = {}
    for i, (x0, y0, x1, y1) in enumerate(np.c_[lo, hi]//size):
        for gx in range(int(x0), int(x1)+1):
            for gy in range(int(y0), int(y1)+1):
                buckets.setdefault((gx, gy), []).append(i)
    eps, found = 1e-7, {}
    for ids in buckets.values():
        if len(ids) < 2:
            continue
        ids = np.asarray(ids)
        for n, i in enumerate(ids[:-1]):
            j = ids[n+1:]
            j = j[(np.abs(j-i) > 1) & np.all(lo[j] <= hi[i]+eps, axis=1) & np.all(hi[j] >= lo[i]-eps, axis=1)]
            if not len(j):
                continue
            r, q, t_ = b[i]-a[i], a[j], b[j]-a[j]
            den = r[0]*t_[:, 1]-r[1]*t_[:, 0]
            w = q-a[i]
            cross_w = w[:, 0]*r[1]-w[:, 1]*r[0]
            proper = np.abs(den) > eps*np.linalg.norm(r)*np.linalg.norm(t_, axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                t = (w[:, 0]*t_[:, 1]-w[:, 1]*t_[:, 0])/den
                u = cross_w/den
            hit = proper & (t >= -eps) & (t <= 1+eps) & (u >= -eps) & (u <= 1+eps)
            # Collinear overlap: a leg that retraces part of an earlier one.
            length = max(float(np.linalg.norm(r)), 1e-12)
            along = (w@r)/length**2, ((b[j]-a[i])@r)/length**2
            overlap = ~proper & (np.abs(cross_w) <= eps*length) & (np.maximum(along[0], along[1]) >= -eps) & (np.minimum(along[0], along[1]) <= 1+eps)
            for k in np.flatnonzero(hit | overlap):
                point = a[i]+min(max(t[k] if hit[k] else 0., 0.), 1.)*r
                key = (min(i, j[k]), max(i, j[k]))
                found.setdefault(key, point.tolist())
    # One location per crossing: merge hits within a metre (a touch at a shared vertex hits up to four pairs).
    merged = []
    for point in found.values():
        if all(math.dist(point, m) > 1 for m in merged):
            merged.append(point)
    return merged


# Heuristic bounds are shrunk by this factor so floating-point error never makes them exceed a true cost.
BOUND_SHRINK = 1-1e-9


def lower_bound(distance, rise, w_grade, w_ascent, w_descent, max_grade_pct, minimum=0.):
    """Admissible, consistent lower bound on objective_cost for any route covering a horizontal
    distance `distance` (straight-line, metres) with net rise `rise`.

    Grades are |dz|/horizontal step length, so a route of length L has sum(grade^2 * step) >=
    rise^2/L (Cauchy-Schwarz), with L >= distance and L >= |rise|/max grade. L + w*rise^2/L is
    smallest at L = |rise|*sqrt(w). The bound is sublinear in (distance, rise), hence consistent.
    kernels.lower_bound mirrors it.
    """
    h = abs(rise)
    gmax = (max_grade_pct+1e-6)/100
    length = max(distance, h/gmax) if gmax > 0 else distance
    if minimum > 0:
        return minimum*length*(1-1e-9)
    if w_grade > 0 and h > 0:
        length = max(length, h*math.sqrt(w_grade))
        value = length + w_grade*h*h/length
    else:
        value = length
    value += w_ascent*max(rise, 0.) + w_descent*max(-rise, 0.)
    return value*BOUND_SHRINK


def objective_cost(m, weights):
    """Length plus every weighted penalty; kernels.astar_chunk adds the terms in this order."""
    cost = m.get("weighted_distance_m", m["distance_m"])
    cost += weights.grade*m.get("charged_grade_exposure_m", m["grade_exposure_m"]) + weights.ascent*m.get("charged_ascent_m", m["ascent_m"]) + weights.descent*m.get("charged_descent_m", m["descent_m"])
    cost += weights.side_slope*m["side_exposure_m"] + weights.curvature*m["curvature_rad"] + weights.stream_crossing*m["stream_crossings"]
    return cost


def validate_route(terrain, segments, start, goal, limits, weights=None, start_state=(0, 0)):
    """Recompute constraints, cost, and metrics from the exported geometry.

    start_state = (steep, recovery) carried in from a preceding route piece (whole metres, as
    advance_steep returns them); the result's "end_state" is the state at the goal.
    """
    weights = weights or Weights()
    start_xy, goal_xy = np.array([start[1]*terrain.dx,start[0]*terrain.dy]), np.array([goal[1]*terrain.dx,goal[0]*terrain.dy])
    if not segments:
        if start != goal or not terrain.valid_cell(*start):
            raise InvalidRoute("empty or incomplete route")
        return {"distance_m":0., "ascent_m":0., "descent_m":0., "max_grade_pct":0., "max_side_slope_pct":0., "side_exposure_m":0., "grade_exposure_m":0., "curvature_rad":0., "stream_crossings":0, "crossing_points":[], "self_crossings":0, "self_crossing_points":[], "max_steep_m":0., "steep_sections":[], "min_turn_radius_m":None, "objective_cost":0., "profile":[[0.,float(terrain.elevation[start]),0.]], "points":[start_xy.tolist()], "end_state":list(start_state)}
    if not np.allclose(segments[0].points[0],start_xy,atol=1e-7,rtol=0) or not np.allclose(segments[-1].points[-1],goal_xy,atol=1e-7,rtol=0):
        raise InvalidRoute("route does not reach exact endpoint cell")
    total = {key:0. for key in ("distance_m","ascent_m","descent_m","side_exposure_m","grade_exposure_m","curvature_rad","stream_crossings","objective_cost","max_grade_pct","max_side_slope_pct","max_steep_m")}
    points, profile, crossings, all_distances, all_grades = [], [], [], [], []
    steep, recovery = start_state
    max_curve = 0.
    previous = None
    for segment in segments:
        if previous is not None:
            if not np.allclose(previous.points[-1],segment.points[0],atol=1e-7,rtol=0):
                raise InvalidRoute("disconnected geometry")
            angle = abs(math.atan2(math.sin(previous.headings[-1]-segment.headings[0]),math.cos(previous.headings[-1]-segment.headings[0])))
            if limits.min_turn_radius_m > 0 and angle > 1e-6:
                raise InvalidRoute("discontinuous turn")
            if angle > 1e-6:
                max_curve = math.inf
        m = evaluate_segment(terrain,segment,limits)
        steep,recovery,peak = advance_steep(m,limits,steep,recovery)
        offset = total["distance_m"]
        road_walking.accumulate(total, m, offset)
        along = np.r_[0,np.cumsum(m["distances"])]+offset
        profile.extend([[float(d),float(z),float(g*100)] for d,z,g in zip(along[1:],m["elevations"][1:],m["grades"])])
        if not points:
            points.append(segment.points[0].tolist())
            profile.insert(0,[0.,float(m["elevations"][0]),0.])
        points.extend(segment.points[1:].tolist())
        crossings.extend(m["crossing_points"])
        all_distances.extend(m["distances"]); all_grades.extend(m["grades"])
        for key in ("distance_m","ascent_m","descent_m","side_exposure_m","grade_exposure_m","curvature_rad","stream_crossings"):
            total[key] += m[key]
        for key in ("max_grade_pct","max_side_slope_pct"):
            total[key] = max(total[key],m[key])
        total["max_steep_m"] = max(total["max_steep_m"],peak)
        max_curve = max(max_curve,m["max_curvature"])
        total["objective_cost"] += objective_cost(m,weights)
        previous = segment
    loops = self_crossings(points)
    total.update(min_turn_radius_m=1/max_curve if max_curve else None,points=points,profile=profile,crossing_points=crossings,
                 self_crossings=len(loops),self_crossing_points=loops,
                 steep_sections=steep_sections(all_distances,all_grades,limits),end_state=[steep,recovery])
    return total
