"""Vehicle network for the least-effort engine: the roads a car may use, as a directed graph.

Pure numpy/scipy; `least_effort.geodata` reads the sources (BC Digital Road Atlas lines, the OSM vehicle index)
and hands `build` projected `RoadLine`s and `OsmData`.

- Which roads a driver may use (the user's table, 2026-12-14): `classify_dra_vehicle`. Confirmed roads serve
  both policies; uncertain ones the primary policy only (edge flag UNCERTAIN).
- DRA gives the geometry. OSM moves onto it by proximity (`transfer_osm`): a way's oneway, access and 4wd_only
  onto a DRA line it follows, barriers onto the line their way follows, parking points onto the nearest road
  where a car may stop. OSM geometry never becomes a road.
- Junctions, clipping (to the road area) and the vertices where a line crosses a cell boundary of the walk
  grid come from `network.topology`, so inside the grid the vehicle vertices of a line coincide with the
  pedestrian nodes of the same line.
- A closed or unknown gate splits its line into two vertices at the gate's point: none join them across a
  closed gate, two zero-length edges flagged GATE_UNKNOWN and UNCERTAIN across an unknown one. An open gate
  changes nothing.
- Stops: a vertex inside the grid on a road where a car may stop (not highway or arterial, bridge or tunnel, nor
  over water that stops a walker: documented parking neither)
  that a pedestrian node of the same line coincides with (within network.JOIN_M). Its parking is confirmed
  when one of those roads at the vertex is confirmed, else uncertain; documented parking (`attach`) is
  confirmed.
- Water never stops a car: a road over water that would stop a walker, without evidence of a bridge, has one
  assumed (edge flag ASSUMED_BRIDGE), with evidence it is flagged BRIDGE. Only edges inside the grid are judged: its water layers end there.
"""
import math
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from . import network as networks
from . import water as waters
from .contract import (ASSUMED_BRIDGE, BRIDGE, DIRECTION_ASSUMED, GATE_UNKNOWN, PARKING_CONFIRMED, PARKING_UNCERTAIN, TUNNEL,
                       UNCERTAIN, VehicleNetwork)
from .settings import ROAD_CLASSES, ROAD_SURFACES, Drive

# --- Classification (the user's table, 2026-12-14) ---

DRIVABLE_KINDS = {"road", "bridge", "tunnel"}
CONFIRMED_CLASSES = {"highway", "arterial", "collector", "local", "ramp", "lane", "service", "resource"}
UNCERTAIN_CLASSES = {"recreation", "unknown"}
CLASS_ALIASES = {"alleyway": "lane", "yield": "lane", "unclassified": "unknown"}
NO_STOP_CLASSES = {"highway", "arterial"}
SURFACE_CODES = {"paved": "paved", "loose": "loose", "rough": "rough", "seasonal": "poor", "overgrown": "poor",
                 "unknown": "poor"}
UNCERTAIN_SURFACES = {"rough", "poor"}
DENIED_ACCESS = {"restricted", "closed", "private"}

# OSM way access (motor_vehicle before access): denied drops the road, uncertain leaves it to the primary policy.
OSM_DENIED = {"no", "private"}
OSM_UNCERTAIN = {"destination", "permit", "forestry", "agricultural", "delivery", "customers"}
OSM_OPEN = {"yes", "permissive"}
OSM_FORWARD = {"yes", "1", "true"}
OSM_BACKWARD = {"-1", "reverse"}
OSM_TWO_WAY = {"no", "0", "false"}
# Barriers: gates take their state from their tags (unknown without them); blockers are closed unless motor
# vehicles are allowed through; other barrier values (cattle_grid, toll_booth, ...) are ignored.
GATES = {"gate", "lift_gate", "swing_gate", "sliding_gate", "chain", "bar"}
BLOCKERS = {"bollard", "block", "jersey_barrier", "log", "boulder", "kissing_gate", "stile", "turnstile"}
OPEN, UNKNOWN, CLOSED = "open", "unknown", "closed"

# --- Matching (assumption 4) ---

SAMPLE_M = 1.  # lines and ways are sampled this finely; distances are good to half of it
LINE_SHARE = .8  # a DRA line takes a way's attributes when this share of it follows matching ways
MAX_ANGLE_DEG = 30.  # ... at an angle below this
GATE_WINDOW_M = 25.  # a gate's way must follow the DRA line for this far either side of the gate (or to its end)
STOP_M = networks.JOIN_M  # a vehicle vertex and a pedestrian node this close are one point


@dataclass(frozen=True)
class RoadClass:
    road_class: int  # index into ROAD_CLASSES
    surface: int  # index into ROAD_SURFACES
    uncertain: bool
    stop_ok: bool  # a car may stop on it (not highway or arterial, bridge or tunnel)
    bridge: bool = False
    tunnel: bool = False


def classify_dra_vehicle(kind, road_class, surface, access=""):
    """The RoadClass of a Digital Road Atlas line from its normalised FEATURE_TYPE, ROAD_CLASS and ROAD_SURFACE
    (lower case, "unknown" when empty) and ACCESS; None when a driver may not use it."""
    if kind not in DRIVABLE_KINDS or str(access or "").strip().lower() in DENIED_ACCESS:
        return None
    road_class = CLASS_ALIASES.get(road_class, road_class)
    code = SURFACE_CODES.get(surface)
    if road_class not in CONFIRMED_CLASSES | UNCERTAIN_CLASSES or code is None:
        return None
    bridge, tunnel = kind == "bridge", kind == "tunnel"
    return RoadClass(ROAD_CLASSES.index(road_class), ROAD_SURFACES.index(code),
                     road_class in UNCERTAIN_CLASSES or code in UNCERTAIN_SURFACES,
                     road_class not in NO_STOP_CLASSES and not bridge and not tunnel, bridge, tunnel)


@dataclass
class RoadLine:
    """A drivable line in the grid's CRS (network.topology reads source_id, points, node_ids and special)."""
    source_id: str
    points: np.ndarray
    kind: RoadClass
    node_ids: list | None = None

    @property
    def special(self):
        return self.kind.bridge or self.kind.tunnel


@dataclass
class OsmWay:
    points: np.ndarray  # (n, 2) in the grid's CRS
    tags: dict


@dataclass
class OsmBarrier:
    point: tuple
    tags: dict
    ways: tuple = ()  # indices of the drivable OsmWays it lies on


@dataclass
class OsmData:
    ways: list = field(default_factory=list)
    barriers: list = field(default_factory=list)
    parking: list = field(default_factory=list)  # (x, y) points


def _access(tags):
    return tags.get("motor_vehicle", tags.get("access"))


def way_access(tags):
    """"denied", "uncertain" or None from a way's motor_vehicle (else access) tag."""
    value = _access(tags)
    return "denied" if value in OSM_DENIED else "uncertain" if value in OSM_UNCERTAIN else None


def way_oneway(tags):
    """"forward", "backward" or "both" along the way's digitised direction (OSM defaults: motorways and
    roundabouts one-way)."""
    value = tags.get("oneway")
    if value in OSM_FORWARD:
        return "forward"
    if value in OSM_BACKWARD:
        return "backward"
    if value is None and (tags.get("highway") in ("motorway", "motorway_link") or tags.get("junction") == "roundabout"):
        return "forward"
    return "both"


def barrier_state(tags):
    """OPEN, UNKNOWN or CLOSED for a car, or None for a barrier that does not stop one."""
    value, locked = _access(tags), tags.get("locked") == "yes"
    kind = tags.get("barrier")
    if kind in GATES:
        if value in OSM_DENIED or locked:
            return CLOSED
        return OPEN if value in OSM_OPEN else UNKNOWN
    if kind in BLOCKERS:
        return OPEN if value in OSM_OPEN and not locked else CLOSED
    return None


# --- Geometry ---

def _segments(points):
    points = np.asarray(points, np.float64)[:, :2]
    return points[:-1], points[1:]


def _nearest_on(points, point):
    """(distance, foot point, segment) of the polyline's nearest point to `point`."""
    a, b = _segments(points)
    t, gap = networks._foot(a, b, np.asarray(point, np.float64))
    k = int(np.argmin(gap))
    return float(gap[k]), a[k] + t[k] * (b[k] - a[k]), k


def _distances(points, polyline):
    """Distance from each point to the polyline (exact, over all its segments)."""
    a, b = _segments(polyline)
    d = b - a
    squares = (d * d).sum(axis=1)
    p = np.asarray(points, np.float64)[:, None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        t = np.where(squares > 0, ((p - a) * d).sum(axis=2) / squares, 0.)
    t = np.clip(t, 0., 1.)
    return np.hypot(*(a + t[..., None] * d - p).transpose(2, 0, 1)).min(axis=1)


def _samples(points):
    """Midpoints of pieces of at most SAMPLE_M along a polyline: (points, piece lengths, unit directions,
    distance along)."""
    a, b = _segments(points)
    out, weights, directions, along = [], [], [], []
    start = 0.
    for p, q in zip(a, b):
        length = math.hypot(*(q - p))
        if length <= 0:
            continue
        n = max(1, math.ceil(length / SAMPLE_M))
        t = (np.arange(n) + .5) / n
        out.append(p + t[:, None] * (q - p))
        weights.append(np.full(n, length / n))
        directions.append(np.tile((q - p) / length, (n, 1)))
        along.append(start + t * length)
        start += length
    if not out:
        return np.zeros((0, 2)), np.zeros(0), np.zeros((0, 2)), np.zeros(0)
    return np.vstack(out), np.concatenate(weights), np.vstack(directions), np.concatenate(along)


# --- OSM transfer ---

@dataclass
class Transfer:
    """What OSM says about one DRA line: `way` (the index of the way it follows, None: unmatched), direction
    ("forward"/"backward" along the DRA line, "both"; None when unmatched: two-way, assumed), access ("denied",
    "uncertain" or None), rough (4wd_only), gates [(point on the line, state)] and parking [point on the line]."""
    way: int | None = None
    direction: str | None = None
    access: str | None = None
    rough: bool = False
    gates: list = field(default_factory=list)
    parking: list = field(default_factory=list)


def transfer_osm(lines, osm, settings=None):
    """(transfers, counts): a Transfer per line (RoadLine) from `osm` (OsmData), as the module docstring says:
    - a way's oneway, access and 4wd_only move onto a line when at least LINE_SHARE of the line lies within
      osm_match_m of that one way at an angle below MAX_ANGLE_DEG (each sample taken by the nearest way at
      such an angle);
    - a barrier within osm_match_m of a line moves onto the nearest line whose way it lies on runs within
      osm_match_m of it for GATE_WINDOW_M either side of the barrier (or to the way's end);
    - a parking point within parking_match_m of a line where a car may stop moves onto the nearest such line."""
    settings = settings or Drive()
    match_m = settings.osm_match_m
    transfers = [Transfer() for _ in lines]
    counts = {"lines": len(lines), "lines_matched": 0, "oneway_lines": 0, "denied_lines": 0,
              "uncertain_access_lines": 0, "rough_4wd_lines": 0, "gates": {OPEN: 0, UNKNOWN: 0, CLOSED: 0},
              "gates_unmatched": 0, "barriers_ignored": 0, "parking": 0, "parking_unmatched": 0}
    if not lines:
        return transfers, counts

    # Densified ways: points, way index, unit direction, distance along the way.
    way_samples = [_samples(way.points) for way in osm.ways]
    if any(len(s[0]) for s in way_samples):
        w_points = np.vstack([s[0] for s in way_samples])
        w_index = np.concatenate([np.full(len(s[0]), i) for i, s in enumerate(way_samples)])
        w_dirs = np.vstack([s[2] for s in way_samples])
        tree = cKDTree(w_points)
        cos_max = math.cos(math.radians(MAX_ANGLE_DEG))
        for i, line in enumerate(lines):
            points, weights, dirs, _ = _samples(line.points)
            if not len(points):
                continue
            k = min(8, len(w_points))
            gaps, near = tree.query(points, k=k, distance_upper_bound=match_m)
            gaps, near = gaps.reshape(len(points), k), near.reshape(len(points), k)
            covered = np.full(len(points), -1)
            sense = np.zeros(len(points))
            for j in range(len(points)):
                for gap, n in zip(gaps[j], near[j]):
                    if not np.isfinite(gap):
                        break
                    dot = float(dirs[j] @ w_dirs[n])
                    if abs(dot) >= cos_max:
                        covered[j], sense[j] = w_index[n], math.copysign(1., dot)
                        break
            if not (covered >= 0).any():
                continue
            shares = np.bincount(covered[covered >= 0], weights[covered >= 0], minlength=len(osm.ways))
            way = int(np.argmax(shares))
            if shares[way] < LINE_SHARE * weights.sum():  # one way must follow the line, not several together
                continue
            tags = osm.ways[way].tags
            along = float(np.sum(weights[covered == way] * sense[covered == way])) >= 0
            oneway = way_oneway(tags)
            direction = oneway if oneway == "both" else (oneway if along else
                                                         {"forward": "backward", "backward": "forward"}[oneway])
            t = transfers[i]
            t.way, t.direction, t.access = way, direction, way_access(tags)
            t.rough = tags.get("4wd_only") == "yes"
            counts["lines_matched"] += 1
            counts["oneway_lines"] += direction != "both"
            counts["denied_lines"] += t.access == "denied"
            counts["uncertain_access_lines"] += t.access == "uncertain"
            counts["rough_4wd_lines"] += t.rough

    # Line samples for finding lines near a point.
    line_samples = [_samples(line.points)[0] for line in lines]
    l_points = np.vstack([s for s in line_samples if len(s)] or [np.zeros((0, 2))])
    l_index = np.concatenate([np.full(len(s), i) for i, s in enumerate(line_samples)] or [np.zeros(0, int)])
    l_tree = cKDTree(l_points) if len(l_points) else None

    def near_lines(point, radius, wanted=lambda i: True):
        """[(distance, foot, line)] of lines within radius of point, nearest first."""
        if l_tree is None:
            return []
        candidates = {int(l_index[j]) for j in l_tree.query_ball_point(point, radius + SAMPLE_M)}
        out = []
        for i in sorted(candidates):
            if not wanted(i):
                continue
            gap, foot, _ = _nearest_on(lines[i].points, point)
            if gap <= radius:
                out.append((gap, foot, i))
        return sorted(out, key=lambda item: (item[0], item[2]))

    for barrier in osm.barriers:
        state = barrier_state(barrier.tags)
        if state is None:
            counts["barriers_ignored"] += 1
            continue
        point = np.asarray(barrier.point, np.float64)
        chosen = None
        for gap, foot, i in near_lines(point, match_m, lambda i: transfers[i].access != "denied"):
            for w in barrier.ways:
                samples, _, _, along = way_samples[w]
                if not len(samples):
                    continue
                at = along[int(np.argmin(np.hypot(*(samples - point).T)))]
                window = samples[np.abs(along - at) <= GATE_WINDOW_M]
                if len(window) and _distances(window, lines[i].points).max() <= match_m:
                    chosen = (foot, i)
                    break
            if chosen:
                break
        if chosen is None:
            counts["gates_unmatched"] += 1
            continue
        transfers[chosen[1]].gates.append((tuple(chosen[0]), state))
        counts["gates"][state] += 1

    for point in osm.parking:
        found = near_lines(np.asarray(point, np.float64), settings.parking_match_m,
                           lambda i: lines[i].kind.stop_ok and transfers[i].access != "denied")
        if not found:
            counts["parking_unmatched"] += 1
            continue
        _, foot, i = found[0]
        transfers[i].parking.append(tuple(foot))
        counts["parking"] += 1
    return transfers, counts


# --- Build ---

def _locate(positions, sequence, point):
    """(segment index, parameter) of the sequence's segment passing nearest the point, or None beyond JOIN_M."""
    pts = positions[sequence]
    a, b = pts[:-1], pts[1:]
    t, gap = networks._foot(a, b, np.asarray(point, np.float64))
    k = int(np.argmin(gap))
    return (k, float(t[k])) if gap[k] <= networks.JOIN_M else None


def build(lines, area, grid, ped, osm=None, settings=None, water=None, exclusions=None):
    """The VehicleNetwork of `lines` (RoadLine) over `area` (xmin, ymin, xmax, ymax: the road area, the walk
    grid's box and more) with cell-boundary vertices inside `grid`, OSM attributes from `osm` (OsmData, None:
    none, every road two-way and DIRECTION_ASSUMED), and stops matched to the pedestrian network `ped` built
    on `grid` (None: no stops). Documented parking becomes vertices listed in `parking` (see attach). water: the
    water.Water that judges the edges inside the grid (None: none is judged). exclusions: exclusions.Exclusions:
    roads are cut at their outlines and the parts inside dropped, with their gates and parking (A3). Returns
    (vehicle, info)."""
    settings = settings or Drive()
    transfers, counts = transfer_osm(lines, osm, settings) if osm is not None else ([Transfer() for _ in lines], {})
    kept = [(line, t) for line, t in zip(lines, transfers) if t.access != "denied"]
    by_line = {id(line): t for line, t in kept}
    base, _, sequences = networks.topology([line for line, _ in kept], grid, box=area)
    positions = list(base)

    def add(point):
        positions.append(np.asarray(point, np.float64))
        return len(positions) - 1

    # Gates and parking as vertices on their lines' sequences; closed and unknown gates split them.
    pieces, gate_edges, parking = [], [], []
    for line, sequence in sequences:
        t = by_line[id(line)]
        items = [(point, state) for point, state in t.gates if state != OPEN] + [(point, None) for point in t.parking]
        placed = [(*at, point, state) for point, state in items
                  if (at := _locate(base, sequence, point)) is not None]
        nodes, gates, inserted = list(sequence), {}, []
        # Last first, so an insertion never shifts a position still to come.
        for k, _, point, state in sorted(placed, key=lambda p: (p[0], p[1]), reverse=True):
            a, b = sequence[k], sequence[k + 1]
            if math.hypot(*(base[a] - point)) <= networks.JOIN_M:
                node = a
            elif math.hypot(*(base[b] - point)) <= networks.JOIN_M:
                node = b
            elif (same := next((n for n in inserted if math.hypot(*(positions[n] - point)) <= networks.JOIN_M),
                               None)) is not None:
                node = same  # items with one foot share its vertex (a gate and parking, or two parking points)
            else:
                node = add(point)
                nodes.insert(k + 1, node)
                inserted.append(node)
            if state is None:
                parking.append(node)
            else:  # of two gates at one point the more restrictive holds
                gates[node] = CLOSED if CLOSED in (state, gates.get(node)) else state
        piece = []
        for i, n in enumerate(nodes):
            if n not in gates:
                piece.append(n)
                continue
            twin = add(positions[n])
            if gates[n] == UNKNOWN:
                gate_edges.append((n, twin, line))
            if 0 < i < len(nodes) - 1:
                piece.append(n)
                pieces.append((line, piece))
                piece = [twin]
            else:  # at an end the line keeps the twin and the junction stays with the other lines
                piece.append(twin)
        pieces.append((line, piece))
    positions = np.array(positions, np.float64).reshape(-1, 2)
    if water is not None:
        pieces, positions = _shore_cuts(pieces, positions, water)
    barred = set()
    if exclusions:
        pieces, positions = _shore_cuts(pieces, positions, exclusions)
        pairs = [(a, b) for _, piece in pieces for a, b in zip(piece, piece[1:])]
        pairs += [(a, b) for a, b, _ in gate_edges]
        if pairs:
            ends = np.array(pairs)
            inside = exclusions.inside((positions[ends[:, 0]] + positions[ends[:, 1]]) / 2)
            barred = {pair for pair, out in zip(pairs, inside.tolist()) if out}

    # Directed edges.
    source_ids, source_index = [], {}
    edges, lengths, classes, surfaces, flags, sources = [], [], [], [], [], []

    def emit(a, b, line, flag, length):
        source = source_index.setdefault(line.source_id, len(source_ids))
        if source == len(source_ids):
            source_ids.append(line.source_id)
        t = by_line[id(line)]
        surface = max(line.kind.surface, ROAD_SURFACES.index("rough")) if t.rough else line.kind.surface
        edges.append((a, b))
        lengths.append(length)
        classes.append(line.kind.road_class)
        surfaces.append(surface)
        flags.append(flag)
        sources.append(source)

    def base_flags(line):
        t = by_line[id(line)]
        uncertain = line.kind.uncertain or t.access == "uncertain" or t.rough
        return ((UNCERTAIN if uncertain else 0) | (DIRECTION_ASSUMED if t.direction is None else 0)
                | (BRIDGE if line.kind.bridge else 0) | (TUNNEL if line.kind.tunnel else 0))

    for line, piece in pieces:
        flag, direction = base_flags(line), by_line[id(line)].direction or "both"
        for a, b in zip(piece, piece[1:]):
            length = float(np.hypot(*(positions[b] - positions[a])))
            if length < networks.MERGE_M or (a, b) in barred:
                continue
            if direction in ("both", "forward"):
                emit(a, b, line, flag, length)
            if direction in ("both", "backward"):
                emit(b, a, line, flag, length)
    for a, b, line in gate_edges:
        if (a, b) in barred:
            continue
        flag = base_flags(line) | UNCERTAIN | GATE_UNKNOWN
        emit(a, b, line, flag, 0.)
        emit(b, a, line, flag, 0.)

    edges, flags = np.array(edges, np.int64).reshape(-1, 2), np.array(flags, np.int64)
    if water is not None and len(edges):
        a, b = positions[edges[:, 0]], positions[edges[:, 1]]
        xmin, ymin, xmax, ymax = networks._box(grid)
        x, y = ((a + b) / 2).T
        judged = np.flatnonzero((x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax) & (flags & GATE_UNKNOWN == 0))
        verdicts, _ = water.judge(a[judged], b[judged], np.zeros(len(judged), bool),
                                  flags[judged] & (BRIDGE | TUNNEL) != 0, np.ones(len(judged), bool))
        flags[judged[verdicts == waters.ASSUMED]] |= ASSUMED_BRIDGE
        flags[judged[verdicts == waters.DOCUMENTED]] |= BRIDGE
    used = np.unique(edges)
    index = np.full(len(positions), -1, np.int64)
    index[used] = np.arange(len(used))
    vehicle = VehicleNetwork(positions[used], index[edges], np.array(lengths), np.array(classes), np.array(surfaces),
                             flags, source_ids, np.array(sources, np.int64), None,
                             np.array(sorted({int(index[v]) for v in parking if index[v] >= 0}), np.int64), area)
    ok_sources = {line.source_id for line, _ in kept if line.kind.stop_ok}
    vehicle.stops = _stops(vehicle, grid, ped, ok_sources)
    if water is not None and len(used):  # a car does not stop on a bridge over water, known or assumed
        x, y = vehicle.nodes.T
        wet = (x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax)
        wet[wet] = water.over(vehicle.nodes[wet])
        vehicle.stops = vehicle.stops[~wet[vehicle.stops[:, 0]]]
        vehicle.parking = vehicle.parking[~wet[vehicle.parking]]
    return vehicle, counts


def _shore_cuts(pieces, positions, water):
    """(pieces, positions) with each line cut where it crosses the outline of water that stops a walker
    (water.Water.cuts, as network.build cuts the pedestrian lines), so that a bridge flag covers only the part over
    the water and a car may stop on the dry approach."""
    pairs = [(a, b) for _, piece in pieces for a, b in zip(piece, piece[1:])]
    if not pairs:
        return pieces, positions
    ends = np.array(pairs)
    cuts = water.cuts(positions[ends[:, 0]], positions[ends[:, 1]], networks.MERGE_M)
    extra, out, k = [], [], 0
    for line, piece in pieces:
        nodes = [piece[0]]
        for a, b in zip(piece, piece[1:]):
            for t in cuts[k].tolist():
                extra.append(positions[a] + t * (positions[b] - positions[a]))
                nodes.append(len(positions) + len(extra) - 1)
            nodes.append(b)
            k += 1
        out.append((line, nodes))
    return out, (np.vstack([positions, np.array(extra)]) if extra else positions)


def _ped_sources(ped):
    """Per pedestrian node, the set of source indices of its edges."""
    out = [set() for _ in range(len(ped.nodes))]
    for (a, b), s in zip(ped.edges.tolist(), ped.edge_sources.tolist()):
        out[a].add(s)
        out[b].add(s)
    return out


def _stops(vehicle, grid, ped, ok_sources):
    """(S, 3) stops: vertices inside the grid's box on a road where a car may stop (its source in ok_sources),
    matched to the nearest pedestrian node within STOP_M on an edge of the same source; confirmed when one such
    road (not a gate edge) at the vertex is confirmed."""
    if ped is None or not len(ped.nodes) or not len(vehicle.nodes):
        return np.zeros((0, 3), np.int64)
    xmin, ymin, xmax, ymax = networks._box(grid)
    eps = networks.JOIN_M
    roads = {}  # vertex -> {source id: confirmed}
    for e, (a, b) in enumerate(vehicle.edges.tolist()):
        flag = int(vehicle.edge_flags[e])
        source = int(vehicle.edge_sources[e])
        if flag & GATE_UNKNOWN or source < 0 or vehicle.source_ids[source] not in ok_sources:
            continue
        for v in (a, b):
            sid = vehicle.source_ids[source]
            roads.setdefault(v, {})[sid] = roads.get(v, {}).get(sid, False) or not flag & UNCERTAIN
    tree = cKDTree(ped.nodes)
    ped_sources = _ped_sources(ped)
    ped_index = {sid: i for i, sid in enumerate(ped.source_ids)}
    stops = []
    for v in sorted(roads):
        x, y = vehicle.nodes[v]
        if not (xmin - eps <= x <= xmax + eps and ymin - eps <= y <= ymax + eps):
            continue
        wanted = {ped_index[sid] for sid in roads[v] if sid in ped_index}
        best = None
        for n in tree.query_ball_point((x, y), STOP_M):
            if ped_sources[n] & wanted:
                gap = math.hypot(*(ped.nodes[n] - (x, y)))
                if best is None or (gap, n) < best:
                    best = (gap, n)
        if best is None:
            continue
        confirmed = any(roads[v][sid] for sid in roads[v] if sid in ped_index and ped_index[sid] in ped_sources[best[1]])
        stops.append((v, best[1], PARKING_CONFIRMED if confirmed else PARKING_UNCERTAIN))
    return np.array(stops, np.int64).reshape(-1, 3)


def attach(vehicle, ped):
    """(vehicle, ped): each documented parking vertex inserted into the pedestrian network (network.insert_point
    on an edge of a line at the vertex) and made a confirmed stop; vertices no pedestrian edge passes are left."""
    stops = {int(v): (int(n), int(p)) for v, n, p in vehicle.stops.tolist()}
    for v in vehicle.parking.tolist():
        sources = sorted({vehicle.source_ids[s] for s in vehicle.edge_sources[(vehicle.edges == v).any(axis=1)] if s >= 0})
        for sid in sources:
            try:
                ped, node = networks.insert_point(ped, vehicle.nodes[v], sid)
            except ValueError:
                continue
            stops[v] = (node, PARKING_CONFIRMED)
            break
    out = vehicle.with_parts(stops=np.array([(v, n, p) for v, (n, p) in sorted(stops.items())], np.int64).reshape(-1, 3))
    return out, ped


# --- Endpoints (endpoints.py) ---

def split(vehicle, e, foot):
    """(vehicle, vertex): a vertex at `foot` on edge e: an end of it within JOIN_M, else e and its reverse twin
    (same ends, same source, not a gate's) split there, the new vertex appended and the second halves appended
    as edges."""
    a, b = vehicle.edges[:, 0], vehicle.edges[:, 1]
    for end in (int(a[e]), int(b[e])):
        if math.hypot(*(vehicle.nodes[end] - foot)) <= networks.JOIN_M:
            return vehicle, end
    p, q = int(a[e]), int(b[e])
    w = len(vehicle.nodes)
    nodes = np.vstack([vehicle.nodes, np.asarray(foot, np.float64)[None]])
    edges, extra = vehicle.edges.copy(), []
    real = vehicle.edge_flags & GATE_UNKNOWN == 0
    twins = np.flatnonzero(((a == p) & (b == q) | (a == q) & (b == p)) & (vehicle.edge_sources == vehicle.edge_sources[e]) & real)
    for k in twins.tolist():
        u, v = int(edges[k, 0]), int(edges[k, 1])
        edges[k] = (u, w)
        extra.append((k, (w, v)))
    order = [k for k, _ in extra]
    edges = np.vstack([edges] + [np.array([pair]) for _, pair in extra])
    pick = lambda array: np.concatenate([array, array[order]])
    return vehicle.with_parts(nodes=nodes, edges=edges, length_m=None, edge_class=pick(vehicle.edge_class),
                              edge_surface=pick(vehicle.edge_surface), edge_flags=pick(vehicle.edge_flags),
                              edge_sources=pick(vehicle.edge_sources)), w


@dataclass
class Near:
    edge: int
    foot: np.ndarray  # the edge's nearest point
    distance_m: float
    source_id: str


def roads_near(vehicle, point, within, road_id=None):
    """The roads within `within` metres of `point`, nearest first (ties: the lower edge index), as Near: per edge
    that is not a gate's its nearest point, each pair of twin edges (same ends, same source) once; another stretch
    of the same road counts as another road. road_id: that line's edges only."""
    real = vehicle.edge_flags & GATE_UNKNOWN == 0
    if road_id is not None:
        real &= vehicle.edge_sources == (vehicle.source_ids.index(road_id) if road_id in vehicle.source_ids else -2)
    if not real.any():
        return []
    point = np.asarray(point, np.float64)
    a, b = vehicle.edges[:, 0], vehicle.edges[:, 1]
    t, gap = networks._foot(vehicle.nodes[a], vehicle.nodes[b], point)
    out, seen = [], set()
    for e in np.argsort(np.where(real, gap, np.inf), kind="stable").tolist():
        if not real[e] or gap[e] > within:
            break
        key = (min(int(a[e]), int(b[e])), max(int(a[e]), int(b[e])), int(vehicle.edge_sources[e]))
        if key in seen:
            continue
        seen.add(key)
        sid = vehicle.source_ids[vehicle.edge_sources[e]] if vehicle.edge_sources[e] >= 0 else ""
        out.append(Near(e, vehicle.nodes[a[e]] + t[e] * (vehicle.nodes[b[e]] - vehicle.nodes[a[e]]), float(gap[e]), sid))
    return out


def stop_at(vehicle, point, node, source_id):
    """(vehicle, vertex, stop) for pedestrian node `node` at `point` on line `source_id`: when a road of that line
    passes within JOIN_M it gets a vertex there (split), and a stop joining that vertex to the node when a car may
    stop on the road there (not highway or arterial, bridge, tunnel or a gate's), its parking confirmed when such a
    road there is confirmed. vertex and stop are None when no road (or no such road) passes there."""
    if vehicle is None or source_id is None or source_id not in vehicle.source_ids:
        return vehicle, None, None
    sid = vehicle.source_ids.index(source_id)
    found = roads_near(vehicle, point, networks.JOIN_M, source_id)
    if not found:
        return vehicle, None, None
    out, vertex = split(vehicle, found[0].edge, np.asarray(point, np.float64))
    rows = out.stops.tolist()
    existing = [k for k, (v, n, _) in enumerate(rows) if v == vertex and n == node]
    if existing:
        return out, vertex, existing[0]
    at = np.flatnonzero(((out.edges == vertex).any(axis=1)) & (out.edge_sources == sid)
                        & (out.edge_flags & (GATE_UNKNOWN | BRIDGE | TUNNEL | ASSUMED_BRIDGE) == 0)
                        & ~np.isin(out.edge_class, [ROAD_CLASSES.index(c) for c in NO_STOP_CLASSES]))
    if not len(at):
        return out, vertex, None
    confirmed = bool((out.edge_flags[at] & UNCERTAIN == 0).any())
    rows.append((vertex, node, PARKING_CONFIRMED if confirmed else PARKING_UNCERTAIN))
    return out.with_parts(stops=np.array(rows, np.int64).reshape(-1, 3)), vertex, len(rows) - 1


def info(vehicle):
    """Counts and lengths: vertices, edges, km of road (each two-way road once) in all, by class, by surface and
    uncertain, one-way and direction-assumed km, km on assumed bridges, gates of unknown state, stops by parking
    class."""
    real = vehicle.edge_flags & GATE_UNKNOWN == 0
    a, b = vehicle.edges[:, 0], vehicle.edges[:, 1]
    reverse = {(int(p), int(q), int(s)) for p, q, s in zip(a, b, vehicle.edge_sources)}
    two_way = np.array([(int(q), int(p), int(s)) in reverse for p, q, s in zip(a, b, vehicle.edge_sources)], bool)
    weight = np.where(two_way, .5, 1.) * vehicle.length_m * real / 1000
    return {"vertices": len(vehicle.nodes), "edges": len(vehicle.edges), "km": float(weight.sum()),
            "km_by_class": {name: float(weight[vehicle.edge_class == k].sum()) for k, name in enumerate(ROAD_CLASSES)},
            "km_by_surface": {name: float(weight[vehicle.edge_surface == k].sum())
                              for k, name in enumerate(ROAD_SURFACES)},
            "uncertain_km": float(weight[vehicle.edge_flags & UNCERTAIN != 0].sum()),
            "one_way_km": float(weight[~two_way & real].sum()),
            "direction_assumed_km": float(weight[vehicle.edge_flags & DIRECTION_ASSUMED != 0].sum()),
            "assumed_bridge_km": float(weight[vehicle.edge_flags & ASSUMED_BRIDGE != 0].sum()),
            "unknown_gates": int((~real).sum() // 2),
            "stops": len(vehicle.stops),
            "confirmed_stops": int((vehicle.stops[:, 2] == PARKING_CONFIRMED).sum()) if len(vehicle.stops) else 0,
            "parking": len(vehicle.parking)}
