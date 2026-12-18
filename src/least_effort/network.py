"""Pedestrian network for the least-effort engine: mapped roads and trails as a graph on a TerrainGrid.

Pure numpy/scipy; `least_effort.geodata` reads the sources (BC Digital Road Atlas, OpenStreetMap) and hands
`build` projected `Line`s.

- Junctions come only from shared vertices and endpoints, never from lines crossing in plan view: source
  vertices with the same id (OSM node), source vertices within JOIN_M of each other (bridge and tunnel
  interiors excepted), and a line's end within JOIN_M of another line's interior (not a bridge or tunnel),
  which puts a vertex there. Lines are clipped to the grid first; clip points join nothing.
- A vertex is put wherever a line crosses a cell boundary, so every edge lies in one closed cell (the cell
  of its midpoint).
- Heights: the DEM (bilinear between cell centres) at every node, smoothed along each run between
  junctions by a centred moving average of grade_smoothing_m, whose half-window shrinks to the distance to
  the run's ends, so run ends keep their raw height and a junction has one height. Bridge and tunnel
  lines are linear in distance between their ends (or nodes already given a height). A window holding a
  missing height gives NaN.
- Edges whose cell lies outside the search area (`outside`, cells outside a drawn polygon or British Columbia) are
  dropped; missing elevation out there leaves no gap in the heights inside (_fill_outside).
- Connectors: each non-bridge, non-tunnel edge entering a new cell (a line's first edge included) gives one
  connector between its first node and that cell; none closer than CONNECTOR_MIN_SHARE of a cell to the
  cell's centre.
- Mapped water (`water`, a water.Water) is judged by each edge's own geometry, after the heights: an edge over
  water that stops a walker keeps a BRIDGE flag (documented) or gets ASSUMED_BRIDGE (a drivable road), else it
  is dropped like an edge at a blocked node. `crossings` lists what was found.
"""
import math
from dataclasses import dataclass, replace

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from . import water as waters
from .contract import ASSUMED_BRIDGE, BARRIER, BRIDGE, SURFACES, TUNNEL, UNKNOWN, Network
from .validation import _bilinear

# Vertices of different lines this close (m) are one junction; a line end this close to another line joins it.
JOIN_M = .01
# Points closer than this along a line (m) are one vertex.
MERGE_M = 1e-6
# Connectors whose point lies closer to the cell centre than this share of a cell are dropped (no zero-length moves).
CONNECTOR_MIN_SHARE = .01
# Bucket size (m) of the segment index used to find line ends on other lines.
BUCKET_M = 25.

# --- Classification (the user's mapping, 2026-12-13) ---

DRA_KINDS = {"road", "bridge", "trail"}
DRA_DROPPED_CLASSES = {"driveway", "strata", "restricted", "water", "ferry", "runway", "ramp"}
DRA_ROAD_SURFACES = {"paved", "loose", "rough"}
DRA_ABANDONED_SURFACES = {"overgrown", "seasonal", "unknown"}
DENIED_ACCESS = {"restricted", "closed", "private"}
OSM_TECHNICAL = {"demanding_alpine_hiking", "difficult_alpine_hiking"}
OSM_ROUGH_SAC = {"mountain_hiking", "demanding_mountain_hiking", "alpine_hiking"}
OSM_POOR_VISIBILITY = {"intermediate", "bad", "horrible", "no"}
OSM_GOOD_TRACKS = {"grade1", "grade2"}


def classify_dra(kind, road_class, surface, access=""):
    """(surface class, bridge, tunnel) of a Digital Road Atlas line from its normalised FEATURE_TYPE, ROAD_CLASS
    and ROAD_SURFACE (lower case, "unknown" when empty) and ACCESS; None when walkers cannot use it."""
    if kind not in DRA_KINDS or road_class in DRA_DROPPED_CLASSES or str(access or "").lower() in DENIED_ACCESS:
        return None
    if surface not in DRA_ROAD_SURFACES | DRA_ABANDONED_SURFACES:  # boat, closed, ...
        return None
    if road_class == "trail":
        name = "maintained_trail"
    elif road_class == "skid":
        name = "rough_trail"
    else:
        name = "good_road" if surface in DRA_ROAD_SURFACES else "abandoned_road"
    return SURFACES.index(name), kind == "bridge", False


def classify_osm(tags):
    """(surface class, bridge, tunnel) of an OpenStreetMap way's tags; None when it is technical terrain.
    The caller selects the highway values and access (`aco_router.osm`)."""
    if tags.get("sac_scale") in OSM_TECHNICAL:
        return None
    if tags.get("highway") == "track":
        name = "good_road" if tags.get("tracktype") in OSM_GOOD_TRACKS else "abandoned_road"
    elif (tags.get("sac_scale") in OSM_ROUGH_SAC or tags.get("informal") == "yes"
          or tags.get("trail_visibility") in OSM_POOR_VISIBILITY):
        name = "rough_trail"
    else:
        name = "maintained_trail"
    return SURFACES.index(name), tags.get("bridge", "no") != "no", tags.get("tunnel", "no") != "no"


@dataclass
class Line:
    """A mapped line in the grid's CRS. node_ids: the source's vertex ids (OSM node ids), one per point, or None.
    drivable: a road a car may use, uncertain ones included (its water crossings are assumed to have a bridge)."""
    source_id: str
    points: np.ndarray
    surface: int
    bridge: bool = False
    tunnel: bool = False
    node_ids: list | None = None
    drivable: bool = False

    @property
    def special(self):
        return self.bridge or self.tunnel


# --- Geometry ---

def _box(grid):
    rows, cols = grid.shape
    return grid.origin_x, grid.origin_y - rows * grid.cell_m, grid.origin_x + cols * grid.cell_m, grid.origin_y


def _span(a, b, box):
    """Liang-Barsky: the parameter range [t0, t1] of segment a-b inside the box, or None."""
    xmin, ymin, xmax, ymax = box
    d = b - a
    t0, t1 = 0., 1.
    for p, q in ((-d[0], a[0] - xmin), (d[0], xmax - a[0]), (-d[1], a[1] - ymin), (d[1], ymax - a[1])):
        if p == 0:
            if q < 0:
                return None
        elif p < 0:
            t0 = max(t0, q / p)
        else:
            t1 = min(t1, q / p)
    if t0 > t1 or (t1 - t0) * math.hypot(*d) < MERGE_M:
        return None
    return t0, t1


def _clip(line, box):
    """Pieces of the line inside the box: lists of (point, source id or None, original)."""
    points = np.asarray(line.points, np.float64)[:, :2]
    ids = list(line.node_ids) if line.node_ids is not None else [None] * len(points)
    keep = [0] + [k for k in range(1, len(points)) if math.hypot(*(points[k] - points[k - 1])) >= MERGE_M]
    points, ids = points[keep], [ids[k] for k in keep]
    pieces, current = [], None
    for k in range(len(points) - 1):
        a, b = points[k], points[k + 1]
        span = _span(a, b, box)
        if span is None:
            if current:
                pieces.append(current)
            current = None
            continue
        t0, t1 = span
        if current is None:
            current = [(a, ids[k], True) if t0 == 0 else (a + t0 * (b - a), None, False)]
        current.append((b, ids[k + 1], True) if t1 == 1 else (a + t1 * (b - a), None, False))
        if t1 < 1:
            pieces.append(current)
            current = None
    if current:
        pieces.append(current)
    return [p for p in pieces if len(p) >= 2]


def _crossings(a, b, grid, within=False):
    """Points strictly between a and b where the segment crosses a cell boundary, in order; within: only
    boundaries of the grid's cells (the grid's outline included) at points on or inside the grid's box (a
    segment reaching beyond the grid)."""
    ts = []
    if within:
        span = _span(a, b, _box(grid))
        if span is None:
            return []
        rows, cols = grid.shape
    for axis, origin, sign in ((0, grid.origin_x, 1.), (1, grid.origin_y, -1.)):
        u0, u1 = sign * (a[axis] - origin) / grid.cell_m, sign * (b[axis] - origin) / grid.cell_m
        if u0 == u1:
            continue
        lo, hi = min(u0, u1), max(u0, u1)
        first, last = math.floor(lo) + 1, math.ceil(hi)
        if within:
            first, last = max(first, 0), min(last, (cols if axis == 0 else rows) + 1)
        for k in range(first, last):
            t = (k - u0) / (u1 - u0)
            if not within or span[0] - 1e-12 <= t <= span[1] + 1e-12:
                ts.append(t)
    length = math.hypot(*(b - a))
    out, last = [], 0.
    for t in sorted(ts):
        if (t - last) * length >= MERGE_M and (1 - t) * length >= MERGE_M:
            out.append(a + t * (b - a))
            last = t
    return out


def _cell(grid, x, y):
    rows, cols = grid.shape
    r, c = grid.cell(x, y)
    return min(max(r, 0), rows - 1), min(max(c, 0), cols - 1)


def edge_cell(network, grid, edge):
    """The cell (row, col) a network edge lies in: the cell of its midpoint."""
    a, b = network.edges[edge]
    return _cell(grid, *((network.nodes[a] + network.nodes[b]) / 2))


class _Joins:
    """Union-find over vertex ids."""

    def __init__(self):
        self.parent = []

    def add(self):
        self.parent.append(len(self.parent))
        return len(self.parent) - 1

    def root(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def join(self, i, j):
        i, j = self.root(i), self.root(j)
        if i != j:
            self.parent[max(i, j)] = min(i, j)


def _smooth(d, z, window):
    """Centred moving average of the piecewise-linear profile z(d) at each d; half-window min(window/2,
    distance to either end); NaN where the window touches a missing height."""
    if window <= 0 or len(d) < 3:
        return z.copy()
    zf = np.nan_to_num(z)
    dd = np.diff(d)
    missing = np.isnan(z[:-1]) | np.isnan(z[1:])
    area = np.r_[0., np.cumsum((zf[:-1] + zf[1:]) / 2 * dd)]
    gaps = np.r_[0., np.cumsum(missing * dd)]

    def at(x):
        i = np.clip(np.searchsorted(d, x, side="right") - 1, 0, len(d) - 2)
        f = x - d[i]
        zx = zf[i] + (zf[i + 1] - zf[i]) * f / dd[i]
        return area[i] + f * (zf[i] + zx) / 2, gaps[i] + missing[i] * f

    h = np.minimum(np.minimum(window / 2, d - d[0]), d[-1] - d)
    (a_hi, g_hi), (a_lo, g_lo) = at(d + h), at(d - h)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(h > 0, (a_hi - a_lo) / (2 * h), z)
    out[(h > 0) & (g_hi - g_lo > 0)] = np.nan
    return out


def topology(lines, grid, box=None, blocked_nodes=()):
    """The node graph of `lines` (anything with Line's source_id, points, node_ids and special) clipped to `box`
    (default: the grid's), with a vertex wherever a line crosses a boundary of the grid's cells (inside the
    grid only when the box is wider) and junctions as the module docstring says. Returns (positions (N, 2),
    blocked (N,) bool: a node holding a source vertex id in blocked_nodes, sequences [(line, [node, ...])]: each
    clipped piece's nodes in order)."""
    within = box is not None
    box = _box(grid) if box is None else tuple(box)
    joins = _Joins()
    xy, original, ids = [], [], []
    pieces = []  # (line, [vertex id, ...])
    for line in lines:
        for piece in _clip(line, box):
            vertices = []
            for point, source_id, is_original in piece:
                vertices.append(joins.add())
                xy.append(point)
                original.append(is_original)
                ids.append(source_id)
            pieces.append((line, vertices))

    # Line ends on other lines' interiors: a vertex there, joined to the end.
    buckets = {}
    for p, (line, vertices) in enumerate(pieces):
        if line.special:
            continue
        for k in range(len(vertices) - 1):
            a, b = xy[vertices[k]], xy[vertices[k + 1]]
            x0, x1 = sorted((a[0], b[0]))
            y0, y1 = sorted((a[1], b[1]))
            for bx in range(math.floor((x0 - JOIN_M) / BUCKET_M), math.floor((x1 + JOIN_M) / BUCKET_M) + 1):
                for by in range(math.floor((y0 - JOIN_M) / BUCKET_M), math.floor((y1 + JOIN_M) / BUCKET_M) + 1):
                    buckets.setdefault((bx, by), []).append((p, k))
    inserts = {}  # piece -> [(segment, t, vertex)]
    for q, (_, vertices) in enumerate(pieces):
        for end in (vertices[0], vertices[-1]):
            if not original[end]:
                continue
            point = xy[end]
            for p, k in buckets.get((math.floor(point[0] / BUCKET_M), math.floor(point[1] / BUCKET_M)), ()):
                if p == q:
                    continue
                a, b = xy[pieces[p][1][k]], xy[pieces[p][1][k + 1]]
                d = b - a
                length = math.hypot(*d)
                t = float(np.dot(point - a, d)) / (length * length)
                if not (JOIN_M < t * length < length - JOIN_M):
                    continue
                foot = a + t * d
                if math.hypot(*(point - foot)) <= JOIN_M:
                    vertex = joins.add()
                    xy.append(foot)
                    original.append(False)
                    ids.append(None)
                    joins.join(vertex, end)
                    inserts.setdefault(p, []).append((k, t, vertex))
    for p, added in inserts.items():
        line, vertices = pieces[p]
        at = {}
        for k, t, vertex in sorted(added):
            at.setdefault(k, []).append(vertex)
        pieces[p] = (line, [v for k, vertex in enumerate(vertices) for v in [vertex] + at.get(k, [])])

    # Shared source ids and coincident source vertices (not bridge or tunnel interiors).
    first = {}
    for v, source_id in enumerate(ids):
        if source_id is not None:
            joins.join(v, first.setdefault(source_id, v))
    eligible = [v for line, vertices in pieces for i, v in enumerate(vertices)
                if original[v] and not (line.special and 0 < i < len(vertices) - 1)]
    if eligible:
        points = np.array([xy[v] for v in eligible])
        representative = {}
        for i, near in enumerate(cKDTree(points).query_ball_point(points, JOIN_M)):
            if i in representative:
                continue
            for j in near:
                if representative.setdefault(j, i) == i:
                    joins.join(eligible[j], eligible[i])

    # Nodes: one per joined group, placed at its first inserted point (on a line), else its first vertex.
    node_of, positions, blocked = {}, [], []
    blocked_ids = set(blocked_nodes)
    for v in range(len(xy)):
        group = joins.root(v)
        if group not in node_of:
            node_of[group] = len(positions)
            positions.append(None)
            blocked.append(False)
        n = node_of[group]
        if positions[n] is None or (not original[v] and positions[n][1]):
            positions[n] = (xy[v], original[v])
        blocked[n] = blocked[n] or (ids[v] is not None and ids[v] in blocked_ids)
    positions = [p for p, _ in positions]

    # Cell-boundary vertices; each piece becomes a node sequence.
    sequences = []
    for line, vertices in pieces:
        sequence = []
        for v in vertices:
            n = node_of[joins.root(v)]
            if sequence and sequence[-1] == n:
                continue
            if sequence:
                for point in _crossings(positions[sequence[-1]], positions[n], grid, within):
                    positions.append(point)
                    blocked.append(False)
                    sequence.append(len(positions) - 1)
            sequence.append(n)
        if len(sequence) >= 2:
            sequences.append((line, sequence))
    return np.array(positions, np.float64).reshape(-1, 2), np.array(blocked, bool), sequences


def _fill_outside(grid, outside):
    """grid with each cell outside the search area that lacks elevation given its nearest inside cell's: a line cut
    at the area's edge takes its last heights there from inside, so missing data outside leave no gap inside."""
    gaps = None if outside is None else outside & ~np.isfinite(grid.elevation)
    if gaps is None or not gaps.any() or outside.all():
        return grid
    r, c = distance_transform_edt(outside, return_distances=False, return_indices=True)
    elevation = grid.elevation.copy()
    elevation[gaps] = grid.elevation[r[gaps], c[gaps]]
    return replace(grid, elevation=elevation)


def _judged(candidates, positions, grid, water, crossings):
    """build's candidate edges with their verdict (water.judge) appended, the blocked ones None. Fills crossings:
    `classes` (edges and metres per water.CLASSES name) and, per run of consecutive edges of one line, the
    `blocked` ones and those on `assumed_bridges`: the line, the water (kind, name, magnitude), the midpoint of
    the run's middle edge and the run's length."""
    found = [k for k, candidate in enumerate(candidates) if candidate is not None]
    edges = [candidates[k] for k in found]
    a, b = (positions[[edge[i] for edge in edges]] if edges else np.zeros((0, 2)) for i in (1, 2))
    classes, over = water.judge(a, b, [grid.mask[cell] == BARRIER for *_, cell in edges],
                                [line.special for line, *_ in edges], [line.drivable for line, *_ in edges])
    unknown = np.array([grid.mask[cell] == UNKNOWN for *_, cell in edges], bool)
    classes[(classes == waters.DRY) & unknown] = waters.NOT_KNOWN
    length = np.hypot(*(b - a).T)
    crossings["classes"] = {name: {"edges": int((classes == k).sum()), "m": float(length[classes == k].sum())}
                            for k, name in enumerate(waters.CLASSES)}
    for key, wanted in (("blocked", waters.BLOCKED), ("assumed_bridges", waters.ASSUMED)):
        runs = []
        for i in np.flatnonzero(classes == wanted).tolist():
            if runs and runs[-1][-1] == i - 1 and found[i - 1] == found[i] - 1:
                runs[-1].append(i)
            else:
                runs.append([i])
        crossings[key] = []
        for run in runs:
            # The run's water: a named one before an unnamed one, then the largest magnitude.
            item = max((water.items[over[i]] for i in run), key=lambda w: (w["name"] is not None, w["magnitude"] or 0))
            middle = run[len(run) // 2]
            crossings[key].append({"line": edges[middle][0].source_id} | item
                                  | {"point": ((a[middle] + b[middle]) / 2).tolist(), "length_m": float(length[run].sum())})
    out = [None] * len(candidates)
    for k, edge, verdict in zip(found, edges, classes.tolist()):
        out[k] = None if verdict == waters.BLOCKED else (*edge, verdict)
    return out


def _shore_cuts(candidates, positions, z, water):
    """(candidates, positions, z) with each candidate edge cut where it crosses the outline of water that stops a
    walker (water.Water.cuts; or of an exclusion, exclusions.Exclusions.cuts), the new nodes appended with heights
    linear along the edge (the profile is unchanged), so that a bridge flag covers only the part over the water and
    the dry approach stays ordinary line (A1's leftover, settled in A2); the part inside an exclusion is dropped
    after (A3)."""
    found = [k for k, candidate in enumerate(candidates) if candidate is not None]
    if not found:
        return candidates, positions, z
    a = positions[[candidates[k][1] for k in found]]
    b = positions[[candidates[k][2] for k in found]]
    cuts = dict(zip(found, water.cuts(a, b, MERGE_M)))
    out, extra, heights = [], [], []
    for k, candidate in enumerate(candidates):
        ts = cuts.get(k)
        if candidate is None or ts is None or not len(ts):
            out.append(candidate)
            continue
        line, p, q, cell = candidate
        previous = p
        for t in ts.tolist():
            node = len(positions) + len(extra)
            extra.append(positions[p] + t * (positions[q] - positions[p]))
            heights.append(z[p] + t * (z[q] - z[p]))
            out.append((line, previous, node, cell))
            previous = node
        out.append((line, previous, q, cell))
    if not extra:
        return candidates, positions, z
    return out, np.vstack([positions, np.array(extra)]), np.concatenate([z, heights])


def build(lines, grid, grade_smoothing_m, blocked_nodes=(), outside=None, water=None, crossings=None,
          exclusions=None):
    """The pedestrian Network of `lines` (Line) on `grid`; blocked_nodes: source vertex ids walkers cannot pass;
    outside: a boolean array of the grid's shape, True for cells outside the search area (their edges are dropped);
    water: the water.Water that judges the edges (None: no edge is judged); crossings: a dict filled with what it
    found (_judged); exclusions: exclusions.Exclusions: lines are cut at their outlines and the parts inside dropped
    (A3)."""
    positions, blocked, sequences = topology(lines, grid, blocked_nodes=blocked_nodes)

    # Heights.
    ground = _fill_outside(grid, outside)
    raw = np.array([_bilinear(ground, x, y)[0] for x, y in positions]) if len(positions) else np.zeros(0)
    uses = np.zeros(len(positions), int)
    for _, sequence in sequences:
        np.add.at(uses, sequence, 1)
        uses[sequence[0]] += 1  # ends bound runs
        uses[sequence[-1]] += 1
    z = np.full(len(positions), np.nan)
    known = np.zeros(len(positions), bool)
    ordered = [s for s in sequences if s[0].special] + [s for s in sequences if not s[0].special]
    for line, sequence in ordered:
        seq = np.array(sequence)
        d = np.r_[0., np.cumsum(np.hypot(*np.diff(positions[seq], axis=0).T))]
        if line.special:
            anchors = [i for i in range(len(seq)) if i in (0, len(seq) - 1) or known[seq[i]]]
            values = np.array([z[seq[i]] if known[seq[i]] else raw[seq[i]] for i in anchors])
            heights = np.interp(d, d[anchors], np.nan_to_num(values))
            for (a, va), (b, vb) in zip(zip(anchors, values), zip(anchors[1:], values[1:])):
                if np.isnan(va) or np.isnan(vb):
                    heights[a:b + 1] = np.nan
            heights[anchors] = values
            fresh = ~known[seq]
            z[seq[fresh]] = heights[fresh]
            known[seq] = True
            continue
        bounds = [i for i in range(len(seq)) if uses[seq[i]] > 1]
        for a, b in zip(bounds, bounds[1:]):
            run = seq[a:b + 1]
            heights = _smooth(d[a:b + 1] - d[a], raw[run], grade_smoothing_m)
            for i in (0, len(run) - 1):
                heights[i] = z[run[i]] if known[run[i]] else raw[run[i]]
            fresh = ~known[run]
            z[run[fresh]] = heights[fresh]
            known[run] = True

    # Edges and connectors.
    source_ids, source_index = [], {}
    edges, surface, flags, sources, connectors = [], [], [], [], []
    candidates = []  # (line, a, b, cell) of every edge walkers may use, None where a line starts or is interrupted
    for line, sequence in sequences:
        if source_index.setdefault(line.source_id, len(source_ids)) == len(source_ids):
            source_ids.append(line.source_id)
        candidates.append(None)
        for a, b in zip(sequence, sequence[1:]):
            cell = _cell(grid, *((positions[a] + positions[b]) / 2))
            dropped = (blocked[a] or blocked[b] or math.hypot(*(positions[b] - positions[a])) < MERGE_M
                       or (outside is not None and outside[cell]))
            candidates.append(None if dropped else (line, a, b, cell))
    first_cut = len(positions)
    if water is not None:
        candidates, positions, z = _shore_cuts(candidates, positions, z, water)
    excluded_cut = len(positions)
    if exclusions:
        candidates, positions, z = _shore_cuts(candidates, positions, z, exclusions)
        found = [k for k, candidate in enumerate(candidates) if candidate is not None]
        mids = [(positions[candidates[k][1]] + positions[candidates[k][2]]) / 2 for k in found]
        for k, inside in zip(found, exclusions.inside(mids).tolist()):
            if inside:
                candidates[k] = None
    if water is not None:
        candidates = _judged(candidates, positions, grid, water, {} if crossings is None else crossings)
    previous = None
    for candidate in candidates:
        if candidate is None:
            previous = None
            continue
        line, a, b, cell, *verdict = candidate
        flag = (BRIDGE if line.bridge else 0) | (TUNNEL if line.tunnel else 0)
        if verdict == [waters.DOCUMENTED] and not flag:
            flag = BRIDGE
        elif verdict == [waters.ASSUMED]:
            flag = ASSUMED_BRIDGE
        edges.append((a, b))
        surface.append(line.surface)
        flags.append(flag)
        sources.append(source_index[line.source_id])
        if flag:
            previous = None
            continue
        # No connector where a line was cut at a shore; where it leaves an exclusion it gets one.
        if cell != previous and (a < first_cut or a >= excluded_cut):
            centre = np.array(grid.centre(*cell))
            if math.hypot(*(positions[a] - centre)) >= CONNECTOR_MIN_SHARE * grid.cell_m:
                connectors.append((a, *cell))
        previous = cell

    # Keep the nodes edges use.
    edges = np.array(edges, np.int64).reshape(-1, 2)
    used = np.unique(edges)
    index = np.full(len(positions), -1, np.int64)
    index[used] = np.arange(len(used))
    connectors = sorted(set(connectors))
    connectors = np.array([(index[n], r, c) for n, r, c in connectors], np.int64).reshape(-1, 3)
    return Network(positions[used], index[edges], source_ids, np.array(sources, np.int64), z[used],
                   np.array(surface, np.int64), np.array(flags, np.int64), connectors)


def info(network):
    """Counts and lengths of a network: nodes, edges, connectors, km (horizontal) in all and by surface class,
    bridges (documented crossings included) and tunnels, edges_without_elevation."""
    a, b = network.edges.T
    horizontal = np.hypot(*(network.nodes[b] - network.nodes[a]).T) if len(a) else np.zeros(0)
    return {"nodes": len(network.nodes), "edges": len(network.edges), "connectors": len(network.connectors),
            "km": float(horizontal.sum() / 1000),
            "km_by_surface": {name: float(horizontal[network.edge_surface == k].sum() / 1000)
                              for k, name in enumerate(SURFACES)},
            "bridge_edges": int((network.edge_flags & BRIDGE != 0).sum()),
            "bridge_km": float(horizontal[network.edge_flags & BRIDGE != 0].sum() / 1000),
            "tunnel_edges": int((network.edge_flags & TUNNEL != 0).sum()),
            "tunnel_km": float(horizontal[network.edge_flags & TUNNEL != 0].sum() / 1000),
            "edges_without_elevation": int((np.isnan(network.node_z[a]) | np.isnan(network.node_z[b])).sum())}


def _foot(points_a, points_b, point):
    """Per segment a-b: the parameter t in [0, 1] of the nearest point to `point` and its distance."""
    d = points_b - points_a
    squares = (d * d).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        t = np.where(squares > 0, ((point - points_a) * d).sum(axis=1) / squares, 0.)
    t = np.clip(t, 0., 1.)
    return t, np.hypot(*(points_a + t[:, None] * d - point).T)


def insert_point(network, point, source_id=None):
    """(network, node): `point` made a node of the network: an existing node within JOIN_M of it on an edge
    passing within JOIN_M (of source_id's line when given), else a new node appended where it splits the
    nearest such edge in two (the second half appended), its height linear along the edge (NaN when an end
    lacks one). The split edge's halves keep its surface, flags and source and stay in its cell; no connector
    is added. Raises ValueError when no edge passes within JOIN_M."""
    point = np.asarray(point, np.float64)
    a, b = network.edges[:, 0], network.edges[:, 1]
    t, gap = _foot(network.nodes[a], network.nodes[b], point)
    if source_id is not None:
        wanted = network.source_ids.index(source_id) if source_id in network.source_ids else -2
        gap = np.where(network.edge_sources == wanted, gap, np.inf)
    if not len(gap) or gap.min() > JOIN_M:
        raise ValueError(f"no edge passes within {JOIN_M} m of {tuple(point)}")
    e = int(np.argmin(gap))
    for end in (int(a[e]), int(b[e])):
        if math.hypot(*(network.nodes[end] - point)) <= JOIN_M:
            return network, end
    p, q = int(a[e]), int(b[e])
    share = float(t[e])
    z = network.node_z[p] + share * (network.node_z[q] - network.node_z[p])
    node = len(network.nodes)
    edges = network.edges.copy()
    edges[e] = (p, node)
    out = Network(np.vstack([network.nodes, point[None]]), np.vstack([edges, [(node, q)]]), list(network.source_ids),
                  np.append(network.edge_sources, network.edge_sources[e]), np.append(network.node_z, z),
                  np.append(network.edge_surface, network.edge_surface[e]),
                  np.append(network.edge_flags, network.edge_flags[e]), network.connectors.copy())
    return out, node
