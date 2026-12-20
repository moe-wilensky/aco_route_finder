"""Independent replay of a walking path on a TerrainGrid (and a pedestrian Network): feasibility and effort
recomputed in Python.

Shares no code with `least_effort_native` or with `aco_router.terrain`/`kernels`; effort comes from
`least_effort.effort`.

A path moves between the centres of 8-neighbouring cells, with off-network surface everywhere
(Phase 1). A step is infeasible when either end is a BARRIER or has no elevation, when a
diagonal passes a BARRIER corner (either orthogonal neighbour it touches), or when its grade breaks
a limit. UNKNOWN cells (no obstacle data) are crossed and counted, never taken as confirmed open.

Cross slope of a step: the height difference across the step at its midpoint divided by the
distance between the cells measured on either side. For an orthogonal step each side is the mean
of the two cells beside its ends, one cell away. For a diagonal step the sides are the two cells
at the corner it passes, each half a diagonal away. A side is missing when any of its cells is
outside the grid or has no elevation; the step's own midpoint height (the mean of its ends) then
stands in for it at half the distance. With both sides missing the cross slope is 0.

Lengths are along the ground (3D); grades are rise / horizontal run.

replay_walk adds the network (see its docstring). It reads the network's nodes, heights and edges but
not its connector list: a movement between a node and a cell is judged from the geometry alone.

replay_straight, replay_prefix and replay_access check the straight walks that join the requested endpoints to
their cells, mapped lines, each other and the car (completion plan A2), and replay_walk the approach edges that
carry the destination's: off-network walking split where the line crosses cell boundaries, each piece in or along
cells that are inside the grid, not barriers, not left out and with elevation, no grid corner passed beside a
barrier, grades within the limits; heights the DEM's between cell centres, a point on a mapped line the line's.
They share no code with `least_effort.endpoints`.

replay_water checks the walked and driven line against the raw water layers. It states the rules of `least_effort.water`
again on points sampled along the line and shares no code with it.
"""
import math
from dataclasses import dataclass, field, replace

from . import effort
from .contract import (APPROACH, ASSUMED_BRIDGE, BARRIER, BRIDGE, DIRECTION_ASSUMED, INACTIVE, PARKING_CONFIRMED,
                       POLICIES, SURFACES, TUNNEL, UNCERTAIN, UNKNOWN)

NEIGHBOURS = {(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)} - {(0, 0)}


@dataclass
class Replay:
    """One walking leg. The components sum to effort_min, in this order: level walking (L / pace),
    then the grade's share, then the surface's, then the cross slope's. On an infeasible path
    effort_min is infinite and the other totals (unknown_cells too) cover the steps before the failing one.
    In replay_walk's legs, `cells` holds the leg's states, `on` is "terrain" or "network" and a network leg
    has its `sources`, `surfaces` (metres along the ground by surface class) and `edges`; unknown_cells counts the
    UNKNOWN cells its states and its edges off mapped bridges and tunnels lie in, each once."""
    feasible: bool
    cells: list
    effort_min: float = 0.
    level_min: float = 0.
    grade_min: float = 0.
    surface_min: float = 0.
    cross_slope_min: float = 0.
    length_m: float = 0.
    horizontal_m: float = 0.
    ascent_m: float = 0.
    descent_m: float = 0.
    max_uphill_grade: float = 0.
    max_downhill_grade: float = 0.
    max_cross_slope: float = 0.
    unknown_cells: int = 0
    reason: str | None = None
    failed_step: int | None = None  # index of the step from cells[k] to cells[k + 1]
    steps: list = field(default_factory=list)
    on: str = "terrain"
    sources: list = field(default_factory=list)
    surfaces: dict = field(default_factory=dict)
    edges: list = field(default_factory=list)


def _inside(grid, cell):
    rows, cols = grid.shape
    return 0 <= cell[0] < rows and 0 <= cell[1] < cols


def _height(grid, cell):
    """The cell's elevation, or None outside the grid or where it is missing."""
    if not _inside(grid, cell):
        return None
    z = float(grid.elevation[cell])
    return None if math.isnan(z) else z


def _side(grid, cells):
    heights = [_height(grid, c) for c in cells]
    return None if None in heights else sum(heights) / len(heights)


def cross_slope(grid, a, b):
    """Signed cross slope (fraction) of the step a -> b; see the module docstring."""
    dr, dc = b[0] - a[0], b[1] - a[1]
    if dr and dc:
        left, right = _side(grid, [(a[0] + dr, a[1])]), _side(grid, [(a[0], a[1] + dc)])
        offset = grid.cell_m / math.sqrt(2)
    else:
        pr, pc = dc, dr  # perpendicular to the step
        left = _side(grid, [(a[0] + pr, a[1] + pc), (b[0] + pr, b[1] + pc)])
        right = _side(grid, [(a[0] - pr, a[1] - pc), (b[0] - pr, b[1] - pc)])
        offset = grid.cell_m
    middle = (float(grid.elevation[a]) + float(grid.elevation[b])) / 2
    if left is not None and right is not None:
        return (left - right) / (2 * offset)
    if left is not None:
        return (left - middle) / offset
    if right is not None:
        return (middle - right) / offset
    return 0.


def _blocked(grid, cell):
    if grid.movement[cell] == BARRIER:
        return "barrier"
    if grid.movement[cell] == INACTIVE:
        return "left out of the reduced grid"
    if _height(grid, cell) is None:
        return "no elevation"
    return None


def replay(grid, cells, params):
    """Replay a path of (row, col) cells, each an 8-neighbour of the one before."""
    cells = [(int(r), int(c)) for r, c in cells]
    if not cells:
        raise ValueError("a path needs at least one cell")
    for k, cell in enumerate(cells):
        if not _inside(grid, cell):
            raise ValueError(f"cell {cell} (path index {k}) lies outside the grid")
        if k and (cell[0] - cells[k - 1][0], cell[1] - cells[k - 1][1]) not in neighbours(grid):
            raise ValueError(f"cells {cells[k - 1]} and {cell} (path index {k}) are not {grid.directions}-neighbours")
    out = Replay(feasible=True, cells=cells)

    def fail(step, reason):
        out.feasible, out.reason, out.failed_step, out.effort_min = False, reason, step, math.inf
        return out

    if blocked := _blocked(grid, cells[0]):
        return fail(None, f"start cell {cells[0]}: {blocked}")
    out.unknown_cells = int(grid.mask[cells[0]] == UNKNOWN)
    for k, (a, b) in enumerate(zip(cells, cells[1:])):
        step = _cell_step(grid, a, b, params)
        if isinstance(step, str):
            return fail(k, step)
        _add(out, step)
        out.unknown_cells += int(grid.mask[b] == UNKNOWN)
    return out


EXTENDED = NEIGHBOURS | {(r, c) for r in range(-2, 3) for c in range(-2, 3) if r*r+c*c == 5}


def neighbours(grid):
    return EXTENDED if grid.directions == 16 else NEIGHBOURS


def _long_step(grid, a, b, params):
    import numpy as np
    from .contract import TerrainGrid

    inner = grid.interior(a, b)
    for cell in inner:
        if reason := _blocked(grid, cell):
            return f"cell {cell}: {reason}"
    # Orient a local patch along the major axis, then sample its bilinear surface.
    rows, cols = [range(i, j + (1 if j > i else -1), 1 if j > i else -1) for i, j in zip(a, b)]
    z = grid.elevation[np.ix_(rows, cols)].astype(float)
    if len(rows) == 3:
        z = z.T
    for r, c in ((1, 0), (0, 2)):
        if math.isnan(z[r, c]):
            z[r, c] = z[1-r, c] + z[r, 1] - z[1-r, 1]
    patch = TerrainGrid(z, np.zeros_like(z), 1, -.5, .5, grid.crs)
    patch.elevation = z  # retain double precision when filling the two side samples
    run = math.sqrt(5) * grid.cell_m / 4
    parts = []
    last = z[0, 0]
    for i in range(1, 5):
        end = _bilinear(patch, i/2, -i/4)[0]
        _, gx, gy = _bilinear(patch, (i-.5)/2, -(i-.5)/4)
        cross = (-2*gy-gx) / (4*run)
        if not effort.grade_feasible((end-last)/run, params):
            return f"step {a} -> {b}: grade breaks the limit"
        parts.append(_movement(a, b, run, end-last, cross, params.off_network_factor, params))
        last = end
    return {"parts": parts, "unknown": {c for c in inner if grid.mask[c] == UNKNOWN}}


def _cell_step(grid, a, b, params):
    """The step between neighbouring cells a -> b as a movement record (see _movement), or why it is infeasible."""
    if blocked := _blocked(grid, b):
        return f"cell {b}: {blocked}"
    if grid.step_closed(a, b):
        return f"step {a} -> {b}: no path on the fine terrain within the grade limits"
    if grid.directions == 16 and grid.interior(a, b):
        return _long_step(grid, a, b, params)
    diagonal = a[0] != b[0] and a[1] != b[1]
    if diagonal and BARRIER in (grid.movement[a[0], b[1]], grid.movement[b[0], a[1]]):
        return f"diagonal {a} -> {b} passes a barrier corner"
    horizontal = grid.cell_m * (math.sqrt(2) if diagonal else 1.)
    rise = float(grid.elevation[b]) - float(grid.elevation[a])
    grade = rise / horizontal
    if not effort.grade_feasible(grade, params):
        return f"step {a} -> {b}: grade {grade:.1%} breaks the limit"
    return _movement(a, b, horizontal, rise, cross_slope(grid, a, b), params.off_network_factor, params)


def _movement(a, b, horizontal, rise, cross, surface, params):
    """A feasible straight movement a -> b: its effort and the components Replay sums."""
    step = effort.step_effort(horizontal, rise, cross, surface, params)
    level = math.hypot(horizontal, rise) / params.reference_pace_m_per_min
    graded = level * effort.grade_factor(rise / horizontal)
    surfaced = graded * surface
    return {"from": a, "to": b, "effort_min": step, "grade": rise / horizontal, "cross_slope": cross,
            "horizontal_m": horizontal, "rise_m": rise, "level_min": level, "grade_min": graded - level,
            "surface_min": surfaced - graded, "cross_slope_min": step - surfaced}


def _add(out, step):
    if "parts" in step:
        out.unknown_cells += len(step["unknown"])
        for part in step["parts"]:
            _add(out, part)
        return
    out.steps.append({k: step[k] for k in ("from", "to", "effort_min", "grade", "cross_slope")})
    horizontal, rise, grade = step["horizontal_m"], step["rise_m"], step["grade"]
    out.effort_min += step["effort_min"]
    out.level_min += step["level_min"]
    out.grade_min += step["grade_min"]
    out.surface_min += step["surface_min"]
    out.cross_slope_min += step["cross_slope_min"]
    out.length_m += math.hypot(horizontal, rise)
    out.horizontal_m += horizontal
    out.ascent_m += max(rise, 0.)
    out.descent_m += max(-rise, 0.)
    out.max_uphill_grade = max(out.max_uphill_grade, grade)
    out.max_downhill_grade = max(out.max_downhill_grade, -grade)
    out.max_cross_slope = max(out.max_cross_slope, abs(step["cross_slope"]))


# --- Walks over cells and a pedestrian network ---

CLOSED_CELL_M = 1e-6  # a point this far outside a cell's boundary still lies in the closed cell


@dataclass
class WalkReplay:
    """A path of cells and network nodes replayed: effort_min and length_m over every movement, legs (Replay,
    one per run of movements on the terrain or the network, as engine.walk splits them). On an infeasible
    path effort_min is infinite, legs is empty and failed_step indexes the movement from states[k] to
    states[k + 1]. edges: every network edge walked, in order (a terrain leg's approach edges included)."""
    feasible: bool
    states: list
    effort_min: float = 0.
    length_m: float = 0.
    unknown_cells: int = 0
    legs: list = field(default_factory=list)
    edges: list = field(default_factory=list)
    reason: str | None = None
    failed_step: int | None = None


def _state(state):
    """A cell as a (row, col) tuple, a network node as an int."""
    if isinstance(state, (tuple, list)):
        return int(state[0]), int(state[1])
    return int(state)


def _in_cell(grid, x, y, cell):
    """Whether (x, y) lies in the closed cell, give or take CLOSED_CELL_M."""
    left, top = grid.origin_x + cell[1] * grid.cell_m, grid.origin_y - cell[0] * grid.cell_m
    return (left - CLOSED_CELL_M <= x <= left + grid.cell_m + CLOSED_CELL_M
            and top - grid.cell_m - CLOSED_CELL_M <= y <= top + CLOSED_CELL_M)


def _node_z(network, v):
    z = float(network.node_z[v])
    return None if math.isnan(z) else z


def _edge_move(grid, network, u, v, params, approach_grid=None):
    """The cheapest feasible edge u -> v (lowest index on ties) as a movement record with its `edge`, or why
    none is. approach_grid: the grid approach edges are judged on (default `grid`)."""
    import numpy as np
    ends = network.edges
    candidates = np.flatnonzero(((ends[:, 0] == u) & (ends[:, 1] == v)) | ((ends[:, 0] == v) & (ends[:, 1] == u)))
    if not len(candidates):
        return f"no edge joins nodes {u} and {v}"
    best, why = None, None
    for e in candidates.tolist():
        if network.edge_flags[e] & APPROACH:
            move = _approach_move(grid if approach_grid is None else approach_grid, network, e, u, v, params)
            if isinstance(move, str):
                why = why or move
            elif best is None or move["effort_min"] < best["effort_min"]:
                best = move
            continue
        za, zb = _node_z(network, u), _node_z(network, v)
        horizontal = math.hypot(*(network.nodes[v] - network.nodes[u]))
        if za is None or zb is None:
            why = why or f"edge {e}: a node lacks elevation"
            continue
        if not horizontal > 0:
            why = why or f"edge {e} has no horizontal length"
            continue
        rise = zb - za
        if not effort.grade_feasible(rise / horizontal, params):
            why = why or f"edge {e} ({u} -> {v}): grade {rise / horizontal:.1%} breaks the limit"
            continue
        factor = float(params.surface_factors[network.edge_surface[e]])
        move = _movement(u, v, horizontal, rise, 0., factor, params) | {"edge": e}
        if best is None or move["effort_min"] < best["effort_min"]:
            best = move
    return best if best is not None else why


def _connector_move(grid, network, cell, v, to_cell, params):
    """The movement between node v and the centre of `cell` (towards the cell when to_cell) as a movement
    record, or why it is infeasible: the node must lie in the closed cell and carry an edge without a bridge
    or tunnel flag lying in that cell, the cell must be standable and the grade within the limits."""
    import numpy as np
    if not _inside(grid, cell):
        return f"cell {cell} lies outside the grid"
    x, y = (float(c) for c in network.nodes[v])
    if not _in_cell(grid, x, y, cell):
        return f"node {v} does not lie in cell {cell}"
    at = (network.edges == v).any(axis=1)
    touching = np.flatnonzero(at & (network.edge_flags == 0)).tolist()
    endpoint = not at.any() or bool((at & (network.edge_flags & APPROACH != 0)).any())  # an endpoint's node
    if not endpoint and not any(all(_in_cell(grid, *network.nodes[n], cell) for n in network.edges[e]) for e in touching):
        return f"node {v} has no edge without a bridge or tunnel flag in cell {cell}"
    if blocked := _blocked(grid, cell):
        return f"cell {cell}: {blocked}"
    z = _node_z(network, v)
    if z is None:
        return f"node {v} lacks elevation"
    cx, cy = grid.centre(*cell)
    horizontal = math.hypot(x - cx, y - cy)
    if not horizontal > 0:
        return f"node {v} sits on the centre of cell {cell}"
    rise = float(grid.elevation[cell]) - z
    rise = rise if to_cell else -rise
    a, b = (v, cell) if to_cell else (cell, v)
    if not effort.grade_feasible(rise / horizontal, params):
        return f"connector {a} -> {b}: grade {rise / horizontal:.1%} breaks the limit"
    return _movement(a, b, horizontal, rise, 0., params.off_network_factor, params)


LINE_M = .01  # a point this close to a mapped line lies on it
STILL_RISE_M = 1e-6  # a straight walk without horizontal length may change height by this rounding, no more
GRID_LINE_M = 1e-6  # a point this close to a grid line lies on it


def _line_point(network, point):
    """(edge, height, structure) of the mapped line (not an approach edge) passing within LINE_M of the point
    nearest it, its height linear along the edge, structure True when every such edge is a bridge, tunnel or
    assumed bridge; None off the lines."""
    import numpy as np
    if network is None or not len(network.edges):
        return None
    p = np.asarray(point, np.float64)
    a, b = network.nodes[network.edges[:, 0]], network.nodes[network.edges[:, 1]]
    d = b - a
    span = np.einsum("ij,ij->i", d, d)
    t = np.clip(np.einsum("ij,ij->i", p - a, d) / np.where(span > 0, span, 1.), 0., 1.)
    gap = np.hypot(*(a + t[:, None] * d - p).T)
    gap[network.edge_flags & APPROACH != 0] = np.inf
    near = np.flatnonzero(gap <= LINE_M)
    if not len(near):
        return None
    e = int(near[np.argmin(gap[near])])
    z0, z1 = network.node_z[network.edges[e]]
    structure = bool((network.edge_flags[near] & (BRIDGE | TUNNEL | ASSUMED_BRIDGE) != 0).all())
    return e, float(z0 + t[e] * (z1 - z0)), structure


def _point_z(grid, network, point):
    """A requested point's height: the mapped line's where it lies on one, else the DEM's."""
    on = _line_point(network, point)
    return on[1] if on is not None else _bilinear(grid, *point)[0]


def _grid_line(value, origin, cell_m):
    u = (value - origin) / cell_m
    return abs(u - round(u)) * cell_m <= GRID_LINE_M


def _straight(grid, a, b, za, zb, params):
    """The straight off-network walk a -> b (heights za, zb at its ends, the DEM's between) as a movement record
    with the UNKNOWN cells it passes (`unknown`) and its pieces (`parts`), or why it is infeasible. The line is cut
    where it crosses a cell boundary; the cells holding each piece's midpoint (two along a cell side) must be
    inside the grid, standable and not left out, and at a grid corner the piece passes the two cells beside its own
    must not be barriers."""
    ax, ay = (float(v) for v in a)
    bx, by = (float(v) for v in b)
    cuts = {0., 1.}
    for lo, hi, origin, sign in ((ax, bx, grid.origin_x, 1.), (ay, by, grid.origin_y, -1.)):
        u0, u1 = sign * (lo - origin) / grid.cell_m, sign * (hi - origin) / grid.cell_m
        if u0 != u1:
            for k in range(math.floor(min(u0, u1)) + 1, math.ceil(max(u0, u1))):
                cuts.add((k - u0) / (u1 - u0))
    length = math.hypot(bx - ax, by - ay)
    ts = sorted(cuts)
    kept = [0.]
    for t in ts[1:-1]:
        if (t - kept[-1]) * length >= 1e-6 and (1 - t) * length >= 1e-6:
            kept.append(t)
    kept.append(1.)
    points = [(ax + t * (bx - ax), ay + t * (by - ay)) for t in kept]
    heights = [za] + [_bilinear(grid, *q)[0] for q in points[1:-1]] + [zb]
    out = {"parts": [], "unknown": set()}
    rows, cols = grid.shape
    for k in range(len(points) - 1):
        (px, py), (qx, qy) = points[k], points[k + 1]
        mx, my = (px + qx) / 2, (py + qy) / 2
        u, v = (mx - grid.origin_x) / grid.cell_m, (grid.origin_y - my) / grid.cell_m
        on_x, on_y = _grid_line(mx, grid.origin_x, grid.cell_m), _grid_line(my, grid.origin_y, grid.cell_m)
        cs = [round(u) - 1, round(u)] if on_x else [math.floor(u)]
        rs = [round(v) - 1, round(v)] if on_y else [math.floor(v)]
        for cell in [(r, c) for r in rs for c in cs]:
            if not _inside(grid, cell):
                return f"the straight walk leaves the grid (cell {cell})"
            if why := _blocked(grid, cell):
                return f"the straight walk crosses cell {cell}: {why}"
            if grid.mask[cell] == UNKNOWN:
                out["unknown"].add(cell)
        if not on_x and not on_y:
            own = (math.floor(v), math.floor(u))
            for ex, ey in ((px, py), (qx, qy)):
                if _grid_line(ex, grid.origin_x, grid.cell_m) and _grid_line(ey, grid.origin_y, grid.cell_m):
                    for cell in ((own[0], own[1] + (1 if ex > mx else -1)), (own[0] + (1 if ey < my else -1), own[1])):
                        if _inside(grid, cell) and grid.movement[cell] == BARRIER:
                            return f"the straight walk passes a corner beside the barrier at cell {cell}"
        horizontal = math.hypot(qx - px, qy - py)
        rise = heights[k + 1] - heights[k]
        if math.isnan(rise):
            return "the straight walk reaches a point without elevation"
        if not horizontal > 0:
            if abs(rise) > STILL_RISE_M:
                return f"the straight walk changes height by {rise:.2f} m without moving"
            continue
        if not effort.grade_feasible(rise / horizontal, params):
            return f"the straight walk's grade {rise / horizontal:.1%} breaks the limit"
        out["parts"].append(_movement((px, py), (qx, qy), horizontal, rise, 0., params.off_network_factor, params))
    return out


@dataclass
class StraightReplay:
    """A straight walk (or the origin's way to its first state) replayed."""
    feasible: bool
    effort_min: float = 0.
    length_m: float = 0.
    unknown_cells: int = 0
    reason: str | None = None
    pieces: list = field(default_factory=list)  # (on, points, edge or None): the straight walk, the line followed


def _summed(moves):
    out = StraightReplay(True)
    unknown = set()
    for move in moves:
        unknown |= move.get("unknown", set())
        for part in move.get("parts", [move]):
            out.effort_min += part["effort_min"]
            out.length_m += math.hypot(part["horizontal_m"], part["rise_m"])
    out.unknown_cells = len(unknown)
    return out


def _off_structure(network, a, b):
    """Why the straight walk a -> b may not start: a point standing on a bridge or in a tunnel leaves along it."""
    if math.hypot(b[0] - a[0], b[1] - a[1]) <= LINE_M:
        return None
    for point in (a, b):
        on = _line_point(network, point)
        if on is not None and on[2]:
            return f"{tuple(map(float, point))} lies on a bridge or in a tunnel"
    return None


def replay_straight(grid, network, a, b, params):
    """The straight walk between two points (each at its mapped line's height when on one, else the DEM's)."""
    if why := _off_structure(network, a, b):
        return StraightReplay(False, math.inf, reason=why)
    move = _straight(grid, a, b, _point_z(grid, network, a), _point_z(grid, network, b), params)
    if isinstance(move, str):
        return StraightReplay(False, math.inf, reason=move)
    out = _summed([move])
    out.pieces = [("terrain", [tuple(map(float, a)), tuple(map(float, b))], None)]
    return out


def replay_access(grid, network, origin, car, params):
    """The walk from the origin to the car's start: a straight walk (replay_straight)."""
    return replay_straight(grid, network, origin, car, params)


def replay_prefix(grid, network, origin, path, state, params):
    """The origin's way to the walk's first state: path [] a straight walk to the state's point (a cell's centre
    at its elevation, a node at its height); path [point] a straight walk to that point of a mapped line, then along
    the line's edge at node `state` passing there (its surface factor, the line's heights, no cross slope)."""
    state = _state(state)
    if isinstance(state, tuple):
        if not _inside(grid, state) or _blocked(grid, state):
            return StraightReplay(False, math.inf, reason=f"cell {state} is not standable")
        target, zt = grid.centre(*state), float(grid.elevation[state])
    else:
        target, zt = tuple(map(float, network.nodes[state])), float(network.node_z[state])
    za = _point_z(grid, network, origin)
    if not path:
        if why := _off_structure(network, origin, target):
            return StraightReplay(False, math.inf, reason=why)
        move = _straight(grid, origin, target, za, zt, params)
        if isinstance(move, str):
            return StraightReplay(False, math.inf, reason=move)
        out = _summed([move])
        out.pieces = [("terrain", [tuple(map(float, origin)), tuple(map(float, target))], None)]
        return out
    (foot,) = path
    import numpy as np
    edges = np.flatnonzero((network.edges == state).any(axis=1) & (network.edge_flags & APPROACH == 0))
    best = None
    for e in edges.tolist():
        a, b = network.nodes[network.edges[e, 0]], network.nodes[network.edges[e, 1]]
        d = b - a
        t = min(max(float(np.dot(np.asarray(foot) - a, d) / max(np.dot(d, d), 1e-300)), 0.), 1.)
        if math.hypot(*(a + t * d - np.asarray(foot))) > LINE_M:
            continue
        z0, z1 = network.node_z[network.edges[e]]
        zf = float(z0 + t * (z1 - z0))
        moves, pieces = [], []
        foot_xy = tuple(map(float, foot))
        if math.hypot(foot[0] - origin[0], foot[1] - origin[1]) > LINE_M:
            if network.edge_flags[e] & (BRIDGE | TUNNEL | ASSUMED_BRIDGE):
                continue  # no straight walk joins a bridge or tunnel
            if _off_structure(network, origin, foot):
                continue
            move = _straight(grid, origin, foot, za, zf, params)
            if isinstance(move, str):
                best = best or move
                continue
            moves.append(move)
            pieces.append(("terrain", [tuple(map(float, origin)), foot_xy], None))
        horizontal = math.hypot(target[0] - foot[0], target[1] - foot[1])
        if horizontal > LINE_M:
            rise = zt - zf
            if math.isnan(rise) or not effort.grade_feasible(rise / horizontal, params):
                continue
            moves.append(_movement(foot, target, horizontal, rise, 0., float(params.surface_factors[network.edge_surface[e]]),
                                   params))
            pieces.append(("network", [foot_xy, target], e))
        replay = _summed(moves)
        replay.pieces = pieces
        if not isinstance(best, StraightReplay) or replay.effort_min < best.effort_min:
            best = replay
    if isinstance(best, StraightReplay):
        return best
    return StraightReplay(False, math.inf, reason=best or f"no line at node {state} passes {tuple(foot)}")


def _approach_move(grid, network, e, u, v, params):
    """An approach edge u -> v: a straight walk whose ends lie at their heights (a node on a mapped line the
    line's, else the DEM's)."""
    import numpy as np
    for node in (u, v):
        on_line = ((network.edges == node).any(axis=1) & (network.edge_flags & APPROACH == 0)).any()
        if not on_line:
            want = _bilinear(grid, *network.nodes[node])[0]
            z = float(network.node_z[node])
            if not (math.isnan(want) and math.isnan(z)) and not abs(z - want) <= 1e-9 * (1 + abs(want)):
                return f"approach edge {e}: node {node}'s height {z} is not the DEM's {want}"
    move = _straight(grid, network.nodes[u], network.nodes[v], float(network.node_z[u]), float(network.node_z[v]), params)
    if isinstance(move, str):
        return f"approach edge {e}: {move}"
    return move | {"edge": e, "approach": True, "from": u, "to": v}


def _edge_unknown(grid, network, e):
    """The cell of an edge's midpoint when it is UNKNOWN and the edge is not on a mapped bridge or in a tunnel, else None."""
    if network.edge_flags[e] & (BRIDGE | TUNNEL):
        return None
    rows, cols = grid.shape
    x, y = (network.nodes[network.edges[e, 0]] + network.nodes[network.edges[e, 1]]) / 2
    row = min(max(math.floor((grid.origin_y - y) / grid.cell_m), 0), rows - 1)
    col = min(max(math.floor((x - grid.origin_x) / grid.cell_m), 0), cols - 1)
    return (row, col) if grid.mask[row, col] == UNKNOWN else None


def replay_walk(grid, network, states, params, approach_grid=None):
    """Replay a path of states, each a cell (row, col) or a node index of `network` (None: cells only).
    approach_grid: the grid the destination's approach edges are judged on (default `grid`; a destination inside
    an exclusion: the grid without it).

    Movements: cell -> cell as replay; node -> node along the cheapest feasible edge joining them (both
    heights known, grade within the limits, the edge's surface factor, no cross slope); node <-> cell (a
    connector) as _connector_move, off-network surface, no cross slope. A start cell must be standable.
    UNKNOWN cells the path passes are counted, each once (Replay; WalkReplay over every leg)."""
    states = [_state(s) for s in states]
    if not states:
        raise ValueError("a path needs at least one state")
    for k, state in enumerate(states):
        if isinstance(state, tuple):
            if not _inside(grid, state):
                raise ValueError(f"cell {state} (path index {k}) lies outside the grid")
        elif network is None or not 0 <= state < len(network.nodes):
            raise ValueError(f"node {state} (path index {k}) is not in the network")
    out = WalkReplay(feasible=True, states=states)

    def fail(step, reason):
        out.feasible, out.reason, out.failed_step, out.effort_min, out.legs = False, reason, step, math.inf, []
        return out

    if isinstance(states[0], tuple) and (blocked := _blocked(grid, states[0])):
        return fail(None, f"start cell {states[0]}: {blocked}")
    leg = None
    unknown_at = lambda state: {state} if isinstance(state, tuple) and grid.mask[state] == UNKNOWN else set()
    unknown = []  # per leg
    for k, (a, b) in enumerate(zip(states, states[1:])):
        cells = isinstance(a, tuple), isinstance(b, tuple)
        if all(cells):
            if (b[0] - a[0], b[1] - a[1]) not in neighbours(grid):
                return fail(k, f"cells {a} and {b} are not {grid.directions}-neighbours")
            move = _cell_step(grid, a, b, params)
        elif any(cells):
            move = _connector_move(grid, network, b if cells[1] else a, a if cells[1] else b, cells[1], params)
        else:
            move = _edge_move(grid, network, a, b, params, approach_grid)
        if isinstance(move, str):
            return fail(k, move)
        on = "terrain" if any(cells) or move.get("approach") else "network"
        if leg is None or leg.on != on:
            leg = Replay(feasible=True, cells=[a], on=on)
            out.legs.append(leg)
            unknown.append(unknown_at(a))
        leg.cells.append(b)
        _add(leg, move)
        if "edge" in move:
            out.edges.append(move["edge"])
        unknown[-1] |= unknown_at(b) | move.get("unknown", set())
        if on == "network":
            e = move["edge"]
            leg.edges.append(e)
            unknown[-1] |= unknown_at(_edge_unknown(grid, network, e))
            source = int(network.edge_sources[e])
            if source >= 0 and network.source_ids[source] not in leg.sources:
                leg.sources.append(network.source_ids[source])
            name = SURFACES[network.edge_surface[e]]
            leg.surfaces[name] = leg.surfaces.get(name, 0.) + math.hypot(move["horizontal_m"], move["rise_m"])
    out.effort_min = sum(leg.effort_min for leg in out.legs)
    out.length_m = sum(leg.length_m for leg in out.legs)
    for leg, cells in zip(out.legs, unknown):
        leg.unknown_cells = len(cells)
    out.unknown_cells = len(set().union(unknown_at(states[0]), *unknown))
    return out


# --- Water: the route line against the raw layers ---

WATER_SAMPLE_M = .5  # the line is sampled at least this densely
WATER_SLACK_M = .5  # leeway on shore_m and bridge_match_m: samples and the builder's exact geometry differ by less


@dataclass
class WaterReplay:
    """A walked and driven line checked against mapped water: assumed counts its assumed bridges."""
    feasible: bool = True
    assumed: int = 0
    reason: str | None = None


class _RawWater:
    def __init__(self, layers, rules):
        import numpy as np
        import shapely
        self.np, self.shapely, self.layers, self.rules = np, shapely, layers, rules
        self.polygons = [("lake", p) for p in layers.lakes] + [("river", p) for p in layers.rivers]
        self.bounds = np.array([p.bounds for _, p in self.polygons], float).reshape(-1, 4)
        self.stream_bounds = np.array([s.bounds for s in layers.streams], float).reshape(-1, 4)
        self.bridges = shapely.MultiLineString(list(layers.bridges)) if layers.bridges else None
        self.stopping = {}

    @staticmethod
    def _near(bounds, box):
        return ((bounds[:, 0] <= box[2]) & (bounds[:, 2] >= box[0]) & (bounds[:, 1] <= box[3]) & (bounds[:, 3] >= box[1])).nonzero()[0]

    def _stops(self, i):
        """Whether polygon i stops a walker: a lake, or a river unless a stream's magnitude inside it is known and
        none reaches the limit."""
        np, shapely = self.np, self.shapely
        if i not in self.stopping:
            kind, polygon = self.polygons[i]
            largest = None
            for s in self._near(self.stream_bounds, polygon.bounds) if kind == "river" else ():
                stream, magnitude = self.layers.streams[s], float(self.layers.magnitudes[s])
                if math.isnan(magnitude) or (largest is not None and magnitude <= largest):
                    continue
                n = max(1, math.ceil(stream.length / .1))
                along = shapely.line_interpolate_point(stream, (np.arange(n) + .5) / n, normalized=True)
                if shapely.contains(polygon, along).sum() * stream.length / n > 1.:  # more than a touch of its outline
                    largest = magnitude
            self.stopping[i] = largest is None or largest >= self.rules.max_foot_magnitude
        return self.stopping[i]

    def wet(self, points):
        """Where the polyline's segments lie over water that stops a walker: (segment, depth from the outline, x, y)
        rows, a stream's crossings at infinite depth."""
        np, shapely = self.np, self.shapely
        points = np.asarray(points, float)
        if len(points) < 2:
            return np.zeros((0, 4))
        box = [*points.min(axis=0), *points.max(axis=0)]
        steps = np.maximum(np.ceil(np.hypot(*np.diff(points, axis=0).T) / WATER_SAMPLE_M), 1).astype(int)
        segment = np.repeat(np.arange(len(steps)), steps)
        share = np.concatenate([(np.arange(n) + .5) / n for n in steps])
        x, y = (points[segment] + share[:, None] * (points[segment + 1] - points[segment])).T
        rows = []
        for i in self._near(self.bounds, box):
            polygon = self.polygons[i][1]
            shapely.prepare(polygon)
            hit = np.flatnonzero(shapely.contains_xy(polygon, x, y))
            if len(hit) and self._stops(i):
                depth = shapely.distance(shapely.points(x[hit], y[hit]), polygon.boundary)
                rows.append(np.column_stack([segment[hit], depth, x[hit], y[hit]]))
        segments = shapely.linestrings(np.stack([points[:-1], points[1:]], axis=1))
        for i in self._near(self.stream_bounds, box):
            if self.layers.magnitudes[i] < self.rules.max_foot_magnitude:
                continue
            stream = self.layers.streams[i]
            shapely.prepare(stream)
            for k in np.flatnonzero(shapely.intersects(stream, segments)):
                for px, py in shapely.get_coordinates(shapely.intersection(segments[k], stream)):
                    rows.append([[k, math.inf, px, py]])
        return np.vstack(rows) if rows else np.zeros((0, 4))

    def from_bridge(self, x, y):
        return (self.shapely.distance(self.shapely.points(x, y), self.bridges) if self.bridges is not None
                else self.np.full(len(x), math.inf))


def replay_water(layers, lines, rules, grid, walk, legs, network=None, vehicle=None, drive=None, origin=None):
    """Check a replayed route against mapped water: layers (contract.WaterLayers) and lines ({source id: (mapped as a
    bridge or tunnel, drivable)}) as the sources give them (geodata.water_evidence), rules a settings.Water; walk a
    feasible WalkReplay on `grid` and `network`, drive a DriveReplay on `vehicle`, legs the result's; origin the
    replayed walk from the origin (JourneyReplay.origin: to the car, or to the walk's first state, whose pieces join
    the walk's legs on the same ground).

    Open ground may not touch water that stops a walker. A network edge may lie over it on a line mapped as a
    bridge or tunnel, within shore_m of the outline (streams excepted), within bridge_match_m of a mapped bridge, or
    flagged ASSUMED_BRIDGE on a drivable line; a driven edge inside the grid likewise. The flag may stand only
    where none of the others holds (on it or, where an edge was split, on another part of it), and the legs must report a point on every run of such edges."""
    import numpy as np
    raw, out = _RawWater(layers, rules), WaterReplay()

    def fail(reason):
        out.feasible, out.reason = False, reason
        return out

    def uncovered(points, *slacks):
        """Per slack, the segments of a polyline deeper in than shore_m with a part over the water too far from a bridge."""
        wet = raw.wet(points)
        gap = raw.from_bridge(wet[:, 2], wet[:, 3])
        edge = wet[:, 0].astype(int)
        return [set(edge[wet[:, 1] > rules.shore_m + slack].tolist()) & set(edge[gap > rules.bridge_match_m + slack].tolist())
                for slack in slacks]

    def beside(net, e):
        """Whether a flagged edge of the same line in edge e's cell may need its flag: an edge (within one cell) split
        at an endpoint or a parking place leaves the flag on all its parts, of which some may be dry."""
        cell = lambda i: grid.cell(*net.nodes[net.edges[i]].mean(axis=0))
        near = np.flatnonzero((net.edge_sources == net.edge_sources[e]) & (net.edge_flags & ASSUMED_BRIDGE != 0))
        return any(cell(i) == cell(e) and uncovered(net.nodes[net.edges[i]], -WATER_SLACK_M)[0] for i in near)

    def carried(points, net, edges, flags, structure, drivable, where):
        """Why a run of edges of `net` (the network or the vehicle network) is not carried over the water, or None."""
        needs, may = uncovered(points, WATER_SLACK_M, -WATER_SLACK_M)
        for k, e in enumerate(edges):
            assumed = bool(flags[k] & ASSUMED_BRIDGE)
            if assumed and not drivable[k]:
                return f"{where} edge {e}: a bridge is assumed on a line no car may use"
            if assumed and (structure[k] or not (k in may or beside(net, e))):
                return f"{where} edge {e}: a bridge is assumed where none is needed"
            if k in needs and not (structure[k] or assumed):
                return f"{where} edge {e} crosses water at {tuple(points[k])} without a known bridge"
        return None

    def reported(points, flags, leg, where):
        """Why the leg's assumed_bridges are not one point on each run of flagged edges, or None."""
        runs, last = [], None
        for k, flag in enumerate(flags):
            if flag & ASSUMED_BRIDGE:
                if last != k - 1 or not runs:
                    runs.append([])
                runs[-1].append(k)
                last = k
        out.assumed += len(runs)
        if len(runs) != len(leg.assumed_bridges):
            return f"{where}: {len(leg.assumed_bridges)} assumed bridges reported, {len(runs)} crossed"
        for run, point in zip(runs, leg.assumed_bridges):
            if not any(raw.shapely.LineString(points[k:k + 2]).distance(raw.shapely.Point(point)) <= .01 for k in run):
                return f"{where}: no assumed bridge at {tuple(point)}"
        return None

    walks = [leg for leg in legs if leg.kind == "walk"]
    point = lambda s: grid.centre(*s) if isinstance(s, tuple) else tuple(map(float, network.nodes[s]))
    sequence = [(r.on, [point(s) for s in r.cells], list(r.edges)) for r in walk.legs]
    pieces = [(on, points, [] if e is None else [e]) for on, points, e in (origin.pieces if origin else [])
              if math.dist(points[0], points[-1]) > 0]
    if drive is not None and any(leg.kind == "drive" for leg in legs):
        sequence = pieces + sequence  # the walk to the car, then (after the drive) the walk
    else:
        merged = []
        for on, points, edges in pieces + sequence:
            if merged and merged[-1][0] == on:
                merged[-1] = (on, merged[-1][1] + points[1:], merged[-1][2] + edges)
            else:
                merged.append((on, points, edges))
        sequence = merged
    if len(walks) != len(sequence):
        return fail(f"{len(walks)} walking legs reported, {len(sequence)} replayed")
    for i, ((on, points, edges), leg) in enumerate(zip(sequence, walks)):
        if on == "terrain":
            wet = raw.wet(points)
            wet = wet[wet[:, 1] > .01]
            if len(wet):
                return fail(f"walking leg {i} crosses water on open ground at {tuple(wet[0, 2:])}")
            continue
        kinds = [lines[network.source_ids[network.edge_sources[e]]] for e in edges]
        flags = network.edge_flags[edges]
        if why := (carried(points, network, edges, flags, [k[0] for k in kinds], [k[1] for k in kinds], f"walking leg {i},")
                   or reported(points, flags, leg, f"walking leg {i}")):
            return fail(why)
    driven = [leg for leg in legs if leg.kind == "drive"]
    if drive is not None and driven:
        points = [tuple(map(float, vehicle.nodes[v])) for v in drive.vertices]
        flags = vehicle.edge_flags[drive.edges]
        rows, cols = grid.shape
        inside = []
        for a, b in zip(points, points[1:]):
            r, c = grid.cell((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            inside.append(0 <= r < rows and 0 <= c < cols)
        # Outside the grid there are no water layers to judge by: such edges need nothing and may not be flagged.
        # Nor do the zero-length edges through a gate.
        judged = [within and a != b for within, a, b in zip(inside, points, points[1:])]
        ids = [vehicle.source_ids[vehicle.edge_sources[e]] for e in drive.edges]
        unknown = [sid for sid, within in zip(ids, judged) if within and sid not in lines]
        if unknown:
            return fail(f"driven road {unknown[0]} is not among the mapped lines to check it against")
        structure = [not within or lines[sid][0] for sid, within in zip(ids, judged)]
        if why := (carried(points, vehicle, drive.edges, flags, structure, np.ones(len(flags), bool), "driven")
                   or reported(points, flags, driven[0], "the drive")):
            return fail(why)
    return out


def line(a, b):
    """Bresenham's 8-connected cells from cell a to cell b (centre to centre), a excluded, b included."""
    (r0, c0), (r1, c1) = a, b
    dr, dc = abs(r1 - r0), abs(c1 - c0)
    sr, sc = (1 if r1 > r0 else -1), (1 if c1 > c0 else -1)
    error, r, c = dc - dr, r0, c0
    cells = []
    while (r, c) != (r1, c1):
        twice = 2 * error
        if twice > -dr:
            error -= dr
            c += sc
        if twice < dc:
            error += dc
            r += sr
        cells.append((r, c))
    return cells


def cells_from_points(grid, points):
    """The 8-connected cells of a polyline of projected (x, y) points: each point's cell, joined to
    the next by Bresenham's line between cell centres; repeated cells are dropped."""
    cells = []
    for x, y in points:
        cell = grid.cell(x, y)
        if not _inside(grid, cell):
            raise ValueError(f"point ({x}, {y}) lies outside the grid")
        cells.extend(line(cells[-1], cell) if cells else [cell])
    return cells


def simplify(grid, cells, params):
    """Vertices (indices into cells) of a simpler path through the same cells: from each vertex the
    furthest later cell found whose straight line (`line`) replays feasibly. The search gallops (1, 2,
    4, ... cells ahead) to the first infeasible line, then bisects back; only lines that replayed
    feasibly are taken, so the result is always feasible, though not always the fewest vertices.
    `cells` must replay feasibly."""
    cells = [tuple(map(int, c)) for c in cells]
    ok = lambda i, j: replay(grid, [cells[i]] + line(cells[i], cells[j]), params).feasible
    vertices, i, last = [0], 0, len(cells) - 1
    while i < last:
        good, step = i + 1, 1
        bad = None
        while good < last:
            probe = min(i + 2 * step, last)
            if not ok(i, probe):
                bad = probe
                break
            good, step = probe, probe - i
        while bad is not None and bad - good > 1:
            middle = (good + bad) // 2
            good, bad = (middle, bad) if ok(i, middle) else (good, middle)
        vertices.append(good)
        i = good
    return vertices


@dataclass
class LineReplay:
    """A polyline re-scored piece by piece (see replay_line). effort_min sums the feasible pieces only;
    pieces whose grade breaks a limit or that lack elevation are counted in infeasible_pieces and
    infeasible_m; the lengths, ascent and descent cover every piece with elevation. Samples (each piece
    end, and the first point) on BARRIER and UNKNOWN cells are counted. A piece with an end outside the grid is
    not scored, only counted in outside_pieces and outside_m, and leaves the line infeasible: it was not checked."""
    feasible: bool
    pieces: int = 0
    effort_min: float = 0.
    length_m: float = 0.
    horizontal_m: float = 0.
    ascent_m: float = 0.
    descent_m: float = 0.
    max_uphill_grade: float = 0.
    max_downhill_grade: float = 0.
    max_cross_slope: float = 0.
    infeasible_pieces: int = 0
    infeasible_m: float = 0.
    barrier_samples: int = 0
    unknown_samples: int = 0
    outside_pieces: int = 0
    outside_m: float = 0.


def _covered(grid, x, y):
    """Whether a projected point lies on the grid, its boundary included."""
    rows, cols = grid.shape
    u, v = x - grid.origin_x, grid.origin_y - y
    return (-CLOSED_CELL_M <= u <= cols * grid.cell_m + CLOSED_CELL_M
            and -CLOSED_CELL_M <= v <= rows * grid.cell_m + CLOSED_CELL_M)


def _bilinear(grid, x, y):
    """Elevation and its gradient (dz/dx, dz/dy in metres per metre of x and y) at a projected point,
    interpolated between cell centres (clamped at the grid's edge). The elevation is NaN where a corner
    it weighs lacks elevation (a point on a cell centre or between two centres weighs only those); the
    gradient needs all four corners of its patch."""
    rows, cols = grid.shape
    snap = lambda value: round(value) if abs(value - round(value)) < 1e-9 else value  # a centre, give or take an ulp
    u = min(max(snap((x - grid.origin_x) / grid.cell_m - .5), 0.), cols - 1.)
    v = min(max(snap((grid.origin_y - y) / grid.cell_m - .5), 0.), rows - 1.)
    c0, r0 = min(int(u), cols - 2) if cols > 1 else 0, min(int(v), rows - 2) if rows > 1 else 0
    c1, r1 = min(c0 + 1, cols - 1), min(r0 + 1, rows - 1)
    fu, fv = u - c0, v - r0
    z00, z01 = float(grid.elevation[r0, c0]), float(grid.elevation[r0, c1])
    z10, z11 = float(grid.elevation[r1, c0]), float(grid.elevation[r1, c1])
    lerp = lambda a, b, f: a if f == 0 else b if f == 1 else a + f * (b - a)  # unweighted corners are not read
    z = lerp(lerp(z00, z01, fu), lerp(z10, z11, fu), fv)
    top, bottom = z00 + fu * (z01 - z00), z10 + fu * (z11 - z10)
    dz_du = (1 - fv) * (z01 - z00) + fv * (z11 - z10)
    dz_dv = bottom - top
    return z, dz_du / grid.cell_m, -dz_dv / grid.cell_m  # rows run south: y falls as v rises


def replay_line(grid, points, params, spacing_m=None):
    """Re-score a polyline of projected (x, y) points as a line, not as cells: every vertex is kept and
    each segment longer than spacing_m (default one cell) is split into equal pieces no longer than it;
    each piece is costed by effort.step_effort with off-network surface. Elevation is bilinear between cell centres; the cross slope is that
    surface's gradient across the piece at its midpoint. Unlike replay, a piece that breaks a limit is
    recorded and the replay goes on (see LineReplay)."""
    import numpy as np
    xy = np.asarray(points, float)[:, :2]
    if len(xy) < 2:
        raise ValueError("a line needs at least two points")
    spacing = float(spacing_m or grid.cell_m)
    xs, ys = [xy[0, 0]], [xy[0, 1]]
    for (x0, y0), (x1, y1) in zip(xy, xy[1:]):
        n = max(1, math.ceil(math.hypot(x1 - x0, y1 - y0) / spacing - 1e-9))
        for j in range(1, n + 1):
            xs.append(x0 + (x1 - x0) * j / n)
            ys.append(y0 + (y1 - y0) * j / n)
    out = LineReplay(feasible=True)
    for k in range(len(xs) - 1):
        (x0, y0), (x1, y1) = (xs[k], ys[k]), (xs[k + 1], ys[k + 1])
        horizontal = math.hypot(x1 - x0, y1 - y0)
        if horizontal <= 0:
            continue
        out.pieces += 1
        cell = grid.cell(x1, y1)
        if _inside(grid, cell):
            out.barrier_samples += int(grid.mask[cell] == BARRIER)
            out.unknown_samples += int(grid.mask[cell] == UNKNOWN)
        if not (_covered(grid, x0, y0) and _covered(grid, x1, y1)):  # _bilinear would clamp to the edge's heights
            out.outside_pieces += 1
            out.outside_m += horizontal
            continue
        z0, _, _ = _bilinear(grid, x0, y0)
        z1, _, _ = _bilinear(grid, x1, y1)
        _, gx, gy = _bilinear(grid, (x0 + x1) / 2, (y0 + y1) / 2)
        rise = z1 - z0
        if math.isnan(rise) or math.isnan(gx) or math.isnan(gy):
            out.infeasible_pieces += 1
            out.infeasible_m += horizontal
            continue
        grade = rise / horizontal
        cross = (gx * -(y1 - y0) + gy * (x1 - x0)) / horizontal  # gradient along the piece's left normal
        out.horizontal_m += horizontal
        out.length_m += math.hypot(horizontal, rise)
        out.ascent_m += max(rise, 0.)
        out.descent_m += max(-rise, 0.)
        out.max_uphill_grade = max(out.max_uphill_grade, grade)
        out.max_downhill_grade = max(out.max_downhill_grade, -grade)
        out.max_cross_slope = max(out.max_cross_slope, abs(cross))
        step = effort.step_effort(horizontal, rise, cross, params.off_network_factor, params)
        if math.isinf(step):
            out.infeasible_pieces += 1
            out.infeasible_m += horizontal
            continue
        out.effort_min += step
    first = grid.cell(xs[0], ys[0])
    if _inside(grid, first):
        out.barrier_samples += int(grid.mask[first] == BARRIER)
        out.unknown_samples += int(grid.mask[first] == UNKNOWN)
    out.feasible = not (out.infeasible_pieces or out.barrier_samples or out.outside_pieces)
    return out


# --- Drives over a VehicleNetwork ---

@dataclass
class DriveReplay:
    """A drive replayed edge by edge: effort_min (equivalent minutes), minutes and metres summed in path order,
    vertices visited, metres on edges flagged uncertain or direction-assumed. On an infeasible drive effort_min
    is infinite and failed_step indexes the edge that failed (None: before the first)."""
    feasible: bool
    edges: list
    vertices: list = field(default_factory=list)
    effort_min: float = 0.
    minutes: float = 0.
    metres: float = 0.
    uncertain_m: float = 0.
    direction_assumed_m: float = 0.
    reason: str | None = None
    failed_step: int | None = None


def replay_drive(vehicle, edges, params, policy="primary", start=None):
    """Replay a drive along directed edges of `vehicle` (indices, in order; each must leave the vertex the one
    before arrived at, the first `start` when given): each edge's length from its end points (math.hypot), its
    minutes = length x 0.06 / speed (params.speed_kmh by class and surface) and effort = minutes x
    params.effort[surface], summed in path order; the conservative policy may not use an edge flagged uncertain;
    the running minutes and metres may not pass params' caps (0: none)."""
    edges = [int(e) for e in edges]
    out = DriveReplay(feasible=True, edges=edges, vertices=[] if start is None else [int(start)])

    def fail(step, reason):
        out.feasible, out.reason, out.failed_step, out.effort_min = False, reason, step, math.inf
        return out

    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}")
    for k, e in enumerate(edges):
        if not 0 <= e < len(vehicle.edges):
            return fail(k, f"edge {e} is not in the vehicle network")
        a, b = (int(v) for v in vehicle.edges[e])
        if out.vertices and out.vertices[-1] != a:
            return fail(k, f"edge {e} leaves vertex {a}, not {out.vertices[-1]} (one-way or not adjoining)")
        if not out.vertices:
            out.vertices.append(a)
        flags = int(vehicle.edge_flags[e])
        if policy == "conservative" and flags & UNCERTAIN:
            return fail(k, f"edge {e} is uncertain: the conservative policy does not use it")
        (xa, ya), (xb, yb) = vehicle.nodes[a], vehicle.nodes[b]
        length = math.hypot(xb - xa, yb - ya)
        surface = int(vehicle.edge_surface[e])
        minutes = length * 0.06 / float(params.speed_kmh[int(vehicle.edge_class[e]), surface])
        out.effort_min += minutes * float(params.effort[surface])
        out.minutes += minutes
        out.metres += length
        out.uncertain_m += length if flags & UNCERTAIN else 0.
        out.direction_assumed_m += length if flags & DIRECTION_ASSUMED else 0.
        out.vertices.append(b)
        if params.max_drive_min and out.minutes > params.max_drive_min:
            return fail(k, f"the drive passes max_drive_min ({out.minutes:.3f} > {params.max_drive_min:g})")
        if params.max_drive_m and out.metres > params.max_drive_m:
            return fail(k, f"the drive passes max_drive_km ({out.metres / 1000:.3f} > {params.max_drive_m / 1000:g})")
    return out


# --- Journeys: drive, park, walk ---

TRANSFER_M = .01  # a stop's vehicle vertex and pedestrian node this close are one point


@dataclass
class JourneyReplay:
    """A journey replayed: effort_min = the drive's effort + parking + the walk's effort (infinite when any part
    fails, `reason` saying which)."""
    feasible: bool
    effort_min: float = 0.
    drive: DriveReplay | None = None
    parking_min: float = 0.
    walk: WalkReplay | None = None
    reason: str | None = None
    origin: StraightReplay | None = None  # the walk from the origin to the car, or to the walk's first state


def _excluded(grid, exclusions):
    """(grid with every cell whose centre an exclusion holds made BARRIER, those cells): judged here with shapely
    directly, not with the builder's exclusions module."""
    import numpy as np
    import shapely
    rows, cols = grid.shape
    x = grid.origin_x + (np.arange(cols) + .5) * grid.cell_m
    y = grid.origin_y - (np.arange(rows) + .5) * grid.cell_m
    inside = shapely.contains_xy(exclusions, *np.meshgrid(x, y))
    mask = np.where(inside, BARRIER, grid.mask).astype(np.uint8)
    movement = None if grid.movement_mask is None else np.where(inside, BARRIER, grid.movement_mask)
    return replace(grid, mask=mask, movement_mask=movement), inside


def _keep_out(exclusions):
    """(the exclusions, their outline widened by STILL_RISE_M either side), both prepared, for _within."""
    import shapely
    rim = shapely.buffer(shapely.boundary(exclusions), STILL_RISE_M)
    for geometry in (exclusions, rim):
        shapely.prepare(geometry)
    return exclusions, rim


def _within(keep_out, a, b):
    """Whether the segment a-b runs inside an exclusion: more than STILL_RISE_M of it in it and off its outline
    (a line along the outline, or ending on it, a hair off by rounding, is not inside). keep_out: _keep_out's."""
    import shapely
    region, rim = keep_out
    line = shapely.LineString([tuple(map(float, a)), tuple(map(float, b))])
    if not shapely.intersects(region, line):
        return False
    return float(shapely.length(shapely.intersection(shapely.difference(line, rim), region))) > STILL_RISE_M


def _inside_at(exclusions, grid, inside, point):
    """Whether an endpoint lies inside an exclusion: in it, or its cell's centre is and that cell was standable."""
    import shapely
    cell = grid.cell(*point)
    return bool(shapely.contains_xy(exclusions, *point)) or bool(
        inside[cell] and grid.movement[cell] not in (BARRIER, INACTIVE))


def replay_journey(grid, network, vehicle, params, drive_params, policy, states, drive_edges=None, start=None,
                   stop=None, origin=None, goal=None, path=None, exclusions=None, exit=None):
    """Replay a journey: with `origin` (the requested point) the walk from it to the car's start (replay_access;
    the start must lie on a road without a bridge or tunnel flag), the drive along `drive_edges` from vertex
    `start` (replay_drive under `policy`), the transfer at row `stop` of vehicle.stops (its vertex where the drive
    ends, its node the walk's first state, both at one point within TRANSFER_M; under the conservative policy its
    parking must be confirmed), charged drive_params.parking_min, then the walk of `states` (replay_walk).
    drive_edges None: a walk only, which with `origin` starts with the origin's way to its first state along
    `path` (replay_prefix). The walk must end at `goal` (a cell or a node index) when given.

    exclusions (a shapely geometry in the grid's CRS, A3; `grid` is then the grid without them): no cell whose centre
    they hold is stood on, and no mapped path or road walked or driven runs inside them, except that an endpoint
    inside one (or on a cell one bars) walks straight to `exit` (origin; on the outline) or from the outline
    (destination: its approach edges) and its own walks may cross those cells."""
    out = JourneyReplay(feasible=True)

    def fail(reason):
        out.feasible, out.reason, out.effort_min = False, reason, math.inf
        return out

    open_grid = grid  # where an endpoint inside an exclusion walks
    leaving = None
    if exclusions is not None:
        import shapely
        grid, inside = _excluded(grid, exclusions)
        keep_out = _keep_out(exclusions)
        origin_in = origin is not None and _inside_at(exclusions, open_grid, inside, origin)
        if origin is not None and origin_in != (exit is not None):
            return fail(f"the origin {'lies' if origin_in else 'does not lie'} inside an exclusion but "
                        f"{'no' if origin_in else 'an'} exit is given")
        if exit is not None and origin is None:
            return fail("an exit needs the origin")
        if exit is not None and math.hypot(exit[0] - origin[0], exit[1] - origin[1]) > 0:
            outline = shapely.boundary(exclusions)
            if shapely.distance(outline, shapely.Point(*exit)) > 1e-6:
                return fail(f"the origin's exit {tuple(exit)} does not lie on an exclusion's outline")
            if math.dist(origin, exit) > shapely.distance(outline, shapely.Point(*origin)) + 1e-6:
                return fail(f"the origin's exit {tuple(exit)} is not the outline's nearest point")
            leaving = replay_straight(open_grid, network, origin, exit, params)
            if not leaving.feasible:
                return fail(f"walk out of the exclusion: {leaving.reason}")
        last = _state(goal if goal is not None else states[-1]) if states else None
        point = (grid.centre(*last) if isinstance(last, tuple) else network.nodes[last]) if last is not None else None
        goal_in = point is not None and _inside_at(exclusions, open_grid, inside, point)
        # The destination's walk in: from the outline's nearest point (none when only its cell is barred).
        way_in = None
        if goal_in and shapely.contains_xy(exclusions, *point):
            near = shapely.get_coordinates(shapely.shortest_line(shapely.boundary(exclusions),
                                                                 shapely.Point(*point)))[0]
            way_in = shapely.LineString([tuple(map(float, near)), tuple(map(float, point))])
    walk_grid = grid if exclusions is None or origin is None or exit is None else open_grid
    start_from = origin if exit is None else tuple(exit)

    states = list(states)
    if not states:
        return fail("the journey has no walk")
    if goal is not None and _state(states[-1]) != _state(goal):
        return fail(f"the walk ends at {states[-1]}, not at the goal {goal}")
    if drive_edges is None and origin is not None:
        out.origin = replay_prefix(walk_grid, network, start_from, path or [], states[0], params)
        if not out.origin.feasible:
            return fail(f"walk from the origin: {out.origin.reason}")
    if drive_edges is not None and start is None:
        return fail("a drive needs its start vertex")
    if drive_edges is not None:
        if origin is not None:
            import numpy as np
            at = (vehicle.edges == int(start)).any(axis=1)
            if not (at & (vehicle.edge_flags & (BRIDGE | TUNNEL | ASSUMED_BRIDGE) == 0)).any():
                return fail(f"walk to the car: its start {int(start)} is on no road without a bridge or tunnel")
            out.origin = replay_access(walk_grid, network, start_from, tuple(map(float, vehicle.nodes[int(start)])),
                                       params)
            if not out.origin.feasible:
                return fail(f"walk to the car: {out.origin.reason}")
        out.drive = replay_drive(vehicle, drive_edges, drive_params, policy, start)
        if not out.drive.feasible:
            return fail(f"drive: {out.drive.reason}")
        if exclusions is not None:
            for e in drive_edges:
                a, b = vehicle.nodes[vehicle.edges[int(e)]]
                if _within(keep_out, a, b):
                    return fail(f"drive: road edge {int(e)} runs inside an exclusion")
        end = out.drive.vertices[-1] if out.drive.vertices else int(start)
        if stop is None or not 0 <= stop < len(vehicle.stops):
            return fail(f"stop {stop} is not in the vehicle network")
        vertex, node, parking = (int(v) for v in vehicle.stops[stop])
        if vertex != end:
            return fail(f"stop {stop} is at vertex {vertex}, the drive ends at {end}")
        if not states or _state(states[0]) != node:
            return fail(f"stop {stop} leads to node {node}, the walk starts at {states[0] if states else None}")
        if math.hypot(*(vehicle.nodes[vertex] - network.nodes[node])) > TRANSFER_M:
            return fail(f"stop {stop}: vertex {vertex} and node {node} are not one point")
        if policy == "conservative" and parking != PARKING_CONFIRMED:
            return fail(f"stop {stop}: its parking is not confirmed, which the conservative policy needs")
        out.parking_min = float(drive_params.parking_min)
    if exclusions is not None and out.origin is not None:  # after the walk out, the origin's walks stay out
        for _, points, _ in out.origin.pieces:
            if _within(keep_out, *points):
                return fail(f"walk from the origin: {points} runs inside an exclusion")
    if leaving is not None and out.origin is not None:  # the walk out first
        joined = _summed([])
        joined.effort_min = leaving.effort_min + out.origin.effort_min
        joined.length_m = leaving.length_m + out.origin.length_m
        joined.unknown_cells = leaving.unknown_cells + out.origin.unknown_cells
        joined.pieces = leaving.pieces + out.origin.pieces
        out.origin = joined
    out.walk = replay_walk(grid, network, states, params,
                           open_grid if exclusions is not None and goal_in else None)
    if not out.walk.feasible:
        return fail(f"walk: {out.walk.reason}")
    if exclusions is not None:  # no edge runs inside one but those of the destination's walk in
        for e in out.walk.edges:
            a, b = network.nodes[network.edges[e]]
            if not _within(keep_out, a, b):
                continue
            # The walk in may start on a mapped line within LINE_M of the outline point.
            if not (network.edge_flags[e] & APPROACH and way_in is not None
                    and shapely.distance(way_in, shapely.Point(*a)) <= LINE_M
                    and shapely.distance(way_in, shapely.Point(*b)) <= LINE_M):
                return fail(f"walk: edge {e} runs inside an exclusion")
    out.effort_min = ((out.origin.effort_min if out.origin else 0.) + (out.drive.effort_min if out.drive else 0.)
                      + out.parking_min + out.walk.effort_min)
    return out
