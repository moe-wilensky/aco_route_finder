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
"""
import math
from dataclasses import dataclass, field

from . import effort
from .contract import BARRIER, DIRECTION_ASSUMED, INACTIVE, PARKING_CONFIRMED, POLICIES, SURFACES, UNCERTAIN, UNKNOWN

NEIGHBOURS = {(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)} - {(0, 0)}


@dataclass
class Replay:
    """One walking leg. The components sum to effort_min, in this order: level walking (L / pace),
    then the grade's share, then the surface's, then the cross slope's. On an infeasible path
    effort_min is infinite and the other totals (unknown_cells too) cover the steps before the failing one.
    In replay_walk's legs, `cells` holds the leg's states, `on` is "terrain" or "network" and a network leg
    has its `sources`, `surfaces` (metres along the ground by surface class) and `water_crossings`."""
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
    water_crossings: int = 0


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
    return {"parts": parts, "unknown": sum(int(grid.mask[c] == UNKNOWN) for c in inner)}


def _cell_step(grid, a, b, params):
    """The step between neighbouring cells a -> b as a movement record (see _movement), or why it is infeasible."""
    if blocked := _blocked(grid, b):
        return f"cell {b}: {blocked}"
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
        out.unknown_cells += step["unknown"]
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
    states[k + 1]."""
    feasible: bool
    states: list
    effort_min: float = 0.
    length_m: float = 0.
    unknown_cells: int = 0
    legs: list = field(default_factory=list)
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


def _edge_move(grid, network, u, v, params):
    """The cheapest feasible edge u -> v (lowest index on ties) as a movement record with its `edge`, or why
    none is."""
    import numpy as np
    ends = network.edges
    candidates = np.flatnonzero(((ends[:, 0] == u) & (ends[:, 1] == v)) | ((ends[:, 0] == v) & (ends[:, 1] == u)))
    if not len(candidates):
        return f"no edge joins nodes {u} and {v}"
    best, why = None, None
    for e in candidates.tolist():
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
    touching = np.flatnonzero((network.edges == v).any(axis=1) & (network.edge_flags == 0)).tolist()
    if not any(all(_in_cell(grid, *network.nodes[n], cell) for n in network.edges[e]) for e in touching):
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


def _edge_wet(grid, network, e):
    """An edge without a bridge or tunnel flag whose midpoint cell is a BARRIER."""
    if network.edge_flags[e]:
        return False
    rows, cols = grid.shape
    x, y = (network.nodes[network.edges[e, 0]] + network.nodes[network.edges[e, 1]]) / 2
    row = min(max(math.floor((grid.origin_y - y) / grid.cell_m), 0), rows - 1)
    col = min(max(math.floor((x - grid.origin_x) / grid.cell_m), 0), cols - 1)
    return grid.mask[row, col] == BARRIER


def replay_walk(grid, network, states, params):
    """Replay a path of states, each a cell (row, col) or a node index of `network` (None: cells only).

    Movements: cell -> cell as replay; node -> node along the cheapest feasible edge joining them (both
    heights known, grade within the limits, the edge's surface factor, no cross slope); node <-> cell (a
    connector) as _connector_move, off-network surface, no cross slope. A start cell must be standable.
    UNKNOWN cells on the path are counted."""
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
    for k, (a, b) in enumerate(zip(states, states[1:])):
        cells = isinstance(a, tuple), isinstance(b, tuple)
        if all(cells):
            if (b[0] - a[0], b[1] - a[1]) not in neighbours(grid):
                return fail(k, f"cells {a} and {b} are not {grid.directions}-neighbours")
            move = _cell_step(grid, a, b, params)
        elif any(cells):
            move = _connector_move(grid, network, b if cells[1] else a, a if cells[1] else b, cells[1], params)
        else:
            move = _edge_move(grid, network, a, b, params)
        if isinstance(move, str):
            return fail(k, move)
        on = "terrain" if any(cells) else "network"
        if leg is None or leg.on != on:
            leg = Replay(feasible=True, cells=[a], on=on, unknown_cells=int(isinstance(a, tuple) and grid.mask[a] == UNKNOWN))
            out.legs.append(leg)
            wet = False
        leg.cells.append(b)
        _add(leg, move)
        if isinstance(b, tuple):
            leg.unknown_cells += int(grid.mask[b] == UNKNOWN)
        if on == "network":
            e = move["edge"]
            source = int(network.edge_sources[e])
            if source >= 0 and network.source_ids[source] not in leg.sources:
                leg.sources.append(network.source_ids[source])
            name = SURFACES[network.edge_surface[e]]
            leg.surfaces[name] = leg.surfaces.get(name, 0.) + math.hypot(move["horizontal_m"], move["rise_m"])
            now = _edge_wet(grid, network, e)
            leg.water_crossings += int(now and not wet)
            wet = now
    out.effort_min = sum(leg.effort_min for leg in out.legs)
    out.length_m = sum(leg.length_m for leg in out.legs)
    out.unknown_cells = (sum(leg.unknown_cells for leg in out.legs) if out.legs
                         else int(isinstance(states[0], tuple) and grid.mask[states[0]] == UNKNOWN))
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


def replay_journey(grid, network, vehicle, params, drive_params, policy, states, drive_edges=None, start=None,
                   stop=None, origin=None, goal=None):
    """Replay a journey: the drive along `drive_edges` from vertex `start` (replay_drive under `policy`), the
    transfer at row `stop` of vehicle.stops (its vertex where the drive ends, its node the walk's first state,
    both at one point within TRANSFER_M; under the conservative policy its parking must be confirmed), charged
    drive_params.parking_min, then the walk of `states` (replay_walk). drive_edges None: a walk only, which
    must start at `origin` (a cell) when given. The walk must end at `goal` (a cell or a node index) when
    given."""
    out = JourneyReplay(feasible=True)

    def fail(reason):
        out.feasible, out.reason, out.effort_min = False, reason, math.inf
        return out

    states = list(states)
    if not states:
        return fail("the journey has no walk")
    if goal is not None and _state(states[-1]) != _state(goal):
        return fail(f"the walk ends at {states[-1]}, not at the goal {goal}")
    if drive_edges is None and origin is not None and _state(states[0]) != _state(origin):
        return fail(f"the walk starts at {states[0]}, not at the origin {origin}")
    if drive_edges is not None and start is None:
        return fail("a drive needs its start vertex")
    if drive_edges is not None:
        out.drive = replay_drive(vehicle, drive_edges, drive_params, policy, start)
        if not out.drive.feasible:
            return fail(f"drive: {out.drive.reason}")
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
    out.walk = replay_walk(grid, network, states, params)
    if not out.walk.feasible:
        return fail(f"walk: {out.walk.reason}")
    out.effort_min = (out.drive.effort_min if out.drive else 0.) + out.parking_min + out.walk.effort_min
    return out
