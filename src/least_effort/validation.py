"""Independent replay of a walking path on a TerrainGrid: feasibility and effort recomputed in Python.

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
"""
import math
from dataclasses import dataclass, field

from . import effort
from .contract import BARRIER, UNKNOWN

NEIGHBOURS = {(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)} - {(0, 0)}


@dataclass
class Replay:
    """One walking leg. The components sum to effort_min, in this order: level walking (L / pace),
    then the grade's share, then the surface's, then the cross slope's. On an infeasible path
    effort_min is infinite and the other totals (unknown_cells too) cover the steps before the failing one."""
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
    if grid.mask[cell] == BARRIER:
        return "barrier"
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
        if k and (cell[0] - cells[k - 1][0], cell[1] - cells[k - 1][1]) not in NEIGHBOURS:
            raise ValueError(f"cells {cells[k - 1]} and {cell} (path index {k}) are not 8-neighbours")
    out = Replay(feasible=True, cells=cells)

    def fail(step, reason):
        out.feasible, out.reason, out.failed_step, out.effort_min = False, reason, step, math.inf
        return out

    if blocked := _blocked(grid, cells[0]):
        return fail(None, f"start cell {cells[0]}: {blocked}")
    out.unknown_cells = int(grid.mask[cells[0]] == UNKNOWN)
    for k, (a, b) in enumerate(zip(cells, cells[1:])):
        if blocked := _blocked(grid, b):
            return fail(k, f"cell {b}: {blocked}")
        diagonal = a[0] != b[0] and a[1] != b[1]
        if diagonal and BARRIER in (grid.mask[a[0], b[1]], grid.mask[b[0], a[1]]):
            return fail(k, f"diagonal {a} -> {b} passes a barrier corner")
        horizontal = grid.cell_m * (math.sqrt(2) if diagonal else 1.)
        rise = float(grid.elevation[b]) - float(grid.elevation[a])
        grade = rise / horizontal
        if not effort.grade_feasible(grade, params):
            return fail(k, f"step {a} -> {b}: grade {grade:.1%} breaks the limit")
        cross = cross_slope(grid, a, b)
        step = effort.step_effort(horizontal, rise, cross, params.off_network_factor, params)
        level = math.hypot(horizontal, rise) / params.reference_pace_m_per_min
        graded = level * effort.grade_factor(grade)
        surfaced = graded * params.off_network_factor
        out.steps.append({"from": a, "to": b, "effort_min": step, "grade": grade, "cross_slope": cross})
        out.effort_min += step
        out.unknown_cells += int(grid.mask[b] == UNKNOWN)
        out.level_min += level
        out.grade_min += graded - level
        out.surface_min += surfaced - graded
        out.cross_slope_min += step - surfaced
        out.length_m += math.hypot(horizontal, rise)
        out.horizontal_m += horizontal
        out.ascent_m += max(rise, 0.)
        out.descent_m += max(-rise, 0.)
        out.max_uphill_grade = max(out.max_uphill_grade, grade)
        out.max_downhill_grade = max(out.max_downhill_grade, -grade)
        out.max_cross_slope = max(out.max_cross_slope, abs(cross))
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
    end, and the first point) on BARRIER and UNKNOWN cells are counted."""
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
    out.feasible = not (out.infeasible_pieces or out.barrier_samples)
    return out
