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


def cells_from_points(grid, points):
    """The 8-connected cells of a polyline of projected (x, y) points: each point's cell, joined to
    the next by Bresenham's line between cell centres; repeated cells are dropped."""
    cells = []
    for x, y in points:
        cell = grid.cell(x, y)
        if not _inside(grid, cell):
            raise ValueError(f"point ({x}, {y}) lies outside the grid")
        if not cells:
            cells.append(cell)
            continue
        (r0, c0), (r1, c1) = cells[-1], cell
        dr, dc = abs(r1 - r0), abs(c1 - c0)
        sr, sc = (1 if r1 > r0 else -1), (1 if c1 > c0 else -1)
        error, r, c = dc - dr, r0, c0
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
