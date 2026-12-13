import math

import numpy as np
import pytest

from least_effort import effort, validation
from least_effort.contract import BARRIER, UNKNOWN, EffortParams, TerrainGrid
from least_effort.settings import Settings

CELL = 10.


def grid(z, mask=None):
    z = np.asarray(z, np.float32)
    return TerrainGrid(z, np.zeros(z.shape, np.uint8) if mask is None else mask, CELL, 0., 0., "EPSG:3005")


def params(**effort):
    return EffortParams.from_settings(Settings.from_dict({"effort": effort}))


def ramp(grade, cols=6, rows=3):
    """Ground rising eastwards at grade."""
    return grid(np.tile(np.arange(cols) * CELL * grade, (rows, 1)))


def east(row, cols):
    return [(row, c) for c in range(cols)]


def test_flat_kilometre_walk_costs_twelve_and_a_half_minutes():
    flat = grid(np.zeros((3, 101)))
    r = validation.replay(flat, east(1, 101), params(off_network_factor=1))
    assert r.feasible and r.reason is None
    assert r.effort_min == pytest.approx(12.5, rel=1e-12)
    assert (r.length_m, r.horizontal_m, r.ascent_m, r.descent_m) == pytest.approx((1000., 1000., 0., 0.))
    r = validation.replay(flat, east(1, 101), params())  # off-network (open forest) 1.5
    assert r.effort_min == pytest.approx(18.75, rel=1e-12)
    assert (r.level_min, r.grade_min, r.surface_min, r.cross_slope_min) == pytest.approx((12.5, 0., 6.25, 0.), abs=1e-9)


def test_uphill_costs_more_than_the_same_path_downhill():
    up = validation.replay(ramp(0.1), east(1, 6), params())
    down = validation.replay(ramp(0.1), east(1, 6)[::-1], params())
    assert up.effort_min > down.effort_min > 0
    assert (up.ascent_m, up.descent_m, down.ascent_m, down.descent_m) == pytest.approx((5., 0., 0., 5.), abs=1e-4)
    assert up.max_uphill_grade == pytest.approx(0.1, rel=1e-5) and down.max_downhill_grade == pytest.approx(0.1, rel=1e-5)
    rise = float(np.float32(CELL * 0.1))  # one cell's rise as stored (float32)
    step = math.hypot(CELL, rise) / 80 * effort.minetti(rise / CELL) / 3.6 * 1.5
    assert up.effort_min == pytest.approx(5 * step, rel=1e-6) and up.length_m == pytest.approx(5 * math.hypot(CELL, rise))


def test_a_steep_descent_costs_more_than_a_moderate_one():
    steep = validation.replay(ramp(0.4), east(1, 6)[::-1], params())
    moderate = validation.replay(ramp(0.15), east(1, 6)[::-1], params())
    level = validation.replay(ramp(0.), east(1, 6), params())
    assert moderate.effort_min < level.effort_min < steep.effort_min


def test_a_step_over_the_grade_limit_is_infeasible():
    r = validation.replay(ramp(0.5), east(1, 6), params())  # limits 45%
    assert not r.feasible and r.effort_min == math.inf
    assert r.failed_step == 0 and "grade" in r.reason
    assert validation.replay(ramp(0.44), east(1, 6), params()).feasible


def test_a_diagonal_through_a_barrier_corner_is_rejected():
    mask = np.zeros((2, 2), np.uint8)
    open_ = validation.replay(grid(np.zeros((2, 2)), mask), [(1, 0), (0, 1)], params())
    assert open_.feasible and open_.horizontal_m == pytest.approx(CELL * math.sqrt(2))
    for corner in ((0, 0), (1, 1)):
        mask = np.zeros((2, 2), np.uint8)
        mask[corner] = BARRIER
        r = validation.replay(grid(np.zeros((2, 2)), mask), [(1, 0), (0, 1)], params())
        assert not r.feasible and "corner" in r.reason and r.failed_step == 0
    detour = validation.replay(grid(np.zeros((2, 2)), mask), [(1, 0), (0, 0), (0, 1)], params())
    assert detour.feasible  # (1, 1) is the barrier; the orthogonal steps avoid it


def test_barrier_and_missing_elevation_cells_are_infeasible_and_unknown_cells_are_counted():
    mask = np.zeros((1, 4), np.uint8)
    mask[0, 2] = BARRIER
    r = validation.replay(grid(np.zeros((1, 4)), mask), east(0, 4), params())
    assert not r.feasible and r.failed_step == 1 and "barrier" in r.reason
    assert r.horizontal_m == pytest.approx(CELL)  # the step before the failure
    z = np.zeros((1, 4))
    z[0, 0] = np.nan
    r = validation.replay(grid(z), east(0, 4), params())
    assert not r.feasible and r.failed_step is None and "no elevation" in r.reason
    mask = np.zeros((1, 4), np.uint8)
    mask[0, 1:3] = UNKNOWN
    r = validation.replay(grid(np.zeros((1, 4)), mask), east(0, 4), params())
    assert r.feasible and r.unknown_cells == 2 and type(r.unknown_cells) is int
    mask[0, 3] = BARRIER
    r = validation.replay(grid(np.zeros((1, 5)), np.c_[mask, [[UNKNOWN]]]), east(0, 5), params())
    assert not r.feasible and r.unknown_cells == 2  # the unknown cell past the barrier is not reached


def test_cross_slope_of_every_direction_on_a_plane():
    # z = 0.3 x + 0.2 y (x east, y north; rows run south), so the cross slope of a step along
    # (east, north) = (dc, -dr) is |0.3 dr + 0.2 dc| / |(dr, dc)|, at the edges (one-sided) too.
    rows, cols = np.mgrid[0:4, 0:4]
    plane = grid(0.3 * cols * CELL - 0.2 * rows * CELL)
    for a in [(r, c) for r in range(4) for c in range(4)]:
        for dr, dc in validation.NEIGHBOURS:
            b = (a[0] + dr, a[1] + dc)
            if 0 <= b[0] < 4 and 0 <= b[1] < 4:
                expected = abs(0.3 * dr + 0.2 * dc) / math.hypot(dr, dc)
                assert abs(validation.cross_slope(plane, a, b)) == pytest.approx(expected, abs=1e-6), (a, b)


def test_a_side_with_a_cell_missing_falls_back_to_the_step_midpoint():
    rows, cols = np.mgrid[0:3, 0:3]
    z = 0.3 * cols * CELL - 0.2 * rows * CELL  # plane: along grade 0.3 east, cross slope 0.2
    z[0, 1] = np.nan  # one of the north side's two cells of the step (1, 0) -> (1, 1)
    assert abs(validation.cross_slope(grid(z), (1, 0), (1, 1))) == pytest.approx(0.2, abs=1e-6)


def test_a_traverse_pays_the_cross_slope_factor_and_components_sum_to_the_effort():
    side = grid(np.repeat((np.arange(4) * CELL * 0.4)[:, None], 6, axis=1))  # 40% cross slope, level along rows
    r = validation.replay(side, east(1, 6), params())
    assert r.max_cross_slope == pytest.approx(0.4, rel=1e-6)
    assert r.effort_min == pytest.approx(5 * CELL / 80 * 1.5 * 1.325)  # curve 30:1.15 .. 50:1.5
    sloped = validation.replay(ramp(0.2, rows=4), [(1, 0), (2, 1), (2, 2), (1, 3), (0, 3)], params())
    total = sloped.level_min + sloped.grade_min + sloped.surface_min + sloped.cross_slope_min
    assert total == pytest.approx(sloped.effort_min, rel=1e-12)
    assert sum(s["effort_min"] for s in sloped.steps) == pytest.approx(sloped.effort_min, rel=1e-12)


def test_malformed_paths_are_errors():
    flat = grid(np.zeros((3, 3)))
    with pytest.raises(ValueError, match="8-neighbours"):
        validation.replay(flat, [(0, 0), (0, 2)], params())
    with pytest.raises(ValueError, match="8-neighbours"):
        validation.replay(flat, [(0, 0), (0, 0)], params())
    with pytest.raises(ValueError, match="outside"):
        validation.replay(flat, [(0, 0), (-1, 0)], params())
    with pytest.raises(ValueError):
        validation.replay(flat, [], params())
    assert validation.replay(flat, [(1, 1)], params()).effort_min == 0


def test_points_become_an_8_connected_cell_path():
    g = grid(np.zeros((10, 10)))
    centre = lambda r, c: g.centre(r, c)
    cells = validation.cells_from_points(g, [centre(0, 0), centre(0, 0), centre(3, 7), centre(9, 7)])
    assert cells[0] == (0, 0) and cells[-1] == (9, 7) and (3, 7) in cells
    assert len(set(cells)) == len(cells)
    assert all((b[0] - a[0], b[1] - a[1]) in validation.NEIGHBOURS for a, b in zip(cells, cells[1:]))
    assert len(cells) == 1 + 7 + 6  # max(|dr|, |dc|) steps per segment
    assert cells[:8] == [(round(3 * c / 7), c) for c in range(8)]  # nearest cells to the line (0, 0) -> (3, 7)
    with pytest.raises(ValueError, match="outside"):
        validation.cells_from_points(g, [centre(0, 0), (-5., 0.)])
