import math

import numpy as np
import pytest

from least_effort import effort, validation
from least_effort.contract import BARRIER, BRIDGE, UNKNOWN, EffortParams, Network, TerrainGrid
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


# --- replay_line: a polyline re-scored as a line ---

def centres(g, cells):
    return [g.centre(*c) for c in cells]


def test_line_on_flat_ground_costs_its_length():
    flat = grid(np.zeros((3, 101)))
    line = validation.replay_line(flat, [flat.centre(1, 0), flat.centre(1, 100)], params())  # one 1 km segment
    assert line.feasible and line.pieces == 100  # split into one-cell pieces
    assert line.effort_min == pytest.approx(18.75, rel=1e-12) and line.horizontal_m == pytest.approx(1000.)


def test_line_on_a_ramp_matches_the_step_effort_and_keeps_every_vertex():
    g = ramp(.1, cols=12, rows=5)
    zigzag = [(2, 0), (1, 1), (2, 2), (1, 3), (2, 4)]  # diagonal pieces, no cell between them
    line = validation.replay_line(g, centres(g, zigzag), params(), spacing_m=100)
    diagonal = CELL * math.sqrt(2)
    assert line.horizontal_m == pytest.approx(4 * diagonal)  # no corner cut
    assert line.effort_min == pytest.approx(4 * effort.step_effort(diagonal, CELL * .1, 0., 1.5, params()), rel=1e-9)
    assert line.ascent_m == pytest.approx(4.) and line.max_uphill_grade == pytest.approx(.1 / math.sqrt(2))


def test_line_cross_slope_is_the_surface_gradient_across_it():
    tilt = grid(np.tile((np.arange(5) * CELL * .3)[:, None], (1, 8)))  # rises 30% southwards
    line = validation.replay_line(tilt, [tilt.centre(2, 1), tilt.centre(2, 6)], params())
    assert line.max_cross_slope == pytest.approx(.3)
    assert line.effort_min == pytest.approx(5 * CELL / 80 * 1.5 * 1.15, rel=1e-9)  # the curve gives 1.15 at 30%


def test_line_counts_violations_and_goes_on():
    z = np.zeros((3, 12))
    z[:, 6:] = 30.  # a 300% step
    mask = np.zeros(z.shape, np.uint8)
    mask[1, 9] = BARRIER
    g = grid(z, mask)
    line = validation.replay_line(g, [g.centre(1, 0), g.centre(1, 11)], params())
    assert not line.feasible and line.infeasible_pieces == 1 and line.infeasible_m == pytest.approx(CELL)
    assert line.barrier_samples == 1 and line.pieces == 11
    assert line.effort_min == pytest.approx(10 * CELL / 80 * 1.5, rel=1e-9)  # the other ten pieces
    z[1, 3] = np.nan
    line = validation.replay_line(grid(z), [g.centre(1, 0), g.centre(1, 5)], params())
    assert line.infeasible_pieces == 2  # the two pieces ending at the missing height


def test_line_outside_the_grid_is_counted_not_scored():
    g = grid(np.zeros((3, 12)))
    line = validation.replay_line(g, [g.centre(1, 9), g.centre(1, 14)], params())
    assert not line.feasible and line.pieces == 5 and line.infeasible_pieces == 0
    assert line.outside_pieces == 3 and line.outside_m == pytest.approx(3 * CELL)
    assert line.horizontal_m == pytest.approx(2 * CELL)  # only the covered pieces are scored
    assert line.effort_min == pytest.approx(2 * CELL / 80 * 1.5, rel=1e-9)
    edge = validation.replay_line(g, [g.centre(1, 10), (12 * CELL, g.centre(1, 10)[1])], params())
    assert edge.feasible and edge.outside_pieces == 0  # the boundary itself is covered


def test_bilinear_gradient_points_uphill_in_x_and_y():
    rows, cols = np.indices((6, 6))
    x, y = cols * CELL, -rows * CELL  # rows run south
    g = grid(.2 * x + .1 * y)  # rises east and north
    z, gx, gy = validation._bilinear(g, *g.centre(2.3, 3.6))
    assert (gx, gy) == (pytest.approx(.2), pytest.approx(.1))
    diagonal = [g.centre(4, 1), g.centre(1, 4)]  # north-east
    line = validation.replay_line(g, diagonal, params())
    assert line.max_cross_slope == pytest.approx(abs(.1 - .2) / math.sqrt(2))  # gradient . left normal (-1, 1)/sqrt 2


# --- simplify: the straight lines a cell path could have taken ---

def test_simplify_straightens_a_staircase_on_open_ground():
    flat = grid(np.zeros((12, 12)))
    stairs = [(0, 0)] + [cell for k in range(10) for cell in ((k, k + 1), (k + 1, k + 1))]  # east, south, east, ...
    assert validation.simplify(flat, stairs, params()) == [0, len(stairs) - 1]


def test_simplify_keeps_a_corner_round_an_obstacle_and_stays_feasible():
    mask = np.zeros((11, 11), np.uint8)
    mask[2:9, 5] = BARRIER
    g = grid(np.zeros((11, 11)), mask)
    path = [(5, c) for c in range(0, 4)] + [(r, 4) for r in range(4, 0, -1)] + [(1, c) for c in range(5, 7)] \
        + [(r, 7) for r in range(2, 6)] + [(5, c) for c in range(8, 11)]
    assert validation.replay(g, path, params()).feasible
    vertices = validation.simplify(g, path, params())
    assert vertices[0] == 0 and vertices[-1] == len(path) - 1 and len(vertices) > 2
    for a, b in zip(vertices, vertices[1:]):
        assert validation.replay(g, [path[a]] + validation.line(path[a], path[b]), params()).feasible


# --- replay_walk: cells and a pedestrian network ---

def net(nodes, edges, z=None, surface=None, flags=None, sources=None, connectors=None):
    """A Network from hand-placed nodes (x, y) and edges; heights 0, good_road, no flags by default."""
    n = len(edges)
    return Network(np.array(nodes, float), np.array(edges), ["a", "b"], [0] * n if sources is None else sources,
                   np.zeros(len(nodes)) if z is None else z, [0] * n if surface is None else surface,
                   [0] * n if flags is None else flags, connectors)


# Row 1 of a flat 3 x 5 grid spans y -10..-20; a road along y = -13 with nodes on the column boundaries.
ROAD_NODES = [(3., -13.), (10., -13.), (20., -13.), (30., -13.)]
ROAD_EDGES = [(0, 1), (1, 2), (2, 3)]


def test_a_walk_on_cells_alone_replays_as_replay():
    g, p = ramp(.1), params()
    cells = east(1, 6)
    walk, plain = validation.replay_walk(g, None, cells, p), validation.replay(g, cells, p)
    assert walk.feasible and walk.effort_min == plain.effort_min and walk.length_m == plain.length_m
    assert [leg.on for leg in walk.legs] == ["terrain"] and walk.legs[0].cells == cells
    assert validation.replay_walk(g, None, [(1, 1)], p).legs == []


def test_connectors_and_edges_cost_their_geometry_and_split_into_legs():
    g, p = grid(np.zeros((3, 5))), params()
    road = net(ROAD_NODES, ROAD_EDGES, sources=[0, 0, 1])
    walk = validation.replay_walk(g, road, [(1, 0), 0, 1, 2, 3, (1, 2)], p)  # (1, 2)'s centre is (25, -15)
    assert walk.feasible and [leg.on for leg in walk.legs] == ["terrain", "network", "terrain"]
    connectors = math.hypot(2, 2) + math.hypot(5, 2)  # (5, -15) <-> (3, -13) and (30, -13) <-> (25, -15)
    assert walk.legs[0].effort_min + walk.legs[2].effort_min == pytest.approx(connectors / 80 * 1.5, rel=1e-12)
    assert walk.legs[1].effort_min == pytest.approx(27 / 80, rel=1e-12)
    assert walk.legs[1].sources == ["a", "b"] and walk.legs[1].surfaces == {"good_road": pytest.approx(27.)}
    assert walk.effort_min == pytest.approx(sum(leg.effort_min for leg in walk.legs), rel=1e-12)
    # A connector the network's list does not hold is judged by its geometry alone.
    assert len(road.connectors) == 0


def test_the_cheapest_feasible_edge_carries_the_walk_with_its_surface_factor():
    g, p = grid(np.zeros((3, 5))), params()
    parallel = net(ROAD_NODES[:2], [(0, 1), (1, 0)], surface=[3, 1])  # abandoned_road 1.25, maintained_trail 1.05
    walk = validation.replay_walk(g, parallel, [0, 1], p)
    assert walk.effort_min == pytest.approx(7 / 80 * 1.05, rel=1e-12)
    assert walk.legs[0].surfaces == {"maintained_trail": pytest.approx(7.)}
    steep = net(ROAD_NODES[:2], [(0, 1)], z=np.array([0., 3.5]))  # 50% over 7 m
    assert "grade" in validation.replay_walk(g, steep, [0, 1], p).reason
    assert "grade -50.0%" in validation.replay_walk(g, steep, [1, 0], p).reason
    gentle = net(ROAD_NODES[:2], [(0, 1)], z=np.array([0., .7]))  # 10%: dearer up than down
    up, down = (validation.replay_walk(g, gentle, s, p).effort_min for s in ([0, 1], [1, 0]))
    assert up > down > 0
    missing = net(ROAD_NODES[:2], [(0, 1)], z=np.array([0., np.nan]))
    assert "lacks elevation" in validation.replay_walk(g, missing, [0, 1], p).reason
    assert "no edge" in validation.replay_walk(g, net(ROAD_NODES[:3], [(0, 1), (1, 2)]), [0, 2], p).reason


def test_a_connector_needs_its_node_in_the_cell_on_an_ordinary_edge_there_and_a_standable_cell():
    p = params()
    road = net(ROAD_NODES, ROAD_EDGES)
    g = grid(np.zeros((3, 5)))
    fails = lambda g, network, states: validation.replay_walk(g, network, states, p).reason
    assert "does not lie in cell" in fails(g, road, [1, (2, 1)])  # node (10, -13) is not in row 2
    assert validation.replay_walk(g, road, [1, (1, 0)], p).feasible  # on the boundary: both cells are closed round it
    assert validation.replay_walk(g, road, [1, (1, 1)], p).feasible
    bridge = net(ROAD_NODES, ROAD_EDGES, flags=[0, BRIDGE, BRIDGE])
    assert "bridge or tunnel" in fails(g, bridge, [2, (1, 1)])  # node 2 touches bridge edges only
    assert validation.replay_walk(g, bridge, [1, (1, 0)], p).feasible  # node 1's edge to node 0 is ordinary
    wet = np.zeros((3, 5), np.uint8)
    wet[1, 1] = BARRIER
    assert "barrier" in fails(grid(np.zeros((3, 5)), wet), road, [1, (1, 1)])
    void = np.zeros((3, 5))
    void[1, 1] = np.nan
    assert "no elevation" in fails(grid(void), road, [1, (1, 1)])
    assert "lacks elevation" in fails(g, net(ROAD_NODES, ROAD_EDGES, z=np.array([0, np.nan, 0, 0])), [(1, 1), 1])
    high = np.zeros((3, 5))
    high[1, 1] = 5.  # 5 m over hypot(5, 2) m
    assert "grade" in fails(grid(high), road, [1, (1, 1)])
    centred = net([(15., -15.), (19., -15.)], [(0, 1)])
    assert "centre" in fails(g, centred, [0, (1, 1)])


def test_water_crossings_count_runs_of_ordinary_edges_over_barriers():
    p = params()
    mask = np.zeros((3, 5), np.uint8)
    mask[1, 1] = mask[1, 3] = BARRIER
    nodes = ROAD_NODES + [(40., -13.), (47., -13.)]
    edges = ROAD_EDGES + [(3, 4), (4, 5)]
    road = net(nodes, edges)
    walk = validation.replay_walk(grid(np.zeros((3, 5)), mask), road, list(range(6)), p)
    assert walk.legs[0].water_crossings == 2  # cells (1, 1) and (1, 3), with dry (1, 2) between
    mask[1, 2] = BARRIER
    walk = validation.replay_walk(grid(np.zeros((3, 5)), mask), road, list(range(6)), p)
    assert walk.legs[0].water_crossings == 1  # one run over three cells
    bridged = net(nodes, edges, flags=[0, BRIDGE, BRIDGE, BRIDGE, 0])
    assert validation.replay_walk(grid(np.zeros((3, 5)), mask), bridged, list(range(6)), p).legs[0].water_crossings == 0


def test_unknown_cells_are_counted_once_across_legs_and_malformed_walks_are_errors():
    p = params()
    mask = np.zeros((3, 5), np.uint8)
    mask[1, 0] = mask[1, 2] = UNKNOWN
    road = net(ROAD_NODES, ROAD_EDGES)
    walk = validation.replay_walk(grid(np.zeros((3, 5)), mask), road, [(1, 0), 0, 1, 2, 3, (1, 2), (1, 3)], p)
    assert walk.unknown_cells == 2 and [leg.unknown_cells for leg in walk.legs] == [1, 0, 1]
    g = grid(np.zeros((3, 5)))
    with pytest.raises(ValueError, match="not in the network"):
        validation.replay_walk(g, road, [(1, 0), 7], p)
    with pytest.raises(ValueError, match="not in the network"):
        validation.replay_walk(g, None, [(1, 0), 0], p)
    with pytest.raises(ValueError, match="outside"):
        validation.replay_walk(g, road, [(1, 0), (5, 0)], p)
    assert "8-neighbours" in validation.replay_walk(g, road, [(1, 0), (1, 2)], p).reason
