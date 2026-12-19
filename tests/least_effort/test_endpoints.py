"""endpoints (completion plan A2): the requested points join their cell, mapped lines within endpoint_join_m and
each other by checked straight walks (no barrier, no missing elevation, no corner between barriers, grades within
the limits, never onto a bridge or into a tunnel), and the car starts where such a walk from the origin reaches a
road. Each walk is checked again by the replay (validation.replay_prefix / replay_access), which shares no code
with the builder."""
import math

import numpy as np
import pytest
from fixtures import JOURNEY_FIXTURES, grid, journey_drive, road_line

from least_effort import endpoints, network, validation
from least_effort import vehicle as vehicles
from least_effort.contract import APPROACH, ASSUMED_BRIDGE, BARRIER, BRIDGE, UNKNOWN, EffortParams
from least_effort.settings import Effort, Settings

JOIN_M = 10.


def params():
    return EffortParams.from_settings(Settings())


def flat(rows=10, cols=10, mask=None):
    return grid(np.zeros((rows, cols)), mask)


def per_m():
    p = params()
    return p.off_network_factor / p.reference_pace_m_per_min


# --- The straight walk ---

def test_a_straight_walk_is_split_at_cell_boundaries_and_costed_off_the_network():
    g = flat()
    walk = endpoints.approach(g, (12., -12.), (37., -12.), params())
    assert [tuple(p) for p in walk.points] == [(12., -12.), (20., -12.), (30., -12.), (37., -12.)]
    assert walk.cells == [(1, 1), (1, 2), (1, 3)] and walk.effort_min == pytest.approx(25 * per_m())
    replayed = validation.replay_straight(g, None, (12., -12.), (37., -12.), params())
    assert replayed.feasible and replayed.effort_min == pytest.approx(walk.effort_min, rel=1e-12)


@pytest.mark.parametrize("why, change, end", [
    ("barrier", lambda g: g.mask.__setitem__((1, 2), BARRIER), (37., -12.)),
    ("no elevation", lambda g: g.elevation.__setitem__((1, 2), np.nan), (37., -12.)),
    ("corner", lambda g: g.mask.__setitem__((1, 2), BARRIER), (25., -25.)),  # through the corner beside (1, 2)
    ("grade", lambda g: g.elevation.__setitem__((slice(None), slice(3, None)), 20.), (37., -12.)),
    ("outside", lambda g: None, (-5., -12.)),
])
def test_a_straight_walk_is_refused_where_a_grid_step_would_be(why, change, end):
    g = flat()
    change(g)
    walk = endpoints.approach(g, (15., -15.), end, params())
    assert isinstance(walk, str) and why in walk
    assert not validation.replay_straight(g, None, (15., -15.), end, params()).feasible


def test_unknown_cells_are_crossed_and_counted():
    g = flat()
    g.mask[1, 2] = UNKNOWN
    walk = endpoints.approach(g, (12., -12.), (37., -12.), params())
    assert walk.unknown == [(1, 2)]
    assert validation.replay_straight(g, None, (12., -12.), (37., -12.), params()).unknown_cells == 1


# --- The destination ---

def test_a_destination_on_a_cell_centre_without_a_line_nearby_is_that_cell():
    case = JOURNEY_FIXTURES["competing"]()
    prepared = endpoints.prepare(case.grid, params(), case.ped, case.vehicle, case.origin, case.destination,
                                 case.drive, JOIN_M)
    assert prepared.goal == (5, 110) and prepared.network is not None and len(prepared.network.nodes) == len(case.ped.nodes)
    assert [(s.state, s.access, s.path) for s in prepared.seeds] == [((14, 1), 0., [])]  # the origin: its cell


def test_a_destination_joins_every_line_within_reach_but_no_bridge():
    g = flat(10, 20)
    lines = [network.Line("near", np.array([[0., -52.], [200., -52.]]), 0),
             network.Line("far", np.array([[0., -58.], [200., -58.]]), 0),
             network.Line("deck", np.array([[0., -47.], [200., -47.]]), 0, bridge=True),
             network.Line("out", np.array([[0., -75.], [200., -75.]]), 0)]
    ped = network.build(lines, g, 30)
    prepared = endpoints.prepare(g, params(), ped, None, (12., -12.), (103., -56.), journey_drive(enabled=False), JOIN_M)
    joins = {j["line"]: j for j in prepared.endpoints["destination_joins"]}
    assert joins.keys() == {"near", "far", "deck"}  # "out" is 19 m away
    assert joins["near"]["status"] == joins["far"]["status"] == "joined" and "bridge" in joins["deck"]["status"]
    net = prepared.network
    goal = prepared.goal
    assert isinstance(goal, int) and tuple(net.nodes[goal]) == (103., -56.)
    approach = net.edges[net.edge_flags & APPROACH != 0]
    on_lines = [e for e in approach.tolist() if goal in e and any(net.nodes[n][1] in (-52., -58.) for n in e)]
    # one edge to each line (neither crosses a cell boundary), walked from the line to the destination
    assert sorted(tuple(net.nodes[a]) for a, b in on_lines) == [(103., -58.), (103., -52.)]
    assert [tuple(c) for c in net.connectors if c[0] == goal] == [(goal, 5, 10)]
    # and a walk from each neighbouring cell's centre, its first piece a connector to that cell
    cell_joins = prepared.endpoints["destination_cell_joins"]
    assert len(cell_joins) == 8 and all(j["status"] == "joined" for j in cell_joins)
    assert {tuple(c[1:]) for c in net.connectors} >= {tuple(j["cell"]) for j in cell_joins}


def test_a_destination_on_a_bridge_is_reached_along_it_only():
    g = flat(10, 20)
    deck = network.Line("deck", np.array([[0., -47.], [200., -47.]]), 0, bridge=True)
    ped = network.build([deck, network.Line("near", np.array([[0., -52.], [200., -52.]]), 0)], g, 30)
    prepared = endpoints.prepare(g, params(), ped, None, (12., -12.), (103., -47.), journey_drive(enabled=False), JOIN_M)
    net = prepared.network
    assert not (net.edge_flags & APPROACH).any() and not (net.connectors[:, 0] == prepared.goal).any()
    assert all("on a bridge" in j["status"] for j in prepared.endpoints["destination_joins"])


def test_a_destination_on_steep_ground_is_also_walked_to_from_the_neighbouring_cells():
    """A 60% slope rising east: the destination 0.3 m east of its cell's centre is out of reach from that centre
    (60% up) but level with the centres north and south of it."""
    g = grid(np.tile(np.arange(20) * 10. * .6 + 3., (10, 1)))
    prepared = endpoints.prepare(g, params(), None, None, (12., -12.), (105.3, -55.), journey_drive(enabled=False),
                                 JOIN_M)
    assert "grade" in endpoints.approach(g, (105., -55.), (105.3, -55.), params())
    status = {tuple(j["cell"]): j["status"] for j in prepared.endpoints["destination_cell_joins"]}
    assert status[(4, 10)] == status[(6, 10)] == "joined"
    assert "grade" in status[(5, 9)] and "grade" in status[(5, 11)]  # 60% up and down; diagonals about 42%
    net = prepared.network
    for row in (4, 6):  # the connector from the cell, then approach edges to the destination
        (node,) = [c[0] for c in net.connectors if (c[1], c[2]) == (row, 10)]
        assert tuple(net.nodes[node]) == pytest.approx((105.15, -50. if row == 4 else -60.))
        assert [prepared.goal, node] in net.edges.tolist() or [node, prepared.goal] in net.edges.tolist()
    # the origin the same way: its own cell refused, its neighbours to the north and south not
    seeds = endpoints.prepare(g, params(), None, None, (105.3, -55.), (12., -12.), journey_drive(enabled=False),
                              JOIN_M).seeds
    assert {s.state for s in seeds} >= {(4, 10), (6, 10)} and (5, 10) not in {s.state for s in seeds}
    for seed in seeds:
        replay = validation.replay_prefix(g, None, (105.3, -55.), seed.path, seed.state, params())
        assert replay.feasible and replay.effort_min == pytest.approx(seed.access, rel=1e-12)


def test_a_destination_on_a_junction_joins_both_lines():
    g = flat(10, 10)
    lines = [network.Line("a", np.array([[0., -45.], [45., -45.]]), 0),
             network.Line("b", np.array([[45., -45.], [45., -100.]]), 0)]
    prepared = endpoints.prepare(g, params(), network.build(lines, g, 30), None, (12., -82.), (45., -45.),
                                 journey_drive(enabled=False), JOIN_M)
    assert [j["status"] for j in prepared.endpoints["destination_joins"]] == ["on the line", "joined"]
    assert not (prepared.network.edges[:, 0] == prepared.network.edges[:, 1]).any()


def test_a_destination_join_is_judged_walking_towards_it():
    """The line 1.2 m above the destination 4 m away: 30% down towards it, past a 10% downhill limit."""
    g = grid(np.repeat((np.arange(10) * 10. + 5.)[:, None] * -.3, 20, axis=1))  # falls southwards
    steep_down = EffortParams.from_settings(Settings(effort=Effort(max_downhill_grade_pct=10.)))
    ped = network.build([network.Line("line", np.array([[0., -52.], [200., -52.]]), 0)], g, 30)
    prepared = endpoints.prepare(g, steep_down, ped, None, (12., -12.), (103., -56.), journey_drive(enabled=False),
                                 JOIN_M)
    (join,) = prepared.endpoints["destination_joins"]
    assert join["status"].startswith("not joined: grade")
    assert not isinstance(endpoints.approach(g, (103., -56.), (103., -52.), steep_down), str)  # the other way is


def test_a_near_origin_does_not_walk_onto_a_destination_on_a_bridge():
    g = flat(10, 20)
    deck = network.Line("deck", np.array([[0., -47.], [200., -47.]]), 0, bridge=True)
    ped = network.build([deck], g, 30)
    prepared = endpoints.prepare(g, params(), ped, None, (103., -53.), (103., -47.), journey_drive(enabled=False), JOIN_M)
    assert not any(seed.state == prepared.goal and not seed.path for seed in prepared.seeds)
    assert validation.replay_prefix(g, prepared.network, (103., -53.), [], prepared.goal, params()).feasible is False


# --- The origin ---

def test_the_origin_leaves_by_its_cell_by_lines_within_reach_and_straight_to_a_near_destination():
    g = flat(10, 20)
    ped = network.build([network.Line("near", np.array([[0., -52.], [200., -52.]]), 0)], g, 30)
    prepared = endpoints.prepare(g, params(), ped, None, (101., -57.), (108., -58.), journey_drive(enabled=False), JOIN_M)
    by_state = {}
    for seed in prepared.seeds:
        by_state.setdefault(seed.state if isinstance(seed.state, tuple) else "node", []).append(seed)
    assert (5, 10) in by_state  # its cell
    assert prepared.goal in {s.state for s in prepared.seeds}  # the destination, 7 m away
    direct = next(s for s in prepared.seeds if s.state == prepared.goal)
    assert direct.access == pytest.approx(math.hypot(7, 1) * per_m()) and direct.path == []
    along = [s for s in prepared.seeds if isinstance(s.state, int) and s.path]  # by the line: foot, then along it
    assert along and all(s.path == [(101., -52.)] for s in along)
    for seed in prepared.seeds:
        replay = validation.replay_prefix(g, prepared.network, (101., -57.), seed.path, seed.state, params())
        assert replay.feasible and replay.effort_min == pytest.approx(seed.access, rel=1e-12, abs=1e-15)


def test_the_origin_on_a_barrier_cell_leaves_by_the_line_it_stands_on():
    mask = np.zeros((10, 20), np.uint8)
    mask[5, :] = BARRIER
    g = flat(10, 20, mask)
    ped = network.build([network.Line("shore", np.array([[0., -55.], [200., -55.]]), 1)], g, 30)
    prepared = endpoints.prepare(g, params(), ped, None, (101., -55.), (15., -15.), journey_drive(enabled=False), JOIN_M)
    assert prepared.seeds and all(isinstance(s.state, int) for s in prepared.seeds)  # not the closed cell
    assert prepared.endpoints["origin_joins"][0]["status"] == "on the line"


def test_an_origin_on_a_cell_centre_but_on_a_line_at_another_height_walks_from_that_height():
    """A 10 m knoll at cell (5, 5); the line's height at its centre is smoothed below the DEM's, so the origin
    standing on the line there does not stand on the cell: no change of height without moving."""
    z = np.zeros((10, 10))
    z[5, 5] = 10.
    g = grid(z)
    ped = network.build([network.Line("line", np.array([[0., -55.], [55., -55.], [100., -55.]]), 0)], g, 30)
    prepared = endpoints.prepare(g, params(), ped, None, (55., -55.), (15., -15.), journey_drive(enabled=False), JOIN_M)
    on_line = endpoints.point_height(g, prepared.network, (55., -55.))
    assert abs(on_line - 10.) > 1.
    assert (5, 5) not in {seed.state for seed in prepared.seeds}
    assert "without horizontal length" in endpoints.approach(g, (55., -55.), (55., -55.), params(), on_line, 10.)
    assert validation.replay_prefix(g, prepared.network, (55., -55.), [], (5, 5), params()).feasible is False
    for seed in prepared.seeds:
        replay = validation.replay_prefix(g, prepared.network, (55., -55.), seed.path, seed.state, params())
        assert replay.feasible and replay.effort_min == pytest.approx(seed.access, rel=1e-12, abs=1e-15)


# --- The car's start ---

def _origin_case(lines, mask=None, origin=(55., -45.)):
    g = flat(20, 20, mask)
    ped = network.build([network.Line(line.source_id, line.points, 0) for line in lines], g, 30)
    built, _ = vehicles.build(lines, (-1e4, -1e4, 1e4, 1e4), g, ped)
    return g, ped, built, origin


def test_the_car_starts_on_the_nearest_road_the_origin_can_walk_to():
    """A river (row 5) between the origin and road A (18 m away); road B 30 m away on the origin's side."""
    mask = np.zeros((20, 20), np.uint8)
    mask[5, :] = BARRIER
    lines = [road_line("dra:A", [(0, -63), (200, -63)]), road_line("dra:B", [(0, -15), (200, -15)])]
    g, ped, built, origin = _origin_case(lines, mask)
    prepared = endpoints.prepare(g, params(), ped, built, origin, (155., -15.), journey_drive(), JOIN_M)
    e = prepared.endpoints
    assert (e["vehicle_access"], e["origin_road"], e["car_start"]) == ("road", "dra:B", [55., -15.])
    tried = [(t["road"], "barrier" in t["status"]) for t in e["car_tried"]]  # A is cut at every cell boundary
    assert tried[-1] == ("dra:B", False) and set(tried[:-1]) == {("dra:A", True)}
    assert [t["distance_m"] for t in e["car_tried"]] == sorted(t["distance_m"] for t in e["car_tried"])
    # the straight walk with a vertex at each cell boundary it crosses (B2: a height at each)
    walked = prepared.access.coordinates
    assert walked[0] == origin and walked[-1] == (55., -15.) and {x for x, _ in walked} == {55.}
    assert len(prepared.access.elevations) == len(walked) and prepared.access.length_m == pytest.approx(30.)
    replay = validation.replay_access(g, prepared.network, origin, prepared.vehicle.nodes[prepared.start], params())
    assert replay.feasible and replay.effort_min == pytest.approx(prepared.access_min, rel=1e-12)


def test_another_stretch_of_the_same_road_counts_as_the_next_road():
    """Road U runs 18 m south of the origin beyond a river (row 5), then turns north over it to pass 35 m east of
    the origin."""
    mask = np.zeros((20, 20), np.uint8)
    mask[5, :] = BARRIER
    lines = [road_line("dra:U", [(0, -63), (90, -63), (90, 0)])]
    g, ped, built, origin = _origin_case(lines, mask)
    prepared = endpoints.prepare(g, params(), ped, built, origin, (155., -15.), journey_drive(), JOIN_M)
    assert prepared.endpoints["origin_road"] == "dra:U" and prepared.endpoints["car_start"] == [90., -45.]


def test_no_reachable_road_means_no_driving_and_says_why():
    mask = np.zeros((20, 20), np.uint8)
    mask[5, :] = BARRIER
    g, ped, built, origin = _origin_case([road_line("dra:A", [(0, -63), (200, -63)])], mask)
    prepared = endpoints.prepare(g, params(), ped, built, origin, (155., -15.), journey_drive(), JOIN_M)
    assert prepared.start is None and prepared.endpoints["vehicle_access"] == "no_access"
    assert "dra:A" in prepared.endpoints["vehicle_note"] and "barrier" in prepared.endpoints["vehicle_note"]


def test_the_car_never_starts_on_a_bridge():
    lines = [road_line("dra:deck", [(0, -50), (200, -50)], kind="bridge"), road_line("dra:B", [(0, -15), (200, -15)])]
    g, ped, built, origin = _origin_case(lines)
    prepared = endpoints.prepare(g, params(), ped, built, origin, (155., -15.), journey_drive(), JOIN_M)
    assert prepared.endpoints["origin_road"] == "dra:B"
    assert any(t["road"] == "dra:deck" and "bridge" in t["status"] for t in prepared.endpoints["car_tried"])


def test_the_car_never_starts_from_an_origin_on_a_bridge():
    """The origin on a footbridge; road B 30 m away over open ground."""
    road = road_line("dra:B", [(0, -15), (200, -15)])
    g = flat(20, 20)
    ped = network.build([network.Line("osm:way:1", np.array([[0., -45.], [200., -45.]]), 1, bridge=True),
                         network.Line("dra:B", road.points, 0)], g, 30)
    built, _ = vehicles.build([road], (-1e4, -1e4, 1e4, 1e4), g, ped)
    prepared = endpoints.prepare(g, params(), ped, built, (55., -45.), (155., -15.), journey_drive(), JOIN_M)
    assert prepared.start is None and prepared.endpoints["vehicle_access"] == "no_access"
    assert "stands on a bridge" in prepared.endpoints["vehicle_note"]
    assert not validation.replay_access(g, prepared.network, (55., -45.), (55., -15.), params()).feasible


def test_a_named_origin_road_is_tried_alone():
    lines = [road_line("dra:A", [(0, -50), (200, -50)]), road_line("dra:B", [(0, -15), (200, -15)])]
    g, ped, built, origin = _origin_case(lines)
    prepared = endpoints.prepare(g, params(), ped, built, origin, (155., -15.), journey_drive(), JOIN_M,
                                 origin_road_id="dra:B")
    assert prepared.endpoints["origin_road"] == "dra:B"


def test_flags_mark_approach_edges():
    assert APPROACH not in (BRIDGE, ASSUMED_BRIDGE) and APPROACH & (BRIDGE | ASSUMED_BRIDGE) == 0
