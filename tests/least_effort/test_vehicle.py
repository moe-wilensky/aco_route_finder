import math
import sys

import numpy as np
import pytest

import reference
from fixtures import (VEHICLE_FIXTURES, access_policies, competing_drives, drive_params, gate_on_the_main_road,
                      junction_budget, one_way,
                      origin_snap, osm_transfer, parking_classes, vertex_at, vertices_at)
from least_effort import engine, network, validation, vehicle
from least_effort.contract import (BRIDGE, DIRECTION_ASSUMED, GATE_UNKNOWN, PARKING_CONFIRMED, PARKING_UNCERTAIN,
                                   ROAD_CLASSES, ROAD_SURFACES, TUNNEL, UNCERTAIN, DriveParams, Network,
                                   VehicleNetwork)
from least_effort.settings import Settings
from least_effort.vehicle import barrier_state, classify_dra_vehicle, way_access, way_oneway

POLICIES = ("primary", "conservative")


def native():
    return pytest.importorskip("least_effort_native")


# --- Classification (the user's table, 2026-12-14) ---

@pytest.mark.parametrize("kind, cls, surface, access, expected", [
    ("road", "highway", "paved", "", ("highway", "paved", False, False)),
    ("road", "arterial", "loose", "", ("arterial", "loose", False, False)),
    ("road", "local", "paved", "", ("local", "paved", False, True)),
    ("road", "resource", "loose", "", ("resource", "loose", False, True)),
    ("road", "resource", "rough", "", ("resource", "rough", True, True)),
    ("road", "resource", "seasonal", "", ("resource", "poor", True, True)),
    ("road", "local", "overgrown", "", ("local", "poor", True, True)),
    ("road", "local", "unknown", "", ("local", "poor", True, True)),
    ("road", "recreation", "paved", "", ("recreation", "paved", True, True)),
    ("road", "unclassified", "paved", "", ("unknown", "paved", True, True)),
    ("road", "unknown", "loose", "", ("unknown", "loose", True, True)),
    ("road", "ramp", "paved", "", ("ramp", "paved", False, True)),
    ("road", "lane", "paved", "", ("lane", "paved", False, True)),
    ("road", "service", "loose", "", ("service", "loose", False, True)),
    ("road", "alleyway", "loose", "", ("lane", "loose", False, True)),  # the user's choice: as lane
    ("road", "yield", "paved", "", ("lane", "paved", False, True)),
    ("bridge", "local", "paved", "", ("local", "paved", False, False)),
    ("tunnel", "highway", "paved", "", ("highway", "paved", False, False)),
])
def test_drivable_dra_classes(kind, cls, surface, access, expected):
    k = classify_dra_vehicle(kind, cls, surface, access)
    assert (ROAD_CLASSES[k.road_class], ROAD_SURFACES[k.surface], k.uncertain, k.stop_ok) == expected
    assert (k.bridge, k.tunnel) == (kind == "bridge", kind == "tunnel")


@pytest.mark.parametrize("kind, cls, surface, access", [
    *[("road", cls, "paved", "") for cls in ("driveway", "strata", "restricted", "trail", "skid", "water", "ferry",
                                             "runway", "pedestrian")],
    ("virtual", "local", "rough", ""), ("trail", "trail", "paved", ""), ("virtual", "ferry", "boat", ""),
    ("road", "local", "boat", ""), ("road", "local", "closed", ""),
    *[("road", "local", "paved", access) for access in ("restricted", "closed", "private", "Private")],
])
def test_undrivable_dra_lines(kind, cls, surface, access):
    assert classify_dra_vehicle(kind, cls, surface, access) is None


@pytest.mark.parametrize("tags, state", [
    ({"barrier": "gate"}, "unknown"), ({"barrier": "lift_gate", "access": "yes"}, "open"),
    ({"barrier": "gate", "access": "permissive"}, "open"), ({"barrier": "gate", "access": "no"}, "closed"),
    ({"barrier": "swing_gate", "access": "private"}, "closed"), ({"barrier": "gate", "locked": "yes"}, "closed"),
    ({"barrier": "gate", "access": "no", "motor_vehicle": "yes"}, "open"),
    ({"barrier": "gate", "motor_vehicle": "no"}, "closed"), ({"barrier": "chain", "access": "destination"}, "unknown"),
    ({"barrier": "bollard"}, "closed"), ({"barrier": "block"}, "closed"), ({"barrier": "stile"}, "closed"),
    ({"barrier": "bollard", "motor_vehicle": "yes"}, "open"),
    ({"barrier": "cattle_grid"}, None), ({"barrier": "toll_booth"}, None), ({"barrier": "height_restrictor"}, None),
])
def test_barrier_states(tags, state):
    assert barrier_state(tags) == state


def test_way_access_and_oneway():
    assert way_access({"access": "private"}) == "denied" and way_access({"motor_vehicle": "no"}) == "denied"
    assert way_access({"access": "no", "motor_vehicle": "yes"}) is None
    for value in ("destination", "permit", "forestry", "agricultural", "delivery", "customers"):
        assert way_access({"access": value}) == "uncertain"
    assert way_access({}) is None and way_access({"access": "yes"}) is None
    assert way_oneway({"oneway": "yes"}) == "forward" and way_oneway({"oneway": "-1"}) == "backward"
    assert way_oneway({}) == "both" and way_oneway({"oneway": "no", "highway": "motorway"}) == "both"
    assert way_oneway({"highway": "motorway"}) == "forward" and way_oneway({"junction": "roundabout"}) == "forward"


def _line(source, points, cls="local", surface="paved"):
    return vehicle.RoadLine(source, np.asarray(points, float), classify_dra_vehicle("road", cls, surface))


def _edges_of(v, source):
    return [tuple(v.edges[e]) for e in np.flatnonzero(v.edge_sources == v.source_ids.index(source))]


def test_matched_osm_access_and_4wd_only_change_the_road():
    lines = [_line("dra:a", [(0, 0), (500, 0)]), _line("dra:b", [(0, 100), (500, 100)]),
             _line("dra:c", [(0, 200), (500, 200)], "resource", "loose")]
    osm = vehicle.OsmData([vehicle.OsmWay(np.array([(0., 0), (500, 0)]), {"access": "private"}),
                           vehicle.OsmWay(np.array([(0., 100), (500, 100)]), {"access": "forestry"}),
                           vehicle.OsmWay(np.array([(0., 200), (500, 200)]), {"4wd_only": "yes"})])
    built, counts = vehicle.build(lines, (-1e4, -1e4, 1e4, 1e4), _far(), None, osm)
    assert "dra:a" not in built.source_ids  # access private: not drivable
    b = built.edge_sources == built.source_ids.index("dra:b")
    c = built.edge_sources == built.source_ids.index("dra:c")
    assert np.all(built.edge_flags[b] & UNCERTAIN) and np.all(built.edge_surface[b] == ROAD_SURFACES.index("paved"))
    # 4wd_only counts as a rough surface (the user's choice): rough speed and effort, uncertain.
    assert np.all(built.edge_flags[c] & UNCERTAIN) and np.all(built.edge_surface[c] == ROAD_SURFACES.index("rough"))
    assert not np.any(built.edge_flags & DIRECTION_ASSUMED)
    assert counts["denied_lines"] == counts["uncertain_access_lines"] == counts["rough_4wd_lines"] == 1


def test_a_line_takes_osm_attributes_only_from_one_way_that_follows_it():
    """The line is split between two OSM ways: 0-550 m one-way and private, 550-1000 m untagged. Neither covers
    80% of it, so it keeps the DRA defaults (two-way, assumed); a way over 900 m of it gives its tags."""
    line = [_line("dra:r", [(0, 0), (1000, 0)])]
    split = vehicle.OsmData([vehicle.OsmWay(np.array([(0., 0), (550, 0)]), {"oneway": "yes", "access": "private"}),
                             vehicle.OsmWay(np.array([(550., 0), (1000, 0)]), {})])
    built, counts = vehicle.build(line, (-1e4, -1e4, 1e4, 1e4), _far(), None, split)
    assert built.source_ids == ["dra:r"] and len(built.edges) == 2 and counts["lines_matched"] == 0
    assert np.all(built.edge_flags & DIRECTION_ASSUMED)
    long_ = vehicle.OsmData([vehicle.OsmWay(np.array([(0., 0), (900, 0)]), {"oneway": "yes"}),
                             vehicle.OsmWay(np.array([(900., 0), (1000, 0)]), {})])
    built, counts = vehicle.build(line, (-1e4, -1e4, 1e4, 1e4), _far(), None, long_)
    assert len(built.edges) == 1 and counts["lines_matched"] == 1 and not np.any(built.edge_flags & DIRECTION_ASSUMED)


def test_items_with_one_foot_share_a_vertex():
    """Two parking points either side of a road and an unknown gate, all with the foot (500, 0): one vertex
    there (and the gate's twin), and the road still passes the unknown gate."""
    line = [_line("dra:r", [(0, 0), (1000, 0)])]
    osm = vehicle.OsmData([vehicle.OsmWay(np.array([(0., 0), (1000, 0)]), {})],
                          [vehicle.OsmBarrier((500, 0), {"barrier": "gate"}, (0,))], [(500, 20), (500, -20)])
    built, _ = vehicle.build(line, (-1e4, -1e4, 1e4, 1e4), _far(), None, osm)
    assert len(vertices_at(built, (500, 0))) == 2 and len(built.parking) == 1
    assert vehicle.info(built)["unknown_gates"] == 1
    if engine.available():
        out = engine.drive(built, drive_params(), vertex_at(built, (0, 0)))
        assert out.metres[vertex_at(built, (1000, 0))] == 1000


def test_equal_effort_reports_the_faster_arrival():
    native()
    from fixtures import equal_effort
    case = equal_effort()
    out = engine.drive(case.vehicle, case.params, case.start)
    t = case.points["T"]
    assert out.cost[t] == 0 and out.minutes[t] == pytest.approx(2000 * .06 / 90) and out.metres[t] == 2000


def _far():
    from fixtures import far_grid
    return far_grid()


# --- Native drive = J0, and replay ---

@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("name", sorted(VEHICLE_FIXTURES))
def test_native_drive_equals_j0_and_every_drive_replays(name, policy):
    native()
    case = VEHICLE_FIXTURES[name]()
    j0 = reference.drive(case.vehicle, case.params, case.start, policy)
    out = engine.drive(case.vehicle, case.params, case.start, policy)
    assert out.status == "optimal"
    reached = {v for v in range(len(out.cost)) if np.isfinite(out.cost[v])}
    assert reached == set(j0)
    for v, (cost, minutes, metres, edges) in j0.items():
        assert out.cost[v] == pytest.approx(cost, rel=1e-9, abs=1e-12)
        assert (out.minutes[v], out.metres[v]) == pytest.approx((minutes, metres), rel=1e-9, abs=1e-12)
        replay = validation.replay_drive(case.vehicle, edges, case.params, policy, case.start)
        assert replay.feasible and replay.effort_min == pytest.approx(cost, rel=1e-9, abs=1e-12)
    targets = sorted(reached)[:: max(1, len(reached) // 25)] + sorted(case.points.values())
    for v in targets:
        path = engine.drive(case.vehicle, case.params, case.start, policy, target=v).path
        replay = validation.replay_drive(case.vehicle, path, case.params, policy, case.start)
        if v not in reached:
            assert path == []
            continue
        assert replay.feasible and (replay.vertices[-1] if path else case.start) == v
        assert replay.effort_min == pytest.approx(out.cost[v], rel=1e-9, abs=1e-12)
        assert (replay.minutes, replay.metres) == pytest.approx((out.minutes[v], out.metres[v]), rel=1e-12)


def _via(case, target, policy="primary"):
    """The vertices of the drive to a named point."""
    path = engine.drive(case.vehicle, case.params, case.start, policy, target=case.points[target]).path
    return validation.replay_drive(case.vehicle, path, case.params, policy, case.start).vertices


def test_competing_drives_under_a_hard_limit():
    native()
    cheap = competing_drives()
    assert cheap.points["A"] in _via(cheap, "J")  # no cap: the cheap, slow drive
    capped = competing_drives(3.3)
    assert capped.points["B"] in _via(capped, "J")  # 3.6 min breaks the cap: the dear, fast one
    assert engine.drive(capped.vehicle, capped.params, capped.start).cost[capped.points["J"]] == pytest.approx(.45)
    below = competing_drives(2.5)
    assert math.isinf(engine.drive(below.vehicle, below.params, below.start).cost[below.points["J"]])


def test_a_cheaper_drive_to_a_junction_that_uses_up_the_budget():
    native()
    case = junction_budget()
    out = engine.drive(case.vehicle, case.params, case.start)
    assert case.points["A"] in _via(case, "J") and out.cost[case.points["J"]] == pytest.approx(.36)
    assert case.points["B"] in _via(case, "P") and out.cost[case.points["P"]] == pytest.approx(.57)
    assert out.metres[case.points["P"]] == 3000
    open_ = junction_budget(0.)
    assert open_.points["A"] in _via(open_, "P")  # one label a vertex: A alone serves J and P


def test_access_policies():
    native()
    case = access_policies()
    v = case.vehicle
    primary = _via(case, "P")
    assert case.points["M"] in primary and case.points["unknown"] in primary
    gate_edges = [e for e in np.flatnonzero(v.edge_flags & GATE_UNKNOWN)]
    assert len(gate_edges) == 2 and all(v.length_m[e] == 0 and v.edge_flags[e] & UNCERTAIN for e in gate_edges)
    conservative = _via(case, "P", "conservative")
    assert vertex_at(v, (0, -3000)) in conservative and case.points["M"] not in conservative
    # Neither passes the closed gate: its two vertices share no edge, and both policies may drive up to it.
    closed = vertices_at(v, (2000, 0))
    assert len(closed) == 2 and not any(set(edge) == set(closed) for edge in v.edges.tolist())
    for policy in POLICIES:
        out = engine.drive(v, case.params, case.start, policy)
        assert out.cost[closed[0]] == pytest.approx(.24) or out.cost[closed[1]] == pytest.approx(.24)
        assert out.cost[case.points["P"]] == pytest.approx(.552 if policy == "primary" else 1.2)
    assert vehicle.info(v)["unknown_gates"] == 1


def test_one_way_roads_follow_the_matched_osm_way():
    native()
    case = one_way()
    v = case.vehicle
    S, P, Q = case.points["S"], case.points["P"], case.points["Q"]
    assert _edges_of(v, "dra:short") == [(S, P)]  # digitised S -> P, oneway forward
    assert _edges_of(v, "dra:back") == [(Q, P)]  # OSM way digitised Q -> P with oneway=yes
    long_ = v.edge_sources == v.source_ids.index("dra:long")
    assert np.all(v.edge_flags[long_] & DIRECTION_ASSUMED) and long_.sum() == 6  # three segments, both ways
    assert not np.any(v.edge_flags[~long_] & DIRECTION_ASSUMED)
    out = engine.drive(v, case.params, P)
    assert out.metres[S] == 2000 and math.isinf(out.cost[Q])  # back by the long road; Q only towards P
    assert not validation.replay_drive(v, [int(np.flatnonzero(v.edges[:, 0] == S)[0])], case.params, start=P).feasible


def test_osm_transfer_matches_gates_and_directions_by_proximity():
    native()
    case = osm_transfer()
    v = case.vehicle
    out = engine.drive(v, case.params, case.start, "conservative")
    # The gate 10 m up the side road closes the side road, not the main one.
    assert out.cost[case.points["E"]] == pytest.approx(.12) and math.isinf(out.cost[case.points["N"]])
    assert len(vertices_at(v, (500, 10))) == 2 and np.isfinite(out.cost[case.points["gate"]])
    # The oneway way at 40 degrees sets no direction: the main road stays two-way, direction assumed.
    main = v.edge_sources == v.source_ids.index("dra:main")
    assert np.all(v.edge_flags[main] & DIRECTION_ASSUMED) and main.sum() == 4
    side = v.edge_sources == v.source_ids.index("dra:side")
    assert not np.any(v.edge_flags[side] & DIRECTION_ASSUMED)
    main_gate = gate_on_the_main_road()
    out = engine.drive(main_gate.vehicle, main_gate.params, main_gate.start)
    assert math.isinf(out.cost[main_gate.points["E"]]) and np.isfinite(out.cost[main_gate.points["N"]])


def test_parking_classes_and_documented_parking():
    case = parking_classes()
    v, ped = case.vehicle, case.ped
    sources = lambda s: {v.source_ids[v.edge_sources[e]] for e in np.flatnonzero((v.edges == s).any(axis=1))}
    by_source = {}
    for s, node, parking in v.stops.tolist():
        (source,) = sources(s)
        by_source.setdefault(source, set()).add(parking)
        assert np.hypot(*(ped.nodes[node] - v.nodes[s])) <= network.JOIN_M
    # No stops on the highway, the bridge or the tunnel; the resource road's are confirmed, the rough road's not.
    assert by_source == {"dra:fsr": {PARKING_CONFIRMED}, "dra:rough": {PARKING_UNCERTAIN}}
    assert len(v.stops) == 2 * 31  # every cell-entry vertex on each line inside the 30-cell grid
    p = case.points["parking"]
    assert list(v.parking) == [p] and p not in v.stops[:, 0]
    attached, walk = vehicle.attach(v, ped)
    (row,) = [r for r in attached.stops.tolist() if r[0] == p]
    assert row[2] == PARKING_CONFIRMED and row[1] == len(ped.nodes) == len(walk.nodes) - 1
    assert tuple(walk.nodes[row[1]]) == pytest.approx((155, -135))
    assert len(attached.stops) == len(v.stops) + 1


def test_roads_near_and_split():
    case = origin_snap()
    v = case.vehicle
    (near, *rest) = vehicle.roads_near(v, (500, -40), 50)
    assert near.distance_m == pytest.approx(40) and near.source_id == "dra:near" and rest == []
    out, vertex = vehicle.split(v, near.edge, near.foot)
    assert tuple(out.nodes[vertex]) == (500, 0)
    assert len(out.edges) == len(v.edges) + 2  # both directions split
    assert vehicle.roads_near(v, (500, -60), 50) == []
    assert [r.source_id for r in vehicle.roads_near(v, (500, 20), 50)] == ["dra:near", "dra:far"]  # twins once
    (far,) = vehicle.roads_near(v, (500, 20), 50, road_id="dra:far")
    assert far.distance_m == pytest.approx(30)
    assert vehicle.roads_near(v, (500, 20), 50, road_id="dra:none") == []
    end = vehicle.roads_near(v, (-3, 0), 50)[0]
    at_end, vertex_end = vehicle.split(v, end.edge, end.foot)
    assert vertex_end == vertex_at(v, (0, 0)) and at_end is v
    if engine.available():
        drove = engine.drive(out, case.params, vertex)
        assert drove.metres[vertex_at(out, (0, 0))] == 500 and drove.metres[vertex_at(out, (1000, 0))] == 500


def test_splitting_a_one_way_road_splits_its_one_edge():
    case = one_way()
    near = vehicle.roads_near(case.vehicle, (500, -5), 50)[0]
    out, vertex = vehicle.split(case.vehicle, near.edge, near.foot)
    assert near.source_id == "dra:short" and len(out.edges) == len(case.vehicle.edges) + 1
    assert {tuple(e) for e in _edges_of(out, "dra:short")} == {(case.points["S"], vertex), (vertex, case.points["P"])}


# --- Replay ---

def test_replay_drive_refuses_what_the_policy_or_caps_forbid():
    case = access_policies()
    v = case.vehicle
    shortcut = [int(e) for e in np.flatnonzero(v.edge_sources == v.source_ids.index("dra:shortcut"))
                if v.edges[e, 0] == case.start]
    assert validation.replay_drive(v, shortcut, case.params, "primary", case.start).feasible
    refused = validation.replay_drive(v, shortcut, case.params, "conservative", case.start)
    assert not refused.feasible and "uncertain" in refused.reason and math.isinf(refused.effort_min)
    assert not validation.replay_drive(v, shortcut * 2, case.params).feasible  # not adjoining
    tight = drive_params(max_drive_m=50)
    assert "max_drive_km" in validation.replay_drive(v, shortcut, tight).reason
    assert validation.replay_drive(v, [], case.params, start=case.start).effort_min == 0
    with pytest.raises(ValueError):
        validation.replay_drive(v, [], case.params, "reckless")


# --- Engine ---

def test_drive_limits():
    native()
    case = access_policies()
    from least_effort.settings import Search
    out = engine.drive(case.vehicle, case.params, case.start, search=Search(max_expansions=1))
    assert out.status == "limit" and out.stats["limit"] == "expansions" and out.stats["limit_phase"] == "drive"
    out = engine.drive(case.vehicle, case.params, case.start, search=Search(memory_limit_mb=1e-4))
    assert out.status == "limit" and out.stats["limit"] == "memory"
    full = engine.drive(case.vehicle, case.params, case.start)
    assert full.stats["expanded"] == len(case.vehicle.nodes) and full.stats["peak_bytes"] > 0
    # A limit past the graph's estimate but below the search's peak stops the search itself.
    big = parking_classes()
    whole = engine.drive(big.vehicle, big.params, big.start)
    graph = (len(big.vehicle.nodes) + 1) * 16 + len(big.vehicle.edges) * 33  # DriveGraph::estimate_bytes
    limit = (graph + whole.stats["peak_bytes"]) // 2
    assert graph < limit < whole.stats["peak_bytes"]
    out = engine.drive(big.vehicle, big.params, big.start, search=Search(memory_limit_mb=limit / 2**20))
    assert out.status == "limit" and out.stats["limit"] == "memory" and out.stats["peak_bytes"] <= limit
    assert out.path == [] and np.isfinite(out.cost).sum() == out.stats["expanded"]
    with pytest.raises(ValueError):
        engine.drive(case.vehicle, case.params, case.start, "reckless")
    with pytest.raises(ValueError):
        native().drive(case.vehicle.nodes, case.vehicle.edges, case.vehicle.length_m, case.vehicle.edge_class,
                       case.vehicle.edge_surface, case.vehicle.edge_flags, np.ascontiguousarray(case.params.speed_kmh),
                       case.params.effort, len(case.vehicle.nodes), "primary")


def test_drive_without_native_says_how_to_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "least_effort_native", None)
    case = one_way()
    with pytest.raises(RuntimeError, match="pip install"):
        engine.drive(case.vehicle, case.params, case.start)


# --- Contract, settings, pedestrian insert ---

def test_vehicle_network_round_trip(tmp_path):
    case = parking_classes()
    case.vehicle.save(tmp_path / "v.npz")
    back = VehicleNetwork.load(tmp_path / "v.npz")
    for name in ("nodes", "edges", "length_m", "edge_class", "edge_surface", "edge_flags", "edge_sources", "stops",
                 "parking"):
        assert np.array_equal(getattr(back, name), getattr(case.vehicle, name)), name
    assert back.source_ids == case.vehicle.source_ids
    assert len(VehicleNetwork.empty().edges) == 0


@pytest.mark.parametrize("kwargs", [
    {"edges": [(0, 2)]}, {"edge_class": [len(ROAD_CLASSES)]}, {"edge_surface": [-1]}, {"edge_flags": [64]},
    {"length_m": [-1.]}, {"stops": [(0, 0, 2)]}, {"edge_sources": [0]},
])
def test_vehicle_network_refuses_values_outside_the_contract(kwargs):
    values = {"nodes": [(0, 0), (1, 0)], "edges": [(0, 1)]} | kwargs
    with pytest.raises(ValueError):
        VehicleNetwork(**values)


def test_drive_params_follow_the_settings():
    params = DriveParams.from_settings(Settings())
    assert params.speed_kmh[ROAD_CLASSES.index("highway"), ROAD_SURFACES.index("paved")] == 90
    assert params.speed_kmh[ROAD_CLASSES.index("lane"), ROAD_SURFACES.index("loose")] == 20
    assert params.speed_kmh[ROAD_CLASSES.index("recreation"), ROAD_SURFACES.index("poor")] == 10
    assert list(params.effort) == [.10, .15, .20, .20]
    assert (params.max_drive_m, params.max_drive_min, params.parking_min) == (60000, 0, 5)
    with pytest.raises(ValueError):
        DriveParams(np.zeros((len(ROAD_CLASSES), len(ROAD_SURFACES))), params.effort)


@pytest.mark.parametrize("values", [
    {"drive": {"paved_speed_kmh": "highway:90"}}, {"drive": {"rough_speed_kmh": {"local": 0}}},
    {"drive": {"loose_effort": -0.1}}, {"drive": {"enabled": "maybe"}}, {"drive": {"max_drive_km": -1}},
    {"drive": {"max_road_margin_m": 5000}}, {"drive": {"origin_snap_m": "inf"}}, {"drive": {"speed": 1}},
    {"drive": {"paved_speed_kmh": "highway:fast"}},
])
def test_invalid_drive_settings_are_rejected(values):
    with pytest.raises(ValueError):
        Settings.from_dict(values)


def test_drive_settings_read_from_text_and_round_trip():
    s = Settings.from_dict({"drive": {"enabled": "false", "max_drive_min": "45",
                                      "poor_speed_kmh": ", ".join(f"{c}:5" for c in ROAD_CLASSES)}})
    assert s.drive.enabled is False and s.drive.max_drive_min == 45 and s.drive.poor_speed_kmh["local"] == 5
    assert Settings.from_dict(s.to_dict()) == s
    assert Settings.from_ini("least_effort.ini").drive == Settings().drive


def test_insert_point_splits_one_edge_and_keeps_the_walk():
    walk = network.build([network.Line("dra:x", np.array([(0., -5), (30, -5)]), 0)],
                         __import__("fixtures").grid(np.tile(np.arange(3.) * 2, (2, 1))), 0.)
    before = len(walk.edges)
    out, node = network.insert_point(walk, (14, -5), "dra:x")
    assert node == len(walk.nodes) and len(out.edges) == before + 1 and len(out.connectors) == len(walk.connectors)
    a, b = (int(n) for n in walk.edges[np.flatnonzero(out.edges[:, 1] == node)[0]])
    assert out.node_z[node] == pytest.approx(walk.node_z[a] + .4 * (walk.node_z[b] - walk.node_z[a]))
    again, same = network.insert_point(out, (14, -5))
    assert same == node and again is out
    with pytest.raises(ValueError):
        network.insert_point(walk, (14, -6))
    with pytest.raises(ValueError):
        network.insert_point(walk, (14, -5), "dra:y")
    assert isinstance(out, Network)


def test_an_exclusion_cuts_roads_at_its_outline_and_no_drive_enters_it():
    native()
    import shapely
    from fixtures import road_line
    from least_effort.exclusions import Exclusions
    zone = Exclusions([shapely.box(400, -50, 600, 50)])
    lines = [road_line("dra:A", [(0, 0), (1000, 0)]), road_line("dra:B", [(450, 10), (550, 10)])]
    built, _ = vehicle.build(lines, (-1e4, -1e4, 1e4, 1e4), _far(), None, None, exclusions=zone)
    vertex_at(built, (400, 0)), vertex_at(built, (600, 0))  # both ends of the cut exist
    mid = built.nodes[built.edges].mean(axis=1)
    assert not zone.inside(mid).any() and len(built.edges) == 4  # (0..400) and (600..1000), both ways
    assert "dra:B" not in [built.source_ids[k] for k in set(built.edge_sources.tolist())]
    drive = engine.drive(built, drive_params(), vertex_at(built, (0, 0)), "primary", Settings().search)
    assert not np.isfinite(drive.cost[vertex_at(built, (1000, 0))])
