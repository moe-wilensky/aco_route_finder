"""engine.journey: one native search from the goal serving the primary, walk-only and conservative journeys,
checked against J0 (reference.journey, a forward search over driving and walking states), replayed by
validation.replay_journey, and its coverage flags against reference.seeded_coverage and reference.road_edge."""
from dataclasses import replace
import math
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import reference
from fixtures import COVERAGE_FIXTURES, FIXTURES, JOURNEY_FIXTURES, grid, journey_drive

from least_effort import effort, endpoints, engine, validation
from least_effort import vehicle as vehicles
from least_effort.contract import PARKING_CONFIRMED, PARKING_UNCERTAIN, UNKNOWN, DriveParams, EffortParams
from least_effort.results import to_geojson, to_gpx, to_json
from least_effort.settings import Search, Settings


def params():
    return EffortParams.from_settings(Settings())


def native():
    pytest.importorskip("least_effort_native")


def snapped(case, drive=None, **kw):
    """endpoints.prepare as engine.journey runs it: the networks with the destination's node, joins and stops and
    the car's start, the goal (a node index or a cell), the origin's ways out and the car's start vertex."""
    drive = drive or case.drive
    return endpoints.prepare(case.grid, params(), case.ped, case.vehicle, case.origin, case.destination, drive,
                             Settings().network.endpoint_join_m, **kw)


def j0_access(case, prepared):
    """J0's cost of the walk from the origin to the car's start (the replay's straight walk), None without one."""
    if prepared.start is None:
        return None
    walk = validation.replay_access(case.grid, prepared.network, case.origin,
                                    prepared.vehicle.nodes[prepared.start], params())
    assert walk.feasible, walk.reason
    return walk.effort_min


def j0_seeds(case, prepared, dparams, policy):
    """The comparison's walking starts with their access: the origin's ways out costed by the replay, and the stops
    from J0's drive plus J0's walk to the car."""
    seeds = []
    for seed in prepared.seeds:
        walk = validation.replay_prefix(case.grid, prepared.network, case.origin, seed.path, seed.state, params())
        assert walk.feasible, walk.reason
        assert walk.effort_min == pytest.approx(seed.access, rel=1e-12, abs=1e-12)
        seeds.append((seed.state, walk.effort_min))
    if policy is None or prepared.start is None:
        return seeds
    reached = reference.drive(prepared.vehicle, dparams, prepared.start, policy)
    access = j0_access(case, prepared)
    for v, node, parking in prepared.vehicle.stops.tolist():
        if v in reached and (policy != "conservative" or parking == PARKING_CONFIRMED):
            seeds.append((int(node), access + reached[v][0] + dparams.parking_min))
    return seeds


def run(case, **kw):
    return engine.journey(case.grid, params(), case.ped, case.vehicle, case.origin, case.destination,
                          drive_settings=kw.pop("drive", case.drive), **kw)


@pytest.mark.parametrize("name", JOURNEY_FIXTURES)
def test_every_journey_equals_j0_replays_and_judges_its_coverage_as_j0(name):
    native()
    check_journey(JOURNEY_FIXTURES[name]())


def check_journey(case, **kwargs):
    p = params()
    dparams = DriveParams.from_drive(case.drive)
    prepared = snapped(case)
    ped, vehicle, goal, start = prepared.network, prepared.vehicle, prepared.goal, prepared.start
    result = run(case, **kwargs)
    assert set(result.comparisons) == {"walk_only", "conservative"}
    goal_xy = tuple(ped.nodes[goal]) if isinstance(goal, int) else case.grid.centre(*goal)
    moves = [(seed.state, seed.path) for seed in prepared.seeds]
    for journey, one in [("primary", result)] + list(result.comparisons.items()):
        policy = engine.POLICY[journey]
        drives = policy is not None and start is not None
        cost, record = reference.journey(case.grid, p, ped, vehicle, dparams, policy if drives else None,
                                         case.origin, moves, start, goal, j0_access(case, prepared))
        seeds = j0_seeds(case, prepared, dparams, policy if drives else None)
        access = j0_access(case, prepared)
        road_edge = reference.road_edge(vehicle, dparams, p, policy, start, goal_xy, cost, access=access) if drives else None
        outside = drives and reference.outside_stops(case.grid, p, ped, vehicle, dparams, policy, start, goal, cost,
                                                     access)
        assert one.coverage["road_edge"] == road_edge, journey
        assert one.coverage["vehicle_sources"] == ("given" if drives else "off") and one.coverage["growth"] is None
        assert one.stats["journey"] == journey
        if not math.isfinite(cost):  # exhausted: J0's verdicts on the comparison's seeds
            gap = reference.seeded_gap(case.grid, p, seeds, goal, ped)
            join = not gap and reference.seeded_edge_join(case.grid, p, seeds, goal, ped)
            assert one.stats["search_status"] == ("exhausted_incomplete_coverage" if gap else "exhausted_infeasible")
            assert one.legs == [] and one.coverage["elevation_gap"] is None
            assert one.coverage["grid_edge"] == (True if join or outside else None if gap else False), journey
            assert one.status == ("incomplete_coverage" if gap or join or outside or road_edge else "infeasible")
            if journey in case.expect:
                assert case.expect[journey] == "exhausted"
            continue
        assert one.effort_min == pytest.approx(cost, rel=1e-9, abs=1e-12), journey
        assert one.stats["search_status"] == "optimal"
        stop = one.stats["stop"]
        assert (stop is None) == (one.parking is None) == (not [leg for leg in one.legs if leg.kind == "drive"])
        replay = validation.replay_journey(case.grid, ped, vehicle, p, dparams, policy, one.stats["states"],
                                           one.stats.get("drive_edges"), start, stop, origin=case.origin, goal=goal,
                                           path=one.stats["origin_path"])
        assert replay.feasible, replay.reason
        assert replay.effort_min == pytest.approx(one.effort_min, rel=1e-9, abs=1e-12)
        # The legs run from the requested origin to the requested destination, the walk to the car first.
        if one.legs:
            assert one.legs[0].coordinates[0] == pytest.approx(case.origin)
            assert one.legs[-1].coordinates[-1] == pytest.approx(case.destination)
        else:
            assert case.origin == case.destination
        assert sum(leg.effort_min for leg in one.legs) + (one.parking or {}).get("penalty_min", 0) == pytest.approx(
            one.effort_min, rel=1e-9, abs=1e-12)
        if stop is not None:  # the walk to the car first, unless the origin is on the road
            assert [leg.kind for leg in one.legs][:2] == (["walk", "drive"] if prepared.access.length_m > 0 else
                                                          ["drive", "walk"][:len(one.legs)])
        # Coverage from the definitions: the seeds with J0's access, the elevation-aware bound, parking outside.
        flags = reference.seeded_coverage(case.grid, p, seeds, goal, ped)
        flags["grid_edge"] = flags["grid_edge"] or bool(outside)
        assert {k: one.coverage[k] for k in flags} == flags, journey
        unknown = one.coverage["unknown_cells_on_path"]
        assert one.status == ("incomplete_coverage" if any(flags.values()) or road_edge or unknown else "optimal")
        # What the case is about.
        if journey in case.expect:
            drove = [leg.road_ids for leg in one.legs if leg.kind == "drive"]
            want = case.expect[journey]
            assert (drove == []) if want is None else (want in drove[0]), (journey, drove)
    expect = case.expect
    if "origin_road" in expect:
        assert result.endpoints["origin_road"] == expect["origin_road"]
    if "vehicle_access" in expect:
        assert result.endpoints["vehicle_access"] == expect["vehicle_access"]
    if "destination_joins" in expect:
        assert [j["line"] for j in result.endpoints["destination_joins"] if j["status"] == "joined"] == expect[
            "destination_joins"]
    if "parking_point" in expect:
        assert result.parking["point"] == pytest.approx(expect["parking_point"])
    if "drive_only" in expect:
        assert (result.legs[-1].kind == "drive") is expect["drive_only"]
        assert (result.endpoints["drive_only_stop"] is not None) is expect["drive_only"]
    if expect.get("straight"):
        (leg,) = result.legs
        assert leg.on == "terrain" and leg.coordinates == [case.origin, case.destination]
        assert result.effort_min == pytest.approx(math.dist(case.origin, case.destination) * p.off_network_factor
                                                  / p.reference_pace_m_per_min)
    if "not_from" in expect:  # the last cell the walk stands on before the destination's node
        cells = [tuple(state) for state in result.stats["states"] if isinstance(state, (list, tuple))]
        assert result.status != "infeasible" and cells[-1] != expect["not_from"]
    if "elevation_gap" in case.expect:
        assert result.coverage["elevation_gap"] is case.expect["elevation_gap"] and len(j0_seeds(
            case, prepared, dparams, "primary")) > 2
    if "outside" in case.expect:
        assert reference.outside_stops(case.grid, p, ped, vehicle, dparams, "primary", start, goal,
                                       result.effort_min, j0_access(case, prepared)) is case.expect["outside"]
        assert result.coverage["grid_edge"] is True
        inside = reference.seeded_coverage(case.grid, p, j0_seeds(case, prepared, dparams, "primary"), goal, ped)
        assert not inside["grid_edge"]  # only parking outside sets it
    if "road_edge" in case.expect:
        assert result.coverage["road_edge"] is case.expect["road_edge"]
        assert any("widen the road area" in w for w in result.warnings) is case.expect["road_edge"]
    return result


def test_legs_parking_and_totals_add_up():
    native()
    result = run(JOURNEY_FIXTURES["junction_budget"]())
    access, drive, *walks = result.legs
    assert (access.kind, access.on, access.coordinates) == ("walk", "terrain", [(15., -145.), (15., -150.)])
    assert access.length_m == pytest.approx(5.) and access.effort_min == pytest.approx(5. * 1.5 / 80)
    assert (drive.kind, drive.on, drive.road_ids) == ("drive", "road", ["dra:ramp", "dra:B", "dra:JP"])
    on_jp = result.parking["point"][1] + 1100.  # JP from J (y = -1100) to the stop, on the grid (y > -150)
    assert on_jp > 950 and drive.surfaces == {"loose": pytest.approx(2030.), "paved": pytest.approx(10. + on_jp)}
    assert drive.length_m == pytest.approx(10. + 2030. + on_jp)
    assert drive.time_min == pytest.approx(.01 / 50 * 60 + 2.03 / 40 * 60 + on_jp / 1000 / 50 * 60)
    assert drive.direction_assumed == [[0, len(drive.coordinates) - 1]] and drive.uncertain == []  # no OSM ways
    assert result.parking["point"] == list(drive.coordinates[-1]) == list(walks[0].coordinates[0])
    assert (result.parking["penalty_min"], result.parking["parking"]) == (5., "confirmed")
    totals = result.totals
    assert totals["driving_min"] == pytest.approx(drive.time_min)
    assert totals["driving_km"] == pytest.approx(drive.length_m / 1000)
    assert totals["effort"]["driving"] == pytest.approx(drive.effort_min) and totals["effort"]["parking"] == 5.
    assert totals["effort"]["walking"] == pytest.approx(sum(leg.effort_min for leg in [access, *walks]))
    assert sum(totals["effort"].values()) == pytest.approx(result.effort_min)
    assert totals["walk_m"] == pytest.approx(sum(leg.length_m for leg in [access, *walks]))
    assert result.endpoints["car_start"] == [15., -150.] and result.endpoints["vehicle_access"] == "road"
    assert result.endpoints["origin_offset_m"] == pytest.approx(5.)


def test_a_destination_beside_a_road_is_walked_to_from_where_the_car_parks():
    """Before A2 the destination 4 m off the road was moved onto it and the journey ended with the drive; now the
    car parks where the destination joins the road and the 4 m are walked. On the road, the drive finishes."""
    native()
    result = run(JOURNEY_FIXTURES["drive_only"]())
    assert [leg.kind for leg in result.legs] == ["walk", "drive", "walk"] and result.legs[-1].length_m == pytest.approx(4.)
    assert result.parking["point"] == [1105., -84.] and result.endpoints["drive_only_stop"] is None
    (join,) = result.endpoints["destination_joins"]
    assert (join["line"], join["status"], join["offset_m"]) == ("dra:R", "joined", pytest.approx(4.))
    on = run(JOURNEY_FIXTURES["drive_only_on_road"]())
    assert [leg.kind for leg in on.legs] == ["walk", "drive"] and on.parking["point"] == [1105., -84.]
    assert on.effort_min == pytest.approx(on.legs[0].effort_min + on.legs[1].effort_min + 5.)
    off = run(JOURNEY_FIXTURES["drive_only_off_line"]())
    assert off.endpoints["destination_joins"] == [] and off.legs[-1].kind == "walk"
    assert off.endpoints["destination_cell"] == [8, 112] and off.legs[-1].coordinates[-1] == (1120., -80.)
    highway = run(JOURNEY_FIXTURES["drive_only_highway"]())
    assert highway.parking is None and highway.endpoints["drive_only_stop"] is None


def test_walking_wins_when_parking_costs_more_and_without_a_road_or_driving():
    native()
    case = JOURNEY_FIXTURES["walk_wins"]()
    result = run(case)
    assert result.parking is None and {leg.kind for leg in result.legs} == {"walk"}
    assert result.effort_min == result.comparisons["walk_only"].effort_min
    assert result.totals["driving_min"] == 0 and result.totals["effort"]["parking"] == 0
    walk = engine.walk(case.grid, params(), case.grid.cell(*case.origin), case.grid.cell(*case.destination),
                       network=case.ped)
    assert result.effort_min == pytest.approx(walk.effort_min, rel=1e-12)  # one seed: the walk
    disabled = run(case, drive=journey_drive(enabled=False))
    assert disabled.endpoints["vehicle_access"] == "disabled" and disabled.coverage["vehicle_sources"] == "off"
    assert disabled.coverage["road_edge"] is None and disabled.stats["drive"] is None
    far = run(JOURNEY_FIXTURES["no_road_near"]())
    assert far.endpoints["vehicle_access"] == "no_road" and "50 m" in far.endpoints["vehicle_note"]
    assert {one.effort_min for one in [far, *far.comparisons.values()]} == {far.effort_min}


def test_an_origin_road_the_car_cannot_start_on_is_named_in_a_warning():
    native()
    missing = run(JOURNEY_FIXTURES["walk_wins"](), origin_road_id="dra:nope")
    assert "dra:nope is not in the vehicle network" in missing.endpoints["vehicle_note"]
    far = run(JOURNEY_FIXTURES["no_road_near"](), origin_road_id="dra:R")  # 200 m away, origin_snap_m 50
    assert "dra:R does not pass within 50 m" in far.endpoints["vehicle_note"]
    for one in (missing, far):
        assert one.endpoints["vehicle_access"] == "no_road"
        assert all(one.endpoints["vehicle_note"] in j.warnings for j in [one, *one.comparisons.values()])
    nearest = run(JOURNEY_FIXTURES["no_road_near"]())  # no road named: the note, but no warning
    assert "No drivable road within 50 m" in nearest.endpoints["vehicle_note"]
    assert not any("drivable" in w or "origin road" in w for w in nearest.warnings)


def test_the_policies_drive_different_roads():
    native()
    case = JOURNEY_FIXTURES["policies"]()
    result = run(case)
    drive = lambda journey: next(leg for leg in journey.legs if leg.kind == "drive")
    primary, conservative = drive(result), drive(result.comparisons["conservative"])
    assert primary.road_ids == ["dra:ramp", "dra:G"] and primary.uncertain  # through the gate of unknown state
    assert conservative.road_ids == ["dra:ramp", "dra:D"] and conservative.uncertain == []
    assert result.comparisons["conservative"].parking["parking"] == "confirmed"
    assert result.effort_min < result.comparisons["conservative"].effort_min
    # The conservative replay refuses the primary drive, and a stop whose parking is not confirmed.
    p, dparams = params(), DriveParams.from_drive(case.drive)
    prepared = snapped(case)
    ped, vehicle, start = prepared.network, prepared.vehicle, prepared.start
    at = dict(origin=case.origin)
    assert not validation.replay_journey(case.grid, ped, vehicle, p, dparams, "conservative", result.stats["states"],
                                         result.stats["drive_edges"], start, result.stats["stop"], **at).feasible
    other = result.comparisons["conservative"]
    stops = vehicle.stops.copy()
    stops[other.stats["stop"], 2] = PARKING_UNCERTAIN
    replay = validation.replay_journey(case.grid, ped, vehicle.with_parts(stops=stops), p, dparams, "conservative",
                                       other.stats["states"], other.stats["drive_edges"], start, other.stats["stop"], **at)
    assert not replay.feasible and "not confirmed" in replay.reason
    wrong = validation.replay_journey(case.grid, ped, vehicle, p, dparams, "conservative", other.stats["states"],
                                      other.stats["drive_edges"][:-1], start, other.stats["stop"], **at)
    assert not wrong.feasible and "the drive ends" in wrong.reason
    elsewhere = validation.replay_journey(case.grid, ped, vehicle, p, dparams, "conservative", other.stats["states"],
                                          other.stats["drive_edges"], start, other.stats["stop"], goal=(0, 0), **at)
    assert not elsewhere.feasible and "not at the goal" in elsewhere.reason
    walk = result.comparisons["walk_only"]
    walked = validation.replay_journey(case.grid, ped, vehicle, p, dparams, None, walk.stats["states"], **at,
                                       path=walk.stats["origin_path"])
    assert walked.feasible and walked.effort_min == pytest.approx(walk.effort_min, rel=1e-9)
    elsewhere = validation.replay_journey(case.grid, ped, vehicle, p, dparams, None, walk.stats["states"],
                                          origin=case.grid.centre(0, 0))  # a straight walk from there: dearer
    assert elsewhere.effort_min > walk.effort_min + 1
    # The walk to the car is part of the journey: from a point across a barrier it fails.
    case.grid.mask[14, 1] = 1  # BARRIER: the origin's own cell, which the walk to the ramp crosses
    assert "walk to the car" in validation.replay_journey(
        case.grid, ped, vehicle, p, dparams, "conservative", other.stats["states"], other.stats["drive_edges"], start,
        other.stats["stop"], **at).reason


def test_a_limit_leaves_the_journeys_unproven():
    native()
    case = JOURNEY_FIXTURES["competing"]()
    result = run(case, search=Search(max_expansions=3))
    for one in [result, *result.comparisons.values()]:
        assert one.status == "limit" and one.legs == [] and one.parking is None
    assert result.stats["limit_phase"] == "drive" and result.comparisons["walk_only"].stats["limit_phase"] == "search"
    assert result.coverage["road_edge"] is None
    out = to_json(result)  # no journey: no effort (not 0)
    assert out["effort_min"] is None and out["comparisons"]["walk_only"]["effort_min"] is None
    assert to_geojson(result)["properties"]["effort_min"] is None


def test_the_elevation_aware_bound_is_admissible_and_matches_the_native_one():
    native()
    import least_effort_native
    p = params()
    bound = effort.Bound(p)
    for name in ("slope_up", "saddle", "rough_0", "rough_3"):
        case = FIXTURES[name]()
        dist = reference.reverse(case.grid, p, case.goal)
        goal = case.grid.elevation[case.goal]
        for (r, c), d in dist.items():
            run_m = case.grid.cell_m * math.hypot(case.goal[0] - r, case.goal[1] - c)
            assert bound(run_m, float(goal - case.grid.elevation[r, c])) <= d * (1 + 1e-12), (name, r, c)
    rng = np.random.default_rng(1)
    d, dz = rng.uniform(0, 400, 500), rng.uniform(-200, 200, 500)
    ours = np.array([bound(a, b) for a, b in zip(d, dz)])
    theirs = least_effort_native.min_effort(p.reference_pace_m_per_min, p.max_uphill_grade, p.max_downhill_grade,
                                            p.off_network_factor, p.cross_slopes, p.cross_slope_factors,
                                            p.surface_factors, d, dz)
    assert np.array_equal(ours, theirs)
    assert bound(100, math.nan) == pytest.approx(100 * effort.min_effort_per_m(p))
    assert bound(100, 0) > 1.9 * 100 * effort.min_effort_per_m(p)  # level ground: the flat bound's downhill best
    assert bound(10, 30) == bound(30 / p.max_uphill_grade, 30)  # too steep: as on the shortest feasible length


@pytest.mark.parametrize("name", ["edge_near", "edge_up_slope"])
def test_the_flat_bound_flagged_edges_the_elevation_aware_one_clears(name):
    native()
    factory, status, _ = COVERAGE_FIXTURES[name]
    case = factory()
    flat = reference.coverage(case.grid, params(), case.source, case.goal, flat=True)
    assert flat["grid_edge"] and status == "optimal"
    assert engine.walk(case.grid, params(), case.source, case.goal).coverage["grid_edge"] is False


def test_journey_exports_name_each_journey_and_mark_the_parking():
    native()
    result = run(JOURNEY_FIXTURES["junction_budget"]())
    out = to_json(result)
    assert set(out["comparisons"]) == {"walk_only", "conservative"} and out["totals"] == result.totals
    assert [leg["on"] for leg in out["legs"][:2]] == ["terrain", "road"] and out["parking"]["parking"] == "confirmed"
    assert out["comparisons"]["walk_only"]["effort_min"] == result.comparisons["walk_only"].effort_min
    features = to_geojson(result)["features"]
    journeys = [f["properties"]["journey"] for f in features]
    assert journeys[0] == "primary" and set(journeys) == {"primary", "walk_only", "conservative"}
    parking = [f for f in features if f["properties"]["kind"] == "parking"]
    assert [f["properties"]["journey"] for f in parking] == ["primary", "conservative"]
    assert all(f["geometry"]["type"] == "Point" for f in parking)
    walk, drive = features[0]["properties"], features[1]["properties"]  # the walk to the car, then the drive
    assert (walk["kind"], walk["on"]) == ("walk", "terrain")
    assert (drive["kind"], drive["on"], drive["road_ids"]) == ("drive", "road", ["dra:ramp", "dra:B", "dra:JP"])
    ns = {"g": "http://www.topografix.com/GPX/1/1"}
    root = ET.fromstring(to_gpx(result))
    names = [t.find("g:name", ns).text for t in root.findall("g:trk", ns)]
    assert names[:3] == ["primary 1 walk on terrain", "primary 2 drive", "primary 3 walk on terrain"]
    assert "walk_only 1 walk on terrain" in names
    assert [w.find("g:name", ns).text for w in root.findall("g:wpt", ns)] == ["primary parking", "conservative parking"]


@pytest.mark.parametrize("strategy", ["reverse_dijkstra", "forward_astar", "reverse_astar"])
@pytest.mark.parametrize("name", ["competing", "drive_only", "gap_by_stop", "park_outside",
                                  "void_origin", "ringed_goal", "void_ringed_goal"])
def test_repeated_destination(name, strategy):
    native()
    case = JOURNEY_FIXTURES[name]()
    search = Search(strategy=strategy)
    queries = [case, replace(case, origin=case.destination),
               replace(case, origin=case.grid.centre(0, 0)),
               replace(case, drive=replace(case.drive, parking_min=100.)),
               replace(case, drive=replace(case.drive, enabled=False))]
    for sequence in (queries, reversed(queries)):
        kept = engine.native().KeptSearch()
        for query in sequence:
            fresh = run(query, search=search)
            actual = run(query, search=search, kept=kept)
            for a, b in zip([actual, *actual.comparisons.values()], [fresh, *fresh.comparisons.values()]):
                assert a.status == b.status != "limit"
                assert a.coverage == b.coverage
                assert a.effort_min == pytest.approx(b.effort_min, abs=1e-9, rel=1e-9)
        check_journey(case, search=search, kept=kept)


@pytest.mark.parametrize("strategy", ["reverse_dijkstra", "forward_astar", "reverse_astar"])
def test_kept_work_and_limit_recovery(strategy):
    native()
    case = JOURNEY_FIXTURES["walk_wins"]()
    kept = engine.native().KeptSearch()
    search = Search(strategy=strategy)
    assert run(case, search=replace(search, max_expansions=1), kept=kept).status == "limit"
    first = run(case, search=search, kept=kept)
    second = run(case, search=search, kept=kept)
    assert first.effort_min == second.effort_min == run(case, search=search).effort_min
    if strategy == "forward_astar":
        assert second.stats["expanded"] == first.stats["expanded"]
    elif strategy == "reverse_dijkstra":
        assert second.stats["expanded"] == 0
    else:
        assert second.stats["expanded"] < first.stats["expanded"]


@pytest.mark.parametrize("strategy", ["reverse_dijkstra", "reverse_astar"])
def test_kept_search_refuses_changed_problem(strategy):
    native()
    case = JOURNEY_FIXTURES["drive_only"]()
    kw = dict(kept=engine.native().KeptSearch(), search=Search(strategy=strategy))
    run(case, **kw)
    with pytest.raises(ValueError, match="kept search"):
        run(replace(case, destination=case.origin), **kw)
    with pytest.raises(ValueError, match="kept search"):
        run(case, fixed_area=True, **kw)
    with pytest.raises(ValueError, match="kept search"):
        engine.journey(case.grid, replace(params(), off_network_factor=3.1), case.ped, case.vehicle,
                       case.origin, case.destination, drive_settings=case.drive, **kw)
    case.grid.elevation[0, 0] += 1
    with pytest.raises(ValueError, match="kept search"):
        run(case, **kw)
    case.grid.elevation[0, 0] -= 1
    case.ped.node_z[0] += 1
    with pytest.raises(ValueError, match="kept search"):
        run(case, **kw)


@pytest.mark.parametrize("strategy", ["reverse_dijkstra", "reverse_astar"])
def test_kept_equal_cost_paths_preserve_unknown_coverage(strategy):
    native()
    terrain = grid(np.zeros((12, 12)))
    terrain.mask[1, 1] = UNKNOWN
    kept = engine.native().KeptSearch()
    for col in (0, 1):
        args = (terrain, params(), None, None, terrain.centre(0, col), terrain.centre(5, 5), Search(strategy=strategy))
        fresh = engine.journey(*args, fixed_area=True)
        actual = engine.journey(*args, fixed_area=True, kept=kept)
        assert actual.coverage == fresh.coverage
        assert actual.status == fresh.status


@pytest.mark.parametrize("name", ["walk_wins", "gap_by_stop", "void_ringed_goal"])
def test_uniform16_journey_matches_j0(name):
    native()
    case = JOURNEY_FIXTURES[name]()
    case.grid.directions = 16
    case.expect = {}  # stop selection can change with the graph
    check_journey(case)
