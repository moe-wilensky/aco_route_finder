"""engine.journey: one native search from the goal serving the primary, walk-only and conservative journeys,
checked against J0 (reference.journey, a forward search over driving and walking states), replayed by
validation.replay_journey, and its coverage flags against reference.seeded_coverage and reference.road_edge."""
from dataclasses import replace
import math
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import reference
import shapely
from pyproj import Transformer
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


def walking_grid(case):
    """The grid the search walks on: the case's, with the cells its exclusions hold barred (A3)."""
    return case.exclusions.apply(case.grid)[0] if case.exclusions else case.grid


def snapped(case, drive=None, **kw):
    """endpoints.prepare as engine.journey runs it: the networks with the destination's node, joins and stops and
    the car's start, the goal (a node index or a cell), the origin's ways out and the car's start vertex."""
    drive = drive or case.drive
    if case.exclusions:
        g, barred = case.exclusions.apply(case.grid)
        kw |= {"exclusions": case.exclusions, "barred": barred}
    return endpoints.prepare(walking_grid(case), params(), case.ped, case.vehicle, case.origin, case.destination,
                             drive, Settings().network.endpoint_join_m, **kw)


def leaving(case, prepared):
    """(the point the origin's ways start from, the replay's effort of the walk out to it, the grid those walks are
    judged on): the origin itself on the walking grid, or its exit and the grid without exclusions (A3)."""
    out = (prepared.endpoints.get("origin_exit") or {}).get("exit")
    if out is None:
        return case.origin, 0., walking_grid(case)
    if tuple(out) == tuple(case.origin):
        return case.origin, 0., case.grid
    walk = validation.replay_straight(case.grid, prepared.network, case.origin, tuple(out), params())
    assert walk.feasible, walk.reason
    return tuple(out), walk.effort_min, case.grid


def j0_access(case, prepared):
    """J0's cost of the walk from the origin to the car's start (the replay's straight walk), None without one."""
    if prepared.start is None:
        return None
    start, out, g = leaving(case, prepared)
    walk = validation.replay_access(g, prepared.network, start, prepared.vehicle.nodes[prepared.start], params())
    assert walk.feasible, walk.reason
    return out + walk.effort_min


def j0_seeds(case, prepared, dparams, policy):
    """The comparison's walking starts with their access: the origin's ways out costed by the replay, and the stops
    from J0's drive plus J0's walk to the car."""
    seeds = []
    start, out, g = leaving(case, prepared)
    for seed in prepared.seeds:
        walk = validation.replay_prefix(g, prepared.network, start, seed.path, seed.state, params())
        assert walk.feasible, walk.reason
        assert out + walk.effort_min == pytest.approx(seed.access, rel=1e-12, abs=1e-12)
        seeds.append((seed.state, out + walk.effort_min))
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
                          drive_settings=kw.pop("drive", case.drive), exclusions=case.exclusions, **kw)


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
    walking = walking_grid(case)
    out = (prepared.endpoints.get("origin_exit") or {}).get("exit")
    j0_exclusions = {"exit": out, "open_grid": case.grid,
                     "approach_grid": case.grid if prepared.endpoints.get("destination_exit") else None}
    for journey, one in [("primary", result)] + list(result.comparisons.items()):
        policy = engine.POLICY[journey]
        drives = policy is not None and start is not None
        cost, record = reference.journey(walking, p, ped, vehicle, dparams, policy if drives else None,
                                         case.origin, moves, start, goal, j0_access(case, prepared), **j0_exclusions)
        seeds = j0_seeds(case, prepared, dparams, policy if drives else None)
        access = j0_access(case, prepared)
        road_edge = reference.road_edge(vehicle, dparams, p, policy, start, goal_xy, cost, access=access) if drives else None
        outside = drives and reference.outside_stops(walking, p, ped, vehicle, dparams, policy, start, goal, cost,
                                                     access, approach_grid=j0_exclusions["approach_grid"])
        assert one.coverage["road_edge"] == road_edge, journey
        assert one.coverage["vehicle_sources"] == ("given" if drives else "off") and one.coverage["growth"] is None
        assert one.stats["journey"] == journey
        if not math.isfinite(cost):  # exhausted: J0's verdicts on the comparison's seeds
            gap = reference.seeded_gap(walking, p, seeds, goal, ped, approach_grid=j0_exclusions["approach_grid"])
            join = not gap and reference.seeded_edge_join(walking, p, seeds, goal, ped,
                                                          approach_grid=j0_exclusions["approach_grid"])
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
        if stop is not None:  # what the parking rests on (A3)
            vertex, _, klass = (int(x) for x in vehicle.stops[stop])
            assert one.parking["evidence"] == ("documented" if vertex in vehicle.parking.tolist() else
                                               "roadside_confirmed_road" if klass == PARKING_CONFIRMED else
                                               "roadside_uncertain_road")
        replay = validation.replay_journey(case.grid, ped, vehicle, p, dparams, policy, one.stats["states"],
                                           one.stats.get("drive_edges"), start, stop, origin=case.origin, goal=goal,
                                           path=one.stats["origin_path"],
                                           exclusions=case.exclusions.region if case.exclusions else None,
                                           exit=one.stats["origin_exit"])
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
        flags = reference.seeded_coverage(walking, p, seeds, goal, ped, approach_grid=j0_exclusions["approach_grid"])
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
    if expect.get("excluded"):  # A3: no cell, path or road inside an exclusion; the walk out is reported
        region = case.exclusions.region
        for journey, one in [("primary", result)] + list(result.comparisons.items()):
            centres = [case.grid.centre(*cell) for cell in one.stats["cells"]]
            assert not any(shapely.contains_xy(region, *xy) for xy in centres), journey
        barred = case.exclusions.apply(case.grid)[1]
        ways = []  # the walks out and in: the only lines that run inside
        for end in ("origin", "destination"):
            point = getattr(case, end)
            inside = bool(shapely.contains_xy(region, *point))
            leaves = inside or bool(barred[case.grid.cell(*point)])  # its cell alone barred: leaves from there
            assert (result.endpoints[f"{end}_exit"] is not None) is leaves
            assert any(f"The {end} lies inside an excluded area" in w for w in result.warnings) is inside
            if leaves:
                out = result.endpoints[f"{end}_exit"]["exit"]
                assert shapely.distance(shapely.boundary(region), shapely.Point(out)) < 1e-9 or not inside
                ways.append(shapely.LineString([point, out]))
            if end == "origin" and result.stats["search_status"] == "optimal":
                assert (result.stats["origin_exit"] is not None) is leaves
        for journey, one in [("primary", result)] + list(result.comparisons.items()):
            for leg in one.legs:
                for a, b in zip(leg.coordinates, leg.coordinates[1:]):
                    line = shapely.LineString([a, b])
                    stays_out = shapely.length(shapely.intersection(  # along the outline is not inside
                        shapely.difference(line, shapely.buffer(shapely.boundary(region), 1e-6)), region)) <= 1e-6
                    assert stays_out or any(shapely.distance(way, shapely.Point(a)) <= .01 and  # LINE_M
                                            shapely.distance(way, shapely.Point(b)) <= .01 for way in ways), (
                        journey, leg.kind, a, b)
        if not case.drive.enabled:  # the walk the exclusions forbid: the replay refuses it
            free = engine.journey(case.grid, params(), case.ped, case.vehicle, case.origin, case.destination,
                                  drive_settings=case.drive)
            free_net = endpoints.prepare(case.grid, p, case.ped, case.vehicle, case.origin, case.destination,
                                         case.drive, Settings().network.endpoint_join_m).network
            refused = validation.replay_journey(case.grid, free_net, vehicle, p, dparams, None, free.stats["states"],
                                                origin=case.origin, goal=free.stats["states"][-1],
                                                path=free.stats["origin_path"], exclusions=region)
            assert not refused.feasible, refused
    if "origin_joins" in expect:
        assert [j["line"] for j in result.endpoints["origin_joins"] if j["status"] == "joined"] == expect[
            "origin_joins"]
    if "origin_road" in expect:
        assert result.endpoints["origin_road"] == expect["origin_road"]
    if "vehicle_access" in expect:
        assert result.endpoints["vehicle_access"] == expect["vehicle_access"]
    if "destination_joins" in expect:
        assert [j["line"] for j in result.endpoints["destination_joins"] if j["status"] == "joined"] == expect[
            "destination_joins"]
    if "evidence" in expect:
        assert result.parking["evidence"] == expect["evidence"]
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


def test_a_kept_search_serves_another_vehicle_network_and_cache_state():
    # C1: the app's worker keeps a search across jobs; the vehicle network (another origin's road area) and a
    # network info's cache hit or timings leave the walking labels as they were
    native()
    case = JOURNEY_FIXTURES["competing"]()
    kept = engine.native().KeptSearch()
    first = run(case, kept=kept, network_info={"sources": {"dra": {"status": "available"}}, "complete": True, "cache_hit": False,
                                               "load_s": 1.})
    again = run(case, kept=kept, network_info={"sources": {"dra": {"status": "available"}}, "complete": True, "cache_hit": True,
                                               "load_s": 2.},
                vehicle_info={"sources": {"dra": {"status": "available"}}, "complete": True, "area": [0, 1, 2, 3]})
    assert again.stats["expanded"] == 0 and again.effort_min == pytest.approx(first.effort_min, rel=1e-12)
    with pytest.raises(ValueError, match="kept search"):  # a source's status does count
        run(case, kept=kept, network_info={"sources": {"dra": {"status": "unavailable"}}, "complete": False})


def _closed_at_random(case, share, seed):
    """The case on its grid with `share` of the directed steps closed (closed_steps, completion plan D1)."""
    rng = np.random.default_rng(seed)
    closed = sum((rng.random(case.grid.shape) < share).astype(np.uint16) << d for d in range(case.grid.directions))
    # what the case is about (its expected roads) need not survive random closures; parity must
    return replace(case, grid=replace(case.grid, closed_steps=closed.astype(np.uint16)), expect={})


@pytest.mark.parametrize("name", ["competing", "walk_wins", "parallel_roads"])
def test_journeys_on_closed_steps_equal_j0_and_replay(name):
    # D1: steps closed by the fine terrain bind the native search, J0 and every replay alike
    native()
    case = _closed_at_random(JOURNEY_FIXTURES[name](), .15, len(name))
    assert int(np.count_nonzero(case.grid.closed_steps)) > 0
    check_journey(case)


def test_a_kept_search_requires_the_same_closed_steps():
    native()
    case = JOURNEY_FIXTURES["competing"]()
    kept = engine.native().KeptSearch()
    run(case, kept=kept)
    with pytest.raises(ValueError, match="kept search"):
        run(_closed_at_random(case, .05, 1), kept=kept)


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


def test_the_replay_refuses_a_journey_through_an_exclusion_or_a_false_way_out():
    native()
    import shapely
    case = JOURNEY_FIXTURES["competing"]()  # the primary drives road A by y = -1600
    p, dparams = params(), DriveParams.from_drive(case.drive)
    result = run(case)
    prepared = snapped(case)
    at = dict(origin=case.origin, goal=result.stats["states"][-1], path=result.stats["origin_path"])
    args = (case.grid, prepared.network, prepared.vehicle, p, dparams, "primary", result.stats["states"],
            result.stats["drive_edges"], prepared.start, result.stats["stop"])
    assert validation.replay_journey(*args, **at).feasible
    over_a = shapely.box(0, -1700, 400, -1500)
    assert "runs inside an exclusion" in validation.replay_journey(*args, **at, exclusions=over_a).reason
    around = shapely.box(0, -200, 40, -100)  # holds the origin (15, -145): its exit must be given, and be nearest
    assert "no exit is given" in validation.replay_journey(*args, **at, exclusions=around).reason
    assert "nearest point" in validation.replay_journey(*args, **at, exclusions=around, exit=(40., -145.)).reason
    assert "outline" in validation.replay_journey(*args, **at, exclusions=around, exit=(20., -145.)).reason


def test_an_origin_that_cannot_walk_out_of_its_exclusion_is_refused():
    native()
    from fixtures import journey_case
    mask = np.zeros((15, 120), np.uint8)
    mask[:, 35] = 1  # a river between the origin and the exclusion's nearest edge (x = 350)
    case = journey_case([], origin=(372., -60.), destination=(605., -75.), spur=False, enabled=False, mask=mask,
                        exclusions=[(350, -150, 450, -20)])
    with pytest.raises(ValueError, match="cannot walk straight out"):
        run(case)
    blocked = journey_case([], origin=(205., -75.), destination=(362., -100.), spur=False, enabled=False, mask=mask,
                           exclusions=[(350, -150, 450, -20)])  # the destination's way in crosses the river
    result = run(blocked)
    assert result.status == "infeasible"
    assert any("cannot walk straight out" in w for w in result.warnings)


def test_an_origin_whose_nearest_exclusion_edge_lies_outside_the_grid_is_refused():
    from fixtures import journey_case
    case = journey_case([], origin=(372., -140.), destination=(605., -75.), spur=False, enabled=False,
                        exclusions=[(200, -200, 900, -20)])  # its nearest edge, y = -200, lies past the grid's
    with pytest.raises(ValueError, match="outside the grid"):
        run(case)


def test_the_replay_judges_the_destinations_approach_walks_against_the_exclusions():
    native()
    from fixtures import journey_case
    case = journey_case([], origin=(205., -75.), destination=(437., -100.), spur=False, enabled=False,
                        exclusions=[(350, -150, 450, -20)])  # the destination walks in from x = 450, 13 m east
    result = run(case)
    prepared = snapped(case)
    p, dparams = params(), DriveParams.from_drive(case.drive)
    args = (case.grid, prepared.network, prepared.vehicle, p, dparams, None, result.stats["states"])
    at = dict(origin=case.origin, goal=prepared.goal, path=result.stats["origin_path"], exit=None)
    assert validation.replay_journey(*args, **at, exclusions=case.exclusions.region).feasible
    # A lip east of the edge holding no cell centre, over the last metres of every join to the walk in's start
    # (450, -100) from the cells east of it: refused.
    lip = shapely.union(case.exclusions.region, shapely.box(450, -103, 454, -97))
    refused = validation.replay_journey(*args, **at, exclusions=lip)
    assert not refused.feasible and "runs inside an exclusion" in refused.reason


# --- Live routes (completion plan B1) ---

def _replays(case, name, one):
    """The journey replays (validation.replay_journey) to its own effort."""
    prepared = snapped(case)
    replay = validation.replay_journey(case.grid, prepared.network, prepared.vehicle, params(),
                                       DriveParams.from_drive(case.drive), engine.POLICY[name], one.stats["states"],
                                       one.stats.get("drive_edges"), prepared.start, one.stats["stop"],
                                       origin=case.origin, goal=prepared.goal, path=one.stats["origin_path"],
                                       exclusions=case.exclusions.region if case.exclusions else None,
                                       exit=one.stats["origin_exit"])
    assert replay.feasible, replay.reason
    assert replay.effort_min == pytest.approx(one.effort_min, rel=1e-9, abs=1e-12)
    assert one.legs[0].coordinates[0] == pytest.approx(case.origin)
    assert one.legs[-1].coordinates[-1] == pytest.approx(case.destination)


def _journeys(result):
    return {"primary": result} | result.comparisons


def _unlimited_drives(monkeypatch):
    """Drives run without the walking search's limits, so a limit falls in the walking search."""
    original = engine.drive
    monkeypatch.setattr(engine, "drive", lambda vehicle, p, start, policy="primary", search=None, target=None:
                        original(vehicle, p, start, policy, Search(), target))


@pytest.mark.parametrize("name", ["competing", "gap_by_stop", "walk_wins", "park_outside", "parking_documented",
                                  "riverbank_no_access"])
def test_a_limit_keeps_the_best_journey_found_and_a_lower_bound_on_the_optimum(name, monkeypatch):
    native()
    _unlimited_drives(monkeypatch)
    case = JOURNEY_FIXTURES[name]()
    optimum = {n: j.effort_min for n, j in _journeys(run(case)).items() if j.stats["search_status"] == "optimal"}
    total = run(case).stats["expanded"]
    best, lower, candidates = {}, {}, 0
    for limit in range(1, total + 1):
        journeys = _journeys(run(case, search=Search(max_expansions=limit)))
        for n, one in journeys.items():
            if one.stats["search_status"] == "optimal":
                assert one.effort_min == pytest.approx(optimum[n], rel=1e-12)
                continue
            if one.stats["search_status"].startswith("exhausted"):  # nothing reaches the goal: decided before the limit
                assert n not in optimum and not one.legs
                continue
            assert one.status == "limit" and one.stats["limit"] == "expansions"
            bound = one.stats["lower_bound_min"]
            assert bound is not None and bound <= optimum.get(n, math.inf) * (1 + 1e-12)
            assert bound >= lower.get(n, 0.)  # the bound only rises
            lower[n] = bound
            if limit == 1:  # before any candidate
                assert one.legs == [] and to_json(one)["effort_min"] is None
            if not one.legs:
                assert n not in best  # a candidate, once found, is kept
                continue
            candidates += 1
            assert one.effort_min >= optimum[n] * (1 - 1e-12) and one.effort_min <= best.get(n, math.inf) * (1 + 1e-12)
            best[n] = one.effort_min
            assert one.effort_min >= bound * (1 - 1e-12)
            assert any("before proving this journey" in w for w in one.warnings)
            assert to_json(one)["effort_min"] == one.effort_min
            _replays(case, n, one)
    if name in ("competing", "gap_by_stop", "park_outside", "parking_documented"):
        assert candidates  # a stop's journey is found before it is proven


def test_a_drive_stopped_early_keeps_the_walk_over_the_stops_it_reached(monkeypatch):
    native()
    case = JOURNEY_FIXTURES["competing"]()
    full = _journeys(run(case))
    original = engine.drive
    monkeypatch.setattr(engine, "drive", lambda vehicle, p, start, policy="primary", search=None, target=None:
                        original(vehicle, p, start, policy, Search(max_expansions=4), target))
    journeys = _journeys(run(case))
    assert journeys["walk_only"].status == full["walk_only"].status
    for n in ("primary", "conservative"):
        one = journeys[n]
        assert one.status == "limit" and one.stats["limit_phase"] == "drive"
        assert one.stats["lower_bound_min"] is None and one.legs
        assert one.effort_min >= full[n].effort_min * (1 - 1e-12)
        assert any("the drive stopped early" in w for w in one.warnings)
        _replays(case, n, one)


@pytest.mark.parametrize("name", ["competing", "parking_documented", "walk_wins"])
def test_progress_reports_each_better_journey_until_it_is_proven(name, monkeypatch):
    native()
    case = JOURNEY_FIXTURES[name]()
    updates = []
    result = run(case, progress=updates.append, progress_interval_s=0)
    final = _journeys(result)
    for n, one in _journeys(run(case)).items():  # watching does not change the answer
        assert (final[n].status, final[n].effort_min, final[n].stats["states"]) == (one.status, one.effort_min, one.stats["states"])
    seen = {}
    for update in updates:
        for n, one in update["journeys"].items():
            bound = update["lower_bounds"][n]
            assert one.stats["lower_bound_min"] == bound <= final[n].effort_min * (1 + 1e-12)
            assert one.effort_min >= final[n].effort_min * (1 - 1e-12)
            last = seen.get(n, (math.inf,))[0]  # only improvements are reported, and the proof once
            assert one.effort_min < last or (one.status == "optimal" and one.effort_min == last)
            assert one.status in ("limit", "optimal") and one.coverage == {} and one.warnings == []
            seen[n] = (one.effort_min, one.status)
            _replays(case, n, one)
    for n, (effort, status) in seen.items():  # the last report of a journey is its proof
        if status == "optimal":
            assert effort == pytest.approx(final[n].effort_min, rel=1e-12)
    assert seen  # at least one journey was reported before the search ended


def test_cancelling_or_a_failing_progress_call_stops_the_search():
    native()
    case = JOURNEY_FIXTURES["competing"]()
    for one in _journeys(run(case, cancelled=lambda: True)).values():
        assert one.status == "limit" and one.stats["limit"] == "cancelled" and one.legs == []

    def fail(update):
        raise KeyError("from progress")
    with pytest.raises(KeyError, match="from progress"):
        run(case, progress=fail, progress_interval_s=0)
    calls = []  # stopping after the first candidate keeps it
    first = _journeys(run(case, progress=calls.append, progress_interval_s=0,
                          cancelled=lambda: any(u["journeys"] for u in calls)))
    found = [one for one in first.values() if one.legs]
    assert found and all(one.stats["limit"] == "cancelled" or one.status != "limit" for one in first.values())
    for n, one in first.items():
        if one.legs:
            _replays(case, n, one)


# --- B2: result fields ---

def _walk_legs_are_described(one):
    for leg in one.legs:
        if leg.kind == "drive":
            assert leg.profile == [] and leg.ascent_m is None and leg.components == {}
            continue
        n = len(leg.coordinates)
        assert len(leg.elevations) == len(leg.profile) == n
        assert [row[1] for row in leg.profile] == leg.elevations and leg.profile[0][::2] == [0., 0.]
        # 3D metres along the profile end at the native (or straight walk's) 3D length; effort at the leg's effort
        assert leg.profile[-1][0] == pytest.approx(leg.length_m, rel=1e-9, abs=1e-9)
        assert leg.profile[-1][2] == pytest.approx(leg.effort_min, rel=1e-9, abs=1e-12)
        assert all(b[0] >= a[0] and b[2] >= a[2] - 1e-12 for a, b in zip(leg.profile, leg.profile[1:]))
        rises = np.diff(leg.elevations)
        assert leg.ascent_m == pytest.approx(rises[rises > 0].sum(), abs=1e-9)
        assert leg.descent_m == pytest.approx(-rises[rises < 0].sum(), abs=1e-9)
        assert sum(leg.components.values()) == pytest.approx(leg.effort_min, rel=1e-9, abs=1e-12)
        assert leg.components["level"] > 0 or leg.length_m == 0
        assert leg.components["surface"] >= -1e-12 and leg.components["cross_slope"] >= -1e-9
        if leg.on == "network":  # mapped lines are costed without cross slope
            assert leg.components["cross_slope"] == pytest.approx(0., abs=1e-9)
            assert sum(leg.surfaces.values()) == pytest.approx(leg.length_m, rel=1e-9)
        assert leg.time_min is not None and leg.time_min > 0 or leg.length_m == 0


@pytest.mark.parametrize("name", JOURNEY_FIXTURES)
def test_every_walk_leg_gives_its_profile_ascent_components_and_time(name):
    native()
    result = run(JOURNEY_FIXTURES[name]())
    for one in _journeys(result).values():
        if one.effort_min is None or not one.legs:
            continue
        _walk_legs_are_described(one)
        walks = [leg for leg in one.legs if leg.kind == "walk"]
        totals = one.totals
        assert sum(totals["walk_m_by_surface"].values()) == pytest.approx(totals["walk_m"], rel=1e-9)
        assert totals["ascent_m"] == pytest.approx(sum(leg.ascent_m for leg in walks))
        assert sum(totals["components"].values()) == pytest.approx(totals["effort"]["walking"], rel=1e-9, abs=1e-12)
        assert totals["walk_time"] == "tobler"
        assert totals["walk_time_min"] == pytest.approx(sum(leg.time_min for leg in walks))


def test_a_climb_shows_in_the_profile_and_ascent():
    native()
    result = run(JOURNEY_FIXTURES["steep_destination"]())
    walks = [leg for one in _journeys(result).values() for leg in one.legs if leg.kind == "walk"]
    assert any(leg.ascent_m > 10 for leg in walks) and any(leg.components["grade"] > 0 for leg in walks)


def test_walking_time_follows_toblers_function_or_is_unavailable():
    from least_effort.settings import Time
    p, t = params(), Time()
    level = effort.describe([(0., 0.), (100., 0.)], [10., 10.], [None], p, t)
    assert level["time_min"] == pytest.approx(100 / (6 * math.exp(-3.5 * .05) * .6 * 1000 / 60))
    assert level["components"] == pytest.approx({"level": 100 / 80, "grade": 0., "surface": 100 / 80 * .5,
                                                 "cross_slope": 0.})
    up = effort.describe([(0., 0.), (100., 0.)], [10., 20.], ["rough_trail"], p, t)
    assert up["time_min"] == pytest.approx(100 / (6 * math.exp(-3.5 * .15) * .8 * 1000 / 60))
    assert (up["ascent_m"], up["descent_m"]) == (10., 0.)
    assert effort.describe([(0., 0.), (100., 0.)], [10., 20.], [None], p, Time(enabled=False))["time_min"] is None
    native()
    result = run(JOURNEY_FIXTURES["competing"](), time_settings=Time(enabled=False))
    assert result.totals["walk_time"] == "unavailable" and result.totals["walk_time_min"] is None
    assert all(leg.time_min is None for leg in result.legs if leg.kind == "walk")


@pytest.mark.parametrize("name", ["junction_budget", "competing", "cliff_road", "parking_documented", "drive_only_off_line",
                                  "origin_excluded"])
def test_exports_parse_back_to_the_legs_parking_and_endpoints(name):
    import json
    native()
    case = JOURNEY_FIXTURES[name]()
    result = run(case)
    wgs = Transformer.from_crs(case.grid.crs, "EPSG:4326", always_xy=True)
    near = lambda a, b: a == pytest.approx(b, abs=1e-6)
    back = json.loads(json.dumps(to_json(result)))
    collection = json.loads(json.dumps(to_geojson(result)))
    ns = {"g": "http://www.topografix.com/GPX/1/1"}
    gpx = ET.fromstring(to_gpx(result))
    tracks = {t.find("g:name", ns).text: t for t in gpx.findall("g:trk", ns)}
    waypoints = {w.find("g:name", ns).text: w for w in gpx.findall("g:wpt", ns)}
    for jname, one in _journeys(result).items():
        saved = back if jname == "primary" else back["comparisons"][jname]
        assert [leg["order"] for leg in saved["legs"]] == list(range(len(one.legs)))
        assert [leg["kind"] for leg in saved["legs"]] == [leg.kind for leg in one.legs]
        assert all(near(np.array(s["coordinates"]), np.array(leg.coordinates)) for s, leg in zip(saved["legs"], one.legs))
        assert saved["parking"] == one.parking and saved["endpoints"] == json.loads(json.dumps(one.endpoints))
        features = [f for f in collection["features"] if f["properties"]["journey"] == jname]
        lines = [f for f in features if f["geometry"]["type"] == "LineString"]
        assert [f["properties"]["order"] for f in lines] == list(range(len(one.legs)))
        for f, leg in zip(lines, one.legs):
            assert near(np.array(f["geometry"]["coordinates"]), np.array([wgs.transform(*p) for p in leg.coordinates]))
            if leg.kind == "walk":
                assert f["properties"]["ascent_m"] == pytest.approx(leg.ascent_m)
                assert np.allclose(f["properties"]["profile"], leg.profile)
        names = [n for n in tracks if n.startswith(jname + " ")]
        assert names == [f"{jname} {i + 1} {leg.kind}" + (f" on {leg.on}" if leg.kind == "walk" else "")
                         for i, leg in enumerate(one.legs)]
        for track, leg in zip(names, one.legs):
            points = tracks[track].findall("g:trkseg/g:trkpt", ns)
            got = [(float(q.get("lon")), float(q.get("lat"))) for q in points]
            assert near(np.array(got), np.array([wgs.transform(*p) for p in leg.coordinates]))
            ele = [float(q.find("g:ele", ns).text) for q in points if q.find("g:ele", ns) is not None]
            assert ele == (pytest.approx(leg.elevations, abs=.006) if leg.kind == "walk" else [])
        parking = [f for f in features if f["properties"]["kind"] == "parking"]
        if one.parking:
            point = wgs.transform(*one.parking["point"])
            assert near(tuple(parking[0]["geometry"]["coordinates"]), point)
            w = waypoints[f"{jname} parking"]
            assert near((float(w.get("lon")), float(w.get("lat"))), point)
            assert parking[0]["properties"]["evidence"] == one.parking["evidence"]
        else:
            assert parking == [] and f"{jname} parking" not in waypoints
        if one.legs:  # the journey runs from the requested origin to the requested destination
            assert near(lines[0]["geometry"]["coordinates"][0], wgs.transform(*case.origin))
            assert near(lines[-1]["geometry"]["coordinates"][-1], wgs.transform(*case.destination))


# --- B3: extra answers from the same search ---

def _j0_dist(case, prepared):
    """J0's least effort to the goal from every state (a full reverse Dijkstra on the walking grid)."""
    return reference.reverse(walking_grid(case), params(), prepared.goal, prepared.network,
                             approach_grid=case.grid if prepared.endpoints.get("destination_exit") else None)


def _j0_stop_totals(case, prepared, dist, policy):
    """{stop vertex: J0's least total effort through it} (walk to the car, drive, parking, walk to the goal)."""
    dparams = DriveParams.from_drive(case.drive)
    access = j0_access(case, prepared)
    reached = reference.drive(prepared.vehicle, dparams, prepared.start, policy)
    totals = {}
    for v, node, klass in prepared.vehicle.stops.tolist():
        if v in reached and (policy != "conservative" or klass == PARKING_CONFIRMED) and node in dist:
            totals[v] = min(totals.get(v, math.inf), access + reached[v][0] + dparams.parking_min + dist[node])
    return totals


def _check_ranking(ranking, totals, one=None):
    listed = [(o["vertex"], o["effort_min"]) for o in ranking["options"]]
    assert [o["rank"] for o in ranking["options"]] == list(range(1, len(listed) + 1))
    assert len(listed) <= engine.PARKING_RANKS and len({v for v, _ in listed}) == len(listed)
    assert [t for _, t in listed] == sorted(t for _, t in listed)
    for v, t in listed:  # every listed stop at J0's total
        assert t == pytest.approx(totals[v], rel=1e-9, abs=1e-12)
    last = listed[-1][1] if len(listed) == engine.PARKING_RANKS else math.inf
    missing = [t for v, t in totals.items() if v not in dict(listed) and t < last - 1e-9]
    if ranking["status"] == "complete":  # exactly J0's cheapest stops
        assert [t for _, t in listed] == pytest.approx(sorted(totals.values())[:engine.PARKING_RANKS], rel=1e-9)
    else:  # a stop left out that ranks is one the search did not settle, no cheaper than its bound
        assert ranking["status"] == "partial" and ranking["unsettled_bound_min"] < last
        assert all(t >= ranking["unsettled_bound_min"] - 1e-9 for t in missing)
    if one is not None and one.parking and one.stats["search_status"] == "optimal":
        assert listed[0][0] == one.parking["vertex"] and listed[0][1] == pytest.approx(one.effort_min, rel=1e-9)


@pytest.mark.parametrize("name", ["competing", "junction_budget", "parking_documented", "policies", "park_outside",
                                  "gap_by_stop", "parallel_roads", "walk_wins", "excluded_road"])
def test_ranked_parking_lists_the_cheapest_stops_at_j0s_totals(name):
    native()
    case = JOURNEY_FIXTURES[name]()
    prepared = snapped(case)
    dist = _j0_dist(case, prepared)
    result = run(case)
    for jname, one in _journeys(result).items():
        policy = engine.POLICY[jname]
        if policy is None or prepared.start is None:
            assert one.parking_options == {}
            continue
        _check_ranking(one.parking_options, _j0_stop_totals(case, prepared, dist, policy), one)


def test_a_limit_leaves_the_ranking_partial_and_every_listed_stop_exact(monkeypatch):
    native()
    _unlimited_drives(monkeypatch)
    case = JOURNEY_FIXTURES["competing"]()
    prepared = snapped(case)
    dist = _j0_dist(case, prepared)
    totals = _j0_stop_totals(case, prepared, dist, "primary")
    total = run(case).stats["expanded"]
    statuses = set()
    for limit in range(1, total + 1, max(1, total // 40)):
        ranking = run(case, search=Search(max_expansions=limit)).parking_options
        statuses.add(ranking["status"])
        _check_ranking(ranking, totals)
    assert statuses == {"partial", "complete"}


def test_a_drive_limit_leaves_the_ranking_partial_without_a_bound(monkeypatch):
    native()
    original = engine.drive
    monkeypatch.setattr(engine, "drive", lambda vehicle, p, start, policy="primary", search=None, target=None:
                        original(vehicle, p, start, policy, Search(max_expansions=2), target))
    ranking = run(JOURNEY_FIXTURES["competing"]()).parking_options
    assert ranking["status"] == "partial" and ranking["unsettled_bound_min"] is None and "drive" in ranking["reason"]


@pytest.mark.parametrize("name", ["competing", "parallel_roads", "parking_documented", "gap_by_stop"])
def test_a_kept_search_gives_the_same_ranking_and_field_on_its_next_query(name):
    native()
    case = JOURNEY_FIXTURES[name]()
    prepared = snapped(case)
    dist = _j0_dist(case, prepared)
    kept = engine.native().KeptSearch()
    run(case, kept=kept)
    again = run(case, kept=kept, accessibility=True)  # decided at once from the kept labels
    _check_ranking(again.parking_options, _j0_stop_totals(case, prepared, dist, "primary"), again)
    field = again.accessibility
    for (r, c), value in np.ndenumerate(field["effort_min"]):
        if field["state"][r, c] == engine.SETTLED:
            assert float(value) == pytest.approx(dist[(r, c)], rel=1e-6, abs=1e-6)
        else:
            assert dist.get((r, c), math.inf) >= field["frontier_min"] - 1e-9


def test_ranked_parking_is_unavailable_for_the_a_star_strategies():
    native()
    result = run(JOURNEY_FIXTURES["competing"](), search=Search(strategy="forward_astar"))
    assert result.parking_options["status"] == "unavailable" and result.parking_options["options"] == []


@pytest.mark.parametrize("name", ["competing", "ringed_goal", "walled_origin", "steep_destination",
                                  "destination_excluded", "gap_by_stop"])
def test_the_accessibility_field_holds_j0s_effort_where_settled(name):
    native()
    case = JOURNEY_FIXTURES[name]()
    prepared = snapped(case)
    dist = _j0_dist(case, prepared)
    field = run(case, accessibility=True).accessibility
    assert field["status"] == "ok" and field["state"].shape == case.grid.shape
    state, effort_ = field["state"], field["effort_min"]
    for r, c in np.ndindex(case.grid.shape):
        truth = dist.get((r, c), math.inf)
        if state[r, c] == engine.SETTLED:
            assert truth <= field["frontier_min"] + 1e-9
            assert float(effort_[r, c]) == pytest.approx(truth, rel=1e-6, abs=1e-6)
        else:
            assert math.isnan(effort_[r, c]) and truth >= field["frontier_min"] - 1e-9
            if state[r, c] == engine.UNREACHABLE:
                assert math.isinf(truth), (r, c)
    if field["drained"]:  # the heap ran empty: nothing is left unsettled
        assert field["counts"]["unsettled"] == 0
    assert sum(field["counts"].values()) == state.size
    if name == "ringed_goal":  # the barrier ring: the search runs out and everything else is unreachable
        assert field["drained"] and field["counts"]["settled"] == 1


def test_an_accessibility_field_before_any_label_leaves_every_open_cell_unsettled(monkeypatch):
    native()
    _unlimited_drives(monkeypatch)
    case = JOURNEY_FIXTURES["competing"]()
    result = run(case, search=Search(memory_limit_mb=.01), accessibility=True)
    assert result.stats["search_status"] == "limit"
    field = result.accessibility
    assert field["counts"]["settled"] == 0 and field["frontier_min"] is None
    assert field["counts"]["unsettled"] == int((case.grid.movement == 0).sum())


def test_the_shorter_drive_alternative_drives_less_on_the_same_search():
    native()
    case = JOURNEY_FIXTURES["competing"]()
    result = run(case, shorter_drive=True)
    alternative = result.alternatives["shorter_drive"]
    alt = alternative["journey"]
    weight = case.drive.shorter_drive_weight
    assert weight > 0 and alternative["weight"] == weight
    # the same journey as a fresh search with weight effort minutes added per driving minute, at its true effort
    weighted = replace(case.drive, shorter_drive_weight=0., **{f"{s}_effort": getattr(case.drive, f"{s}_effort") + weight
                                                               for s in ("paved", "loose", "rough", "poor")})
    fresh = run(case, drive=weighted)
    assert alt.stats["states"] == fresh.stats["states"] and alt.stats["drive_edges"] == fresh.stats["drive_edges"]
    assert alt.effort_min == pytest.approx(fresh.effort_min - weight * fresh.totals["driving_min"], rel=1e-9)
    prepared = snapped(case)
    replay = validation.replay_journey(case.grid, prepared.network, prepared.vehicle, params(),
                                       DriveParams.from_drive(case.drive), "primary", alt.stats["states"],
                                       alt.stats["drive_edges"], prepared.start, alt.stats["stop"],
                                       origin=case.origin, goal=prepared.goal, path=alt.stats["origin_path"],
                                       exit=alt.stats["origin_exit"])
    assert replay.feasible and replay.effort_min == pytest.approx(alt.effort_min, rel=1e-9)
    # A (7.2 min) for least effort; B (4.92 min) once driving time weighs more
    assert [leg.road_ids for leg in result.legs if leg.kind == "drive"][0][-1] == "dra:A"
    assert [leg.road_ids for leg in alt.legs if leg.kind == "drive"][0][-1] == "dra:B"
    assert alternative["minutes_saved"] == pytest.approx(result.totals["driving_min"] - alt.totals["driving_min"])
    assert alternative["minutes_saved"] > 2 and alternative["reduces_driving"]
    assert alternative["extra_effort_min"] == pytest.approx(alt.effort_min - result.effort_min) and \
        alternative["extra_effort_min"] >= 0  # the primary is the least effort
    vehicle = prepared.vehicle
    shared = set(result.stats["drive_edges"]) & set(alt.stats["drive_edges"])
    assert alternative["shared_km"] == pytest.approx(sum(float(vehicle.length_m[e]) for e in shared) / 1000)
    assert alternative["same_parking"] is False and alt.comparisons == {} and alternative["walks"] is False
    # nothing of the weighted search's own figures is reported: they would bound the weighted effort, not this one
    assert alt.parking_options == {} and alt.stats["trace"] is None
    assert alt.stats["lower_bound_min"] is None and alt.stats["weighted_by"] == weight
    assert not [f for f in to_geojson(result)["features"]
                if f["properties"].get("journey") == "shorter_drive" and f["properties"]["kind"] == "parking_option"]


def test_a_shorter_drive_stopped_by_a_limit_claims_no_bound():
    # the weighted search's lower bound bounds the weighted effort, not the true one the alternative reports
    native()
    case = JOURNEY_FIXTURES["competing"]()
    primary = run(case)
    weight = case.drive.shorter_drive_weight
    full = engine.shorter_drive_alternative(primary, weight, lambda ds: run(case, drive=ds), case.drive)
    limited = []
    for n in range(1, full["journey"].stats["expanded"], 7):
        out = engine.shorter_drive_alternative(primary, weight, lambda ds: run(case, drive=ds,
                                                                               search=Search(max_expansions=n)), case.drive)
        if out["status"] == "limit" and out["journey"].legs:
            limited.append(out)
    assert limited
    for out in limited:
        alt = out["journey"]
        assert alt.stats["lower_bound_min"] is None and alt.effort_min >= full["journey"].effort_min * (1 - 1e-12)
        assert not [w for w in alt.warnings if "costs less" in w]
        assert [w for w in alt.warnings if w.startswith("The shorter-drive search stopped")]
    assert engine.shorter_drive_alternative(limited[0]["journey"], weight, None, case.drive)["reason"] == \
        "the primary journey was not proven"


def test_a_shorter_drive_that_walks_saves_every_driving_minute():
    native()
    case = JOURNEY_FIXTURES["competing"]()
    result = run(case, shorter_drive=True, drive=replace(case.drive, shorter_drive_weight=100.))
    alternative = result.alternatives["shorter_drive"]
    alt = alternative["journey"]
    assert alternative["walks"] and not [leg for leg in alt.legs if leg.kind == "drive"]
    assert alt.effort_min == pytest.approx(result.comparisons["walk_only"].effort_min, rel=1e-9)
    assert alternative["minutes_saved"] == pytest.approx(result.totals["driving_min"]) and alternative["reduces_driving"]
    assert alternative["shared_km"] == 0 and alternative["shared_share"] is None


def test_no_shorter_drive_without_a_drive_or_a_weight():
    native()
    walks = run(JOURNEY_FIXTURES["walk_wins"](), shorter_drive=True).alternatives["shorter_drive"]
    assert walks["status"] == "not_applicable" and walks["journey"] is None
    case = JOURNEY_FIXTURES["competing"]()
    assert run(case, shorter_drive=True, drive=replace(case.drive, shorter_drive_weight=0.)).alternatives == {}
    assert run(case).alternatives == {}  # only when asked for


def test_exports_carry_the_ranking_the_alternative_and_the_field_summary():
    import json
    native()
    result = run(JOURNEY_FIXTURES["competing"](), shorter_drive=True, accessibility=True)
    out = json.loads(json.dumps(to_json(result)))
    assert out["parking_options"]["options"][0]["vertex"] == result.parking["vertex"]
    assert out["alternatives"]["shorter_drive"]["journey"]["effort_min"] == pytest.approx(
        result.alternatives["shorter_drive"]["journey"].effort_min)
    assert set(out["accessibility"]) == {"status", "frontier_min", "drained", "counts"}
    collection = json.loads(json.dumps(to_geojson(result)))
    options = [f for f in collection["features"] if f["properties"]["kind"] == "parking_option"
               and f["properties"]["journey"] == "primary"]
    assert [f["properties"]["rank"] for f in options] == list(range(1, len(options) + 1))
    assert any(f["properties"]["journey"] == "shorter_drive" for f in collection["features"])
    assert collection["properties"]["alternatives"]["shorter_drive"]["reduces_driving"] is True
    ns = {"g": "http://www.topografix.com/GPX/1/1"}
    names = [t.find("g:name", ns).text for t in ET.fromstring(to_gpx(result)).findall("g:trk", ns)]
    assert "shorter_drive 2 drive" in names
