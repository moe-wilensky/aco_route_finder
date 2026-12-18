"""Water (completion plan A1): which mapped water stops a walker, which crossings carry one, and that the builder,
the native search, J0 and the replay against the raw layers agree on it."""
from dataclasses import replace

import numpy as np
import pytest
import reference
import shapely
from fixtures import X0, Y0, dra, local_area, lonlat, write_extract

from least_effort import engine, geodata, network, osm_vehicle, validation, vehicle
from least_effort.contract import (ASSUMED_BRIDGE, BARRIER, BRIDGE, GATE_UNKNOWN, OPEN, UNKNOWN, EffortParams, Leg, TerrainGrid,
                                   WaterLayers)
from least_effort.network import Line
from least_effort.settings import Network as NetworkSettings
from least_effort.settings import Settings
from least_effort.settings import Water as Rules
from least_effort.water import CLASSES, Water

ROW = Y0 - 255  # the endpoints' row: the mapped line runs along it from start to end
RIVER = [(X0 + 440, Y0 + 50), (X0 + 460, Y0 + 50), (X0 + 460, Y0 - 550), (X0 + 440, Y0 - 550)]  # 20 m wide, across the area
CENTRE = [(X0 + 450, Y0 + 50), (X0 + 450, Y0 - 550)]
LINE = [(X0 + 255, ROW), (X0 + 645, ROW)]
TRAIL = dra(1, "trail")


def defaults():
    return EffortParams.from_settings(Settings())


def index(area, bridges=(), cliffs=(), gated=()):
    """The OpenStreetMap vehicle index with footbridges, cliffs and service roads with a gate of unknown state in
    the middle along the given projected lines."""
    pytest.importorskip("osmium")
    nodes, ways = [], []
    for tags, lines in (({"highway": "footway", "bridge": "yes"}, bridges), ({"natural": "cliff"}, cliffs),
                        ({"highway": "service"}, gated)):
        for line in lines:
            ids = range(len(nodes) + 1, len(nodes) + 1 + len(line))
            nodes += [(i, x, y, {"barrier": "gate"} if lines is gated and k == len(line) // 2 else {})
                      for k, (i, (x, y)) in enumerate(zip(ids, line))]
            ways.append((len(ways) + 1, list(ids), tags))
    path = area.settings.work_dir + "/x.osm.pbf"
    write_extract(path, nodes or [(1, X0, Y0, {})], ways)
    lon, lat = lonlat(X0, Y0)
    ring = [[lon - 1, lat - 1], [lon + 1, lat - 1], [lon + 1, lat + 1], [lon - 1, lat + 1]]
    osm_vehicle.build_index(path, area.settings, [[ring, False]])


def river_area(tmp_path, magnitude, properties=TRAIL, osm=(), bridges=None, cliffs=(), line=LINE, **layers):
    """local_area cut in two by a river with a stream of `magnitude` along it, and one mapped line (a DRA one with
    `properties`, or `osm` tags) over it from start to end; bridges: the OpenStreetMap bridges mapped (None: no
    vehicle index). Returns (area, grid, grid info, network, network info)."""
    area = local_area(tmp_path)
    area.write_layers(**({"lakes": [], "rivers": [RIVER], "streams": [(CENTRE, magnitude)]} | layers))
    area.write_roads([] if osm else [(properties, line)])
    area.write_osm([(7, dict(osm), range(100, 100 + len(line)), line)] if osm else [])
    if bridges is not None:
        index(area, bridges, cliffs)
    grid, info = geodata.prepare_grid(area.settings, 10)
    return area, grid, info, *geodata.prepare_network(area.settings, grid, info, NetworkSettings())


def walk(area, grid, info, net, net_info):
    """The native walk, equal to J0 and replayed to its cost and against the raw water layers."""
    ends = info["endpoints"]
    result = engine.walk(grid, defaults(), *ends, network=net, network_info=net_info, fixed_area=True, grid_info=info)
    cost, _ = reference.walk(grid, defaults(), *ends, network=net)
    assert bool(result.legs) == np.isfinite(cost)
    if result.legs:
        assert result.effort_min == pytest.approx(cost, rel=1e-9)
        replayed = validation.replay_walk(grid, net, result.stats["states"], defaults())
        assert replayed.effort_min == pytest.approx(cost, rel=1e-9)
        water = validation.replay_water(*geodata.water_evidence(area.settings, grid), Rules(), grid, replayed, result.legs, net)
        assert water.feasible, water.reason
    return result


# --- Which water stops a walker ---

def square(x, y, size=100.):
    return shapely.box(x, y, x + size, y + size)


def test_each_kind_of_water_stops_a_walker_by_its_rule():
    through = lambda x: shapely.LineString([(x + 50, -10), (x + 50, 110)])
    layers = WaterLayers(
        lakes=[square(0, 0)],
        # Rivers with a largest magnitude of 99 (two streams), 100, none inside (one runs along the outline), not given.
        rivers=[square(200, 0), square(400, 0), square(600, 0), square(800, 0)],
        streams=[through(200), through(200), through(400), shapely.LineString([(600, -50), (600, 150)]), through(800)],
        magnitudes=[5, 99, 100, 3, float("nan")])
    water = Water(layers)
    assert [(i["water"], i["magnitude"]) for i in water.items] == [
        ("lake", None), ("river", 100), ("river", None), ("river", None), ("stream", 100), ("stream", None)]
    closed = water.blocked_cells((12, 100), 10., 0., 110.)
    assert [bool(closed[6, c]) for c in (5, 25, 45, 65, 85, 35)] == [True, False, True, True, True, False]
    assert not Water(layers, Rules(max_foot_magnitude=101)).blocked_cells((12, 100), 10., 0., 110.)[6, 45]


def judge(water, *edges, structure=False, drivable=False):
    a, b = np.array(edges, float).transpose(1, 0, 2)
    n = len(edges)
    return [CLASSES[k] for k in water.judge(a, b, [False] * n, [structure] * n, [drivable] * n)[0]]


def test_a_line_within_five_metres_of_the_shore_stays_open_unless_it_crosses_a_major_stream():
    water = Water(WaterLayers(lakes=[square(0, 0)], streams=[shapely.LineString([(50, 98), (50, 200)])], magnitudes=[100]))
    along = lambda depth: ((10, 100 - depth), (20, 100 - depth))
    assert judge(water, along(-1), along(4.9), along(5.1)) == ["dry", "shore", "blocked"]
    assert judge(water, ((45, 99), (55, 99))) == ["blocked"]  # 1 m in, but over the stream
    assert judge(Water(WaterLayers(lakes=[square(0, 0)]), Rules(shore_m=0)), along(1)) == ["blocked"]


def test_a_bridge_documents_only_the_parts_within_reach():
    bridge = shapely.LineString([(0, 120), (100, 120)])
    water = Water(WaterLayers(lakes=[square(0, 0)], bridges=[bridge]))
    up = [((50, y), (50, y + 10)) for y in (90, 80)]  # the second reaches 40 m from the bridge
    assert judge(water, ((10, 101), (20, 101)), *up) == ["dry", "blocked", "blocked"]
    water = Water(WaterLayers(lakes=[square(0, 0)], bridges=[bridge]), Rules(bridge_match_m=30))
    assert judge(water, *up) == ["documented_bridge", "blocked"]
    assert judge(water, up[1], drivable=True) == ["assumed_bridge"]
    assert judge(water, up[1], structure=True, drivable=True) == ["documented_bridge"]


# --- The gap analysis' example ---

def test_the_gap_analysis_ford_is_refused_to_a_trail_and_flagged_on_a_road():
    mask = np.zeros((12, 12), np.uint8)
    mask[:, 4:8] = BARRIER
    grid = TerrainGrid(np.zeros((12, 12)), mask, 10., 0., 120., "EPSG:3005")
    layers = WaterLayers(lakes=[shapely.box(41, 0, 79, 120)])
    for drivable in (False, True):
        found = {}
        line = Line("a", np.array([[5., 55.], [115., 55.]]), 0, drivable=drivable)
        net = network.build([line], grid, 30, water=Water(layers), crossings=found)
        assert [r["line"] for r in found["assumed_bridges" if drivable else "blocked"]] == ["a"]
        if not engine.available():
            continue
        result = engine.walk(grid, defaults(), (6, 1), (6, 10), network=net, fixed_area=True)
        if drivable:
            assert result.status == "optimal" and "assumed bridge" in result.warnings[0]
            assert result.legs[1].assumed_bridges == [(65., 55.)]  # the third of the four edges over the water
        else:
            assert result.status == "infeasible" and not result.legs


# --- From the cached layers to the walk ---

def test_a_trail_over_a_major_river_without_a_bridge_carries_no_walk(tmp_path):
    pytest.importorskip("least_effort_native")
    result = walk(*river_area(tmp_path, 100))
    assert not result.legs and result.status == "incomplete_coverage"  # no bridge index: one may be mapped
    assert any("osm_bridges" in w for w in result.warnings)


def test_the_blocked_crossing_is_named_once_every_source_is_loaded(tmp_path):
    pytest.importorskip("least_effort_native")
    result = walk(*river_area(tmp_path, 100, bridges=[]))
    assert result.status == "infeasible"
    crossing, = result.coverage["blocked_crossings"]
    assert (crossing["line"], crossing["name"], crossing["magnitude"]) == ("dra:1", "Test rivers", 100)
    assert crossing["point"] == pytest.approx([X0 + 450, ROW], abs=6) and crossing["distance_m"] < 10
    assert any("dra:1 at Test rivers (stream magnitude 100)" in w for w in result.warnings)


@pytest.mark.parametrize("properties, osm", [(TRAIL, ()), (None, {"highway": "path"})], ids=["dra", "osm"])
@pytest.mark.parametrize("off, carried", [(9, True), (25, False)])
def test_an_openstreetmap_bridge_within_20_m_documents_a_trails_crossing(tmp_path, properties, osm, off, carried):
    pytest.importorskip("least_effort_native")
    bridge = [(X0 + 435, ROW + off), (X0 + 465, ROW + off)]
    area, grid, info, net, net_info = river_area(tmp_path, 4361, properties, osm, bridges=[bridge])
    result = walk(area, grid, info, net, net_info)
    assert bool(result.legs) == carried
    assert (net.edge_flags == BRIDGE).any() == carried and not (net.edge_flags == ASSUMED_BRIDGE).any()
    if carried:
        assert result.status == "optimal" and not result.warnings and not result.legs[1].assumed_bridges


def test_a_river_of_magnitude_99_can_be_crossed_anywhere_on_foot(tmp_path):
    case = river_area(tmp_path, 99)
    assert (case[1].mask == OPEN).all() and case[4]["water"]["classes"]["small_stream"]["edges"] > 0
    if engine.available():
        assert walk(*case).status == "optimal"


def test_a_stream_blocks_from_the_threshold_up_and_the_threshold_is_a_setting(tmp_path):
    for magnitude, blocked in ((99, False), (100, True)):
        (tmp_path / str(magnitude)).mkdir()
        area, grid, *_ = river_area(tmp_path / str(magnitude), magnitude, rivers=[])
        assert (grid.mask == BARRIER).any() == blocked
    grid, info = geodata.prepare_grid(area.settings, 10, water_settings=Rules(max_foot_magnitude=101))
    assert not info["cache_hit"] and not (grid.mask == BARRIER).any()
    net, info = geodata.prepare_network(area.settings, grid, info, NetworkSettings(), water_settings=Rules(max_foot_magnitude=101))
    assert not info["cache_hit"] and not info["water"]["blocked"]


def test_a_missing_stream_layer_is_never_dry_ground(tmp_path):
    area = local_area(tmp_path)
    area.write_layers(lakes=[], rivers=[])  # streams never fetched
    area.write_roads([(TRAIL, LINE)])
    area.write_osm([])
    grid, info = geodata.prepare_grid(area.settings, 10)
    assert info["water"]["streams"] == "unavailable" and not info["water_known"] and (grid.mask == UNKNOWN).all()
    net, net_info = geodata.prepare_network(area.settings, grid, info, NetworkSettings())
    classes = net_info["water"]["classes"]
    assert classes["unknown"]["edges"] == len(net.edges) > 0 and classes["dry"]["edges"] == 0
    if engine.available():  # the path's own edges count too, not only the open ground at its ends
        result = walk(area, grid, info, net, net_info)
        assert result.status == "incomplete_coverage" and result.coverage["unknown_cells_on_path"] > 30


@pytest.mark.parametrize("streams, status", [(None, "incomplete_coverage"), ([(CENTRE, 100)], "infeasible")],
                         ids=["missing", "loaded"])
@pytest.mark.parametrize("trail", [LINE, LINE[:1] + [(X0 + 400, ROW)]], ids=["over-the-river", "short-of-it"])
def test_a_river_of_unknown_size_for_want_of_streams_leaves_the_answer_incomplete(tmp_path, capsys, trail, streams, status):
    pytest.importorskip("least_effort_native")
    area = local_area(tmp_path)
    area.write_layers(lakes=[], rivers=[RIVER], **({"streams": streams} if streams else {}))
    area.write_roads([(TRAIL, trail)])
    area.write_osm([])
    index(area)
    grid, info = geodata.prepare_grid(area.settings, 10)
    assert (grid.mask == BARRIER).any()
    net, net_info = geodata.prepare_network(area.settings, grid, info, NetworkSettings())
    for result in (walk(area, grid, info, net, net_info),
                   engine.walk(grid, defaults(), *info["endpoints"], fixed_area=True, grid_info=info)):
        assert not result.legs and result.status == status
        assert any("streams" in w for w in result.warnings) == (status == "incomplete_coverage")
    if streams is None:  # the CLI, from the info.json cached beside the grid, and a journey say so too
        from least_effort import __main__ as cli
        ends = [",".join(map(str, grid.centre(*cell))) for cell in info["endpoints"]]
        path = f"{area.settings.work_dir}/least-effort/terrain/{info['cache_key']}/grid.npz"
        assert cli.main(["walk", "--grid", path, "--from", ends[0], "--to", ends[1], "--fixed-area"]) == 0
        assert '"incomplete_coverage"' in capsys.readouterr().out
        effort = Settings()
        effort.area.max_buffer_m = 200.
        journey, _ = geodata.journey(area.settings, effort, 10, fetch=False)
        assert journey.status == "incomplete_coverage" and any("streams" in w for w in journey.warnings)


def test_without_the_vehicle_index_nothing_is_said_to_be_unmapped(tmp_path):
    pytest.importorskip("least_effort_native")
    area, grid, info, net, net_info = river_area(tmp_path, 4361, dra(1))
    result = walk(area, grid, info, net, net_info)
    assert result.status == "optimal"  # bridges could only take the flag away, not change the walk
    assert any("assumed bridge" in w and "were not loaded" in w for w in result.warnings)
    assert any("cliffs" in w for w in result.warnings) and not any("no bridge is mapped" in w for w in result.warnings)


@pytest.mark.parametrize("properties, osm", [(dra(1, "resource", "overgrown"), ()), (None, {"highway": "track"})],
                         ids=["uncertain-road", "osm-track"])
def test_a_drivable_road_over_a_major_river_has_an_assumed_bridge(tmp_path, properties, osm):
    pytest.importorskip("least_effort_native")
    result = walk(*river_area(tmp_path, 4361, properties, osm, bridges=[]))
    road, = [leg for leg in result.legs if leg.on == "network"]
    (x, y), = road.assumed_bridges
    assert (x - X0, y) == (pytest.approx(450, abs=6), pytest.approx(ROW, abs=.1))
    assert result.status == "optimal"  # a warning, not a data gap
    assert any("1 assumed bridge:" in w and "no bridge is mapped" in w for w in result.warnings)
    assert not any("cliffs" in w for w in result.warnings)


def test_a_shoreline_trail_that_only_shares_cells_with_the_lake_stays_open(tmp_path):
    pytest.importorskip("least_effort_native")
    # The lake ends 2 m south of the trail: its raster closes the trail's cells, the trail itself stays dry.
    lake = [(X0 + 300, ROW - 2), (X0 + 600, ROW - 2), (X0 + 600, ROW - 200), (X0 + 300, ROW - 200)]
    area, grid, info, net, net_info = river_area(tmp_path, 1, rivers=[], streams=[], lakes=[lake], bridges=[])
    classes = net_info["water"]["classes"]
    assert classes["raster_contact"]["m"] == pytest.approx(300, abs=15) and classes["blocked"]["edges"] == 0
    result = walk(area, grid, info, net, net_info)
    assert result.status == "optimal" and max(leg.length_m for leg in result.legs if leg.on == "network") > 300


def test_mapped_cliffs_close_open_ground_but_not_a_mapped_trail(tmp_path):
    pytest.importorskip("least_effort_native")
    cliff = [(X0 + 350, Y0 + 50), (X0 + 350, Y0 - 550)]
    area, grid, info, net, net_info = river_area(tmp_path, 1, rivers=[], streams=[], bridges=[], cliffs=[cliff])
    assert info["cliffs"] == "available" and (grid.mask == BARRIER).any(axis=1).all()
    assert engine.walk(grid, defaults(), *info["endpoints"], fixed_area=True).status == "infeasible"
    assert walk(area, grid, info, net, net_info).status == "optimal"


def test_a_new_vehicle_index_rebuilds_the_grid_and_the_network(tmp_path):
    area, _, before, _, net_before = river_area(tmp_path, 100)
    assert net_before["water"]["blocked"] and before["cliffs"] == "unavailable"
    index(area, [[(X0 + 435, ROW), (X0 + 465, ROW)]])
    grid, info = geodata.prepare_grid(area.settings, 10)
    _, net_info = geodata.prepare_network(area.settings, grid, info, NetworkSettings())
    assert not info["cache_hit"] and not net_info["cache_hit"] and not net_info["water"]["blocked"]


# --- Driving ---

def drive_over(tmp_path, bridges=(), gated=(), crossing="local"):
    """A journey that drives round to the end over the river; crossing: the road class of the stretch over it."""
    area = local_area(tmp_path)
    area.write_layers(lakes=[], rivers=[RIVER], streams=[(CENTRE, 4361)])
    # From beside the start west out of the grid, round and back over the river to the end.
    west, east = (X0 + 400, ROW + 100), (X0 + 500, ROW + 100)
    roads = [(dra(1), [(X0 + 255, ROW), (X0 - 300, ROW), (X0 - 300, ROW + 100), west]), (dra(2, crossing), [west, east]),
             (dra(3), [east, (X0 + 645, ROW + 100), (X0 + 645, ROW)])]
    area.write_road_tiles(roads, (X0 - 3000, Y0 - 3000, X0 + 3500, Y0 + 3000))
    area.write_osm([])
    index(area, bridges, gated=gated)
    effort = Settings()
    effort.area.max_buffer_m = 200.
    effort.drive.road_margin_m = effort.drive.max_road_margin_m = 1000.
    return area, effort, *geodata.journey(area.settings, effort, 10, fetch=False)


def replayed_journey(effort, result, context):
    from least_effort import benchmark
    from least_effort.contract import DriveParams
    prepared = benchmark._snapped(context, effort)
    ped, cars = prepared.network, prepared.vehicle
    replay = validation.replay_journey(context["grid"], ped, cars, defaults(), DriveParams.from_drive(effort.drive), "primary",
                                       result.stats["states"], result.stats.get("drive_edges"),
                                       prepared.start if result.parking else None, result.stats.get("stop"),
                                       origin=context["origin"], goal=prepared.goal, path=result.stats["origin_path"])
    return replay, lambda legs: benchmark.journey_water(context, effort, replay, legs, ped, cars)


def test_a_drive_reports_its_assumed_bridges_and_what_was_not_checked(tmp_path):
    pytest.importorskip("least_effort_native")
    _, effort, result, context = drive_over(tmp_path)
    k, drive = next((k, leg) for k, leg in enumerate(result.legs) if leg.kind == "drive")
    (x, y), = drive.assumed_bridges
    assert (x - X0, y) == (pytest.approx(450, abs=6), pytest.approx(ROW + 100, abs=.1))
    west = context["grid"].origin_x - (X0 - 300)  # the road outside the grid: both legs west of it and the link
    assert drive.water_unchecked_m == pytest.approx(2 * west + 100, abs=1)
    assert any("The drive crosses water on 1 assumed bridge:" in w for w in result.warnings)
    assert any("were not checked" in w for w in result.warnings)
    _, water = replayed_journey(effort, result, context)
    assert water(result.legs) == {"feasible": True, "assumed": 1, "reason": None}
    silent = [*result.legs[:k], replace(drive, assumed_bridges=[]), *result.legs[k + 1:]]
    assert "0 assumed bridges reported, 1 crossed" in water(silent)["reason"]
    flags = context["vehicle"].edge_flags  # the replay takes a bridge from the road's own record, not from the network
    flags[flags & ASSUMED_BRIDGE != 0] = BRIDGE
    _, water = replayed_journey(effort, result, context)
    assert "without a known bridge" in water(silent)["reason"]


def test_a_bridge_documents_a_drives_crossing(tmp_path):
    pytest.importorskip("least_effort_native")
    _, effort, result, context = drive_over(tmp_path, [[(X0 + 435, ROW + 100), (X0 + 465, ROW + 100)]])
    assert not any(leg.assumed_bridges for leg in result.legs) and not (context["vehicle"].edge_flags & ASSUMED_BRIDGE).any()
    assert replayed_journey(effort, result, context)[1](result.legs)["feasible"]


@pytest.mark.parametrize("gated, crossing", [([[(X0 + 400, ROW + 100), (X0 + 450, ROW + 100), (X0 + 500, ROW + 100)]], "local"),
                                             ([], "ramp")], ids=["gate-on-the-bridge", "road-only-cars-may-use"])
def test_the_replay_follows_a_drive_through_a_gate_and_over_a_ramp(tmp_path, gated, crossing):
    pytest.importorskip("least_effort_native")
    _, effort, result, context = drive_over(tmp_path, gated=gated, crossing=crossing)
    cars = context["vehicle"]
    driven = cars.edge_flags[result.stats["drive_edges"]]
    assert ((driven & GATE_UNKNOWN) != 0).any() == bool(gated) and ((driven & ASSUMED_BRIDGE) != 0).any()
    water = replayed_journey(effort, result, context)[1](result.legs)
    drive = next(leg for leg in result.legs if leg.kind == "drive")
    assert water["feasible"] and water["assumed"] == len(drive.assumed_bridges) > 0


def test_an_edge_split_twice_keeps_valid_flags_and_a_flag_in_a_dry_cell_is_refused():
    layers = WaterLayers(lakes=[shapely.box(91, 0, 130, 200)])
    grid = TerrainGrid(np.zeros((8, 10)), np.zeros((8, 10), np.uint8), 25., 0., 200., "EPSG:3005")
    net = network.build([Line("a", np.array([[5., 105.], [245., 105.]]), 0, drivable=True)], grid, 30, water=Water(layers))
    for x in (80., 86.):
        net, _ = network.insert_point(net, (x, 105.), "a")

    def check():
        order = np.argsort(net.nodes[:, 0]).tolist()
        walked = validation.replay_walk(grid, net, order, defaults())
        leg = Leg("walk", [], 0., 0., "network", assumed_bridges=[(105., 105.)])
        return validation.replay_water(layers, {"a": (False, True)}, Rules(), grid, walked, [leg], net)
    assert check().feasible, check().reason
    x = net.nodes[net.edges].mean(axis=1)[:, 0]
    net.edge_flags[(x > 50) & (x < 75)] = ASSUMED_BRIDGE
    assert "none is needed" in check().reason


def test_a_road_split_beside_the_water_keeps_a_valid_flag(tmp_path):
    """The destination 4 m over the river on a road: the road is cut where it meets the river, so the destination
    stands on its flagged part (an assumed bridge) and is reached along it; the flag stays valid."""
    pytest.importorskip("least_effort_native")
    area = local_area(tmp_path)
    area.settings.end_lon, area.settings.end_lat = lonlat(X0 + 444, ROW)
    area.write_layers(lakes=[], rivers=[RIVER], streams=[(CENTRE, 4361)])
    area.write_road_tiles([(dra(1), LINE)], (X0 - 3000, Y0 - 3000, X0 + 3500, Y0 + 3000))
    area.write_osm([])
    index(area)
    effort = Settings()
    effort.area.max_buffer_m = 200.
    effort.drive.road_margin_m = effort.drive.max_road_margin_m = 1000.
    result, context = geodata.journey(area.settings, effort, 10, fetch=False)
    assert result.legs and result.endpoints["destination_joins"][0]["status"] == "on an assumed bridge"
    water = replayed_journey(effort, result, context)[1](result.legs)
    assert water["feasible"], water["reason"]


def test_a_drive_round_rivers_of_unknown_size_is_not_proven(tmp_path):
    """A drive-only journey crosses no UNKNOWN cell, but a walk over the unsized river might be cheaper."""
    pytest.importorskip("least_effort_native")
    area = local_area(tmp_path)
    (west, south), (east, north) = lonlat(X0 + 60, Y0 - 450), lonlat(X0 + 840, Y0 - 60)
    area.settings.bounds = [west, south, east, north]
    area.write_layers(lakes=[], rivers=[RIVER])
    far = ROW + 3000
    area.write_road_tiles([(dra(1), [(X0 + 255, ROW), (X0 - 300, ROW), (X0 - 300, far), (X0 + 645, far), (X0 + 645, ROW)])],
                          (X0 - 3000, Y0 - 3000, X0 + 3500, Y0 + 6000))
    area.write_osm([])
    index(area)
    effort = Settings()
    effort.drive.road_margin_m = effort.drive.max_road_margin_m = 4000.
    result, _ = geodata.journey(area.settings, effort, 10, fetch=False)
    assert [leg.kind for leg in result.legs] == ["drive"] and result.coverage["unknown_cells_on_path"] == 0
    assert result.status == "incomplete_coverage" and any("streams" in w for w in result.warnings)


# --- The replay against the raw layers refuses what the builder would have got wrong ---

def test_the_replay_refuses_wrong_flags_and_open_ground_over_water():
    grid = TerrainGrid(np.zeros((12, 12)), np.zeros((12, 12), np.uint8), 10., 0., 120., "EPSG:3005")
    layers = WaterLayers(lakes=[shapely.box(41, 0, 79, 120)])

    def check(flag, kind=(False, True), points=((60., 55.),), layers=layers):
        net = network.build([Line("a", np.array([[5., 55.], [115., 55.]]), 0, drivable=True)], grid, 30, water=Water(WaterLayers(
            lakes=[shapely.box(41, 0, 79, 120)])))
        net.edge_flags[net.edge_flags == ASSUMED_BRIDGE] = flag
        order = np.argsort(net.nodes[:, 0]).tolist()
        walked = validation.replay_walk(grid, net, order, defaults())
        leg = Leg("walk", [], 0., 0., "network", assumed_bridges=list(points))
        return validation.replay_water(layers, {"a": kind}, Rules(), grid, walked, [leg], net)

    assert check(ASSUMED_BRIDGE).feasible
    assert "without a known bridge" in check(0, points=()).reason  # not flagged
    assert "without a known bridge" in check(BRIDGE, points=()).reason  # documented by nothing
    assert check(BRIDGE, kind=(True, False), points=()).feasible  # mapped as a bridge
    assert "no car may use" in check(ASSUMED_BRIDGE, kind=(False, False)).reason
    assert "none is needed" in check(ASSUMED_BRIDGE, layers=WaterLayers()).reason
    assert "no assumed bridge at" in check(ASSUMED_BRIDGE, points=((100., 55.),)).reason
    cells = [(6, c) for c in range(1, 11)]
    walked = validation.replay_walk(grid, None, cells, defaults())
    leg = Leg("walk", [], 0., 0.)
    assert "open ground" in validation.replay_water(layers, {}, Rules(), grid, walked, [leg]).reason
    small = WaterLayers(rivers=layers.lakes, streams=[shapely.LineString([(60, 0), (60, 120)])], magnitudes=[99])
    assert validation.replay_water(small, {}, Rules(), grid, walked, [leg]).feasible
    small.magnitudes[0] = 100
    assert not validation.replay_water(small, {}, Rules(), grid, walked, [leg]).feasible


def _lake_road(bridges=(), parking=(), lake=(101, 299), end=395.):
    """A road from x 5 to `end` along y = 105 over a lake from x lake[0] to lake[1], on a 20 x 40 grid of 10 m cells."""
    water = Water(WaterLayers(lakes=[shapely.box(lake[0], 0, lake[1], 200)], bridges=list(bridges)))
    mask = np.where(water.blocked_cells((20, 40), 10., 0., 200.), BARRIER, OPEN).astype(np.uint8)
    grid = TerrainGrid(np.zeros((20, 40)), mask, 10., 0., 200., "EPSG:3005")
    points = np.array([[5., 105.], [end, 105.]])
    ped = network.build([Line("a", points, 0, drivable=True)], grid, 30, water=water)
    road = vehicle.RoadLine("a", points, vehicle.classify_dra_vehicle("road", "local", "paved"))
    cars, counts = vehicle.build([road], (0., 0., 400., 200.), grid, ped, vehicle.OsmData(parking=list(parking)),
                                 water=water)
    cars, ped = vehicle.attach(cars, ped)
    return grid, ped, cars, counts


def _destination(grid, ped, cars, x):
    from least_effort import endpoints
    from fixtures import journey_drive
    return endpoints.prepare(grid, defaults(), ped, cars, (15., 105.), (x, 105.), journey_drive(), 10.)


@pytest.mark.parametrize("bridges", [(), (shapely.LineString([(95, 105), (305, 105)]),)], ids=["assumed", "documented"])
def test_a_car_does_not_stop_on_a_bridge_over_water(bridges):
    pytest.importorskip("least_effort_native")
    grid, ped, cars, counts = _lake_road(bridges, parking=[(150., 150.)])  # parking beside the water, matched to the road over it
    assert counts["parking"] == 1
    x = cars.nodes[cars.stops[:, 0], 0]
    assert len(x) and not ((x > 101) & (x < 299)).any() and (x == 100).any() and (x == 300).any()  # the ends stay
    prepared = _destination(grid, ped, cars, 200.)
    assert prepared.endpoints["drive_only_stop"] is None


@pytest.mark.parametrize("bridges", [(), (shapely.LineString([(95, 105), (305, 105)]),)], ids=["assumed", "documented"])
def test_lines_are_flagged_only_where_they_lie_over_the_water(bridges):
    """A1's leftover: the edges reaching into the lake (x 100-110 and 290-300) used to be flagged whole, so a
    destination on their dry part got no stop and a walk along it was said to cross an assumed bridge. The lines are
    now split where they meet the lake's outline."""
    grid, ped, cars, _ = _lake_road(bridges)
    for net in (ped, cars):
        flagged = net.edge_flags & (BRIDGE | ASSUMED_BRIDGE) != 0
        x = net.nodes[net.edges[flagged]][..., 0]
        assert x.min() == 101. and x.max() == 299.
        dry = net.nodes[net.edges[~flagged]][..., 0]
        assert ((dry <= 101.) | (dry >= 299.)).all()
    for x in (100.5, 299.5):  # on the road, on dry ground in a closed cell
        prepared = _destination(grid, ped, cars, x)
        assert prepared.endpoints["drive_only_stop"] is not None, x


def test_parking_where_a_road_ends_just_over_a_bridge_stays():
    """The road's last edge starts over the water, so it is flagged; its end is dry ground."""
    for parking in ([], [(309., 110.)]):
        grid, ped, cars, _ = _lake_road(parking=parking, lake=(101, 306.5), end=309.)
        assert len(cars.parking) == len(parking)
        assert cars.nodes[cars.stops[:, 0], 0].max() == 309
        assert _destination(grid, ped, cars, 309.).endpoints["drive_only_stop"] is not None


def test_vehicle_edges_outside_the_grid_are_not_judged():
    grid = TerrainGrid(np.zeros((12, 12)), np.zeros((12, 12), np.uint8), 10., 0., 120., "EPSG:3005")
    water = Water(WaterLayers(lakes=[shapely.box(41, 0, 79, 120), shapely.box(200, 0, 250, 120)]))
    kind = vehicle.classify_dra_vehicle("road", "local", "paved")
    line = vehicle.RoadLine("a", np.array([[5., 55.], [190., 55.], [260., 55.]]), kind)
    built, _ = vehicle.build([line], (0., 0., 300., 120.), grid, None, water=water)
    x = built.nodes[built.edges[built.edge_flags & ASSUMED_BRIDGE != 0]].mean(axis=1)[:, 0]
    assert len(x) and x.min() > 40 and x.max() < 80
