import math
from dataclasses import replace

import numpy as np
import pytest

from aco_router import geodata as aco_geodata
from fixtures import CELL, local_area, plane
from least_effort import geodata
from least_effort.contract import BARRIER, OPEN, UNKNOWN


def test_grid_has_the_dem_the_endpoints_and_mapped_water_as_barriers(tmp_path):
    area = local_area(tmp_path)
    area.write_layers(lakes=[area.lake], rivers=[], streams=[])
    grid, info = geodata.prepare_grid(area.settings, 10)
    dem, metadata, endpoints, _ = aco_geodata.prepare_dem(area.settings)
    assert grid.shape == dem.shape and grid.crs == metadata["crs"] == "EPSG:32611" and grid.cell_m == CELL
    assert info["endpoints"] == [tuple(e) for e in endpoints]
    rows, cols = np.indices(grid.shape)
    x, y = grid.centre(rows, cols)
    np.testing.assert_allclose(grid.elevation, plane(x, y), atol=1e-3)
    inside = (x > 400 + 450_000) & (x < 500 + 450_000) & (y < 5_500_000 - 150) & (y > 5_500_000 - 350)
    assert (grid.mask[inside] == BARRIER).all()
    assert (grid.mask[(x < 380 + 450_000) | (x > 520 + 450_000)] == OPEN).all()  # all_touched widens by < 1 cell
    assert info["water"] == dict.fromkeys(("lakes", "rivers", "streams"), "available") and info["water_known"]
    assert info["barrier_cells"] == int((grid.mask == BARRIER).sum()) and info["unknown_cells"] == 0
    assert info["lidar_share"] == 0 and not info["cache_hit"]

    again, info = geodata.prepare_grid(area.settings, 10)
    assert info["cache_hit"]
    np.testing.assert_array_equal(again.elevation, grid.elevation)
    np.testing.assert_array_equal(again.mask, grid.mask)


def test_missing_water_layers_leave_the_land_unknown(tmp_path):
    area = local_area(tmp_path)
    area.write_layers(lakes=[area.lake])  # rivers never fetched
    grid, info = geodata.prepare_grid(area.settings, 10)
    assert info["water"]["rivers"] == "unavailable" and not info["water_known"]
    assert set(np.unique(grid.mask)) == {BARRIER, UNKNOWN}  # mapped lakes still block
    assert info["unknown_cells"] == int((grid.mask == UNKNOWN).sum())


def test_layers_come_from_the_area_they_were_fetched_for(tmp_path):
    area = local_area(tmp_path)
    area.write_layers(lakes=[area.lake], rivers=[], streams=[])
    wider = replace(area.settings, buffer_m=210)
    _, info = geodata.prepare_grid(wider, 10)
    assert not info["water_known"]  # cached for buffer 200, not 210
    grid, info = geodata.prepare_grid(wider, 10, layer_settings=area.settings)
    assert info["water_known"] and info["barrier_cells"] > 0


def test_cells_outside_a_search_polygon_are_barriers(tmp_path):
    area = local_area(tmp_path)
    area.write_layers(lakes=[], rivers=[], streams=[])
    w, s_, e, n = aco_geodata.search_bounds(area.settings)[2]
    triangle = [[w, s_], [e, s_], [w, n]]  # the south-west half of the area; the grid takes its bounding box
    polygon = replace(area.settings, search_polygon=triangle)
    area.settings = polygon
    area.write_layers(lakes=[], rivers=[], streams=[])  # cached for the polygon's area
    grid, info = geodata.prepare_grid(polygon, 10)
    rows, cols = grid.shape  # the grid's box encloses the polygon's, so its edge rows may fall outside
    assert grid.mask[rows // 8, cols * 7 // 8] == BARRIER and grid.mask[rows * 3 // 4, cols // 8] == OPEN
    assert .3 < (grid.mask == BARRIER).mean() < .7
    assert info["barrier_cells"] == int((grid.mask == BARRIER).sum())


def test_wgs84_points_land_in_the_grid_crs(tmp_path):
    area = local_area(tmp_path)
    area.write_layers(lakes=[], rivers=[], streams=[])
    grid, info = geodata.prepare_grid(area.settings, 10)
    s = area.settings
    (sx, sy), (ex, ey) = geodata.to_grid_xy(grid, [[s.start_lon, s.start_lat], [s.end_lon, s.end_lat]])
    assert (sx, sy) == (pytest.approx(450_255, abs=1e-3), pytest.approx(5_499_745, abs=1e-3))
    assert [grid.cell(sx, sy), grid.cell(ex, ey)] == info["endpoints"]


def _sources(area, osm=True, polygon=None):
    from fixtures import X0, Y0
    y = Y0 - 255
    area.write_roads([({"DIGITAL_ROAD_ATLAS_LINE_ID": 1, "FEATURE_TYPE": "Road", "ROAD_CLASS": "local", "ROAD_SURFACE": "paved"},
                       [(X0 + 100, y), (X0 + 800, y)]),
                      ({"DIGITAL_ROAD_ATLAS_LINE_ID": 2, "FEATURE_TYPE": "Road", "ROAD_CLASS": "driveway", "ROAD_SURFACE": "rough"},
                       [(X0 + 300, y), (X0 + 300, y + 100)]),
                      ({"FEATURE_TYPE": "Road", "ROAD_CLASS": "local", "ROAD_SURFACE": "paved"},  # no atlas line id
                       [(X0 + 400, y), (X0 + 400, y + 100)])])
    if osm:
        area.write_osm([(10, {"highway": "path"}, [101, 102], [(X0 + 600, Y0 - 100), (X0 + 600, y)]),
                        (11, {"highway": "path", "foot": "private"}, [103, 104], [(X0 + 700, Y0 - 100), (X0 + 700, y)])],
                       polygon=polygon)


def test_network_from_the_road_atlas_and_openstreetmap(tmp_path):
    from least_effort.settings import Network as NetworkSettings
    area = local_area(tmp_path)
    area.write_layers(lakes=[], rivers=[], streams=[])
    _sources(area)
    grid, ginfo = geodata.prepare_grid(area.settings, 10)
    net, info = geodata.prepare_network(area.settings, grid, ginfo, NetworkSettings())
    assert sorted(net.source_ids) == ["dra:1", "osm:way:10"]  # driveway, id-less line and private way dropped
    assert info["complete"] and not info["cache_hit"]
    assert info["sources"]["dra"] | {"retrieved_at": None} == {"status": "available", "reason": None, "retrieved_at": None,
                                                              "features": 3, "used": 1}
    assert info["sources"]["osm"]["used"] == 1 and info["sources"]["osm"]["features"] == 2
    assert info["km_by_surface"]["good_road"] == pytest.approx(.7, abs=.02)  # within 0.1% grid scale
    assert info["km_by_surface"]["maintained_trail"] == pytest.approx(.155, abs=.005)
    road, path = (set(net.edges[net.edge_sources == net.source_ids.index(s)].ravel()) for s in ("dra:1", "osm:way:10"))
    assert len(road & path) == 1  # the path ends on the road (within JOIN_M after 7-decimal rounding): a T junction
    x, y = net.nodes.T
    np.testing.assert_allclose(net.node_z, plane(x, y), atol=1e-3)  # a plane keeps its heights along straight lines
    again, info = geodata.prepare_network(area.settings, grid, ginfo, NetworkSettings())
    assert info["cache_hit"]
    np.testing.assert_array_equal(again.edges, net.edges)
    np.testing.assert_array_equal(again.node_z, net.node_z)
    rebuilt, info = geodata.prepare_network(area.settings, grid, ginfo, NetworkSettings(), rebuild=True)
    assert not info["cache_hit"]
    np.testing.assert_array_equal(rebuilt.edges, net.edges)
    _, smoother = geodata.prepare_network(area.settings, grid, ginfo, NetworkSettings(grade_smoothing_m=60))
    assert smoother["cache_key"] != info["cache_key"]


def test_a_new_road_layer_rebuilds_the_network(tmp_path):
    from fixtures import X0, Y0
    from least_effort.settings import Network as NetworkSettings
    area = local_area(tmp_path)
    area.write_layers(lakes=[], rivers=[], streams=[])
    _sources(area)
    grid, ginfo = geodata.prepare_grid(area.settings, 10)
    _, before = geodata.prepare_network(area.settings, grid, ginfo, NetworkSettings())
    area.write_roads([({"DIGITAL_ROAD_ATLAS_LINE_ID": 5, "FEATURE_TYPE": "Bridge", "ROAD_CLASS": "resource",
                        "ROAD_SURFACE": "rough"}, [(X0 + 100, Y0 - 300), (X0 + 200, Y0 - 300)])], retrieved_at=5.)
    net, after = geodata.prepare_network(area.settings, grid, ginfo, NetworkSettings())
    assert after["cache_key"] != before["cache_key"] and not after["cache_hit"]
    assert "dra:5" in net.source_ids and after["bridge_km"] == pytest.approx(.1, abs=.002)


@pytest.mark.parametrize("missing, reason", [("roads", "Not cached"), ("osm", "not been downloaded")])
def test_a_missing_source_leaves_the_network_incomplete(tmp_path, missing, reason):
    from least_effort.settings import Network as NetworkSettings
    area = local_area(tmp_path)
    area.write_layers(lakes=[], rivers=[], streams=[])
    _sources(area, osm=missing != "osm")
    if missing == "roads":
        from aco_router import geodata as aco
        for path in (tmp_path / "work" / "layers").glob("*.json"):
            if aco.LAYERS["roads"] in path.read_text():
                path.unlink()
    grid, ginfo = geodata.prepare_grid(area.settings, 10)
    net, info = geodata.prepare_network(area.settings, grid, ginfo, NetworkSettings())
    source = info["sources"]["dra" if missing == "roads" else "osm"]
    assert not info["complete"] and source["status"] == "unavailable" and reason in source["reason"]
    assert source["used"] == 0 and len(net.edges) > 0  # the other source still builds


def _ring(west, south, east, north):
    """A boundary ring ([lon, lat]) round the box X0 + west .. X0 + east, Y0 + south .. Y0 + north."""
    from fixtures import X0, Y0, lonlat
    return [list(lonlat(X0 + x, Y0 + y)) for x, y in ((west, south), (east, south), (east, north), (west, north))]


def test_terrain_and_paths_beyond_british_columbia_are_excluded_and_leave_nothing_missing(tmp_path):
    from fixtures import X0

    from least_effort.settings import Network as NetworkSettings
    area = local_area(tmp_path)
    area.write_layers(lakes=[], rivers=[], streams=[])
    _, whole = geodata.prepare_grid(area.settings, 10)  # no index yet: the boundary is unknown
    assert not whole["boundary_clipped"] and whole["barrier_cells"] == 0
    _sources(area, polygon=_ring(-5000, -5000, 655, 5000))  # the province ends at x = 655: the road crosses it
    grid, ginfo = geodata.prepare_grid(area.settings, 10)
    assert ginfo["boundary_clipped"] and not ginfo["cache_hit"] and ginfo["cache_key"] != whole["cache_key"]
    x = grid.centre(*np.indices(grid.shape))[0] - X0
    assert (grid.mask[x < 653] == OPEN).all() and (grid.mask[x > 657] == BARRIER).all()
    net, info = geodata.prepare_network(area.settings, grid, ginfo, NetworkSettings())
    assert info["complete"] and info["sources"]["osm"]["status"] == "available"
    assert sorted(net.source_ids) == ["dra:1", "osm:way:10"]
    assert 640 < net.nodes[net.edges.ravel(), 0].max() - X0 < 665  # cut at the boundary's cell
    assert info["water"]["classes"]["raster_contact"]["edges"] == 0  # BARRIER there is not water


def test_network_edges_stay_inside_a_search_polygon(tmp_path):
    from least_effort.settings import Network as NetworkSettings
    area = local_area(tmp_path)
    w, s_, e, n = aco_geodata.search_bounds(area.settings)[2]
    area.settings = replace(area.settings, search_polygon=[[w, s_], [e, s_], [w, n]])  # the south-west half
    area.write_layers(lakes=[], rivers=[], streams=[])
    _sources(area, osm=False)
    grid, ginfo = geodata.prepare_grid(area.settings, 10)
    assert ginfo["fixed_area"]  # a drawn area: the walk may not leave it
    net, info = geodata.prepare_network(area.settings, grid, ginfo, NetworkSettings())
    cells = [grid.cell(*((net.nodes[a] + net.nodes[b]) / 2)) for a, b in net.edges]
    assert cells and all(grid.mask[c] != BARRIER for c in cells)  # outside the polygon is BARRIER in the grid
    assert not info["water"]["blocked"] and .2 < info["km_by_surface"]["good_road"] < .65  # the 700 m road is cut


# --- Journeys (3c): roads by tile, the vehicle network, area growth ---

def _journey_area(tmp_path):
    """local_area with the lake cached and two roads in every road tile round it: R1 (local, paved) from beside the
    origin north round the lake to 55 m east of the destination, R2 (resource, loose) from R1's start west out of
    any road area up to 2 km wide."""
    from fixtures import X0, Y0, dra
    area = local_area(tmp_path)
    area.write_layers(lakes=[area.lake], rivers=[], streams=[])
    roads = [(dra(1), [(X0 + 100, Y0 - 230), (X0 + 380, Y0 - 230), (X0 + 380, Y0 - 120), (X0 + 700, Y0 - 120),
                       (X0 + 700, Y0 - 255)]),
             (dra(2, "resource", "loose"), [(X0 + 100, Y0 - 230), (X0 - 3000, Y0 - 230)])]
    area.write_road_tiles(roads, (X0 - 3000, Y0 - 3000, X0 + 3500, Y0 + 3000))
    return area


def test_road_tiles_load_each_line_once_and_report_missing_tiles(tmp_path):
    from fixtures import X0, Y0
    area = _journey_area(tmp_path)
    box = (X0 - 500, Y0 - 500, X0 + 500, Y0 + 500)  # four tiles (450 000 and 5 500 000 are tile edges)
    roads = geodata.road_tiles(area.settings, "EPSG:32611", box, fetch=False)
    assert (roads["status"], roads["tiles"], roads["tiles_missing"], roads["reason"]) == ("available", 4, 0, None)
    assert sorted(f["properties"]["DIGITAL_ROAD_ATLAS_LINE_ID"] for f in roads["features"]) == [1, 2]
    far = geodata.road_tiles(area.settings, "EPSG:32611", (X0 - 500, Y0 - 500, X0 + 500, Y0 + 10_500), fetch=False)
    assert (far["status"], far["tiles"], far["tiles_missing"]) == ("partial", 6, 2) and "2 of 6" in far["reason"]
    assert len(far["features"]) == 2 and far["tiles_key"] != roads["tiles_key"]


def _cache_quarters(tmp_path, properties):
    """Cache the quarters of road tile (45, 550) (never cached whole: split past the feature limit), one line in
    each, with the given DRA properties; a quarter whose properties are None is not cached."""
    from fixtures import X0, Y0, lonlat

    from aco_router import geodata as aco
    from rasterio.warp import transform_bounds
    a, b, c, d = X0, Y0, X0 + 10_000, Y0 + 10_000
    corners = [(a, b), (a, (b + d) / 2), ((a + c) / 2, b), ((a + c) / 2, (b + d) / 2)]
    for (x, y), props in zip(corners, properties):
        if props is None:
            continue
        bbox = transform_bounds("EPSG:32611", 4326, x, y, x + 5000, y + 5000, densify_pts=21)
        line = [list(lonlat(x + 100, y + 100)), list(lonlat(x + 200, y + 100))]
        aco.atomic_json(tmp_path / "work" / "layers" / (aco.cache_key([aco.LAYERS["roads"], bbox]) + ".json"),
                        {"status": "available", "layer": aco.LAYERS["roads"], "retrieved_at": 1., "features": [
                            {"type": "Feature", "properties": props,
                             "geometry": {"type": "LineString", "coordinates": line}}]})


def test_a_tile_split_past_the_feature_limit_is_read_from_its_quarters(tmp_path, monkeypatch):
    from fixtures import X0, Y0

    from aco_router import geodata as aco
    area = local_area(tmp_path)
    _cache_quarters(tmp_path, [{"DIGITAL_ROAD_ATLAS_LINE_ID": k} for k in range(4)])
    fetched = []
    real = aco.load_layers
    monkeypatch.setattr(aco, "load_layers", lambda *args, **kw: fetched.append(kw.get("fetch")) or real(*args, **kw))
    roads = geodata.road_tiles(area.settings, "EPSG:32611", (X0 + 1, Y0 + 1, X0 + 9_999, Y0 + 9_999), fetch=True)
    assert (roads["status"], roads["tiles"], len(roads["features"])) == ("available", 4, 4)
    assert fetched == [True] * 4  # each quarter from its cache: the whole tile is not asked for again


def test_the_cached_quarters_of_a_split_tile_are_read_when_others_are_missing(tmp_path):
    from fixtures import X0, Y0
    area = local_area(tmp_path)
    # A download stopped after three quarters. A line without a LINE_ID is told apart by its OBJECTID, which
    # is not a LINE_ID: line 7 and object 7 are two roads.
    _cache_quarters(tmp_path, [{"DIGITAL_ROAD_ATLAS_LINE_ID": 7}, {"OBJECTID": 7}, None,
                               {"DIGITAL_ROAD_ATLAS_LINE_ID": 9}])
    roads = geodata.road_tiles(area.settings, "EPSG:32611", (X0 + 1, Y0 + 1, X0 + 9_999, Y0 + 9_999), fetch=False)
    assert (roads["status"], roads["tiles"], roads["tiles_missing"]) == ("partial", 4, 1)
    assert [f["properties"] for f in roads["features"]] == [{"DIGITAL_ROAD_ATLAS_LINE_ID": 7}, {"OBJECTID": 7},
                                                            {"DIGITAL_ROAD_ATLAS_LINE_ID": 9}]


def test_vehicle_network_from_road_tiles_and_the_osm_index(tmp_path):
    pytest.importorskip("osmium")
    from fixtures import X0, Y0, lonlat, write_extract

    from least_effort import osm_vehicle
    from least_effort.contract import PARKING_CONFIRMED
    from least_effort.settings import Drive
    from least_effort.settings import Network as NetworkSettings
    area = _journey_area(tmp_path)
    # OSM: a one-way way along R1's leg (380, -120) -> (700, -120) and documented parking 10 m south of it.
    write_extract(tmp_path / "x.osm.pbf", [(1, X0 + 380, Y0 - 120, {}), (2, X0 + 700, Y0 - 120, {}),
                                            (3, X0 + 600, Y0 - 130, {"amenity": "parking"})],
                  [(1, [1, 2], {"highway": "residential", "oneway": "yes"})])
    lon, lat = lonlat(X0, Y0)
    osm_vehicle.build_index(tmp_path / "x.osm.pbf", area.settings, [[[[lon - 1, lat - 1], [lon + 1, lat - 1],
                                                                       [lon + 1, lat + 1], [lon - 1, lat + 1]], False]])
    grid, ginfo = geodata.prepare_grid(area.settings, 10)
    roads = geodata.road_tiles(area.settings, grid.crs, geodata.grid_box(grid), fetch=False)
    ped, pinfo = geodata.prepare_network(area.settings, grid, ginfo, NetworkSettings(), roads=roads)
    assert pinfo["sources"]["dra"]["status"] == "available" and sorted(ped.source_ids) == ["dra:1", "dra:2"]
    drive = Drive(road_margin_m=1000.)
    box = geodata.road_area(grid, drive.road_margin_m)
    vehicle, attached, info = geodata.prepare_vehicle_network(area.settings, grid, ginfo, ped, pinfo, drive, box,
                                                              fetch=False)
    assert vehicle.area == box and not info["cache_hit"] and info["complete"]
    assert info["sources"]["dra"] | {"retrieved_at": None} == {
        "status": "available", "reason": None, "tiles": 4, "tiles_missing": 0, "retrieved_at": None, "features": 2,
        "used": 2}
    assert {k: info["sources"]["osm"][k] for k in ("status", "ways", "barriers", "parking")} == {
        "status": "available", "ways": 1, "barriers": 0, "parking": 1}
    assert info["matches"]["oneway_lines"] == 0  # the way follows only a third of R1: R1 stays two-way
    assert info["matches"]["parking"] == 1
    # R2 runs past the grid to the road area's west edge (a road leaves the area there).
    assert vehicle.nodes[:, 0].min() == pytest.approx(box[0], abs=1e-6)
    assert len(attached.nodes) == len(ped.nodes) + 1  # the parking point, inserted on R1's pedestrian twin
    parking = vehicle.parking.tolist()
    assert len(parking) == 1 and [PARKING_CONFIRMED] == [p for v, _, p in vehicle.stops.tolist() if v == parking[0]]
    again, attached_again, info = geodata.prepare_vehicle_network(area.settings, grid, ginfo, ped, pinfo, drive, box,
                                                                  fetch=False)
    assert info["cache_hit"]
    np.testing.assert_array_equal(again.edges, vehicle.edges)
    np.testing.assert_array_equal(again.stops, vehicle.stops)
    # E1: the documented parking comes from the cache with the networks as attach left them, and a cache made
    # before attach's output was kept still serves (attach runs once more and its output is saved)
    def same(a, b):
        for name in ("nodes", "edges", "node_z", "edge_surface", "edge_flags", "edge_sources", "connectors"):
            np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
        assert list(a.source_ids) == list(b.source_ids)
    same(attached_again, attached)
    # served from the cache: attach is not run again on a hit
    from least_effort import vehicle as vehicles
    attach = vehicles.attach
    vehicles.attach = lambda *a: pytest.fail("attach ran on a cache hit")
    try:
        _, cached, _ = geodata.prepare_vehicle_network(area.settings, grid, ginfo, ped, pinfo, drive, box, fetch=False)
    finally:
        vehicles.attach = attach
    same(cached, attached)
    from pathlib import Path
    root = next((Path(area.settings.work_dir) / "least-effort" / "vehicle").glob("*/attached-ped.npz")).parent
    for name in ("attached-vehicle.npz", "attached-ped.npz"):
        (root / name).unlink()
    third, attached_third, info = geodata.prepare_vehicle_network(area.settings, grid, ginfo, ped, pinfo, drive, box,
                                                                  fetch=False)
    assert info["cache_hit"] and (root / "attached-ped.npz").exists()
    same(attached_third, attached)
    np.testing.assert_array_equal(third.stops, vehicle.stops)
    # A road area reaching beyond British Columbia (x = 60 here): nothing is missing, and R2, whose other end lies
    # outside, ends at the boundary.
    osm_vehicle.build_index(tmp_path / "x.osm.pbf", area.settings, [[_ring(60, -5000, 5000, 5000), False]])
    clipped, _, info = geodata.prepare_vehicle_network(area.settings, grid, ginfo, ped, pinfo, drive, box, fetch=False)
    assert info["complete"] and info["boundary_clipped"] and not info["cache_hit"] and info["matches"]["parking"] == 1
    assert set(clipped.source_ids) == {"dra:1", "dra:2"}
    assert clipped.nodes[:, 0].min() == pytest.approx(X0 + 60, abs=1.0)


def test_clip_road_concavity_hole_and_direction():
    rings = [([(0, 0), (10, 0), (10, 10), (6, 10), (6, 3), (4, 3), (4, 10), (0, 10)], False),
             ([(1, 4), (2, 4), (2, 6), (1, 6)], True)]
    roads = [("dra:a", np.array([[8., 5.], [3., 5.]]), "oneway"),
             ("dra:b", np.array([[-1., 5.], [11., 5.]]), "road")]
    pieces = geodata._clip_lines(roads, rings)
    assert [(name, kind, xy[:, 0].tolist()) for name, xy, kind in pieces] == [
        ("dra:a", "oneway", [8, 6]), ("dra:a", "oneway", [4, 3]),
        ("dra:b", "road", [0, 1]), ("dra:b", "road", [2, 4]), ("dra:b", "road", [6, 10])]


def _grown_water(area, buffer_m):
    """Cache the lake for the area grown to buffer_m too (a grown round needs its water layers)."""
    first = area.settings
    area.settings = replace(first, buffer_m=buffer_m)
    area.write_layers(lakes=[area.lake], rivers=[], streams=[])
    area.settings = first


def _growing():
    """Settings under which _journey_area's journey grows once (buffer 200 -> 400 m, road margin 1000 -> 2000 m)."""
    from least_effort.settings import Settings as EffortSettings
    effort = EffortSettings()
    effort.area.max_buffer_m = 400.
    effort.drive.road_margin_m, effort.drive.max_road_margin_m = 1000., 2000.
    return effort


def test_a_journey_closes_the_steps_cached_lidar_does_not_allow(tmp_path):
    # D1: with fine_grade_window_m (default 10 m) every round's grid gets closed_steps from the cached LidarBC tiles
    # (a 6 m cliff in the north-east here); 0 turns it off
    import json
    from pathlib import Path

    import rasterio
    from fixtures import X0, Y0
    from rasterio.transform import from_origin

    from least_effort.settings import Settings as EffortSettings
    pytest.importorskip("least_effort_native")
    area = _journey_area(tmp_path)
    downloads = Path(area.settings.work_dir) / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    rows, cols = np.mgrid[0:900, 0:1300]
    z = np.where((cols - 200 >= 300) & (rows - 200 <= 100), 6., 0.).astype(np.float32)
    with rasterio.open(downloads / "tile.tif", "w", driver="GTiff", width=1300, height=900, count=1, dtype="float32",
                       crs="EPSG:32611", transform=from_origin(X0 - 200, Y0 + 200, 1, 1), nodata=-9999) as out:
        out.write(z, 1)
    (downloads / "tile.json").write_text(json.dumps({"product": "test tile"}))
    effort = EffortSettings()
    effort.area.max_buffer_m = 200.
    effort.drive.road_margin_m = effort.drive.max_road_margin_m = 1000.
    assert effort.effort.fine_grade_window_m == 10
    _, context = geodata.journey(area.settings, effort, 10, fetch=False)
    fine = context["grid_info"]["fine_steps"]
    assert fine["tiles"] == 1 and fine["closed_steps"] > 0 and fine["window_m"] == 10
    closed = context["grid"].closed_steps
    assert int(np.unpackbits(closed.view(np.uint8)).sum()) == fine["closed_steps"]
    effort.effort.fine_grade_window_m = 0.
    _, off = geodata.journey(area.settings, effort, 10, fetch=False)
    assert "fine_steps" not in off["grid_info"] and off["grid"].closed_steps is None


def test_a_journey_grows_the_grid_and_the_road_area_up_to_their_caps(tmp_path):
    pytest.importorskip("least_effort_native")
    area = _journey_area(tmp_path)
    _grown_water(area, 400.)
    effort = _growing()
    result, context = geodata.journey(area.settings, effort, 10, fetch=False)
    rounds = context["rounds"]
    # Round 0: walking alone might be cheaper outside the grid (grid_edge) and the drive reaches R2's end on the
    # road area's edge (road_edge): both double. Round 1: grid_edge clears; road_edge holds at the margin's cap.
    assert [(r["buffer_m"], r["road_margin_m"], r["shape"]) for r in rounds] == [(200., 1000., [41, 79]),
                                                                              (400., 2000., [81, 119])]
    assert rounds[0]["flags"]["walk_only"]["grid_edge"] and rounds[0]["flags"]["primary"]["road_edge"]
    assert not any(f["grid_edge"] for f in rounds[1]["flags"].values())
    assert result.coverage["road_edge"] and context["vehicle"].area == tuple(rounds[1]["road_area"])
    for one in [result] + list(result.comparisons.values()):
        assert one.coverage["growth"] is rounds
    assert [leg.kind for leg in result.legs][:2] == ["walk", "drive"] and result.legs[1].road_ids == ["dra:1"]
    assert result.effort_min < result.comparisons["walk_only"].effort_min
    assert rounds[1]["flags"]["primary"]["effort_min"] == result.effort_min
    assert rounds[0]["flags"]["walk_only"]["status"] == "incomplete_coverage"
    assert context["grid"].shape == (81, 119)
    assert [(r["water_known"], r["used"]) for r in rounds] == [(True, False), (True, True)]
    assert rounds[-1]["stopped"] is None and context["stopped"] is None
    assert not any("stopped early" in w for w in result.warnings)
    for strategy in ("forward_astar", "reverse_astar"):
        guided = _growing()
        guided.search.strategy = strategy
        _, replay = geodata.journey(area.settings, guided, 10, fetch=False)
        assert len(replay["rounds"]) == len(rounds)
        for actual, expected in zip(replay["rounds"], rounds):
            assert actual.get("stopped") == expected.get("stopped")
            for key in ("buffer_m", "road_margin_m", "shape", "water_known", "used", "road_area", "resolution_m"):
                assert actual[key] == expected[key]
            for name, flags in expected["flags"].items():
                assert actual["flags"][name] == pytest.approx(flags, rel=1e-9, abs=1e-9)
    # Nothing grows past its cap: the same journey with both capped at round 0's.
    effort.area.max_buffer_m, effort.drive.max_road_margin_m = 200., 1000.
    _, capped = geodata.journey(area.settings, effort, 10, fetch=False)
    assert [(r["buffer_m"], r["road_margin_m"]) for r in capped["rounds"]] == [(200., 1000.)]
    assert capped["rounds"][0]["cache_hit"] == {"grid": True, "network": True, "vehicle": True}


def test_a_reduced_journey_keeps_its_result_when_the_grown_grid_exceeds_the_budget(tmp_path, monkeypatch):
    pytest.importorskip("least_effort_native")
    area = _journey_area(tmp_path)
    area.settings = replace(area.settings, buffer_m=100.)  # at 2.5 m walk_only might be cheaper outside: it grows
    _grown_water(area, 100.)
    _grown_water(area, 200.)
    monkeypatch.setattr(geodata, "REDUCED_BUDGET_BYTES", 64 * 30_000)  # 81 x 236 cells fit, the grown 161 x 316 not
    result, context = geodata.journey(area.settings, _growing(), 2.5, fetch=False, terrain="summary8")
    only, = context["rounds"]
    assert only["used"] and only["buffer_m"] == 100. and math.isfinite(result.effort_min)
    assert "planning budget" in only["stopped"] and only["stopped"] == context["stopped"]
    assert any("stopped early" in w for w in result.warnings)
    monkeypatch.setattr(geodata, "REDUCED_BUDGET_BYTES", 64 * 10_000)  # nothing to keep on the first round
    with pytest.raises(ValueError, match="planning budget"):
        geodata.journey(area.settings, _growing(), 2.5, fetch=False, terrain="summary8")


class Recorder:
    """A session that records each WFS layer asked for and fails the request (offline)."""
    offline = True

    def __init__(self):
        self.asked = []

    def get(self, url, params=None, **kw):
        import requests
        self.asked.append((params or {}).get("typeNames"))
        raise requests.ConnectionError("offline")


def test_a_grown_area_gets_the_national_dem_where_local_data_end_and_only_its_water_layers(tmp_path, monkeypatch):
    pytest.importorskip("least_effort_native")
    import rasterio
    from fixtures import plane
    from rasterio.transform import from_origin

    from aco_router import geodata as aco
    area = _journey_area(tmp_path)  # the local DEM covers the 200 m buffer, not the 400 m one
    _grown_water(area, 400.)
    fetched = []

    def mrdem(settings, session=None):  # the download: the plane over the area, as a GeoTIFF under downloads/mrdem
        _, (w, s_, e, n), _ = aco.search_bounds(settings)
        w, n = 30 * (w // 30) - 60, 30 * (n // 30 + 1) + 60
        cols, rows = int((e - w) // 30) + 3, int((n - s_) // 30) + 3
        x, y = np.meshgrid(w + (np.arange(cols) + .5) * 30, n - (np.arange(rows) + .5) * 30)
        path = tmp_path / "work" / "downloads" / "mrdem" / f"{len(fetched)}.tif"
        path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(path, "w", driver="GTiff", width=cols, height=rows, count=1, dtype="float32",
                           crs="EPSG:32611", transform=from_origin(w, n, 30, 30), nodata=-9999) as dst:
            dst.write(plane(x, y).astype(np.float32), 1)
        fetched.append(settings.buffer_m)
        return str(path)

    monkeypatch.setattr(aco, "acquire_mrdem", mrdem)
    _, offline = geodata.journey(area.settings, _growing(), 10, fetch=False)
    assert offline["rounds"][-1]["buffer_m"] == 400. and offline["grid_info"]["valid_fraction"] < 1 and fetched == []
    session = Recorder()
    _, context = geodata.journey(area.settings, _growing(), 10, fetch=True, session=session)
    assert context["rounds"][-1]["buffer_m"] == 400. and context["grid_info"]["valid_fraction"] == 1.
    assert fetched == [400.]  # only where the local data leave gaps
    assert session.asked == []  # water and road tiles cached; no other layer is asked for over the whole area


def test_a_road_area_without_a_margin_still_grows(tmp_path):
    pytest.importorskip("least_effort_native")
    area = _journey_area(tmp_path)
    effort = _growing()
    effort.area.max_buffer_m, effort.drive.road_margin_m = 200., 0.
    _, context = geodata.journey(area.settings, effort, 10, fetch=False)
    assert [r["road_margin_m"] for r in context["rounds"]] == [0., 2000.]  # from 0 straight to the cap


def test_a_growing_road_area_keeps_the_grids_water_layers(tmp_path, monkeypatch):
    pytest.importorskip("least_effort_native")
    area = _journey_area(tmp_path)  # water cached for the 200 m buffer only
    effort = _growing()
    effort.area.max_buffer_m = 203.  # the grid stays put: only the road area grows
    from unittest.mock import Mock
    prepare = Mock(wraps=geodata.prepare_grid)
    network = Mock(wraps=geodata.prepare_network)
    vehicle = Mock(wraps=geodata.prepare_vehicle_network)
    monkeypatch.setattr(geodata, "prepare_grid", prepare)
    monkeypatch.setattr(geodata, "prepare_network", network)
    monkeypatch.setattr(geodata, "prepare_vehicle_network", vehicle)
    tiles = []
    # As the benchmark passes a saved run: its grid a little wider than the area its water was fetched for.
    result, context = geodata.journey(replace(area.settings, buffer_m=203.), effort, 10, layer_settings=area.settings,
                                      fetch=False, observe=lambda _, result, ctx, start: tiles.append(ctx["tiles"]))
    assert [r["road_margin_m"] for r in context["rounds"]] == [1000., 2000.] and context["stopped"] is None
    assert all(r["water_known"] for r in context["rounds"])
    assert prepare.call_count == network.call_count == 1
    assert vehicle.call_count == 2
    assert vehicle.call_args_list[0].args[3] is vehicle.call_args_list[1].args[3]
    for key in ("dem", "dem_tiers", "dra_walk", "osm_walk"):
        assert tiles[0][key] == tiles[1][key]


def test_growth_stops_where_the_grown_area_has_no_water_layers_and_keeps_the_round_before(tmp_path):
    pytest.importorskip("least_effort_native")
    area = _journey_area(tmp_path)  # offline: the lake is cached for the first area only
    result, context = geodata.journey(area.settings, _growing(), 10, fetch=False)
    rounds = context["rounds"]
    assert [(r["buffer_m"], r["used"]) for r in rounds] == [(200., True)]
    assert "water layers for a 400 m buffer" in context["stopped"] and rounds[0]["stopped"] == context["stopped"]
    assert context["grid"].shape == (41, 79) and context["grid_info"]["water_known"]
    for one in [result, *result.comparisons.values()]:
        assert any("stopped early" in w and "water layers" in w for w in one.warnings)


def test_a_grown_round_that_proves_no_journey_keeps_the_round_before(tmp_path):
    pytest.importorskip("least_effort_native")
    area = _journey_area(tmp_path)
    _grown_water(area, 400.)
    effort = _growing()
    effort.search.memory_limit_mb = 1.27  # round 0's search peaks at 1.24 MiB, round 1's grid needs 1.31 MiB
    result, context = geodata.journey(area.settings, effort, 10, fetch=False)
    rounds = context["rounds"]
    assert [(r["buffer_m"], r["used"], r["flags"]["primary"]["status"]) for r in rounds] == [
        (200., True, "incomplete_coverage"), (400., False, "limit")]
    assert "ended limit" in context["stopped"] and result.stats["search_status"] == "optimal"
    assert context["grid"].shape == (41, 79) and result.effort_min == rounds[0]["flags"]["primary"]["effort_min"]


def test_only_the_primary_journey_decides_whether_a_grown_round_is_kept(tmp_path):
    pytest.importorskip("least_effort_native")
    area = _journey_area(tmp_path)
    _grown_water(area, 400.)
    effort = _growing()
    effort.search.max_expansions = 2600  # enough for all of round 0 and round 1's primary, not its walk_only
    result, context = geodata.journey(area.settings, effort, 10, fetch=False)
    first, grown = context["rounds"]
    assert first["flags"]["walk_only"]["effort_min"] is not None and grown["used"] and context["stopped"] is None
    assert result.stats["search_status"] == "optimal" and result.comparisons["walk_only"].status == "limit"


def test_the_rounds_share_the_search_time_limit(tmp_path, monkeypatch):
    pytest.importorskip("least_effort_native")

    class Clock:  # every reading 100 s after the last: round 0's search alone takes the 60 s
        now = 0.

        def monotonic(self):
            self.now += 100.
            return self.now

    area = _journey_area(tmp_path)
    _grown_water(area, 400.)
    monkeypatch.setattr(geodata, "time", Clock())
    result, context = geodata.journey(area.settings, _growing(), 10, fetch=False)
    assert [(r["buffer_m"], r["used"]) for r in context["rounds"]] == [(200., True)]
    assert "time_limit_s (60 s)" in context["stopped"] and result.stats["search_status"] == "optimal"


def test_british_columbias_boundary_is_the_edge_of_what_journeys_consider(tmp_path):
    pytest.importorskip("least_effort_native")
    pytest.importorskip("osmium")
    from fixtures import write_extract

    from least_effort import osm_vehicle
    area = _journey_area(tmp_path)
    _grown_water(area, 400.)
    write_extract(tmp_path / "x.osm.pbf", [], [])

    def index(*box):
        area.write_osm([], polygon=_ring(*box))
        osm_vehicle.build_index(tmp_path / "x.osm.pbf", area.settings, [[_ring(*box), False]])
        return geodata.journey(area.settings, _growing(), 10, fetch=False)

    result, context = index(-9000, -9000, 9000, 9000)  # far away: both areas grow, the road area to its cap
    assert len(context["rounds"]) == 2 and result.coverage["road_edge"] and result.status == "incomplete_coverage"
    # Just inside the first grid (x 55-845, y -455 - -55): no walk or drive leaves it, so nothing is uncovered, not
    # even by the road tiles west of x = 0, which are not loaded.
    from rasterio.warp import transform_bounds
    for y in (549, 550):
        bbox = transform_bounds("EPSG:32611", 4326, 440_000, y * 10_000, 450_000, (y + 1) * 10_000, densify_pts=21)
        name = aco_geodata.cache_key([aco_geodata.LAYERS["roads"], bbox]) + ".json"
        (tmp_path / "work" / "layers" / name).unlink()
    result, context = index(70, -440, 830, -70)
    assert len(context["rounds"]) == 1 and context["grid_info"]["boundary_clipped"]
    for one in [result, *result.comparisons.values()]:
        assert one.status == "optimal" and one.warnings == [] and not one.coverage["grid_edge"]
    assert next(leg for leg in result.legs if leg.kind == "drive").road_ids == ["dra:1"]
    with pytest.raises(ValueError, match="the end lies outside British Columbia"):
        index(70, -440, 600, -70)


def test_a_box_is_apart_from_the_boundary_only_when_nothing_of_it_lies_inside():
    rings = [[[[0, 0], [10, 0], [10, 10], [5, 4], [0, 10], [0, 0]], False]]  # a notch from the north to (5, 4)
    apart = lambda *box: geodata._apart(rings, "EPSG:4326", box)
    assert apart(11, 0, 12, 1) and apart(4.5, 8, 5.5, 9)  # beside it, in the notch
    assert not apart(2, 1, 3, 2) and not apart(-1, -1, 11, 11)  # within, around
    assert not apart(9.5, 9, 12, 12)  # only the tip (10, 10) reaches in
    assert not apart(4, 3, 6, 9)  # the notch's tip
    assert not apart(-1, 4, 11, 5)  # passes through, every corner outside


def test_the_first_fetching_journey_knows_the_boundary_before_its_grid(tmp_path, monkeypatch):
    pytest.importorskip("least_effort_native")
    pytest.importorskip("osmium")
    from fixtures import write_extract
    from test_osm_vehicle import PolySession
    monkeypatch.delenv("TRAIL_PLANNER_OFFLINE")  # the session below serves the boundary and refuses anything else
    area = _journey_area(tmp_path)
    write_extract(tmp_path / "work" / "osm" / "extract.osm.pbf", [], [])
    ring = "".join(f" {lon} {lat}\n" for lon, lat in _ring(70, -440, 830, -70))
    session = PolySession(f"bc\n1\n{ring}END\nEND\n")
    _, context = geodata.journey(area.settings, _growing(), 10, session=session)
    assert len(context["rounds"]) == 1 and context["grid_info"]["boundary_clipped"] and len(session.calls) == 1


def test_a_fixed_area_never_grows_its_grid(tmp_path):
    pytest.importorskip("least_effort_native")
    from aco_router import geodata as aco

    from least_effort.settings import Settings as EffortSettings
    area = _journey_area(tmp_path)
    bounds = aco.search_bounds(area.settings)[2]
    effort = EffortSettings()
    effort.drive.road_margin_m = effort.drive.max_road_margin_m = 1000.
    fixed = replace(area.settings, bounds=list(bounds))
    area.settings = fixed
    area.write_layers(lakes=[area.lake], rivers=[], streams=[])
    result, context = geodata.journey(fixed, effort, 10, fetch=False)
    assert [r["buffer_m"] for r in context["rounds"]] == [None]
    assert result.comparisons["walk_only"].coverage["grid_edge"] is None and result.coverage["area"] == "fixed"


def test_a_journey_keeps_out_of_the_users_exclusions(tmp_path):
    pytest.importorskip("least_effort_native")
    import shapely
    from fixtures import X0, Y0, lonlat
    from least_effort import benchmark, engine, validation
    from least_effort.contract import DriveParams, EffortParams
    area = _journey_area(tmp_path)
    effort = _growing()
    effort.area.max_buffer_m, effort.drive.max_road_margin_m = 200., 1000.  # one round
    before, _ = geodata.journey(area.settings, effort, 10, fetch=False)
    assert before.legs[1].road_ids == ["dra:1"]  # R1 north round the lake, by y = Y0 - 120
    box = (X0 + 520, Y0 - 140, X0 + 560, Y0 - 100)  # over R1 there
    corners = [lonlat(x, y) for x, y in ((box[0], box[1]), (box[2], box[1]), (box[2], box[3]), (box[0], box[3]))]
    effort.area.exclusions = (tuple(corners),)
    result, context = geodata.journey(area.settings, effort, 10, fetch=False)
    assert context["rounds"][0]["cache_hit"] == {"grid": True, "network": False, "vehicle": False}
    region = context["exclusions"].region
    vehicle, ped = context["vehicle"], context["network"]
    assert not shapely.contains_xy(region, *vehicle.nodes[vehicle.edges].mean(axis=1).T).any()
    assert not shapely.contains_xy(region, *ped.nodes[ped.edges].mean(axis=1).T).any()
    params, dparams = EffortParams.from_settings(effort), DriveParams.from_drive(effort.drive)
    prepared = benchmark._snapped(context, effort)
    for name, one in ({"primary": result} | result.comparisons).items():
        cells = [context["grid"].centre(*c) for c in one.stats["cells"]]
        assert not any(shapely.contains_xy(region, *xy) for xy in cells), name
        if one.stats["search_status"] != "optimal":
            continue
        edges = one.stats.get("drive_edges")
        replay = validation.replay_journey(context["grid"], prepared.network, prepared.vehicle, params, dparams,
                                           engine.POLICY[name], one.stats["states"], edges,
                                           prepared.start if edges is not None else None, one.stats.get("stop"),
                                           origin=context["origin"], goal=prepared.goal,
                                           path=one.stats.get("origin_path"),
                                           **benchmark.replay_exclusions(context, one))
        assert replay.feasible, (name, replay.reason)
        assert replay.effort_min == pytest.approx(one.effort_min, rel=1e-9)
    assert result.effort_min > before.effort_min


def test_a_reduced_journey_keeps_the_cells_of_an_exclusion_fine_so_an_origin_inside_walks_out(tmp_path):
    pytest.importorskip("least_effort_native")
    from fixtures import X0, Y0, lonlat
    from least_effort.contract import INACTIVE
    area = _journey_area(tmp_path)
    area.settings = replace(area.settings, buffer_m=100.)
    _grown_water(area, 100.)
    effort = _growing()
    effort.area.max_buffer_m, effort.drive.max_road_margin_m = 100., 1000.  # one round
    box = (X0 + 230, Y0 - 280, X0 + 275, Y0 - 240)  # round the origin (X0 + 255, Y0 - 255), its north edge 15 m off
    effort.area.exclusions = (tuple(lonlat(x, y) for x, y in ((box[0], box[1]), (box[2], box[1]), (box[2], box[3]),
                                                             (box[0], box[3]))),)
    result, context = geodata.journey(area.settings, effort, 2.5, fetch=False, terrain="summary8")
    grid = context["grid"]
    inside = context["exclusions"].cells(grid)
    assert inside.any() and not (grid.movement[inside] == INACTIVE).any()
    assert result.endpoints["origin_exit"]["status"] == "ok"
    assert result.endpoints["origin_exit"]["distance_m"] == pytest.approx(15., abs=.5)
    assert math.isfinite(result.effort_min)


def test_live_updates_carry_their_round_and_cancelling_keeps_the_round_before(tmp_path):
    pytest.importorskip("least_effort_native")
    area = _journey_area(tmp_path)
    _grown_water(area, 400.)
    updates = []
    result, context = geodata.journey(area.settings, _growing(), 10, fetch=False, live=updates.append,
                                      live_interval_s=0)
    assert {u["round"] for u in updates} == {0, 1}
    for u in updates:
        r = context["rounds"][u["round"]]
        assert (u["buffer_m"], u["road_margin_m"], u["grid"]["shape"]) == (r["buffer_m"], r["road_margin_m"], r["shape"])
        assert u["grid"]["crs"] == context["grid"].crs and u["grid"]["cell_m"] == 10
    # Cancelled during the grown round: round 0 (proven) is kept.
    seen = []
    kept, grown = geodata.journey(area.settings, _growing(), 10, fetch=False, live=seen.append, live_interval_s=0,
                                  cancelled=lambda: any(u["round"] == 1 for u in seen))
    assert [r["used"] for r in grown["rounds"]] == [True, False]
    assert grown["stopped"] == "the search was cancelled: the round before is kept"
    assert kept.stats["search_status"] == "optimal" and kept.effort_min == grown["rounds"][0]["flags"]["primary"]["effort_min"]
    # Cancelled in round 0's search: its best so far, unproven, and no growth.
    calls = iter(range(10**9))
    early, ctx = geodata.journey(area.settings, _growing(), 10, fetch=False,
                                 cancelled=lambda: next(calls) >= 3)  # past the preparation checks of round 0
    assert len(ctx["rounds"]) == 1 and ctx["stopped"] == "the search was cancelled"
    assert early.status == "limit" and early.stats["limit"] == "cancelled"
    with pytest.raises(InterruptedError):  # before anything searched
        geodata.journey(area.settings, _growing(), 10, fetch=False, cancelled=lambda: True)


def test_a_journey_gives_its_ranked_parking_shorter_drive_and_accessibility_on_request(tmp_path):
    pytest.importorskip("least_effort_native")
    area = _journey_area(tmp_path)
    _grown_water(area, 400.)
    result, context = geodata.journey(area.settings, _growing(), 10, fetch=False, accessibility=True)
    field = result.accessibility
    assert field["status"] == "ok" and field["state"].shape == context["grid"].shape
    assert field["counts"]["settled"] > 0
    assert "shorter_drive" in result.alternatives  # geodata.journey always asks for it
    if result.parking:
        assert result.parking_options["options"][0]["vertex"] == result.parking["vertex"]
    assert context["shorter_drive_s"] is not None  # once, after growth, timed apart from the rounds
    plain, bare = geodata.journey(area.settings, _growing(), 10, fetch=False, shorter_drive=False)
    assert plain.accessibility is None and plain.effort_min == pytest.approx(result.effort_min, rel=1e-12)
    assert plain.alternatives == {} and bare["shorter_drive_s"] is None
