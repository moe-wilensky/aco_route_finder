from dataclasses import replace

import numpy as np
import pytest

from aco_router import geodata as aco_geodata
from fixtures import CELL, local_area, plane
from least_effort import geodata
from least_effort.contract import BARRIER, OPEN, UNKNOWN


def test_grid_has_the_dem_the_endpoints_and_mapped_water_as_barriers(tmp_path):
    area = local_area(tmp_path)
    area.write_layers(lakes=[area.lake], rivers=[])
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
    assert info["water"] == {"lakes": "available", "rivers": "available"} and info["water_known"]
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
    area.write_layers(lakes=[area.lake], rivers=[])
    wider = replace(area.settings, buffer_m=210)
    _, info = geodata.prepare_grid(wider, 10)
    assert not info["water_known"]  # cached for buffer 200, not 210
    grid, info = geodata.prepare_grid(wider, 10, layer_settings=area.settings)
    assert info["water_known"] and info["barrier_cells"] > 0


def test_cells_outside_a_search_polygon_are_barriers(tmp_path):
    area = local_area(tmp_path)
    area.write_layers(lakes=[], rivers=[])
    w, s_, e, n = aco_geodata.search_bounds(area.settings)[2]
    triangle = [[w, s_], [e, s_], [w, n]]  # the south-west half of the area; the grid takes its bounding box
    polygon = replace(area.settings, search_polygon=triangle)
    area.settings = polygon
    area.write_layers(lakes=[], rivers=[])  # cached for the polygon's area
    grid, info = geodata.prepare_grid(polygon, 10)
    rows, cols = grid.shape  # the grid's box encloses the polygon's, so its edge rows may fall outside
    assert grid.mask[rows // 8, cols * 7 // 8] == BARRIER and grid.mask[rows * 3 // 4, cols // 8] == OPEN
    assert .3 < (grid.mask == BARRIER).mean() < .7
    assert info["barrier_cells"] == int((grid.mask == BARRIER).sum())


def test_wgs84_points_land_in_the_grid_crs(tmp_path):
    area = local_area(tmp_path)
    area.write_layers(lakes=[], rivers=[])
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
    area.write_layers(lakes=[], rivers=[])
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
    area.write_layers(lakes=[], rivers=[])
    _sources(area)
    grid, ginfo = geodata.prepare_grid(area.settings, 10)
    _, before = geodata.prepare_network(area.settings, grid, ginfo, NetworkSettings())
    area.write_roads([({"DIGITAL_ROAD_ATLAS_LINE_ID": 5, "FEATURE_TYPE": "Bridge", "ROAD_CLASS": "resource",
                        "ROAD_SURFACE": "rough"}, [(X0 + 100, Y0 - 300), (X0 + 200, Y0 - 300)])], retrieved_at=5.)
    net, after = geodata.prepare_network(area.settings, grid, ginfo, NetworkSettings())
    assert after["cache_key"] != before["cache_key"] and not after["cache_hit"]
    assert "dra:5" in net.source_ids and after["bridge_km"] == pytest.approx(.1, abs=.002)


@pytest.mark.parametrize("missing, reason", [("roads", "Not cached"), ("osm", "not been downloaded"),
                                             ("osm_area", "extends beyond")])
def test_a_missing_source_leaves_the_network_incomplete(tmp_path, missing, reason):
    from fixtures import lonlat, X0, Y0
    from least_effort.settings import Network as NetworkSettings
    area = local_area(tmp_path)
    area.write_layers(lakes=[], rivers=[])
    far = [list(lonlat(X0 + dx, Y0 + 50_000 + dy)) for dx, dy in ((0, 0), (1000, 0), (1000, 1000), (0, 1000))]
    _sources(area, osm=missing != "osm", polygon=far if missing == "osm_area" else None)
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


def test_network_edges_stay_inside_a_search_polygon(tmp_path):
    from least_effort.settings import Network as NetworkSettings
    area = local_area(tmp_path)
    w, s_, e, n = aco_geodata.search_bounds(area.settings)[2]
    area.settings = replace(area.settings, search_polygon=[[w, s_], [e, s_], [w, n]])  # the south-west half
    area.write_layers(lakes=[], rivers=[])
    _sources(area, osm=False)
    grid, ginfo = geodata.prepare_grid(area.settings, 10)
    assert ginfo["fixed_area"]  # a drawn area: the walk may not leave it
    net, info = geodata.prepare_network(area.settings, grid, ginfo, NetworkSettings())
    cells = [grid.cell(*((net.nodes[a] + net.nodes[b]) / 2)) for a, b in net.edges]
    assert cells and all(grid.mask[c] != BARRIER for c in cells)  # outside the polygon is BARRIER in the grid
    assert info["water_crossings"] == 0 and .2 < info["km_by_surface"]["good_road"] < .65  # the 700 m road is cut
