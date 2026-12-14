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
