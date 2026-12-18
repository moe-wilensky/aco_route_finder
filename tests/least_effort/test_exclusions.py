import numpy as np
import pytest
import shapely

from least_effort.contract import BARRIER, INACTIVE, TerrainGrid
from least_effort.exclusions import Exclusions


def grid(rows=10, cols=10, mask=None):
    """Cells of 10 m, the top-left corner at (0, 100)."""
    return TerrainGrid(np.zeros((rows, cols)), np.zeros((rows, cols)) if mask is None else mask, 10., 0.,
                       rows * 10., "EPSG:3005")


def test_a_cell_is_excluded_when_its_centre_lies_inside_and_already_closed_cells_are_not_barred_again():
    mask = np.zeros((10, 10), np.uint8)
    mask[2, 3] = BARRIER
    zone = Exclusions([shapely.box(21, 61, 49, 89)])  # centres x 25..45, y 65..85: rows 1..3, cols 2..4
    g, barred = zone.apply(grid(mask=mask))
    inside = np.zeros((10, 10), bool)
    inside[1:4, 2:5] = True
    assert np.array_equal(zone.cells(g), inside)
    assert np.array_equal(g.mask == BARRIER, inside)
    assert np.array_equal(barred, inside & ~(mask == BARRIER))
    assert not Exclusions([shapely.box(21, 61, 24, 89)]).cells(g).any()  # holds no centre


def test_a_reduced_grid_keeps_its_inactive_cells_and_bars_the_others():
    movement = np.zeros((10, 10), np.uint8)
    movement[1, 2] = INACTIVE
    g = grid()
    g = TerrainGrid(g.elevation, g.mask, g.cell_m, g.origin_x, g.origin_y, g.crs, movement_mask=movement)
    out, barred = Exclusions([shapely.box(21, 61, 49, 89)]).apply(g)
    assert out.movement_mask[1, 2] == BARRIER and out.movement_mask[2, 2] == BARRIER
    assert not barred[1, 2] and barred[2, 2]


def test_no_exclusion_leaves_the_grid_alone():
    g = grid()
    out, barred = Exclusions().apply(g)
    assert out is g and not barred.any() and not Exclusions()
    assert Exclusions().exit((5., 5.), False) is None


def test_an_endpoint_inside_walks_to_the_nearest_point_of_the_outline():
    zone = Exclusions([shapely.box(20, 20, 80, 50)])
    assert zone.exit((30., 25.), np.True_) == pytest.approx((30., 20.))
    assert zone.exit((30., 55.), True) == (30., 55.)  # outside, its cell barred: leaves from where it is
    assert zone.exit((30., 55.), False) is None


def test_lines_are_cut_where_they_cross_an_outline():
    zone = Exclusions([shapely.box(20, 0, 40, 100)])
    t = zone.cuts(np.array([[0., 50.], [0., 10.]]), np.array([[100., 50.], [10., 10.]]))
    assert t[0] == pytest.approx([.2, .4]) and not len(t[1])
    assert zone.inside([[30., 50.], [50., 50.], [20., 50.]]).tolist() == [True, False, False]


def test_rings_are_projected_from_wgs84():
    ring = [[-117.5, 49.7], [-117.49, 49.7], [-117.49, 49.71], [-117.5, 49.71], [-117.5, 49.7]]
    zone = Exclusions.from_rings([ring], "EPSG:3005")
    assert zone.rings == (ring,)
    assert zone.region.area == pytest.approx(719. * 1112., rel=.02)
