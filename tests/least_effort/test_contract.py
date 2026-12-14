import numpy as np
import pytest

from least_effort.contract import BARRIER, OPEN, UNKNOWN, EffortParams, Network, Result, TerrainGrid
from least_effort.settings import Settings


def grid(**kw):
    values = dict(elevation=np.zeros((3, 4)), mask=np.zeros((3, 4)), cell_m=10, origin_x=1000, origin_y=2000,
                  crs="EPSG:3005")
    return TerrainGrid(**(values | kw))


def test_grid_arrays_are_converted_to_the_native_layout():
    g = grid(elevation=np.zeros((4, 3)).T)  # float64, Fortran order
    assert g.elevation.dtype == np.float32 and g.elevation.flags.c_contiguous
    assert g.mask.dtype == np.uint8


@pytest.mark.parametrize("kw, message", [
    (dict(mask=np.zeros((3, 3))), "shape"),
    (dict(mask=np.full((3, 4), 7)), "mask values"),
    (dict(mask=np.full((3, 4), 257)), "mask values"),  # wraps to BARRIER as uint8
    (dict(mask=np.full((3, 4), 1.9)), "mask values"),  # truncates to BARRIER
    (dict(elevation=np.zeros(12)), "dimensions"),
    (dict(cell_m=0), "cell_m"),
    (dict(crs=""), "crs"),
])
def test_grid_contract_errors(kw, message):
    with pytest.raises(ValueError, match=message):
        grid(**kw)


def test_cell_and_centre_agree():
    g = grid()
    assert g.cell(*g.centre(2, 3)) == (2, 3)
    assert g.cell(1000.01, 1999.99) == (0, 0)
    assert g.centre(0, 0) == (1005, 1995)


@pytest.mark.parametrize("kw, message", [
    (dict(edges=[[0, 2]]), "node indices"),
    (dict(edges=np.array([[0, 2**32 + 1]])), "node indices"),  # wraps to 1 as int32
    (dict(edges=[[0, 1]], source_ids=[], edge_sources=[0]), "source id"),
    (dict(edges=[[0, 1]], source_ids=["a"], edge_sources=[-7]), "source id"),
    (dict(edges=[[0, 1, 1]]), "shape"),
    (dict(nodes=[[0, 0, 9], [1, 1, 9]], edges=[[0, 1]]), "shape"),
])
def test_network_contract_errors(kw, message):
    with pytest.raises(ValueError, match=message):
        Network(**({"nodes": [[0, 0], [1, 1]]} | kw))


def test_network_accepts_valid_and_empty_input():
    n = Network(nodes=[[0, 0], [1, 1]], edges=[[0, 1]], source_ids=["dra:1"], edge_sources=[0])
    assert n.edges.dtype == np.int32 and n.edge_sources.tolist() == [0]
    empty = Network(nodes=[], edges=[])
    assert empty.nodes.shape == (0, 2) and empty.edges.shape == (0, 2) and empty.edge_sources.shape == (0,)


def test_effort_params_take_grades_as_fractions():
    p = EffortParams.from_settings(Settings.from_dict({"effort": {"max_uphill_grade_pct": 40}}))
    assert p.max_uphill_grade == pytest.approx(0.4)
    curve = EffortParams.from_settings(Settings.from_dict({"effort": {"cross_slope_curve": "0:1, 50:2"}}))
    assert curve.cross_slopes.tolist() == [0., 0.5] and curve.cross_slope_factors.tolist() == [1., 2.]
    assert curve.cross_slopes.dtype == curve.cross_slope_factors.dtype == np.float64
    with pytest.raises(ValueError, match="equally long"):
        EffortParams(80., .4, .4, 1.5, [0., .5], [1.])
    for up, down in ((.46, .4), (.4, 1.), (0., .4)):  # Minetti's C turns negative below about -64%
        with pytest.raises(ValueError, match="grade"):
            EffortParams(80., up, down, 1.5, [0.], [1.])
    assert p.reference_pace_m_per_min == Settings().effort.reference_pace_m_per_min


def test_result_status_is_checked():
    with pytest.raises(ValueError, match="status"):
        Result(status="done", crs="EPSG:3005")
    assert OPEN == 0 and BARRIER == 1


def test_terrain_grid_saves_and_loads(tmp_path):
    z = np.array([[1., np.nan], [3., 4.]], np.float32)
    g = TerrainGrid(z, [[0, BARRIER], [UNKNOWN, 0]], 2.5, 1000., 2000., "EPSG:3005")
    g.save(tmp_path / "grid.npz")
    back = TerrainGrid.load(tmp_path / "grid.npz")
    np.testing.assert_array_equal(back.elevation, g.elevation)
    np.testing.assert_array_equal(back.mask, g.mask)
    assert (back.cell_m, back.origin_x, back.origin_y, back.crs) == (2.5, 1000., 2000., "EPSG:3005")
    assert back.elevation.dtype == np.float32 and back.mask.dtype == np.uint8
