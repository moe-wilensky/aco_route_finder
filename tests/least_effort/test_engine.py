import json
import sys

import numpy as np
import pytest

from least_effort import __main__ as cli
from least_effort import engine
from least_effort.contract import BARRIER, UNKNOWN, TerrainGrid


@pytest.fixture
def no_native(monkeypatch):
    monkeypatch.setitem(sys.modules, "least_effort_native", None)  # import raises ImportError


def test_native_round_trip_matches_numpy():
    pytest.importorskip("least_effort_native")
    rng = np.random.default_rng(1)
    z = rng.normal(500, 50, (37, 53)).astype(np.float32)
    z[rng.random(z.shape) < 0.1] = np.nan
    mask = rng.choice([0, BARRIER, UNKNOWN], size=z.shape, p=[.8, .15, .05])
    g = TerrainGrid(z, mask, 10, 0, 0, "EPSG:3005")
    c = engine.checksum(g)
    assert (c["rows"], c["cols"]) == z.shape
    assert c["nan_count"] == int(np.isnan(z).sum())
    assert c["finite_sum"] == pytest.approx(float(np.nansum(z.astype(np.float64))), rel=1e-12)
    assert c["barrier_count"] == int((g.mask == BARRIER).sum())
    assert c["unknown_count"] == int((g.mask == UNKNOWN).sum())


def test_native_refuses_arrays_outside_the_contract():
    native = pytest.importorskip("least_effort_native")
    with pytest.raises(TypeError):
        native.checksum(np.zeros((2, 2)), np.zeros((2, 2), np.uint8))  # float64 elevation
    with pytest.raises(TypeError):
        native.checksum(np.zeros((4, 2), np.float32).T, np.zeros((2, 4), np.uint8))  # not C-contiguous
    with pytest.raises(ValueError, match="shapes"):
        native.checksum(np.zeros((2, 3), np.float32), np.zeros((3, 2), np.uint8))


def test_without_native_the_engine_says_how_to_install(no_native):
    assert not engine.available()
    with pytest.raises(RuntimeError, match="pip install"):
        engine.checksum(TerrainGrid(np.zeros((1, 1)), np.zeros((1, 1)), 1, 0, 0, "EPSG:3005"))


def test_info_runs_without_native(no_native, capsys):
    assert cli.main(["info"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["native"] is False and engine.INSTALL in info["install"]
    assert info["settings"]["effort"]["reference_pace_m_per_min"] > 0


def test_existing_cli_runs_without_native(no_native):
    from aco_router import cli as trail_cli
    with pytest.raises(SystemExit) as exit_:
        trail_cli.main(["--help"])
    assert exit_.value.code == 0
