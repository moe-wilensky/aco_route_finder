import json
import math
import sys

import numpy as np
import pytest

import reference
from fixtures import CELL, FIXTURES, RIDGE_ROWS
from least_effort import __main__ as cli
from least_effort import engine, validation
from least_effort.contract import BARRIER, UNKNOWN, EffortParams, TerrainGrid
from least_effort.settings import Search, Settings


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


# --- walk: native 8-neighbour reverse Dijkstra against J0 (reference.walk) and the replay ---

def defaults():
    return EffortParams.from_settings(Settings())


@pytest.mark.parametrize("name", FIXTURES)
def test_native_walk_matches_j0_and_replays_to_its_cost(name):
    pytest.importorskip("least_effort_native")
    case, params = FIXTURES[name](), defaults()
    j0_cost, j0_cells = reference.walk(case.grid, params, case.source, case.goal)
    result = engine.walk(case.grid, params, case.source, case.goal)
    if case.feasible is not None:
        assert math.isfinite(j0_cost) == case.feasible
    if not math.isfinite(j0_cost):
        gap = reference.coverage_gap(case.grid, params, case.source, case.goal)
        if case.coverage_gap is not None:
            assert gap == case.coverage_gap
        status = "incomplete_coverage" if gap else "infeasible"
        assert result.status == status and result.stats["search_status"] == f"exhausted_{status}"
        assert not result.legs and not result.stats["cells"]
        return
    assert result.status == "optimal" and result.stats["limit"] is None
    assert result.effort_min == pytest.approx(j0_cost, rel=1e-9)
    cells = result.stats["cells"]
    assert cells[0] == case.source and cells[-1] == case.goal
    replay = validation.replay(case.grid, cells, params)
    assert replay.feasible and replay.effort_min == pytest.approx(result.effort_min, rel=1e-9)
    assert result.legs[0].length_m == pytest.approx(replay.length_m, rel=1e-9)
    assert result.legs[0].coordinates == [case.grid.centre(*cell) for cell in cells]
    assert 0 < result.stats["expanded"] <= case.grid.elevation.size
    assert result.stats["peak_bytes"] >= case.grid.elevation.size * 9  # dist + next_dir


def test_walk_fixtures_take_the_expected_lines():
    pytest.importorskip("least_effort_native")
    params = defaults()

    def walk(name):
        case = FIXTURES[name]()
        return case, engine.walk(case.grid, params, case.source, case.goal)

    _, flat = walk("flat")
    assert flat.effort_min == pytest.approx(16 * CELL / 80 * 1.5, rel=1e-12)  # 16 cells east, open forest
    assert walk("slope_up")[1].effort_min > walk("slope_down")[1].effort_min
    for name, gap in (("narrow_pass", (4, 10)), ("river", (15, 10))):
        _, result = walk(name)
        assert [cell for cell in result.stats["cells"] if cell[1] == 10] == [gap]
    case, result = walk("steep_shortcut")
    straight = validation.replay(case.grid, [(10, col) for col in range(5, 36)], params)
    assert straight.feasible and straight.effort_min > result.effort_min  # the ridge is allowed but dearer
    assert max(row for row, _ in result.stats["cells"]) >= RIDGE_ROWS  # round the ridge's end
    assert max(case.grid.elevation[cell] for cell in result.stats["cells"]) == 0


def _args(name):
    case = FIXTURES[name]()
    return case.grid, defaults(), case.source, case.goal


def test_walk_stops_at_its_limits():
    pytest.importorskip("least_effort_native")
    result = engine.walk(*_args("flat"), Search(max_expansions=5))
    assert result.status == "limit" and result.stats["limit"] == "expansions" and result.stats["expanded"] == 5
    assert not result.legs
    result = engine.walk(*_args("flat"), Search(memory_limit_mb=1e-3))  # 1 kB: not even the arrays fit
    assert result.status == "limit" and result.stats["limit"] == "memory"
    # A search with as much memory as it peaked at finishes the same; one byte less stops it.
    grid = TerrainGrid(np.zeros((300, 300)), np.zeros((300, 300)), CELL, 0, 0, "EPSG:3005")  # goal-centred front
    free = engine.walk(grid, defaults(), (0, 0), (150, 150))
    assert free.status == "optimal" and free.stats["peak_bytes"] > grid.elevation.size * 9 + 1024 * 16  # heap grew
    for limit, status in ((free.stats["peak_bytes"], "optimal"), (free.stats["peak_bytes"] - 1, "limit")):
        result = engine.walk(grid, defaults(), (0, 0), (150, 150), Search(memory_limit_mb=limit / 2**20))
        assert result.status == status
    assert result.stats["limit"] == "memory"


def test_walk_refuses_cells_outside_the_grid():
    pytest.importorskip("least_effort_native")
    grid, params, source, _ = _args("flat")
    with pytest.raises(ValueError, match="outside"):
        engine.walk(grid, params, source, (21, 0))


def test_walk_cli_writes_the_route(tmp_path, capsys):
    pytest.importorskip("least_effort_native")
    case = FIXTURES["river"]()
    path = tmp_path / "grid.npz"
    case.grid.save(path)
    point = lambda cell: ",".join(map(str, case.grid.centre(*cell)))
    out = tmp_path / "walk"
    assert cli.main(["walk", "--grid", str(path), "--from", point(case.source), "--to", point(case.goal),
                     "--output", str(out)]) == 0
    summary = json.loads(capsys.readouterr().out)
    expected = engine.walk(case.grid, defaults(), case.source, case.goal)
    assert summary["status"] == "optimal" and summary["effort_min"] == pytest.approx(expected.effort_min)
    saved = json.loads((out / "result.json").read_text())
    assert [tuple(cell) for cell in saved["stats"]["cells"]] == expected.stats["cells"]
    assert saved["settings"]["search"]["max_expansions"] == 0
    assert len(json.loads((out / "route.geojson").read_text())["features"]) == 1
    assert "<trkpt" in (out / "route.gpx").read_text()
    with pytest.raises(SystemExit) as exit_:
        cli.main(["walk", "--grid", str(path), "--from", "-50,-50", "--to", point(case.goal)])
    assert exit_.value.code == 2
    for args in (["--grid", str(tmp_path / "missing.npz")], ["--grid", str(path), "--config", str(tmp_path / "no.ini")]):
        with pytest.raises(SystemExit) as exit_:
            cli.main(args[2:] + ["walk"] + args[:2] + ["--from", point(case.source), "--to", point(case.goal)])
        assert exit_.value.code == 2


def test_walk_without_native_says_how_to_install(no_native):
    with pytest.raises(RuntimeError, match="pip install"):
        engine.walk(*_args("flat"))
