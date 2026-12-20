import json
import math
import sys

import numpy as np
import pytest

import reference
from fixtures import CELL, COVERAGE_FIXTURES, Case, EXHAUSTED_FIXTURES, FIXTURES, NETWORK_FIXTURES, RIDGE_ROWS, enclosed_goal
from least_effort import __main__ as cli
from least_effort import effort, engine, results, validation
from least_effort.contract import BARRIER, BRIDGE, UNKNOWN, EffortParams, Network, TerrainGrid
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


FLAGS = ("elevation_gap", "grid_edge")


def _check_coverage(case, params, result):
    """The native coverage flags equal J0's (reference.coverage; for an infeasible search grid_edge is
    reference.edge_join); an optimal search's walk is reported optimal only when no flag is set and no UNKNOWN
    cell lies on it (every network source counts as loaded here), with a warning per reason otherwise."""
    flags = reference.coverage(case.grid, params, case.source, case.goal, case.network)
    if result.stats["search_status"] == "exhausted_infeasible":
        flags["grid_edge"] = reference.edge_join(case.grid, params, case.source, case.goal, case.network)
    assert {k: result.coverage[k] for k in FLAGS} == flags
    assert result.coverage["network"] == ("off" if case.network is None else "given")
    assert result.coverage["area"] == "auto"
    if result.stats["search_status"] != "optimal":
        assert result.coverage["unknown_cells_on_path"] is None
        return flags
    unknown = validation.replay_walk(case.grid, case.network, result.stats["states"], params).unknown_cells
    assert result.coverage["unknown_cells_on_path"] == unknown
    reasons = sum(flags.values()) + bool(unknown)
    assert result.status == ("incomplete_coverage" if reasons else "optimal") and len(result.warnings) == reasons
    return flags


def test_closed_steps_turn_the_walk_one_way_only():
    # D1: steps fine terrain does not allow are closed in the search, in J0 and in the replay, in their own
    # direction: east-going steps out of column 9 in rows 4-16 closed, so the walk east goes round them and the
    # walk west keeps the straight line.
    pytest.importorskip("least_effort_native")
    from least_effort.contract import DIRECTIONS
    case, params = FIXTURES["flat"](), defaults()
    plain = engine.walk(case.grid, params, case.source, case.goal)
    closed = np.zeros(case.grid.shape, np.uint16)
    closed[4:17, 9] = sum(1 << DIRECTIONS.index(d) for d in ((-1, 1), (0, 1), (1, 1)))
    flagged = TerrainGrid(case.grid.elevation, case.grid.mask, case.grid.cell_m, 0., 0., case.grid.crs, closed_steps=closed)
    east = engine.walk(flagged, params, case.source, case.goal)
    j0_cost, _ = reference.walk(flagged, params, case.source, case.goal)
    assert east.stats["search_status"] == "optimal" and east.effort_min == pytest.approx(j0_cost, rel=1e-9)
    assert east.effort_min > plain.effort_min * 1.05
    cells = east.stats["cells"]
    assert not any(flagged.step_closed(a, b) for a, b in zip(cells, cells[1:]))
    assert validation.replay(flagged, cells, params).effort_min == pytest.approx(east.effort_min, rel=1e-9)
    assert not validation.replay(flagged, plain.stats["cells"], params).feasible  # the straight line uses a closed step
    _check_coverage(Case(flagged, case.source, case.goal, True), params, east)
    west = engine.walk(flagged, params, case.goal, case.source)
    assert west.effort_min == pytest.approx(engine.walk(case.grid, params, case.goal, case.source).effort_min, rel=1e-12)


@pytest.mark.parametrize("name", FIXTURES)
def test_native_walk_matches_j0_and_replays_to_its_cost(name):
    pytest.importorskip("least_effort_native")
    case, params = FIXTURES[name](), defaults()
    j0_cost, j0_cells = reference.walk(case.grid, params, case.source, case.goal)
    result = engine.walk(case.grid, params, case.source, case.goal)
    if case.feasible is not None:
        assert math.isfinite(j0_cost) == case.feasible
    flags = _check_coverage(case, params, result)
    if not math.isfinite(j0_cost):
        gap = reference.coverage_gap(case.grid, params, case.source, case.goal)
        if case.coverage_gap is not None:
            assert gap == case.coverage_gap
        searched = "incomplete_coverage" if gap else "infeasible"
        assert result.stats["search_status"] == f"exhausted_{searched}"
        assert result.status == ("incomplete_coverage" if gap or flags["grid_edge"] else "infeasible")
        assert not result.legs and not result.stats["cells"]
        return
    assert result.stats["search_status"] == "optimal" and result.stats["limit"] is None
    assert result.effort_min == pytest.approx(j0_cost, rel=1e-9)
    cells = result.stats["cells"]
    assert cells[0] == case.source and cells[-1] == case.goal
    replay = validation.replay(case.grid, cells, params)
    assert replay.feasible and replay.effort_min == pytest.approx(result.effort_min, rel=1e-9)
    assert result.legs[0].length_m == pytest.approx(replay.length_m, rel=1e-9)
    assert result.legs[0].coordinates == [case.grid.centre(*cell) for cell in cells]
    assert result.legs[0].on == "terrain" and result.stats["states"] == cells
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
    assert result.stats["limit_phase"] == "search" and not result.legs
    assert result.coverage == {"network": "off", "area": "auto", "unknown_cells_on_path": None, "elevation_gap": None,
                               "grid_edge": None}
    result = engine.walk(*_args("flat"), Search(memory_limit_mb=1e-3))  # 1 kB: not even the arrays fit
    assert result.status == "limit" and result.stats["limit"] == "memory"
    # A search with as much memory as it peaked at finishes the same; one byte less stops it.
    grid = TerrainGrid(np.zeros((300, 300)), np.zeros((300, 300)), CELL, 0, 0, "EPSG:3005")  # goal-centred front
    free = engine.walk(grid, defaults(), (0, 0), (150, 150))
    assert free.stats["search_status"] == "optimal" and free.stats["peak_bytes"] > grid.elevation.size * 9 + 1024 * 16  # heap grew
    for limit, status in ((free.stats["peak_bytes"], "optimal"), (free.stats["peak_bytes"] - 1, "limit")):
        result = engine.walk(grid, defaults(), (0, 0), (150, 150), Search(memory_limit_mb=limit / 2**20))
        assert result.stats["search_status"] == status
    assert result.stats["limit"] == "memory"
    # With a network the graph is built within the limits: refused before building when it would not fit.
    case = NETWORK_FIXTURES["hairpin"]()
    for search, phase in ((Search(memory_limit_mb=1e-4), "graph"), (Search(max_expansions=5), "search")):
        result = engine.walk(case.grid, defaults(), case.source, case.goal, search, network=case.network)
        assert (result.status, result.stats["limit_phase"]) == ("limit", phase) and not result.legs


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
    assert summary["status"] == expected.status and summary["effort_min"] == pytest.approx(expected.effort_min)
    assert summary["coverage"] == expected.coverage and summary["warnings"] == expected.warnings
    assert cli.main(["walk", "--grid", str(path), "--from", point(case.source), "--to", point(case.goal),
                     "--fixed-area"]) == 0
    assert json.loads(capsys.readouterr().out)["coverage"]["area"] == "fixed"
    saved = json.loads((out / "result.json").read_text())
    assert [tuple(cell) for cell in saved["stats"]["cells"]] == expected.stats["cells"]
    assert saved["coverage"] == expected.coverage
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


def test_walk_cli_walks_on_a_network(tmp_path, capsys):
    pytest.importorskip("least_effort_native")
    case = NETWORK_FIXTURES["hairpin"]()
    grid_path, network_path, out = tmp_path / "grid.npz", tmp_path / "network.npz", tmp_path / "walk"
    case.grid.save(grid_path)
    case.network.save(network_path)
    point = lambda cell: ",".join(map(str, case.grid.centre(*cell)))
    args = ["walk", "--grid", str(grid_path), "--from", point(case.source), "--to", point(case.goal)]
    assert cli.main(args + ["--network", str(network_path), "--output", str(out)]) == 0
    summary = json.loads(capsys.readouterr().out)
    expected = engine.walk(case.grid, defaults(), case.source, case.goal, network=case.network)
    assert summary["effort_min"] == pytest.approx(expected.effort_min)
    assert summary["length_m"] == pytest.approx(sum(leg.length_m for leg in expected.legs))
    saved = json.loads((out / "result.json").read_text())
    assert [leg["on"] for leg in saved["legs"]] == ["terrain", "network", "terrain", "network", "terrain"]
    assert summary["coverage"]["network"] == "given"
    assert cli.main(args) == 0  # without --network: the walk stays on the cells, and costs more
    assert json.loads(capsys.readouterr().out)["effort_min"] > summary["effort_min"]
    # prepare_network's info.json beside the network gives its sources' status.
    (tmp_path / "info.json").write_text(json.dumps(NO_OSM))
    assert cli.main(args + ["--network", str(network_path)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["coverage"]["network"] == {"dra": "available", "osm": "unavailable"}
    assert summary["status"] == "incomplete_coverage" and any("(osm)" in w for w in summary["warnings"])
    for wrong in ({"cache_key": "a grid's info"}, {"sources": ["dra"], "complete": True}):  # prepare_grid's; malformed
        (tmp_path / "info.json").write_text(json.dumps(wrong))
        with pytest.raises(SystemExit) as exit_:
            cli.main(args + ["--network", str(network_path)])
        assert exit_.value.code == 2
    with pytest.raises(SystemExit) as exit_:
        cli.main(args + ["--network", str(tmp_path / "missing.npz")])
    assert exit_.value.code == 2


def test_walk_without_native_says_how_to_install(no_native):
    with pytest.raises(RuntimeError, match="pip install"):
        engine.walk(*_args("flat"))


# --- walk with a pedestrian network ---

# Phase 1 (commit 4d179f6): the search's outcome (engine.STATUS of search_status: coverage aside), effort
# and states settled per fixture with no network.
PHASE1 = {
    "flat": ("optimal", 3.0, 343),
    "slope_up": ("optimal", 9.567766221842076, 331),
    "slope_down": ("optimal", 1.9121663110607177, 311),
    "saddle": ("optimal", 8.295136826730392, 940),
    "narrow_pass": ("optimal", 5.962310601229375, 387),
    "cliff": ("infeasible", None, 231),
    "cliff_up": ("infeasible", None, 210),
    "river": ("optimal", 5.212310601229375, 377),
    "diagonal_wall": ("infeasible", None, 105),
    "steep_shortcut": ("optimal", 8.65776108834589, 1203),
    "elevation_gap": ("incomplete_coverage", None, 210),
    "gap_behind_wall": ("infeasible", None, 210),
    "wall_behind_gap": ("infeasible", None, 105),
    "gap_past_a_corner": ("infeasible", None, 104),
    "source_without_elevation": ("incomplete_coverage", None, 440),
    "goal_without_elevation": ("incomplete_coverage", None, 0),
    "river_between_voids": ("infeasible", None, 209),
    "rough_0": ("optimal", 9.446711559247886, 501),
    "rough_1": ("infeasible", None, 1),
    "rough_2": ("optimal", 7.125235676674754, 488),
    "rough_3": ("optimal", 17.249391768353444, 519),
    "rough_4": ("optimal", 9.815249365769127, 530),
    "rough_5": ("optimal", 9.22175556680518, 473)
}


@pytest.mark.parametrize("name", FIXTURES)
def test_no_network_and_an_empty_network_keep_phase_1s_walks(name):
    pytest.importorskip("least_effort_native")
    case, params = FIXTURES[name](), defaults()
    for network in (None, Network.empty()):
        result = engine.walk(case.grid, params, case.source, case.goal, network=network)
        outcome = engine.STATUS[result.stats["search_status"]]
        assert (outcome, result.effort_min if result.legs else None, result.stats["expanded"]) == PHASE1[name]
        assert len(result.legs) <= 1 and result.stats["states"] == result.stats["cells"]


def _check_against_j0(case, params):
    """The native walk equals J0 and replays (validation.replay_walk) to its own cost, leg by leg."""
    j0_cost, j0_states = reference.walk(case.grid, params, case.source, case.goal, case.network)
    result = engine.walk(case.grid, params, case.source, case.goal, network=case.network)
    if case.feasible is not None:
        assert math.isfinite(j0_cost) == case.feasible
    if not math.isfinite(j0_cost):
        gap = reference.coverage_gap(case.grid, params, case.source, case.goal, case.network)
        if case.coverage_gap is not None:
            assert gap == case.coverage_gap
        flags = _check_coverage(case, params, result)
        assert result.status == ("incomplete_coverage" if gap or flags["grid_edge"] else "infeasible") and not result.legs
        return result
    assert result.stats["search_status"] == "optimal" and result.effort_min == pytest.approx(j0_cost, rel=1e-9)
    _check_coverage(case, params, result)
    states = result.stats["states"]
    assert states[0] == case.source and states[-1] == case.goal
    assert result.stats["cells"] == [s for s in states if isinstance(s, tuple)]
    replay = validation.replay_walk(case.grid, case.network, states, params)
    assert replay.feasible and replay.effort_min == pytest.approx(result.effort_min, rel=1e-9)
    assert [leg.on for leg in result.legs] == [leg.on for leg in replay.legs]
    for leg, check in zip(result.legs, replay.legs):
        assert leg.kind == "walk" and leg.effort_min == pytest.approx(check.effort_min, rel=1e-9, abs=1e-12)
        assert leg.length_m == pytest.approx(check.length_m, rel=1e-9)
        assert leg.sources == check.sources
        assert leg.surfaces == pytest.approx(check.surfaces, rel=1e-9)
        # B2: the leg's description equals the replay's own split of the same movements
        assert leg.components == pytest.approx({"level": check.level_min, "grade": check.grade_min,
                                                "surface": check.surface_min, "cross_slope": check.cross_slope_min},
                                               rel=1e-9, abs=1e-12)
        assert (leg.ascent_m, leg.descent_m) == pytest.approx((check.ascent_m, check.descent_m), rel=1e-9, abs=1e-9)
        assert leg.profile[-1][0] == pytest.approx(check.length_m, rel=1e-9)
    for before, after in zip(result.legs, result.legs[1:]):
        assert before.on != after.on and before.coordinates[-1] == after.coordinates[0]  # shared transfer point
    return result


@pytest.mark.parametrize("name", NETWORK_FIXTURES)
def test_network_walk_matches_j0_and_replays_to_its_cost(name):
    pytest.importorskip("least_effort_native")
    _check_against_j0(NETWORK_FIXTURES[name](), defaults())


@pytest.mark.parametrize("name", ["saddle", "rough_2_network", "road_below_cliff"])
def test_a_16_direction_walk_is_described_as_the_search_costs_it(name):
    # 2:1 moves are costed in four pieces along the bilinear surface (B2's profile, ascent and components too)
    pytest.importorskip("least_effort_native")
    case = (NETWORK_FIXTURES.get(name) or FIXTURES[name])()
    case.grid.directions = 16
    case.feasible = None
    result = _check_against_j0(case, defaults())
    assert any(abs(a[0] - b[0]) + abs(a[1] - b[1]) == 3 for a, b in zip(result.stats["cells"], result.stats["cells"][1:]))


def _walk(name, params=None):
    case = NETWORK_FIXTURES[name]()
    return case, engine.walk(case.grid, params or defaults(), case.source, case.goal, network=case.network)


def _connector(case, cell):
    """A connector the builder made into `cell`: its node."""
    rows = case.network.connectors
    return int(rows[(rows[:, 1] == cell[0]) & (rows[:, 2] == cell[1])][0, 0])


def test_the_walk_follows_the_road_below_the_cliff_to_the_ramp():
    pytest.importorskip("least_effort_native")
    case, result = _walk("road_below_cliff")
    assert [leg.on for leg in result.legs] == ["terrain", "network", "terrain"]
    assert result.legs[1].sources == ["road"] and set(result.legs[1].surfaces) == {"good_road"}
    assert result.legs[1].coordinates[-1][0] >= 220  # off the road only at the ramp (columns 24-29)
    # No connector joins the road to the top: a road node to a top cell is refused, as is any node off its cell.
    node = _connector(case, (5, 5))
    forged = validation.replay_walk(case.grid, case.network, [node, (7, 5)], defaults())
    assert not forged.feasible and "does not lie in cell" in forged.reason


def test_a_road_on_the_cliff_edge_has_connectors_that_break_the_grade_limit():
    pytest.importorskip("least_effort_native")
    case, result = _walk("road_on_cliff_edge")
    node = _connector(case, (7, 5))  # the builder's connector into the top cell
    forged = validation.replay_walk(case.grid, case.network, [node, (7, 5)], defaults())
    assert not forged.feasible and "grade" in forged.reason
    assert all(leg.on == "terrain" for leg in result.legs)


def test_the_abandoned_road_wins_at_its_factor_and_loses_when_it_is_raised():
    pytest.importorskip("least_effort_native")
    _, result = _walk("abandoned_road")
    straight = 36 * CELL / 80 * 1.5  # 36 cells east through open forest
    assert result.effort_min < straight
    road = [leg for leg in result.legs if leg.on == "network"]
    assert len(road) == 1 and road[0].surfaces == {"abandoned_road": pytest.approx(road[0].length_m, rel=1e-12)}
    assert road[0].effort_min == pytest.approx(road[0].length_m / 80 * 1.25, rel=1e-12)  # flat: 3D = level
    params = defaults()
    params.surface_factors[3] = 2.  # abandoned_road
    case, raised = _walk("abandoned_road", params)
    assert [leg.on for leg in raised.legs] == ["terrain"] and raised.effort_min == pytest.approx(straight, rel=1e-12)
    _check_against_j0(case, params)


def test_the_walk_leaves_the_road_at_the_hairpin_and_rejoins_it():
    pytest.importorskip("least_effort_native")
    case, result = _walk("hairpin")
    assert [leg.on for leg in result.legs] == ["terrain", "network", "terrain", "network", "terrain"]
    cross = result.legs[2]  # connectors sit in the terrain leg: it starts and ends on road nodes
    nodes = {tuple(map(float, p)) for p in case.network.nodes}
    assert cross.coordinates[0] in nodes and cross.coordinates[-1] in nodes
    assert all(p not in nodes for p in cross.coordinates[1:-1])
    assert max(y for _, y in sum((leg.coordinates for leg in result.legs), [])) < -200  # never up the hairpin


def test_the_bridge_carries_the_walk_over_the_river_and_has_no_connectors():
    pytest.importorskip("least_effort_native")
    case, result = _walk("bridge_over_river")
    bridge = case.network.edge_flags & BRIDGE != 0
    deck = set(case.network.edges[bridge].ravel()) - set(case.network.edges[~bridge].ravel())
    assert deck and not deck & set(case.network.connectors[:, 0].tolist())
    assert [leg.on for leg in result.legs] == ["terrain", "network", "terrain"]
    assert result.legs[1].sources == ["west", "bridge", "east"]


def test_only_the_network_lets_the_coverage_flood_reach_a_gap_past_the_river():
    pytest.importorskip("least_effort_native")
    case, result = _walk("bridge_to_a_gap")
    assert result.status == "incomplete_coverage" and not result.legs
    alone = engine.walk(case.grid, defaults(), case.source, case.goal, fixed_area=True)  # no way round outside
    assert alone.status == "infeasible" and alone.stats["search_status"] == "exhausted_infeasible"


def test_the_gorge_floor_is_reached_by_its_slope_never_from_the_deck():
    pytest.importorskip("least_effort_native")
    case, result = _walk("bridge_over_gorge")
    bridge = case.network.edge_flags & BRIDGE != 0
    deck = set(case.network.edges[bridge].ravel()) - set(case.network.edges[~bridge].ravel())
    assert not deck & {s for s in result.stats["states"] if isinstance(s, int)}
    assert max(r for r, _ in result.stats["cells"]) >= 12  # round by the gorge's southern slope
    above = next(v for v in deck if case.grid.cell(*case.network.nodes[v]) == (3, 10))
    forged = validation.replay_walk(case.grid, case.network, [above, (3, 10)], defaults())
    assert not forged.feasible and "bridge or tunnel" in forged.reason


def test_switching_between_crossing_roads_costs_exactly_two_connectors():
    pytest.importorskip("least_effort_native")
    case, result = _walk("crossing")
    assert [leg.on for leg in result.legs] == ["terrain", "network", "terrain", "network", "terrain"]
    switch = result.legs[2]
    assert switch.coordinates == [(100., -103.), (105., -105.), (103., -100.)]
    assert switch.effort_min == pytest.approx(2 * math.sqrt(29) / 80 * 1.5, rel=1e-9)
    assert [leg.sources for leg in result.legs[1::2]] == [["A"], ["B"]]
    case = NETWORK_FIXTURES["crossing_barrier"]()  # the crossing cell is a barrier: no switch, no walk in the area
    blocked = engine.walk(case.grid, defaults(), case.source, case.goal, network=case.network, fixed_area=True)
    assert blocked.status == "infeasible"
    case, bridged = _walk("crossing_bridge")  # B is a bridge: no switch onto it, the cells carry the walk
    assert [leg.on for leg in bridged.legs] == ["terrain", "network", "terrain"]
    assert bridged.legs[1].sources == ["A"] and (19, 10) in bridged.stats["cells"]


def test_start_equal_to_goal_gives_no_legs_and_empty_exports():
    pytest.importorskip("least_effort_native")
    case = NETWORK_FIXTURES["hairpin"]()
    result = engine.walk(case.grid, defaults(), case.source, case.source, network=case.network)
    assert result.status == "optimal" and result.legs == [] and result.effort_min == 0
    assert result.stats["cells"] == result.stats["states"] == [case.source]
    assert results.to_geojson(result)["features"] == [] and "<trk>" not in results.to_gpx(result)
    edge = (case.source[0], 0)  # nothing beats a walk of cost 0, even on the grid's edge
    result = engine.walk(case.grid, defaults(), edge, edge, network=case.network)
    assert result.status == "optimal" and not result.warnings
    assert (result.coverage["elevation_gap"], result.coverage["grid_edge"]) == (False, False)
    assert reference.coverage(case.grid, defaults(), edge, edge, case.network) == {"elevation_gap": False, "grid_edge": False}


# --- coverage ---

def test_native_and_python_coverage_bounds_agree():
    native = pytest.importorskip("least_effort_native")
    from test_effort import NARROW
    for p in (defaults(), NARROW):
        args = (p.reference_pace_m_per_min, p.max_uphill_grade, p.max_downhill_grade, p.off_network_factor,
                p.cross_slopes, p.cross_slope_factors)
        assert native.min_effort_per_m(*args, p.surface_factors) == pytest.approx(effort.min_effort_per_m(p), rel=1e-15)
        assert native.min_effort_per_m(*args) == pytest.approx(effort.min_effort_per_m(p, network=False), rel=1e-15)


@pytest.mark.parametrize("name", COVERAGE_FIXTURES)
def test_coverage_flags_match_j0_and_decide_the_status(name):
    pytest.importorskip("least_effort_native")
    factory, status, raised = COVERAGE_FIXTURES[name]
    result = _check_against_j0(factory(), defaults())
    assert result.status == status and result.legs  # an incomplete walk is kept
    assert {k for k in (*FLAGS, "unknown_cells_on_path") if result.coverage[k]} == set(raised)


@pytest.mark.parametrize("name", EXHAUSTED_FIXTURES)
def test_an_infeasible_walk_is_incomplete_when_a_walk_outside_the_grid_might_join_its_ends(name):
    pytest.importorskip("least_effort_native")
    factory, status, edge = EXHAUSTED_FIXTURES[name]
    case = factory()
    result = _check_against_j0(case, defaults())  # grid_edge = J0's edge_join
    assert result.stats["search_status"] == "exhausted_infeasible"
    assert (result.status, result.coverage["grid_edge"]) == (status, edge)
    assert [w for w in result.warnings if "widen the area" in w] == result.warnings[:int(edge)]
    fixed = engine.walk(case.grid, defaults(), case.source, case.goal, network=case.network, fixed_area=True)
    assert (fixed.status, fixed.coverage["area"], fixed.coverage["grid_edge"], fixed.warnings) == (
        "infeasible", "fixed", None, [])


def test_a_fixed_area_runs_no_flood_for_the_grids_edge():
    pytest.importorskip("least_effort_native")
    # A river down column 598 of a 600 x 600 grid: from the centre the edge flood outgrows the first heap
    # buffer before meeting the edge, so a limit just above the arrays stops it in an auto area.
    mask = np.zeros((600, 600), np.uint8)
    mask[:, 598] = BARRIER
    grid = TerrainGrid(np.zeros((600, 600)), mask, CELL, 0, 0, "EPSG:3005")
    hull = 16 * len(effort.Bound(defaults()).grades)  # the coverage bound's hull counts too
    search = Search(memory_limit_mb=(grid.elevation.size * 9 + 1024 * 16 + hull) / 2**20)
    auto = engine.walk(grid, defaults(), (300, 300), (300, 599), search)
    assert (auto.status, auto.stats["limit_phase"]) == ("limit", "coverage")
    fixed = engine.walk(grid, defaults(), (300, 300), (300, 599), search, fixed_area=True)
    assert (fixed.status, fixed.coverage["grid_edge"], fixed.stats["search_status"]) == (
        "infeasible", None, "exhausted_infeasible")


def test_a_fixed_area_does_not_judge_the_grids_edge():
    pytest.importorskip("least_effort_native")
    for name in ("edge_at_goal", "road_off_edge"):
        case = COVERAGE_FIXTURES[name][0]()
        auto = engine.walk(case.grid, defaults(), case.source, case.goal, network=case.network)
        fixed = engine.walk(case.grid, defaults(), case.source, case.goal, network=case.network, fixed_area=True)
        assert auto.status == "incomplete_coverage" and auto.coverage["grid_edge"]
        assert (fixed.status, fixed.coverage["area"], fixed.coverage["grid_edge"], fixed.warnings) == (
            "optimal", "fixed", None, [])
        assert fixed.effort_min == auto.effort_min and fixed.coverage["elevation_gap"] is False


LOADED = {"sources": {"dra": {"status": "available"}, "osm": {"status": "stale"}}, "complete": True}
NO_OSM = {"sources": {"dra": {"status": "available"}, "osm": {"status": "unavailable"}}, "complete": False}


def test_a_missing_network_source_leaves_the_answer_incomplete_with_and_without_a_walk():
    pytest.importorskip("least_effort_native")
    case = COVERAGE_FIXTURES["road_across_field"][0]()
    walk = lambda **kw: engine.walk(case.grid, defaults(), case.source, case.goal, **kw)
    loaded = walk(network=case.network, network_info=LOADED)
    assert loaded.status == "optimal" and not loaded.warnings
    assert loaded.coverage["network"] == {"dra": "available", "osm": "stale"}
    missing = walk(network=case.network, network_info=NO_OSM)
    assert missing.status == "incomplete_coverage" and missing.effort_min == loaded.effort_min
    assert [leg.on for leg in missing.legs] == ["terrain", "network", "terrain"]
    assert len(missing.warnings) == 1 and "(osm)" in missing.warnings[0]
    off = walk(network_info=NO_OSM)  # terrain only by request: no source to miss
    assert off.status == "optimal" and off.coverage["network"] == "off" and off.effort_min > loaded.effort_min
    case = NETWORK_FIXTURES["crossing_barrier"]()
    for info, status in ((LOADED, "infeasible"), (NO_OSM, "incomplete_coverage")):  # no way round outside the area
        result = engine.walk(case.grid, defaults(), case.source, case.goal, network=case.network, network_info=info,
                             fixed_area=True)
        assert result.status == status and not result.legs
    exported = results.to_json(result)
    assert exported["coverage"]["network"] == {"dra": "available", "osm": "unavailable"} and exported["warnings"]
    assert results.to_geojson(result)["properties"]["coverage"] == result.coverage


def test_a_limit_in_the_coverage_flood_is_reported_as_such():
    pytest.importorskip("least_effort_native")
    walk = lambda case, search=None: engine.walk(case.grid, defaults(), case.source, case.goal, search)
    probe = walk(enclosed_goal((5, 193)))  # the same search (the goal alone), a flood that ends at once
    assert probe.status == "incomplete_coverage" and probe.stats["expanded"] == 1
    far = enclosed_goal((0, 0))
    free = walk(far)
    assert free.status == "incomplete_coverage" and free.stats["limit_phase"] is None
    assert free.stats["peak_bytes"] > probe.stats["peak_bytes"]  # the flood's stack grew
    stopped = walk(far, Search(memory_limit_mb=probe.stats["peak_bytes"] / 2**20))
    assert (stopped.status, stopped.stats["limit"], stopped.stats["limit_phase"]) == ("limit", "memory", "coverage")
    assert stopped.coverage["elevation_gap"] is None and not stopped.warnings
