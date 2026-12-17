"""J2 and J3 against independent forward J0 and J1's strict coverage thresholds."""
import math

import numpy as np
import pytest

import fixtures as f
import reference
from least_effort import engine, validation
from least_effort.contract import PARKING_CONFIRMED, PARKING_UNCERTAIN, VehicleNetwork
from least_effort.settings import Search
from test_engine import _check_coverage
from test_j1 import WALKS
from test_journey import check_journey, params

GUIDANCE = ("none", "flat", "elevation")


@pytest.fixture(params=("forward_astar", "reverse_astar"))
def astar(request):
    pytest.importorskip("least_effort_native")
    return lambda **kwargs: Search(strategy=request.param, **kwargs)


def away_first():
    mask = np.zeros((21, 21), np.uint8)
    mask[5:16, 10] = mask[[5, 15], 4:11] = f.BARRIER
    return f.Case(f.grid(np.zeros_like(mask), mask), (10, 8), (10, 18), True)


def edge_rounding():
    return f.Case(f.grid(np.random.default_rng(1).uniform(-.5, .5, (41, 41))), (20, 0), (20, 12), True)


def test_interior_coverage_prunes_and_keeps_directional_cost(astar):
    g = f.grid(np.tile(np.arange(151) * .6, (151, 1)))
    costs = []
    for a, b in ((60, 90), (90, 60)):
        args = g, params(), (75, a), (75, b)
        baseline = engine.walk(*args)
        guided = engine.walk(*args, astar())
        assert guided.coverage == baseline.coverage
        assert guided.effort_min == pytest.approx(baseline.effort_min, abs=1e-9, rel=1e-9)
        assert guided.stats["expanded"] < baseline.stats["expanded"]
        costs.append(guided.effort_min)
    assert costs[0] > costs[1]


def test_gap_beside_goal_after_proof(astar):
    z = np.zeros((51, 51))
    z[24, 35] = np.nan
    case = f.Case(f.grid(z), (25, 15), (25, 35), True)
    args = case.grid, params(), case.source, case.goal
    guided = engine.walk(*args, astar())
    _check_coverage(case, params(), guided)
    assert guided.coverage == engine.walk(*args).coverage
    assert guided.coverage["elevation_gap"]


@pytest.mark.parametrize("make", [*WALKS.values(), away_first, edge_rounding], ids=[*WALKS, "away_first", "edge_rounding"])
def test_walk(make, astar):
    search = astar()
    case, p = make(), params()
    cost, _ = reference.walk(case.grid, p, case.source, case.goal, case.network)
    for guidance in GUIDANCE:
        result = engine.walk(case.grid, p, case.source, case.goal, search, case.network, _guidance=guidance)
        _check_coverage(case, p, result)
        if not math.isfinite(cost):
            gap = reference.coverage_gap(case.grid, p, case.source, case.goal, case.network)
            assert result.stats["search_status"] == ("exhausted_incomplete_coverage" if gap else "exhausted_infeasible")
            continue
        assert result.effort_min == pytest.approx(cost, rel=1e-9, abs=1e-9)
        replay = validation.replay_walk(case.grid, case.network, result.stats["states"], p)
        assert replay.feasible and replay.effort_min == pytest.approx(cost, rel=1e-9, abs=1e-9)
        if guidance == "none" and case.network is None:
            reverse = engine.walk(f.grid(-case.grid.elevation, case.grid.mask), p, case.goal, case.source)
            assert reverse.effort_min == pytest.approx(result.effort_min, rel=1e-9, abs=1e-9)


def stops(offset=0., pass_wall=False, road=False, random=None, uncertain=False):
    """Two symmetric stops with independently adjustable detours, or 300 random arrivals."""
    origin = (15., -75.)
    z = np.zeros((15, 75))
    mask = np.zeros(z.shape, np.uint8)
    if pass_wall:
        mask[:, 46] = f.BARRIER
        mask[7, 46] = 0
    points = [(304., -45.), (304., -105.)]
    bends = [(150., -50. + offset), (150., -100.)]
    if road:
        points = [(304., -75.), (404., -75.)]
        bends = [(150., -75.), (150., -30000. if offset else -75.)]
    if random is not None:
        rng = np.random.default_rng(random)
        z = rng.uniform(-.9, .9, z.shape)
        points = [(x * 10. + 4, -y * 10. - 5) for x in range(20, 50) for y in range(2, 12)]
        bends = [(150., y) for y in rng.uniform(-12000., -100., len(points))]
    g = f.grid(z, mask)
    lines = [f.networks.Line("dra:road", np.array([*points, (654., -75.)]), 0)] if road else [
        f.networks.Line(f"dra:{i}", np.array([(x, y), (x + 2, y)]), 0) for i, (x, y) in enumerate(points)]
    ped = f.networks.build(lines, g, f.SMOOTHING_M)
    nodes = {tuple(xy): i for i, xy in enumerate(ped.nodes)}
    edges, parking = [], []
    for i, xy in enumerate(points, 1):
        v = i + len(points)
        edges.extend([(0, i), (i, v)])
        parking.append((v, nodes[xy], PARKING_UNCERTAIN if uncertain and i == 1 else PARKING_CONFIRMED))
    vehicle = VehicleNetwork(np.array([origin, *bends, *points]), np.array(edges), stops=parking)
    return f.JourneyCase(g, ped, vehicle, origin, (705., -75.), f.journey_drive(parking_min=.1), {})


def origin_absorbed():
    # A cheap drive overtakes the walk along the only open row.
    case = stops(road=True)
    case.grid.mask[:7] = case.grid.mask[8:] = f.BARRIER
    return case


CASES = dict(origin_absorbed=origin_absorbed, merge_at_pass=lambda: stops(-12, True), merge_at_pass_swapped=lambda: stops(12, True),
             merge_on_road=lambda: stops(1, road=True), seed_on_path=lambda: stops(road=True),
             near_tie=lambda: stops(.4), near_tie_swapped=lambda: stops(-.4), exact_tie=stops,
             conservative_same=lambda: stops(12, uncertain=True), conservative_own=lambda: stops(-12, uncertain=True),
             goal_is_stop=f.drive_only)
CASES.update({f"many_stops_{i}": lambda i=i: stops(random=i) for i in range(10)})
CASES.update(f.JOURNEY_FIXTURES)


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("guidance", GUIDANCE)
def test_journey(name, guidance, astar):
    search = astar()
    result = check_journey(CASES[name](), search=search, _guidance=guidance)
    if name in ("merge_at_pass", "near_tie_swapped", "merge_on_road", "conservative_own"):
        assert result.stats["stop"] == 0
    if name in ("merge_at_pass_swapped", "near_tie", "seed_on_path", "conservative_same"):
        assert result.stats["stop"] == 1
    if name == "origin_absorbed":
        walk = result.comparisons["walk_only"]
        assert result.parking and walk.effort_min > result.effort_min
        assert result.stats["searches"][1] == "ran"
    if name.startswith("conservative_"):
        assert result.stats["searches"][2] == ("covered" if name.endswith("same") else "ran")


def test_saved_paths_share_storage_and_respect_memory_limit(astar):
    grid = f.grid(np.zeros((1, 100_000)))
    args = grid, params(), None, None, (5., -5.), (999995., -5.)
    limited = engine.journey(*args, astar(memory_limit_mb=4), fixed_area=True)
    assert limited.status == "limit" and limited.stats["limit"] == "memory"
    assert limited.stats["peak_bytes"] <= 4 * 2**20
    assert not limited.stats["states"]
    result = engine.journey(*args, astar(memory_limit_mb=8), fixed_area=True)
    assert result.status == "optimal"
    assert result.stats["searches"] == ["ran", "copied", "copied"]
    assert 32 * 100_000 <= result.stats["peak_bytes"] <= 8 * 2**20
    for other in result.comparisons.values():
        assert other.stats["states"] == result.stats["states"]


def test_limits(astar):
    case = f.flat()
    for search, reason in [(astar(memory_limit_mb=.001), "memory"), (astar(max_expansions=1), "expansions")]:
        r = engine.walk(case.grid, params(), case.source, case.goal, search)
        assert r.status == "limit" and r.stats["limit"] == reason and not r.legs
    r = engine.walk(case.grid, params(), case.source, case.source, astar(max_expansions=1))
    assert r.status == "limit" and r.stats["limit_phase"] == "coverage" and not r.stats["states"]


def test_reverse_astar_continues_past_an_expensive_first_stop():
    pytest.importorskip("least_effort_native")
    case = stops(1, road=True)
    search = Search(strategy="reverse_astar")
    guided = check_journey(case, search=search)
    plain = check_journey(case, search=search, _guidance="none")
    first, winner = (cost for _, cost in guided.stats["trace"])
    assert first > winner == guided.effort_min
    assert guided.stats["stop"] == 0
    assert guided.stats["expanded"] < plain.stats["expanded"]
