"""Exact regression data captured from 9f285d9 before extracting the shared walking core. unknown_cells_on_path of
rough_2 to rough_5_network is later (2026-12-17): the cells a path's network edges lie in count since then. Exact
endpoints (A2, 2026-12-17) changed only journeys whose ends are not cell centres or that drive (the walk to the car,
5 m, and the ramp it starts on) and added their fixtures; every walk and every other walk_only journey is as before."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

import reference
from fixtures import COVERAGE_FIXTURES, EXHAUSTED_FIXTURES, FIXTURES, JOURNEY_FIXTURES, NETWORK_FIXTURES
from least_effort import effort, engine
from least_effort.contract import EffortParams
from least_effort.settings import Settings


WALKS = {**FIXTURES, **NETWORK_FIXTURES,
         **{name: spec[0] for name, spec in (COVERAGE_FIXTURES | EXHAUSTED_FIXTURES).items()}}
PINS = Path(__file__).with_name("j1_pins.json")


def pin(result):
    stats = result.stats
    return dict(status=result.status, cost=result.effort_min, coverage=result.coverage,
                **{k: stats.get(k) for k in ("search_status", "expanded", "seed", "stop", "drive_edges", "states")})


def results():
    settings = Settings()
    settings.search.strategy = "reverse_dijkstra"
    params = EffortParams.from_settings(settings)
    for name, make in WALKS.items():
        c = make()
        yield "walk/" + name, engine.walk(c.grid, params, c.source, c.goal, settings.search, network=c.network)
    for name, make in JOURNEY_FIXTURES.items():
        c = make()
        primary = engine.journey(c.grid, params, c.ped, c.vehicle, c.origin, c.destination,
                                 settings.search, drive_settings=c.drive, exclusions=c.exclusions)
        for policy, result in ({"primary": primary} | primary.comparisons).items():
            yield f"journey/{name}/{policy}", result


def test_j1_pins():
    pytest.importorskip("least_effort_native")
    expected = json.loads(PINS.read_text())
    for key, result in results():
        stats = result.stats
        trace = stats["trace"]
        assert len(trace) <= stats["seeds_settled"], key
        assert all(0 <= t <= stats["runtime_s"] for t, _ in trace), key
        assert all(a <= b and x > y for (a, x), (b, y) in zip(trace, trace[1:])), key
        if stats["search_status"] == "optimal":
            # The native cost (seed access + dist) and the legs' sum (walk to the car, drive, walk, parking) add the
            # same terms in another order.
            assert trace[-1][1] == pytest.approx(result.effort_min, rel=1e-12), key
        else:
            assert not trace, key
        if key.startswith("walk/"):
            assert stats["seeds_settled"] == len(trace), key
        assert json.loads(json.dumps(pin(result))) == expected.pop(key), key
    assert not expected


def test_competing_seed_trace():
    pytest.importorskip("least_effort_native")
    case = JOURNEY_FIXTURES["expensive_first_stop"]()
    settings = Settings()
    settings.search.strategy = "reverse_dijkstra"
    primary = engine.journey(case.grid, EffortParams.from_settings(settings), case.ped, case.vehicle,
                             case.origin, case.destination, settings.search, drive_settings=case.drive)
    assert len(primary.stats["trace"]) == 2
    assert primary.stats["seeds_settled"] == 12


def test_movement_bounds():
    """Every open arc dominates L. Check triangles in both directions with a fixed third vertex."""
    params = EffortParams.from_settings(Settings())
    bounds = {on: (reference._Flat(params, on), effort.Bound(params, on)) for on in (False, True)}
    for name, make in (WALKS | JOURNEY_FIXTURES).items():
        case = make()
        grid = case.grid
        net = case.ped if name in JOURNEY_FIXTURES else case.network
        moves = reference._moves(net)
        states = list(np.ndindex(grid.mask.shape))
        if net is not None:
            states.extend(range(len(net.nodes)))
        points = {u: reference._spot(grid, net, u) for u in states}
        anchor = next(p for p in points.values() if math.isfinite(p[2]))
        for u in states:
            for v in reference._successors(grid, u, *moves):
                cost = reference._cost(grid, net, u, v, params)
                if not math.isfinite(cost):
                    continue
                a, b = points[u], points[v]
                for bound in bounds[net is not None]:
                    def lower(x, y):
                        return reference._bound(grid, net, bound, x, y)

                    step = lower(a, b)
                    assert step <= cost + 1e-12, (name, u, v)
                    assert lower(anchor, b) <= lower(anchor, a) + step + 1e-12, (name, u, v)
                    assert lower(a, anchor) <= step + lower(b, anchor) + 1e-12, (name, u, v)
