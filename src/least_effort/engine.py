"""Calls into the optional native engine (`least_effort_native`)."""
import importlib

from .contract import BARRIER, SURFACES, EffortParams, Leg, Network, Result, TerrainGrid
from .network import edge_cell
from .settings import Search

INSTALL = ".venv/bin/pip install ./src/least_effort_cpp"
# The native search's outcomes as contract statuses. exhausted_infeasible: no permitted path, and the
# source's or the goal's side is closed by barriers, grade or the grid's edge alone;
# exhausted_incomplete_coverage: no path on the grid as loaded, but both sides border cells without
# elevation, which may hide one.
STATUS = {"optimal": "optimal", "limit": "limit", "exhausted_infeasible": "infeasible",
          "exhausted_incomplete_coverage": "incomplete_coverage"}


def native():
    """The compiled module; imported on first use so the rest of the package works without it."""
    try:
        return importlib.import_module("least_effort_native")
    except ImportError as exc:
        raise RuntimeError(f"The least-effort native engine is not installed: run `{INSTALL}`") from exc


def available():
    try:
        native()
    except RuntimeError:
        return False
    return True


def checksum(grid: TerrainGrid):
    """Round-trip check of the terrain contract: the native side's view of the arrays."""
    return dict(native().checksum(grid.elevation, grid.mask))


def walk(grid: TerrainGrid, params: EffortParams, source, goal, search: Search | None = None,
         network: Network | None = None):
    """Least-effort walk from cell `source` to cell `goal` ((row, col)) over the 8-neighbour grid and, when
    given, a pedestrian `network` built on this grid.

    When the search proves the optimum the walk comes as legs alternating `on` the terrain and the network
    (a leg's effort is the drop in the search's effort-to-goal over it; start = goal gives no legs). stats
    hold the native search's record (`search_status`, `limit`, `expanded` (states settled), `peak_bytes`,
    `runtime_s`), the path's `cells` and its `states` in order: a cell (row, col) or a network node index.
    """
    search = search or Search()
    net = network if network is not None else Network.empty()
    out = native().walk(grid.elevation, grid.mask, grid.cell_m, params.reference_pace_m_per_min,
                        params.max_uphill_grade, params.max_downhill_grade, params.off_network_factor,
                        params.cross_slopes, params.cross_slope_factors, tuple(map(int, source)),
                        tuple(map(int, goal)), search.time_limit_s, search.max_expansions,
                        int(search.memory_limit_mb * 2**20), grid.origin_x, grid.origin_y, params.surface_factors,
                        net.nodes, net.node_z, net.edges, net.edge_surface, net.edge_flags, net.connectors)
    n, cols = grid.elevation.size, grid.shape[1]
    states = [(int(s) // cols, int(s) % cols) if s < n else int(s) - n for s in out["states"]]
    stats = {"search_status": out["status"], "limit": out["limit"] or None, "expanded": out["expanded"],
             "peak_bytes": out["peak_bytes"], "runtime_s": out["runtime_s"],
             "cells": [s for s in states if isinstance(s, tuple)], "states": states}
    legs = _legs(grid, net, states, out["dist"], out["cumulative_m"], out["edges"])
    return Result(STATUS[out["status"]], grid.crs, legs=legs, stats=stats)


def _legs(grid, net, states, dist, cumulative, edges):
    """Legs of a path: runs of movements on the network (vertex to vertex) or on the terrain (the rest)."""
    point = lambda s: grid.centre(*s) if isinstance(s, tuple) else tuple(map(float, net.nodes[s]))
    on = ["network" if isinstance(a, int) and isinstance(b, int) else "terrain" for a, b in zip(states, states[1:])]
    legs, first = [], 0
    for k in range(1, len(on) + 1):
        if k < len(on) and on[k] == on[first]:
            continue
        leg = Leg("walk", [point(s) for s in states[first:k + 1]], float(dist[first] - dist[k]),
                  float(cumulative[k] - cumulative[first]), on[first])
        if leg.on == "network":
            wet = False
            for j in range(first, k):
                e = int(edges[j])
                source = net.edge_sources[e]
                if source >= 0 and net.source_ids[source] not in leg.sources:
                    leg.sources.append(net.source_ids[source])
                name = SURFACES[net.edge_surface[e]]
                leg.surfaces[name] = leg.surfaces.get(name, 0.) + float(cumulative[j + 1] - cumulative[j])
                now = not net.edge_flags[e] and grid.mask[edge_cell(net, grid, e)] == BARRIER
                leg.water_crossings += int(now and not wet)
                wet = now
        legs.append(leg)
        first = k
    return legs
