"""Calls into the optional native engine (`least_effort_native`)."""
import importlib

import numpy as np

from .contract import (BARRIER, POLICIES, SURFACES, UNKNOWN, Drive, DriveParams, EffortParams, Leg, Network,
                       Result, TerrainGrid, VehicleNetwork)
from .geodata import KNOWN
from .network import edge_cell
from .settings import Search

INSTALL = ".venv/bin/pip install ./src/least_effort_cpp"
# The native search's outcomes as contract statuses (before coverage). exhausted_infeasible: no permitted
# path, and missing elevation cannot join source and goal; exhausted_incomplete_coverage: no path on the
# data as loaded, but cells or nodes without elevation may hide one.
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
         network: Network | None = None, network_info: dict | None = None, fixed_area: bool = False):
    """Least-effort walk from cell `source` to cell `goal` ((row, col)) over the 8-neighbour grid and, when
    given, a pedestrian `network` built on this grid (`network_info`: geodata.prepare_network's info, whose
    `sources` and `complete` say whether every source was loaded; without it the network counts as complete).

    When the search proves the optimum the walk comes as legs alternating `on` the terrain and the network
    (a leg's effort is the drop in the search's effort-to-goal over it; start = goal gives no legs). stats
    hold the native search's record (`search_status`, `limit`, `limit_phase`, `expanded` (states settled),
    `peak_bytes`, `runtime_s`; `limit_phase` `graph` when building the network graph stopped), the path's
    `cells` and its `states` in order: a cell (row, col) or a network node index. The status is
    `incomplete_coverage` (the walk kept) when the optimum rests on data not loaded: `Result.coverage` has
    `elevation_gap` or `grid_edge`, UNKNOWN cells on the path, or a network source missing; an exhausted
    search too when a network source is missing or (`grid_edge`) when both its ends reach the grid's edge.

    fixed_area: the grid is the area the walk may use (a drawn polygon or bounds), so a walk outside it is
    not wanted: `grid_edge` is not judged (None) and no walk leaving the grid is considered.
    """
    search = search or Search()
    net = network if network is not None else Network.empty()
    out = native().walk(grid.elevation, grid.mask, grid.cell_m, params.reference_pace_m_per_min,
                        params.max_uphill_grade, params.max_downhill_grade, params.off_network_factor,
                        params.cross_slopes, params.cross_slope_factors, tuple(map(int, source)),
                        tuple(map(int, goal)), search.time_limit_s, search.max_expansions,
                        int(search.memory_limit_mb * 2**20), grid.origin_x, grid.origin_y,
                        params.surface_factors if network is not None else np.zeros(0),  # none: terrain's bound
                        net.nodes, net.node_z, net.edges, net.edge_surface, net.edge_flags, net.connectors,
                        not fixed_area)  # a fixed area: the native search judges no edge, nor floods for it
    n, cols = grid.elevation.size, grid.shape[1]
    states = [(int(s) // cols, int(s) % cols) if s < n else int(s) - n for s in out["states"]]
    stats = {"search_status": out["status"], "limit": out["limit"] or None, "limit_phase": out["limit_phase"] or None,
             "expanded": out["expanded"], "peak_bytes": out["peak_bytes"], "runtime_s": out["runtime_s"],
             "cells": [s for s in states if isinstance(s, tuple)], "states": states}
    legs = _legs(grid, net, states, out["dist"], out["cumulative_m"], out["edges"])
    status, coverage, warnings = _coverage(grid, network, network_info, out, stats["cells"], fixed_area)
    return Result(status, grid.crs, legs=legs, stats=stats, coverage=coverage, warnings=warnings)


def _coverage(grid, network, network_info, out, cells, fixed_area=False):
    """(status, coverage, warnings) of a native walk's outcome. grid_edge: for a proven walk the native flag
    (an edge cell or a boundary vertex close enough that a walk leaving the grid might be cheaper), for an
    infeasible search its edge_join (both ends reach the grid's edge); None otherwise and in a fixed area."""
    status = STATUS[out["status"]]
    if network is None:
        sources, missing = "off", []
    elif network_info is None:
        sources, missing = "given", []
    else:
        sources = {name: record.get("status") for name, record in network_info["sources"].items()}
        missing = [name for name, state in sources.items() if state not in KNOWN]
        if not network_info["complete"] and not missing:
            missing = list(sources)
    walked = out["status"] == "optimal"  # the flags weigh a proven walk's cost; None otherwise
    edge = (None if fixed_area else bool(out["grid_edge"]) if walked
            else bool(out["edge_join"]) if out["status"] == "exhausted_infeasible" else None)
    coverage = {"network": sources, "area": "fixed" if fixed_area else "auto",
                "unknown_cells_on_path": sum(int(grid.mask[cell] == UNKNOWN) for cell in cells) if walked else None,
                "elevation_gap": bool(out["elevation_gap"]) if walked else None, "grid_edge": edge}
    warnings = []
    if missing and out["status"] != "limit":
        warnings.append(f"Network sources not loaded ({', '.join(missing)}): mapped roads or trails may be missing.")
    if walked:
        if coverage["elevation_gap"]:
            warnings.append("Cells or network nodes without elevation lie close enough that a cheaper walk "
                            "through them cannot be ruled out.")
        if coverage["grid_edge"]:
            warnings.append("The walk comes close enough to the grid's edge that a cheaper walk outside it "
                            "cannot be ruled out: widen the area.")
        if coverage["unknown_cells_on_path"]:
            warnings.append(f"The walk crosses {coverage['unknown_cells_on_path']} cells whose obstacles are "
                            "unknown (a water layer was not loaded).")
        if warnings:
            status = "incomplete_coverage"
    elif status == "incomplete_coverage":
        warnings.append("No walk exists on the data as loaded, but cells or network nodes without elevation "
                        "may hide one.")
    elif status == "infeasible":
        if edge:
            warnings.append("No walk exists within the grid, but both ends reach its edge: a walk outside it "
                            "cannot be ruled out: widen the area.")
        if edge or missing:
            status = "incomplete_coverage"
    return status, coverage, warnings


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


def drive(vehicle: VehicleNetwork, params: DriveParams, start, policy="primary", search: Search | None = None,
          target=None):
    """Driving from vertex `start` of `vehicle` under `policy` ("primary": every road; "conservative": none flagged
    UNCERTAIN), within params' caps (max_drive_min, max_drive_m; 0: none): the native forward search (Dijkstra on
    effort without caps, label-setting with a Pareto front per vertex with them). Returns a contract.Drive: per
    vertex the cheapest feasible arrival and, for a `target` vertex, its edges. search: time, expansion (labels
    settled) and memory limits; a stop is status "limit" with stats limit_phase "drive"."""
    if policy not in POLICIES:
        raise ValueError(f"policy must be one of {POLICIES}")
    search = search or Search()
    out = native().drive(vehicle.nodes, vehicle.edges, vehicle.length_m, vehicle.edge_class, vehicle.edge_surface,
                         vehicle.edge_flags, np.ascontiguousarray(params.speed_kmh), params.effort, int(start), policy,
                         params.max_drive_min, params.max_drive_m, search.time_limit_s, search.max_expansions,
                         int(search.memory_limit_mb * 2**20), -1 if target is None else int(target))
    stats = {"search_status": out["status"], "limit": out["limit"] or None, "limit_phase": out["limit_phase"] or None,
             "expanded": out["expanded"], "labels": out["labels"], "peak_bytes": out["peak_bytes"],
             "runtime_s": out["runtime_s"]}
    return Drive("optimal" if out["status"] == "optimal" else "limit", policy, int(start), out["cost"], out["minutes"],
                 out["metres"], None if target is None else int(target), [int(e) for e in out["path_edges"]], stats)
