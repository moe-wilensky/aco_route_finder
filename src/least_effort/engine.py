"""Calls into the optional native engine (`least_effort_native`)."""
import dataclasses
import hashlib
import importlib
import math
import time

import numpy as np

from . import endpoints as endpoints_module
from . import settings as settings_module
from . import effort as effort_model
from . import vehicle as vehicles
from .contract import (APPROACH, ASSUMED_BRIDGE, BRIDGE, DIRECTION_ASSUMED, PARKING_CONFIRMED, POLICIES, ROAD_SURFACES, SURFACES,
                       BARRIER, INACTIVE, SHORTER_DRIVE, TUNNEL, UNCERTAIN, UNKNOWN, Drive, DriveParams, EffortParams, Leg, Network, Result, TerrainGrid,
                       VehicleNetwork)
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


def _closed_steps(grid):
    """The grid's closed_steps for the native search (an empty array: none)."""
    return grid.closed_steps if grid.closed_steps is not None else np.zeros(0, np.uint16)


def walk(grid: TerrainGrid, params: EffortParams, source, goal, search: Search | None = None,
         network: Network | None = None, network_info: dict | None = None, fixed_area: bool = False, *, grid_info: dict | None = None,
         _guidance="elevation", time_settings=None):
    """Least-effort walk from cell `source` to cell `goal` ((row, col)) over the configured terrain grid and, when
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

    As in journey, stats.trace holds (native walking search seconds, effort minutes) at each strict
    improvement. stats.seeds_settled counts seed entries evaluated while this comparison was open.
    fixed_area: the grid is the area the walk may use (a drawn polygon or bounds), so a walk outside it is
    not wanted: `grid_edge` is not judged (None) and no walk leaving the grid is considered.
    grid_info: geodata.prepare_grid's info (None: every obstacle source is taken as loaded): with `rivers_unsized`
    no answer is final (`incomplete_coverage`), and cliffs that were not loaded give a warning.
    """
    search = search or Search()
    search.validate()
    net = network if network is not None else Network.empty()
    out = native().walk(grid.elevation, grid.movement, grid.cell_m, params.reference_pace_m_per_min,
                        params.max_uphill_grade, params.max_downhill_grade, params.off_network_factor,
                        params.cross_slopes, params.cross_slope_factors, tuple(map(int, source)),
                        tuple(map(int, goal)), search.time_limit_s, search.max_expansions,
                        int(search.memory_limit_mb * 2**20), grid.origin_x, grid.origin_y,
                        params.surface_factors if network is not None else np.zeros(0),  # none: terrain's bound
                        net.nodes, net.node_z, net.edges, net.edge_surface, net.edge_flags, net.connectors,
                        not fixed_area, search.strategy, _guidance, grid.directions, _closed_steps(grid))
    n, cols = grid.elevation.size, grid.shape[1]
    states = [(int(s) // cols, int(s) % cols) if s < n else int(s) - n for s in out["states"]]
    stats = {"reopened": out["reopened"], "searches": [out["search"]],
             "search_status": out["status"], "limit": out["limit"] or None, "limit_phase": out["limit_phase"] or None,
             "expanded": out["expanded"], "peak_bytes": out["peak_bytes"], "runtime_s": out["runtime_s"],
             "trace": out["trace"], "seeds_settled": out["seeds_settled"],
             "cells": [s for s in states if isinstance(s, tuple)], "states": states}
    legs = _legs(grid, net, states, out["dist"], out["cumulative_m"], out["edges"], params,
                 settings_module.Time() if time_settings is None else time_settings)
    status, coverage, warnings = _coverage(grid, network, network_info, out, _crossed(grid, net, states, out["edges"]),
                                           fixed_area, grid_info=grid_info)
    _report_water(legs, network_info, [grid.centre(*map(int, cell)) for cell in (source, goal)], out["status"],
                  coverage, warnings)
    return Result(status, grid.crs, legs=legs, stats=stats, coverage=coverage, warnings=warnings)


def _sources(data, info):
    """(sources, missing) of a network's info: "off" without the network, "given" without its info (taken as
    complete), else the status per source and the sources not loaded."""
    if data is None:
        return "off", []
    if info is None:
        return "given", []
    sources = {name: record.get("status") for name, record in info["sources"].items()}
    missing = [name for name, state in sources.items() if state not in KNOWN]
    if not info["complete"] and not missing:
        missing = list(sources)
    return sources, missing


def _crossed(grid, net, states, edges):
    """The cells a path passes, each once: its own, those a long step passes, and those its network edges lie in
    (not on mapped bridges and in tunnels). edges: the network edge of each movement."""
    cells = {}
    for i, state in enumerate(states):
        if isinstance(state, tuple):
            if grid.directions == 16 and i and isinstance(states[i-1], tuple):
                cells |= dict.fromkeys(grid.interior(states[i-1], state))
            cells[state] = None
        elif i and isinstance(states[i-1], int) and not net.edge_flags[edges[i-1]] & (BRIDGE | TUNNEL):
            cells[edge_cell(net, grid, int(edges[i-1]))] = None
    return list(cells)


BLOCKED_NEAR_M = 1000.  # blocked crossings this close to a walk (or, without one, to the line between its ends) are named
BLOCKED_NAMED = 3  # at most this many in the warning; coverage lists every one


def _report_water(legs, network_info, ends, outcome, coverage, warnings):
    """Adds what water means for a walk or journey to its coverage and warnings, without changing its status:
    assumed bridges, metres of driving whose crossings were not judged, and the mapped paths near it dropped at
    water without a known bridge (coverage["blocked_crossings"], nearest first; only with a network's info)."""
    water = (network_info or {}).get("water") or {}
    for kind, on in (("drive", "The drive"), ("walk", "The walk")):
        count = sum(len(leg.assumed_bridges) for leg in legs if leg.kind == kind)
        if count:
            warnings.append(f"{on} crosses water on {count} assumed bridge{'s' * (count > 1)}: a drivable road, but "
                            + ("no bridge is mapped there." if water.get("bridges_loaded", True) else
                               "OpenStreetMap's bridges were not loaded to confirm it."))
    unchecked = sum(leg.water_unchecked_m for leg in legs)
    if unchecked:
        warnings.append(f"Bridges on {unchecked / 1000:.1f} km of the drive were not checked (no water layers there).")
    blocked = water.get("blocked")
    if blocked is None or outcome == "limit":
        return
    lines = [leg.coordinates for leg in legs if leg.kind == "walk"] or [ends]
    points = np.array([record["point"] for record in blocked], float).reshape(-1, 2)
    gaps = np.min([vehicles._distances(points, line) for line in lines], axis=0) if len(points) else np.zeros(0)
    near = [blocked[i] | {"distance_m": float(gaps[i])} for i in np.argsort(gaps, kind="stable") if gaps[i] <= BLOCKED_NEAR_M]
    coverage["blocked_crossings"] = near
    if near:
        named = "; ".join(f"{r['line']} at {r['name'] or 'an unnamed ' + r['water']}"
                          + (f" (stream magnitude {r['magnitude']})" if r["magnitude"] is not None else "")
                          for r in near[:BLOCKED_NAMED])
        more = f" and {len(near) - BLOCKED_NAMED} more" if len(near) > BLOCKED_NAMED else ""
        warnings.append(f"Mapped paths nearby cross water without a known bridge and were not used there: {named}{more}.")


def _coverage(grid, network, network_info, out, cells, fixed_area=False, driving=None, grid_info=None):
    """(status, coverage, warnings) of a native walk's outcome (or a journey comparison's). grid_edge: for a
    proven walk the native flag (an edge cell or a boundary vertex close enough that a walk leaving the grid
    might be cheaper), for an infeasible search its edge_join (both ends reach the grid's edge); None otherwise
    and in a fixed area. driving (journeys only): {"sources", "missing", "road_edge", "outside"} of the
    comparison's driving ("off", [] and None when it does not drive): coverage gains vehicle_sources, road_edge
    and growth; `outside` (parking outside the grid and walking in might be cheaper: outside_stops) sets
    grid_edge in an auto area."""
    status = STATUS[out["status"]]
    sources, missing = _sources(network, network_info)
    walked = out["status"] == "optimal"  # the flags weigh a proven walk's cost; None otherwise
    edge = (None if fixed_area else bool(out["grid_edge"]) if walked
            else bool(out["edge_join"]) if out["status"] == "exhausted_infeasible" else None)
    if driving is not None and driving.get("outside") and not fixed_area and out["status"] != "limit":
        edge = True
    coverage = {"network": sources, "area": "fixed" if fixed_area else "auto",
                # A limit's best journey (B1) has cells too: their unknown ones are counted and warned about.
                "unknown_cells_on_path": sum(int(grid.mask[cell] == UNKNOWN) for cell in cells) if walked or cells else None,
                "elevation_gap": bool(out["elevation_gap"]) if walked else None, "grid_edge": edge}
    road_edge = None
    if driving is not None:
        road_edge = None if out["status"] == "limit" else driving["road_edge"]
        coverage |= {"vehicle_sources": driving["sources"], "road_edge": road_edge, "growth": None}
    warnings = []
    if missing and out["status"] != "limit":
        warnings.append(f"Network sources not loaded ({', '.join(missing)}): mapped roads, trails or bridges may be "
                        "missing.")
    if driving is not None and driving["missing"] and out["status"] != "limit":
        missing = missing + driving["missing"]
        warnings.append(f"Vehicle sources not loaded ({', '.join(driving['missing'])}): roads a car may use, gates "
                        "or one-way rules may be missing.")
    if road_edge:
        warnings.append("The drive comes close enough to the road area's edge that a cheaper journey driving "
                        "outside it cannot be ruled out: widen the road area.")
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
    elif coverage["unknown_cells_on_path"]:
        warnings.append(f"The walk crosses {coverage['unknown_cells_on_path']} cells whose obstacles are "
                        "unknown (a water layer was not loaded).")
    elif status == "incomplete_coverage":
        warnings.append("No walk exists on the data as loaded, but cells or network nodes without elevation "
                        "may hide one.")
    elif status == "infeasible":
        if edge:
            warnings.append("No walk exists within the grid, but both ends reach its edge: a walk outside it "
                            "cannot be ruled out: widen the area.")
        if edge or missing or road_edge:
            status = "incomplete_coverage"
    if (grid_info or {}).get("rivers_unsized") and out["status"] != "limit":
        status = "incomplete_coverage"
        warnings.append("Rivers of unknown size are closed because the streams were not loaded: a walk across one "
                        "cannot be ruled out.")
    if (grid_info or {}).get("cliffs", "available") not in KNOWN and out["status"] != "limit":
        warnings.append("Mapped cliffs were not loaded: the walk may cross one." if walked else
                        "Mapped cliffs were not loaded.")
    return status, coverage, warnings


def _long_heights(grid, a, b):
    """The heights inside a 2:1 move from cell a to cell b where the native search costs its four pieces (effort.cpp
    long_step: the bilinear surface along the line); () for any other step."""
    inner = grid.interior(a, b)
    if not inner:
        return ()
    dr, dc = b[0] - a[0], b[1] - a[1]
    z = lambda r, c: float(grid.elevation[r, c]) if 0 <= r < grid.shape[0] and 0 <= c < grid.shape[1] else math.nan
    za, zd = z(*a), z(*b)
    zb, zc = z(*inner[0]), z(*inner[1])
    s = z(a[0] + int(math.fmod(dr, 2)), a[1] + int(math.fmod(dc, 2)))
    t = z(a[0] + 2 * int(dr / 2), a[1] + 2 * int(dc / 2))
    s = s if math.isfinite(s) else za + zc - zb
    t = t if math.isfinite(t) else zd + zb - zc
    return ((3 * za + 3 * zb + s + zc) / 8, (zb + zc) / 2, (zb + t + 3 * zc + 3 * zd) / 8)


def _legs(grid, net, states, dist, cumulative, edges, params, time=None):
    """Legs of a path: runs of movements on the network (vertex to vertex) or on the terrain (the rest), each
    described (effort.describe: heights of the cells and nodes, the search's effort at each state)."""
    point = lambda s: grid.centre(*s) if isinstance(s, tuple) else tuple(map(float, net.nodes[s]))
    height = lambda s: float(grid.elevation[s]) if isinstance(s, tuple) else float(net.node_z[s])
    on = ["network" if isinstance(a, int) and isinstance(b, int) and not net.edge_flags[edges[k]] & APPROACH
          else "terrain" for k, (a, b) in enumerate(zip(states, states[1:]))]
    legs, first = [], 0
    for k in range(1, len(on) + 1):
        if k < len(on) and on[k] == on[first]:
            continue
        leg = Leg("walk", [point(s) for s in states[first:k + 1]], float(dist[first] - dist[k]),
                  float(cumulative[k] - cumulative[first]), on[first])
        if leg.on == "network":
            for j in range(first, k):
                e = int(edges[j])
                source = net.edge_sources[e]
                if source >= 0 and net.source_ids[source] not in leg.sources:
                    leg.sources.append(net.source_ids[source])
                name = SURFACES[net.edge_surface[e]]
                leg.surfaces[name] = leg.surfaces.get(name, 0.) + float(cumulative[j + 1] - cumulative[j])
            leg.assumed_bridges = _assumed_bridges(leg.coordinates, net.edge_flags[edges[first:k]])
        classes = [SURFACES[net.edge_surface[int(edges[j])]] if leg.on == "network" else None for j in range(first, k)]
        inner = [_long_heights(grid, a, b) if isinstance(a, tuple) and isinstance(b, tuple) else ()
                 for a, b in zip(states[first:k], states[first + 1:k + 1])]
        leg = dataclasses.replace(leg, **effort_model.describe(
            leg.coordinates, [height(s) for s in states[first:k + 1]], classes, params, time,
            [float(dist[first] - dist[j]) for j in range(first, k + 1)], inner))
        legs.append(leg)
        first = k
    return legs


def _described(leg, params, time=None):
    """A walk leg from the endpoints (straight walks off the network, one edge's stretch of a mapped line; no cross
    slope) described by effort.describe from its heights; others as they are."""
    if leg.kind != "walk" or leg.profile or not leg.elevations:
        return leg
    name = next(iter(leg.surfaces), None) if leg.on == "network" else None
    return dataclasses.replace(leg, **effort_model.describe(leg.coordinates, leg.elevations,
                                                            [name] * (len(leg.coordinates) - 1), params, time))


def _merge_profiles(a, b):
    if not (a and b):
        return []
    d, e = a[-1][0], a[-1][2]
    return a + [[x + d, z, y + e] for x, z, y in b[1:]]


def _joined(legs):
    """Walk legs merged where one `on` the same ground follows another (the origin's walk and the search's first
    leg), dropping walks of no length."""
    out = []
    for leg in legs:
        if leg.kind == "walk" and len(leg.coordinates) > 1 and leg.length_m == 0 and leg.effort_min == 0:
            continue
        last = out[-1] if out else None
        if last is not None and leg.kind == last.kind == "walk" and leg.on == last.on:
            merged = dataclasses.replace(last, coordinates=last.coordinates + leg.coordinates[1:],
                                         effort_min=last.effort_min + leg.effort_min, length_m=last.length_m + leg.length_m,
                                         sources=list(dict.fromkeys(last.sources + leg.sources)),
                                         surfaces={k: last.surfaces.get(k, 0.) + leg.surfaces.get(k, 0.)
                                                   for k in dict.fromkeys([*last.surfaces, *leg.surfaces])},
                                         assumed_bridges=last.assumed_bridges + leg.assumed_bridges,
                                         elevations=(last.elevations + leg.elevations[1:]
                                                     if last.elevations and leg.elevations else []),
                                         profile=_merge_profiles(last.profile, leg.profile),
                                         ascent_m=None if None in (last.ascent_m, leg.ascent_m)
                                         else last.ascent_m + leg.ascent_m,
                                         descent_m=None if None in (last.descent_m, leg.descent_m)
                                         else last.descent_m + leg.descent_m,
                                         components={k: last.components.get(k, 0.) + leg.components.get(k, 0.)
                                                     for k in dict.fromkeys([*last.components, *leg.components])},
                                         time_min=None if None in (last.time_min, leg.time_min)
                                         else last.time_min + leg.time_min)
            out[-1] = merged
            continue
        out.append(leg)
    return out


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
                 out["metres"], None if target is None else int(target), [int(e) for e in out["path_edges"]], stats,
                 out["label"], out["label_parent"], out["label_edge"])


# --- Journeys: driving, parking and walking ---

PARKING_EVIDENCE = ("documented", "roadside_confirmed_road", "roadside_uncertain_road")


def _parking_evidence(vehicle, vertex, klass):
    """What a stop's parking rests on (A3): documented parking (OpenStreetMap, vehicle.attach), else the roadside of
    a confirmed road (which counts as confirmed parking, the user's decision) or of an uncertain one."""
    if vertex in set(vehicle.parking.tolist()):
        return "documented"
    return "roadside_confirmed_road" if klass == PARKING_CONFIRMED else "roadside_uncertain_road"


# The journeys engine.journey compares (the first is the result, the others its `comparisons`): primary drives
# any road and parks at any stop; walk_only never drives; conservative uses no UNCERTAIN road and parks only
# where parking is confirmed.
COMPARISONS = ("primary", "walk_only", "conservative")
POLICY = {"primary": "primary", "walk_only": None, "conservative": "conservative"}
ROAD_BOUNDARY_M = 1e-6  # a vehicle vertex this close to the road area's boundary lies on it (a road leaves there)


def drive_effort_per_m(params: DriveParams):
    """The least driving effort (minutes) per metre of any road class and surface."""
    return float(np.min(params.effort[None, :] * 0.06 / params.speed_kmh))


def _runs(flags):
    """Runs of consecutive True edges as [first coordinate, last coordinate] of the drive's polyline."""
    runs, first = [], None
    for k, on in enumerate(list(flags) + [False]):
        if on and first is None:
            first = k
        elif not on and first is not None:
            runs.append([first, k])
            first = None
    return runs


def _assumed_bridges(points, flags):
    """A point per run of edges flagged ASSUMED_BRIDGE: the middle of its middle edge (edge i joins points i, i + 1)."""
    middles = [(i + j) // 2 for i, j in _runs([int(f) & ASSUMED_BRIDGE != 0 for f in flags])]
    return [((points[m][0] + points[m + 1][0]) / 2, (points[m][1] + points[m + 1][1]) / 2) for m in middles]


def _water_unchecked_m(grid, vehicle, edges):
    """Metres of a drive whose water crossings were not judged: edges outside the grid, or in its UNKNOWN cells."""
    rows, cols = grid.shape
    total = 0.
    for e in edges:
        r, c = grid.cell(*(vehicle.nodes[vehicle.edges[e]].mean(axis=0)))
        if not (0 <= r < rows and 0 <= c < cols) or grid.mask[r, c] == UNKNOWN:
            total += float(vehicle.length_m[e])
    return total


def _drive_leg(grid, vehicle, drive_, edges, vertex):
    """The drive leg to `vertex` along `edges` (from drive_.start)."""
    vertices = [drive_.start] + [int(vehicle.edges[e, 1]) for e in edges]
    roads, surfaces = [], {}
    for e in edges:
        source = int(vehicle.edge_sources[e])
        if source >= 0 and vehicle.source_ids[source] not in roads:
            roads.append(vehicle.source_ids[source])
        name = ROAD_SURFACES[vehicle.edge_surface[e]]
        surfaces[name] = surfaces.get(name, 0.) + float(vehicle.length_m[e])
    flags = [int(vehicle.edge_flags[e]) for e in edges]
    points = [tuple(map(float, vehicle.nodes[v])) for v in vertices]
    return Leg("drive", points, float(drive_.cost[vertex]),
               float(drive_.metres[vertex]), "road", surfaces=surfaces, time_min=float(drive_.minutes[vertex]),
               road_ids=roads, uncertain=_runs([f & UNCERTAIN != 0 for f in flags]),
               direction_assumed=_runs([f & DIRECTION_ASSUMED != 0 for f in flags]),
               assumed_bridges=_assumed_bridges(points, flags),
               water_unchecked_m=_water_unchecked_m(grid, vehicle, edges))


def road_edge(vehicle, drive_, params: DriveParams, walk_per_m, goal_xy, cost, access=0.):
    """Whether a journey driving out of the road area might be cheaper than `cost` (infinite: none found): a
    vertex on the area's boundary that the drive reaches (within its caps) at c_b with access (the walk to the
    car) + c_b + parking + its distance to the goal x the least effort per metre of driving or walking
    (walk_per_m) below it. False for a network not clipped to an area."""
    if vehicle.area is None or not len(vehicle.nodes):
        return False
    xmin, ymin, xmax, ymax = vehicle.area
    x, y = vehicle.nodes[:, 0], vehicle.nodes[:, 1]
    reached = (((x <= xmin + ROAD_BOUNDARY_M) | (x >= xmax - ROAD_BOUNDARY_M) | (y <= ymin + ROAD_BOUNDARY_M)
                | (y >= ymax - ROAD_BOUNDARY_M)) & np.isfinite(drive_.cost))
    per_m = min(drive_effort_per_m(params), walk_per_m)
    lower = access + drive_.cost + params.parking_min + np.hypot(x - goal_xy[0], y - goal_xy[1]) * per_m
    return bool((lower[reached] < cost).any())


def edge_states(grid, network):
    """(states, points, slack) of the grid's edge states: the cells of its outer rows and columns (centres;
    slack one cell at min_effort_per_m's rate, as the native grid_edge rule) and the network's nodes on its
    boundary (within ROAD_BOUNDARY_M; slack 0). Slack is in cells (× cell_m × the rate by the caller)."""
    rows, cols = grid.shape
    # Only build the perimeter. A full meshgrid is prohibitive on fine grids.
    width = 2 if grid.directions == 16 else 1
    sides = np.unique(np.r_[np.arange(min(width, cols)), np.arange(max(0, cols-width), cols)])
    c = np.concatenate([np.arange(cols) if i < width or i >= rows-width else sides for i in range(rows)])
    r = np.repeat(np.arange(rows), [cols if i < width or i >= rows-width else len(sides) for i in range(rows)])
    states = r * cols + c
    points = np.column_stack([grid.origin_x + (c + .5) * grid.cell_m, grid.origin_y - (r + .5) * grid.cell_m])
    slack = np.ones(len(states))
    if network is not None and len(network.nodes):
        west, north = grid.origin_x, grid.origin_y
        east, south = west + cols * grid.cell_m, north - rows * grid.cell_m
        x, y = network.nodes[:, 0], network.nodes[:, 1]
        on = ((x <= west + ROAD_BOUNDARY_M) | (x >= east - ROAD_BOUNDARY_M) | (y >= north - ROAD_BOUNDARY_M)
              | (y <= south + ROAD_BOUNDARY_M))
        nodes = np.flatnonzero(on)
        states = np.concatenate([states, rows * cols + nodes])
        points = np.vstack([points, network.nodes[nodes]])
        slack = np.concatenate([slack, np.zeros(len(nodes))])
    return states.astype(np.int64), points, slack


def _segment_gap(points, a, b):
    """Distances (len(a), len(points)) from each point to each segment a[i]-b[i]."""
    d = b - a
    length2 = np.maximum((d * d).sum(axis=1), 1e-300)[:, None]
    t = np.clip(((points[None, :, 0] - a[:, None, 0]) * d[:, None, 0]
                 + (points[None, :, 1] - a[:, None, 1]) * d[:, None, 1]) / length2, 0., 1.)
    return np.hypot(a[:, None, 0] + t * d[:, None, 0] - points[None, :, 0],
                    a[:, None, 1] + t * d[:, None, 1] - points[None, :, 1])


def outside_stops(grid, vehicle, drive_, params: DriveParams, policy, walk_per_m, points, dist, slack, cost,
                  record=None, access=0.):
    """Whether parking outside the walk grid and walking in might beat `cost` (infinite: no journey found):
    stops exist only inside the grid, but a car may stop on any road outside it (not highway or arterial,
    bridge, tunnel or a gate's; conservative: no UNCERTAIN road) that the drive reaches. A walk from a point x
    of such an edge u -> v enters the grid last at an edge state e (points, with `dist` its effort to the goal
    within the grid and `slack` its allowance in cells) and costs at least walk_per_m × |x - e| (heights
    outside are unknown) before it; driving to x costs at least the drive's effort at u. So: flagged when
    D(u) + parking + walk_per_m × (the edge's distance to e − slack × cell_m) + dist[e] < cost for an edge
    outside the grid's box and an edge state with dist[e] <= cost (D including `access`, the walk to the car).
    record (a dict): gets the check's size
    (`edge_states` kept, `candidate_edges` after pruning, `pairs` = their product, an upper bound on the work)."""
    from .contract import BRIDGE, GATE_UNKNOWN, ROAD_CLASSES, TUNNEL
    record = {} if record is None else record
    keep = np.isfinite(dist) & (dist <= cost)
    record.update(edge_states=int(keep.sum()), candidate_edges=0, pairs=0)
    if not keep.any() or not len(vehicle.edges):
        return False
    points, dist, slack = points[keep], dist[keep], slack[keep] * grid.cell_m
    rows, cols = grid.shape
    west, north = grid.origin_x, grid.origin_y
    east, south = west + cols * grid.cell_m, north - rows * grid.cell_m
    a, b = vehicle.nodes[vehicle.edges[:, 0]], vehicle.nodes[vehicle.edges[:, 1]]
    mid = (a + b) / 2
    bad = GATE_UNKNOWN | BRIDGE | TUNNEL | (UNCERTAIN if policy == "conservative" else 0)
    no_stop = [ROAD_CLASSES.index(name) for name in vehicles.NO_STOP_CLASSES]
    tail = access + drive_.cost[vehicle.edges[:, 0]]
    candidate = (np.isfinite(tail) & (vehicle.edge_flags & bad == 0) & ~np.isin(vehicle.edge_class, no_stop)
                 & ((mid[:, 0] < west) | (mid[:, 0] > east) | (mid[:, 1] > north) | (mid[:, 1] < south)))
    # Prune by the distance to the grid's box and the cheapest edge state.
    box_gap = np.hypot(np.maximum(0, np.maximum(west - np.maximum(a[:, 0], b[:, 0]), np.minimum(a[:, 0], b[:, 0]) - east)),
                       np.maximum(0, np.maximum(south - np.maximum(a[:, 1], b[:, 1]), np.minimum(a[:, 1], b[:, 1]) - north)))
    least = float(np.min(dist - walk_per_m * slack))
    candidate &= tail + params.parking_min + walk_per_m * box_gap + least < cost
    edges = np.flatnonzero(candidate)
    record.update(candidate_edges=len(edges), pairs=len(edges) * len(points))
    for chunk in range(0, len(edges), max(1, 2_000_000 // len(points))):
        e = edges[chunk:chunk + max(1, 2_000_000 // len(points))]
        gap = _segment_gap(points, a[e], b[e])
        lower = tail[e][:, None] + params.parking_min + walk_per_m * (gap - slack[None, :]) + dist[None, :]
        if (lower < cost).any():
            return True
    return False


_UNSEEDED = {"status": "exhausted_infeasible", "trace": [], "reopened": 0, "search": "none", "stops_expanded": 0,
             "seeds_settled": 0, "limit": "", "limit_phase": "", "cost": math.inf, "coverage_cost": math.inf,
             "seed": -1,
             "elevation_gap": False, "grid_edge": False, "edge_join": False, "states": np.zeros(0, np.int64),
             "dist": np.zeros(0), "cumulative_m": np.zeros(0), "edges": np.zeros(0, np.int64), "length_m": 0.}
_NO_SEARCH = {"status": "exhausted_infeasible", "limit": "", "limit_phase": "", "expanded": 0, "peak_bytes": 0,
              "runtime_s": 0., "gap_records": 0, "edge_records": 0, "records_s": 0., "cells_expanded": 0,
              "vertices_expanded": 0, "cells_reopened": 0, "vertices_reopened": 0, **{k: 0. for k in (
                  "search_s", "proof_s", "total_s", "seeds_s", "index_s", "coverage_s", "heuristic_s",
                  "reconstruction_s")}}


PARKING_RANKS = 5  # stops listed by rank_parking
# accessibility_field's cell states
SETTLED, UNSETTLED, UNREACHABLE = 0, 1, 2


def rank_parking(plan, stop_dist, frontier, drained, vehicle, drive_, access_min, dparams, limit=PARKING_RANKS):
    """A driving journey's cheapest stops (B3): every stop seeded (`plan`: the comparison's seeds (state, access,
    stop row, seed)) at its total effort = walk to the car + drive + parking + the walking search's effort from
    the stop to the goal (`stop_dist`, its dist by state). A stop whose dist is no more than `frontier` (the last
    value J1 settled) holds its final effort; any other is at least frontier away, or, when the heap ran empty
    (`drained`) with dist infinite, cannot reach the goal. Listed: the `limit` cheapest settled stops (one per
    parking point), best first; `partial` when an unsettled stop might still rank (access + frontier below the
    last listed total, or fewer than `limit` listed), and always after a drive limit (stops the drive did not
    reach are not seeded; no bound then). None of this for the A* strategies (frontier None)."""
    if frontier is None:
        return {"status": "unavailable", "reason": "ranked parking needs the reverse_dijkstra strategy",
                "options": []}
    best, open_bound = {}, math.inf
    for state, access, row, _ in plan:
        if row is None:
            continue
        dist = stop_dist.get(state, math.inf)
        v, node, klass = (int(x) for x in vehicle.stops[row])
        if dist <= frontier:
            total = access + dist
            if v not in best or total < best[v][0]:
                best[v] = (total, row, node, klass, dist)
        elif not (drained and math.isinf(dist)):
            open_bound = min(open_bound, access + frontier)
    ranked = sorted(best.items(), key=lambda item: (item[1][0], item[0]))[:limit]
    stopped = drive_.status == "limit"
    last = ranked[-1][1][0] if len(ranked) == limit else math.inf
    options = [{"rank": i + 1, "point": list(map(float, vehicle.nodes[v])), "vertex": v, "node": node, "stop": row,
                "parking": "confirmed" if klass == PARKING_CONFIRMED else "uncertain",
                "evidence": _parking_evidence(vehicle, v, klass), "effort_min": total,
                "access_min": access_min, "driving_min": float(drive_.minutes[v]),
                "driving_km": float(drive_.metres[v]) / 1000, "driving_effort_min": float(drive_.cost[v]),
                "parking_min": dparams.parking_min, "walking_min": dist}
               for i, (v, (total, row, node, klass, dist)) in enumerate(ranked)]
    return ({"status": "partial" if stopped or open_bound < last else "complete", "options": options,
             "frontier_min": frontier,
             "unsettled_bound_min": None if stopped or math.isinf(open_bound) else open_bound}
            | ({"reason": "the drive stopped early: stops it did not reach are not ranked"} if stopped else {}))


def accessibility_field(grid, dist, frontier, drained):
    """The effort (minutes) to the destination on foot from each cell (B3), from the walking search's dist:
    `effort_min` (float32, NaN where not settled) and `state` (uint8: SETTLED (dist <= frontier, final),
    UNSETTLED (not reached by the time the search stopped: at least `frontier_min`), UNREACHABLE (a cell no walk
    stands on: barrier, inactive or without elevation; once the heap ran empty, every cell not reached))."""
    if frontier is None or dist is None:
        return {"status": "unavailable", "reason": "the accessibility field needs the reverse_dijkstra strategy"}
    if len(dist) < grid.elevation.size:  # the search stopped before it labelled anything (graph or memory limit)
        dist, frontier = np.full(grid.elevation.size, np.inf), -math.inf
    cells = np.asarray(dist[:grid.elevation.size]).reshape(grid.shape)
    settled = cells <= frontier
    state = np.full(grid.shape, UNSETTLED, np.uint8)
    state[settled] = SETTLED
    closed = np.isnan(grid.elevation) | (grid.movement == BARRIER) | (grid.movement == INACTIVE)
    state[closed & ~settled] = UNREACHABLE
    if drained:
        state[np.isinf(cells)] = UNREACHABLE
    effort = np.where(settled, cells, np.nan).astype(np.float32)
    return {"status": "ok", "effort_min": effort, "state": state,
            "frontier_min": float(frontier) if math.isfinite(frontier) else None,
            "drained": bool(drained), "counts": {name: int((state == code).sum()) for name, code in
                                                 (("settled", SETTLED), ("unsettled", UNSETTLED),
                                                  ("unreachable", UNREACHABLE))}}


def _drive_pairs(journey_):
    """The driven road edges of a journey as (from, to) coordinate pairs, with their lengths."""
    return {(a, b): math.hypot(b[0] - a[0], b[1] - a[1]) for leg in journey_.legs if leg.kind == "drive"
            for a, b in zip(map(tuple, leg.coordinates), map(tuple, leg.coordinates[1:]))}


def shorter_drive_alternative(primary, weight, run, drive_settings):
    """The shorter-drive alternative (B3): the journey again (`run(settings)`, on the primary's KeptSearch) with
    `weight` effort minutes added per driving minute on every surface; its journey is reported at its true
    effort (the added term taken off its drive legs; the weighted search's lower bound, trace and parking ranking
    are dropped: they bound the weighted effort, so `lower_bound_min` is None and a limit's warning gives no bound). `minutes_saved` = the primary's driving minutes less the alternative's (all of them when it
    walks: `walks`), `reduces_driving` when positive, `extra_effort_min` the effort it costs, `shared_km` the
    driven length both drive (the same road edges), `same_parking`."""
    out = {"weight": weight, "status": "not_applicable", "journey": None}
    drove = any(leg.kind == "drive" for leg in primary.legs)
    if primary.status not in ("optimal", "incomplete_coverage"):
        return out | {"reason": "the primary journey was not proven"}
    if not drove or "drive_edges" not in primary.stats:
        return out | {"reason": "the primary journey does not drive"}
    weighted = dataclasses.replace(drive_settings, shorter_drive_weight=0., **{
        f"{s}_effort": getattr(drive_settings, f"{s}_effort") + weight for s in ROAD_SURFACES})
    alt = run(weighted)
    for leg in alt.legs:
        if leg.kind == "drive":
            leg.effort_min -= weight * leg.time_min
    alt.comparisons, alt.parking_options = {}, {}
    alt.stats |= {"lower_bound_min": None, "trace": None, "weighted_by": weight}
    if alt.status == "limit":  # the weighted search's warning bounds the weighted effort: say it without a number
        alt.warnings = [w for w in alt.warnings if not w.startswith("The search stopped")] + [
            f"The shorter-drive search stopped ({alt.stats.get('limit') or 'limit'}) before proving its answer: it is "
            "the best found."]
    if alt.totals.get("effort"):
        alt.totals["effort"]["driving"] = sum(leg.effort_min for leg in alt.legs if leg.kind == "drive")
    out |= {"status": alt.status, "journey": alt}
    if not alt.legs:
        return out | {"reason": "the alternative was not found", "reduces_driving": False}
    walks = not any(leg.kind == "drive" for leg in alt.legs)
    ours, theirs = _drive_pairs(primary), _drive_pairs(alt)
    shared_km = sum(length for pair, length in theirs.items() if pair in ours) / 1000
    drive_km = alt.totals["driving_km"] or 0.
    saved = primary.totals["driving_min"] - (alt.totals["driving_min"] or 0.)
    return out | {"minutes_saved": saved, "reduces_driving": saved > 1e-9, "walks": walks,
                  "extra_effort_min": alt.effort_min - primary.effort_min, "shared_km": shared_km,
                  "shared_share": shared_km / drive_km if drive_km > 0 else None,
                  "same_parking": (alt.parking or {}).get("vertex") == (primary.parking or {}).get("vertex")}


def journey(grid: TerrainGrid, params: EffortParams, network: Network | None, vehicle: VehicleNetwork | None, origin,
            destination, search: Search | None = None, drive_settings=None, network_info: dict | None = None,
            vehicle_info: dict | None = None, fixed_area: bool = False, origin_road_id: str | None = None,
            *, grid_info: dict | None = None, join_m: float | None = None, exclusions=None, _guidance="elevation",
            kept=None, progress=None, cancelled=None, progress_interval_s: float = 0.25, time_settings=None,
            shorter_drive: bool = False, accessibility: bool = False):
    """The least-effort journey from `origin` to `destination` ((x, y) in the grid's CRS, both inside the grid):
    drive, park, walk; with the comparisons walk_only and conservative (COMPARISONS) as full journeys.

    1. Endpoints (endpoints.prepare, completion plan A2): the requested points are walked to, not moved. The
       destination is the goal (its cell when on the cell's centre and joining no line, else a node with a
       connector to its cell and approach edges to every mapped line within join_m (default [network]
       endpoint_join_m), never onto a bridge or tunnel; a stop where such a point lies on a road a car may stop on).
       The origin's ways out (its cell, the lines within join_m, the destination that close) are seeds whose access
       is the straight walk. Driving is enabled when drive_settings.enabled and a straight walk from the origin
       reaches a road within origin_snap_m (each road edge, nearest first; `origin_road_id` picks the line: when it
       is not in `vehicle` or not within reach, no journey drives and each carries a warning saying so); that walk
       is charged to every drive and exported as the first leg. exclusions (exclusions.Exclusions in the grid's CRS,
       A3): the cells whose centre they hold are barriers; an endpoint inside one walks straight out to its outline
       first (an origin that cannot is refused: ValueError), and only its own walks may cross those cells
       (endpoints["origin_exit"], ["destination_exit"]). The networks must have been built with the same exclusions
       (lines cut at their outlines).
    2. One native drive per policy (caps from drive_settings) gives each stop's access: the walk to the car, its
       drive's effort and parking_min. A drive that hits a limit leaves its comparison at "limit".
    3. J1 shares a reverse search. J2 searches forward and J3 backward per comparison unless a prior
       winner proves it. Both check coverage in one bounded reverse search. Eligible starts are the
       origin's ways out and the policy stops (conservative: confirmed parking only) when driving.
    4. Results: the primary journey's Result with `comparisons` {"walk_only", "conservative"}; each has legs
       (the walk to the car and the drive, or the walk from the origin, then the walk legs), `parking`, `totals`,
       `endpoints` and its own status and coverage (network and vehicle sources, elevation_gap, grid_edge,
       road_edge); in an auto area grid_edge also holds when parking on a road outside the grid and walking in
       might be cheaper (outside_stops). stats["origin_path"]: the seed's path (endpoints.Seed; None after a drive),
       stats["origin_exit"] where it first walked out of an exclusion (None: it did not).

    For repeated queries pass the same native().KeptSearch() as kept. J1 and J3
    retain their reverse search for this walking problem. J2 always starts fresh.
    Origins and drive preferences may change. Use a new object for a different
    destination, walking graph, coverage, strategy or effort model.

    Each comparison's trace includes access and parking in effort. Its clock starts with the native
    walking search, after driving. An improvement in the trace does not imply a proven result.

    Live routes (completion plan B1, J1 only): progress(update) is called at most every progress_interval_s while
    the walking search runs, whenever a journey's best so far improves or is proven: update = {"elapsed_s" (since
    this call began), "lower_bounds" {journey: no journey of it costs less (None when its drive stopped early)},
    "journeys" {journey: Result}}; each Result holds the candidate's legs, parking, totals and endpoints, stats
    `lower_bound_min`, and status "optimal" when proven on the data as loaded (its coverage is judged only at the
    end; coverage and warnings are empty) or "limit". cancelled() is asked at the same rate; True stops the search
    (limit "cancelled"). A limit (time, expansions, memory, cancelled) keeps each unproven journey's best
    candidate: status "limit", its legs and stats `lower_bound_min`, and a warning; a journey whose drive stopped
    early (limit_phase "drive") keeps the walking search's best over the stops it reached, without a lower bound.
    search: limits shared by the drives and the walking search (time_limit_s is one deadline over all of them).
    network_info, vehicle_info: the networks' info (their sources' status; None: taken as complete).
    fixed_area, grid_info: as walk's.

    Extra answers from the same search (completion plan B3, J1): each driving journey's `parking_options`
    (rank_parking: its cheapest stops by total effort, from the walking search's effort to the goal at each stop;
    `partial` when a stop the search did not settle might still rank); with shorter_drive and
    drive_settings.shorter_drive_weight > 0, `alternatives["shorter_drive"]` on the primary (shorter_drive_alternative:
    the journey again with that much effort added per driving minute, on the same KeptSearch); with accessibility,
    the primary's `accessibility` (the effort to the destination on foot from every cell the search settled, the
    rest unsettled or unreachable). The A* strategies give neither ranking nor field ("unavailable")."""
    search = search or Search()
    search.validate()
    drive_settings = drive_settings or settings_module.Drive()
    join_m = settings_module.Network().endpoint_join_m if join_m is None else float(join_m)
    dparams = DriveParams.from_drive(drive_settings)
    walk_time = settings_module.Time() if time_settings is None else time_settings
    started = time.monotonic()

    def remaining():
        left = search.time_limit_s - (time.monotonic() - started)
        return dataclasses.replace(search, time_limit_s=max(left, 1e-9))

    rows, cols = grid.shape
    n = grid.elevation.size
    origin, destination = tuple(map(float, origin)), tuple(map(float, destination))

    # 1. Endpoints.
    grid_in, network_in, vehicle_in = grid, network, vehicle
    given_network = network is not None
    barred = None
    if exclusions:
        grid, barred = exclusions.apply(grid)
    prepared = endpoints_module.prepare(grid, params, network, vehicle, origin, destination, drive_settings, join_m,
                                        origin_road_id, exclusions, barred)
    way_out = prepared.endpoints.get("origin_exit")
    if way_out is not None and way_out["status"] != "ok":  # A3: nothing leaves the origin
        raise ValueError(f"the origin lies inside an excluded area and cannot walk straight out to its edge "
                         f"({way_out['status'].removeprefix('refused: ')})")
    network, vehicle, start = prepared.network, prepared.vehicle, prepared.start
    goal_state = prepared.goal[0] * cols + prepared.goal[1] if isinstance(prepared.goal, tuple) else n + prepared.goal
    goal_xy = prepared.goal_xy
    endpoints = prepared.endpoints
    road_refused = None  # the origin road named but not usable: every journey walks, with a warning
    if origin_road_id is not None and endpoints["vehicle_access"] in ("no_road", "no_access"):
        road_refused = endpoints["vehicle_note"]

    # 2. Drives.
    drive_start = time.monotonic()
    drives = {}
    if start is not None:
        for policy in POLICIES:
            drives[policy] = drive(vehicle, dparams, start, policy, remaining())

    # 3. Seeds and the one walking search.
    seed_start = time.monotonic()
    state_of = lambda s: s[0] * cols + s[1] if isinstance(s, tuple) else n + s
    plans = {}
    for name in COMPARISONS:
        seeds = [(state_of(seed.state), seed.access, None, seed) for seed in prepared.seeds]
        d = drives.get(POLICY[name])
        if d is not None and network is not None:
            for row, (v, node, parking) in enumerate(vehicle.stops.tolist()):
                if POLICY[name] == "conservative" and parking != PARKING_CONFIRMED:
                    continue
                if math.isfinite(d.cost[v]):
                    seeds.append((n + node, prepared.access_min + float(d.cost[v]) + dparams.parking_min, row, None))
        plans[name] = seeds
    net = network if network is not None else Network.empty()
    probes, probe_points, probe_slack = edge_states(grid, network)
    if fixed_area or not drives:  # outside_stops needs the edge states' dist only for driving in an auto area
        probes, probe_points, probe_slack = probes[:0], probe_points[:0], probe_slack[:0]
    edge_probes = len(probes)
    reverse = search.strategy == "reverse_dijkstra"
    stop_states = sorted({state for name in COMPARISONS for state, _, row, _ in plans[name] if row is not None})
    if reverse and stop_states:  # ranked parking reads the effort to the goal at every stop (B3)
        probes = np.concatenate([probes, np.array(stop_states, np.int64)])
    weight = drive_settings.shorter_drive_weight if shorter_drive and drives else 0.
    if weight > 0 and kept is None:  # the alternative's search starts from this one's (B3)
        kept = native().KeptSearch()
    # A comparison without a seed (every way out of the origin refused) is answered here: nothing reaches the goal.
    active = [k for k, name in enumerate(COMPARISONS) if plans[name]]

    def assemble(name, c):
        """(legs, parking, stats, cells walked before the search's path) of a comparison's path, proven or a
        candidate: c holds the winning `seed` and the path's states, dist, cumulative_m and edges."""
        d = drives.get(POLICY[name])
        states = [(int(s) // cols, int(s) % cols) if s < n else int(s) - n for s in c["states"]]
        stats = {"cells": [s for s in states if isinstance(s, tuple)], "states": states}
        legs, parking = [], None
        _, access_, row, seed = plans[name][c["seed"]]
        stats |= {"seed": c["seed"], "stop": row, "origin_path": seed.path if seed is not None else None,
                  "origin_exit": (seed.exit if seed is not None
                                  else (endpoints.get("origin_exit") or {}).get("exit"))}
        if row is not None:
            v, node, klass = (int(x) for x in vehicle.stops[row])
            path = d.path_to(v)
            if prepared.access is not None and prepared.access.length_m > 0:
                legs.append(_described(prepared.access, params, walk_time))
            legs.append(_drive_leg(grid, vehicle, d, path, v))
            stats["drive_edges"] = path
            parking = {"point": list(map(float, vehicle.nodes[v])), "penalty_min": dparams.parking_min,
                       "parking": "confirmed" if klass == PARKING_CONFIRMED else "uncertain",
                       "evidence": _parking_evidence(vehicle, v, klass), "stop": row, "vertex": v, "node": node}
            extra_cells = prepared.access_cells
        else:
            legs += [_described(leg, params, walk_time) for leg in seed.legs]
            extra_cells = seed.cells
        walk_legs = _legs(grid, net, states, c["dist"], c["cumulative_m"], c["edges"], params, walk_time)
        if (row is None and legs and walk_legs and legs[-1].on == walk_legs[0].on == "network"
                and net.edge_flags[c["edges"][0]] & ASSUMED_BRIDGE):  # one run of assumed bridge: one point
            legs[-1] = dataclasses.replace(legs[-1], assumed_bridges=[])
        return _joined(legs + walk_legs), parking, stats, extra_cells

    def totals_of(legs, parking):
        drove = [leg for leg in legs if leg.kind == "drive"]
        walks = [leg for leg in legs if leg.kind == "walk"]
        by_surface = {}
        for leg in walks:
            for name, metres in (leg.surfaces.items() if leg.on == "network" else [("terrain", leg.length_m)]):
                by_surface[name] = by_surface.get(name, 0.) + metres
        times = [leg.time_min for leg in walks]
        timed = walk_time.enabled and None not in times
        return {"driving_min": sum(leg.time_min for leg in drove), "driving_km": sum(leg.length_m for leg in drove) / 1000,
                "effort": {"driving": sum(leg.effort_min for leg in drove),
                           "parking": parking["penalty_min"] if parking else 0.,
                           "walking": sum(leg.effort_min for leg in walks)},
                "walk_m": sum(leg.length_m for leg in walks), "walk_m_by_surface": by_surface,
                "ascent_m": sum(leg.ascent_m or 0. for leg in walks), "descent_m": sum(leg.descent_m or 0. for leg in walks),
                "components": {k: sum(leg.components.get(k, 0.) for leg in walks)
                               for k in ("level", "grade", "surface", "cross_slope")},
                # Walking time apart from effort ([time]); "unavailable" when the model is off.
                "walk_time": "tobler" if timed else "unavailable",
                "walk_time_min": sum(times) if timed else None}

    def drive_stopped(name):
        d = drives.get(POLICY[name])
        return d is not None and d.status == "limit"

    def report(update):
        """The native search's progress: candidates to Results for `progress`; False cancels."""
        if progress is not None and update["candidates"]:
            journeys = {}
            for one in update["candidates"]:
                name = COMPARISONS[active[one["comparison"]]]
                legs, parking, stats, _ = assemble(name, one)
                stopped = drive_stopped(name)
                stats |= {"journey": name, "lower_bound_min": None if stopped else float(one["lower_bound"])}
                journeys[name] = Result("optimal" if one["proven"] and not stopped else "limit", grid.crs, legs,
                                        stats, {}, [], parking, totals_of(legs, parking), dict(endpoints))
            progress({"elapsed_s": time.monotonic() - started,
                      "lower_bounds": {COMPARISONS[active[k]]: None if drive_stopped(COMPARISONS[active[k]])
                                       else float(bound) for k, bound in enumerate(update["lower_bounds"])},
                      "journeys": journeys})
        return not (cancelled is not None and cancelled())
    seed_rows = [(state, access_, i) for i, k in enumerate(active) for state, access_, _, _ in plans[COMPARISONS[k]]]
    context = ""
    if kept is not None:
        # Metadata outside the native views, including the unsnapped endpoint. The vehicle network only seeds the
        # walking search, and a network info's cache hits and timings change between runs (C1: the app's worker
        # keeps a search across jobs): neither is part of it.
        stable = {k: v for k, v in (network_info or {}).items() if k != "cache_hit" and not k.endswith("_s")}
        context = repr((grid.crs, destination, join_m, network is None, stable if network_info is not None else None,
                        net.source_ids, hashlib.sha256(net.edge_sources).hexdigest(),
                        exclusions.rings if exclusions else None))
    module = native()
    states = np.array([r[0] for r in seed_rows], np.int64)
    costs = np.array([r[1] for r in seed_rows], np.float64)
    groups = np.array([r[2] for r in seed_rows], np.int32)
    walk_start = time.monotonic()
    out = _NO_SEARCH | {"probe_dist": np.full(len(probes), np.inf)} if not active else module.journey(
                           grid.elevation, grid.movement, grid.cell_m, params.reference_pace_m_per_min,
                           params.max_uphill_grade, params.max_downhill_grade, params.off_network_factor,
                           params.cross_slopes, params.cross_slope_factors, int(goal_state),
                           states, costs, groups, len(active), remaining().time_limit_s,
                           search.max_expansions, int(search.memory_limit_mb * 2**20), grid.origin_x, grid.origin_y,
                           # Without a network every edge is an endpoint's approach, walked off the network:
                           # its factors keep the coverage bound at the off-network rate.
                           params.surface_factors if given_network
                           else np.full(len(params.surface_factors), params.off_network_factor),
                           net.nodes, net.node_z, net.edges, net.edge_surface, net.edge_flags, net.connectors,
                           not fixed_area, probes, search.strategy, _guidance, kept, context, grid.directions,
                           progress=report if progress is not None or cancelled is not None else None,
                           progress_interval_s=progress_interval_s, return_dist=accessibility,
                           closed_steps=_closed_steps(grid))
    out.setdefault("frontier", None)
    out.setdefault("drained", False)
    stop_dist = dict(zip(stop_states, out["probe_dist"][edge_probes:].tolist())) if reverse else {}
    out["probe_dist"] = out["probe_dist"][:edge_probes]
    found = iter(out.get("comparisons", []))
    out["comparisons"] = [next(found) if k in active else dict(_UNSEEDED) for k in range(len(COMPARISONS))]

    # 4. Results.
    result_start = time.monotonic()
    coverage_s = 0.
    vehicle_sources, vehicle_missing = _sources(vehicle, vehicle_info)
    from .effort import min_effort_per_m
    walk_per_m = min_effort_per_m(params, given_network)
    results = {}
    primary_coverage_s = None
    for k, name in enumerate(COMPARISONS):
        c = dict(out["comparisons"][k])
        d = drives.get(POLICY[name])
        stats = {"reopened": c["reopened"], "searches": [x["search"] for x in out["comparisons"]],
                 "journey": name, "search_status": c["status"], "limit": c["limit"] or None,
                 "limit_phase": c["limit_phase"] or None, "expanded": out["expanded"], "peak_bytes": out["peak_bytes"],
                 "trace": c["trace"], "seeds_settled": c["seeds_settled"],
                 "stops_seeded": sum(row is not None for _, _, row, _ in plans[name]),
                 "stops_expanded": c["stops_expanded"],
                 "runtime_s": out["runtime_s"], "drive": d.stats if d is not None else None}
        if d is not None and d.status == "limit":  # stops the drive did not settle may be cheaper: not proven
            c["status"] = "limit"
            stats |= {"search_status": "limit", "limit": d.stats["limit"], "limit_phase": "drive"}
        # A proven path, or at a limit the best candidate (J1).
        walked = c["seed"] >= 0 and len(c["states"]) > 0
        # No journey costs less: its optimum when proven; at a limit the search's bound (None after a drive limit).
        stats["lower_bound_min"] = (float(c["cost"]) if walked and c["status"] == "optimal" else
                                    float(c["lower_bound"]) if c["status"] == "limit" and not drive_stopped(name)
                                    and "lower_bound" in c else None)
        stats |= {"cells": [], "states": []}
        legs, parking, extra_cells = [], None, []
        if walked:
            legs, parking, more, extra_cells = assemble(name, c)
            stats |= more
        coverage_start = time.monotonic()
        driving = {"sources": "off", "missing": [], "road_edge": None}
        # The coverage checks' size and time: the native search's records (judged per comparison of several
        # seeds against each seed: records x seeds) and outside_stops (candidate edges x edge states).
        check = {"seeds": len(plans[name]), "gap_records": out["gap_records"], "edge_records": out["edge_records"],
                 "records_s": out["records_s"], "outside_stops": None}
        if d is not None:
            outside = {}
            at = time.monotonic()
            found = not fixed_area and outside_stops(grid, vehicle, d, dparams, POLICY[name], walk_per_m, probe_points,
                                                     out["probe_dist"], probe_slack, c["coverage_cost"], outside,
                                                     prepared.access_min)
            check["outside_stops"] = outside | {"s": time.monotonic() - at} if not fixed_area else None
            driving = {"sources": vehicle_sources, "missing": vehicle_missing,
                       "road_edge": road_edge(vehicle, d, dparams, walk_per_m, goal_xy, c["coverage_cost"],
                                              prepared.access_min), "outside": found}
        stats["coverage_check"] = check
        crossed = list(dict.fromkeys(extra_cells + _crossed(grid, net, stats["states"], c["edges"]))) if walked else []
        status, coverage, warnings = _coverage(grid, network, network_info, c, crossed, fixed_area, driving, grid_info)
        if walked and c["status"] == "limit":
            bound = stats["lower_bound_min"]
            warnings.append(f"The search stopped ({stats['limit']}) before proving this journey: it is the best found"
                            + (f"; no journey costs less than {bound:.1f} min." if bound is not None else
                               "; the drive stopped early, so cheaper parking cannot be ruled out."))
        _report_water(legs, network_info, [origin, goal_xy], c["status"], coverage, warnings)
        coverage_s += time.monotonic() - coverage_start
        if k == 0:
            primary_coverage_s = time.monotonic() - started
        if road_refused:
            warnings.append(endpoints["vehicle_note"])
        for end in ("origin", "destination"):
            if (way_out := endpoints.get(f"{end}_exit")) is not None and way_out["distance_m"] > 0:
                warnings.append(f"The {end} lies inside an excluded area: it walks straight out to the area's edge "
                                f"{way_out['distance_m']:.0f} m away." if way_out["status"] == "ok" else
                                f"The {end} lies inside an excluded area and cannot walk straight out to its edge "
                                f"({way_out['status'].removeprefix('refused: ')}).")
        totals = {"driving_min": None, "driving_km": None, "effort": None, "walk_m": None, "walk_m_by_surface": None,
                  "ascent_m": None, "descent_m": None, "components": None,
                  "walk_time": "tobler" if walk_time.enabled else "unavailable", "walk_time_min": None}
        if walked:
            totals = totals_of(legs, parking)
        results[name] = Result(status, grid.crs, legs, stats, coverage, warnings, parking, totals, dict(endpoints))
        if d is not None:
            results[name].parking_options = rank_parking(
                plans[name], stop_dist, out["frontier"], out["drained"], vehicle, d, prepared.access_min, dparams)
    primary = results["primary"]
    primary.comparisons = {name: results[name] for name in COMPARISONS[1:]}
    primary.stats["timing"] = {"primary_coverage_s": primary_coverage_s,
                               "drive_s": seed_start - drive_start, "seeds_s": walk_start - seed_start,
                               "walk_start_s": walk_start - started, "python_coverage_s": coverage_s,
                               "reconstruction_s": time.monotonic() - result_start - coverage_s}
    primary.stats["native"] = {k: out[k] for k in (
        "cells_expanded", "vertices_expanded", "cells_reopened", "vertices_reopened", "index_s",
        "search_s", "heuristic_s", "coverage_s", "reconstruction_s", "seeds_s", "proof_s", "total_s")}
    if accessibility:
        primary.accessibility = accessibility_field(grid, out.get("dist"), out["frontier"], out["drained"])
    if weight > 0 and not (cancelled is not None and cancelled()):
        primary.alternatives[SHORTER_DRIVE] = shorter_drive_alternative(
            primary, weight, lambda settings: journey(
                grid_in, params, network_in, vehicle_in, origin, destination, remaining(), settings, network_info,
                vehicle_info, fixed_area, origin_road_id, grid_info=grid_info, join_m=join_m, exclusions=exclusions,
                _guidance=_guidance, kept=kept, cancelled=cancelled, time_settings=time_settings), drive_settings)
    return primary
