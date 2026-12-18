"""Exact endpoints (completion plan A2): the requested origin and destination are walked to, not moved.

Each endpoint joins, by a checked straight walk (`approach`):
- its own cell (the walk to the cell's centre) and, unless the endpoint is that cell's state itself (on its
  centre, and on no line at another height), each of the 8 neighbouring cells (the walk to their centres: on ground steeper than the grade limits the own cell's centre
  can be out of reach of a point beside it; the user's decision, 2026-12-17);
- every mapped line within `endpoint_join_m` (per line its nearest point), never onto a bridge, a tunnel or an
  assumed bridge (a point where such an edge meets dry line counts as dry);
- the other endpoint when they lie that close (the user's decisions, 2026-12-17).
An endpoint on a line (within network.JOIN_M) stands on it: it leaves along the line, and also by the joins above
unless the line there is a bridge or tunnel.

A straight walk is split where it crosses cell boundaries and costed as off-network walking (Minetti, the
off-network surface factor, no cross slope), with heights from the DEM (bilinear between cell centres) except at a
point on a mapped line, which takes the line's height. It is refused when a piece lies in or along a cell that is a
barrier, left out of the grid or without elevation, outside the grid, passes a grid corner beside a barrier (as an
8-neighbour diagonal would), breaks a grade limit, or changes height without moving (`ZERO_RISE_M`). UNKNOWN cells
are crossed and counted. A destination's joins are judged in the direction walked, towards it.

The destination becomes the goal state of the search: its cell when it lies on the cell's centre and on no line
(lines it joins are then chained to the cell), else a node of the pedestrian network with a connector to its cell
and APPROACH edges to the lines it joins (a point inserted on each). Where such a point lies on a road a car may stop on, the road gets a vertex and a stop
there; the journey ends with the drive only when the destination itself is on such a stop. The origin's ways out
are seeds of the search (`Seed`: a state and the effort to reach it), so the walking graph does not change with the
origin (a kept search stays valid). The car starts where a straight walk from the origin reaches a road within
origin_snap_m: every road edge in order of distance, the first that can be walked to (none on a bridge or tunnel or
through a gate, and none from an origin standing on one).

`validation.replay_prefix`, `replay_access` and `replay_straight` check these walks again and share no code with
this module.
"""
import math
from dataclasses import dataclass, field

import numpy as np

from . import effort
from . import network as networks
from . import vehicle as vehicles
from .contract import (APPROACH, ASSUMED_BRIDGE, BARRIER, BRIDGE, INACTIVE, SURFACES, TUNNEL, UNKNOWN, Leg,
                       Network)
from .vehicle import stop_at
from .validation import _bilinear  # the DEM's surface, as network.build reads it

STRUCTURE = BRIDGE | TUNNEL | ASSUMED_BRIDGE  # edges no straight walk may join
CORNER_M = 1e-6  # a point this close to a grid line lies on it
ZERO_RISE_M = 1e-6  # a walk without horizontal length may change height this much (rounding), no more


@dataclass
class Straight:
    """A straight walk: its points (a vertex where it crosses a cell boundary) and their heights, the cell of each
    piece, the UNKNOWN cells it crosses, effort (minutes) and 3D length."""
    points: list
    heights: list
    cells: list
    unknown: list
    effort_min: float
    length_m: float


def _on_line(value, origin, cell_m):
    u = (value - origin) / cell_m
    return abs(u - round(u)) * cell_m <= CORNER_M


def _touching(grid, x, y):
    """The cells whose closed area holds the point: one, two on a cell side, four on a corner."""
    u, v = (x - grid.origin_x) / grid.cell_m, (grid.origin_y - y) / grid.cell_m
    cols = [round(u) - 1, round(u)] if _on_line(x, grid.origin_x, grid.cell_m) else [math.floor(u)]
    rows = [round(v) - 1, round(v)] if _on_line(y, grid.origin_y, grid.cell_m) else [math.floor(v)]
    return [(r, c) for r in rows for c in cols]


def _closed(grid, cell):
    """Why no walk stands on the cell (None: open)."""
    rows, cols = grid.shape
    if not (0 <= cell[0] < rows and 0 <= cell[1] < cols):
        return "outside the grid"
    if grid.movement[cell] == BARRIER:
        return "barrier"
    if grid.movement[cell] == INACTIVE:
        return "left out of the reduced grid"
    if math.isnan(float(grid.elevation[cell])):
        return "no elevation"
    return None


def _corner(grid, end, mid):
    """At a piece's end on a grid corner, the two cells beside the piece's own there (as at an 8-neighbour
    diagonal) must not be barriers; why one is, else None. A piece along a grid line passes no corner."""
    if not (_on_line(end[0], grid.origin_x, grid.cell_m) and _on_line(end[1], grid.origin_y, grid.cell_m)):
        return None
    if _on_line(mid[0], grid.origin_x, grid.cell_m) or _on_line(mid[1], grid.origin_y, grid.cell_m):
        return None
    row, col = grid.cell(*mid)
    for cell in ((row, col + (1 if end[0] > mid[0] else -1)), (row + (1 if end[1] < mid[1] else -1), col)):
        if 0 <= cell[0] < grid.shape[0] and 0 <= cell[1] < grid.shape[1] and grid.movement[cell] == BARRIER:
            return f"corner beside the barrier at cell {cell}"
    return None


def approach(grid, a, b, params, za=None, zb=None):
    """The straight walk a -> b ((x, y) in the grid's CRS) as a Straight, or why it is refused (a string).
    za, zb: the ends' heights (None: the DEM's, bilinear between cell centres)."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    points = [a, *networks._crossings(a, b, grid), b]
    heights = [float(_bilinear(grid, *p)[0]) for p in points]
    if za is not None:
        heights[0] = float(za)
    if zb is not None:
        heights[-1] = float(zb)
    cells, unknown, total, length = [], [], 0., 0.
    for k, (p, q) in enumerate(zip(points, points[1:])):
        mid = (p + q) / 2
        for cell in _touching(grid, *mid):
            if why := _closed(grid, cell):
                return f"{why} at cell {cell}"
        for end in (p, q):
            if why := _corner(grid, end, mid):
                return why
        horizontal = float(np.hypot(*(q - p)))
        rise = heights[k + 1] - heights[k]
        if math.isnan(rise):
            return "no elevation at a point of the walk"
        if not horizontal > 0:
            if abs(rise) > ZERO_RISE_M:
                return f"a height change of {rise:.2f} m without horizontal length near cell {grid.cell(*mid)}"
            continue
        if not effort.grade_feasible(rise / horizontal, params):
            return f"grade {rise / horizontal:.0%} beyond the limits near cell {grid.cell(*mid)}"
        total += effort.step_effort(horizontal, rise, 0., params.off_network_factor, params)
        length += math.hypot(horizontal, rise)
        for cell in _touching(grid, *mid):
            if grid.mask[cell] == UNKNOWN and cell not in unknown:
                unknown.append(cell)
        cells.append(grid.cell(*mid))
    return Straight([tuple(map(float, p)) for p in points], heights, cells, unknown, total, length)


# --- Lines near a point ---

@dataclass
class Foot:
    """A line's nearest point to an endpoint: on edge `edge` of the pedestrian network, `share` of the way from its
    first node, `distance_m` away; `structure` its BRIDGE, TUNNEL and ASSUMED_BRIDGE bits (0 where dry line
    meets the structure there)."""
    source_id: str | None
    edge: int
    point: np.ndarray
    share: float
    distance_m: float
    structure: int
    height: float


def _feet(net, point, within):
    """Per line (source id; an edge without one alone) its nearest point within `within` of `point`, nearest first;
    approach edges are not lines. Of equally near edges a dry one wins."""
    if net is None or not len(net.edges):
        return []
    a, b = net.edges[:, 0], net.edges[:, 1]
    t, gap = networks._foot(net.nodes[a], net.nodes[b], np.asarray(point, np.float64))
    gap = np.where(net.edge_flags & APPROACH == 0, gap, np.inf)
    best = {}
    for e in np.argsort(gap, kind="stable").tolist():
        if gap[e] > within:
            break
        source = int(net.edge_sources[e])
        key = source if source >= 0 else ("edge", e)
        structure = int(net.edge_flags[e]) & STRUCTURE
        known = best.get(key)
        if known is not None and not (known.structure and not structure and gap[e] <= known.distance_m + networks.JOIN_M / 100):
            continue
        share = float(t[e])
        z = float(net.node_z[a[e]] + share * (net.node_z[b[e]] - net.node_z[a[e]]))
        foot = net.nodes[a[e]] + share * (net.nodes[b[e]] - net.nodes[a[e]])
        best[key] = Foot(net.source_ids[source] if source >= 0 else None, e, foot, share, float(gap[e]), structure, z)
    return sorted(best.values(), key=lambda f: (f.distance_m, f.edge))


def point_height(grid, net, point):
    """An endpoint's height: the line's (linear along the nearest edge) on a mapped line (within JOIN_M), else
    the DEM's."""
    on = _feet(net, point, networks.JOIN_M)
    return on[0].height if on else float(_bilinear(grid, *point)[0])


def _kind(structure):
    return "a tunnel" if structure & TUNNEL else "an assumed bridge" if structure & ASSUMED_BRIDGE else "a bridge"


# --- Building ---

@dataclass
class Seed:
    """A way out of the origin: the search state it reaches (a cell (row, col) or a node index), the effort to
    reach it (minutes), `path` (the points after the origin before the state's: [] a straight walk to it, [foot] a
    straight walk to a line's point and along the line), the walk's legs and the cells it crosses."""
    state: object
    access: float
    path: list
    legs: list = field(default_factory=list)
    cells: list = field(default_factory=list)


@dataclass
class Prepared:
    """What engine.journey searches: the goal (a cell or a node of `network`), the networks with the destination's
    node, approach edges and stops and the car's start vertex `start` (None: no driving), the origin's seeds, the
    walk to the car (`access`, a Leg; `access_min`; the cells it crosses) and the `endpoints` record."""
    goal: object
    goal_xy: tuple
    network: Network | None
    vehicle: object
    seeds: list
    start: int | None
    access: Leg | None
    access_min: float
    access_cells: list
    endpoints: dict


def _extend(net, nodes=(), z=(), edges=(), connectors=()):
    """The network with nodes (and their heights), approach edges and connectors appended."""
    k = len(edges)
    return Network(np.vstack([net.nodes, np.array(nodes, np.float64).reshape(-1, 2)]),
                   np.vstack([net.edges, np.array(edges, np.int64).reshape(-1, 2)]), list(net.source_ids),
                   np.append(net.edge_sources, np.full(k, -1)), np.append(net.node_z, np.array(z, np.float64)),
                   np.append(net.edge_surface, np.zeros(k, np.int8)),
                   np.append(net.edge_flags, np.full(k, APPROACH, np.uint8)),
                   np.vstack([net.connectors, np.array(connectors, np.int64).reshape(-1, 3)]))


def _split(net, foot):
    """(network, node): the foot made a node: an end of its edge within JOIN_M, else the edge split there (the
    second half appended, as network.insert_point splits it; the height the line's)."""
    p, q = (int(v) for v in net.edges[foot.edge])
    for end in (p, q):
        if math.hypot(*(net.nodes[end] - foot.point)) <= networks.JOIN_M:
            return net, end
    node = len(net.nodes)
    edges = net.edges.copy()
    edges[foot.edge] = (p, node)
    e = foot.edge
    return Network(np.vstack([net.nodes, foot.point[None]]), np.vstack([edges, [(node, q)]]), list(net.source_ids),
                   np.append(net.edge_sources, net.edge_sources[e]), np.append(net.node_z, foot.height),
                   np.append(net.edge_surface, net.edge_surface[e]), np.append(net.edge_flags, net.edge_flags[e]),
                   net.connectors.copy()), node


def _neighbours(grid, cell):
    """The 8 cells around `cell` that a walk may stand on (north first, clockwise)."""
    out = []
    for dr, dc in ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)):
        nb = (cell[0] + dr, cell[1] + dc)
        if _closed(grid, nb) is None:
            out.append(nb)
    return out


def _standing(net, feet):
    """(on, structure): the line the point stands on (its first foot within network.JOIN_M, else None) and that
    line's bridge or tunnel bits there (0 where dry line meets it at the point)."""
    on = feet[0] if feet and feet[0].distance_m <= networks.JOIN_M else None
    if on is None or not on.structure:
        return on, 0
    ends = [int(v) for v in net.edges[on.edge]]
    if any(math.hypot(*(net.nodes[v] - on.point)) <= networks.JOIN_M and _dry(net, v) for v in ends):
        return on, 0
    return on, on.structure


def _on_structure(net, node):
    """Whether the node stands on a bridge or in a tunnel: such an edge meets it and no dry line does."""
    at = (net.edges == node).any(axis=1)
    return bool((at & (net.edge_flags & STRUCTURE != 0)).any()) and not _dry(net, node)


def _dry(net, node):
    """Whether a mapped line without a bridge or tunnel flag meets the node."""
    return bool(((net.edges == node).any(axis=1) & (net.edge_flags & (STRUCTURE | APPROACH) == 0)).any())


def _chain(net, walk, first, last):
    """The network with a straight walk's inner points as nodes and approach edges first -> ... -> last; an end
    that is a cell (a tuple) is joined to the walk's next node by a connector instead."""
    nodes = list(range(len(net.nodes), len(net.nodes) + len(walk.points) - 2))
    chain, connectors = [first, *nodes, last], []
    if isinstance(chain[0], tuple):
        connectors.append((chain[1], *chain[0]))
        chain = chain[1:]
    if isinstance(chain[-1], tuple):
        connectors.append((chain[-2], *chain[-1]))
        chain = chain[:-1]
    return _extend(net, walk.points[1:-1], walk.heights[1:-1], list(zip(chain, chain[1:])), connectors)


def _destination(grid, params, ped, vehicle, destination, join_m):
    """(goal, goal_xy, network, vehicle, joins, cell_joins, drive_only_stop): the destination as the goal (its cell
    when it lies on the cell's centre and on no line, else a node) with its connector, the walks from the
    neighbouring cells' centres, approach edges and stops."""
    cell = grid.cell(*destination)
    centre = grid.centre(*cell)
    feet = _feet(ped, destination, join_m)
    net = ped if ped is not None else Network.empty()
    joins, stop = [], None
    if feet and feet[0].distance_m <= networks.JOIN_M:  # on a line
        on, feet = feet[0], feet[1:]
        net, goal = _split(net, on)
        structure = 0 if _dry(net, goal) else on.structure
        joins.append({"line": on.source_id, "status": f"on {_kind(structure)}" if structure else "on the line",
                      "offset_m": on.distance_m})
        if structure:  # reached along it only
            joins += [{"line": f.source_id, "status": f"not joined: on {_kind(structure)}",
                       "offset_m": f.distance_m} for f in feet]
            return goal, tuple(map(float, net.nodes[goal])), net, vehicle, joins, [], None
        vehicle, _, stop = stop_at(vehicle, net.nodes[goal], goal, on.source_id)
        here, z = tuple(map(float, net.nodes[goal])), float(net.node_z[goal])
    elif math.dist(destination, centre) <= CORNER_M:
        goal, here, z = cell, centre, float(grid.elevation[cell])
    else:
        here, z = tuple(map(float, destination)), float(_bilinear(grid, *destination)[0])
        net, goal = _extend(net, [here], [z]), len(net.nodes)
    cell_joins = []
    if isinstance(goal, int):
        if math.dist(here, centre) > 0 and _closed(grid, cell) is None:
            net = _extend(net, connectors=[(goal, *cell)])
        for nb in _neighbours(grid, cell):  # walked towards the destination
            walk = approach(grid, grid.centre(*nb), here, params, float(grid.elevation[nb]), z)
            cell_joins.append({"cell": list(nb), "status": f"not joined: {walk}" if isinstance(walk, str) else "joined"})
            if not isinstance(walk, str):
                net = _chain(net, walk, nb, goal)
    for foot in feet:
        record = {"line": foot.source_id, "offset_m": foot.distance_m}
        joins.append(record)
        if foot.structure:
            record["status"] = f"not joined: {_kind(foot.structure)}"
            continue
        joined, q = _split(net, foot)
        if q != goal:  # a junction the destination stands on needs no walk
            walk = approach(grid, joined.nodes[q], here, params, joined.node_z[q], z)  # walked towards it
            if isinstance(walk, str):
                record["status"] = f"not joined: {walk}"
                continue
            joined = _chain(joined, walk, q, goal)
        net = joined
        record["status"] = "joined"
        vehicle, _, _ = stop_at(vehicle, net.nodes[q], q, foot.source_id)
    if ped is None and not len(net.nodes):
        net = None
    return goal, here, net, vehicle, joins, cell_joins, stop


def _along(net, foot, end, params):
    """Effort of walking a line from its point `foot` to its edge's end node `end` (the edge's surface factor, the
    line's heights, no cross slope); None when infeasible."""
    horizontal = float(np.hypot(*(net.nodes[end] - foot.point)))
    if horizontal <= networks.JOIN_M:
        return 0., 0.
    rise = float(net.node_z[end]) - foot.height
    if math.isnan(rise) or not effort.grade_feasible(rise / horizontal, params):
        return None
    factor = float(params.surface_factors[net.edge_surface[foot.edge]])
    return effort.step_effort(horizontal, rise, 0., factor, params), math.hypot(horizontal, rise)


def _terrain_leg(walk, start, end):
    return Leg("walk", [tuple(map(float, start)), tuple(map(float, end))], walk.effort_min, walk.length_m, "terrain")


def _origin(grid, params, net, origin, goal, goal_xy, join_m):
    """(seeds, joins, cell_joins): the origin's ways out (Seed)."""
    cell = grid.cell(*origin)
    feet = _feet(net, origin, join_m)
    on, structure = _standing(net, feet)  # on a bridge or in a tunnel: along it only
    z = on.height if on is not None else float(_bilinear(grid, *origin)[0])
    seeds, joins, cell_joins = [], [], []
    if not structure:
        itself = (math.dist(origin, grid.centre(*cell)) <= CORNER_M and _closed(grid, cell) is None
                  and (on is None or abs(z - float(grid.elevation[cell])) <= ZERO_RISE_M))
        if itself:  # the origin is its cell's state
            seeds.append(Seed(cell, 0., [], [], [cell]))
        for target in ([] if itself else [cell, *_neighbours(grid, cell)]):
            centre = grid.centre(*target)
            walk = approach(grid, origin, centre, params, z, float(grid.elevation[target]))
            if target != cell:
                cell_joins.append({"cell": list(target),
                                   "status": f"not joined: {walk}" if isinstance(walk, str) else "joined"})
            if not isinstance(walk, str):
                seeds.append(Seed(target, walk.effort_min, [], [_terrain_leg(walk, origin, centre)], walk.unknown))
        goal_on_structure = isinstance(goal, int) and _on_structure(net, goal)  # reached along it only
        if goal_xy is not None and math.dist(origin, goal_xy) <= join_m and not goal_on_structure:
            gz = float(net.node_z[goal]) if isinstance(goal, int) else float(grid.elevation[goal])
            walk = approach(grid, origin, goal_xy, params, z, gz)
            if not isinstance(walk, str):
                legs = [_terrain_leg(walk, origin, goal_xy)] if walk.length_m > 0 else []
                seeds.append(Seed(goal, walk.effort_min, [], legs, walk.unknown))
    for foot in feet:
        here = foot is on
        record = {"line": foot.source_id, "offset_m": foot.distance_m}
        joins.append(record)
        if structure and not here:
            record["status"] = f"not joined: on {_kind(structure)}"
            continue
        if foot.structure and not here:
            record["status"] = f"not joined: {_kind(foot.structure)}"
            continue
        legs, cells, cost = [], [], 0.
        if not here:
            walk = approach(grid, origin, foot.point, params, z, foot.height)
            if isinstance(walk, str):
                record["status"] = f"not joined: {walk}"
                continue
            legs, cells, cost = [_terrain_leg(walk, origin, foot.point)], walk.unknown, walk.effort_min
        record["status"] = (f"on {_kind(structure)}" if structure else "on the line") if here else "joined"
        e = foot.edge
        source = int(net.edge_sources[e])
        mid = grid.cell(*((net.nodes[net.edges[e, 0]] + net.nodes[net.edges[e, 1]]) / 2))
        for end in dict.fromkeys(int(v) for v in net.edges[e]):
            along = _along(net, foot, end, params)
            if along is None:
                continue
            extra = []
            if along[1] > 0:
                a, b = tuple(map(float, foot.point)), tuple(map(float, net.nodes[end]))
                assumed = [((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)] if net.edge_flags[e] & ASSUMED_BRIDGE else []
                extra = [Leg("walk", [a, b], along[0], along[1], "network",
                             sources=[net.source_ids[source]] if source >= 0 else [],
                             surfaces={SURFACES[net.edge_surface[e]]: along[1]}, assumed_bridges=assumed)]
            unknown = [] if net.edge_flags[e] & (BRIDGE | TUNNEL) or grid.mask[mid] != UNKNOWN else [mid]
            seeds.append(Seed(end, cost + along[0], [tuple(map(float, foot.point))], legs + extra, cells + unknown))
    return seeds, joins, cell_joins


def _car(grid, params, vehicle, net, origin, snap_m, road_id):
    """(vehicle, start, access walk, record): the car starts on the nearest road (edge by edge, nearest first)
    within snap_m that a straight walk from the origin reaches; none on a bridge or tunnel."""
    z = point_height(grid, net, origin)
    tried, feet = [], []
    on, structure = _standing(net, _feet(net, origin, networks.JOIN_M))
    if structure:  # no straight walk leaves a bridge or tunnel
        return vehicle, None, None, None, [{"road": None, "distance_m": 0.,
                                            "status": f"not used: the origin stands on {_kind(structure)}"}]
    for near in vehicles.roads_near(vehicle, origin, snap_m, road_id):
        if any(math.dist(near.foot, f) <= networks.JOIN_M for f in feet):
            continue  # a vertex two edges share: tried once
        feet.append(near.foot)
        record = {"road": near.source_id, "distance_m": near.distance_m}
        tried.append(record)
        flags = int(vehicle.edge_flags[near.edge]) & STRUCTURE
        if flags:
            record["status"] = f"not used: on {_kind(flags)}"
            continue
        out, start = vehicles.split(vehicle, near.edge, near.foot)  # a road vertex within JOIN_M stands for the foot
        car = out.nodes[start]
        walk = approach(grid, origin, car, params, z, point_height(grid, net, car))
        if isinstance(walk, str):
            record["status"] = f"not reachable: {walk}"
            continue
        record["status"] = "ok"
        return out, start, walk, near, tried
    return vehicle, None, None, None, tried


def prepare(grid, params, ped, vehicle, origin, destination, drive_settings, join_m, origin_road_id=None):
    """Prepared: the destination made the goal with its joins and stops, the origin's ways out and the car's start
    (see the module's docstring). Raises ValueError for an endpoint outside the grid."""
    rows, cols = grid.shape
    origin, destination = tuple(map(float, origin)), tuple(map(float, destination))
    cells = {}
    for name, point in (("origin", origin), ("destination", destination)):
        cell = grid.cell(*point)
        if not (0 <= cell[0] < rows and 0 <= cell[1] < cols):
            raise ValueError(f"the {name} {point} lies outside the grid")
        cells[name] = cell
    goal, goal_xy, net, vehicle, joins, cell_joins, stop = _destination(grid, params, ped, vehicle, destination,
                                                                        join_m)
    seeds, origin_joins, origin_cells = _origin(grid, params, net, origin, goal, goal_xy, join_m)
    record = {"origin": list(origin), "origin_cell": list(cells["origin"]), "destination": list(destination),
              "destination_cell": list(cells["destination"]), "destination_joins": joins,
              "destination_cell_joins": cell_joins, "origin_joins": origin_joins, "origin_cell_joins": origin_cells,
              "drive_only_stop": stop}
    start, access, access_min, access_cells = None, None, 0., []
    if not drive_settings.enabled:
        state = "disabled"
    elif vehicle is None or not len(vehicle.edges):
        state = "no_vehicle_network"
    else:
        vehicle, start, walk, near, tried = _car(grid, params, vehicle, net, origin, drive_settings.origin_snap_m,
                                                 origin_road_id)
        record["car_tried"] = tried
        if start is not None:
            state = "road"
            access = _terrain_leg(walk, origin, vehicle.nodes[start])
            access_min, access_cells = walk.effort_min, walk.unknown
            record |= {"car_start": list(map(float, vehicle.nodes[start])), "origin_offset_m": near.distance_m,
                       "origin_road": near.source_id}
        elif tried:
            state = "no_access"
            why = "; ".join(f"{t['road']} {t['distance_m']:.0f} m away: {t['status']}" if t["road"] else t["status"]
                            for t in tried[:3])
            why += f"; and {len(tried) - 3} more" if len(tried) > 3 else ""
            record["vehicle_note"] = (f"No road within {drive_settings.origin_snap_m:g} m of the origin can be "
                                      f"walked to ({why}): every journey walks from it.")
        else:
            state = "no_road"
            reason = f"No drivable road within {drive_settings.origin_snap_m:g} m of the origin"
            if origin_road_id is not None and origin_road_id not in vehicle.source_ids:
                reason = (f"The origin road {origin_road_id} is not in the vehicle network (not drivable, or outside "
                          "the road area)")
            elif origin_road_id is not None:
                reason = f"The origin road {origin_road_id} does not pass within {drive_settings.origin_snap_m:g} m of the origin"
            record["vehicle_note"] = f"{reason}: every journey walks from it."
    record["vehicle_access"] = state
    return Prepared(goal, goal_xy, net, vehicle, seeds, start, access, access_min, access_cells, record)
