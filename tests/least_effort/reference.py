"""J0: the reference walk search, a plain forward Dijkstra with `heapq` over cells and network nodes.

Every movement is costed by `least_effort.validation.replay_walk` of its two states (built on
`least_effort.effort`), so J0 shares nothing with the native engine. Candidate movements come from the 8
neighbours of a cell, the network's edges and its connector list. `coverage_gap` is J0's verdict on a walk
without a path: whether missing elevation might hide one; `edge_join` whether a walk leaving the grid might join
its ends; `coverage` a walk's elevation_gap and grid_edge flags (`seeded_coverage` a journey comparison's).
`drive` is J0's drive and `journey` J0's joint search over driving and walking states; `road_edge` its verdict on
a drive leaving the road area.
"""
import heapq
import math
from collections import defaultdict

from least_effort import effort, validation
from least_effort.contract import BARRIER, INACTIVE

CLOSED = (BARRIER, INACTIVE)  # cells no path stands on; only a BARRIER closes a diagonal beside it


def _moves(network):
    """Candidate movements of the network: node -> adjacent nodes, node -> connector cells, cell -> nodes."""
    by_node, by_cell = defaultdict(set), defaultdict(set)
    if network is not None:
        for a, b in network.edges.tolist():
            by_node[a].add(b)
            by_node[b].add(a)
        for v, row, col in network.connectors.tolist():
            by_node[v].add((row, col))
            by_cell[(row, col)].add(v)
    return by_node, by_cell


def _successors(grid, state, by_node, by_cell):
    if isinstance(state, int):
        return sorted(by_node[state], key=str)
    out = [(state[0] + dr, state[1] + dc) for dr, dc in sorted(validation.neighbours(grid))]
    return [s for s in out if validation._inside(grid, s)] + sorted(by_cell[state])


def _cost(grid, network, a, b, params, approach_grid=None):
    return validation.replay_walk(grid, network, [a, b], params, approach_grid).effort_min


def walk(grid, params, source, goal, network=None):
    """(cost, states) of a least-effort path from cell source to cell goal, each state a cell (row, col) or a
    node index; (inf, []) when none exists."""
    source, goal = tuple(source), tuple(goal)
    if not validation.replay(grid, [source], params).feasible:
        return math.inf, []
    by_node, by_cell = _moves(network)
    key = lambda s: (1, s) if isinstance(s, int) else (0, *s)  # orders mixed states on equal costs
    dist, parent, heap = {source: 0.}, {}, [(0., key(source), source)]
    done = set()
    while heap:
        cost, _, state = heapq.heappop(heap)
        if state in done:
            continue
        done.add(state)
        if state == goal:
            path = [state]
            while path[-1] != source:
                path.append(parent[path[-1]])
            return cost, path[::-1]
        for nxt in _successors(grid, state, by_node, by_cell):
            if nxt in done:
                continue
            step = _cost(grid, network, state, nxt, params)
            if cost + step < dist.get(nxt, math.inf):
                dist[nxt], parent[nxt] = cost + step, state
                heapq.heappush(heap, (cost + step, key(nxt), nxt))
    return math.inf, []


def _needs_elevation(grid, a, b):
    """The step a -> b is closed only by missing elevation: no barrier end or diagonal barrier corner, and
    an end inside the grid without elevation."""
    if not (validation._inside(grid, a) and validation._inside(grid, b)) or any(grid.movement[c] in CLOSED for c in (a, b)):
        return False
    if grid.step_closed(a, b):  # closed by the fine terrain, not by missing data
        return False
    if grid.directions == 16 and grid.interior(a, b):
        cells = (a, b, *grid.interior(a, b))
        return all(grid.movement[c] not in CLOSED for c in cells) and any(validation._height(grid, c) is None for c in cells)
    if a[0] != b[0] and a[1] != b[1] and BARRIER in (grid.movement[a[0], b[1]], grid.movement[b[0], a[1]]):
        return False
    return validation._height(grid, a) is None or validation._height(grid, b) is None


def _void_move(grid, network, a, b):
    """The candidate movement a -> b (cells, or nodes along an edge or a listed connector) is closed only by
    missing elevation: a cell step as _needs_elevation; otherwise no barrier cell, and a node without a
    height or a cell without elevation."""
    cells = [s for s in (a, b) if isinstance(s, tuple)]
    if len(cells) == 2:
        return _needs_elevation(grid, a, b)
    if any(grid.movement[cell] in CLOSED for cell in cells):
        return False
    return (any(math.isnan(network.node_z[s]) for s in (a, b) if isinstance(s, int))
            or any(validation._height(grid, cell) is None for cell in cells))


def _reach(grid, source, state, network, bound):
    """L(s, x): the horizontal distance from the source cell's centre to a cell's centre (in cells x the
    cell size) or a node's point, times the bound."""
    if isinstance(state, tuple):
        return grid.cell_m * math.hypot(state[0] - source[0], state[1] - source[1]) * bound
    x, y = grid.centre(*source)
    return math.hypot(network.nodes[state][0] - x, network.nodes[state][1] - y) * bound


BOUNDARY_M = 1e-6  # a node this close to the grid's outer boundary lies on it (a line leaves the grid there)


def _edge(grid, network, state):
    """A cell in the grid's outer rows or columns, or a node on its outer boundary."""
    rows, cols = grid.shape
    if isinstance(state, tuple):
        return min(*state, rows - 1 - state[0], cols - 1 - state[1]) < (2 if grid.directions == 16 else 1)
    x, y = (float(v) for v in network.nodes[state])
    left, top = grid.origin_x, grid.origin_y
    right, bottom = left + cols * grid.cell_m, top - rows * grid.cell_m
    return min(x - left, right - x, top - y, y - bottom) <= BOUNDARY_M


def _open(grid, network, state):
    """A state a walk may stand on: a standable cell, or a node with a height."""
    if isinstance(state, int):
        return not math.isnan(network.node_z[state])
    return validation.replay(grid, [state], None).feasible


def reverse(grid, params, goal, network=None, approach_grid=None):
    """Least effort to the goal (a cell, or a node index) from every state that can reach it (a full Dijkstra
    over reversed movements; movements are symmetric as candidates, each costed in its own direction)."""
    goal = goal if isinstance(goal, int) else tuple(goal)
    if not _open(grid, network, goal):
        return {}
    by_node, by_cell = _moves(network)
    key = lambda s: (1, s) if isinstance(s, int) else (0, *s)
    dist, heap, done = {goal: 0.}, [(0., key(goal), goal)], set()
    while heap:
        cost, _, state = heapq.heappop(heap)
        if state in done:
            continue
        done.add(state)
        for prev in _successors(grid, state, by_node, by_cell):
            if prev in done:
                continue
            step = _cost(grid, network, prev, state, params, approach_grid)
            if cost + step < dist.get(prev, math.inf):
                dist[prev] = cost + step
                heapq.heappush(heap, (cost + step, key(prev), prev))
    return dist


def _spot(grid, network, state):
    """(x, y, z, cell or None) of a state: a cell's centre and elevation, a node's point and height (NaN: none)."""
    if isinstance(state, tuple):
        z = validation._height(grid, state)
        return (*grid.centre(*state), math.nan if z is None else z, state)
    x, y = (float(v) for v in network.nodes[state])
    return x, y, float(network.node_z[state]), None


def _bound(grid, network, bound, a, b):
    """L(a, b) between two spots: cell_m x the offset between cells, else the distance between points."""
    if a[3] is not None and b[3] is not None:
        d = grid.cell_m * math.hypot(b[3][0] - a[3][0], b[3][1] - a[3][1])
    else:
        d = math.hypot(b[0] - a[0], b[1] - a[1])
    return bound(d, b[2] - a[2])


class _Flat:
    """The Phase 2 bound: horizontal distance x min_effort_per_m, whatever the heights."""

    def __init__(self, params, network):
        self.flat = effort.min_effort_per_m(params, network)

    def __call__(self, d, dz):
        return d * self.flat


def coverage(grid, params, source, goal, network=None, flat=False):
    """J0's coverage flags of a walk: seeded_coverage with the source alone (access 0)."""
    return seeded_coverage(grid, params, [(tuple(source), 0.)], goal, network, flat)


def seeded_coverage(grid, params, seeds, goal, network=None, flat=False, approach_grid=None):
    """J0's coverage flags of a journey comparison, from the definitions: None without a journey; False when it
    costs 0 (nothing beats it); else with cost = the least access + dist over the seeds [(state, access)],
    L(p, x) = effort.Bound (flat: horizontal distance x min_effort_per_m, as Phase 2) with the network's
    classes only with a network, and L_k(x) = the least access_p + L(p, x), over the states v with dist[v] <=
    cost: elevation_gap: v has a candidate movement from w closed only by missing elevation with
    dist[v] + L_k(w) < cost; grid_edge: v is a cell on the grid's edge with dist[v] + (L_k(v) - cell_m x
    min_effort_per_m) < cost, or a node on its boundary with dist[v] + L_k(v) < cost."""
    seeds = [((s if isinstance(s, int) else tuple(s)), a) for s, a in seeds]
    dist = reverse(grid, params, goal, network, approach_grid)
    reached = [a + dist[s] for s, a in seeds if s in dist]
    if not reached:
        return {"elevation_gap": None, "grid_edge": None}
    cost = min(reached)
    if not cost > 0:
        return {"elevation_gap": False, "grid_edge": False}
    bound = (_Flat if flat else effort.Bound)(params, network is not None)
    spots = [(_spot(grid, network, s), a) for s, a in seeds]
    least = lambda x: min(a + _bound(grid, network, bound, p, _spot(grid, network, x)) for p, a in spots)
    by_node, by_cell = _moves(network)
    rows, cols = grid.shape
    slack = grid.cell_m * bound.flat
    gap = edge = False
    for v, d in dist.items():
        if d > cost:
            continue
        for w in _successors(grid, v, by_node, by_cell):
            if not gap and _void_move(grid, network, w, v) and d + least(w) < cost:
                gap = True
        if not edge and isinstance(v, tuple) and _edge(grid, network, v):
            edge = d + (least(v) - slack) < cost
        elif not edge and isinstance(v, int) and _edge(grid, network, v):
            edge = d + least(v) < cost
    return {"elevation_gap": bool(gap), "grid_edge": bool(edge)}


def coverage_gap(grid, params, source, goal, network=None):
    """For a walk without a path: True when the source would reach the goal if what lacks elevation were
    passable (movements closed only by missing elevation taken as open: the data may hide a path), False
    when barriers, grade or the edge rule it out."""
    return tuple(goal) in _flood(grid, params, source, network)


def edge_join(grid, params, source, goal, network=None):
    """For a walk without a path: True when the states that can reach the goal and those the source reaches
    over open movements and those closed only by missing elevation (coverage_gap's) both hold an edge state (a
    cell in the outer rows or columns, a node on the boundary): a walk leaving the grid might join them."""
    region, flood = reverse(grid, params, goal, network), _flood(grid, params, source, network)
    return any(_edge(grid, network, s) for s in region) and any(_edge(grid, network, s) for s in flood)


def _flood(grid, params, source, network, sources=None, approach_grid=None):
    """The states the source (or each of `sources`) reaches over open movements and those closed only by missing
    elevation."""
    starts = [s if isinstance(s, int) else tuple(s) for s in (sources if sources is not None else [source])]
    starts = [s for s in starts if isinstance(s, int) or grid.movement[s] not in CLOSED]
    by_node, by_cell = _moves(network)
    seen, todo = set(starts), list(starts)
    while todo:
        state = todo.pop()
        for other in _successors(grid, state, by_node, by_cell):
            if other in seen:
                continue
            if (math.isfinite(_cost(grid, network, state, other, params, approach_grid))
                    or _void_move(grid, network, state, other)):
                seen.add(other)
                todo.append(other)
    return seen


def drive(vehicle, params, start, policy="primary"):
    """J0's drive: a forward `heapq` Dijkstra over driving states (vertex and, for each capped resource, the exact
    minutes or metres used, so no state dominates another), each edge costed by `validation.replay_drive` of
    that edge alone and the resources summed in path order; a state keeps the least (cost, minutes, metres).
    Returns {vertex: (cost, minutes, metres, edges)} of the first state settled at each vertex reachable within
    the caps (heap order cost, minutes, metres)."""
    from collections import defaultdict
    out_edges = defaultdict(list)
    for e, (a, _) in enumerate(vehicle.edges.tolist()):
        out_edges[a].append(e)
    step = {}
    for e in range(len(vehicle.edges)):
        r = validation.replay_drive(vehicle, [e], type(params)(params.speed_kmh, params.effort, params.parking_min),
                                    policy)
        if r.feasible:
            step[e] = (r.effort_min, r.minutes, r.metres)

    def key(v, minutes, metres):
        return (v,) + ((minutes,) if params.max_drive_min else ()) + ((metres,) if params.max_drive_m else ())

    start = int(start)
    first = key(start, 0., 0.)
    best, parent, heap, done, arrival = {first: (0., 0., 0.)}, {first: None}, [(0., 0., 0., start, first)], set(), {}
    while heap:
        cost, minutes, metres, v, state = heapq.heappop(heap)
        if state in done:
            continue
        done.add(state)
        if v not in arrival:
            edges, s = [], state
            while parent[s] is not None:
                s, e = parent[s]
                edges.append(e)
            arrival[v] = (cost, minutes, metres, edges[::-1])
        for e in out_edges[v]:
            if e not in step:
                continue
            c, m, d = step[e]
            m, d = minutes + m, metres + d
            if (params.max_drive_min and m > params.max_drive_min) or (params.max_drive_m and d > params.max_drive_m):
                continue
            w = int(vehicle.edges[e, 1])
            nxt = key(w, m, d)
            if nxt in done or (cost + c, m, d) >= best.get(nxt, (math.inf,)):
                continue
            best[nxt], parent[nxt] = (cost + c, m, d), (state, e)
            heapq.heappush(heap, (cost + c, m, d, w, nxt))
    return arrival


def seeded_gap(grid, params, seeds, goal, network=None, approach_grid=None):
    """coverage_gap for a comparison's seeds [(state, access)]: whether one of them would reach the goal if what
    lacks elevation were passable."""
    goal = goal if isinstance(goal, int) else tuple(goal)
    return goal in _flood(grid, params, None, network, [s for s, _ in seeds], approach_grid)


def seeded_edge_join(grid, params, seeds, goal, network=None, approach_grid=None):
    """edge_join for a comparison's seeds: the goal's region and the seeds' flood both hold an edge state."""
    region = reverse(grid, params, goal, network, approach_grid)
    flood = _flood(grid, params, None, network, [s for s, _ in seeds], approach_grid)
    return any(_edge(grid, network, s) for s in region) and any(_edge(grid, network, s) for s in flood)


def journey(grid, params, network, vehicle, drive_params, policy, origin, moves, start, goal, access=None, *,
            exit=None, open_grid=None, approach_grid=None):
    """J0's journey: a forward `heapq` Dijkstra from the origin point's ways out (`moves`: (state, path) pairs, each
    costed by validation.replay_prefix; the infeasible ones dropped) and, when `policy` is given (None: walk only)
    and `start` is a vertex, the car's start (driving, at `access`: the walk to it) over walking states (cells and
    nodes, movements costed by validation.replay_walk as `walk` does) and driving states (vertex plus the exact
    minutes and metres used for each capped resource, so none dominates another; edges costed by
    validation.replay_drive of the edge alone, resources summed in path order). A driving state at a stop's
    vertex moves to its node for drive_params.parking_min when the stop is eligible (conservative: confirmed
    parking only); a walk never drives. Returns (cost, record): record {"drive": edges, "stop": row or None,
    "walk": states, "path": the origin's path or None} of the first state settled at the goal (a cell or a node
    index); (inf, None) when none is. Exclusions (A3): `grid` bars their cells; an origin inside one walks
    straight to `exit` on `open_grid` (the grid without them) and its moves are costed there from `exit`;
    approach_grid: where the destination's approach edges are judged (replay_walk's)."""
    import itertools
    from least_effort.contract import PARKING_CONFIRMED
    goal = goal if isinstance(goal, int) else tuple(goal)
    by_node, by_cell = _moves(network)
    step, out_edges, stops = {}, defaultdict(list), defaultdict(list)
    if policy is not None and start is not None:
        free = type(drive_params)(drive_params.speed_kmh, drive_params.effort, drive_params.parking_min)
        for e, (a, _) in enumerate(vehicle.edges.tolist()):
            out_edges[a].append(e)
            r = validation.replay_drive(vehicle, [e], free, policy)
            if r.feasible:
                step[e] = (r.effort_min, r.minutes, r.metres)
        for row, (v, node, parking) in enumerate(vehicle.stops.tolist()):
            if policy != "conservative" or parking == PARKING_CONFIRMED:
                stops[v].append((row, node))

    def key(v, minutes, metres):
        return ("d", v) + ((minutes,) if drive_params.max_drive_min else ()) + ((metres,) if drive_params.max_drive_m else ())

    counter = itertools.count()
    best, parent, heap, done = {}, {}, [], set()

    def push(state, cost, extra, came_from):
        if state in done or cost >= best.get(state, (math.inf,))[0]:
            return
        best[state], parent[state] = (cost,) + extra, came_from
        heapq.heappush(heap, (cost, next(counter), state))

    out_walk = 0.
    if exit is not None and tuple(exit) != tuple(origin):
        leaving = validation.replay_straight(open_grid, network, origin, exit, params)
        out_walk = leaving.effort_min if leaving.feasible else math.inf
    for state, path in moves:
        state = state if isinstance(state, int) else tuple(state)
        way = validation.replay_prefix(grid if exit is None else open_grid, network,
                                       origin if exit is None else exit, path, state, params)
        if way.feasible and math.isfinite(out_walk):
            push(("w", state), out_walk + way.effort_min, (), (None, ("origin", list(path))))
    if policy is not None and start is not None and access is not None:
        push(key(int(start), 0., 0.), access, (0., 0.), None)
    while heap:
        cost, _, state = heapq.heappop(heap)
        if state in done:
            continue
        done.add(state)
        if state == ("w", goal):
            walk, drive_edges, stop, path, s = [], [], None, None, state
            while s is not None:
                came = parent[s]
                if s[0] == "w":
                    walk.append(s[1])
                if came is not None and came[1] is not None:
                    if came[1][0] == "edge":
                        drive_edges.append(came[1][1])
                    elif came[1][0] == "origin":
                        path = came[1][1]
                    else:
                        stop = came[1][1]
                s = came[0] if came is not None else None
            return cost, {"drive": drive_edges[::-1] if stop is not None else None, "stop": stop, "walk": walk[::-1],
                          "path": path}
        if state[0] == "w":
            here = state[1]
            for nxt in _successors(grid, here, by_node, by_cell):
                push(("w", nxt), cost + _cost(grid, network, here, nxt, params, approach_grid), (), (state, None))
            continue
        v = state[1]
        _, minutes, metres = best[state]
        for row, node in stops[v]:
            push(("w", node), cost + drive_params.parking_min, (), (state, ("stop", row)))
        for e in out_edges[v]:
            if e not in step:
                continue
            c, m, d = step[e]
            m, d = minutes + m, metres + d
            if (drive_params.max_drive_min and m > drive_params.max_drive_min) or (
                    drive_params.max_drive_m and d > drive_params.max_drive_m):
                continue
            push(key(int(vehicle.edges[e, 1]), m, d), cost + c, (m, d), (state, ("edge", e)))
    return math.inf, None


def road_edge(vehicle, drive_params, params, policy, start, goal_xy, cost, network=True, access=0.):
    """J0's road_edge: from J0's drive (`drive`), whether a vertex on the road area's boundary (within BOUNDARY_M)
    reached at c_b, not ruled out by the distance cap (its straight distance from the start below it), has
    access (the walk to the car) + c_b + parking + distance to the goal x the least of driving's and walking's
    effort per metre below `cost`."""
    import numpy as np
    if vehicle.area is None:
        return False
    xmin, ymin, xmax, ymax = vehicle.area
    per_m = min(float(np.min(drive_params.effort[None, :] * 0.06 / drive_params.speed_kmh)),
                effort.min_effort_per_m(params, network))
    sx, sy = (float(v) for v in vehicle.nodes[start])
    for v, (c, _, _, _) in drive(vehicle, drive_params, start, policy).items():
        x, y = (float(t) for t in vehicle.nodes[v])
        if min(x - xmin, xmax - x, y - ymin, ymax - y) > BOUNDARY_M:
            continue
        if drive_params.max_drive_m and math.hypot(x - sx, y - sy) >= drive_params.max_drive_m:
            continue
        if access + c + drive_params.parking_min + math.hypot(x - goal_xy[0], y - goal_xy[1]) * per_m < cost:
            return True
    return False


def outside_stops(grid, params, network, vehicle, drive_params, policy, start, goal, cost, access=0.,
                  approach_grid=None):
    """J0's verdict on parking outside the walk grid: from J0's drive and J0's reverse dist, whether some edge
    u -> v of a road where a car may stop (not highway or arterial, bridge, tunnel or a gate's; conservative:
    not UNCERTAIN) lying outside the grid's box (its midpoint), its tail reached at D(u), and some edge state e
    (an outer-row or -column cell's centre, less one cell at min_effort_per_m; a node on the grid's boundary)
    with dist[e] <= cost give access (the walk to the car) + D(u) + parking + min_effort_per_m x (the segment's
    distance to e - allowance) + dist[e] < cost."""
    from least_effort.contract import BRIDGE, GATE_UNKNOWN, ROAD_CLASSES, TUNNEL, UNCERTAIN
    from least_effort.vehicle import NO_STOP_CLASSES
    per_m = effort.min_effort_per_m(params, network is not None)
    dist = reverse(grid, params, goal, network, approach_grid)
    rows, cols = grid.shape
    states = []
    for v, d in dist.items():
        if d > cost:
            continue
        if isinstance(v, tuple) and _edge(grid, network, v):
            states.append((grid.centre(*v), d - grid.cell_m * per_m))
        elif isinstance(v, int) and _edge(grid, network, v):
            states.append(((float(network.nodes[v][0]), float(network.nodes[v][1])), d))
    west, north = grid.origin_x, grid.origin_y
    east, south = west + cols * grid.cell_m, north - rows * grid.cell_m
    reached = drive(vehicle, drive_params, start, policy)
    for e, (u, v) in enumerate(vehicle.edges.tolist()):
        flags = int(vehicle.edge_flags[e])
        if u not in reached or flags & (GATE_UNKNOWN | BRIDGE | TUNNEL):
            continue
        if policy == "conservative" and flags & UNCERTAIN or ROAD_CLASSES[vehicle.edge_class[e]] in NO_STOP_CLASSES:
            continue
        (ax, ay), (bx, by) = vehicle.nodes[u], vehicle.nodes[v]
        mx, my = (ax + bx) / 2, (ay + by) / 2
        if west <= mx <= east and south <= my <= north:
            continue
        for (px, py), d in states:
            dx, dy = bx - ax, by - ay
            t = 0. if dx == dy == 0 else min(1., max(0., ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
            gap = math.hypot(ax + t * dx - px, ay + t * dy - py)
            if access + reached[u][0] + drive_params.parking_min + per_m * gap + d < cost:
                return True
    return False
