"""J0: the reference walk search, a plain forward Dijkstra with `heapq` over cells and network nodes.

Every movement is costed by `least_effort.validation.replay_walk` of its two states (built on
`least_effort.effort`), so J0 shares nothing with the native engine. Candidate movements come from the 8
neighbours of a cell, the network's edges and its connector list. `coverage_gap` is J0's verdict on a walk
without a path: whether missing elevation might hide one; `edge_join` whether a walk leaving the grid might join
its ends; `coverage` a walk's elevation_gap and grid_edge flags.
"""
import heapq
import math
from collections import defaultdict

from least_effort import effort, validation
from least_effort.contract import BARRIER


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
    out = [(state[0] + dr, state[1] + dc) for dr, dc in sorted(validation.NEIGHBOURS)]
    return [s for s in out if validation._inside(grid, s)] + sorted(by_cell[state])


def _cost(grid, network, a, b, params):
    return validation.replay_walk(grid, network, [a, b], params).effort_min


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
    if not (validation._inside(grid, a) and validation._inside(grid, b)) or BARRIER in (grid.mask[a], grid.mask[b]):
        return False
    if a[0] != b[0] and a[1] != b[1] and BARRIER in (grid.mask[a[0], b[1]], grid.mask[b[0], a[1]]):
        return False
    return validation._height(grid, a) is None or validation._height(grid, b) is None


def _void_move(grid, network, a, b):
    """The candidate movement a -> b (cells, or nodes along an edge or a listed connector) is closed only by
    missing elevation: a cell step as _needs_elevation; otherwise no barrier cell, and a node without a
    height or a cell without elevation."""
    cells = [s for s in (a, b) if isinstance(s, tuple)]
    if len(cells) == 2:
        return _needs_elevation(grid, a, b)
    if any(grid.mask[cell] == BARRIER for cell in cells):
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
        return state[0] in (0, rows - 1) or state[1] in (0, cols - 1)
    x, y = (float(v) for v in network.nodes[state])
    left, top = grid.origin_x, grid.origin_y
    right, bottom = left + cols * grid.cell_m, top - rows * grid.cell_m
    return min(x - left, right - x, top - y, y - bottom) <= BOUNDARY_M


def reverse(grid, params, goal, network=None):
    """Least effort to the goal cell from every state that can reach it (a full Dijkstra over reversed
    movements; movements are symmetric as candidates, each costed in its own direction)."""
    goal = tuple(goal)
    if not validation.replay(grid, [goal], params).feasible:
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
            step = _cost(grid, network, prev, state, params)
            if cost + step < dist.get(prev, math.inf):
                dist[prev] = cost + step
                heapq.heappush(heap, (cost + step, key(prev), prev))
    return dist


def coverage(grid, params, source, goal, network=None):
    """J0's coverage flags of a walk, from the definitions: None without a walk; False for source = goal
    (nothing beats cost 0); else with cost = the source's least effort and L(s, x) = horizontal distance x
    effort.min_effort_per_m (the network's classes only with a network), over the states v with dist[v] <= cost:
    elevation_gap: v has a candidate movement from w closed only by missing elevation with dist[v] + L(s, w) < cost;
    grid_edge: v is a cell on the grid's edge with dist[v] + (L(s, v) - cell_m x bound) < cost, or a node on its
    boundary with dist[v] + L(s, v) < cost."""
    source = tuple(source)
    dist = reverse(grid, params, goal, network)
    if source not in dist:
        return {"elevation_gap": None, "grid_edge": None}
    if source == tuple(goal):
        return {"elevation_gap": False, "grid_edge": False}
    cost, bound = dist[source], effort.min_effort_per_m(params, network is not None)
    by_node, by_cell = _moves(network)
    rows, cols = grid.shape
    gap = edge = False
    for v, d in dist.items():
        if d > cost:
            continue
        for w in _successors(grid, v, by_node, by_cell):
            if _void_move(grid, network, w, v) and d + _reach(grid, source, w, network, bound) < cost:
                gap = True
        if isinstance(v, tuple) and (v[0] in (0, rows - 1) or v[1] in (0, cols - 1)):
            dist_m = grid.cell_m * math.hypot(v[0] - source[0], v[1] - source[1])
            edge = edge or d + (dist_m - grid.cell_m) * bound < cost
        elif isinstance(v, int) and _edge(grid, network, v):
            edge = edge or d + _reach(grid, source, v, network, bound) < cost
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


def _flood(grid, params, source, network):
    """The states the source reaches over open movements and those closed only by missing elevation."""
    source = tuple(source)
    if grid.mask[source] == BARRIER:
        return set()
    by_node, by_cell = _moves(network)
    seen, todo = {source}, [source]
    while todo:
        state = todo.pop()
        for other in _successors(grid, state, by_node, by_cell):
            if other in seen:
                continue
            if math.isfinite(_cost(grid, network, state, other, params)) or _void_move(grid, network, state, other):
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
