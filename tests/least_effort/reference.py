"""J0: the reference walk search, a plain forward Dijkstra with `heapq` over cells and network nodes.

Every movement is costed by `least_effort.validation.replay_walk` of its two states (built on
`least_effort.effort`), so J0 shares nothing with the native engine. Candidate movements come from the 8
neighbours of a cell, the network's edges and its connector list. `coverage_gap` is J0's verdict on a walk
without a path: whether missing elevation might hide one.
"""
import heapq
import math
from collections import defaultdict

from least_effort import validation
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


def coverage_gap(grid, params, source, goal, network=None):
    """For a walk without a path: True when the source would reach the goal if cells without elevation
    were passable (the data may hide a path; the network's movements count as they are), False when
    barriers, grade or the edge rule it out."""
    source, goal = tuple(source), tuple(goal)
    if grid.mask[source] == BARRIER:
        return False
    by_node, by_cell = _moves(network)
    seen, todo = {source}, [source]
    while todo:
        state = todo.pop()
        for other in _successors(grid, state, by_node, by_cell):
            if other in seen:
                continue
            terrain = isinstance(state, tuple) and isinstance(other, tuple)
            if (math.isfinite(_cost(grid, network, state, other, params))
                    or (terrain and _needs_elevation(grid, state, other))):
                seen.add(other)
                todo.append(other)
    return goal in seen
