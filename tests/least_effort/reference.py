"""J0: the reference walk search, a plain forward Dijkstra with `heapq`.

Edge costs and feasibility come from `least_effort.validation.replay` of the two-cell step (built on
`least_effort.effort`), so J0 shares nothing with the native engine. `coverage_gap` is J0's verdict on a
walk without a path: whether missing elevation might hide one.
"""
import heapq
import math

from least_effort import validation
from least_effort.contract import BARRIER


def walk(grid, params, source, goal):
    """(cost, cells) of a least-effort 8-neighbour path from source to goal; (inf, []) when none exists."""
    source, goal = tuple(source), tuple(goal)
    if not validation.replay(grid, [source], params).feasible:
        return math.inf, []
    dist, parent, heap = {source: 0.}, {}, [(0., source)]
    done = set()
    while heap:
        cost, cell = heapq.heappop(heap)
        if cell in done:
            continue
        done.add(cell)
        if cell == goal:
            path = [cell]
            while path[-1] != source:
                path.append(parent[path[-1]])
            return cost, path[::-1]
        for dr, dc in sorted(validation.NEIGHBOURS):
            nxt = (cell[0] + dr, cell[1] + dc)
            if nxt in done or not validation._inside(grid, nxt):
                continue
            step = validation.replay(grid, [cell, nxt], params).effort_min
            if cost + step < dist.get(nxt, math.inf):
                dist[nxt], parent[nxt] = cost + step, cell
                heapq.heappush(heap, (cost + step, nxt))
    return math.inf, []


def _needs_elevation(grid, a, b):
    """The step a -> b is closed only by missing elevation: no barrier end or diagonal barrier corner, and
    an end inside the grid without elevation."""
    if not (validation._inside(grid, a) and validation._inside(grid, b)) or BARRIER in (grid.mask[a], grid.mask[b]):
        return False
    if a[0] != b[0] and a[1] != b[1] and BARRIER in (grid.mask[a[0], b[1]], grid.mask[b[0], a[1]]):
        return False
    return validation._height(grid, a) is None or validation._height(grid, b) is None


def coverage_gap(grid, params, source, goal):
    """For a walk without a path: True when the source would reach the goal if cells without elevation
    were passable (the data may hide a path), False when barriers, grade or the edge rule it out."""
    source, goal = tuple(source), tuple(goal)
    if grid.mask[source] == BARRIER:
        return False
    seen, todo = {source}, [source]
    while todo:
        cell = todo.pop()
        for dr, dc in validation.NEIGHBOURS:
            other = (cell[0] + dr, cell[1] + dc)
            if other in seen or not validation._inside(grid, other):
                continue
            if validation.replay(grid, [cell, other], params).feasible or _needs_elevation(grid, cell, other):
                seen.add(other)
                todo.append(other)
    return goal in seen
