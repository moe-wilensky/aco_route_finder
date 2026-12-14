"""J0: the reference walk search, a plain forward Dijkstra with `heapq`.

Edge costs and feasibility come from `least_effort.validation.replay` of the two-cell step (built on
`least_effort.effort`), so J0 shares nothing with the native engine.
"""
import heapq
import math

from least_effort import validation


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
