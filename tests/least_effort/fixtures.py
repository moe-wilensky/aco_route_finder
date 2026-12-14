"""Synthetic walking grids (10 m cells) for the native search and the J0 reference.

Each fixture is a `Case`: the grid, source and goal cells, and whether a path exists under the
default effort settings (45% grade limits).
"""
from dataclasses import dataclass

import numpy as np

from least_effort.contract import BARRIER, UNKNOWN, TerrainGrid

CELL = 10.


@dataclass
class Case:
    grid: TerrainGrid
    source: tuple
    goal: tuple
    feasible: bool


def grid(z, mask=None):
    z = np.asarray(z, np.float32)
    return TerrainGrid(z, np.zeros(z.shape, np.uint8) if mask is None else mask, CELL, 0., 0., "EPSG:3005")


def flat():
    return Case(grid(np.zeros((21, 21))), (10, 2), (10, 18), True)


def _ramp(grade):
    return grid(np.tile(np.arange(25) * CELL * grade, (15, 1)))  # rises eastwards


def slope_up():
    return Case(_ramp(.2), (7, 2), (7, 22), True)


def slope_down():
    return Case(_ramp(.2), (7, 22), (7, 2), True)


def saddle():
    """z = k (x^2 - y^2): high to the east and west, low to the north and south; the walk crosses the pass."""
    y, x = (np.mgrid[0:31, 0:31] - 15) * CELL
    return Case(grid(.0013 * (x ** 2 - y ** 2)), (1, 15), (29, 15), True)


def narrow_pass():
    """A barrier wall with a single open cell at (4, 10)."""
    mask = np.zeros((21, 21), np.uint8)
    mask[:, 10] = BARRIER
    mask[4, 10] = 0
    return Case(grid(np.zeros((21, 21)), mask), (16, 2), (16, 18), True)


def cliff():
    """A 30 m step between columns 9 and 10 (300%) across the whole grid."""
    z = np.zeros((21, 21))
    z[:, 10:] = 30.
    return Case(grid(z), (10, 2), (10, 18), False)


def cliff_up():
    case = cliff()
    return Case(case.grid, case.goal, case.source, False)


def river():
    """A river (barrier) along column 10 with one bridge cell at (15, 10)."""
    mask = np.zeros((21, 21), np.uint8)
    mask[:, 10] = BARRIER
    mask[15, 10] = 0
    return Case(grid(np.zeros((21, 21)), mask), (5, 2), (5, 18), True)


def diagonal_wall():
    """Barriers on the diagonal: only a step past a barrier corner would cross it."""
    mask = np.zeros((15, 15), np.uint8)
    np.fill_diagonal(mask, BARRIER)
    return Case(grid(np.zeros((15, 15)), mask), (12, 2), (2, 12), False)


RIDGE_ROWS = 21  # rows 0..20 carry the ridge; rows 21.. are flat


def steep_shortcut():
    """A north-south ridge 40 m high at 40% (within the limit) between source and goal; it ends at
    row 20, so a flat detour round its end exists and must win."""
    cols = np.arange(41)
    ridge = np.maximum(0., 40. - np.abs(cols - 20) * CELL * .4)
    z = np.zeros((33, 41))
    z[:RIDGE_ROWS] = ridge
    return Case(grid(z), (10, 5), (10, 35), True)


def rough(seed):
    """Random hills with barriers, UNKNOWN cells and missing elevation; feasibility is J0's verdict."""
    rng = np.random.default_rng(seed)
    z = np.cumsum(np.cumsum(rng.normal(0, 1.5, (25, 25)), 0), 1)
    z = (z - z.mean()) * .5
    z[rng.random(z.shape) < .03] = np.nan
    mask = rng.choice([0, BARRIER, UNKNOWN], size=z.shape, p=[.85, .1, .05]).astype(np.uint8)
    source, goal = (1, 1), (23, 22)
    for cell in (source, goal):
        z[cell], mask[cell] = 0. if np.isnan(z[cell]) else z[cell], 0
    return Case(grid(z, mask), source, goal, None)


FIXTURES = {f.__name__: f for f in (flat, slope_up, slope_down, saddle, narrow_pass, cliff, cliff_up, river,
                                    diagonal_wall, steep_shortcut)}
FIXTURES |= {f"rough_{seed}": (lambda seed=seed: rough(seed)) for seed in range(6)}
