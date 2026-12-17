"""Experimental terrain reduction on a fine backing grid.

Leaves retain fine perimeter cells as portals and a cross and diagonals for
internal travel. The cells left out are INACTIVE, not barriers: a diagonal between
kept cells may pass their corners. Every movement remains a real fine-grid movement. A leaf
which could hide a disconnected component stays at fine resolution.
"""
from dataclasses import replace

import numpy as np

from .contract import BARRIER, INACTIVE

SPACING = {"quadtree20": 2.5, "quadtree16": 2., "summary8": 2.5, "summary16": 2.5}
VERSION = 2


def blocks(array, n):
    rows, cols = (d // n for d in array.shape)
    return array[:rows*n, :cols*n].reshape(rows, n, cols, n).transpose(0, 2, 1, 3)


def summaries(z, spacing):
    """Per-block relief, steepest axial grade and RMS residual from a fitted plane."""
    axes = (-2, -1)
    n = z.shape[-1]
    x = np.arange(n, dtype=np.float32) - (n-1)/2
    normal = n * (x @ x)
    mean = z.mean(axis=axes)
    dx = (z * x).sum(axis=axes) / normal
    dy = (z * x[:, None]).sum(axis=axes) / normal
    residual = z - mean[..., None, None] - dx[..., None, None]*x - dy[..., None, None]*x[:, None]
    slope = np.maximum(*(np.abs(np.diff(z, axis=ax)).max(axis=axes) for ax in axes)) / spacing
    return mean, np.ptp(z, axis=axes), slope, np.sqrt(np.mean(residual**2, axis=axes))


def _balance(size):
    # Split the coarser side of every >2:1 interface as a whole aligned leaf, until no leaf splits:
    # a split can leave a new 4:1 interface with a leaf checked before.
    n, settled = 4, 0
    while settled < 2:
        smaller = size < n//2
        near = np.zeros_like(smaller)
        near[1:] |= smaller[:-1]
        near[:-1] |= smaller[1:]
        near[:, 1:] |= smaller[:, :-1]
        near[:, :-1] |= smaller[:, 1:]
        tiles = blocks(size, n)
        split = (tiles[..., 0, 0] == n) & blocks(near, n).any(axis=(-1, -2))
        tiles[split] = n//2
        settled = 0 if split.any() else settled + 1
        n = 12 - n  # alternate 4 and 8


def partition(grid, variant, protected=(), vegetation=None):
    if grid.cell_m != SPACING[variant]:
        raise ValueError("adaptive terrain requires its fine backing spacing")
    tree = variant.startswith("quadtree")
    z = grid.elevation
    lock = (grid.mask == BARRIER) | ~np.isfinite(z)
    for row, col in protected:
        if 0 <= row < z.shape[0] and 0 <= col < z.shape[1]:
            lock[row, col] = True
    sizes = np.ones(z.shape, np.uint8)
    for n in ((2, 4, 8) if tree else (4,)):
        tiles = blocks(sizes, n)
        good = ~blocks(lock, n).any(axis=(-1, -2))
        if tree:
            good &= (tiles == n//2).all(axis=(-1, -2))
        if vegetation is not None:
            good &= np.ptp(blocks(vegetation, n), axis=(-1, -2)) == 0
        # Bound the temporary arrays used for plane fitting.
        for i in range(0, len(tiles), 128):
            sl = slice(i, i+128)
            sub = good[sl]
            _, relief, slope, roughness = summaries(blocks(z, n)[sl][sub], grid.cell_m)
            sub[sub] = (relief <= 4.) & (slope <= .2) & (roughness <= .15)
            tiles[sl][sub] = n
    if tree:
        _balance(sizes)
    return sizes


def reduce_grid(grid, variant, protected, vegetation=None):
    sizes = partition(grid, variant, protected, vegetation)
    inactive = np.zeros(grid.shape, bool)
    for n in (4, 8):
        i, j = np.indices((n, n))
        perimeter = (i == 0) | (i == n-1) | (j == 0) | (j == n-1)
        keep = perimeter
        if n == 8:
            keep |= (i == j) | (i+j == n-1) | (i == n//2) | (j == n//2)
        selected = blocks(sizes, n)[..., 0, 0] == n
        blocks(inactive, n)[selected] = ~keep
    # A separate movement mask keeps the water and source masks intact.
    movement = grid.mask.copy()
    movement[inactive] = INACTIVE
    stats = {"version": VERSION, "variant": variant, "inactive": int(inactive.sum()),
             "leaves": {str(grid.cell_m*n): int((sizes == n).sum())//(n*n) for n in (1, 2, 4, 8)}}
    return replace(grid, movement_mask=movement), stats
