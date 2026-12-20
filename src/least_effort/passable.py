"""Steps fine terrain does not allow (completion plan D1).

A grid step from one cell's centre to a neighbour's is passable on LiDAR when a fine path joins the two centres
inside the cells the step touches (its ends, a diagonal's corners, a knight move's interior cells), made of moves
between neighbouring nodes of a lattice `FINE_PER_CELL` times finer than the grid, each move's grade measured
over a window centred on it in its own direction (`benchmarks/least_effort/fine_terrain.py`'s measure) within the
grade limits. A step no such path makes is closed (TerrainGrid.closed_steps); one whose corridor lacks fine
heights is left to the grid. The native builder (least_effort_native.passable_steps) judges the steps; this
module reads the cached LidarBC tiles (`<work_dir>/downloads/*.tif` with a `.json` sidecar; MRDEM excluded)
onto the lattice, block by block, bilinear, in the grid's CRS.
"""
import math
import os
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

FINE_PER_CELL = 10  # lattice intervals per grid cell: 1 m on a 10 m grid
BLOCK_CELLS = 200   # cells a block side
PAD_CELLS = 3       # around a block at least: a knight move's corridor (2 cells), the window and a node (pad_cells)
READERS = 4         # threads reading LiDAR ahead of the native judge


def pad_cells(grid, window_m, k=FINE_PER_CELL):
    """Cells read around a block: a knight move's corridor reaches 2 cells beyond it, a move at the corridor's edge
    samples half the window beyond that, and bilinear sampling needs a node more (so steps beside a block's seam are
    judged as anywhere else)."""
    return max(PAD_CELLS, 2 + math.ceil((window_m / 2 + 2 * grid.cell_m / k) / grid.cell_m))


def lidar_tiles(work_dir):
    """[(path, horizontal CRS (rasterio), WGS84 bounds, (size, mtime_ns))] of the cached LidarBC tiles."""
    from aco_router import geodata as aco
    from pyproj import CRS as ProjCRS
    from rasterio.crs import CRS
    out = []
    for path in sorted(Path(work_dir, "downloads").glob("*.tif")):
        if not path.with_suffix(".json").exists():
            continue
        stat = path.stat()
        facts = aco._facts(path.resolve(), stat)
        if facts is None:
            continue
        crs = ProjCRS.from_user_input(facts["crs"])
        horizontal = crs.sub_crs_list[0] if crs.is_compound else crs
        out.append((path, CRS.from_wkt(horizontal.to_wkt()), facts["bounds"], (stat.st_size, stat.st_mtime_ns)))
    return out


def _boxes(tiles, crs):
    from rasterio.warp import transform_bounds
    return [transform_bounds("EPSG:4326", crs, *bounds, densify_pts=21) for _, _, bounds, _ in tiles]


def fine_heights(tiles, boxes, grid, rows, cols, k=FINE_PER_CELL):
    """Heights (float32, NaN missing) at the lattice nodes of cells rows [r_lo, r_hi) x cols [c_lo, c_hi) (node
    (0, 0) the top-left corner of cell (r_lo, c_lo); cells may lie beyond the grid), bilinear from the tiles."""
    import rasterio
    from rasterio.transform import Affine
    from rasterio.warp import Resampling, reproject
    (r_lo, r_hi), (c_lo, c_hi) = rows, cols
    f = grid.cell_m / k
    x0, y0 = grid.origin_x + c_lo * grid.cell_m, grid.origin_y - r_lo * grid.cell_m
    shape = ((r_hi - r_lo) * k + 1, (c_hi - c_lo) * k + 1)
    box = (x0, y0 - (shape[0] - 1) * f, x0 + (shape[1] - 1) * f, y0)
    transform = Affine(f, 0, x0 - f / 2, 0, -f, y0 + f / 2)  # pixel centres on the nodes
    z = np.full(shape, np.nan, np.float32)
    for (path, crs, _, _), (w, s, e, n) in zip(tiles, boxes):
        if w >= box[2] or e <= box[0] or s >= box[3] or n <= box[1]:
            continue
        part = np.full(shape, np.nan, np.float32)
        with rasterio.open(path) as src:
            reproject(rasterio.band(src, 1), part, src_transform=src.transform, src_crs=crs, src_nodata=src.nodata,
                      dst_transform=transform, dst_crs=grid.crs, dst_nodata=np.nan, resampling=Resampling.bilinear)
        fill = np.isnan(z)
        z[fill] = part[fill]
    return z


def closed_steps(grid, params, window_m, tiles, threads=None, progress=None):
    """(closed, info): TerrainGrid.closed_steps for `grid` (uint16 per cell) under the grade limits of `params`
    (EffortParams) with grade judged over `window_m`, from `tiles` (lidar_tiles). info: window_m, fine_m, tiles
    (used), blocks, closed_steps and unknown_steps (counts), build_s."""
    from .engine import native
    began = time.monotonic()
    module = native()
    threads = threads or max(1, len(os.sched_getaffinity(0)) - 1)
    rows, cols = grid.shape
    closed = np.zeros(grid.shape, np.uint16)
    unknown = 0
    boxes = _boxes(tiles, grid.crs)
    used, blocks = set(), 0
    pad = pad_cells(grid, window_m)
    f = grid.cell_m / FINE_PER_CELL
    todo = []
    for r0 in range(0, rows, BLOCK_CELLS):
        for c0 in range(0, cols, BLOCK_CELLS):
            r1, c1 = min(rows, r0 + BLOCK_CELLS), min(cols, c0 + BLOCK_CELLS)
            x0, x1 = grid.origin_x + (c0 - pad) * grid.cell_m, grid.origin_x + (c1 + pad) * grid.cell_m
            y1, y0 = grid.origin_y - (r0 - pad) * grid.cell_m, grid.origin_y - (r1 + pad) * grid.cell_m
            near = [i for i, (w, s, e, n) in enumerate(boxes) if w < x1 and e > x0 and s < y1 and n > y0]
            if near:
                todo.append((r0, r1, c0, c1, near))

    def read(block):
        r0, r1, c0, c1, near = block
        return fine_heights([tiles[i] for i in near], [boxes[i] for i in near], grid,
                            (r0 - pad, r1 + pad), (c0 - pad, c1 + pad))

    # Reading (GDAL, releasing the GIL) runs ahead of judging on READERS threads, at most 2 x READERS blocks. Threaded
    # reads equal serial ones block for block (checked on the 15 km grid); they may print rasterio's
    # NotGeoreferencedWarning for its in-memory datasets, which it silences with warnings.catch_warnings, not
    # thread-safe.
    with ThreadPoolExecutor(READERS) as pool:
        pending = deque(pool.submit(read, block) for block in todo[:2 * READERS])
        for k, (r0, r1, c0, c1, near) in enumerate(todo):
            z = pending.popleft().result()
            if k + 2 * READERS < len(todo):
                pending.append(pool.submit(read, todo[k + 2 * READERS]))
            if np.isnan(z).all():
                continue
            used.update(near)
            blocks += 1
            out = module.passable_steps(grid.elevation, grid.movement, grid.directions, z, r0 - pad,
                                        c0 - pad, FINE_PER_CELL, params.max_uphill_grade,
                                        params.max_downhill_grade, window_m / 2 / f, f, r0, r1, c0, c1, threads)
            closed[r0:r1, c0:c1] = out["closed"]
            unknown += int(np.unpackbits(out["unknown"].view(np.uint8)).sum())
            if progress:
                progress(f"fine terrain: block {k + 1} of {len(todo)}")
    return closed, {"window_m": float(window_m), "fine_m": f, "tiles": len(used), "blocks": blocks,
                    "closed_steps": int(np.unpackbits(closed.view(np.uint8)).sum()), "unknown_steps": unknown,
                    "build_s": time.monotonic() - began}

