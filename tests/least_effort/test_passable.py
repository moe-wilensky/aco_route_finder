"""Fine-terrain step flags (completion plan D1): the native builder against an independent Python judge, and
least_effort.passable / geodata.passable_steps from LiDAR tiles on disk."""
import json
import math
import os
from collections import deque

import numpy as np
import pytest

from least_effort.contract import DIRECTIONS, TerrainGrid

from fixtures import X0, Y0

native = pytest.importorskip("least_effort_native")


# --- An independent judge, from passable.hpp's definition ---

def _bilinear(z, y, x):
    rows, cols = z.shape
    if not (0 <= y <= rows - 1 and 0 <= x <= cols - 1):
        return math.nan
    i, j = int(math.floor(y)), int(math.floor(x))
    fy, fx = y - i, x - j
    if i == rows - 1 and i > 0:
        i, fy = i - 1, 1.
    if j == cols - 1 and j > 0:
        j, fx = j - 1, 1.
    total = 0.
    for di, wy in ((0, 1 - fy), (1, fy)):
        for dj, wx in ((0, 1 - fx), (1, fx)):
            w = wy * wx
            if w == 0:
                continue
            v = float(z[i + di, j + dj])
            if math.isnan(v):
                return math.nan
            total += w * v
    return total


def _grade(z, i, j, e, half, spacing):
    dr, dc = DIRECTIONS[e]
    length = math.hypot(dr, dc)
    y, x, oy, ox = i + dr / 2, j + dc / 2, half * dr / length, half * dc / length
    return (_bilinear(z, y + oy, x + ox) - _bilinear(z, y - oy, x - ox)) / (2 * half * spacing)


def _corridor(r, c, d):
    dr, dc = DIRECTIONS[d]
    cells = [(r, c), (r + dr, c + dc)]
    if d < 8:
        if dr and dc:
            cells += [(r, c + dc), (r + dr, c)]
    elif abs(dr) == 2:
        cells += [(r + dr // 2, c), (r + dr // 2, c + dc)]
    else:
        cells += [(r, c + dc // 2), (r + dr, c + dc // 2)]
    return cells


def _judge(z, k, row0, col0, r, c, d, up, down, half, spacing):
    """'passable', 'closed' or 'unknown' for the step from cell (r, c) in direction d."""
    nodes = set()
    for cr, cc in _corridor(r, c, d):
        nodes |= {(i, j) for i in range((cr - row0) * k, (cr - row0 + 1) * k + 1)
                  for j in range((cc - col0) * k, (cc - col0 + 1) * k + 1)}
    if any(not (0 <= i < z.shape[0] and 0 <= j < z.shape[1]) for i, j in nodes):
        return "unknown"
    start = ((r - row0) * k + k // 2, (c - col0) * k + k // 2)
    goal = (start[0] + DIRECTIONS[d][0] * k, start[1] + DIRECTIONS[d][1] * k)
    reached, queue, unmeasured = {start}, deque([start]), set()
    while queue:
        i, j = queue.popleft()
        for e in range(8):
            q = (i + DIRECTIONS[e][0], j + DIRECTIONS[e][1])
            if q not in nodes or q in reached:
                continue
            g = _grade(z, i, j, e, half, spacing)
            if math.isnan(g):
                unmeasured.add(q)
            elif -down <= g <= up:
                reached.add(q)
                queue.append(q)
    if goal in reached:
        return "passable"
    return "unknown" if unmeasured - reached else "closed"


def _terrain(rng, shape):
    """Rough terrain: smooth slopes plus sharp steps of random height (some over the limits, some not)."""
    i, j = np.mgrid[0:shape[0], 0:shape[1]].astype(float)
    z = 3 * np.sin(i / 7 + rng.uniform(0, 6)) + 2 * np.cos(j / 5 + rng.uniform(0, 6)) + rng.normal(0, .15, shape)
    for _ in range(4):
        a, b = rng.uniform(-1, 1, 2)
        z += rng.uniform(2, 7) * (a * (i - shape[0] / 2) + b * (j - shape[1] / 2) > rng.uniform(-10, 10))
    return z.astype(np.float32)


@pytest.mark.parametrize("directions", [8, 16])
def test_native_flags_match_an_independent_judge(directions):
    rng = np.random.default_rng(directions)
    k, cells = 4, 9
    for trial in range(3):
        z = _terrain(rng, (cells * k + 1, cells * k + 1))
        if trial == 2:  # missing heights: steps that might pass there are unknown, not closed
            z[10:14, 15:30] = np.nan
        grid = TerrainGrid(np.zeros((cells, cells), np.float32), np.zeros((cells, cells), np.uint8), 4., 0., 0.,
                           "EPSG:32611", directions)
        up, down, half, spacing = .45, .35, 2.5, 1.
        out = native.passable_steps(grid.elevation, grid.movement, directions, z, 0, 0, k, up, down, half, spacing,
                                    2, 7, 2, 7, 2)
        seen = set()
        for r in range(2, 7):
            for c in range(2, 7):
                for d in range(directions):
                    verdict = _judge(z, k, 0, 0, r, c, d, up, down, half, spacing)
                    seen.add(verdict)
                    closed, unknown = out["closed"][r - 2, c - 2] >> d & 1, out["unknown"][r - 2, c - 2] >> d & 1
                    assert (closed, unknown) == (verdict == "closed", verdict == "unknown"), (trial, r, c, d, verdict)
        assert {"passable", "closed"} <= seen and (trial != 2 or "unknown" in seen)


def test_native_window_grade_is_the_measure_of_fine_terrain_py():
    z = np.random.default_rng(1).normal(0, 1, (30, 30)).astype(np.float32)
    for e in range(8):
        assert native.fine_grade(z, 14, 15, e, 5., 1.) == pytest.approx(_grade(z, 14, 15, e, 5., 1.), rel=1e-12)


def test_only_steps_the_grid_opens_are_judged():
    z = np.zeros((33, 33), np.float32)
    z[:, 15:] = 9.  # a cliff inside cell column 3 (nodes 12-16), crossed by the steps from (r, 3) east
    mask = np.zeros((8, 8), np.uint8)
    mask[3, 4] = 1  # BARRIER: the grid closes the step from (3, 3) east already
    out = native.passable_steps(np.zeros((8, 8), np.float32), mask, 8, z, 0, 0, 4, .45, .45, 2.5, 1., 2, 5, 3, 4)
    east = 4
    assert out["closed"][0, 0] >> east & 1 and out["closed"][2, 0] >> east & 1
    assert not out["closed"][1, 0] >> east & 1 and not out["unknown"][1, 0] >> east & 1


# --- From a LiDAR tile on disk (another CRS, as LidarBC's NAD83(CSRS) UTM) ---

def _params(grade_pct=45.):
    from least_effort.contract import EffortParams
    from least_effort.settings import Settings
    return EffortParams.from_settings(Settings.from_dict({"effort": {"max_uphill_grade_pct": grade_pct,
                                                                     "max_downhill_grade_pct": grade_pct}}))


def _tile(work_dir, cliff_x, height=6., heights=None):
    """A 1 m LidarBC-like tile in EPSG:2955 over the grid below: 0 m west of grid x = cliff_x, `height` east (or
    heights(gx, gy) at the grid's coordinates)."""
    import rasterio
    from pyproj import Transformer
    from rasterio.transform import from_origin
    to_tile = Transformer.from_crs(32611, 2955, always_xy=True)
    to_grid = Transformer.from_crs(2955, 32611, always_xy=True)
    west, north = to_tile.transform(X0 - 60, Y0 + 60)
    west, north = math.floor(west), math.ceil(north)
    size = 330
    cols, rows = np.meshgrid(np.arange(size) + .5, np.arange(size) + .5)
    gx, gy = to_grid.transform(west + cols.ravel(), north - rows.ravel())
    gx, gy = gx.reshape(size, size), gy.reshape(size, size)
    z = (np.where(gx >= cliff_x, height, 0.) if heights is None else heights(gx, gy)).astype(np.float32)
    downloads = work_dir / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    path = downloads / "tile.tif"
    with rasterio.open(path, "w", driver="GTiff", width=size, height=size, count=1, dtype="float32", crs="EPSG:2955",
                       transform=from_origin(west, north, 1, 1), nodata=-9999) as out:
        out.write(z, 1)
    path.with_suffix(".json").write_text(json.dumps({"product": "test tile"}))
    return path


def _grid():
    return TerrainGrid(np.zeros((20, 20), np.float32), np.zeros((20, 20), np.uint8), 10., X0, Y0, "EPSG:32611")


def test_a_cliff_on_lidar_closes_the_steps_across_it(tmp_path):
    from least_effort import passable
    _tile(tmp_path, X0 + 100)  # between columns 9 and 10: 60 % over 10 m
    tiles = passable.lidar_tiles(tmp_path)
    closed, info = passable.closed_steps(_grid(), _params(), 10., tiles, threads=2)
    assert info["tiles"] == 1 and info["closed_steps"] > 0
    east, west, north, northeast = (DIRECTIONS.index(d) for d in ((0, 1), (0, -1), (-1, 0), (-1, 1)))
    for r in range(2, 18):
        assert closed[r, 9] >> east & 1 and closed[r, 10] >> west & 1 and closed[r, 9] >> northeast & 1
        assert not closed[r, 9] >> north & 1 and not closed[r, 4] and not closed[r, 15]
    # Every closed step crosses the cliff
    rows, cols = np.nonzero(closed)
    assert set(cols.tolist()) == {9, 10}


def test_steps_are_cached_by_the_grid_limits_and_tiles(tmp_path):
    from aco_router.settings import Settings as Existing
    from least_effort import geodata
    path = _tile(tmp_path, X0 + 100, height=4.)  # 40 % over 10 m
    settings, grid, info = Existing(work_dir=str(tmp_path)), _grid(), {"cache_key": "grid-key"}
    first, fine = geodata.passable_steps(settings, grid, info, _params(30.), 10.)
    again, cached = geodata.passable_steps(settings, grid, info, _params(30.), 10.)
    assert not fine["cache_hit"] and cached["cache_hit"] and cached["closed_steps"] == fine["closed_steps"] > 0
    np.testing.assert_array_equal(first.closed_steps, again.closed_steps)
    _, other = geodata.passable_steps(settings, grid, info, _params(45.), 10.)
    assert not other["cache_hit"] and other["closed_steps"] == 0  # 40 % within 45 % limits
    _, wide = geodata.passable_steps(settings, grid, info, _params(30.), 20.)
    assert not wide["cache_hit"] and wide["closed_steps"] == 0  # 4 m over 20 m: 20 %
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))  # a changed tile is read again
    _, touched = geodata.passable_steps(settings, grid, info, _params(30.), 10.)
    assert not touched["cache_hit"] and touched["closed_steps"] == fine["closed_steps"]


def test_steps_beside_a_block_seam_are_judged_as_anywhere_else(tmp_path, monkeypatch):
    # The lattice read around a block covers every corridor and window (passable.pad_cells): on a 4 m grid with
    # a 10 m window, small blocks give the same steps as one block over the whole grid
    from least_effort import passable
    rng = np.random.default_rng(3)
    walls = [(rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(20, 220), rng.uniform(3, 9)) for _ in range(6)]
    _tile(tmp_path, 0., heights=lambda gx, gy: sum(h * (a * (gx - X0) + b * (Y0 - gy) > c) for a, b, c, h in walls))
    grid = TerrainGrid(np.zeros((55, 55), np.float32), np.zeros((55, 55), np.uint8), 4., X0, Y0, "EPSG:32611", 16)
    tiles = passable.lidar_tiles(tmp_path)
    assert passable.pad_cells(grid, 10.) == 4
    monkeypatch.setattr(passable, "BLOCK_CELLS", 1000)
    whole, _ = passable.closed_steps(grid, _params(), 10., tiles, threads=2)
    monkeypatch.setattr(passable, "BLOCK_CELLS", 7)
    blocks, info = passable.closed_steps(grid, _params(), 10., tiles, threads=2)
    assert info["blocks"] > 40 and int(np.count_nonzero(whole)) > 50
    np.testing.assert_array_equal(blocks, whole)
