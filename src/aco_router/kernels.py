"""Compiled A* expansion over packed lattice states.

`_measure` mirrors `terrain.evaluate_segment` operation by operation, and the steep-run
update mirrors `terrain.advance_steep`, so accumulated costs equal what the Python
validator recomputes from geometry (the search driver checks this on every candidate).
State lives in caller-owned arrays; a chunk returns control to Python for time,
memory, cancellation and progress checks, to grow storage, and to build edge tables.

Edge tables (search.py, `use_tables`) hold `_measure`'s outcome per (origin cell, edge) for tiles
of cells: `ok`, the weighted step cost and a bit per sub-step steeper than the sustained grade
(`t_bits[entry, j // STEEP_BITS]` bit `j % STEEP_BITS`: as many uint64 words as the library's longest
primitive needs, steep_words).
A search looks them up instead of measuring; both paths give identical costs and expansions.
build_tiles fills them on numba.get_num_threads() threads; it needs a threading layer
(threading_layer()), else search.py builds them with build_tiles_serial.
"""
import functools
import math
from .road_walking import factors  # centreline-aligned substeps only
import numba
import numpy as np
from numba import njit, prange

RUNNING, IMPROVED, EXHAUSTED, PROVED, GROW, NEED_TILES = 0, 1, 2, 3, 4, 5
# tile_index values: a tile not built yet, or one left to direct measuring (table pool full).
TILE_MISSING, TILE_DIRECT = -1, -2
# Sub-steps a uint64 word of steep bits can hold.
STEEP_BITS = 64
EMPTY = -1
# Indices into the float64 `limits` array.
MAX_GRADE, SUSTAINED, MAX_STEEP, RECOVERY, MIN_RADIUS, MAX_SIDE, MARGIN = range(7)
# Indices into the float64 `weights` array.
W_GRADE, W_ASCENT, W_DESCENT, W_SIDE, W_CURVE, W_CROSS = range(6)
# Indices into the float64 `scalars` array shared with the driver.
BEST, LOWER, EXPANDED, SERIAL, COUNT, HEAP_N, BEST_KEY, FRONT_COUNT, PRUNED = range(9)
# Steep-state dominance front (astar_chunk): entries kept per (cell, heading).
FRONT_K = 4


def steep_words(e_len):
    """uint64 words of steep bits a table entry needs: one bit per sub-step of the longest primitive (at least 1)."""
    return max(1, -(-(int(np.max(e_len)) - 1) // STEEP_BITS))


@njit(cache=True, inline="always")
def _slot(key, mask):
    x = np.uint64(key) * np.uint64(0x9E3779B97F4A7C15)
    return np.int64((x ^ (x >> np.uint64(29))) & np.uint64(mask))


@njit(cache=True)
def find(keys, key):
    """Slot holding key, or the empty slot where it belongs."""
    mask = len(keys) - 1
    slot = _slot(key, mask)
    while keys[slot] != EMPTY and keys[slot] != key:
        slot = (slot + 1) & mask
    return slot


@njit(cache=True, nogil=True)
def rehash(keys, gvals, pkeys, pedges, new_keys, new_g, new_p, new_e):
    for i in range(len(keys)):
        if keys[i] != EMPTY:
            slot = find(new_keys, keys[i])
            new_keys[slot] = keys[i]
            new_g[slot] = gvals[i]
            new_p[slot] = pkeys[i]
            new_e[slot] = pedges[i]


@njit(cache=True, nogil=True)
def rehash_front(fkeys, fsr, fg, new_keys, new_sr, new_g):
    for i in range(len(fkeys)):
        if fkeys[i] != EMPTY:
            slot = find(new_keys, fkeys[i])
            new_keys[slot] = fkeys[i]
            new_sr[slot] = fsr[i]
            new_g[slot] = fg[i]


@njit(cache=True, inline="always")
def _front_dominates(fkeys, fsr, fg, group, steep, rec, g, n_rec, own):
    """True when group's front holds a state other than `own` (packed steep * n_rec + rec; -1: none) with no
    more steep distance, at least as much recovery and a recorded g no greater than g."""
    slot = find(fkeys, group)
    if fkeys[slot] == EMPTY:
        return False
    for j in range(fsr.shape[1]):
        sr = fsr[slot, j]
        if sr >= 0 and sr != own and sr // n_rec <= steep and sr % n_rec >= rec and fg[slot, j] <= g:
            return True
    return False


@njit(cache=True, inline="always")
def _front_insert(fkeys, fsr, fg, group, steep, rec, g, n_rec):
    """Record the stored state (steep, rec) with cost g in group's front, dropping the entries it dominates;
    returns 1 when the group is new. A full front leaves it out. g is kept as float32 rounded up, so a
    recorded g is never below the state's: entries only ever prune states they dominate."""
    slot = find(fkeys, group)
    new = 0
    if fkeys[slot] == EMPTY:
        fkeys[slot] = group
        new = 1
    g32 = np.float32(g)
    if g32 < g:
        g32 = np.nextafter(g32, np.float32(np.inf))
    free = -1
    for j in range(fsr.shape[1]):
        sr = fsr[slot, j]
        if sr >= 0 and steep <= sr // n_rec and rec >= sr % n_rec and g <= fg[slot, j]:
            fsr[slot, j] = -1
            sr = -1
        if sr < 0 and free < 0:
            free = j
    if free >= 0:
        fsr[slot, free] = steep * n_rec + rec
        fg[slot, free] = g32
    return new


@njit(cache=True, inline="always")
def _pruned(key, g, keys, gvals, fkeys, fsr, fg, n_steep, n_rec):
    """A stored steep-run state (key, its g) that another stored state of its cell and heading now dominates:
    (0, 0) no dearer, or a front entry with no more steep distance, at least as much recovery, no dearer."""
    rec = key % n_rec
    steep = (key // n_rec) % n_steep
    if steep == 0:
        return False
    group = key // (n_rec * n_steep)
    free = find(keys, group * n_steep * n_rec)
    if keys[free] != EMPTY and gvals[free] <= g:
        return True
    return _front_dominates(fkeys, fsr, fg, group, steep, rec, g, n_rec, steep * n_rec + rec)


@njit(cache=True, nogil=True)
def trace(keys, pkeys, pedges, key):
    """Return (parent keys, edge indices) from the start to key."""
    parents, edges = [], []
    while True:
        slot = find(keys, key)
        if pedges[slot] < 0:
            break
        parents.append(pkeys[slot])
        edges.append(pedges[slot])
        key = pkeys[slot]
    n = len(parents)
    out_p = np.empty(n, np.int64)
    out_e = np.empty(n, np.int64)
    for i in range(n):
        out_p[i] = parents[n - 1 - i]
        out_e[i] = edges[n - 1 - i]
    return out_p, out_e


@njit(cache=True, inline="always")
def _less(f1, s1, f2, s2):
    return f1 < f2 or (f1 == f2 and s1 < s2)


@njit(cache=True)
def _push(hf, hg, hk, hs, n, f, g, key, serial):
    i = n
    while i > 0:
        parent = (i - 1) >> 1
        if not _less(f, serial, hf[parent], hs[parent]):
            break
        hf[i], hg[i], hk[i], hs[i] = hf[parent], hg[parent], hk[parent], hs[parent]
        i = parent
    hf[i], hg[i], hk[i], hs[i] = f, g, key, serial


@njit(cache=True)
def _pop(hf, hg, hk, hs, n):
    f, g, key = hf[0], hg[0], hk[0]
    n -= 1
    lf, lg, lk, ls = hf[n], hg[n], hk[n], hs[n]
    i = 0
    while True:
        child = 2 * i + 1
        if child >= n:
            break
        if child + 1 < n and _less(hf[child + 1], hs[child + 1], hf[child], hs[child]):
            child += 1
        if not _less(hf[child], hs[child], lf, ls):
            break
        hf[i], hg[i], hk[i], hs[i] = hf[child], hg[child], hk[child], hs[child]
        i = child
    if n > 0:
        hf[i], hg[i], hk[i], hs[i] = lf, lg, lk, ls
    return f, g, key


@njit(cache=True)
def _measure(r, c, e, elevation, blocked, streams, gx, gy, dx, dy, corridor, use_corridor,
             e_start, e_len, px, py, psin, pcos, pk, limits, z, dist, wet, nr_, nc_, lidar):
    """Fill dist/z for one primitive at (r, c). Return totals, or ok=False if invalid."""
    rows, cols = elevation.shape
    n = e_len[e]
    base = e_start[e]
    ox, oy = c * dx, r * dy
    bad = (False, 0., 0., 0., 0., 0., 0., 0, n)
    for i in range(n):
        x, y = px[base + i] + ox, py[base + i] + oy
        if use_corridor:
            rr = int(math.floor(y / dy + .5))
            cc = int(math.floor(x / dx + .5))
            if rr < 0 or rr >= rows or cc < 0 or cc >= cols or not corridor[rr, cc]:
                return bad
        fx_, fy_ = x / dx, y / dy
        if fx_ < -1e-7 or fy_ < -1e-7 or fx_ > cols - 1 + 1e-7 or fy_ > rows - 1 + 1e-7:
            return bad
        fx_ = min(max(fx_, 0.), cols - 1.)
        fy_ = min(max(fy_, 0.), rows - 1.)
        c0, r0 = int(math.floor(fx_)), int(math.floor(fy_))
        c1, r1 = min(c0 + 1, cols - 1), min(r0 + 1, rows - 1)
        ax, ay = fx_ - c0, fy_ - r0
        total = 0.
        w = (1 - ax) * (1 - ay)
        if w > 1e-9:
            if blocked[r0, c0]:
                return bad
            total += np.float64(elevation[r0, c0]) * w
        w = ax * (1 - ay)
        if w > 1e-9:
            if blocked[r0, c1]:
                return bad
            total += np.float64(elevation[r0, c1]) * w
        w = (1 - ax) * ay
        if w > 1e-9:
            if blocked[r1, c0]:
                return bad
            total += np.float64(elevation[r1, c0]) * w
        w = ax * ay
        if w > 1e-9:
            if blocked[r1, c1]:
                return bad
            total += np.float64(elevation[r1, c1]) * w
        z[i] = total
        nr_[i] = int(math.floor(fy_ + .5))
        nc_[i] = int(math.floor(fx_ + .5))
        if i > 0 and nr_[i] != nr_[i - 1] and nc_[i] != nc_[i - 1]:
            if blocked[nr_[i], nc_[i - 1]] or blocked[nr_[i - 1], nc_[i]]:
                return bad
        wet[i] = streams[nr_[i], nc_[i]]
    distance = ascent = descent = side_exp = grade_exp = curve = 0.
    max_grade = max_side = kmax = 0.
    crossings = 0
    prev_side = 0.
    for i in range(n):
        s = abs(-np.float64(gx[nr_[i], nc_[i]]) * psin[base + i] + np.float64(gy[nr_[i], nc_[i]]) * pcos[base + i])
        if not math.isfinite(s):
            return bad
        # Off LiDAR the limits tighten by the margin, as in terrain.evaluate_segment.
        margin = 0. if lidar[nr_[i], nc_[i]] else limits[MARGIN]
        if s * 100 > limits[MAX_SIDE] - margin + 1e-6:
            return bad
        max_side = max(max_side, s)
        kmax = max(kmax, pk[base + i])
        if i > 0:
            # Origin-free, so the length is the same at every cell (edge_dists, edge tables).
            ddx = px[base + i] - px[base + i - 1]
            ddy = py[base + i] - py[base + i - 1]
            d = math.sqrt(ddx * ddx + ddy * ddy)
            if d <= 1e-10:
                return bad
            dist[i - 1] = d
            dz = z[i] - z[i - 1]
            g = abs(dz) / d
            if g * 100 > limits[MAX_GRADE] - margin + 1e-6:
                return bad
            max_grade = max(max_grade, g)
            rate = elevation_rate = 1.
            if len(limits) > 7:
                rate, elevation_rate = factors(limits, ox+px[base+i-1], oy+py[base+i-1], ddx, ddy, d)
                if rate == 0.:
                    return bad
            distance += rate*d
            ascent += elevation_rate*max(dz, 0.)
            descent += elevation_rate*max(-dz, 0.)
            side_exp += (s + prev_side) / 2 * d
            grade_exp += elevation_rate*g * g * d
            curve += (pk[base + i] + pk[base + i - 1]) / 2 * d
            if wet[i] and not wet[i - 1]:
                crossings += 1
        prev_side = s
    if limits[MIN_RADIUS] > 0 and kmax > 1 / limits[MIN_RADIUS] + 1e-8:
        return bad
    return (True, distance, ascent, descent, side_exp, grade_exp, curve, crossings, n)


@njit(cache=True)
def edge_dists(px, py, e_start, e_len):
    """Sub-step lengths per edge, aligned with px (entry base+i is sample i to i+1; the last is 0),
    computed exactly as _measure computes them."""
    out = np.zeros(len(px))
    for e in range(len(e_len)):
        base = e_start[e]
        for i in range(1, e_len[e]):
            ddx = px[base + i] - px[base + i - 1]
            ddy = py[base + i] - py[base + i - 1]
            out[base + i - 1] = math.sqrt(ddx * ddx + ddy * ddy)
    return out


@njit(cache=True, inline="always")
def _step_cost(distance, ascent, descent, side_exp, grade_exp, curve, crossings, weights):
    """Same terms, same order as terrain.objective_cost."""
    cost = distance
    cost += weights[W_GRADE] * grade_exp + weights[W_ASCENT] * ascent + weights[W_DESCENT] * descent
    cost += weights[W_SIDE] * side_exp + weights[W_CURVE] * curve + weights[W_CROSS] * crossings
    return cost


@njit(cache=True, inline="always")
def _is_steep(dz, d, limits):
    return (abs(dz) / d) * 100 > limits[SUSTAINED] + 1e-6


@njit(cache=True, inline="always")
def _advance(steep, recovery, is_steep, d, limits):
    """One sub-step of the conservative steep-run update, identical to terrain.advance_steep."""
    if is_steep:
        steep += d
        recovery = 0.
        if steep > limits[MAX_STEEP] + 1e-7:
            return steep, recovery, False
    elif steep:
        recovery += d
        if recovery + 1e-7 >= limits[RECOVERY]:
            steep = recovery = 0.
    return steep, recovery, True


@njit(cache=True)
def _build_cells(k, first, last, tiles, slots, tile, t_ok, t_cost, t_bits,
                 elevation, blocked, streams, gx, gy, dx, dy, corridor, use_corridor,
                 e_dr, e_dc, e_start, e_len, px, py, psin, pcos, pk, limits, weights, lidar):
    """Table entries of tiles[k]'s local cells first..last-1 (own scratch, so calls may run in parallel)."""
    rows, cols = elevation.shape
    n_edges = len(e_len)
    n_words = t_bits.shape[1]
    tile_cols = (cols + tile - 1) // tile
    buf = int(e_len.max())
    z = np.empty(buf)
    dist = np.empty(buf)
    wet = np.zeros(buf, np.bool_)
    nr_ = np.empty(buf, np.int64)
    nc_ = np.empty(buf, np.int64)
    tr, tc = tiles[k] // tile_cols, tiles[k] % tile_cols
    for local in range(first, last):
        r, c = tr * tile + local // tile, tc * tile + local % tile
        at = (slots[k] * tile * tile + local) * n_edges
        for e in range(n_edges):
            t_ok[at + e] = 0
            if r >= rows or c >= cols:
                continue
            nr, nc = r + e_dr[e], c + e_dc[e]
            if nr < 0 or nr >= rows or nc < 0 or nc >= cols or blocked[nr, nc]:
                continue
            ok, distance, ascent, descent, side_exp, grade_exp, curve, crossings, n = _measure(
                r, c, e, elevation, blocked, streams, gx, gy, dx, dy, corridor, use_corridor,
                e_start, e_len, px, py, psin, pcos, pk, limits, z, dist, wet, nr_, nc_, lidar)
            if not ok:
                continue
            # One word at a time (with one word, as before E5: a single store).
            word = 0
            bits = np.uint64(0)
            for i in range(n - 1):
                if (i >> 6) != word:
                    t_bits[at + e, word] = bits
                    word += 1
                    bits = np.uint64(0)
                if _is_steep(z[i + 1] - z[i], dist[i], limits):
                    bits |= np.uint64(1) << np.uint64(i & 63)
            t_bits[at + e, word] = bits
            for rest in range(word + 1, n_words):
                t_bits[at + e, rest] = 0
            t_ok[at + e] = 1
            t_cost[at + e] = _step_cost(distance, ascent, descent, side_exp, grade_exp, curve, crossings, weights)


@njit(cache=True, nogil=True)
def build_tiles_serial(tiles, slots, tile, t_ok, t_cost, t_bits,
                       elevation, blocked, streams, gx, gy, dx, dy, corridor, use_corridor,
                       e_dr, e_dc, e_start, e_len, px, py, psin, pcos, pk, limits, weights, lidar):
    """Fill the table slots for tiles (flat ids, row-major over tile_index) of tile x tile cells.

    Entry (slot * tile * tile + local row * tile + local col) * edges + e holds edge e from that
    cell: ok 0/1, the weighted cost and the steep bits (t_bits row: steep_words(e_len) words, sub-step j
    in word j // 64, bit j % 64), as astar_chunk's direct path computes them. Cells off the grid, edges whose target is off the grid or blocked, and edges _measure
    rejects (corridor included) get ok = 0.
    """
    for k in range(len(tiles)):
        _build_cells(k, 0, tile * tile, tiles, slots, tile, t_ok, t_cost, t_bits,
                     elevation, blocked, streams, gx, gy, dx, dy, corridor, use_corridor,
                     e_dr, e_dc, e_start, e_len, px, py, psin, pcos, pk, limits, weights, lidar)


@njit(parallel=True, cache=True, nogil=True)
def build_tiles(tiles, slots, tile, t_ok, t_cost, t_bits,
                elevation, blocked, streams, gx, gy, dx, dy, corridor, use_corridor,
                e_dr, e_dc, e_start, e_len, px, py, psin, pcos, pk, limits, weights, lidar):
    """build_tiles_serial on numba.get_num_threads() threads, one tile row per iteration; the same
    entries bit for bit (each entry is computed by the same code from the same inputs)."""
    for j in prange(len(tiles) * tile):
        row = j % tile
        _build_cells(j // tile, row * tile, (row + 1) * tile, tiles, slots, tile, t_ok, t_cost, t_bits,
                     elevation, blocked, streams, gx, gy, dx, dy, corridor, use_corridor,
                     e_dr, e_dc, e_start, e_len, px, py, psin, pcos, pk, limits, weights, lidar)


@njit(parallel=True, cache=True)
def _parallel_probe(n):
    total = 0
    for i in prange(n):
        total += i
    return total


@functools.cache
def threading_layer():
    """The threading layer parallel kernels run on (NUMBA_THREADING_LAYER, which aco_router/__init__.py
    defaults to "threadsafe": tbb, else omp), or None when none loads (tables are then built serially)."""
    try:
        _parallel_probe(2)
    except Exception:  # numba raises ValueError when no layer of the requested kind loads
        return None
    return numba.threading_layer()


@njit(cache=True, inline="always")
def lower_bound(distance, rise, w_grade, w_ascent, w_descent, max_grade_pct, minimum=0.):
    """Mirror of terrain.lower_bound."""
    h = abs(rise)
    gmax = (max_grade_pct + 1e-6) / 100
    length = max(distance, h / gmax) if gmax > 0 else distance
    if minimum > 0:
        return minimum*length*(1-1e-9)
    if w_grade > 0 and h > 0:
        length = max(length, h * math.sqrt(w_grade))
        value = length + w_grade * h * h / length
    else:
        value = length
    value += w_ascent * max(rise, 0.) + w_descent * max(-rise, 0.)
    return value * (1 - 1e-9)


@njit(cache=True, nogil=True)
def astar_chunk(budget, keys, gvals, pkeys, pedges, hf, hg, hk, hs, scalars,
                elevation, blocked, streams, gx, gy, dx, dy, corridor, use_corridor,
                h_start, h_count, e_dr, e_dc, e_nh, e_start, e_len, px, py, psin, pcos, pk,
                limits, weights, goal_r, goal_c, hweight, use_h, dims, max_edges, max_load,
                goal_h, goal_steep, goal_rec, visits, lidar, forbid, hfield, use_hfield,
                use_tables, tile, tile_index, t_ok, t_cost, t_bits, e_dist, pending, fkeys, fsr, fg, use_front, front_open):
    """Expand up to `budget` states. Returns a status code; scalars hold the running state.

    goal_h >= 0 accepts only goal arrivals with that heading; goal_steep >= 0 accepts only arrivals
    whose steep state is no worse than (goal_steep, goal_rec) for any continuation: outside a steep
    run, or no more steep distance with at least that recovery. Other goal-cell states are
    expanded like any node. visits counts
    expansions on a coarse grid of its own shape, for the live view; it never affects costs.
    forbid is a sorted array of (start cell * edge count + edge) keys of primitives the search may
    not use (search-only loop repair). With use_hfield the heuristic is the larger of lower_bound and
    hfield at the cell (screen.heuristic_field), which guides but is not proven admissible.
    With use_tables, edges from a cell are looked up in its tile's table (build_tiles_serial);
    when the heap top is about to be expanded and its tile is TILE_MISSING, the chunk stores the
    tile id in pending[0] and returns NEED_TILES without popping (a stale heap top is discarded first,
    as it would be after the pop, so no tile is built for it). TILE_DIRECT tiles are measured.
    GROW is returned before the hash table's load (states / slots) could pass max_load (search.TABLE_LOAD,
    or TABLE_LOAD_FULL once a doubling would not fit the memory limit), the heap could fill or (use_front)
    the front table's load could pass max_load (only while front_open: a frozen front keeps pruning by the
    entries it holds but records no more).
    Steep-state dominance: a steep-run state is skipped when another stored state of the same cell and
    heading allows every continuation it allows and is no dearer: the state (0, 0), always; with use_front
    also a state with no more steep distance and at least as much recovery (the order goal_state uses),
    looked up in a front of up to FRONT_K such states per (cell, heading) (fkeys, fsr: steep * n_rec + rec
    or -1, fg: its g as float32 rounded up), checked before pushing and again when popped. The steep-run
    update is monotone in that order, so a dominated state reaches the goal no cheaper by any route and
    the optimal cost is unchanged. scalars[PRUNED] counts the states use_front skipped.
    """
    rows, cols = elevation.shape
    z_goal = elevation[goal_r, goal_c]
    n_forbid = len(forbid)
    n_edges = len(e_dr)
    v_rows, v_cols = visits.shape
    width, n_heading, n_steep, n_rec = dims[0], dims[1], dims[2], dims[3]
    capacity = len(keys)
    buf = int(e_len.max())
    z = np.empty(buf)
    dist = np.empty(buf)
    wet = np.zeros(buf, np.bool_)
    nr_ = np.empty(buf, np.int64)
    nc_ = np.empty(buf, np.int64)
    best = scalars[BEST]
    heap_n = int(scalars[HEAP_N])
    count = int(scalars[COUNT])
    serial = int(scalars[SERIAL])
    expanded = int(scalars[EXPANDED])
    front_count = int(scalars[FRONT_COUNT])
    pruned = int(scalars[PRUNED])
    front_capacity = len(fkeys)
    status = RUNNING
    done = 0
    while done < budget:
        if heap_n == 0:
            status = EXHAUSTED
            break
        if count + max_edges > capacity * max_load or heap_n + max_edges > len(hf) or (
                use_front and front_open and front_count + max_edges > front_capacity * max_load):
            status = GROW
            break
        if use_tables and hf[0] < best:
            stale = gvals[find(keys, hk[0])] != hg[0]
            if not stale and use_front and _pruned(hk[0], hg[0], keys, gvals, fkeys, fsr, fg, n_steep, n_rec):
                stale = True
                pruned += 1
            if stale:
                _pop(hf, hg, hk, hs, heap_n)
                heap_n -= 1
                continue
            cell = hk[0] // (n_rec * n_steep * n_heading)
            tid_r, tid_c = (cell // width) // tile, (cell % width) // tile
            if tile_index[tid_r, tid_c] == TILE_MISSING:
                pending[0] = tid_r * tile_index.shape[1] + tid_c
                status = NEED_TILES
                break
        f, g, key = _pop(hf, hg, hk, hs, heap_n)
        heap_n -= 1
        if gvals[find(keys, key)] != g:
            continue
        if use_front and _pruned(key, g, keys, gvals, fkeys, fsr, fg, n_steep, n_rec):
            pruned += 1
            continue
        if hweight == 1.:
            scalars[LOWER] = f
        if f >= best:
            status = PROVED
            break
        rec = key % n_rec
        rest = key // n_rec
        steep0 = rest % n_steep
        rest //= n_steep
        heading = rest % n_heading
        rest //= n_heading
        c = rest % width
        r = rest // width
        expanded += 1
        done += 1
        visits[r * v_rows // rows, c * v_cols // cols] += 1
        improved = False
        tabled = False
        cell_at = 0
        if use_tables:
            t = tile_index[r // tile, c // tile]
            if t >= 0:
                tabled = True
                cell_at = (t * tile * tile + (r % tile) * tile + c % tile) * n_edges
        for e in range(h_start[heading], h_start[heading] + h_count[heading]):
            if n_forbid:
                fk = (r * cols + c) * n_edges + e
                at = np.searchsorted(forbid, fk)
                if at < n_forbid and forbid[at] == fk:
                    continue
            nr, nc = r + e_dr[e], c + e_dc[e]
            if nr < 0 or nr >= rows or nc < 0 or nc >= cols or blocked[nr, nc]:
                continue
            # Conservative steep-run update, identical to terrain.advance_steep.
            steep, recovery = float(steep0), float(rec)
            valid = True
            if tabled:
                slot = cell_at + e
                if t_ok[slot] == 0:
                    continue
                bits = np.uint64(0)
                base = e_start[e]
                for i in range(e_len[e] - 1):
                    if (i & 63) == 0:
                        bits = t_bits[slot, i >> 6]
                    steep, recovery, valid = _advance(steep, recovery, (bits >> np.uint64(i & 63)) & np.uint64(1),
                                                      e_dist[base + i], limits)
                    if not valid:
                        break
                cost = t_cost[slot]
            else:
                ok, distance, ascent, descent, side_exp, grade_exp, curve, crossings, n = _measure(
                    r, c, e, elevation, blocked, streams, gx, gy, dx, dy, corridor, use_corridor,
                    e_start, e_len, px, py, psin, pcos, pk, limits, z, dist, wet, nr_, nc_, lidar)
                if not ok:
                    continue
                for i in range(n - 1):
                    steep, recovery, valid = _advance(steep, recovery, _is_steep(z[i + 1] - z[i], dist[i], limits),
                                                      dist[i], limits)
                    if not valid:
                        break
                cost = _step_cost(distance, ascent, descent, side_exp, grade_exp, curve, crossings, weights)
            if not valid:
                continue
            rounded = math.ceil(max(0., steep - 1e-8))
            if rounded > limits[MAX_STEEP] + 1e-7:
                continue
            new_rec = math.floor(recovery + 1e-8)
            ng = g + cost
            base = ((nr * width + nc) * n_heading + e_nh[e]) * n_steep
            succ = (base + rounded) * n_rec + new_rec
            if rounded > 0:
                # Dominance: the same cell and heading outside a steep run (state 0, 0) allows every
                # continuation this state allows, so a no-dearer label there makes this one useless.
                free = find(keys, base * n_rec)
                if keys[free] != EMPTY and gvals[free] <= ng:
                    continue
                if use_front and _front_dominates(fkeys, fsr, fg, base // n_steep, rounded, new_rec, ng, n_rec,
                                                  rounded * n_rec + new_rec):
                    pruned += 1
                    continue
            slot = find(keys, succ)
            if keys[slot] != EMPTY and ng >= gvals[slot]:
                continue
            hval = 0.
            if use_h:
                hval = lower_bound(math.hypot((nr - goal_r) * dy, (nc - goal_c) * dx), z_goal - elevation[nr, nc],
                                   weights[W_GRADE], weights[W_ASCENT], weights[W_DESCENT], limits[MAX_GRADE], limits[7] if len(limits)>7 else 0.)
                if use_hfield:
                    hval = max(hval, hfield[nr, nc])
                hval *= hweight
            if ng + hval >= best:
                continue
            if keys[slot] == EMPTY:
                keys[slot] = succ
                count += 1
            gvals[slot] = ng
            pkeys[slot] = key
            pedges[slot] = e
            if use_front and front_open and rounded > 0:
                front_count += _front_insert(fkeys, fsr, fg, base // n_steep, rounded, new_rec, ng, n_rec)
            if nr == goal_r and nc == goal_c and (goal_h < 0 or e_nh[e] == goal_h) and (
                    goal_steep < 0 or rounded == 0 or (rounded <= goal_steep and new_rec >= goal_rec)):
                best = ng
                scalars[BEST_KEY] = succ
                improved = True
            else:
                _push(hf, hg, hk, hs, heap_n, ng + hval, ng, succ, serial)
                heap_n += 1
                serial += 1
        if improved:
            status = IMPROVED
            break
    scalars[BEST] = best
    scalars[HEAP_N] = heap_n
    scalars[COUNT] = count
    scalars[SERIAL] = serial
    scalars[EXPANDED] = expanded
    scalars[FRONT_COUNT] = front_count
    scalars[PRUNED] = pruned
    return status


# --- Screening: relaxed cost fields over cells (screen.py) --------------------------------
# The 16 lattice step offsets (row, col), in search.heading_index order.
DIRS16 = np.array([(0, 1), (1, 2), (1, 1), (2, 1), (1, 0), (2, -1), (1, -1), (1, -2),
                   (0, -1), (-1, -2), (-1, -1), (-2, -1), (-1, 0), (-2, 1), (-1, 1), (-1, 2)], np.int64)
SUM, MINIMAX = 0, 1


@njit(cache=True, inline="always")
def _heap_up(heap, pos, key, i):
    item = heap[i]
    while i > 0:
        up = (i - 1) // 2
        if key[heap[up]] <= key[item]:
            break
        heap[i] = heap[up]
        pos[heap[i]] = i
        i = up
    heap[i] = item
    pos[item] = i


@njit(cache=True, inline="always")
def _heap_down(heap, pos, key, i, n):
    item = heap[i]
    while True:
        child = 2 * i + 1
        if child >= n:
            break
        if child + 1 < n and key[heap[child + 1]] < key[heap[child]]:
            child += 1
        if key[heap[child]] >= key[item]:
            break
        heap[i] = heap[child]
        pos[heap[i]] = i
        i = child
    heap[i] = item
    pos[item] = i


@njit(cache=True, nogil=True)
def relaxed_field(elevation, blocked, streams, gx, gy, lidar, dx, dy, limits, weights,
                  e_start, e_len, px, py, psin, pcos, pk, sr, sc, reverse, mode, dist, parent):
    """Dijkstra over cells from (sr, sc): 16 straight steps (edge d goes DIRS16[d]), each measured by
    _measure exactly as the lattice measures a primitive, with no turn radius or steep-run rule.

    reverse=True measures each step towards the source (cost-to-go), so ascent, descent and
    stream entries are charged in travel direction. SUM accumulates objective costs, MINIMAX the
    largest sampled grade (pass a large grade limit). dist (inf where unreached) and parent
    (direction d: the next cell towards the source is cell - DIRS16[d]; -1 at the source) are
    filled in place.
    """
    rows, cols = elevation.shape
    n = rows * cols
    key = dist.ravel()
    flat_parent = parent.ravel()
    heap = np.empty(n, np.int64)
    pos = np.full(n, -1, np.int64)
    done = np.zeros(n, np.bool_)
    buf = int(e_len.max())
    z = np.empty(buf)
    step_d = np.empty(buf)
    wet = np.zeros(buf, np.bool_)
    nr_ = np.empty(buf, np.int64)
    nc_ = np.empty(buf, np.int64)
    corridor = np.ones((1, 1), np.bool_)
    src = sr * cols + sc
    key[src] = 0.
    heap[0] = src
    pos[src] = 0
    size = 1
    while size:
        u = heap[0]
        size -= 1
        if size:
            heap[0] = heap[size]
            pos[heap[0]] = 0
            _heap_down(heap, pos, key, 0, size)
        pos[u] = -1
        done[u] = True
        ur, uc = u // cols, u % cols
        for d in range(16):
            vr, vc = ur + DIRS16[d, 0], uc + DIRS16[d, 1]
            if vr < 0 or vr >= rows or vc < 0 or vc >= cols or blocked[vr, vc]:
                continue
            v = vr * cols + vc
            if done[v]:
                continue
            if reverse:
                fr, fc, e = vr, vc, (d + 8) % 16
            else:
                fr, fc, e = ur, uc, d
            ok, distance, ascent, descent, side_exp, grade_exp, curve, crossings, m = _measure(
                fr, fc, e, elevation, blocked, streams, gx, gy, dx, dy, corridor, False,
                e_start, e_len, px, py, psin, pcos, pk, limits, z, step_d, wet, nr_, nc_, lidar)
            if not ok:
                continue
            if mode == MINIMAX:
                step = 0.
                for i in range(m - 1):
                    step = max(step, abs(z[i + 1] - z[i]) / step_d[i])
                new = max(key[u], step)
            else:
                step = distance
                step += weights[W_GRADE] * grade_exp + weights[W_ASCENT] * ascent + weights[W_DESCENT] * descent
                step += weights[W_SIDE] * side_exp + weights[W_CROSS] * crossings
                new = key[u] + step
            if new < key[v]:
                key[v] = new
                flat_parent[v] = d
                if pos[v] < 0:
                    heap[size] = v
                    pos[v] = size
                    size += 1
                _heap_up(heap, pos, key, pos[v])


# --- Lattice field: exact cost-to-go without the steep rule (search.lattice_field) -----------
# lattice_field scalars: heap size, states popped, the last popped value.
LF_SIZE, LF_POPPED, LF_LAST = range(3)
# pos values besides a heap index.
LF_OUT, LF_DONE = -1, -2


@njit(cache=True, nogil=True)
def lattice_field(budget, max_cost, dist, heap, pos, scalars,
                  elevation, blocked, streams, gx, gy, dx, dy, corridor, use_corridor,
                  p_start, p_count, p_edge, e_src, e_dr, e_dc, e_start, e_len, px, py, psin, pcos, pk,
                  limits, weights, lidar, n_heading):
    """Pop up to `budget` states of a backward Dijkstra over (cell, heading) states (index cell * n_heading
    + heading) on the search's primitive library: dist[s] becomes the cheapest cost from state s to the
    sources (seeded by the caller with dist 0 and pushed). Each edge e into state (c', h') (p_edge of
    heading h' = e_nh[e]) leaves the state (c' - offset, e_src[e]) and is measured by _measure at that cell
    exactly as astar_chunk measures it (limits, turn radius, corridor), costed by _step_cost; only the
    steep-run rule is left out. Returns RUNNING (budget used), EXHAUSTED (heap empty) or PROVED (the next
    state costs more than max_cost). Every state not yet popped costs at least the heap top's dist.
    """
    rows, cols = elevation.shape
    buf = int(e_len.max())
    z = np.empty(buf)
    step_d = np.empty(buf)
    wet = np.zeros(buf, np.bool_)
    nr_ = np.empty(buf, np.int64)
    nc_ = np.empty(buf, np.int64)
    size = int(scalars[LF_SIZE])
    popped = int(scalars[LF_POPPED])
    status = RUNNING
    done = 0
    while done < budget:
        if size == 0:
            status = EXHAUSTED
            break
        u = heap[0]
        if dist[u] > max_cost:
            status = PROVED
            break
        size -= 1
        if size:
            heap[0] = heap[size]
            pos[heap[0]] = 0
            _heap_down(heap, pos, dist, 0, size)
        pos[u] = LF_DONE
        popped += 1
        done += 1
        scalars[LF_LAST] = dist[u]
        cell = u // n_heading
        h = u % n_heading
        ur, uc = cell // cols, cell % cols
        for k in range(p_start[h], p_start[h] + p_count[h]):
            e = p_edge[k]
            r, c = ur - e_dr[e], uc - e_dc[e]
            if r < 0 or r >= rows or c < 0 or c >= cols or blocked[r, c]:
                continue
            v = (r * cols + c) * n_heading + e_src[e]
            if pos[v] == LF_DONE:
                continue
            ok, distance, ascent, descent, side_exp, grade_exp, curve, crossings, m = _measure(
                r, c, e, elevation, blocked, streams, gx, gy, dx, dy, corridor, use_corridor,
                e_start, e_len, px, py, psin, pcos, pk, limits, z, step_d, wet, nr_, nc_, lidar)
            if not ok:
                continue
            new = dist[u] + _step_cost(distance, ascent, descent, side_exp, grade_exp, curve, crossings, weights)
            if new < dist[v]:
                dist[v] = new
                if pos[v] == LF_OUT:
                    heap[size] = v
                    pos[v] = size
                    size += 1
                _heap_up(heap, pos, dist, pos[v])
    scalars[LF_SIZE] = size
    scalars[LF_POPPED] = popped
    return status


# --- Reachability: does any lattice route join two states, ignoring costs and the steep rule (search.reachable) ---
# reach_flood scalars: heap size, states popped.
RF_SIZE, RF_POPPED = range(2)


@njit(cache=True, inline="always")
def _rf_up(hk, hs, i):
    k, s = hk[i], hs[i]
    while i > 0:
        up = (i - 1) // 2
        if hk[up] <= k:
            break
        hk[i], hs[i] = hk[up], hs[up]
        i = up
    hk[i], hs[i] = k, s


@njit(cache=True, inline="always")
def _rf_down(hk, hs, n):
    k, s = hk[0], hs[0]
    i = 0
    while True:
        child = 2 * i + 1
        if child >= n:
            break
        if child + 1 < n and hk[child + 1] < hk[child]:
            child += 1
        if hk[child] >= k:
            break
        hk[i], hs[i] = hk[child], hs[child]
        i = child
    hk[i], hs[i] = k, s


@njit(cache=True, nogil=True)
def reach_flood(budget, seen, hk, hs, scalars, elevation, blocked, streams, gx, gy, dx, dy, corridor, use_corridor,
                h_start, h_count, e_dr, e_dc, e_nh, e_start, e_len, px, py, psin, pcos, pk, limits, lidar, n_heading,
                goal_r, goal_c, goal_h, max_edges):
    """Pop up to `budget` states of a forward flood over (cell, heading) states (index cell * n_heading + heading)
    on the search's primitive library, nearest the goal first (hk: squared distance in metres). An edge is
    followed when astar_chunk would measure it as ok (target on the grid and open, _measure: limits, turn
    radius, corridor); costs and the steep-run rule are left out. seen marks every state pushed (the caller
    seeds the start states). Returns IMPROVED when a state at the goal cell (in goal_h, any heading when
    goal_h < 0) is reached, EXHAUSTED when no state is left (no lattice route joins them, even without the
    steep rule), GROW (before popping) when the heap (hk, hs) may not hold one more state's max_edges successors,
    else RUNNING."""
    rows, cols = elevation.shape
    buf = int(e_len.max())
    z = np.empty(buf)
    step_d = np.empty(buf)
    wet = np.zeros(buf, np.bool_)
    nr_ = np.empty(buf, np.int64)
    nc_ = np.empty(buf, np.int64)
    size = int(scalars[RF_SIZE])
    popped = int(scalars[RF_POPPED])
    status = RUNNING
    done = 0
    while done < budget:
        if size == 0:
            status = EXHAUSTED
            break
        if size + max_edges > len(hk):
            status = GROW
            break
        u = hs[0]
        size -= 1
        if size:
            hk[0], hs[0] = hk[size], hs[size]
            _rf_down(hk, hs, size)
        popped += 1
        done += 1
        cell = u // n_heading
        h = u % n_heading
        r, c = cell // cols, cell % cols
        found = False
        for e in range(h_start[h], h_start[h] + h_count[h]):
            nr, nc = r + e_dr[e], c + e_dc[e]
            if nr < 0 or nr >= rows or nc < 0 or nc >= cols or blocked[nr, nc]:
                continue
            v = (nr * cols + nc) * n_heading + e_nh[e]
            if seen[v]:
                continue
            ok, distance, ascent, descent, side_exp, grade_exp, curve, crossings, m = _measure(
                r, c, e, elevation, blocked, streams, gx, gy, dx, dy, corridor, use_corridor,
                e_start, e_len, px, py, psin, pcos, pk, limits, z, step_d, wet, nr_, nc_, lidar)
            if not ok:
                continue
            seen[v] = 1
            if nr == goal_r and nc == goal_c and (goal_h < 0 or e_nh[e] == goal_h):
                found = True
                break
            ddy, ddx = (nr - goal_r) * dy, (nc - goal_c) * dx
            hk[size], hs[size] = ddy * ddy + ddx * ddx, v
            size += 1
            _rf_up(hk, hs, size - 1)
        if found:
            status = IMPROVED
            break
    scalars[RF_SIZE] = size
    scalars[RF_POPPED] = popped
    return status
