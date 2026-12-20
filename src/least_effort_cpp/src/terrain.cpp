#include "least_effort/terrain.hpp"

#include <cmath>

namespace least_effort {

bool GridView::standable(long row, long col) const {
    if (!inside(row, col)) return false;
    const std::size_t i = index(row, col);
    return !closed(i) && !std::isnan(elevation[i]);
}

bool GridView::lacks_elevation(long row, long col) const {
    if (!inside(row, col)) return false;
    const std::size_t i = index(row, col);
    return !closed(i) && std::isnan(elevation[i]);
}

namespace {

// Corner cells are inside the grid whenever both ends are.
bool corner_barrier(const GridView& grid, long row, long col, int dir) {
    const long r = row + kDr[dir], c = col + kDc[dir];
    return kDr[dir] != 0 && kDc[dir] != 0 &&
           (grid.mask[grid.index(row, c)] == kBarrier || grid.mask[grid.index(r, col)] == kBarrier);
}

}  // namespace

bool step_open(const GridView& grid, long row, long col, int dir) {
    const long r = row + kDr[dir], c = col + kDc[dir];
    if (!grid.standable(row, col) || !grid.standable(r, c)) return false;
    if (grid.step_flagged(row, col, dir)) return false;
    if (dir < 8) return !corner_barrier(grid, row, col, dir);
    for (int i : {0, 1}) {
        const auto j = grid.interior(row, col, dir, i);
        if (grid.closed(j) || std::isnan(grid.elevation[j])) return false;
    }
    return true;
}

bool step_needs_elevation(const GridView& grid, long row, long col, int dir) {
    const long r = row + kDr[dir], c = col + kDc[dir];
    const auto usable = [&](long rr, long cc) { return grid.standable(rr, cc) || grid.lacks_elevation(rr, cc); };
    if (!usable(row, col) || !usable(r, c)) return false;
    if (grid.step_flagged(row, col, dir)) return false;
    if (dir >= 8) {
        for (int i : {0, 1})
            if (grid.closed(grid.interior(row, col, dir, i))) return false;
        return !step_open(grid, row, col, dir);
    }
    if (grid.standable(row, col) && grid.standable(r, c)) return false;
    return !corner_barrier(grid, row, col, dir);
}

Checksum checksum(const GridView& grid) {
    Checksum out;
    out.rows = grid.rows;
    out.cols = grid.cols;
    for (std::size_t i = 0; i < grid.size(); ++i) {
        const float z = grid.elevation[i];
        if (std::isnan(z)) {
            ++out.nan_count;
        } else {
            out.finite_sum += z;
        }
        if (grid.mask[i] == kBarrier) ++out.barrier_count;
        if (grid.mask[i] == kUnknown) ++out.unknown_count;
    }
    return out;
}

}  // namespace least_effort
