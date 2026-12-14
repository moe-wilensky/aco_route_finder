#include "least_effort/terrain.hpp"

#include <cmath>

namespace least_effort {

bool GridView::standable(long row, long col) const {
    if (!inside(row, col)) return false;
    const std::size_t i = index(row, col);
    return mask[i] != kBarrier && !std::isnan(elevation[i]);
}

bool step_open(const GridView& grid, long row, long col, int dir) {
    const long r = row + kDr[dir], c = col + kDc[dir];
    if (!grid.standable(row, col) || !grid.standable(r, c)) return false;
    if (kDr[dir] != 0 && kDc[dir] != 0) {
        // Corner cells are inside the grid whenever both ends are.
        if (grid.mask[grid.index(row, c)] == kBarrier || grid.mask[grid.index(r, col)] == kBarrier) return false;
    }
    return true;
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
