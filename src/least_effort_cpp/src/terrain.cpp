#include "least_effort/terrain.hpp"

#include <cmath>

namespace least_effort {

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
