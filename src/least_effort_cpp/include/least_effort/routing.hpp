// Path reconstruction from a reverse search's next_dir.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "least_effort/terrain.hpp"

namespace least_effort {

struct Path {
    std::vector<std::size_t> cells;  // source first, goal last
    double length_m = 0.0;           // 3D
};

// Follows next_dir from source to goal. Throws std::logic_error if the directions do not lead there
// (a cell without a direction, a step off the grid or a cycle).
Path reconstruct(const GridView& grid, const std::vector<std::int8_t>& next_dir, std::size_t source, std::size_t goal);

}  // namespace least_effort
