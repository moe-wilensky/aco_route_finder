#include "least_effort/routing.hpp"

#include <stdexcept>

#include "least_effort/effort.hpp"

namespace least_effort {

Path reconstruct(const GridView& grid, const std::vector<std::int8_t>& next_dir, std::size_t source, std::size_t goal) {
    if (next_dir.size() != grid.size() || source >= grid.size() || goal >= grid.size())
        throw std::logic_error("reconstruct: arrays or cells do not match the grid");
    Path path;
    std::size_t cell = source;
    path.cells.push_back(cell);
    while (cell != goal) {
        if (path.cells.size() > grid.size()) throw std::logic_error("reconstruct: next_dir has a cycle");
        const int dir = next_dir[cell];
        const long row = static_cast<long>(cell / grid.cols), col = static_cast<long>(cell % grid.cols);
        if (dir < 0 || dir >= kDirections || !grid.inside(row + kDr[dir], col + kDc[dir]))
            throw std::logic_error("reconstruct: next_dir does not lead to the goal");
        path.length_m += step_length(grid, row, col, dir);
        cell = grid.index(row + kDr[dir], col + kDc[dir]);
        path.cells.push_back(cell);
    }
    return path;
}

}  // namespace least_effort
