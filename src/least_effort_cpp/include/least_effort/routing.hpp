// Path reconstruction from a reverse search's next_dir and next_state.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "least_effort/network.hpp"
#include "least_effort/search.hpp"
#include "least_effort/terrain.hpp"

namespace least_effort {

struct Path {
    std::vector<std::size_t> states;   // source first, goal last: cells [0, N), vertices N + v
    std::vector<double> dist;          // the search's effort from each state to the goal
    std::vector<double> cumulative_m;  // 3D length from the source to each state
    std::vector<std::int64_t> edges;   // per movement: the network edge walked, -1 for a step or connector
    double length_m = 0.0;             // 3D
};

// Follows next_dir and next_state from source to goal (states: cells [0, N), vertices N + v). Between two
// vertices the cheapest of the edges joining them in the walked direction is taken (the lowest index on ties),
// the one the search's dist rests on. Throws std::logic_error if the moves do not lead there (a state without
// a move, a step off the grid, a move the graph does not hold or a cycle).
Path reconstruct(const GridView& grid, const Graph& graph, const std::vector<double>& dist,
                 const std::vector<std::int8_t>& next_dir, const std::vector<std::int64_t>& next_state,
                 std::size_t source, std::size_t goal);

inline Path reconstruct(const GridView& grid, const Graph& graph, const SearchResult& search, std::size_t source,
                        std::size_t goal) {
    return reconstruct(grid, graph, search.dist, search.next_dir, search.next_state, source, goal);
}

}  // namespace least_effort
