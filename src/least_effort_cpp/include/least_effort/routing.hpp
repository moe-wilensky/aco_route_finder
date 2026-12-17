// Reconstruction from J1 successor links or J2 predecessor links.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "least_effort/network.hpp"
#include "least_effort/search.hpp"
#include "least_effort/terrain.hpp"

namespace least_effort {

class SearchCore;

// With forward=true, pass the destination as source and kNoCell as goal.
// Follow predecessors to the root, then reverse the path into walking order.
// Otherwise follows next_dir and next_state from source to goal (states: cells [0, N), vertices N + v). Between two
// vertices the cheapest of the edges joining them in the walked direction is taken (the lowest index on ties),
// the one the search's dist rests on. Throws std::logic_error if the moves do not lead there (a state without
// a move, a step off the grid, a move the graph does not hold or a cycle).
Path reconstruct(const GridView& grid, const Graph& graph, const std::vector<double>& dist,
                 const std::vector<std::int8_t>& next_dir, const std::vector<std::int64_t>& next_state,
                 std::size_t source, std::size_t goal, bool forward = false, SearchCore* budget = nullptr);

inline Path reconstruct(const GridView& grid, const Graph& graph, const SearchResult& search, std::size_t source,
                        std::size_t goal) {
    return reconstruct(grid, graph, search.dist, search.next_dir, search.next_state, source, goal);
}

}  // namespace least_effort
