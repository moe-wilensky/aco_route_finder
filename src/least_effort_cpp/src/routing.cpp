#include "least_effort/routing.hpp"

#include <algorithm>
#include <stdexcept>

#include "least_effort/effort.hpp"
#include "least_effort/core.hpp"

namespace least_effort {

Path reconstruct(const GridView& grid, const Graph& graph, const std::vector<double>& dist,
                 const std::vector<std::int8_t>& next_dir, const std::vector<std::int64_t>& next_state,
                 std::size_t source, std::size_t goal, bool forward, SearchCore* budget) {
    const std::size_t n = grid.size(), states = n + graph.vertices();
    if (next_dir.size() != n || next_state.size() != graph.vertices() || dist.size() != states || source >= states ||
        (!forward && goal >= states))
        throw std::logic_error("reconstruct: arrays or states do not match the grid and graph");
    Path path;
    const auto reserve_state = [&] {
        if (!budget) return;
        budget->path_room(path.states);
        budget->path_room(path.dist);
        budget->path_room(path.cumulative_m);
        if (!path.states.empty()) budget->path_room(path.edges);
    };
    std::size_t state = source;
    reserve_state();
    path.states.push_back(state);
    path.dist.push_back(dist[state]);
    path.cumulative_m.push_back(0.0);
    const auto& costs = forward ? graph.in_cost : graph.out_cost;
    while (state != goal) {
        // A forward predecessor chain ends at the cheapest surviving seed.
        if (forward && (state < n ? next_dir[state] < 0 : next_state[state - n] < 0)) break;
        if (path.states.size() > states) throw std::logic_error("reconstruct: the moves have a cycle");
        std::size_t next;
        double length;
        std::int64_t edge = -1;
        if (state < n) {
            const int dir = next_dir[state];
            const long row = static_cast<long>(state / grid.cols), col = static_cast<long>(state % grid.cols);
            if (dir >= 0 && dir < grid.directions) {
                if (!grid.inside(row + kDr[dir], col + kDc[dir]))
                    throw std::logic_error("reconstruct: next_dir leaves the grid");
                length = step_length(grid, row, col, dir);
                next = grid.index(row + kDr[dir], col + kDc[dir]);
            } else {
                const auto [first, last] = graph.cell_connectors(state);
                const std::size_t k = first + static_cast<std::size_t>(dir - grid.directions);
                if (dir < grid.directions || k >= last) throw std::logic_error("reconstruct: next_dir does not lead to the goal");
                length = graph.conn_length_m[k];
                next = n + static_cast<std::size_t>(graph.conn_node[k]);
            }
        } else {
            const std::size_t v = state - n;
            const std::int64_t to = next_state[v];
            if (to < 0 || static_cast<std::size_t>(to) >= states)
                throw std::logic_error("reconstruct: next_state does not lead to the goal");
            next = static_cast<std::size_t>(to);
            std::int64_t found = -1;
            if (next < n) {  // a connector of v to that cell
                for (auto i = graph.node_conn[v]; i < graph.node_conn[v + 1] && found < 0; ++i)
                    if (graph.conn_cell[graph.conn_of[i]] == static_cast<std::int64_t>(next)) found = graph.conn_of[i];
                if (found < 0) throw std::logic_error("reconstruct: next_state names a cell without a connector");
                length = graph.conn_length_m[found];
            } else {  // the cheapest edge to that vertex
                for (auto k = graph.offsets[v]; k < graph.offsets[v + 1]; ++k)
                    if (static_cast<std::size_t>(graph.target[k]) == next - n &&
                        (found < 0 || costs[k] < costs[found]))
                        found = k;
                if (found < 0) throw std::logic_error("reconstruct: next_state names a vertex without an edge");
                length = graph.length_m[found];
                edge = graph.edge[found];
            }
        }
        path.length_m += length;
        state = next;
        reserve_state();
        path.states.push_back(state);
        path.dist.push_back(dist[state]);
        path.cumulative_m.push_back(path.length_m);
        path.edges.push_back(edge);
    }
    if (forward) {
        const double total = dist[source];
        std::reverse(path.states.begin(), path.states.end());
        std::reverse(path.edges.begin(), path.edges.end());
        std::reverse(path.dist.begin(), path.dist.end());
        std::reverse(path.cumulative_m.begin(), path.cumulative_m.end());
        for (double& d : path.dist) d = total - d;
        for (double& m : path.cumulative_m) m = path.length_m - m;
    }
    return path;
}

}  // namespace least_effort
