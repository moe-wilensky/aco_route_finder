#include "least_effort/network.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <tuple>
#include <stdexcept>

namespace least_effort {

namespace {

template <class T>
std::size_t vector_bytes(const std::vector<T>& v) {
    return v.size() * sizeof(T);
}

}  // namespace

Graph::Graph(const GridView& grid, const NetworkView& network, const EffortParams& params)
    : nodes(network.nodes), node_z(network.node_z), node_count(network.node_count), has_grid(true),
      grid_rows(grid.rows), grid_cols(grid.cols), grid_cell_m(grid.cell_m), grid_origin_x(grid.origin_x),
      grid_origin_y(grid.origin_y) {
    const std::size_t V = network.node_count, E = network.edge_count, C = network.connector_count;
    if (E && params.surface_factors.size() != static_cast<std::size_t>(kSurfaceClasses))
        throw std::invalid_argument("network edges need one surface factor per class");
    const auto node = [&](std::int64_t v) {
        if (v < 0 || static_cast<std::size_t>(v) >= V) throw std::invalid_argument("network index outside the nodes");
        return static_cast<std::size_t>(v);
    };

    // Adjacency: each edge in both directions, entries of a vertex in edge order (counting sort).
    if (V) offsets.assign(V + 1, 0);
    for (std::size_t e = 0; e < E; ++e) {
        const std::size_t a = node(network.edges[2 * e]), b = node(network.edges[2 * e + 1]);
        if (a == b) throw std::invalid_argument("a network edge joins a node to itself");
        if (network.edge_surface[e] < 0 || network.edge_surface[e] >= kSurfaceClasses)
            throw std::invalid_argument("unknown network surface class");
        if (network.edge_flags[e] & ~kNetworkFlags) throw std::invalid_argument("unknown network edge flags");
        ++offsets[a + 1];
        ++offsets[b + 1];
    }
    if (V) std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
    target.resize(2 * E);
    edge.resize(2 * E);
    out_cost.resize(2 * E);
    in_cost.resize(2 * E);
    length_m.resize(2 * E);
    std::vector<std::int64_t> fill(offsets.begin(), offsets.empty() ? offsets.begin() : offsets.end() - 1);
    for (std::size_t e = 0; e < E; ++e) {
        const std::size_t a = network.edges[2 * e], b = network.edges[2 * e + 1];
        const double horizontal = std::hypot(x(b) - x(a), y(b) - y(a));
        const bool approach = network.edge_flags[e] & kApproach;
        const double forward = network_edge_effort(params, horizontal, z(a), z(b), network.edge_surface[e], approach);
        const double backward = network_edge_effort(params, horizontal, z(b), z(a), network.edge_surface[e], approach);
        const double length = std::hypot(horizontal, z(b) - z(a));
        for (const auto& [from, to, out, in] : {std::tuple{a, b, forward, backward}, std::tuple{b, a, backward, forward}}) {
            const auto k = static_cast<std::size_t>(fill[from]++);
            target[k] = static_cast<std::int32_t>(to);
            edge[k] = static_cast<std::int32_t>(e);
            out_cost[k] = out;
            in_cost[k] = in;
            length_m[k] = length;
        }
    }

    // Connectors sorted by (cell, node).
    std::vector<std::size_t> order(C);
    std::vector<std::int64_t> cells(C);
    for (std::size_t c = 0; c < C; ++c) {
        const long row = network.connectors[3 * c + 1], col = network.connectors[3 * c + 2];
        node(network.connectors[3 * c]);
        if (!grid.inside(row, col)) throw std::invalid_argument("a connector's cell lies outside the grid");
        cells[c] = static_cast<std::int64_t>(grid.index(row, col));
    }
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::sort(order.begin(), order.end(), [&](std::size_t i, std::size_t j) {
        return std::pair{cells[i], network.connectors[3 * i]} < std::pair{cells[j], network.connectors[3 * j]};
    });
    conn_cell.resize(C);
    conn_node.resize(C);
    conn_rank.resize(C);
    to_cell.resize(C);
    to_node.resize(C);
    conn_length_m.resize(C);
    if (C) cell_bits.assign((grid.size() + 63) / 64, 0);
    if (V) node_conn.assign(V + 1, 0);
    std::size_t rank = 0;
    for (std::size_t k = 0; k < C; ++k) {
        const std::size_t c = order[k];
        const std::size_t v = network.connectors[3 * c];
        const long row = network.connectors[3 * c + 1], col = network.connectors[3 * c + 2];
        rank = (k && cells[order[k - 1]] == cells[c]) ? rank + 1 : 0;
        if (rank >= kMaxCellConnectors - (grid.directions - kDirections)) throw std::invalid_argument("too many connectors on one cell");
        conn_cell[k] = cells[c];
        conn_node[k] = static_cast<std::int32_t>(v);
        conn_rank[k] = static_cast<std::int8_t>(rank);
        to_cell[k] = connector_effort(grid, params, row, col, x(v), y(v), z(v), true);
        to_node[k] = connector_effort(grid, params, row, col, x(v), y(v), z(v), false);
        conn_length_m[k] = connector_length(grid, row, col, x(v), y(v), z(v));
        cell_bits[cells[c] >> 6] |= std::uint64_t{1} << (cells[c] & 63);
        ++node_conn[v + 1];
    }
    if (V) std::partial_sum(node_conn.begin(), node_conn.end(), node_conn.begin());
    conn_of.resize(C);
    std::vector<std::int64_t> next(node_conn.begin(), node_conn.empty() ? node_conn.begin() : node_conn.end() - 1);
    for (std::size_t k = 0; k < C; ++k) conn_of[next[conn_node[k]]++] = static_cast<std::int32_t>(k);
}

std::pair<std::size_t, std::size_t> Graph::cell_connectors(std::size_t cell) const {
    const auto cell_index = static_cast<std::int64_t>(cell);
    const auto [first, last] = std::equal_range(conn_cell.begin(), conn_cell.end(), cell_index);
    return {static_cast<std::size_t>(first - conn_cell.begin()), static_cast<std::size_t>(last - conn_cell.begin())};
}

std::size_t Graph::estimate_bytes(const GridView& grid, const NetworkView& network) {
    const std::size_t V = network.node_count, E = network.edge_count, C = network.connector_count;
    const std::size_t per_node = V ? 2 * sizeof(std::int64_t) : 0;  // offsets and node_conn: V + 1 entries each
    const std::size_t arrays = per_node * (V + 1) +
                               2 * E * (2 * sizeof(std::int32_t) + 3 * sizeof(double)) +  // adjacency
                               C * (sizeof(std::int64_t) + 2 * sizeof(std::int32_t) + sizeof(std::int8_t) +
                                    3 * sizeof(double)) +                               // connectors, conn_of
                               (C ? (grid.size() + 63) / 64 * sizeof(std::uint64_t) : 0);  // cell_bits
    // The build's own: fill and next (V each), order and cells (C each), all alive until it ends.
    return arrays + 2 * V * sizeof(std::int64_t) + C * (sizeof(std::size_t) + sizeof(std::int64_t));
}

bool Graph::built_on(const GridView& grid) const {
    return !has_grid || (grid_rows == grid.rows && grid_cols == grid.cols && grid_cell_m == grid.cell_m &&
                         grid_origin_x == grid.origin_x && grid_origin_y == grid.origin_y);
}

std::size_t Graph::bytes() const {
    return vector_bytes(offsets) + vector_bytes(target) + vector_bytes(edge) + vector_bytes(out_cost) +
           vector_bytes(in_cost) + vector_bytes(length_m) + vector_bytes(conn_cell) + vector_bytes(conn_node) +
           vector_bytes(conn_rank) + vector_bytes(to_cell) + vector_bytes(to_node) + vector_bytes(conn_length_m) +
           vector_bytes(cell_bits) + vector_bytes(node_conn) + vector_bytes(conn_of);
}

}  // namespace least_effort
