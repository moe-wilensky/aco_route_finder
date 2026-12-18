// Pedestrian network over caller-owned arrays, and the graph the search walks.
// Conventions match least_effort/contract.py (Network): nodes (V, 2) float64 in the grid's CRS, node_z (V,)
// float64 with NaN for missing heights, edges (E, 2) int32 node indices walked both ways, edge_surface (E,)
// int8 surface classes, edge_flags (E,) uint8 (kNetworkFlags), connectors (C, 3) int32 rows of
// (node, row, col): a movement between the node and the centre of that cell.
#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "least_effort/effort.hpp"
#include "least_effort/terrain.hpp"

namespace least_effort {

// Network.edge_flags bits: 1 bridge, 2 tunnel, 32 assumed bridge (the search treats them alike), 64 approach: a
// straight walk off the network joining a requested endpoint to its cell or a mapped line, costed with the
// off-network surface factor instead of its class's.
inline constexpr unsigned kApproach = 64u;
inline constexpr unsigned kNetworkFlags = 1u | 2u | 32u | kApproach;

struct NetworkView {
    const double* nodes = nullptr;
    const double* node_z = nullptr;
    std::size_t node_count = 0;
    const std::int32_t* edges = nullptr;
    const std::int8_t* edge_surface = nullptr;
    const std::uint8_t* edge_flags = nullptr;
    std::size_t edge_count = 0;
    const std::int32_t* connectors = nullptr;
    std::size_t connector_count = 0;
};

// A cell's next_dir holds 8 + k for its k-th connector: at most this many connectors per cell.
inline constexpr std::size_t kMaxCellConnectors = 127 - kDirections;

// The network as search states: vertices with CSR adjacency (costs both ways) and connectors sorted by
// cell, found through a per-cell bitset and binary search (no array the size of the grid but the bitset).
// Costs use the effort parameters given at construction. An empty Graph has no vertices and no memory.
struct Graph {
    Graph() = default;
    // Throws std::invalid_argument for indices outside the grid or the nodes, unknown surface classes or
    // flags, missing surface factors, or more than kMaxCellConnectors connectors on a cell.
    Graph(const GridView& grid, const NetworkView& network, const EffortParams& params);

    // An upper bound on the bytes building a Graph of `network` on `grid` holds at once: its arrays and the
    // build's own (0 for an empty network).
    static std::size_t estimate_bytes(const GridView& grid, const NetworkView& network);
    // Whether the graph may serve a search on `grid`: built on a grid of the same shape, cell size and
    // origin, or default-constructed (no network).
    bool built_on(const GridView& grid) const;

    std::size_t vertices() const { return node_count; }
    std::size_t bytes() const;
    bool has_connectors(std::size_t cell) const {
        return !cell_bits.empty() && ((cell_bits[cell >> 6] >> (cell & 63)) & 1U);
    }
    // Connector indices [first, last) of a cell, by binary search.
    std::pair<std::size_t, std::size_t> cell_connectors(std::size_t cell) const;
    double x(std::size_t v) const { return nodes[2 * v]; }
    double y(std::size_t v) const { return nodes[2 * v + 1]; }
    double z(std::size_t v) const { return node_z[v]; }

    const double* nodes = nullptr;
    const double* node_z = nullptr;
    std::size_t node_count = 0;
    bool has_grid = false;  // built on a grid (not default-constructed): its geometry follows
    std::size_t grid_rows = 0, grid_cols = 0;
    double grid_cell_m = 0.0, grid_origin_x = 0.0, grid_origin_y = 0.0;

    // Adjacency of vertex v: entries [offsets[v], offsets[v + 1]) in edge order; target vertex, edge
    // index, effort v -> target (out_cost) and target -> v (in_cost), 3D length.
    std::vector<std::int64_t> offsets;
    std::vector<std::int32_t> target;
    std::vector<std::int32_t> edge;
    std::vector<double> out_cost;
    std::vector<double> in_cost;
    std::vector<double> length_m;

    // Connectors sorted by (cell, node): cell index, node, rank k among the cell's connectors, effort node
    // -> cell centre (to_cell) and centre -> node (to_node), 3D length.
    std::vector<std::int64_t> conn_cell;
    std::vector<std::int32_t> conn_node;
    std::vector<std::int8_t> conn_rank;
    std::vector<double> to_cell;
    std::vector<double> to_node;
    std::vector<double> conn_length_m;
    std::vector<std::uint64_t> cell_bits;
    // Connectors of vertex v: conn_of[node_conn[v] .. node_conn[v + 1]).
    std::vector<std::int64_t> node_conn;
    std::vector<std::int32_t> conn_of;
};

}  // namespace least_effort
