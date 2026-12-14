// Driving: a forward search from the car's start over the directed vehicle network.
// Conventions match least_effort/contract.py (VehicleNetwork, DriveParams): nodes (V, 2) float64, edges (E, 2)
// int32 (from, to), length_m (E,) horizontal metres, edge_class / edge_surface (E,) int8 indices into the
// speed table (classes x surfaces, km/h, row-major) and the per-surface effort fractions, edge_flags (E,) uint8.
// An edge takes length_m * 0.06 / speed minutes and minutes * effort equivalent minutes of effort.
//
// Without caps the search is Dijkstra on effort. With caps (driving minutes and/or metres) it is label-setting
// with a Pareto front per vertex over effort and each capped resource: a label is dropped only when another at
// its vertex is no dearer, uses no more of every capped resource and, on equal effort, comes no later in
// (minutes, metres) order (identical labels merge, the first kept);
// labels beyond a cap are never made. Resources are summed along the path in float64, in path order.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "least_effort/search.hpp"

namespace least_effort {

// VehicleNetwork.edge_flags bits the search reads.
inline constexpr std::uint8_t kRoadUncertain = 4;

struct VehicleView {
    const double* nodes = nullptr;
    std::size_t node_count = 0;
    const std::int32_t* edges = nullptr;
    const double* length_m = nullptr;
    const std::int8_t* edge_class = nullptr;
    const std::int8_t* edge_surface = nullptr;
    const std::uint8_t* edge_flags = nullptr;
    std::size_t edge_count = 0;
};

struct DriveParams {
    std::vector<double> speed_kmh;  // classes x surfaces, row-major
    std::size_t classes = 0, surfaces = 0;
    std::vector<double> effort;  // per surface
    // Throws std::invalid_argument unless the table's shape matches, speeds are positive and finite and effort
    // fractions finite and not negative.
    void check() const;
};

// kPrimary uses every edge; kConservative none flagged kRoadUncertain.
enum class Policy { kPrimary, kConservative };

struct DriveCaps {
    double max_minutes = 0.0;  // 0: none
    double max_metres = 0.0;   // 0: none
};

double drive_minutes(double length_m, double speed_kmh);

// The directed graph: out-edges of each vertex in edge order, with their minutes, effort and metres.
struct DriveGraph {
    DriveGraph() = default;
    // Throws std::invalid_argument for vertex indices outside the nodes, classes or surfaces outside the
    // table, or lengths that are negative or not finite.
    DriveGraph(const VehicleView& vehicle, const DriveParams& params);
    static std::size_t estimate_bytes(const VehicleView& vehicle);
    std::size_t vertices() const { return node_count; }
    std::size_t bytes() const;

    std::size_t node_count = 0;
    std::vector<std::int64_t> offsets;  // out-edges of v: [offsets[v], offsets[v + 1])
    std::vector<std::int32_t> target;
    std::vector<std::int32_t> edge;
    std::vector<double> cost;
    std::vector<double> minutes;
    std::vector<double> metres;
    std::vector<std::uint8_t> flags;
};

struct DriveLabel {
    double cost, minutes, metres;
    std::int64_t vertex;
    std::int64_t parent;  // label index; -1 at the start
    std::int32_t edge;    // the edge from the parent's vertex; -1 at the start
};

struct DriveResult {
    Status status = Status::kOptimal;  // kOptimal: every vertex's cheapest feasible arrival is proven
    const char* limit = "";            // kLimit: "time", "expansions" or "memory"
    const char* limit_phase = "";      // kLimit: "drive"
    std::size_t expanded = 0;          // labels settled
    std::size_t peak_bytes = 0;        // graph + per-vertex arrays + labels + fronts + heap (both buffers while
                                       // the label or heap buffer doubles)
    double runtime_s = 0.0;
    // Per vertex: the cheapest feasible arrival (the first label settled there; heap order effort, minutes,
    // metres, vertex, label); infinite and -1 where none is.
    std::vector<double> cost, minutes, metres;
    std::vector<std::int64_t> label;
    std::vector<DriveLabel> labels;
};

// Builds the graph within the limits (time counted from the build's start; refused before building when
// DriveGraph::estimate_bytes passes the memory limit) and searches from `start`. Throws std::invalid_argument
// for a start outside the nodes, a negative or non-finite cap, or what DriveGraph and DriveParams refuse.
DriveResult drive(const VehicleView& vehicle, const DriveParams& params, std::size_t start, Policy policy,
                  const DriveCaps& caps, Limits limits);

// The edges of the cheapest feasible arrival at `vertex`, from the start; empty at the start or where none is.
std::vector<std::int32_t> drive_path(const DriveResult& result, std::size_t vertex);

}  // namespace least_effort
