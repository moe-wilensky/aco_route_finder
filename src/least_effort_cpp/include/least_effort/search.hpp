// Reverse Dijkstra over the implicit 8-neighbour grid graph plus an optional network (Graph): from the
// goal g over reversed edges, so settling v relaxes every u with an open movement u -> v, charging that
// movement's cost (u -> v). States are the cells [0, N) and then the network's vertices [N, N + V).
// Settling a cell relaxes its 8 neighbours and the vertices of its connectors; settling a vertex its
// adjacent vertices and its connectors' cells. dist[u] is then the least effort from u to g; a cell's
// next_dir is its first movement towards g (0-7 a direction, 8 + k its k-th connector) and a vertex's
// next_state the state it moves to.
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

#include "least_effort/effort.hpp"
#include "least_effort/network.hpp"
#include "least_effort/terrain.hpp"

namespace least_effort {

inline constexpr std::size_t kNoCell = std::numeric_limits<std::size_t>::max();
// A network vertex within this distance (metres) of the grid's outer boundary lies on it: a mapped line
// leaves the grid there (network.build clips lines at the boundary).
inline constexpr double kBoundaryM = 1e-6;

// kOptimal: the source was settled (or, without a source, every state that can reach g was);
// kExhausted: the source cannot reach g, whatever elevation the cells lacking it had;
// kIncompleteCoverage: the source cannot reach g as loaded, but could if what lacks elevation were
// passable (movements closed only by missing elevation taken as open: cell steps, step_needs_elevation,
// network edges at a node without a height, connectors at such a node or a cell without elevation);
// kLimit: stopped by time, expansions or memory first.
enum class Status { kOptimal, kExhausted, kIncompleteCoverage, kLimit };

const char* status_name(Status status);

struct Limits {
    double time_limit_s = std::numeric_limits<double>::infinity();
    std::size_t max_expansions = 0;      // 0: none
    std::size_t memory_limit_bytes = 0;  // 0: none; covers the graph, dist, next_dir, next_state and the heap
                                         // (both buffers while it grows)
    // When the time limit and runtime_s count from (walk: before the graph is built); unset: the search's start.
    std::optional<std::chrono::steady_clock::time_point> started;
};

struct SearchResult {
    Status status = Status::kExhausted;
    const char* limit = "";  // "time", "expansions" or "memory" when status is kLimit
    const char* limit_phase = "";  // kLimit: "graph" (walk: building the network graph), "search", or
                                   // "coverage" when the flood stopped (the graph as loaded has no walk)
    double cost = std::numeric_limits<double>::infinity();  // dist[source]; infinite unless kOptimal
    std::size_t expanded = 0;    // states settled
    std::size_t peak_bytes = 0;  // graph + dist + next_dir + next_state + the heap at its largest (both buffers
                                 // while it grows); walk: at least Graph::estimate_bytes (its build)
    double runtime_s = 0.0;
    // Coverage of a proven walk (kOptimal; both false otherwise and when source = goal, which nothing beats),
    // over the states settled (all with dist <= cost), with L(s, x) = the horizontal distance from the
    // source's centre to x times min_effort_per_m (params.surface_factors empty: no network, so the
    // off-network factor alone).
    // elevation_gap: a settled state v borders a movement closed only by missing elevation from w (a cell
    // without elevation or a node without a height) with dist[v] + L(s, w) < cost;
    bool elevation_gap = false;
    // grid_edge: a settled cell e on the grid's edge has dist[e] + L(s, e) - cell_m * bound < cost, or a
    // settled vertex v on the grid's boundary (kBoundaryM) has dist[v] + L(s, v) < cost (a walk leaving the
    // grid might be cheaper).
    bool grid_edge = false;
    // kExhausted only: the states that can reach g include an edge state (a cell in the grid's outer rows or
    // columns, or a vertex on its boundary), and so do the states the source reaches over open movements and
    // those closed only by missing elevation: a walk leaving the grid might join them.
    bool edge_join = false;
    std::vector<double> dist;             // per state
    std::vector<std::int8_t> next_dir;    // per cell; -1: none; kFromSource: reached by the source-side check
    std::vector<std::int64_t> next_state; // per vertex; -1: none; kFromSourceState as kFromSource
};

inline constexpr std::int8_t kFromSource = -2;
inline constexpr std::int64_t kFromSourceState = -2;

// source = kNoCell searches until the heap is empty. Throws std::invalid_argument for cells outside
// the grid, parameters outside the contract or a graph built on another grid. A barrier source or goal is kExhausted. When the heap
// empties with g's region bordering a movement closed only by missing elevation (or g lacking it), a
// flood from the source (no costs; such movements passable) decides between the two; it stops on
// reaching g's region, shares the time and memory limits but not max_expansions, and a stop during it is
// kLimit with limit_phase "coverage". When no gap joins them but g's region and the source's flood both
// hold an edge state, edge_join is set (the flood runs for that too, stopping at the first edge state when
// g's region borders no missing elevation). graph: the network built with the same params on the same grid
// (nullptr or a default Graph: none). judge_edge false (a fixed area: the walk may not leave the grid): no
// grid_edge or edge_join, and no flood for them.
SearchResult reverse_dijkstra(const GridView& grid, const EffortParams& params, std::size_t source,
                              std::size_t goal, const Limits& limits, const Graph* graph = nullptr,
                              bool judge_edge = true);

// The walk with a network: builds `graph` from `network` within the limits (refused before building when
// Graph::estimate_bytes passes the memory limit; a build past the time limit stops; both kLimit with
// limit_phase "graph"), then reverse_dijkstra on it, the time limit counted from the build's start. An
// empty network builds nothing (graph stays default-constructed).
SearchResult walk(const GridView& grid, const EffortParams& params, std::size_t source, std::size_t goal,
                  Limits limits, const NetworkView& network, Graph& graph, bool judge_edge = true);

}  // namespace least_effort
