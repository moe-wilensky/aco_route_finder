// Reverse Dijkstra over the implicit 8-neighbour grid graph plus an optional network (Graph): from the
// goal g over reversed edges, so settling v relaxes every u with an open movement u -> v, charging that
// movement's cost (u -> v). States are the cells [0, N) and then the network's vertices [N, N + V).
// Settling a cell relaxes its 8 neighbours and the vertices of its connectors; settling a vertex its
// adjacent vertices and its connectors' cells. dist[u] is then the least effort from u to g; a cell's
// next_dir is its first movement towards g (0-7 a direction, 8 + k its k-th connector) and a vertex's
// next_state the state it moves to.
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "least_effort/effort.hpp"
#include "least_effort/network.hpp"
#include "least_effort/terrain.hpp"

namespace least_effort {

inline constexpr std::size_t kNoCell = std::numeric_limits<std::size_t>::max();

// kOptimal: the source was settled (or, without a source, every state that can reach g was);
// kExhausted: the source cannot reach g, whatever elevation the cells lacking it had;
// kIncompleteCoverage: the source cannot reach g as loaded, but could if cells without elevation were
// passable (steps closed only by missing elevation, step_needs_elevation, taken as open, the network's
// open movements as they are);
// kLimit: stopped by time, expansions or memory first.
enum class Status { kOptimal, kExhausted, kIncompleteCoverage, kLimit };

const char* status_name(Status status);

struct Limits {
    double time_limit_s = std::numeric_limits<double>::infinity();
    std::size_t max_expansions = 0;      // 0: none
    std::size_t memory_limit_bytes = 0;  // 0: none; covers the graph, dist, next_dir, next_state and the heap
                                         // (both buffers while it grows)
};

struct SearchResult {
    Status status = Status::kExhausted;
    const char* limit = "";  // "time", "expansions" or "memory" when status is kLimit
    double cost = std::numeric_limits<double>::infinity();  // dist[source]; infinite unless kOptimal
    std::size_t expanded = 0;    // states settled
    std::size_t peak_bytes = 0;  // graph + dist + next_dir + next_state + the heap at its largest (both buffers
                                 // while it grows)
    double runtime_s = 0.0;
    std::vector<double> dist;             // per state
    std::vector<std::int8_t> next_dir;    // per cell; -1: none; kFromSource: reached by the source-side check
    std::vector<std::int64_t> next_state; // per vertex; -1: none; kFromSourceState as kFromSource
};

inline constexpr std::int8_t kFromSource = -2;
inline constexpr std::int64_t kFromSourceState = -2;

// source = kNoCell searches until the heap is empty. Throws std::invalid_argument for cells outside
// the grid or parameters outside the contract. A barrier source or goal is kExhausted. When the heap
// empties with g's region bordering missing elevation (or g lacking it), a flood from the source (no
// costs; cells without elevation passable; the network's open movements) decides between the two; it
// stops on reaching g's region, shares the time and memory limits but not max_expansions, and a stop
// during it is kLimit. graph: the network built with the same params (nullptr or an empty Graph: none).
SearchResult reverse_dijkstra(const GridView& grid, const EffortParams& params, std::size_t source,
                              std::size_t goal, const Limits& limits, const Graph* graph = nullptr);

}  // namespace least_effort
