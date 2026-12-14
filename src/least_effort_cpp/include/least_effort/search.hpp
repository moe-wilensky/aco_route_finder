// Reverse Dijkstra over the implicit 8-neighbour grid graph: from the goal g over reversed edges, so
// settling v relaxes every u with an open step u -> v, charging that step's cost (u -> v). dist[u]
// is then the least effort from u to g and next_dir[u] the direction of u's first step towards g.
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "least_effort/effort.hpp"
#include "least_effort/terrain.hpp"

namespace least_effort {

inline constexpr std::size_t kNoCell = std::numeric_limits<std::size_t>::max();

// kOptimal: the source was settled (or, without a source, every cell that can reach g was);
// kExhausted: the source cannot reach g, whatever elevation the cells lacking it had;
// kIncompleteCoverage: the source cannot reach g as loaded, but could if cells without elevation were
// passable (steps closed only by missing elevation, step_needs_elevation, taken as open);
// kLimit: stopped by time, expansions or memory first.
enum class Status { kOptimal, kExhausted, kIncompleteCoverage, kLimit };

const char* status_name(Status status);

struct Limits {
    double time_limit_s = std::numeric_limits<double>::infinity();
    std::size_t max_expansions = 0;      // 0: none
    std::size_t memory_limit_bytes = 0;  // 0: none; covers dist, next_dir and the heap (both buffers while it grows)
};

struct SearchResult {
    Status status = Status::kExhausted;
    const char* limit = "";  // "time", "expansions" or "memory" when status is kLimit
    double cost = std::numeric_limits<double>::infinity();  // dist[source]; infinite unless kOptimal
    std::size_t expanded = 0;    // cells settled
    std::size_t peak_bytes = 0;  // dist + next_dir + the heap at its largest (both buffers while it grows)
    double runtime_s = 0.0;
    std::vector<double> dist;
    std::vector<std::int8_t> next_dir;  // -1: none; kFromSource: reached by the source-side check
};

inline constexpr std::int8_t kFromSource = -2;

// source = kNoCell searches until the heap is empty. Throws std::invalid_argument for cells outside
// the grid or parameters outside the contract. A barrier source or goal is kExhausted. When the heap
// empties with g's region bordering missing elevation (or g lacking it), a flood from the source (no
// costs; cells without elevation passable) decides between the two; it stops on reaching g's region,
// shares the time and memory limits but not max_expansions, and a stop during it is kLimit.
SearchResult reverse_dijkstra(const GridView& grid, const EffortParams& params, std::size_t source,
                              std::size_t goal, const Limits& limits);

}  // namespace least_effort
