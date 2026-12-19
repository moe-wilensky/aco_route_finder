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
#include <functional>
#include <limits>
#include <optional>
#include <memory>
#include <utility>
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

struct Path {
    std::vector<std::size_t> states;   // source first, goal last: cells [0, N), vertices N + v
    std::vector<double> dist;          // the search's effort from each state to the goal
    std::vector<double> cumulative_m;  // 3D length from the source to each state
    std::vector<std::int64_t> edges;   // per movement: the network edge walked, -1 for a step or connector
    double length_m = 0.0;             // 3D
};

enum class Guidance { reverse, none, flat, elevation };

// A comparison's best journey so far (J1): the least access + dist over its seeds with a label, settled or not
// (a label's moves lead to the goal at exactly that cost), and a lower bound on every journey of that comparison
// (the least of its settled best and the last value settled + the least access of its unsettled seeds).
struct Candidate {
    std::size_t comparison = 0;
    std::int64_t seed = -1;
    double cost = std::numeric_limits<double>::infinity();
    double lower_bound = 0.0;
    bool proven = false;  // the comparison is decided: cost is its optimum
    std::shared_ptr<Path> path;
};

// What a throttled progress call sees: per comparison its lower bound (the optimum where proven), and the
// candidates that improved or were proven since the last call, each with its path.
struct Progress {
    double elapsed_s = 0.0;
    std::vector<double> lower_bounds;
    std::vector<Candidate> candidates;
};

struct Limits {
    double time_limit_s = std::numeric_limits<double>::infinity();
    std::size_t max_expansions = 0;      // 0: none
    std::size_t memory_limit_bytes = 0;  // 0: none; covers the graph, dist, next_dir, next_state and the heap
                                         // (both buffers while it grows)
    // When the time limit and runtime_s count from (walk: before the graph is built); unset: the search's start.
    std::optional<std::chrono::steady_clock::time_point> started;
    Guidance guidance = Guidance::reverse;
    bool reverse_astar = false;
    // Borrowed for this call. Outside parking needs exact distances through the largest cost.
    const std::int64_t* probes = nullptr;
    std::size_t probe_count = 0;
    struct ReverseField* field = nullptr;  // exclusive to one fixed walking problem
    // Called at most every progress_interval_s while a search settles states (all strategies; candidates
    // only from J1); returning false stops the search with limit "cancelled".
    std::function<bool(const Progress&)> progress;
    double progress_interval_s = 0.25;  // 0: at every state settled (tests)
};

struct SearchResult {
    Path path;
    const char* search = "reverse";
    std::size_t reopened = 0;
    std::vector<std::pair<double, double>> trace;  // (elapsed seconds, effort) at each strict improvement
    std::size_t seeds_settled = 0;  // seed entries evaluated before this comparison finished
    Status status = Status::kExhausted;
    const char* limit = "";  // "time", "expansions", "memory" or "cancelled" when status is kLimit
    const char* limit_phase = "";  // kLimit: "graph" (walk: building the network graph), "search", or
                                   // "coverage" when the flood stopped (the graph as loaded has no walk)
    double cost = std::numeric_limits<double>::infinity();  // dist[source]; infinite unless kOptimal
    std::size_t expanded = 0;    // states settled
    std::size_t peak_bytes = 0;  // graph + dist + next_dir + next_state + the heap at its largest (both buffers
                                 // while it grows); walk: at least Graph::estimate_bytes (its build)
    double runtime_s = 0.0;
    // Coverage of a proven walk (kOptimal; both false otherwise and when source = goal, which nothing beats),
    // over the states settled (all with dist <= cost), with L(s, x) = EffortBound(params) of the horizontal
    // distance from the source's centre to x and the rise between them (no height: the distance times
    // min_effort_per_m; params.surface_factors empty: no network, so the off-network factor alone).
    // elevation_gap: a settled state v borders a movement closed only by missing elevation from w (a cell
    // without elevation or a node without a height) with dist[v] + L(s, w) < cost;
    bool elevation_gap = false;
    // grid_edge: a settled cell e on the grid's edge has dist[e] + L(s, e) - cell_m * min_effort_per_m < cost, or a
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
// grid_edge or edge_join, and no flood for them. The journey search below with one comparison of one seed
// (the source, access 0); L(s, x) is EffortBound's (elevation-aware).
SearchResult reverse_dijkstra(const GridView& grid, const EffortParams& params, std::size_t source,
                              std::size_t goal, const Limits& limits, const Graph* graph = nullptr,
                              bool judge_edge = true);

// The walk with a network: builds `graph` from `network` within the limits (refused before building when
// Graph::estimate_bytes passes the memory limit; a build past the time limit stops; both kLimit with
// limit_phase "graph"), then the selected search, the time limit counted from the build's start. An
// empty network builds nothing (graph stays default-constructed).
SearchResult walk(const GridView& grid, const EffortParams& params, std::size_t source, std::size_t goal,
                  Limits limits, const NetworkView& network, Graph& graph, bool judge_edge = true);

// --- Journeys: K comparisons sharing reverse coverage ---

// A walking start: a state (a cell, or N + a network vertex) and the effort spent reaching it (0 for the
// walking origin; a drive and parking for a stop's pedestrian node).
struct Seed {
    std::size_t state;
    double access = 0.0;
};

// The starts one journey may take (walk only: the origin alone). On equal cost the earlier seed wins.
struct Comparison {
    std::vector<Seed> seeds;
};

// Above this many seeds in all, seeds are found through a bitset over the states (counted in peak_bytes);
// below it by a scan (not counted).
inline constexpr std::size_t kInlineSeeds = 16;

struct ComparisonResult {
    std::size_t stops_expanded = 0;  // as seeds_settled, excluding seed zero (origin)
    std::shared_ptr<Path> path;  // Equivalent comparisons share the saved A* winner.
    const char* search = "reverse";
    std::size_t reopened = 0;
    std::vector<std::pair<double, double>> trace;  // (elapsed seconds, effort) at each strict improvement
    std::size_t seeds_settled = 0;  // seed entries evaluated before this comparison finished
    Status status = Status::kExhausted;
    const char* limit = "";
    const char* limit_phase = "";
    // kOptimal: the least access + walk and the winning seed's index. kLimit (J1, a limit in the search phase):
    // the best candidate found (Candidate; infinite and -1 when none), its path, and lower_bound below which no
    // journey of this comparison lies.
    double cost = std::numeric_limits<double>::infinity();
    std::int64_t seed = -1;
    double lower_bound = 0.0;
    double coverage_cost = std::numeric_limits<double>::infinity();  // summed in reverse order for strict probes
    // As SearchResult's, with L_k(x) = min over the comparison's seeds p of (access_p + L(p, x)), L the
    // EffortBound, over the states settled with dist <= cost (none when cost is 0).
    bool elevation_gap = false;
    bool grid_edge = false;
    bool edge_join = false;
};

struct JourneyResult {
    std::size_t cells_expanded = 0, vertices_expanded = 0, cells_reopened = 0, vertices_reopened = 0;
    double search_s = 0;
    double index_s = 0, seeds_s = 0, heuristic_s = 0, coverage_s = 0, reconstruction_s = 0, proof_s = -1;
    // kLimit when a limit stopped the search or a coverage flood (comparisons not settled by then are kLimit
    // with the same limit and phase), else kOptimal.
    Status status = Status::kOptimal;
    const char* limit = "";
    const char* limit_phase = "";
    std::size_t expanded = 0;
    std::size_t peak_bytes = 0;  // as SearchResult's, plus the seed tables (above kInlineSeeds), the coverage
                                 // bound's hull and the coverage records of comparisons with several seeds
    double runtime_s = 0.0;
    // The coverage check of comparisons with several seeds: records kept (gap movements, edge states) and the
    // time spent judging them against each comparison's seeds (O(records x seeds)).
    std::size_t gap_records = 0, edge_records = 0;
    double records_s = 0.0;
    // J1 (B3): the last value settled (every state with dist <= frontier holds its final effort to the goal; every
    // other is at least this far), and whether the heap ran empty (then a state with an infinite dist cannot reach
    // the goal). Not meaningful for the A* strategies.
    double frontier = 0.0;
    bool drained = false;
    std::vector<ComparisonResult> comparisons;
    std::vector<double> dist;
    std::vector<std::int8_t> next_dir;
    std::vector<std::int64_t> next_state;
};

// Each A* comparison runs forward multi-source or reverse multi-goal search or
// reuses a proven winner. Its path is saved before the bounded reverse
// sweep below, which supplies coverage and probes under the same limits.
// Reverse Dijkstra from `goal` (a cell, or N + a vertex: a destination on the network) serving every
// comparison at once. With d* the value popped, comparison k is resolved when its best (the least access_p +
// dist[p] over its settled seeds) is below d* + the least access over its unsettled seeds, and its coverage
// is complete when best <= d*: every cheaper journey would pass a state already settled. The search stops
// when every comparison is both (or the heap empties: unreached comparisons are kExhausted, or
// kIncompleteCoverage when a flood from their seeds over movements closed only by missing elevation meets
// g's region; edge_join as for a walk). J1 ties: the earlier seed of a comparison. A comparison of one seed
// evaluates its coverage flags as the search goes; others record the edge states and gap movements settled
// and evaluate them at the end against their cost (O(records x seeds)). No comparisons: searches until the
// heap is empty (kOptimal). Throws std::invalid_argument as reverse_dijkstra does, and for a seed or goal
// outside the states, a comparison without seeds or an access that is negative or not finite.
JourneyResult journey(const GridView& grid, const EffortParams& params, std::size_t goal,
                      const std::vector<Comparison>& comparisons, const Limits& limits,
                      const Graph* graph = nullptr, bool judge_edge = true);

// journey() on a network graph built within the limits, as walk() does.
JourneyResult journey(const GridView& grid, const EffortParams& params, std::size_t goal,
                      const std::vector<Comparison>& comparisons, Limits limits, const NetworkView& network,
                      Graph& graph, bool judge_edge = true);

}  // namespace least_effort
