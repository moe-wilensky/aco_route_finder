#pragma once

#include <algorithm>
#include <cmath>
#include <functional>

#include "least_effort/search.hpp"

namespace least_effort {

enum class Direction { forward, reverse };

struct Entry {
    double cost;
    std::size_t cell;
    bool operator>(const Entry& other) const {
        return cost > other.cost || (cost == other.cost && cell > other.cell);
    }
};

// A coverage event a comparison of several seeds evaluates at the end: an edge state settled, or a state
// lacking elevation that a settled one borders; dist is the settled state's.
struct Record {
    std::size_t state;
    double dist;
};

constexpr std::size_t kMinHeap = 1024;
constexpr std::size_t kMinRecords = 64;
constexpr std::size_t kTimeCheckEvery = 1024;
constexpr double kInf = std::numeric_limits<double>::infinity();


// No borrowed views survive a query. J1 keeps coverage events for future
// seeds. J3 keeps its A* frontier, never its query-specific coverage.
struct ReverseField {
    std::vector<double> dist;
    std::vector<std::int8_t> next_dir;
    std::vector<std::int64_t> next_state;
    std::vector<Entry> heap;
    std::vector<bool> closed;
    std::vector<Record> gaps, edges;
    double radius = -1;

    void swap_labels(JourneyResult& r) {
        dist.swap(r.dist);
        next_dir.swap(r.next_dir);
        next_state.swap(r.next_state);
    }

    std::size_t bytes() const {
        return dist.capacity() * sizeof(double) + next_dir.capacity() + next_state.capacity() * sizeof(std::int64_t)
               + heap.capacity() * sizeof(Entry) + closed.capacity() / 8
               + (gaps.capacity() + edges.capacity()) * sizeof(Record);
    }
};

// The result owns distances and links so reconstruction needs no copy. Heap entries
// retain J1's cost/state ordering. The exhaustion flood reuses the same storage.
struct PathLimit {};
struct Deadline {};

class SearchCore {
    const GridView& grid;
    const Graph& net;
    const EffortParams& params;
    const Limits& limits;
    JourneyResult& out;
    std::chrono::steady_clock::time_point start;
    const std::size_t n, vertices;
    std::size_t base = 0, path_bytes = 0;
    std::vector<Entry> heap;
    std::function<double(std::size_t)> heuristic;
    std::vector<bool> closed;
    ComparisonResult* current = nullptr;
    double next_tick = 0.0;

    double elapsed() const {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }

    bool fits(std::size_t bytes) const {
        return !limits.memory_limit_bytes || bytes <= limits.memory_limit_bytes;
    }

    std::size_t held() const {
        return base + path_bytes + heap.capacity() * sizeof(Entry) +
               (gap_records.capacity() + edge_records.capacity()) * sizeof(Record);
    }

    bool room() { return grow(heap, kMinHeap); }

    template<class Link>
    bool relax(std::size_t u, double cost, Link record) {
        if (!(cost < out.dist[u])) return true;
        if (!room()) return false;
        out.dist[u] = cost;
        record();
        if (current) {
            if (closed[u]) {
                closed[u] = false;
                ++current->reopened;
                ++(u < n ? out.cells_reopened : out.vertices_reopened);
            }
            cost += estimate(u);
        }
        heap.push_back({cost, u});
        std::push_heap(heap.begin(), heap.end(), std::greater<Entry>{});
        return true;
    }

    // Connector k is closed only by missing elevation: its cell is not closed, and it or the node lacks a height.
    bool connector_void(std::size_t k) const {
        const auto c = static_cast<std::size_t>(net.conn_cell[k]);
        return !grid.closed(c) &&
               (std::isnan(grid.elevation[c]) || std::isnan(net.z(static_cast<std::size_t>(net.conn_node[k]))));
    }

    // Sample one lookup in 256 to avoid two clock reads at every relaxation.
    std::size_t lookups = 0;
    double estimate(std::size_t state) {
        if (lookups++ % 256) return heuristic(state);
        const auto began = std::chrono::steady_clock::now();
        const double value = heuristic(state);
        out.heuristic_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
        return value;
    }

public:
    double lookup_seconds() const {
        return lookups ? out.heuristic_s * lookups / ((lookups + 255) / 256) : 0;
    }

    std::vector<Record> gap_records, edge_records;

    SearchCore(const GridView& g, const Graph& graph, const EffortParams& p, const Limits& l,
               JourneyResult& result, std::chrono::steady_clock::time_point began)
        : grid(g), net(graph), params(p), limits(l), out(result), start(began), n(g.size()),
          vertices(graph.vertices()) {}

    void swap_frontier(ReverseField& field) {
        heap.swap(field.heap);
        closed.swap(field.closed);
        gap_records.swap(field.gaps);
        edge_records.swap(field.edges);
    }

    bool settled(std::size_t s) const { return closed[s]; }
    void settle(std::size_t s) { closed[s] = true; }

    bool initialize(std::size_t extra_bytes, ReverseField* field = nullptr) {
        base = net.bytes() + (n + vertices) * sizeof(double) + n * sizeof(std::int8_t) +
               vertices * sizeof(std::int64_t) + extra_bytes;
        if (!fits(base + path_bytes + kMinHeap * sizeof(Entry))) return false;
        if (field && !field->dist.empty()) {
            field->swap_labels(out);
            swap_frontier(*field);
            if (!fits(held())) return false;
            out.peak_bytes = std::max(out.peak_bytes, held());
            return true;
        }
        if (field) closed.assign(n + vertices, false);
        out.dist.assign(n + vertices, kInf);
        out.next_dir.assign(n, -1);
        out.next_state.assign(vertices, -1);
        heap.reserve(kMinHeap);
        out.peak_bytes = std::max(out.peak_bytes, held());
        return true;
    }

    template<class T>
    bool grow(std::vector<T>& buffer, std::size_t first) {
        if (buffer.size() < buffer.capacity()) return true;
        const auto grown = std::max(first, 2 * buffer.capacity());
        const auto during = held() + grown * sizeof(T);  // both buffers exist while doubling
        if (!fits(during)) return false;
        buffer.reserve(grown);
        out.peak_bytes = std::max(out.peak_bytes, during);
        return true;
    }

    // grow() checks the temporary peak while both allocations are live.
    template<class T>
    void path_room(std::vector<T>& buffer) {
        const auto old = buffer.capacity();
        if (!grow(buffer, 1)) throw PathLimit{};
        path_bytes += (buffer.capacity() - old) * sizeof(T);
    }

    void check_seed_deadline(std::size_t scanned) const {
        if (scanned % 256 == 0 && elapsed() > limits.time_limit_s) throw Deadline{};
    }

    // Set by the search: reports progress (Limits::progress); false cancels.
    std::function<bool()> tick;

    const char* limit() {
        if (limits.max_expansions && out.expanded >= limits.max_expansions) return "expansions";
        const bool due = out.expanded % (limits.reverse_astar ? 16 : kTimeCheckEvery) == 0;
        if (due && elapsed() > limits.time_limit_s) return "time";
        // An interval of 0 reports at every state settled (for tests on small grids).
        if (tick && (due || !(limits.progress_interval_s > 0)) && elapsed() >= next_tick) {
            if (!tick()) return "cancelled";
            next_tick = elapsed() + limits.progress_interval_s;
        }
        return nullptr;
    }

    bool seed(std::size_t state, double access = 0) {
        return relax(state, access, [] {});
    }

    bool pop(Entry& top) {
        while (!heap.empty()) {
            std::pop_heap(heap.begin(), heap.end(), std::greater<Entry>{});
            top = heap.back();
            heap.pop_back();
            if (top.cost <= out.dist[top.cell]) return true;
        }
        return false;
    }

    void reset(ComparisonResult* result = nullptr, std::function<double(std::size_t)> h = {}) {
        current = result;
        heuristic = std::move(h);
        heap.clear();
        std::fill(out.dist.begin(), out.dist.end(), kInf);
        std::fill(out.next_dir.begin(), out.next_dir.end(), -1);
        std::fill(out.next_state.begin(), out.next_state.end(), -1);
        if (current) closed.assign(n + vertices, false);
    }

    // Stale duplicates are skipped on pop. Improvements still reopen.
    bool retarget(ComparisonResult& result, std::function<double(std::size_t)> h) {
        current = &result;
        heuristic = std::move(h);
        std::size_t i = 0;
        for (auto& e : heap) {
            if (i++ % kTimeCheckEvery == 0 && elapsed() > limits.time_limit_s) return false;
            e.cost = out.dist[e.cell] + estimate(e.cell);
        }
        std::make_heap(heap.begin(), heap.end(), std::greater<Entry>{});
        return elapsed() <= limits.time_limit_s;
    }

    bool pop_astar(Entry& top, double best) {
        while (!heap.empty()) {
            if (best < heap.front().cost) return false;
            std::pop_heap(heap.begin(), heap.end(), std::greater<Entry>{});
            top = heap.back();
            heap.pop_back();
            const auto u = top.cell;
            if (closed[u] || top.cost > out.dist[u] + estimate(u)) continue;
            closed[u] = true;
            top.cost = out.dist[u];
            return true;
        }
        return false;
    }

    bool standable_state(std::size_t s) const {
        return s < n ? grid.standable(static_cast<long>(s / grid.cols), static_cast<long>(s % grid.cols))
                     : !std::isnan(net.z(s - n));
    }
    bool void_state(std::size_t s) const {
        return s < n ? grid.lacks_elevation(static_cast<long>(s / grid.cols), static_cast<long>(s % grid.cols))
                     : std::isnan(net.z(s - n));
    }

    template<Direction direction, class Border>
    bool expand(Entry top, Border border) {
        constexpr bool reverse = direction == Direction::reverse;
        const double d = top.cost;
        if (top.cell >= n) {
            const std::size_t v = top.cell - n;
            for (auto k = net.offsets[v]; k < net.offsets[v + 1]; ++k) {
                const std::size_t u = static_cast<std::size_t>(net.target[k]);
                if (std::isnan(net.z(u))) border(n + u, d);
                if (!relax(n + u, d + (reverse ? net.in_cost[k] : net.out_cost[k]), [&] { out.next_state[u] = static_cast<std::int64_t>(top.cell); }))
                    return false;
            }
            for (auto i = net.node_conn[v]; i < net.node_conn[v + 1]; ++i) {
                const auto k = static_cast<std::size_t>(net.conn_of[i]);
                const auto c = static_cast<std::size_t>(net.conn_cell[k]);
                if (connector_void(k)) border(c, d);
                if (!relax(c, d + (reverse ? net.to_node[k] : net.to_cell[k]), [&] { out.next_dir[c] = static_cast<std::int8_t>(grid.directions + net.conn_rank[k]); }))
                    return false;
            }
        } else {
            const long row = static_cast<long>(top.cell / grid.cols), col = static_cast<long>(top.cell % grid.cols);
            for (int dir = 0; dir < grid.directions; ++dir) {
                // dir always points from the neighbour back to top, including forward predecessor links.
                const long ur = row - kDr[dir], uc = col - kDc[dir];
                if (!grid.inside(ur, uc)) continue;
                const long r = reverse ? ur : row, c = reverse ? uc : col;
                const int move = reverse ? dir : (dir ^ 7);
                const double step = step_effort(grid, params, r, c, move);
                if (!std::isfinite(step)) {
                    if (step_needs_elevation(grid, r, c, move)) border(grid.index(ur, uc), d);
                    continue;
                }
                const std::size_t u = grid.index(ur, uc);
                if (!relax(u, d + step, [&] { out.next_dir[u] = static_cast<std::int8_t>(dir); })) return false;
            }
            if (net.has_connectors(top.cell)) {
                const auto [first, last] = net.cell_connectors(top.cell);
                for (std::size_t k = first; k < last; ++k) {
                    const auto v = static_cast<std::size_t>(net.conn_node[k]);
                    if (connector_void(k)) border(n + v, d);
                    if (!relax(n + v, d + (reverse ? net.to_cell[k] : net.to_node[k]), [&] { out.next_state[v] = static_cast<std::int64_t>(top.cell); }))
                        return false;
                }
            }
        }
        return true;
    }

    template<class Edge>
    const char* exhausted(const std::vector<Comparison>& comparisons, std::vector<std::uint8_t>& done,
                          std::size_t goal, bool goal_gap, bool goal_edge, Edge edge_state) {
        const auto count = comparisons.size();
        // Comparisons no seed of which was reached: could missing elevation join a seed to g? A flood from its
        // seeds over open movements and those closed only by missing elevation (cells and nodes without it as
        // wildcards; grade still closes movements between known heights) until it reaches g or a state that can
        // reach g (finite dist). States it marks are not g's region (open movements alone would have joined them),
        // and states without elevation never are. Without a gap at g's region it cannot reach it, and runs only to
        // find an edge state (g's region holding one): it stops at the first.
        const auto marked = [&](std::size_t s) {
            return s < n ? out.next_dir[s] == kFromSource : out.next_state[s - n] == kFromSourceState;
        };
        const auto mark = [&](std::size_t s, bool on) {
            if (s < n) {
                out.next_dir[s] = on ? kFromSource : -1;
            } else {
                out.next_state[s - n] = on ? kFromSourceState : -1;
            }
        };
        bool flooded_before = limits.field != nullptr;
        for (std::size_t k = 0; k < count; ++k) {
            if (done[k]) continue;
            auto& result = out.comparisons[k];
            result.status = Status::kExhausted;
            if (!goal_gap && !goal_edge) continue;
            if (flooded_before) {  // clear the last flood's marks (no state it marked has a finite dist)
                for (std::size_t s = 0; s < n; ++s)
                    if (out.next_dir[s] == kFromSource) out.next_dir[s] = -1;
                for (std::size_t v = 0; v < vertices; ++v)
                    if (out.next_state[v] == kFromSourceState) out.next_state[v] = -1;
            }
            flooded_before = true;
            bool gap = false;  // a seed on g: a goal without elevation, the walk's only state
            bool edge_reached = false;
            const auto reach_state = [&](std::size_t s) {  // false when the stack cannot grow
                if (marked(s)) return true;
                if (s == goal || std::isfinite(out.dist[s])) {
                    gap = true;
                    return true;
                }
                if (!room()) return false;
                mark(s, true);
                edge_reached = edge_reached || edge_state(s);
                heap.push_back({0.0, s});
                return true;
            };
            heap.clear();  // reused as the flood's stack
            for (const Seed& seed : comparisons[k].seeds) {
                if (seed.state == goal) gap = true;
                if (gap || marked(seed.state) || !(standable_state(seed.state) || void_state(seed.state))) continue;
                if (!room()) return "memory";
                mark(seed.state, true);
                edge_reached = edge_reached || edge_state(seed.state);
                heap.push_back({0.0, seed.state});
            }
            const auto settled_flood = [&] { return gap || (edge_reached && !goal_gap); };
            std::size_t flooded = 0;
            while (!settled_flood() && !heap.empty()) {
                const std::size_t state = heap.back().cell;
                heap.pop_back();
                if (++flooded % kTimeCheckEvery == 0 && elapsed() > limits.time_limit_s) return "time";
                if (state >= n) {
                    const std::size_t v = state - n;
                    for (auto e = net.offsets[v]; e < net.offsets[v + 1] && !settled_flood(); ++e) {
                        const auto u = static_cast<std::size_t>(net.target[e]);
                        if ((std::isfinite(net.out_cost[e]) || std::isnan(net.z(v)) || std::isnan(net.z(u))) &&
                            !reach_state(n + u))
                            return "memory";
                    }
                    for (auto i = net.node_conn[v]; i < net.node_conn[v + 1] && !settled_flood(); ++i) {
                        const auto c = static_cast<std::size_t>(net.conn_of[i]);
                        if ((std::isfinite(net.to_cell[c]) || connector_void(c)) &&
                            !reach_state(static_cast<std::size_t>(net.conn_cell[c])))
                            return "memory";
                    }
                    continue;
                }
                const long row = static_cast<long>(state / grid.cols), col = static_cast<long>(state % grid.cols);
                for (int dir = 0; dir < grid.directions && !settled_flood(); ++dir) {
                    const long wr = row + kDr[dir], wc = col + kDc[dir];
                    if (!grid.inside(wr, wc)) continue;
                    if (!std::isfinite(step_effort(grid, params, row, col, dir)) && !step_needs_elevation(grid, row, col, dir))
                        continue;
                    if (!reach_state(grid.index(wr, wc))) return "memory";
                }
                if (!settled_flood() && net.has_connectors(state)) {
                    const auto [first, last] = net.cell_connectors(state);
                    for (std::size_t c = first; c < last && !settled_flood(); ++c)
                        if ((std::isfinite(net.to_node[c]) || connector_void(c)) &&
                            !reach_state(n + static_cast<std::size_t>(net.conn_node[c])))
                            return "memory";
                }
            }
            if (gap) {
                result.status = Status::kIncompleteCoverage;
            } else {
                result.edge_join = goal_edge && edge_reached;
            }
            done[k] = 1;
            heap.clear();
        }
        return nullptr;
    }
};

}  // namespace least_effort
