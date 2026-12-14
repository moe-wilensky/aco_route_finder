#include "least_effort/search.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace least_effort {

namespace {

struct Entry {
    double cost;
    std::size_t cell;
    bool operator>(const Entry& other) const {
        return cost > other.cost || (cost == other.cost && cell > other.cell);
    }
};

constexpr std::size_t kMinHeap = 1024;
constexpr std::size_t kTimeCheckEvery = 1024;

}  // namespace

const char* status_name(Status status) {
    switch (status) {
        case Status::kOptimal: return "optimal";
        case Status::kExhausted: return "exhausted_infeasible";
        case Status::kIncompleteCoverage: return "exhausted_incomplete_coverage";
        case Status::kLimit: return "limit";
    }
    return "?";
}

SearchResult reverse_dijkstra(const GridView& grid, const EffortParams& params, std::size_t source,
                              std::size_t goal, const Limits& limits, const Graph* graph, bool judge_edge) {
    params.check();
    if (!(grid.cell_m > 0 && std::isfinite(grid.cell_m))) throw std::invalid_argument("cell size must be positive");
    if (goal >= grid.size() || (source != kNoCell && source >= grid.size()))
        throw std::invalid_argument("source or goal lies outside the grid");
    static const Graph kEmpty;
    const Graph& net = graph ? *graph : kEmpty;
    if (!net.built_on(grid)) throw std::invalid_argument("the network graph was built on another grid");
    const auto start = limits.started.value_or(std::chrono::steady_clock::now());
    const auto elapsed = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(); };

    SearchResult out;
    const std::size_t n = grid.size(), vertices = net.vertices();
    const std::size_t base = net.bytes() + (n + vertices) * sizeof(double) + n * sizeof(std::int8_t) +
                             vertices * sizeof(std::int64_t);
    const auto fits = [&](std::size_t bytes) { return limits.memory_limit_bytes == 0 || bytes <= limits.memory_limit_bytes; };
    const char* phase = "search";
    const auto stop = [&](const char* why) {
        out.status = Status::kLimit;
        out.limit = why;
        out.limit_phase = phase;
        out.runtime_s = elapsed();
        return std::move(out);
    };
    if (!fits(base + kMinHeap * sizeof(Entry))) return stop("memory");
    out.dist.assign(n + vertices, std::numeric_limits<double>::infinity());
    out.next_dir.assign(n, -1);
    out.next_state.assign(vertices, -1);
    std::vector<Entry> heap;
    heap.reserve(kMinHeap);
    out.peak_bytes = base + heap.capacity() * sizeof(Entry);

    // Grows the heap's buffer for one more entry; false when the memory limit forbids it.
    const auto room = [&] {
        if (heap.size() < heap.capacity()) return true;
        // The old buffer is freed only after the new one is filled: both count.
        const std::size_t grown = 2 * heap.capacity();
        const std::size_t during = base + (heap.capacity() + grown) * sizeof(Entry);
        if (!fits(during)) return false;
        heap.reserve(grown);
        out.peak_bytes = std::max(out.peak_bytes, during);
        return true;
    };
    const std::greater<Entry> later;
    // Offers state u the cost `cost`; false when the heap cannot grow.
    const auto relax = [&](std::size_t u, double cost, auto&& record) {
        if (!(cost < out.dist[u])) return true;
        if (!room()) return false;
        out.dist[u] = cost;
        record();
        heap.push_back({cost, u});
        std::push_heap(heap.begin(), heap.end(), later);
        return true;
    };

    const long goal_row = static_cast<long>(goal / grid.cols), goal_col = static_cast<long>(goal % grid.cols);
    const long source_row = source == kNoCell ? -1 : static_cast<long>(source / grid.cols);
    const long source_col = source == kNoCell ? -1 : static_cast<long>(source % grid.cols);
    const bool source_open = source == kNoCell || grid.standable(source_row, source_col);
    const bool source_void = source != kNoCell && grid.lacks_elevation(source_row, source_col);
    // Whether the states that can reach g border a movement closed only by missing elevation (or g lacks it).
    bool goal_gap = grid.lacks_elevation(goal_row, goal_col);
    // Coverage (SearchResult::elevation_gap, grid_edge): the least dist[v] + L(s, w) over the movements
    // closed only by missing elevation met, and of dist[e] + L(s, e) - cell_m * bound over the edge cells
    // settled; L(s, x) = horizontal distance from the source's centre x bound.
    const double bound = source == kNoCell ? 0.0 : min_effort_per_m(params);
    double gap_least = std::numeric_limits<double>::infinity(), edge_least = gap_least;
    const auto cell_reach = [&](long r, long c) {
        return grid.cell_m * std::hypot(static_cast<double>(r - source_row), static_cast<double>(c - source_col)) * bound;
    };
    const auto node_reach = [&](std::size_t v) {
        return std::hypot(net.x(v) - grid.centre_x(source_col), net.y(v) - grid.centre_y(source_row)) * bound;
    };
    // Edge states: cells in the outer rows and columns, vertices on the grid's boundary (where a line leaves it).
    const double west = grid.origin_x, east = grid.origin_x + static_cast<double>(grid.cols) * grid.cell_m;
    const double north = grid.origin_y, south = grid.origin_y - static_cast<double>(grid.rows) * grid.cell_m;
    const auto on_boundary = [&](std::size_t v) {
        return net.x(v) <= west + kBoundaryM || net.x(v) >= east - kBoundaryM || net.y(v) >= north - kBoundaryM ||
               net.y(v) <= south + kBoundaryM;
    };
    const auto edge_cell = [&](long r, long c) {
        return r == 0 || c == 0 || r + 1 == static_cast<long>(grid.rows) || c + 1 == static_cast<long>(grid.cols);
    };
    const auto edge_state = [&](std::size_t s) {
        return s < n ? edge_cell(static_cast<long>(s / grid.cols), static_cast<long>(s % grid.cols)) : on_boundary(s - n);
    };
    bool goal_edge = false;  // the states that can reach g include an edge state
    const auto border = [&](double least) {  // a movement closed only by missing elevation, at dist + L(s, w)
        goal_gap = true;
        gap_least = std::min(gap_least, least);
    };
    // Connector k is closed only by missing elevation: its cell is no barrier, and it or the node lacks a height.
    const auto connector_void = [&](std::size_t k) {
        const auto c = static_cast<std::size_t>(net.conn_cell[k]);
        return grid.mask[c] != kBarrier &&
               (std::isnan(grid.elevation[c]) || std::isnan(net.z(static_cast<std::size_t>(net.conn_node[k]))));
    };
    // Judged for a proven walk only; none is cheaper than a walk of cost 0 (source = goal).
    const auto judge = [&](double cost) {
        if (source == goal) return;
        out.elevation_gap = gap_least < cost;
        out.grid_edge = edge_least < cost;
    };
    if (grid.standable(goal_row, goal_col) && (source_open || source_void)) {
        out.dist[goal] = 0.0;
        heap.push_back({0.0, goal});
    }
    while (!heap.empty()) {
        std::pop_heap(heap.begin(), heap.end(), later);
        const Entry top = heap.back();
        heap.pop_back();
        if (top.cost > out.dist[top.cell]) continue;  // stale (lazy deletion)
        if (limits.max_expansions && out.expanded >= limits.max_expansions) return stop("expansions");
        if (out.expanded % kTimeCheckEvery == 0 && elapsed() > limits.time_limit_s) return stop("time");
        ++out.expanded;
        if (judge_edge && source != kNoCell && edge_state(top.cell)) {
            goal_edge = true;
            if (top.cell < n) {
                const long r = static_cast<long>(top.cell / grid.cols), c = static_cast<long>(top.cell % grid.cols);
                edge_least = std::min(edge_least, top.cost + (grid.cell_m * std::hypot(static_cast<double>(r - source_row),
                                                                                         static_cast<double>(c - source_col)) -
                                                              grid.cell_m) * bound);
            } else {  // a line leaves the grid here: no cell lies between it and the outside
                edge_least = std::min(edge_least, top.cost + node_reach(top.cell - n));
            }
        }
        if (top.cell == source) {
            out.status = Status::kOptimal;
            out.cost = top.cost;
            judge(out.cost);
            out.runtime_s = elapsed();
            return out;
        }
        if (top.cell >= n) {  // a vertex v: its neighbours u charge u -> v, its connectors' cells c -> v
            const std::size_t v = top.cell - n;
            for (auto k = net.offsets[v]; k < net.offsets[v + 1]; ++k) {
                const std::size_t u = static_cast<std::size_t>(net.target[k]);
                if (std::isnan(net.z(u))) border(top.cost + node_reach(u));
                if (!relax(n + u, top.cost + net.in_cost[k], [&] { out.next_state[u] = static_cast<std::int64_t>(top.cell); }))
                    return stop("memory");
            }
            for (auto i = net.node_conn[v]; i < net.node_conn[v + 1]; ++i) {
                const auto k = static_cast<std::size_t>(net.conn_of[i]);
                const auto c = static_cast<std::size_t>(net.conn_cell[k]);
                if (connector_void(k)) border(top.cost + cell_reach(static_cast<long>(c / grid.cols), static_cast<long>(c % grid.cols)));
                if (!relax(c, top.cost + net.to_node[k], [&] { out.next_dir[c] = static_cast<std::int8_t>(kDirections + net.conn_rank[k]); }))
                    return stop("memory");
            }
            continue;
        }
        const long row = static_cast<long>(top.cell / grid.cols), col = static_cast<long>(top.cell % grid.cols);
        for (int dir = 0; dir < kDirections; ++dir) {
            // u steps in direction dir onto v = top.cell.
            const long ur = row - kDr[dir], uc = col - kDc[dir];
            if (!grid.inside(ur, uc)) continue;
            const double step = step_effort(grid, params, ur, uc, dir);
            if (!std::isfinite(step)) {
                if (step_needs_elevation(grid, ur, uc, dir)) border(top.cost + cell_reach(ur, uc));
                continue;
            }
            const std::size_t u = grid.index(ur, uc);
            if (!relax(u, top.cost + step, [&] { out.next_dir[u] = static_cast<std::int8_t>(dir); })) return stop("memory");
        }
        if (net.has_connectors(top.cell)) {  // vertices walk to this cell's centre
            const auto [first, last] = net.cell_connectors(top.cell);
            for (std::size_t k = first; k < last; ++k) {
                const auto v = static_cast<std::size_t>(net.conn_node[k]);
                if (connector_void(k)) border(top.cost + node_reach(v));
                if (!relax(n + v, top.cost + net.to_cell[k], [&] { out.next_state[v] = static_cast<std::int64_t>(top.cell); }))
                    return stop("memory");
            }
        }
    }
    out.runtime_s = elapsed();
    if (source == kNoCell) {  // every state that can reach g is settled
        out.status = Status::kOptimal;
        return out;
    }
    out.status = Status::kExhausted;
    if (!goal_gap && !goal_edge) return out;
    phase = "coverage";

    // Could missing elevation join the source to g? Flood from the source over open movements and those
    // closed only by missing elevation (cells and nodes without it as wildcards; grade still closes
    // movements between known heights) until it reaches g or a state that can reach g (finite dist).
    // States it marks are not g's region (open movements alone would have joined them), and states
    // without elevation never are. Without a gap at g's region it cannot reach it, and runs only to find
    // an edge state (g's region holding one): it stops at the first.
    bool gap = source == goal;  // a goal without elevation, the walk's only cell
    bool edge_reached = false;
    const auto marked = [&](std::size_t s) {
        return s < n ? out.next_dir[s] == kFromSource : out.next_state[s - n] == kFromSourceState;
    };
    const auto reach = [&](std::size_t s) {  // false when the stack cannot grow
        if (marked(s)) return true;
        if (s == goal || std::isfinite(out.dist[s])) {
            gap = true;
            return true;
        }
        if (!room()) return false;
        if (s < n) {
            out.next_dir[s] = kFromSource;
        } else {
            out.next_state[s - n] = kFromSourceState;
        }
        edge_reached = edge_reached || edge_state(s);
        heap.push_back({0.0, s});
        return true;
    };
    if (!gap && (source_open || source_void)) {
        heap.clear();  // reused as the flood's stack
        heap.push_back({0.0, source});
        out.next_dir[source] = kFromSource;
        edge_reached = edge_state(source);
    }
    const auto settled = [&] { return gap || (edge_reached && !goal_gap); };
    std::size_t flooded = 0;
    while (!settled() && !heap.empty()) {
        const std::size_t state = heap.back().cell;
        heap.pop_back();
        if (++flooded % kTimeCheckEvery == 0 && elapsed() > limits.time_limit_s) return stop("time");
        if (state >= n) {
            const std::size_t v = state - n;
            for (auto k = net.offsets[v]; k < net.offsets[v + 1] && !settled(); ++k) {
                const auto u = static_cast<std::size_t>(net.target[k]);
                if ((std::isfinite(net.out_cost[k]) || std::isnan(net.z(v)) || std::isnan(net.z(u))) && !reach(n + u))
                    return stop("memory");
            }
            for (auto i = net.node_conn[v]; i < net.node_conn[v + 1] && !settled(); ++i) {
                const auto k = static_cast<std::size_t>(net.conn_of[i]);
                if ((std::isfinite(net.to_cell[k]) || connector_void(k)) && !reach(static_cast<std::size_t>(net.conn_cell[k])))
                    return stop("memory");
            }
            continue;
        }
        const long row = static_cast<long>(state / grid.cols), col = static_cast<long>(state % grid.cols);
        for (int dir = 0; dir < kDirections && !settled(); ++dir) {
            const long wr = row + kDr[dir], wc = col + kDc[dir];
            if (!grid.inside(wr, wc)) continue;
            if (!std::isfinite(step_effort(grid, params, row, col, dir)) && !step_needs_elevation(grid, row, col, dir))
                continue;
            if (!reach(grid.index(wr, wc))) return stop("memory");
        }
        if (!settled() && net.has_connectors(state)) {
            const auto [first, last] = net.cell_connectors(state);
            for (std::size_t k = first; k < last && !settled(); ++k)
                if ((std::isfinite(net.to_node[k]) || connector_void(k)) && !reach(n + static_cast<std::size_t>(net.conn_node[k])))
                    return stop("memory");
        }
    }
    if (gap) {
        out.status = Status::kIncompleteCoverage;
    } else {
        out.edge_join = goal_edge && edge_reached;
    }
    out.runtime_s = elapsed();
    return out;
}

SearchResult walk(const GridView& grid, const EffortParams& params, std::size_t source, std::size_t goal,
                  Limits limits, const NetworkView& network, Graph& graph, bool judge_edge) {
    params.check();
    if (!limits.started) limits.started = std::chrono::steady_clock::now();
    const auto elapsed = [&] {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - *limits.started).count();
    };
    const std::size_t build_bytes = Graph::estimate_bytes(grid, network);
    const auto stop = [&](const char* why) {
        SearchResult out;
        out.status = Status::kLimit;
        out.limit = why;
        out.limit_phase = "graph";
        out.peak_bytes = why == std::string_view("memory") ? 0 : build_bytes;
        out.runtime_s = elapsed();
        return out;
    };
    graph = Graph();
    if (build_bytes) {  // no network: the search alone, as Phase 1
        if (limits.memory_limit_bytes && build_bytes > limits.memory_limit_bytes) return stop("memory");
        graph = Graph(grid, network, params);
        if (elapsed() > limits.time_limit_s) return stop("time");
    }
    SearchResult out = reverse_dijkstra(grid, params, source, goal, limits, &graph, judge_edge);
    out.peak_bytes = std::max(out.peak_bytes, build_bytes);
    return out;
}

}  // namespace least_effort
