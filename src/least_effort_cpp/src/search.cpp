#include "least_effort/search.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <tuple>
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

// A coverage event a comparison of several seeds evaluates at the end: an edge state settled, or a state
// lacking elevation that a settled one borders; dist is the settled state's.
struct Record {
    std::size_t state;
    double dist;
};

struct SeedRef {
    std::size_t state;
    std::uint32_t comparison, index;
};

constexpr std::size_t kMinHeap = 1024;
constexpr std::size_t kMinRecords = 64;
constexpr std::size_t kTimeCheckEvery = 1024;
constexpr double kInf = std::numeric_limits<double>::infinity();

// A state's position: a cell's centre and elevation, or a vertex's point and height (NaN where missing).
struct Spot {
    double x, y, z;
    long row, col;  // -1 for a vertex
};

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

JourneyResult journey(const GridView& grid, const EffortParams& params, std::size_t goal,
                      const std::vector<Comparison>& comparisons, const Limits& limits, const Graph* graph,
                      bool judge_edge) {
    params.check();
    if (!(grid.cell_m > 0 && std::isfinite(grid.cell_m))) throw std::invalid_argument("cell size must be positive");
    static const Graph kEmpty;
    const Graph& net = graph ? *graph : kEmpty;
    if (!net.built_on(grid)) throw std::invalid_argument("the network graph was built on another grid");
    const std::size_t n = grid.size(), vertices = net.vertices(), states = n + vertices;
    if (goal >= states) throw std::invalid_argument("source or goal lies outside the grid");
    const std::size_t count = comparisons.size();
    std::vector<SeedRef> refs;
    for (std::size_t k = 0; k < count; ++k) {
        if (comparisons[k].seeds.empty()) throw std::invalid_argument("a comparison needs a seed");
        for (std::size_t j = 0; j < comparisons[k].seeds.size(); ++j) {
            const Seed& seed = comparisons[k].seeds[j];
            if (seed.state >= states) throw std::invalid_argument("source or goal lies outside the grid");
            if (!(seed.access >= 0 && std::isfinite(seed.access)))
                throw std::invalid_argument("a seed's access must be finite and not negative");
            refs.push_back({seed.state, static_cast<std::uint32_t>(k), static_cast<std::uint32_t>(j)});
        }
    }
    std::sort(refs.begin(), refs.end(), [](const SeedRef& a, const SeedRef& b) {
        return std::tie(a.state, a.comparison, a.index) < std::tie(b.state, b.comparison, b.index);
    });
    const auto start = limits.started.value_or(std::chrono::steady_clock::now());
    const auto elapsed = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(); };

    JourneyResult out;
    out.comparisons.resize(count);
    const bool many = refs.size() > kInlineSeeds;
    std::vector<std::uint64_t> seed_bits(many ? (states + 63) / 64 : 0);
    for (const SeedRef& ref : refs)
        if (many) seed_bits[ref.state >> 6] |= std::uint64_t{1} << (ref.state & 63);
    // Per comparison: seeds by (access, index) and the first not yet settled, settled flags, best and winner.
    std::vector<std::vector<std::uint32_t>> order(count);
    std::vector<std::vector<std::uint8_t>> settled(count);
    std::vector<std::size_t> next_unsettled(count, 0);
    std::vector<double> best(count, kInf);
    std::vector<std::uint8_t> done(count, 0), now(count, 0);
    std::size_t seed_bytes = many ? seed_bits.size() * sizeof(std::uint64_t) + refs.size() * sizeof(SeedRef) : 0;
    for (std::size_t k = 0; k < count; ++k) {
        const auto& seeds = comparisons[k].seeds;
        order[k].resize(seeds.size());
        std::iota(order[k].begin(), order[k].end(), 0U);
        std::stable_sort(order[k].begin(), order[k].end(),
                         [&](std::uint32_t a, std::uint32_t b) { return seeds[a].access < seeds[b].access; });
        settled[k].assign(seeds.size(), 0);
        if (many) seed_bytes += seeds.size() * (sizeof(std::uint32_t) + 1 + sizeof(Spot));
    }

    // Coverage: the bound L (its hull is part of the search's memory).
    const bool judging = count > 0;
    std::optional<EffortBound> bound;
    if (judging) bound.emplace(params);
    const std::size_t base = net.bytes() + states * sizeof(double) + n * sizeof(std::int8_t) +
                             vertices * sizeof(std::int64_t) + seed_bytes + (bound ? bound->bytes() : 0);
    const auto fits = [&](std::size_t bytes) { return limits.memory_limit_bytes == 0 || bytes <= limits.memory_limit_bytes; };
    const char* phase = "search";
    std::vector<Entry> heap;
    std::vector<Record> gap_records, edge_records;
    const auto held = [&] {
        return base + (heap.capacity() + gap_records.capacity() + edge_records.capacity()) * sizeof(Entry);
    };
    static_assert(sizeof(Record) == sizeof(Entry));
    const auto finish = [&] {
        out.runtime_s = elapsed();
        out.gap_records = gap_records.size();
        out.edge_records = edge_records.size();
        return std::move(out);
    };
    const auto stop = [&](const char* why) {
        out.status = Status::kLimit;
        out.limit = why;
        out.limit_phase = phase;
        for (std::size_t k = 0; k < count; ++k) {
            if (done[k]) continue;
            out.comparisons[k] = ComparisonResult{};
            out.comparisons[k].status = Status::kLimit;
            out.comparisons[k].limit = why;
            out.comparisons[k].limit_phase = phase;
        }
        return finish();
    };
    if (!fits(base + kMinHeap * sizeof(Entry))) return stop("memory");
    out.dist.assign(states, kInf);
    out.next_dir.assign(n, -1);
    out.next_state.assign(vertices, -1);
    heap.reserve(kMinHeap);
    out.peak_bytes = held();

    // Grows a buffer for one more entry, the old buffer and the new counted while it doubles; false when the
    // memory limit forbids it.
    const auto grow = [&](auto& buffer, std::size_t first) {
        if (buffer.size() < buffer.capacity()) return true;
        const std::size_t grown = std::max(first, 2 * buffer.capacity());
        const std::size_t during = held() + grown * sizeof(Entry);
        if (!fits(during)) return false;
        buffer.reserve(grown);
        out.peak_bytes = std::max(out.peak_bytes, during);
        return true;
    };
    const auto room = [&] { return grow(heap, kMinHeap); };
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

    const auto spot = [&](std::size_t s) {
        if (s < n) {
            const long r = static_cast<long>(s / grid.cols), c = static_cast<long>(s % grid.cols);
            return Spot{grid.centre_x(c), grid.centre_y(r), static_cast<double>(grid.elevation[s]), r, c};
        }
        return Spot{net.x(s - n), net.y(s - n), net.z(s - n), -1, -1};
    };
    const auto standable_state = [&](std::size_t s) {
        return s < n ? grid.standable(static_cast<long>(s / grid.cols), static_cast<long>(s % grid.cols))
                     : !std::isnan(net.z(s - n));
    };
    const auto void_state = [&](std::size_t s) {
        return s < n ? grid.lacks_elevation(static_cast<long>(s / grid.cols), static_cast<long>(s % grid.cols))
                     : std::isnan(net.z(s - n));
    };

    // Coverage: L(p, x) from a seed's spot to a state's; between cells the distance is cell_m x the offset.
    const double flat = judging ? bound->flat() : 0.0;
    const auto reach = [&](const Spot& from, const Spot& to) {
        const double horizontal =
            from.row >= 0 && to.row >= 0
                ? grid.cell_m * std::hypot(static_cast<double>(to.row - from.row), static_cast<double>(to.col - from.col))
                : std::hypot(to.x - from.x, to.y - from.y);
        return (*bound)(horizontal, to.z - from.z);
    };
    std::vector<std::vector<Spot>> seed_spots(count);
    bool lazy = false;
    for (std::size_t k = 0; k < count; ++k) {
        for (const Seed& seed : comparisons[k].seeds) seed_spots[k].push_back(spot(seed.state));
        lazy = lazy || comparisons[k].seeds.size() > 1;
    }
    // One-seed comparisons: the least dist + L over gap movements and over edge states (less a cell at the flat
    // bound for a cell), as the search goes.
    std::vector<double> gap_least(count, kInf), edge_least(count, kInf);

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
    // Whether the states that can reach g border a movement closed only by missing elevation (or g lacks it),
    // and include an edge state.
    bool goal_gap = void_state(goal), goal_edge = false;
    bool recording_failed = false;
    const auto any_lazy_open = [&] {
        for (std::size_t k = 0; k < count; ++k)
            if (!done[k] && comparisons[k].seeds.size() > 1) return true;
        return false;
    };
    // A movement closed only by missing elevation, into a settled state at `dist` from state w.
    const auto border = [&](std::size_t w, double dist) {
        goal_gap = true;
        if (!judging) return;
        const Spot at = spot(w);
        for (std::size_t k = 0; k < count; ++k)
            if (!done[k] && comparisons[k].seeds.size() == 1)
                gap_least[k] = std::min(gap_least[k], dist + (comparisons[k].seeds[0].access + reach(seed_spots[k][0], at)));
        if (lazy && any_lazy_open()) {
            if (!grow(gap_records, kMinRecords)) {
                recording_failed = true;
                return;
            }
            gap_records.push_back({w, dist});
        }
    };
    // Connector k is closed only by missing elevation: its cell is no barrier, and it or the node lacks a height.
    const auto connector_void = [&](std::size_t k) {
        const auto c = static_cast<std::size_t>(net.conn_cell[k]);
        return grid.mask[c] != kBarrier &&
               (std::isnan(grid.elevation[c]) || std::isnan(net.z(static_cast<std::size_t>(net.conn_node[k]))));
    };
    const auto is_seed = [&](std::size_t s) {
        if (many) return ((seed_bits[s >> 6] >> (s & 63)) & 1U) != 0;
        for (const SeedRef& ref : refs)
            if (ref.state == s) return true;
        return false;
    };
    // The least access over comparison k's seeds not yet settled.
    const auto least_unsettled = [&](std::size_t k) {
        auto& i = next_unsettled[k];
        while (i < order[k].size() && settled[k][order[k][i]]) ++i;
        return i < order[k].size() ? comparisons[k].seeds[order[k][i]].access : kInf;
    };

    // Decides comparison k (its best is final and every cheaper journey would pass a state settled): status,
    // cost and coverage flags (none for a cost of 0, which nothing beats). Records count up to now, those of
    // states at most its cost away.
    const auto decide = [&](std::size_t k) {
        done[k] = 1;
        auto& result = out.comparisons[k];
        result.status = Status::kOptimal;
        result.cost = best[k];
        if (!(best[k] > 0)) return;
        if (comparisons[k].seeds.size() == 1) {
            result.elevation_gap = gap_least[k] < best[k];
            result.grid_edge = edge_least[k] < best[k];
            return;
        }
        const auto& seeds = comparisons[k].seeds;
        const double began = elapsed();
        // dist + (L_k(x) - slack) < cost; seeds by access, none past one whose access alone fails (L >= 0).
        const auto cheaper = [&](const Record& record, double slack) {
            const Spot at = spot(record.state);
            for (const std::uint32_t j : order[k]) {
                const double access = seeds[j].access;
                if (!(record.dist + (access - slack) < best[k])) return false;
                if (record.dist + ((access + reach(seed_spots[k][j], at)) - slack) < best[k]) return true;
            }
            return false;
        };
        for (const Record& record : gap_records)
            if (record.dist <= best[k] && cheaper(record, 0.0)) {
                result.elevation_gap = true;
                break;
            }
        for (const Record& record : edge_records)
            if (record.dist <= best[k] && cheaper(record, record.state < n ? grid.cell_m * flat : 0.0)) {
                result.grid_edge = true;
                break;
            }
        out.records_s += elapsed() - began;
    };

    if (standable_state(goal)) {
        bool open = count == 0;
        for (const SeedRef& ref : refs) open = open || standable_state(ref.state) || void_state(ref.state);
        if (open) {
            out.dist[goal] = 0.0;
            heap.push_back({0.0, goal});
        }
    }
    while (!heap.empty()) {
        std::pop_heap(heap.begin(), heap.end(), later);
        const Entry top = heap.back();
        heap.pop_back();
        if (top.cost > out.dist[top.cell]) continue;  // stale (lazy deletion)
        if (limits.max_expansions && out.expanded >= limits.max_expansions) return stop("expansions");
        if (out.expanded % kTimeCheckEvery == 0 && elapsed() > limits.time_limit_s) return stop("time");
        ++out.expanded;
        const double d = top.cost;
        if (count && is_seed(top.cell)) {
            const auto first = std::lower_bound(refs.begin(), refs.end(), top.cell,
                                                [](const SeedRef& ref, std::size_t s) { return ref.state < s; });
            for (auto it = first; it != refs.end() && it->state == top.cell; ++it) {
                settled[it->comparison][it->index] = 1;
                if (done[it->comparison]) continue;
                auto& result = out.comparisons[it->comparison];
                const double total = comparisons[it->comparison].seeds[it->index].access + d;
                if (total < best[it->comparison] ||
                    (total == best[it->comparison] && static_cast<std::int64_t>(it->index) < result.seed)) {
                    best[it->comparison] = total;
                    result.seed = it->index;
                }
            }
        }
        bool all_done = count > 0;
        for (std::size_t k = 0; k < count; ++k) {
            now[k] = !done[k] && best[k] < d + least_unsettled(k) && best[k] <= d;
            all_done = all_done && (done[k] || now[k]);
        }
        if (judging && judge_edge && edge_state(top.cell)) {
            goal_edge = true;
            const Spot at = spot(top.cell);
            const double slack = top.cell < n ? grid.cell_m * flat : 0.0;  // a cell: one cell less, at the flat bound
            for (std::size_t k = 0; k < count; ++k)
                if (!done[k] && (!now[k] || d <= best[k]) && comparisons[k].seeds.size() == 1)
                    edge_least[k] = std::min(edge_least[k],
                                             d + ((comparisons[k].seeds[0].access + reach(seed_spots[k][0], at)) - slack));
            if (lazy && any_lazy_open()) {
                if (grow(edge_records, kMinRecords)) {
                    edge_records.push_back({top.cell, d});
                } else {
                    recording_failed = true;
                }
            }
        }
        if (recording_failed) return stop("memory");
        for (std::size_t k = 0; k < count; ++k)
            if (now[k]) decide(k);
        if (all_done) break;
        if (top.cell >= n) {  // a vertex v: its neighbours u charge u -> v, its connectors' cells c -> v
            const std::size_t v = top.cell - n;
            for (auto k = net.offsets[v]; k < net.offsets[v + 1]; ++k) {
                const std::size_t u = static_cast<std::size_t>(net.target[k]);
                if (std::isnan(net.z(u))) border(n + u, d);
                if (!relax(n + u, d + net.in_cost[k], [&] { out.next_state[u] = static_cast<std::int64_t>(top.cell); }))
                    return stop("memory");
            }
            for (auto i = net.node_conn[v]; i < net.node_conn[v + 1]; ++i) {
                const auto k = static_cast<std::size_t>(net.conn_of[i]);
                const auto c = static_cast<std::size_t>(net.conn_cell[k]);
                if (connector_void(k)) border(c, d);
                if (!relax(c, d + net.to_node[k], [&] { out.next_dir[c] = static_cast<std::int8_t>(kDirections + net.conn_rank[k]); }))
                    return stop("memory");
            }
        } else {
            const long row = static_cast<long>(top.cell / grid.cols), col = static_cast<long>(top.cell % grid.cols);
            for (int dir = 0; dir < kDirections; ++dir) {
                // u steps in direction dir onto v = top.cell.
                const long ur = row - kDr[dir], uc = col - kDc[dir];
                if (!grid.inside(ur, uc)) continue;
                const double step = step_effort(grid, params, ur, uc, dir);
                if (!std::isfinite(step)) {
                    if (step_needs_elevation(grid, ur, uc, dir)) border(grid.index(ur, uc), d);
                    continue;
                }
                const std::size_t u = grid.index(ur, uc);
                if (!relax(u, d + step, [&] { out.next_dir[u] = static_cast<std::int8_t>(dir); })) return stop("memory");
            }
            if (net.has_connectors(top.cell)) {  // vertices walk to this cell's centre
                const auto [first, last] = net.cell_connectors(top.cell);
                for (std::size_t k = first; k < last; ++k) {
                    const auto v = static_cast<std::size_t>(net.conn_node[k]);
                    if (connector_void(k)) border(n + v, d);
                    if (!relax(n + v, d + net.to_cell[k], [&] { out.next_state[v] = static_cast<std::int64_t>(top.cell); }))
                        return stop("memory");
                }
            }
        }
        if (recording_failed) return stop("memory");
    }
    // The heap is empty (or every comparison decided): every state that can reach g within a comparison's
    // cost is settled.
    for (std::size_t k = 0; k < count; ++k)
        if (!done[k] && std::isfinite(best[k])) decide(k);
    out.runtime_s = elapsed();
    if (count == 0) return finish();

    // Comparisons no seed of which was reached: could missing elevation join a seed to g? A flood from its
    // seeds over open movements and those closed only by missing elevation (cells and nodes without it as
    // wildcards; grade still closes movements between known heights) until it reaches g or a state that can
    // reach g (finite dist). States it marks are not g's region (open movements alone would have joined them),
    // and states without elevation never are. Without a gap at g's region it cannot reach it, and runs only to
    // find an edge state (g's region holding one): it stops at the first.
    phase = "coverage";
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
    bool flooded_before = false;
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
            if (!room()) return stop("memory");
            mark(seed.state, true);
            edge_reached = edge_reached || edge_state(seed.state);
            heap.push_back({0.0, seed.state});
        }
        const auto settled_flood = [&] { return gap || (edge_reached && !goal_gap); };
        std::size_t flooded = 0;
        while (!settled_flood() && !heap.empty()) {
            const std::size_t state = heap.back().cell;
            heap.pop_back();
            if (++flooded % kTimeCheckEvery == 0 && elapsed() > limits.time_limit_s) return stop("time");
            if (state >= n) {
                const std::size_t v = state - n;
                for (auto e = net.offsets[v]; e < net.offsets[v + 1] && !settled_flood(); ++e) {
                    const auto u = static_cast<std::size_t>(net.target[e]);
                    if ((std::isfinite(net.out_cost[e]) || std::isnan(net.z(v)) || std::isnan(net.z(u))) &&
                        !reach_state(n + u))
                        return stop("memory");
                }
                for (auto i = net.node_conn[v]; i < net.node_conn[v + 1] && !settled_flood(); ++i) {
                    const auto c = static_cast<std::size_t>(net.conn_of[i]);
                    if ((std::isfinite(net.to_cell[c]) || connector_void(c)) &&
                        !reach_state(static_cast<std::size_t>(net.conn_cell[c])))
                        return stop("memory");
                }
                continue;
            }
            const long row = static_cast<long>(state / grid.cols), col = static_cast<long>(state % grid.cols);
            for (int dir = 0; dir < kDirections && !settled_flood(); ++dir) {
                const long wr = row + kDr[dir], wc = col + kDc[dir];
                if (!grid.inside(wr, wc)) continue;
                if (!std::isfinite(step_effort(grid, params, row, col, dir)) && !step_needs_elevation(grid, row, col, dir))
                    continue;
                if (!reach_state(grid.index(wr, wc))) return stop("memory");
            }
            if (!settled_flood() && net.has_connectors(state)) {
                const auto [first, last] = net.cell_connectors(state);
                for (std::size_t c = first; c < last && !settled_flood(); ++c)
                    if ((std::isfinite(net.to_node[c]) || connector_void(c)) &&
                        !reach_state(n + static_cast<std::size_t>(net.conn_node[c])))
                        return stop("memory");
            }
        }
        if (gap) {
            result.status = Status::kIncompleteCoverage;
        } else {
            result.edge_join = goal_edge && edge_reached;
        }
        done[k] = 1;
    }
    return finish();
}

JourneyResult journey(const GridView& grid, const EffortParams& params, std::size_t goal,
                      const std::vector<Comparison>& comparisons, Limits limits, const NetworkView& network,
                      Graph& graph, bool judge_edge) {
    params.check();
    if (!limits.started) limits.started = std::chrono::steady_clock::now();
    const auto elapsed = [&] {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - *limits.started).count();
    };
    const std::size_t build_bytes = Graph::estimate_bytes(grid, network);
    const auto stop = [&](const char* why) {
        JourneyResult out;
        out.status = Status::kLimit;
        out.limit = why;
        out.limit_phase = "graph";
        out.peak_bytes = why == std::string_view("memory") ? 0 : build_bytes;
        out.runtime_s = elapsed();
        out.comparisons.resize(comparisons.size());
        for (auto& result : out.comparisons) {
            result.status = Status::kLimit;
            result.limit = why;
            result.limit_phase = "graph";
        }
        return out;
    };
    graph = Graph();
    if (build_bytes) {  // no network: the search alone, as Phase 1
        if (limits.memory_limit_bytes && build_bytes > limits.memory_limit_bytes) return stop("memory");
        graph = Graph(grid, network, params);
        if (elapsed() > limits.time_limit_s) return stop("time");
    }
    JourneyResult out = journey(grid, params, goal, comparisons, limits, &graph, judge_edge);
    out.peak_bytes = std::max(out.peak_bytes, build_bytes);
    return out;
}

namespace {

SearchResult as_walk(JourneyResult&& journey) {
    SearchResult out;
    out.expanded = journey.expanded;
    out.peak_bytes = journey.peak_bytes;
    out.runtime_s = journey.runtime_s;
    if (journey.comparisons.empty()) {
        out.status = journey.status;
        out.limit = journey.limit;
        out.limit_phase = journey.limit_phase;
    } else {
        const ComparisonResult& walk = journey.comparisons.front();
        out.status = walk.status;
        out.limit = walk.limit;
        out.limit_phase = walk.limit_phase;
        out.cost = walk.cost;
        out.elevation_gap = walk.elevation_gap;
        out.grid_edge = walk.grid_edge;
        out.edge_join = walk.edge_join;
    }
    out.dist = std::move(journey.dist);
    out.next_dir = std::move(journey.next_dir);
    out.next_state = std::move(journey.next_state);
    return out;
}

std::vector<Comparison> one_walk(const GridView& grid, std::size_t source, std::size_t goal) {
    if (goal >= grid.size() || (source != kNoCell && source >= grid.size()))
        throw std::invalid_argument("source or goal lies outside the grid");
    if (source == kNoCell) return {};
    return {Comparison{{Seed{source, 0.0}}}};
}

}  // namespace

SearchResult reverse_dijkstra(const GridView& grid, const EffortParams& params, std::size_t source,
                              std::size_t goal, const Limits& limits, const Graph* graph, bool judge_edge) {
    const auto comparisons = one_walk(grid, source, goal);
    return as_walk(journey(grid, params, goal, comparisons, limits, graph, judge_edge));
}

SearchResult walk(const GridView& grid, const EffortParams& params, std::size_t source, std::size_t goal,
                  Limits limits, const NetworkView& network, Graph& graph, bool judge_edge) {
    const auto comparisons = one_walk(grid, source, goal);
    return as_walk(journey(grid, params, goal, comparisons, limits, network, graph, judge_edge));
}

}  // namespace least_effort
