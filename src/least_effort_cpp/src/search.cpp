#include "least_effort/search.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <stdexcept>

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
        case Status::kLimit: return "limit";
    }
    return "?";
}

SearchResult reverse_dijkstra(const GridView& grid, const EffortParams& params, std::size_t source,
                              std::size_t goal, const Limits& limits) {
    params.check();
    if (!(grid.cell_m > 0 && std::isfinite(grid.cell_m))) throw std::invalid_argument("cell size must be positive");
    if (goal >= grid.size() || (source != kNoCell && source >= grid.size()))
        throw std::invalid_argument("source or goal lies outside the grid");
    const auto start = std::chrono::steady_clock::now();
    const auto elapsed = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(); };

    SearchResult out;
    const std::size_t n = grid.size();
    const std::size_t base = n * (sizeof(double) + sizeof(std::int8_t));
    const auto fits = [&](std::size_t bytes) { return limits.memory_limit_bytes == 0 || bytes <= limits.memory_limit_bytes; };
    const auto stop = [&](const char* why) {
        out.status = Status::kLimit;
        out.limit = why;
        out.runtime_s = elapsed();
        return std::move(out);
    };
    if (!fits(base + kMinHeap * sizeof(Entry))) return stop("memory");
    out.dist.assign(n, std::numeric_limits<double>::infinity());
    out.next_dir.assign(n, -1);
    std::vector<Entry> heap;
    heap.reserve(kMinHeap);
    out.peak_bytes = base + heap.capacity() * sizeof(Entry);

    const long goal_row = static_cast<long>(goal / grid.cols), goal_col = static_cast<long>(goal % grid.cols);
    const bool reachable = grid.standable(goal_row, goal_col) &&
                           (source == kNoCell || grid.standable(static_cast<long>(source / grid.cols),
                                                                static_cast<long>(source % grid.cols)));
    if (reachable) {
        out.dist[goal] = 0.0;
        heap.push_back({0.0, goal});
    }
    const std::greater<Entry> later;
    while (!heap.empty()) {
        std::pop_heap(heap.begin(), heap.end(), later);
        const Entry top = heap.back();
        heap.pop_back();
        if (top.cost > out.dist[top.cell]) continue;  // stale (lazy deletion)
        if (limits.max_expansions && out.expanded >= limits.max_expansions) return stop("expansions");
        if (out.expanded % kTimeCheckEvery == 0 && elapsed() > limits.time_limit_s) return stop("time");
        ++out.expanded;
        if (top.cell == source) {
            out.status = Status::kOptimal;
            out.cost = top.cost;
            out.runtime_s = elapsed();
            return out;
        }
        const long row = static_cast<long>(top.cell / grid.cols), col = static_cast<long>(top.cell % grid.cols);
        for (int dir = 0; dir < kDirections; ++dir) {
            // u steps in direction dir onto v = top.cell.
            const long ur = row - kDr[dir], uc = col - kDc[dir];
            if (!grid.inside(ur, uc)) continue;
            const double step = step_effort(grid, params, ur, uc, dir);
            if (!std::isfinite(step)) continue;
            const std::size_t u = grid.index(ur, uc);
            const double cost = top.cost + step;
            if (cost < out.dist[u]) {
                if (heap.size() == heap.capacity()) {
                    // The old buffer is freed only after the new one is filled: both count.
                    const std::size_t grown = 2 * heap.capacity();
                    const std::size_t during = base + (heap.capacity() + grown) * sizeof(Entry);
                    if (!fits(during)) return stop("memory");
                    heap.reserve(grown);
                    out.peak_bytes = std::max(out.peak_bytes, during);
                }
                out.dist[u] = cost;
                out.next_dir[u] = static_cast<std::int8_t>(dir);
                heap.push_back({cost, u});
                std::push_heap(heap.begin(), heap.end(), later);
            }
        }
    }
    // Heap empty: every cell that can reach g is settled.
    out.status = source == kNoCell ? Status::kOptimal : Status::kExhausted;
    out.runtime_s = elapsed();
    return out;
}

}  // namespace least_effort
