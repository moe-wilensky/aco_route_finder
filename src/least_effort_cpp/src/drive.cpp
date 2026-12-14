#include "least_effort/drive.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>

namespace least_effort {

namespace {

struct Entry {
    double cost, minutes, metres;
    std::int64_t vertex, label;
    bool operator>(const Entry& o) const {
        if (cost != o.cost) return cost > o.cost;
        if (minutes != o.minutes) return minutes > o.minutes;
        if (metres != o.metres) return metres > o.metres;
        if (vertex != o.vertex) return vertex > o.vertex;
        return label > o.label;
    }
};

constexpr std::size_t kMinBuffer = 1024;
constexpr std::size_t kTimeCheckEvery = 1024;
constexpr double kInf = std::numeric_limits<double>::infinity();

}  // namespace

double drive_minutes(double length_m, double speed_kmh) { return length_m * 0.06 / speed_kmh; }

void DriveParams::check() const {
    if (classes == 0 || surfaces == 0 || speed_kmh.size() != classes * surfaces || effort.size() != surfaces)
        throw std::invalid_argument("the speed table must be classes x surfaces and effort one per surface");
    for (double s : speed_kmh)
        if (!(s > 0 && std::isfinite(s))) throw std::invalid_argument("speeds must be positive");
    for (double f : effort)
        if (!(f >= 0 && std::isfinite(f))) throw std::invalid_argument("effort fractions must not be negative");
}

DriveGraph::DriveGraph(const VehicleView& vehicle, const DriveParams& params) : node_count(vehicle.node_count) {
    params.check();
    const std::size_t m = vehicle.edge_count;
    offsets.assign(node_count + 1, 0);
    for (std::size_t e = 0; e < m; ++e) {
        const auto a = vehicle.edges[2 * e], b = vehicle.edges[2 * e + 1];
        if (a < 0 || b < 0 || static_cast<std::size_t>(a) >= node_count || static_cast<std::size_t>(b) >= node_count)
            throw std::invalid_argument("an edge names a vertex outside the nodes");
        const auto c = vehicle.edge_class[e], s = vehicle.edge_surface[e];
        if (c < 0 || s < 0 || static_cast<std::size_t>(c) >= params.classes ||
            static_cast<std::size_t>(s) >= params.surfaces)
            throw std::invalid_argument("an edge's class or surface lies outside the speed table");
        if (!(vehicle.length_m[e] >= 0 && std::isfinite(vehicle.length_m[e])))
            throw std::invalid_argument("edge lengths must be finite and not negative");
        ++offsets[static_cast<std::size_t>(a) + 1];
    }
    for (std::size_t v = 0; v < node_count; ++v) offsets[v + 1] += offsets[v];
    target.resize(m);
    edge.resize(m);
    cost.resize(m);
    minutes.resize(m);
    metres.resize(m);
    flags.resize(m);
    std::vector<std::int64_t> next(offsets.begin(), offsets.end() - 1);
    for (std::size_t e = 0; e < m; ++e) {
        const auto k = static_cast<std::size_t>(next[static_cast<std::size_t>(vehicle.edges[2 * e])]++);
        const auto s = static_cast<std::size_t>(vehicle.edge_surface[e]);
        const double speed = params.speed_kmh[static_cast<std::size_t>(vehicle.edge_class[e]) * params.surfaces + s];
        target[k] = vehicle.edges[2 * e + 1];
        edge[k] = static_cast<std::int32_t>(e);
        minutes[k] = drive_minutes(vehicle.length_m[e], speed);
        cost[k] = minutes[k] * params.effort[s];
        metres[k] = vehicle.length_m[e];
        flags[k] = vehicle.edge_flags[e];
    }
}

std::size_t DriveGraph::estimate_bytes(const VehicleView& vehicle) {
    return (vehicle.node_count + 1) * 2 * sizeof(std::int64_t) +
           vehicle.edge_count * (2 * sizeof(std::int32_t) + 3 * sizeof(double) + sizeof(std::uint8_t));
}

std::size_t DriveGraph::bytes() const {
    return offsets.capacity() * sizeof(std::int64_t) + (target.capacity() + edge.capacity()) * sizeof(std::int32_t) +
           (cost.capacity() + minutes.capacity() + metres.capacity()) * sizeof(double) + flags.capacity();
}

DriveResult drive(const VehicleView& vehicle, const DriveParams& params, std::size_t start, Policy policy,
                  const DriveCaps& caps, Limits limits) {
    params.check();
    if (start >= vehicle.node_count) throw std::invalid_argument("the start lies outside the vehicle network");
    if (!(caps.max_minutes >= 0 && std::isfinite(caps.max_minutes) && caps.max_metres >= 0 &&
          std::isfinite(caps.max_metres)))
        throw std::invalid_argument("caps must be finite and not negative");
    if (!limits.started) limits.started = std::chrono::steady_clock::now();
    const auto elapsed = [&] {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - *limits.started).count();
    };
    DriveResult out;
    const auto stop = [&](const char* why) {
        out.status = Status::kLimit;
        out.limit = why;
        out.limit_phase = "drive";
        out.runtime_s = elapsed();
        return std::move(out);
    };
    const auto fits = [&](std::size_t bytes) { return limits.memory_limit_bytes == 0 || bytes <= limits.memory_limit_bytes; };
    const std::size_t build_bytes = DriveGraph::estimate_bytes(vehicle);
    out.peak_bytes = build_bytes;
    if (!fits(build_bytes)) return stop("memory");
    const DriveGraph graph(vehicle, params);
    if (elapsed() > limits.time_limit_s) return stop("time");

    const std::size_t n = graph.vertices();
    const bool cap_minutes = caps.max_minutes > 0, cap_metres = caps.max_metres > 0;
    // Per vertex: best arrays and a front (a vector header each); fronts' entries are charged as they grow.
    const std::size_t base = graph.bytes() + n * (3 * sizeof(double) + sizeof(std::int64_t) + sizeof(std::vector<std::int64_t>));
    std::size_t front_bytes = 0;
    std::vector<std::uint8_t> dead;
    std::vector<Entry> heap;
    const auto held = [&] {
        return base + out.labels.capacity() * sizeof(DriveLabel) + dead.capacity() + heap.capacity() * sizeof(Entry) +
               front_bytes;
    };
    if (!fits(base + kMinBuffer * (sizeof(DriveLabel) + 1 + sizeof(Entry)))) return stop("memory");
    out.cost.assign(n, kInf);
    out.minutes.assign(n, kInf);
    out.metres.assign(n, kInf);
    out.label.assign(n, -1);
    out.labels.reserve(kMinBuffer);
    dead.reserve(kMinBuffer);
    heap.reserve(kMinBuffer);
    std::vector<std::vector<std::int64_t>> fronts(n);
    out.peak_bytes = std::max(out.peak_bytes, held());

    // Grows a buffer for one more entry, both old and new buffers counted while it doubles; false when the
    // memory limit forbids it.
    const auto grow = [&](auto& buffer, std::size_t entry_bytes) {
        if (buffer.size() < buffer.capacity()) return true;
        const std::size_t during = held() + 2 * buffer.capacity() * entry_bytes;
        if (!fits(during)) return false;
        buffer.reserve(2 * buffer.capacity());
        out.peak_bytes = std::max(out.peak_bytes, during);
        return true;
    };
    // a no dearer and using no more of each capped resource; on equal cost also no later in (minutes, metres)
    // order, so the label kept at a vertex is the least in heap order.
    const auto dominates = [&](const DriveLabel& a, double cost, double minutes, double metres) {
        return a.cost <= cost && (!cap_minutes || a.minutes <= minutes) && (!cap_metres || a.metres <= metres) &&
               (a.cost < cost || a.minutes < minutes || (a.minutes == minutes && a.metres <= metres));
    };
    // Offers a label; false when memory forbids it.
    const auto offer = [&](std::int64_t vertex, std::int64_t parent, std::int32_t edge, double cost, double minutes,
                           double metres) {
        if ((cap_minutes && minutes > caps.max_minutes) || (cap_metres && metres > caps.max_metres)) return true;
        auto& front = fronts[static_cast<std::size_t>(vertex)];
        for (const auto id : front)
            if (dominates(out.labels[static_cast<std::size_t>(id)], cost, minutes, metres)) return true;
        if (!grow(out.labels, sizeof(DriveLabel)) || !grow(dead, 1) || !grow(heap, sizeof(Entry))) return false;
        // Labels the new one dominates leave the front (and the heap, lazily).
        const DriveLabel fresh{cost, minutes, metres, vertex, parent, edge};
        std::erase_if(front, [&](std::int64_t id) {
            const auto& other = out.labels[static_cast<std::size_t>(id)];
            if (!dominates(fresh, other.cost, other.minutes, other.metres)) return false;
            dead[static_cast<std::size_t>(id)] = 1;
            return true;
        });
        const auto id = static_cast<std::int64_t>(out.labels.size());
        out.labels.push_back(fresh);
        dead.push_back(0);
        const std::size_t before = front.capacity();
        front.push_back(id);
        front_bytes += (front.capacity() - before) * sizeof(std::int64_t);
        if (!fits(held())) return false;
        out.peak_bytes = std::max(out.peak_bytes, held());
        heap.push_back({cost, minutes, metres, vertex, id});
        std::push_heap(heap.begin(), heap.end(), std::greater<Entry>());
        return true;
    };

    if (!offer(static_cast<std::int64_t>(start), -1, -1, 0.0, 0.0, 0.0)) return stop("memory");
    std::size_t pops = 0;
    while (!heap.empty()) {
        if (++pops % kTimeCheckEvery == 0 && elapsed() > limits.time_limit_s) return stop("time");
        std::pop_heap(heap.begin(), heap.end(), std::greater<Entry>());
        const Entry top = heap.back();
        heap.pop_back();
        if (dead[static_cast<std::size_t>(top.label)]) continue;
        if (limits.max_expansions && out.expanded >= limits.max_expansions) return stop("expansions");
        ++out.expanded;
        const auto v = static_cast<std::size_t>(top.vertex);
        if (out.label[v] < 0) {
            out.label[v] = top.label;
            out.cost[v] = top.cost;
            out.minutes[v] = top.minutes;
            out.metres[v] = top.metres;
        }
        for (auto k = static_cast<std::size_t>(graph.offsets[v]); k < static_cast<std::size_t>(graph.offsets[v + 1]); ++k) {
            if (policy == Policy::kConservative && (graph.flags[k] & kRoadUncertain)) continue;
            if (!offer(graph.target[k], top.label, graph.edge[k], top.cost + graph.cost[k], top.minutes + graph.minutes[k],
                       top.metres + graph.metres[k]))
                return stop("memory");
        }
    }
    out.runtime_s = elapsed();
    return out;
}

std::vector<std::int32_t> drive_path(const DriveResult& result, std::size_t vertex) {
    std::vector<std::int32_t> edges;
    if (vertex >= result.label.size()) return edges;
    for (auto id = result.label[vertex]; id >= 0 && result.labels[static_cast<std::size_t>(id)].parent >= 0;
         id = result.labels[static_cast<std::size_t>(id)].parent)
        edges.push_back(result.labels[static_cast<std::size_t>(id)].edge);
    std::reverse(edges.begin(), edges.end());
    return edges;
}

}  // namespace least_effort
