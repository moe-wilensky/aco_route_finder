// Core tests without Python: `ctest --test-dir src/least_effort_cpp/build`.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include "least_effort/core.hpp"
#include "least_effort/drive.hpp"
#include "least_effort/effort.hpp"
#include "least_effort/network.hpp"
#include "least_effort/passable.hpp"
#include "least_effort/routing.hpp"
#include "least_effort/search.hpp"
#include "least_effort/terrain.hpp"

namespace {

using namespace least_effort;

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

bool near(double a, double b, double rel = 1e-12) { return std::abs(a - b) <= rel * std::max(std::abs(a), std::abs(b)); }

// Directions (kDr, kDc): 3 west, 4 east, 7 south-east.
constexpr int kEast = 4, kSouthEast = 7;

EffortParams defaults() { return {80.0, 0.45, 0.45, 1.5, {0, .15, .30, .50, .70, 1.0}, {1, 1, 1.15, 1.5, 2, 3}}; }

struct Grid {
    std::vector<float> z;
    std::vector<std::uint8_t> mask;
    std::size_t rows, cols;
    Grid(std::size_t r, std::size_t c, float value = 0.f) : z(r * c, value), mask(r * c, kOpen), rows(r), cols(c) {}
    GridView view() const { return {z.data(), mask.data(), rows, cols, 10.0}; }
    std::size_t at(std::size_t r, std::size_t c) const { return r * cols + c; }
};

void test_checksum() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> z{1.f, 2.f, nan, 4.5f, nan, 6.f};
    std::vector<std::uint8_t> mask{0, 1, 2, 0, 1, 0};
    const auto c = checksum({z.data(), mask.data(), 2, 3});
    check(c.rows == 2 && c.cols == 3, "shape");
    check(c.nan_count == 2, "nan count");
    check(std::abs(c.finite_sum - 13.5) < 1e-12, "finite sum");
    check(c.barrier_count == 2, "barrier count");
    check(c.unknown_count == 1, "unknown count");
}

void test_step_effort() {
    const auto p = defaults();
    Grid flat(3, 3);
    check(near(step_effort(flat.view(), p, 1, 1, kEast), 10.0 / 80 * 1.5), "flat orthogonal step");
    check(near(step_effort(flat.view(), p, 1, 1, kSouthEast), 10.0 * std::sqrt(2.0) / 80 * 1.5), "flat diagonal step");
    check(near(minetti(0.1), 5.968214), "Minetti at 10%");

    Grid ramp(3, 3);  // rises 1 m per cell eastwards: 10%
    for (std::size_t r = 0; r < 3; ++r)
        for (std::size_t c = 0; c < 3; ++c) ramp.z[ramp.at(r, c)] = static_cast<float>(c);
    check(near(step_effort(ramp.view(), p, 1, 0, kEast), std::hypot(10.0, 1.0) / 80 * (5.968214 / 3.6) * 1.5),
          "uphill 10% step");
    check(step_effort(ramp.view(), p, 1, 1, kEast) > step_effort(ramp.view(), p, 1, 2, 3), "uphill dearer than downhill");

    Grid cliff(3, 3);
    cliff.z[cliff.at(1, 2)] = 5.f;  // 50% over 10 m
    check(std::isinf(step_effort(cliff.view(), p, 1, 1, kEast)), "grade over the limit is infeasible");

    Grid corner(3, 3);
    corner.mask[corner.at(1, 2)] = kBarrier;  // touched by the diagonal (1,1) -> (2,2)
    check(std::isinf(step_effort(corner.view(), p, 1, 1, kSouthEast)), "diagonal past a barrier corner");
    corner.mask[corner.at(1, 2)] = kUnknown;
    check(std::isfinite(step_effort(corner.view(), p, 1, 1, kSouthEast)), "unknown corner is passable");
    corner.mask[corner.at(1, 2)] = kInactive;
    check(std::isfinite(step_effort(corner.view(), p, 1, 1, kSouthEast)), "inactive corner is no barrier");
    check(std::isinf(step_effort(corner.view(), p, 1, 1, kEast)), "inactive cell cannot be stood on");
    corner.z[corner.at(1, 2)] = std::numeric_limits<float>::quiet_NaN();
    check(!step_needs_elevation(corner.view(), 1, 1, kEast), "an inactive cell is not missing elevation");
    corner.mask[corner.at(1, 2)] = kUnknown;
    corner.z[corner.at(2, 2)] = std::numeric_limits<float>::quiet_NaN();
    check(std::isinf(step_effort(corner.view(), p, 1, 1, kSouthEast)), "no elevation at the end");

    Grid skip(3, 3);  // a 2:1 step (1,0) -> (2,2) crosses (1,1) and (2,1)
    check(step_open(skip.view(), 1, 0, 13), "open long step");
    skip.mask[skip.at(1, 1)] = kInactive;
    check(!step_open(skip.view(), 1, 0, 13), "a long step does not cross an inactive cell");

    Grid tilt(3, 3);  // rises 1 m per row southwards
    for (std::size_t r = 0; r < 3; ++r)
        for (std::size_t c = 0; c < 3; ++c) tilt.z[tilt.at(r, c)] = static_cast<float>(r);
    check(near(cross_slope(tilt.view(), 1, 0, kEast), 0.1), "cross slope of an eastward step");
    check(near(cross_slope(tilt.view(), 0, 0, kEast), (1.0 - 0.0) / 10), "cross slope with one side off the grid");
}

void test_search() {
    const auto p = defaults();
    Grid flat(5, 5);
    {
        const auto grid = flat.view();
        const auto source = flat.at(2, 1), goal = flat.at(2, 3);
        const std::vector<Comparison> duplicates = {{{{source, 3.}, {source, 0.}, {source, 0.}}}};
        const auto baseline = journey(grid, p, goal, duplicates, {}).comparisons.front();
        Limits limits;
        limits.guidance = Guidance::elevation;
        for (bool reverse : {false, true}) {
            limits.reverse_astar = reverse;
            const auto guided = journey(grid, p, goal, duplicates, limits).comparisons.front();
            check(guided.seed == 1 && near(guided.cost, baseline.cost) &&
                  guided.grid_edge == baseline.grid_edge && guided.elevation_gap == baseline.elevation_gap,
                  "duplicate arrivals keep the first cheapest seed and independent coverage");

            // The west cell's allowance makes it competitive even one ulp
            // past C. Only equality qualifies, regardless of the slack.
            const auto edge = flat.at(2, 0), middle = flat.at(2, 2);
            const double d = reverse_dijkstra(grid, p, edge, middle, {}).cost;
            for (double cap : {std::nextafter(d, 0.), d}) {
                const std::vector<Comparison> seeds = {{{{edge, 0.}, {middle, cap}}}};
                const auto j1 = journey(grid, p, middle, seeds, {}).comparisons.front();
                const auto test = journey(grid, p, middle, seeds, limits).comparisons.front();
                check(j1.grid_edge == (d == cap) && test.grid_edge == j1.grid_edge,
                      "boundary slack cannot extend the exact remaining-distance cutoff");
            }
        }
        Graph graph;
        JourneyResult result;
        ComparisonResult run;
        SearchCore core(grid, graph, p, limits, result, std::chrono::steady_clock::now());
        check(core.initialize(0), "initialize reopening fixture");
        core.reset(&run, [](auto) { return 0.; });
        Entry entry{};
        check(core.seed(source, 3.) && core.pop_astar(entry, kInf) && core.seed(source, 1.) &&
              core.pop_astar(entry, kInf) && entry.cost == 1. && run.reopened == 1,
              "an improved closed label reopens");

        // Simulate expiration during dense J3 work without a wall-clock tolerance.
        limits.time_limit_s = -1;
        result.expanded = 16;
        check(core.limit() && std::strcmp(core.limit(), "time") == 0, "J3 checks before 1024 expansions");
        bool interrupted = false;
        try {
            for (std::size_t i = 1; i <= 256; ++i) core.check_seed_deadline(i);
        } catch (const Deadline&) {
            interrupted = true;
        }
        check(interrupted, "dense J3 seed scans check the deadline inside an expansion");
    }
    auto r = reverse_dijkstra(flat.view(), p, flat.at(2, 0), flat.at(2, 4), {});
    check(r.status == Status::kOptimal, "flat search is optimal");
    check(near(r.cost, 4 * 10.0 / 80 * 1.5), "flat search cost");
    const auto path = reconstruct(flat.view(), Graph{}, r, flat.at(2, 0), flat.at(2, 4));
    check(path.states.size() == 5 && path.states.front() == flat.at(2, 0) && path.states.back() == flat.at(2, 4),
          "flat path");
    check(near(path.length_m, 40.0), "flat path length");
    check(r.peak_bytes >= 25 * 9 + EffortBound(p).bytes() && EffortBound(p).bytes() > 0,
          "peak bytes cover dist, next_dir and the coverage bound's hull");

    Grid wall(5, 5);
    for (std::size_t row = 0; row < 5; ++row) wall.mask[wall.at(row, 2)] = kBarrier;
    r = reverse_dijkstra(wall.view(), p, wall.at(2, 0), wall.at(2, 4), {});
    check(r.status == Status::kExhausted && std::isinf(r.cost), "a wall makes it infeasible");
    check(r.edge_join, "both sides of a wall across the grid reach its edge");
    Grid moat(7, 7);  // the goal (3, 3) ringed by barriers away from the edge: no walk outside can join it
    for (std::size_t k = 2; k <= 4; ++k)
        moat.mask[moat.at(2, k)] = moat.mask[moat.at(4, k)] = moat.mask[moat.at(k, 2)] = moat.mask[moat.at(k, 4)] = kBarrier;
    r = reverse_dijkstra(moat.view(), p, moat.at(0, 0), moat.at(3, 3), {});
    check(r.status == Status::kExhausted && !r.edge_join, "a goal ringed away from the edge");
    r = reverse_dijkstra(moat.view(), p, moat.at(3, 3), moat.at(0, 0), {});
    check(r.status == Status::kExhausted && !r.edge_join, "a source ringed away from the edge");
    // The edge flood is work of its own: from the centre of a 600 x 600 grid it outgrows the first heap buffer
    // before it meets the edge, so a limit just above the arrays stops it; a fixed area never runs it.
    Grid split(600, 600);
    for (std::size_t row = 0; row < 600; ++row) split.mask[split.at(row, 598)] = kBarrier;
    Limits arrays_only;
    arrays_only.memory_limit_bytes = split.z.size() * 9 + 1024 * 16 + EffortBound(p).bytes();  // + the bound's hull
    r = reverse_dijkstra(split.view(), p, split.at(300, 300), split.at(300, 599), arrays_only);
    check(r.status == Status::kLimit && std::strcmp(r.limit_phase, "coverage") == 0, "the edge flood has a cost");
    r = reverse_dijkstra(split.view(), p, split.at(300, 300), split.at(300, 599), arrays_only, nullptr, false);
    check(r.status == Status::kExhausted && !r.edge_join && !r.grid_edge, "a fixed area runs no edge flood");
    r = reverse_dijkstra(split.view(), p, split.at(300, 300), split.at(300, 599), {});
    check(r.status == Status::kExhausted && r.edge_join, "the flood from the centre meets the edge");

    Grid diagonal(5, 5);  // barriers on the diagonal: only corner-cutting would get through
    for (std::size_t k = 0; k < 5; ++k) diagonal.mask[diagonal.at(k, k)] = kBarrier;
    r = reverse_dijkstra(diagonal.view(), p, diagonal.at(4, 0), diagonal.at(0, 4), {});
    check(r.status == Status::kExhausted, "diagonal barrier line holds");

    const float nan = std::numeric_limits<float>::quiet_NaN();
    Grid gap(5, 5);  // a column without elevation: no path as loaded, but the data may hide one
    for (std::size_t row = 0; row < 5; ++row) gap.z[gap.at(row, 2)] = nan;
    r = reverse_dijkstra(gap.view(), p, gap.at(2, 0), gap.at(2, 4), {});
    check(r.status == Status::kIncompleteCoverage && std::isinf(r.cost), "missing elevation is incomplete coverage");
    check(std::strcmp(status_name(r.status), "exhausted_incomplete_coverage") == 0, "incomplete coverage name");
    Grid walled = gap;  // a barrier column closes the source's side
    for (std::size_t row = 0; row < 5; ++row) walled.mask[walled.at(row, 1)] = kBarrier;
    r = reverse_dijkstra(walled.view(), p, walled.at(2, 0), walled.at(2, 4), {});
    check(r.status == Status::kExhausted, "a barrier on the source's side proves it infeasible");
    r = reverse_dijkstra(walled.view(), p, walled.at(2, 4), walled.at(2, 0), {});
    check(r.status == Status::kExhausted, "a barrier on the goal's side proves it infeasible");
    Grid hole(5, 5);
    hole.z[hole.at(2, 0)] = nan;
    r = reverse_dijkstra(hole.view(), p, hole.at(2, 0), hole.at(2, 4), {});
    check(r.status == Status::kIncompleteCoverage, "a source without elevation is incomplete coverage");
    r = reverse_dijkstra(hole.view(), p, hole.at(2, 4), hole.at(2, 0), {});
    check(r.status == Status::kIncompleteCoverage, "a goal without elevation is incomplete coverage");
    r = reverse_dijkstra(hole.view(), p, hole.at(2, 0), hole.at(2, 0), {});
    check(r.status == Status::kIncompleteCoverage, "a walk on one cell without elevation");
    hole.mask[hole.at(2, 0)] = kBarrier;
    r = reverse_dijkstra(hole.view(), p, hole.at(2, 0), hole.at(2, 4), {});
    check(r.status == Status::kExhausted, "a barrier source is infeasible");
    Grid river(5, 5);  // a barrier column with a void on each side: the voids do not join the sides
    for (std::size_t row = 0; row < 5; ++row) river.mask[river.at(row, 2)] = kBarrier;
    river.z[river.at(0, 0)] = river.z[river.at(0, 4)] = nan;
    r = reverse_dijkstra(river.view(), p, river.at(2, 0), river.at(2, 4), {});
    check(r.status == Status::kExhausted, "voids on both sides of a river hide no path");

    // The source-side flood stops at the memory limit: g's side (column 99) borders a void at (0, 99),
    // the barrier column 98 shuts the source's 98 columns off, and only the flood's stack outgrows the
    // first heap buffer (1024 entries of 16 bytes).
    Grid big(100, 100);
    for (std::size_t row = 0; row < 100; ++row) big.mask[big.at(row, 98)] = kBarrier;
    big.z[big.at(0, 99)] = nan;
    r = reverse_dijkstra(big.view(), p, big.at(50, 0), big.at(50, 99), {});
    const std::size_t first = big.z.size() * 9 + 1024 * 16 + EffortBound(p).bytes();
    check(r.status == Status::kExhausted && r.peak_bytes > first, "the flood proves it and grows the stack");
    Limits snug;
    snug.memory_limit_bytes = first;
    r = reverse_dijkstra(big.view(), p, big.at(50, 0), big.at(50, 99), snug);
    check(r.status == Status::kLimit && std::strcmp(r.limit, "memory") == 0, "the flood stops at the memory limit");
    check(std::strcmp(r.limit_phase, "coverage") == 0 && !r.elevation_gap && !r.grid_edge, "a flood's limit is its phase's");

    Grid corner(3, 3);  // (0, 1) lacks elevation; (0, 0) and (1, 1) are barriers
    corner.z[corner.at(0, 1)] = nan;
    corner.mask[corner.at(0, 0)] = corner.mask[corner.at(1, 1)] = kBarrier;
    check(!step_needs_elevation(corner.view(), 1, 0, 2), "a barrier corner closes the step, not the missing data");
    check(step_needs_elevation(corner.view(), 0, 2, 3), "an orthogonal step onto missing elevation");
    check(!step_needs_elevation(corner.view(), 1, 2, 3), "a barrier end closes the step");
    check(!step_needs_elevation(corner.view(), 2, 0, 4), "an open step needs nothing");

    Limits one;
    one.max_expansions = 1;
    r = reverse_dijkstra(flat.view(), p, flat.at(2, 0), flat.at(2, 4), one);
    check(r.status == Status::kLimit && std::strcmp(r.limit, "expansions") == 0 && r.expanded == 1, "expansion cap");
    Limits past;
    past.time_limit_s = -1;  // already over: stops at the first check, before any expansion
    r = reverse_dijkstra(flat.view(), p, flat.at(2, 0), flat.at(2, 4), past);
    check(r.status == Status::kLimit && std::strcmp(r.limit, "time") == 0 && r.expanded == 0, "time limit");
    auto steep = p;
    steep.max_downhill_grade = 1.0;  // C(-1) < 0: negative step costs
    bool refused = false;
    try {
        reverse_dijkstra(flat.view(), steep, flat.at(2, 0), flat.at(2, 4), {});
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    check(refused, "grade limits beyond Minetti's range are refused");
    Limits tiny;
    tiny.memory_limit_bytes = 1;
    r = reverse_dijkstra(flat.view(), p, flat.at(2, 0), flat.at(2, 4), tiny);
    check(r.status == Status::kLimit && std::strcmp(r.limit, "memory") == 0, "memory cap");

    // A heap doubling holds the old buffer and the new: peak = arrays + 3 x capacity x 16 bytes.
    Grid wide(300, 300);  // the front round a centred goal outgrows the first 1024 heap slots
    r = reverse_dijkstra(wide.view(), p, kNoCell, wide.at(150, 150), {});
    const std::size_t heap_bytes = r.peak_bytes - wide.z.size() * 9;
    check(r.status == Status::kOptimal && r.expanded == wide.z.size(), "full tree without a source");
    check(heap_bytes >= 3 * 1024 * 16 && heap_bytes % (3 * 1024 * 16) == 0, "peak counts both heap buffers");

    r = reverse_dijkstra(flat.view(), p, flat.at(2, 2), flat.at(2, 2), {});
    check(r.status == Status::kOptimal && r.cost == 0.0, "source equals goal");
    flat.mask[flat.at(2, 4)] = kBarrier;
    r = reverse_dijkstra(flat.view(), p, flat.at(2, 0), flat.at(2, 4), {});
    check(r.status == Status::kExhausted && r.expanded == 0, "barrier goal");
}

// A road along row 1 of a flat 3 x 9 grid (y = -15, cells of 10 m from the origin), from x = 2 to x = 88:
// nodes at the line's ends and where it crosses each column boundary; one connector per cell it enters.
struct Road {
    std::vector<double> nodes, z;
    std::vector<std::int32_t> edges, connectors;
    std::vector<std::int8_t> surface;
    std::vector<std::uint8_t> flags;
    Road() {
        nodes = {2, -15};
        for (int x = 10; x <= 80; x += 10) nodes.insert(nodes.end(), {double(x), -15});
        nodes.insert(nodes.end(), {88, -15});
        z.assign(nodes.size() / 2, 0.0);
        for (std::int32_t k = 0; k + 1 < std::int32_t(z.size()); ++k) {
            edges.insert(edges.end(), {k, k + 1});
            surface.push_back(0);  // good_road
            flags.push_back(0);
            connectors.insert(connectors.end(), {k, 1, k});  // node k enters cell (1, k)
        }
    }
    NetworkView view() const {
        return {nodes.data(), z.data(), z.size(), edges.data(), surface.data(), flags.data(), surface.size(),
                connectors.data(), connectors.size() / 3};
    }
};

// Compare individual directed relaxations, including uphill and downhill connectors.
void test_shared_core() {
    auto p = defaults();
    p.surface_factors = {1., 1.05, 1.2, 1.25};
    Grid slope(3, 9);
    for (std::size_t i = 0; i < slope.z.size(); ++i) slope.z[i] = float(i % 9);
    Road road;
    for (std::size_t i = 0; i < road.z.size(); ++i) road.z[i] = double(i) + .25;
    const auto grid = slope.view();
    const Graph graph(grid, road.view(), p);
    const EffortBound bound(p);
    const Limits limits;
    const auto n = grid.size(), size = n + graph.vertices();
    const auto point = [&](std::size_t i) -> std::array<double, 3> {
        if (i >= n) return {graph.x(i - n), graph.y(i - n), graph.z(i - n)};
        return {grid.centre_x(i % grid.cols), grid.centre_y(i / grid.cols), grid.elevation[i]};
    };
    const auto lower = [&](std::size_t u, std::size_t v, bool flat) {
        const auto a = point(u), b = point(v);
        const auto d = std::hypot(a[0] - b[0], a[1] - b[1]);
        return flat ? d * bound.flat() : bound(d, b[2] - a[2]);
    };
    const auto neighbours = [&]<Direction direction>(std::size_t u) {
        JourneyResult result;
        SearchCore core(grid, graph, p, limits, result, std::chrono::steady_clock::now());
        check(core.initialize(0) && core.seed(u), "initialize directed expansion");
        Entry top{};
        check(core.pop(top) && core.expand<direction>(top, [](auto, auto) {}), "expand one state");
        return result.dist;
    };
    std::vector<std::vector<double>> reverse;
    for (std::size_t v = 0; v < size; ++v)
        reverse.push_back(neighbours.operator()<Direction::reverse>(v));
    for (std::size_t u = 0; u < size; ++u) {
        const auto forward = neighbours.operator()<Direction::forward>(u);
        for (std::size_t v = 0; v < size; ++v) {
            check(forward[v] == reverse[v][u], "reverse expansion charges the forward cost");
            if (!std::isfinite(forward[v])) continue;
            for (bool flat : {true, false}) {
                const auto step = lower(u, v, flat);
                check(step <= forward[v] + 1e-12, "movement dominates guidance");
                for (std::size_t w = 0; w < size; ++w)
                    check(lower(u, w, flat) <= step + lower(v, w, flat) + 1e-12, "triangle inequality");
            }
        }
    }
}

void test_network() {
    auto p = defaults();
    p.surface_factors = {1.0, 1.05, 1.2, 1.25};
    Grid flat(3, 9);
    const GridView grid = flat.view();
    const Road road;
    const Graph graph(grid, road.view(), p);
    check(graph.vertices() == 10 && graph.has_connectors(flat.at(1, 0)) && !graph.has_connectors(flat.at(0, 0)),
          "graph vertices and connector bits");
    const auto [first, last] = graph.cell_connectors(flat.at(1, 4));
    check(last - first == 1 && graph.conn_node[first] == 4, "a cell's connectors by binary search");
    // Connector from node 0 (2, -15) to the centre (5, -15) of cell (1, 0): 3 m off-network.
    check(near(graph.to_cell[graph.cell_connectors(flat.at(1, 0)).first], 3.0 / 80 * 1.5), "connector effort");

    // (1, 0) -> (1, 8): onto the road at node 0, along it to node 8 (x = 80), off to the centre (85, -15).
    auto r = reverse_dijkstra(grid, p, flat.at(1, 0), flat.at(1, 8), {}, &graph);
    check(r.status == Status::kOptimal, "network walk is optimal");
    check(near(r.cost, (3.0 + 5.0) / 80 * 1.5 + 78.0 / 80), "network walk cost");
    const auto path = reconstruct(grid, graph, r, flat.at(1, 0), flat.at(1, 8));
    const std::size_t n = flat.z.size();
    check(path.states.size() == 11 && path.states[1] == n && path.states[9] == n + 8, "network walk states");
    check(path.edges[0] == -1 && path.edges[1] == 0 && path.edges[8] == 7 && path.edges[9] == -1, "edges walked");
    check(near(path.length_m, 86.0) && near(path.cumulative_m[1], 3.0), "network walk length");
    check(path.dist.front() == r.cost && path.dist.back() == 0.0, "dist along the path");

    // As abandoned road at factor 2 the road costs 2 x 78 + 1.5 x 8 = 168 equivalent metres against 1.5 x 80 = 120
    // straight through the cells: the walk stays off it.
    Road dear = road;
    for (auto& s : dear.surface) s = 3;
    p.surface_factors[3] = 2.0;
    const Graph dearer(grid, dear.view(), p);
    r = reverse_dijkstra(grid, p, flat.at(1, 0), flat.at(1, 8), {}, &dearer);
    check(near(r.cost, 80.0 / 80 * 1.5), "a dear surface is avoided");

    // An empty graph changes nothing.
    const auto plain = reverse_dijkstra(grid, p, flat.at(1, 0), flat.at(1, 8), {});
    r = reverse_dijkstra(grid, p, flat.at(1, 0), flat.at(1, 8), {}, std::make_unique<Graph>().get());
    check(r.cost == plain.cost && r.expanded == plain.expanded && r.peak_bytes == plain.peak_bytes, "empty graph");

    // Refused: a connector outside the grid, a surface class beyond the last, too many connectors on a cell.
    const auto refused = [&](const NetworkView& view) {
        try {
            Graph bad(grid, view, p);
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    Road outside = road;
    outside.connectors[1] = 5;
    check(refused(outside.view()), "connector outside the grid");
    Road unknown = road;
    unknown.surface[0] = 4;
    check(refused(unknown.view()), "unknown surface class");
    Road crowded = road;
    crowded.connectors.clear();
    for (int k = 0; k < int(kMaxCellConnectors) + 1; ++k) crowded.connectors.insert(crowded.connectors.end(), {k % 10, 1, 1});
    check(refused(crowded.view()), "too many connectors on a cell");

    // A barrier cell refuses connectors; the road through it still carries the walk.
    Grid wet(3, 9);
    for (std::size_t row = 0; row < 3; ++row) wet.mask[wet.at(row, 4)] = kBarrier;
    const Graph over(wet.view(), road.view(), p);
    check(std::isinf(over.to_cell[over.cell_connectors(wet.at(1, 4)).first]), "no connector into a barrier");
    r = reverse_dijkstra(wet.view(), p, wet.at(1, 0), wet.at(1, 8), {}, &over);
    check(r.status == Status::kOptimal, "the road crosses the barrier column");
    // Without the road's edges over the water, the flood still finds no way: infeasible.
    r = reverse_dijkstra(wet.view(), p, wet.at(1, 0), wet.at(1, 8), {});
    check(r.status == Status::kExhausted, "the barrier column alone");

    // A graph serves only the grid it was built on.
    Grid other(3, 10);
    bool mismatch = false;
    try {
        reverse_dijkstra(other.view(), p, other.at(1, 0), other.at(1, 8), {}, &graph);
    } catch (const std::invalid_argument&) {
        mismatch = true;
    }
    check(mismatch, "a graph built on another grid is refused");
    GridView shifted = grid;
    shifted.origin_x = 5.0;
    check(!graph.built_on(shifted) && graph.built_on(grid) && Graph().built_on(shifted), "graph grid geometry");

    // walk builds the graph within the limits: refused before building past the memory limit, stopped after
    // it past the time limit; otherwise the same search.
    Graph built;
    r = walk(grid, p, flat.at(1, 0), flat.at(1, 8), {}, road.view(), built);
    const std::size_t estimate = Graph::estimate_bytes(grid, road.view());
    check(r.status == Status::kOptimal && built.vertices() == 10 && built.bytes() <= estimate, "walk builds the graph");
    check(r.peak_bytes >= estimate && r.peak_bytes >= built.bytes() + flat.z.size() * 9, "walk's peak counts the build");
    Limits snug;
    snug.memory_limit_bytes = estimate - 1;
    Graph none;
    r = walk(grid, p, flat.at(1, 0), flat.at(1, 8), snug, road.view(), none);
    check(r.status == Status::kLimit && std::strcmp(r.limit, "memory") == 0 && std::strcmp(r.limit_phase, "graph") == 0 &&
              none.vertices() == 0, "a graph past the memory limit is not built");
    Limits late;
    late.time_limit_s = -1;
    r = walk(grid, p, flat.at(1, 0), flat.at(1, 8), late, road.view(), none);
    check(r.status == Status::kLimit && std::strcmp(r.limit, "time") == 0 && std::strcmp(r.limit_phase, "graph") == 0 &&
              r.expanded == 0, "a graph built past the time limit stops the walk");
    r = walk(grid, p, flat.at(1, 0), flat.at(1, 8), late, NetworkView{}, none);
    check(r.status == Status::kLimit && std::strcmp(r.limit_phase, "search") == 0, "no network: no graph phase");
    check(Graph::estimate_bytes(grid, NetworkView{}) == 0, "an empty network costs nothing");
}

void test_coverage() {
    const EffortParams p = defaults();
    // Least near -20%: about half of level walking per metre, times the off-network factor (no network classes).
    const double bound = min_effort_per_m(p) / 1.5;
    check(bound > 0.5 / 80 && bound < std::hypot(1.0, 0.2) * minetti(-0.2) / 3.6 / 80, "the coverage bound");
    EffortParams roads = p;
    roads.surface_factors = {1.2, 1.05, 2.0, 3.0};
    check(near(min_effort_per_m(roads), bound * 1.05), "the coverage bound takes the least surface factor");

    // 10 cells east through a 41 x 41 field: far enough from its edge and from anything missing.
    Grid field(41, 41);
    auto r = reverse_dijkstra(field.view(), p, field.at(20, 15), field.at(20, 25), {});
    check(r.status == Status::kOptimal && !r.elevation_gap && !r.grid_edge, "an open field is covered");
    Grid narrow(41, 28);  // the goal 2 cells from the east edge: level ground costs about twice the flat bound
    r = reverse_dijkstra(narrow.view(), p, narrow.at(20, 15), narrow.at(20, 25), {});
    check(r.status == Status::kOptimal && !r.grid_edge && !r.elevation_gap, "two cells from the edge on level ground");
    Grid edge(41, 26);  // the goal on the east edge
    r = reverse_dijkstra(edge.view(), p, edge.at(20, 15), edge.at(20, 25), {});
    check(r.status == Status::kOptimal && r.grid_edge && !r.elevation_gap, "a walk to the grid's edge");
    r = reverse_dijkstra(edge.view(), p, edge.at(20, 15), edge.at(20, 25), {}, nullptr, false);
    check(r.status == Status::kOptimal && !r.grid_edge, "a fixed area does not judge the edge");
    Grid voided(41, 41);  // cells without elevation two rows beside the walk
    for (std::size_t col = 10; col <= 30; ++col) voided.z[voided.at(18, col)] = std::numeric_limits<float>::quiet_NaN();
    r = reverse_dijkstra(voided.view(), p, voided.at(20, 15), voided.at(20, 25), {});
    check(r.status == Status::kOptimal && r.elevation_gap && !r.grid_edge, "missing elevation beside the walk");
    // A road leaving the grid through a barrier column on its east edge (column 27 of 28): its boundary vertex
    // (x = 280) is settled near the goal (column 26), which no edge cell is.
    Grid shore(41, 28);
    for (std::size_t row = 0; row < 41; ++row) shore.mask[shore.at(row, 27)] = kBarrier;
    r = reverse_dijkstra(shore.view(), p, shore.at(20, 16), shore.at(20, 26), {});
    check(r.status == Status::kOptimal && !r.grid_edge, "a barrier edge column is no way out");
    std::vector<double> nodes{255, -203, 260, -203, 270, -203, 280, -203}, z(4, 0.0);
    std::vector<std::int32_t> edges{0, 1, 1, 2, 2, 3}, conns{1, 20, 26};  // node 1 (x = 260) enters cell (20, 26)
    std::vector<std::int8_t> surface(3, 0);
    std::vector<std::uint8_t> flags(3, 0);
    EffortParams with_roads = p;
    with_roads.surface_factors = {1.0, 1.05, 1.2, 1.25};
    const NetworkView exit{nodes.data(), z.data(), 4, edges.data(), surface.data(), flags.data(), 3, conns.data(), 1};
    GridView shore_view = shore.view();
    const Graph leaving(shore_view, exit, with_roads);
    r = reverse_dijkstra(shore_view, with_roads, shore.at(20, 16), shore.at(20, 26), {}, &leaving);
    check(r.status == Status::kOptimal && r.grid_edge, "a road leaving the grid near the walk");
    nodes[6] = 279.0;  // stops a metre short of the boundary
    const Graph inside(shore_view, exit, with_roads);
    r = reverse_dijkstra(shore_view, with_roads, shore.at(20, 16), shore.at(20, 26), {}, &inside);
    check(r.status == Status::kOptimal && !r.grid_edge, "a road ending inside the grid");
    flags[1] = 32;  // an assumed bridge carries a walk like any edge; other bits are not the pedestrian network's
    const Graph assumed(shore_view, exit, with_roads);
    r = reverse_dijkstra(shore_view, with_roads, shore.at(20, 16), shore.at(20, 26), {}, &assumed);
    check(r.status == Status::kOptimal, "an assumed bridge is accepted");
    // An approach edge (an endpoint's straight walk) costs as off-network walking, not as its surface class.
    flags.assign(3, 0);
    flags[0] = kApproach;
    const Graph approached(shore_view, exit, with_roads);
    const double off = straight_effort(with_roads, 5.0, 0.0, with_roads.surface);
    const double road = straight_effort(with_roads, 5.0, 0.0, with_roads.surface_factors[0]);
    check(off > road && near(approached.out_cost[approached.offsets[0]], off) &&
              near(leaving.out_cost[leaving.offsets[0]], road),
          "an approach edge is walked at the off-network factor");
    flags[1] = 4;
    bool refused = false;
    try {
        const Graph unknown(shore_view, exit, with_roads);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    check(refused, "unknown edge flags are refused");

    Limits few;
    few.max_expansions = 3;
    r = reverse_dijkstra(field.view(), p, field.at(20, 15), field.at(20, 25), few);
    check(r.status == Status::kLimit && std::strcmp(r.limit_phase, "search") == 0, "a search's limit is its phase's");
}

}  // namespace

// S(0) -> J(1) by A (via 2, 3000 m, class 0 surface 0: 50 km/h at 0.1) or B (via 3, 2000 m, surface 1: 40 km/h
// at 0.15); J -> P(4) 1000 m; an uncertain one-way shortcut S -> P of 500 m on surface 2 (20 km/h at 0.2).
void test_drive() {
    const std::vector<double> nodes{0, 0, 1000, 0, 0, 1000, 0, -500, 2000, 0};
    const std::vector<std::int32_t> edges{0, 2, 2, 1, 0, 3, 3, 1, 1, 4, 0, 4};
    const std::vector<double> length{1000, 2000, 500, 1500, 1000, 500};
    const std::vector<std::int8_t> cls(6, 0), surface{0, 0, 1, 1, 0, 2};
    const std::vector<std::uint8_t> flags{0, 0, 0, 0, 0, kRoadUncertain};
    VehicleView v{nodes.data(), 5, edges.data(), length.data(), cls.data(), surface.data(), flags.data(), 6};
    DriveParams params{{50, 40, 20}, 1, 3, {.1, .15, .2}};
    Limits limits;
    auto r = drive(v, params, 0, Policy::kConservative, {}, limits);
    check(r.status == Status::kOptimal && near(r.cost[1], .36) && near(r.cost[4], .48), "uncapped drive takes A");
    check(drive_path(r, 4) == std::vector<std::int32_t>{0, 1, 4}, "the path to P runs by A");
    r = drive(v, params, 0, Policy::kConservative, {0.0, 3500.0}, limits);
    check(near(r.cost[1], .36) && near(r.cost[4], .57) && r.metres[4] == 3000.0, "the distance cap sends P by B");
    check(drive_path(r, 4) == std::vector<std::int32_t>{2, 3, 4}, "the capped path to P runs by B");
    r = drive(v, params, 0, Policy::kConservative, {3.3, 0.0}, limits);
    check(near(r.cost[1], .45) && std::isinf(r.cost[4]), "the time cap: J by B, P out of reach");
    r = drive(v, params, 0, Policy::kPrimary, {}, limits);
    check(near(r.cost[4], .5 * .06 / 20 * 1000 * .2) && drive_path(r, 4) == std::vector<std::int32_t>{5},
          "primary takes the uncertain shortcut");
    r = drive(v, params, 4, Policy::kPrimary, {}, limits);
    check(std::isinf(r.cost[0]) && drive_path(r, 0).empty(), "edges are one-way");
    limits.max_expansions = 1;
    r = drive(v, params, 0, Policy::kPrimary, {}, limits);
    check(r.status == Status::kLimit && std::strcmp(r.limit, "expansions") == 0 &&
          std::strcmp(r.limit_phase, "drive") == 0, "expansion cap");
    limits.max_expansions = 0;
    limits.memory_limit_bytes = 64;
    r = drive(v, params, 0, Policy::kPrimary, {}, limits);
    check(r.status == Status::kLimit && std::strcmp(r.limit, "memory") == 0, "memory cap");
    bool refused = false;
    try {
        drive(v, params, 5, Policy::kPrimary, {}, Limits{});
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    check(refused, "a start outside the network is refused");
}

void test_journey() {
    const auto p = defaults();
    const EffortBound bound(p);
    const double flat = min_effort_per_m(p);
    check(bound(0, 0) == 0 && near(bound(100, std::nan("")), 100 * flat), "the bound without heights");
    check(bound(100, 0) > 1.9 * 100 * flat && bound(200, 0) >= bound(100, 0), "level ground costs more than flat");
    check(bound(10, 30) == bound(30 / 0.45, 30), "too steep: as over the shortest feasible length");

    // The nearest sample is within .0005; |C'| < 140 between samples.
    for (int j = -450; j <= 450; ++j)
        check(minetti(j * .001) > 1.07, "continuous grade certificate");
    for (int j = -45000; j < 45000; ++j) {
        const double i = (j + .5) * 1e-5;
        const double cost = straight_effort(p, 1, i, p.surface);
        check(bound(1, i) <= cost && flat <= cost, "interpolated guidance is admissible");
    }

    Grid field(5, 20);
    const auto walk_from = [&](std::size_t cell) {
        return reverse_dijkstra(field.view(), p, cell, field.at(2, 19), {}).cost;
    };
    std::vector<Comparison> comparisons(5);
    comparisons[0].seeds = {{field.at(2, 0), 0}};
    comparisons[1].seeds = {{field.at(2, 0), 0}, {field.at(2, 15), 1.0}};
    comparisons[2].seeds = {{field.at(2, 10), 100.0}, {field.at(2, 0), 0}};
    comparisons[3].seeds = {{field.at(2, 5), 0}, {field.at(2, 5), 0}};
    for (std::size_t col = 0; col < 17; ++col) comparisons[4].seeds.push_back({field.at(0, col), 100.0});
    comparisons[4].seeds.push_back({field.at(4, 0), 0});
    const auto r = journey(field.view(), p, field.at(2, 19), comparisons, {});
    check(r.status == Status::kOptimal && r.comparisons.size() == 5, "a journey of five comparisons");
    const auto& c = r.comparisons;
    check(near(c[0].cost, walk_from(field.at(2, 0))) && c[0].seed == 0, "one seed is a walk");
    check(near(c[1].cost, 1.0 + walk_from(field.at(2, 15))) && c[1].seed == 1, "a nearer seed with access");
    check(near(c[2].cost, walk_from(field.at(2, 0))) && c[2].seed == 1, "a dear seed loses");
    check(c[3].seed == 0, "equal seeds: the lower index");
    check(c[3].seeds_settled == 2 && c[3].trace.size() == 1, "ties count both seeds but improve once");
    check(c[3].stops_expanded == 1 && !c[0].stops_expanded, "stop counts exclude the origin");
    check(r.cells_expanded == r.expanded && !r.vertices_expanded, "terrain-only expansions");
    check(r.proof_s >= c[0].trace.back().first && r.proof_s <= r.runtime_s, "primary proof follows discovery");
    check(c[2].trace.size() == 2 && c[2].trace.back().second == c[2].cost, "trace includes the cheaper seed");
    check(near(c[4].cost, walk_from(field.at(4, 0))) && c[4].seed == 17, "more seeds than fit inline");
    for (const auto& one : c) check(one.status == Status::kOptimal && !one.elevation_gap, "each comparison proven");
    const auto path = reconstruct(field.view(), Graph{}, r.dist, r.next_dir, r.next_state, field.at(2, 15),
                                  field.at(2, 19));
    check(path.states.size() == 5 && near(path.dist.front(), c[1].cost - 1.0), "a seed's walk");
    for (auto guidance : {Guidance::none, Guidance::flat, Guidance::elevation}) {
        Limits limits;
        limits.guidance = guidance;
        const auto f = journey(field.view(), p, field.at(2, 19), comparisons, limits);
        for (std::size_t k = 0; k < comparisons.size(); ++k) {
            const auto& x = f.comparisons[k];
            check(x.status == Status::kOptimal && near(x.cost, c[k].cost) && x.seed == c[k].seed,
                  "forward winner and cost");
            check(x.path->states.front() == comparisons[k].seeds[x.seed].state &&
                  x.path->states.back() == field.at(2, 19) && x.path->dist.back() == 0,
                  "forward reconstruction ends");
        }
    }
    // B3: every state with dist <= frontier holds its final effort to the goal (that of a full reverse search).
    check(!r.drained && r.frontier > 0, "the search stopped once every comparison was decided");
    {
        std::vector<Comparison> none;
        const auto full = journey(field.view(), p, field.at(2, 19), none, Limits{});
        check(full.drained, "a search without comparisons runs its heap empty");
        std::size_t settled = 0;
        for (std::size_t s = 0; s < r.dist.size(); ++s)
            if (r.dist[s] <= r.frontier) {
                ++settled;
                check(near(r.dist[s], full.dist[s]), "a settled state holds its final dist");
            } else {
                check(full.dist[s] >= r.frontier, "an unsettled state lies at least the frontier away");
            }
        check(settled > 1, "states settled");
    }
    Limits one;
    one.max_expansions = 1;
    const auto limited = journey(field.view(), p, field.at(2, 19), comparisons, one);
    check(limited.status == Status::kLimit, "a limit stops the journey");
    for (const auto& x : limited.comparisons) check(x.status == Status::kLimit, "a limit leaves each comparison open");
    comparisons[0].seeds.push_back({field.at(2, 19), 100.});
    const auto stopped = journey(field.view(), p, field.at(2, 19), comparisons, one);
    const auto& candidate = stopped.comparisons[0];
    check(candidate.status == Status::kLimit && candidate.seed == 1 && candidate.cost == 100. &&
          candidate.path && candidate.path->states.size() == 1 && candidate.lower_bound == 0.,
          "a limit keeps the best journey found, unproven, with a lower bound");
    check(candidate.seeds_settled == 1 && candidate.trace.size() == 1 && candidate.trace[0].second == 100.,
          "the trace holds the candidate");
    for (std::size_t k = 1; k < comparisons.size(); ++k)
        check(stopped.comparisons[k].seed == -1 && !stopped.comparisons[k].path, "no candidate before one is found");

    // Progress (B1): candidates only improve, lower bounds only rise, both bracket the optimum; proven once.
    Limits live;
    live.progress_interval_s = 0;
    std::vector<double> last(comparisons.size(), kInf), lowest(comparisons.size(), 0.);
    std::vector<int> proven(comparisons.size(), 0);
    bool sound = true;
    live.progress = [&](const Progress& report) {
        for (std::size_t k = 0; k < report.lower_bounds.size(); ++k) {
            sound = sound && report.lower_bounds[k] >= lowest[k] && report.lower_bounds[k] <= c[k].cost + 1e-12;
            lowest[k] = report.lower_bounds[k];
        }
        for (const auto& one : report.candidates) {
            sound = sound && (one.proven ? one.cost <= last[one.comparison] : one.cost < last[one.comparison]) &&
                    one.cost >= c[one.comparison].cost - 1e-12 && (!one.proven || one.cost == c[one.comparison].cost) &&
                    one.path && one.path->states.back() == field.at(2, 19) &&
                    one.path->states.front() == comparisons[one.comparison].seeds[one.seed].state &&
                    near(one.path->dist.front() + comparisons[one.comparison].seeds[one.seed].access, one.cost);
            last[one.comparison] = one.cost;
            proven[one.comparison] += one.proven;
        }
        return true;
    };
    const auto watched = journey(field.view(), p, field.at(2, 19), comparisons, live);
    check(sound && watched.status == Status::kOptimal, "progress brackets each optimum");
    check(std::count(proven.begin(), proven.end(), 1) >= 1 && std::count(proven.begin(), proven.end(), 2) == 0,
          "a proven journey is reported once");
    std::size_t calls = 0;
    live.progress = [&](const Progress&) { return ++calls < 3; };
    const auto cancelled = journey(field.view(), p, field.at(2, 19), comparisons, live);
    check(cancelled.status == Status::kLimit && std::strcmp(cancelled.limit, "cancelled") == 0 && calls == 3,
          "returning false cancels the search");
}

// Fine terrain (D1): a 5 x 5 grid of 10 m cells over a 1 m lattice (51 x 51 nodes, node (i, j) at x = j, y = -i);
// the steps judged are the east step from cell (2, 1) to (2, 2) and its reverse, across a band at column 20.
struct Fine {
    std::vector<float> z = std::vector<float>(51 * 51, 0.f);
    float& at(long i, long j) { return z[static_cast<std::size_t>(i * 51 + j)]; }
    FineView view() const { return {z.data(), 51, 51, 0, 0, 10}; }
};

std::uint16_t flags_of(const Fine& fine, long r, long c, double up, double down, bool unknown = false) {
    const Grid grid(5, 5);
    const auto out = passable_steps(grid.view(), fine.view(), {up, down, 5.0, 1.0}, r, r + 1, c, c + 1, 2);
    return unknown ? out.unknown[0] : out.closed[0];
}

void test_passable() {
    constexpr int kWest = 3;
    Fine cliff;  // 5 m sharp step at column 20: 50 % over any 10 m window across it
    for (long i = 0; i < 51; ++i)
        for (long j = 20; j < 51; ++j) cliff.at(i, j) = 5.f;
    check(std::abs(fine_grade(cliff.view(), {1, 1, 5.0, 1.0}, 25, 19, kEast) - 0.5) < 1e-12, "window grade over a cliff");
    check(flags_of(cliff, 2, 1, .45, .45) >> kEast & 1u, "a 5 m cliff closes the step up it");
    check(flags_of(cliff, 2, 2, .45, .45) >> kWest & 1u, "and the step down it");
    check(!(flags_of(cliff, 2, 1, .45, .45) >> 1 & 1u), "a step along the foot of the cliff stays open");
    check(!(flags_of(cliff, 2, 1, .55, .55) >> kEast & 1u), "open where the limits allow 50 %");
    Fine low = cliff;  // 4 m: 40 % up, under 45 % down but over 30 % up
    for (auto& v : low.z) v = v > 0 ? 4.f : 0.f;
    check(flags_of(low, 2, 1, .30, .45) >> kEast & 1u, "directed: uphill over its limit is closed");
    check(!(flags_of(low, 2, 2, .30, .45) >> kWest & 1u), "directed: downhill within its limit is open");
    Fine ramp = cliff;  // a 3 m wide ramp through the cliff, 5 m over 16 m (31 %)
    for (long i = 24; i <= 26; ++i)
        for (long j = 12; j <= 28; ++j) ramp.at(i, j) = static_cast<float>(5.0 * (j - 12) / 16.0);
    check(!(flags_of(ramp, 2, 1, .45, .45) >> kEast & 1u), "a narrow ramp keeps the step open");
    Fine gap = cliff;  // heights missing along the cliff: not judged, left open
    for (long i = 0; i < 51; ++i) gap.at(i, 20) = std::numeric_limits<float>::quiet_NaN();
    check(!(flags_of(gap, 2, 1, .45, .45) >> kEast & 1u) && (flags_of(gap, 2, 1, .45, .45, true) >> kEast & 1u),
          "missing fine heights leave the step unknown, not closed");
    // The flag closes the step in the search's cost; the reverse step keeps its cost.
    Grid flat(3, 3);
    std::vector<std::uint16_t> closed(9, 0);
    closed[flat.at(1, 1)] = 1u << kEast;
    GridView view = flat.view();
    view.closed_steps = closed.data();
    const auto p = defaults();
    check(std::isinf(step_effort(view, p, 1, 1, kEast)), "a flagged step is closed");
    check(std::isfinite(step_effort(view, p, 1, 2, kWest)), "its reverse is not");
    flat.z[flat.at(1, 2)] = std::numeric_limits<float>::quiet_NaN();  // the step's end lacks elevation
    check(!step_needs_elevation(view, 1, 1, kEast), "a flagged step is no elevation gap");
    view.closed_steps = nullptr;
    check(step_needs_elevation(view, 1, 1, kEast), "unflagged, the same step is one");
}

int main() {
    test_checksum();
    test_step_effort();
    test_search();
    test_shared_core();
    test_network();
    test_coverage();
    test_drive();
    test_journey();
    test_passable();
    if (failures) return EXIT_FAILURE;
    std::puts("ok");
    return EXIT_SUCCESS;
}
