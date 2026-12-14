// Core tests without Python: `ctest --test-dir src/least_effort_cpp/build`.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#include "least_effort/effort.hpp"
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
    corner.z[corner.at(2, 2)] = std::numeric_limits<float>::quiet_NaN();
    check(std::isinf(step_effort(corner.view(), p, 1, 1, kSouthEast)), "no elevation at the end");

    Grid tilt(3, 3);  // rises 1 m per row southwards
    for (std::size_t r = 0; r < 3; ++r)
        for (std::size_t c = 0; c < 3; ++c) tilt.z[tilt.at(r, c)] = static_cast<float>(r);
    check(near(cross_slope(tilt.view(), 1, 0, kEast), 0.1), "cross slope of an eastward step");
    check(near(cross_slope(tilt.view(), 0, 0, kEast), (1.0 - 0.0) / 10), "cross slope with one side off the grid");
}

void test_search() {
    const auto p = defaults();
    Grid flat(5, 5);
    auto r = reverse_dijkstra(flat.view(), p, flat.at(2, 0), flat.at(2, 4), {});
    check(r.status == Status::kOptimal, "flat search is optimal");
    check(near(r.cost, 4 * 10.0 / 80 * 1.5), "flat search cost");
    const auto path = reconstruct(flat.view(), r.next_dir, flat.at(2, 0), flat.at(2, 4));
    check(path.cells.size() == 5 && path.cells.front() == flat.at(2, 0) && path.cells.back() == flat.at(2, 4),
          "flat path");
    check(near(path.length_m, 40.0), "flat path length");
    check(r.peak_bytes >= 25 * 9, "peak bytes cover dist and next_dir");

    Grid wall(5, 5);
    for (std::size_t row = 0; row < 5; ++row) wall.mask[wall.at(row, 2)] = kBarrier;
    r = reverse_dijkstra(wall.view(), p, wall.at(2, 0), wall.at(2, 4), {});
    check(r.status == Status::kExhausted && std::isinf(r.cost), "a wall makes it infeasible");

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
    const std::size_t first = big.z.size() * 9 + 1024 * 16;
    check(r.status == Status::kExhausted && r.peak_bytes > first, "the flood proves it and grows the stack");
    Limits snug;
    snug.memory_limit_bytes = first;
    r = reverse_dijkstra(big.view(), p, big.at(50, 0), big.at(50, 99), snug);
    check(r.status == Status::kLimit && std::strcmp(r.limit, "memory") == 0, "the flood stops at the memory limit");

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

}  // namespace

int main() {
    test_checksum();
    test_step_effort();
    test_search();
    if (failures) return EXIT_FAILURE;
    std::puts("ok");
    return EXIT_SUCCESS;
}
