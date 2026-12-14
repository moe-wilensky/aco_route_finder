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
