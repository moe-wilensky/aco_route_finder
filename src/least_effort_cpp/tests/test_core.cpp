// Core tests without Python: `ctest --test-dir src/least_effort_cpp/build`.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#include "least_effort/terrain.hpp"

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

void test_checksum() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> z{1.f, 2.f, nan, 4.5f, nan, 6.f};
    std::vector<std::uint8_t> mask{0, 1, 2, 0, 1, 0};
    const auto c = least_effort::checksum({z.data(), mask.data(), 2, 3});
    check(c.rows == 2 && c.cols == 3, "shape");
    check(c.nan_count == 2, "nan count");
    check(std::abs(c.finite_sum - 13.5) < 1e-12, "finite sum");
    check(c.barrier_count == 2, "barrier count");
    check(c.unknown_count == 1, "unknown count");
}

}  // namespace

int main() {
    test_checksum();
    if (failures) return EXIT_FAILURE;
    std::puts("ok");
    return EXIT_SUCCESS;
}
