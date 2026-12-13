// Terrain grid view over caller-owned arrays (no copies, no Python).
// Conventions match least_effort/contract.py: row-major, elevation float32 with NaN for missing
// data, mask uint8 (0 open, 1 confirmed barrier, 2 unknown).
#pragma once

#include <cstddef>
#include <cstdint>

namespace least_effort {

enum Mask : std::uint8_t { kOpen = 0, kBarrier = 1, kUnknown = 2 };

struct GridView {
    const float* elevation;
    const std::uint8_t* mask;
    std::size_t rows;
    std::size_t cols;

    std::size_t size() const { return rows * cols; }
};

struct Checksum {
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::size_t nan_count = 0;
    double finite_sum = 0.0;
    std::size_t barrier_count = 0;
    std::size_t unknown_count = 0;
};

// Summary of the arrays as the native side sees them (contract round-trip check).
Checksum checksum(const GridView& grid);

}  // namespace least_effort
