// Terrain grid view over caller-owned arrays (no copies, no Python).
// Conventions match least_effort/contract.py: row-major, elevation float32 with NaN for missing
// data, mask uint8 (0 open, 1 confirmed barrier, 2 unknown, 3 inactive), cell size in metres.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace least_effort {

// Inactive: left out of a reduced grid. No path stands on it, but it is no obstacle to a diagonal beside it.
enum Mask : std::uint8_t { kOpen = 0, kBarrier = 1, kUnknown = 2, kInactive = 3 };

// First eight ordinary, then eight extended neighbour directions as (row, col) offsets; a direction is its index.
inline constexpr int kDirections = 8;
inline constexpr std::array<int, 16> kDr{-1, -1, -1, 0, 0, 1, 1, 1, -2,-2,-1,-1,1,1,2,2};
inline constexpr std::array<int, 16> kDc{-1, 0, 1, -1, 1, -1, 0, 1, -1,1,-2,2,-2,2,-1,1};

struct GridView {
    const float* elevation;
    const std::uint8_t* mask;
    std::size_t rows;
    std::size_t cols;
    double cell_m = 1.0;
    // Top-left corner of cell (0, 0) in the grid's CRS (metres); used only to place network connectors.
    double origin_x = 0.0;
    double origin_y = 0.0;
    int directions = kDirections;
    // Optional, one uint16 per cell: bit d closes the step from that cell in direction d (steps fine terrain does
    // not allow, completion plan D1; least_effort.contract.TerrainGrid.closed_steps). Null: none.
    const std::uint16_t* closed_steps = nullptr;

    // A knight move crosses two intermediate cells in this order.
    std::size_t interior(long r, long c, int dir, int i) const {
        const int dr = kDr[dir], dc = kDc[dir];
        return index(r + (dr / 2 ? dr / 2 : i * dr), c + (dc / 2 ? dc / 2 : i * dc));
    }

    std::size_t size() const { return rows * cols; }
    bool inside(long row, long col) const {
        return row >= 0 && col >= 0 && static_cast<std::size_t>(row) < rows && static_cast<std::size_t>(col) < cols;
    }
    std::size_t index(long row, long col) const { return static_cast<std::size_t>(row) * cols + col; }
    // Cell centre in the grid's CRS, computed as least_effort.contract.TerrainGrid.centre does.
    double centre_x(long col) const { return origin_x + (col + 0.5) * cell_m; }
    double centre_y(long row) const { return origin_y - (row + 0.5) * cell_m; }
    // A cell no path may use whatever its elevation: a confirmed barrier or an inactive cell.
    bool closed(std::size_t i) const { return mask[i] == kBarrier || mask[i] == kInactive; }
    // A cell a path may stand on: inside, not closed, with elevation. UNKNOWN is passable.
    bool standable(long row, long col) const;
    // A cell a path could stand on if it had elevation: inside, not closed, elevation missing.
    bool lacks_elevation(long row, long col) const;
    // Whether closed_steps closes the step from (row, col) in direction dir.
    bool step_flagged(long row, long col, int dir) const {
        return closed_steps && (closed_steps[index(row, col)] >> dir & 1u);
    }
};

// Whether the step from (row, col) in direction dir is allowed by the grid alone (grade aside):
// both cells standable, on a diagonal neither orthogonal corner cell a barrier, and closed_steps does not close it.
bool step_open(const GridView& grid, long row, long col, int dir);

// Whether that step is closed only by missing elevation: neither end closed, no barrier corner on a
// diagonal, not closed by closed_steps, and at least one end inside the grid without elevation. Data that were not loaded, not terrain.
bool step_needs_elevation(const GridView& grid, long row, long col, int dir);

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
