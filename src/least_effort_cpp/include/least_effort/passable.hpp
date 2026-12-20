// Steps a walker cannot make on fine terrain (completion plan D1): a grid step from one cell's centre to a
// neighbour's is passable when a fine path joins the two centres inside the cells the step touches, made of
// moves between neighbouring nodes of a fine lattice (8 directions) whose grade, measured over a window
// centred on the move in its own direction, lies within the grade limits. A step no such path makes, with
// every move it could try measured, is closed; one with a move that could not be measured (missing fine
// heights) is unknown and left to the grid.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "least_effort/terrain.hpp"

namespace least_effort {

// Fine heights on a lattice of nodes, row-major, NaN missing. Node (0, 0) is the top-left corner of grid cell
// (row0, col0); a cell spans `k` lattice intervals a side (k even, so its centre is a node): cell (r, c) covers
// nodes [(r - row0) k, (r - row0 + 1) k] x [(c - col0) k, (c - col0 + 1) k].
struct FineView {
    const float* z;
    std::size_t rows;
    std::size_t cols;
    long row0;
    long col0;
    int k;
};

struct PassableParams {
    double max_uphill_grade;    // rise / run, positive
    double max_downhill_grade;  // drop / run, positive
    double half_window;         // half the window, in lattice intervals
    double spacing_m;           // lattice interval in metres
};

struct StepFlags {
    std::vector<std::uint16_t> closed;   // bit d: the step from that cell in direction d is closed
    std::vector<std::uint16_t> unknown;  // bit d: not judged for missing fine heights
};

// A fine move's grade: rise over the window centred on the move from node (i, j) in direction e (0-7), in its
// direction (NaN where a height it needs is missing or off the lattice).
double fine_grade(const FineView& fine, const PassableParams& params, long i, long j, int e);

// Flags of the steps from cells [r0, r1) x [c0, c1) of `grid` (only steps the grid itself opens, step_open, are
// judged; the grid's own closed_steps are ignored), on `threads` threads. The lattice must cover every cell a
// step touches plus the window and one node around it, else those steps are unknown.
StepFlags passable_steps(const GridView& grid, const FineView& fine, const PassableParams& params, long r0, long r1,
                         long c0, long c1, int threads);

}  // namespace least_effort
