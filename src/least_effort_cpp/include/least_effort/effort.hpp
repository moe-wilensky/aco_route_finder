// Walking effort of one grid step, in equivalent minutes of level walking at the reference pace:
//     L / pace x C(i) / C(0) x surface x cross_slope_factor
// L is the step's 3D length, i = rise / horizontal run, C Minetti et al. 2002 (J/kg/m). Steps steeper
// than the grade limits are infeasible (infinite). The definitions follow least_effort/effort.py and
// least_effort/validation.py (cross slope) but share no code with them.
#pragma once

#include <vector>

#include "least_effort/terrain.hpp"

namespace least_effort {

// Grade limits may not exceed Minetti's fitted range (least_effort.settings.MAX_GRADE_PCT): C(i) turns
// negative below about -0.64, and a negative step cost would void Dijkstra's optimality.
inline constexpr double kMaxGrade = 0.45;

struct EffortParams {
    double pace_m_per_min;
    double max_uphill_grade;    // fractions (rise / run)
    double max_downhill_grade;
    double surface;             // off-network factor (Phase 1: every cell)
    std::vector<double> cross_slopes;         // increasing, from 0
    std::vector<double> cross_slope_factors;  // one per slope

    // Throws std::invalid_argument when a value is outside the contract.
    void check() const;
};

double minetti(double grade);
// Linear between the curve's points; its first factor below the first slope, its last beyond the last.
double cross_slope_factor(double cross_slope, const EffortParams& params);
// Signed cross slope (fraction) of the step from (row, col) in direction dir: the height difference
// across the step at its midpoint over the distance between the cells measured on either side. An
// orthogonal step's sides are the means of the two cells beside its ends, one cell away; a diagonal's
// the two corner cells, half a diagonal away. A side with a cell outside the grid or without
// elevation is replaced by the step's midpoint height at half the distance; both missing gives 0.
double cross_slope(const GridView& grid, long row, long col, int dir);
// Effort (minutes) of the step from (row, col) in direction dir; infinite when the step is not open
// (step_open) or its grade breaks a limit.
double step_effort(const GridView& grid, const EffortParams& params, long row, long col, int dir);
// The step's 3D length in metres (both ends must have elevation).
double step_length(const GridView& grid, long row, long col, int dir);

}  // namespace least_effort
