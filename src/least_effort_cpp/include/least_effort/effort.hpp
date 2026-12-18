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
// Surface classes of network edges (least_effort.contract.SURFACES).
inline constexpr int kSurfaceClasses = 4;

struct EffortParams {
    double pace_m_per_min;
    double max_uphill_grade;    // fractions (rise / run)
    double max_downhill_grade;
    double surface;             // off-network factor: every cell step and connector
    std::vector<double> cross_slopes;         // increasing, from 0
    std::vector<double> cross_slope_factors;  // one per slope
    // Network edge factors by surface class (least_effort.contract.SURFACES order); empty without a network.
    std::vector<double> surface_factors = {};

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

// Effort (minutes) of a straight movement of the given horizontal length and rise with surface factor
// `surface` and no cross slope (the curve's factor at 0); infinite when the rise or length is not finite,
// the horizontal length is not positive or the grade breaks a limit.
double straight_effort(const EffortParams& params, double horizontal_m, double rise_m, double surface);
// A network edge walked from height z_from to z_to over `horizontal_m` (the tread is taken as benched:
// no cross slope); infinite when a height is missing or the grade breaks a limit. approach: an endpoint's
// straight walk off the network (kApproach), at the off-network surface factor.
double network_edge_effort(const EffortParams& params, double horizontal_m, double z_from, double z_to,
                           int surface_class, bool approach = false);
// A connector between the network point (x, y, z) and the centre of cell (row, col), walked towards the
// cell when to_cell, else towards the point; off-network surface, no cross slope. Infinite when the cell
// is not standable, a height is missing, the point sits on the centre or the grade breaks a limit.
double connector_effort(const GridView& grid, const EffortParams& params, long row, long col, double x, double y,
                        double z, bool to_cell);
// A lower bound on the effort (minutes) of any walk per metre of horizontal distance it covers: the least
// of sqrt(1 + i^2) C(i) / C(0) over the feasible grades (on a 1e-5 grade grid with both limits, less a
// 1e-6 relative margin) times the smallest surface factor (off-network or any network class given) and the
// curve's smallest cross-slope factor, over the pace (least_effort.effort.min_effort_per_m).
double min_effort_per_m(const EffortParams& params);
// A lower bound on the effort (minutes) of any walk between two points `horizontal_m` apart (horizontally)
// whose heights differ by `rise_m` (the second's less the first's; NaN: unknown):
//     L(d, dz) = min over l >= d of l g(dz / l),
// g the lower convex envelope of sqrt(1 + i^2) C(i) / C(0) over the feasible grades, on min_effort_per_m's grid
// (1e-5 steps from the downhill limit, then the uphill limit), scaled as min_effort_per_m is. By Jensen's
// inequality every walk of horizontal length l >= d and net rise dz costs at least l g(dz / l): every movement
// costs at least its horizontal length times g of its grade times that scale. Without dz: d x min_effort_per_m.
// The envelope is tabulated once (least_effort.effort.Bound computes the same).
class EffortBound {
public:
    explicit EffortBound(const EffortParams& params);
    double operator()(double horizontal_m, double rise_m) const;
    double flat() const { return flat_; }  // min_effort_per_m
    std::size_t bytes() const { return (grade_.capacity() + value_.capacity()) * sizeof(double); }  // the hull

private:
    double envelope(double grade) const;  // unscaled, linear between the hull's vertices
    std::vector<double> grade_, value_;   // the lower hull's vertices, grades increasing
    double up_, down_;
    double climb_grade_ = 0, climb_ratio_ = 0;      // the vertex with grade > 0 least in value / grade
    double descent_grade_ = 0, descent_ratio_ = 0;  // the vertex with grade < 0 least in value / -grade
    double surface_, cross_, pace_, flat_;
};

// The connector's 3D length in metres.
double connector_length(const GridView& grid, long row, long col, double x, double y, double z);

}  // namespace least_effort
