#include "least_effort/effort.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace least_effort {

namespace {

constexpr double kMinetti[] = {155.4, -30.4, -43.3, 46.3, 19.5, 3.6};  // i^5 ... i^0
constexpr double kInf = std::numeric_limits<double>::infinity();

bool finite_positive(double v) { return std::isfinite(v) && v > 0; }

// Height of a cell, or NaN outside the grid or where it is missing.
double height(const GridView& grid, long row, long col) {
    if (!grid.inside(row, col)) return std::numeric_limits<double>::quiet_NaN();
    return static_cast<double>(grid.elevation[grid.index(row, col)]);
}

}  // namespace

void EffortParams::check() const {
    if (!finite_positive(pace_m_per_min)) throw std::invalid_argument("pace must be positive");
    if (!finite_positive(max_uphill_grade) || !finite_positive(max_downhill_grade) || max_uphill_grade > kMaxGrade ||
        max_downhill_grade > kMaxGrade)
        throw std::invalid_argument("grade limits must be in (0, 0.45]");
    if (!(std::isfinite(surface) && surface >= 1)) throw std::invalid_argument("surface factor must be at least 1");
    if (cross_slopes.empty() || cross_slopes.size() != cross_slope_factors.size())
        throw std::invalid_argument("cross-slope curve: slopes and factors must be equally long and not empty");
    for (std::size_t k = 0; k < cross_slopes.size(); ++k) {
        if (!std::isfinite(cross_slopes[k]) || !std::isfinite(cross_slope_factors[k]) || cross_slope_factors[k] < 1)
            throw std::invalid_argument("cross-slope curve: values must be finite and factors at least 1");
        if (k && cross_slopes[k] <= cross_slopes[k - 1])
            throw std::invalid_argument("cross-slope curve: slopes must increase");
    }
    if (!surface_factors.empty() && surface_factors.size() != kSurfaceClasses)
        throw std::invalid_argument("surface factors: one per surface class");
    for (double f : surface_factors)
        if (!(std::isfinite(f) && f >= 1)) throw std::invalid_argument("surface factors must be at least 1");
}

double minetti(double grade) {
    double cost = 0.0;
    for (double coefficient : kMinetti) cost = cost * grade + coefficient;
    return cost;
}

double cross_slope_factor(double cross_slope, const EffortParams& params) {
    const auto& xs = params.cross_slopes;
    const auto& fs = params.cross_slope_factors;
    const double x = std::abs(cross_slope);
    if (x <= xs.front()) return fs.front();
    if (x >= xs.back()) return fs.back();
    std::size_t k = 1;
    while (xs[k] <= x) ++k;  // xs[k - 1] <= x < xs[k]
    const double slope = (fs[k] - fs[k - 1]) / (xs[k] - xs[k - 1]);
    return slope * (x - xs[k - 1]) + fs[k - 1];
}

double cross_slope(const GridView& grid, long row, long col, int dir) {
    const long dr = kDr[dir], dc = kDc[dir];
    const long r2 = row + dr, c2 = col + dc;
    double left, right, offset;
    if (dr != 0 && dc != 0) {
        left = height(grid, row + dr, col);
        right = height(grid, row, col + dc);
        offset = grid.cell_m / std::sqrt(2.0);
    } else {
        const long pr = dc, pc = dr;  // perpendicular to the step
        left = (height(grid, row + pr, col + pc) + height(grid, r2 + pr, c2 + pc)) / 2;
        right = (height(grid, row - pr, col - pc) + height(grid, r2 - pr, c2 - pc)) / 2;
        offset = grid.cell_m;
    }
    const double middle = (height(grid, row, col) + height(grid, r2, c2)) / 2;
    const bool has_left = !std::isnan(left), has_right = !std::isnan(right);
    if (has_left && has_right) return (left - right) / (2 * offset);
    if (has_left) return (left - middle) / offset;
    if (has_right) return (middle - right) / offset;
    return 0.0;
}

double step_length(const GridView& grid, long row, long col, int dir) {
    const bool diagonal = kDr[dir] != 0 && kDc[dir] != 0;
    const double horizontal = grid.cell_m * (diagonal ? std::sqrt(2.0) : 1.0);
    return std::hypot(horizontal, height(grid, row + kDr[dir], col + kDc[dir]) - height(grid, row, col));
}

double step_effort(const GridView& grid, const EffortParams& params, long row, long col, int dir) {
    if (!step_open(grid, row, col, dir)) return kInf;
    const bool diagonal = kDr[dir] != 0 && kDc[dir] != 0;
    const double horizontal = grid.cell_m * (diagonal ? std::sqrt(2.0) : 1.0);
    const double rise = height(grid, row + kDr[dir], col + kDc[dir]) - height(grid, row, col);
    const double grade = rise / horizontal;
    if (!(-params.max_downhill_grade <= grade && grade <= params.max_uphill_grade)) return kInf;
    const double length = std::hypot(horizontal, rise);
    return length / params.pace_m_per_min * (minetti(grade) / kMinetti[5]) * params.surface *
           cross_slope_factor(cross_slope(grid, row, col, dir), params);
}

double straight_effort(const EffortParams& params, double horizontal_m, double rise_m, double surface) {
    if (!(horizontal_m > 0) || !std::isfinite(horizontal_m) || !std::isfinite(rise_m)) return kInf;
    const double grade = rise_m / horizontal_m;
    if (!(-params.max_downhill_grade <= grade && grade <= params.max_uphill_grade)) return kInf;
    const double length = std::hypot(horizontal_m, rise_m);
    return length / params.pace_m_per_min * (minetti(grade) / kMinetti[5]) * surface *
           cross_slope_factor(0.0, params);
}

double network_edge_effort(const EffortParams& params, double horizontal_m, double z_from, double z_to,
                           int surface_class) {
    return straight_effort(params, horizontal_m, z_to - z_from, params.surface_factors.at(surface_class));
}

double connector_effort(const GridView& grid, const EffortParams& params, long row, long col, double x, double y,
                        double z, bool to_cell) {
    if (!grid.standable(row, col)) return kInf;
    const double rise = height(grid, row, col) - z;
    const double horizontal = std::hypot(x - grid.centre_x(col), y - grid.centre_y(row));
    return straight_effort(params, horizontal, to_cell ? rise : -rise, params.surface);
}

double min_effort_per_m(const EffortParams& params) {
    constexpr double kGradeStep = 1e-5, kMargin = 1e-6;
    const double down = params.max_downhill_grade, up = params.max_uphill_grade;
    const auto per_m = [](double i) { return std::sqrt(1 + i * i) * (minetti(i) / kMinetti[5]); };
    double least = per_m(up);
    const auto steps = static_cast<long>(std::floor((up + down) / kGradeStep));
    for (long k = 0; k <= steps; ++k) least = std::min(least, per_m(-down + static_cast<double>(k) * kGradeStep));
    double surface = params.surface;
    for (double f : params.surface_factors) surface = std::min(surface, f);
    double cross = params.cross_slope_factors.front();
    for (double f : params.cross_slope_factors) cross = std::min(cross, f);
    return least * (1 - kMargin) * surface * cross / params.pace_m_per_min;
}

double connector_length(const GridView& grid, long row, long col, double x, double y, double z) {
    return std::hypot(std::hypot(x - grid.centre_x(col), y - grid.centre_y(row)), height(grid, row, col) - z);
}

}  // namespace least_effort
