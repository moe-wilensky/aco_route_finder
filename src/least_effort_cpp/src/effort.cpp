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

// Bilinear profile in two squares, sampled at quarter steps.
static double long_step(const GridView& grid, const EffortParams* p, long row, long col, int dir) {
    const int dr = kDr[dir], dc = kDc[dir];
    const double a = height(grid, row, col), d = height(grid, row + dr, col + dc);
    const double b = grid.elevation[grid.interior(row, col, dir, 0)];
    const double c = grid.elevation[grid.interior(row, col, dir, 1)];
    double s = height(grid, row + dr % 2, col + dc % 2);
    double t = height(grid, row + 2 * (dr / 2), col + 2 * (dc / 2));
    if (!std::isfinite(s)) s = a + c - b;
    if (!std::isfinite(t)) t = d + b - c;
    const double z[] = {a, (3*a + 3*b + s + c)/8, (b+c)/2, (b + t + 3*c + 3*d)/8, d};
    const double run = grid.cell_m * std::sqrt(5.) / 4;
    double total = 0;
    for (int i = 0; i < 4; ++i) {
        const double rise = z[i+1] - z[i], length = std::hypot(run, rise);
        if (!p) { total += length; continue; }
        const double grade = rise / run;
        if (!(grade >= -p->max_downhill_grade && grade <= p->max_uphill_grade)) return kInf;
        const double x = (i % 2 + .5) / 2, y = (i + .5) / 4;
        const double u = i < 2 ? b-a : t-b, v = i < 2 ? c-s : d-c;
        const double w = i < 2 ? s-a : c-b, q = i < 2 ? c-b : d-t;
        const double cross = (2*((1-x)*w+x*q) - ((1-y)*u+y*v)) / (4*run);
        total += length / p->pace_m_per_min * (minetti(grade) / kMinetti[5]) * p->surface *
                 cross_slope_factor(cross, *p);
    }
    return total;
}

double step_length(const GridView& grid, long row, long col, int dir) {
    if (dir >= 8) return long_step(grid, nullptr, row, col, dir);
    const bool diagonal = kDr[dir] != 0 && kDc[dir] != 0;
    const double horizontal = grid.cell_m * (diagonal ? std::sqrt(2.0) : 1.0);
    return std::hypot(horizontal, height(grid, row + kDr[dir], col + kDc[dir]) - height(grid, row, col));
}

double step_effort(const GridView& grid, const EffortParams& params, long row, long col, int dir) {
    if (!step_open(grid, row, col, dir)) return kInf;
    if (dir >= 8) return long_step(grid, &params, row, col, dir);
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
                           int surface_class, bool approach) {
    return straight_effort(params, horizontal_m, z_to - z_from,
                           approach ? params.surface : params.surface_factors.at(surface_class));
}

double connector_effort(const GridView& grid, const EffortParams& params, long row, long col, double x, double y,
                        double z, bool to_cell) {
    if (!grid.standable(row, col)) return kInf;
    const double rise = height(grid, row, col) - z;
    const double horizontal = std::hypot(x - grid.centre_x(col), y - grid.centre_y(row));
    return straight_effort(params, horizontal, to_cell ? rise : -rise, params.surface);
}

namespace {
// Continuous-grade certificate for both A* bounds. On |i| <= .45, summing
// absolute polynomial terms gives |C| < 32, |C'| < 140, |C''| < 600.
// Thus f = hypot(1,i) C(i)/3.6 has |f''| < 250. Even the last partial
// interval has chord error <= 250 step^2 / 8. The lower hull and sampled
// minimum are both <= that chord. C > 1 throughout (see test_journey),
// so the relative margin below exceeds the absolute error divided by min f.
constexpr double kGradeStep = 1e-5, kMargin = 1e-6;
static_assert(kMaxGrade <= .45 && 250 * kGradeStep * kGradeStep / 8 < kMargin / 3.6);

double per_metre(double i) { return std::sqrt(1 + i * i) * (minetti(i) / kMinetti[5]); }

double least_surface(const EffortParams& params) {
    double surface = params.surface;
    for (double f : params.surface_factors) surface = std::min(surface, f);
    return surface;
}

double least_cross(const EffortParams& params) {
    double cross = params.cross_slope_factors.front();
    for (double f : params.cross_slope_factors) cross = std::min(cross, f);
    return cross;
}
}  // namespace

double min_effort_per_m(const EffortParams& params) {
    const double down = params.max_downhill_grade, up = params.max_uphill_grade;
    double least = per_metre(up);
    const auto steps = static_cast<long>(std::floor((up + down) / kGradeStep));
    for (long k = 0; k <= steps; ++k) least = std::min(least, per_metre(-down + static_cast<double>(k) * kGradeStep));
    return least * (1 - kMargin) * least_surface(params) * least_cross(params) / params.pace_m_per_min;
}

EffortBound::EffortBound(const EffortParams& params)
    : up_(params.max_uphill_grade), down_(params.max_downhill_grade), surface_(least_surface(params)),
      cross_(least_cross(params)), pace_(params.pace_m_per_min), flat_(min_effort_per_m(params)) {
    // The grid's grades below the uphill limit, then the limit; the lower hull by Andrew's monotone chain.
    const auto steps = static_cast<long>(std::floor((up_ + down_) / kGradeStep));
    const auto add = [&](double x) {
        const double y = per_metre(x);
        while (grade_.size() >= 2) {
            const std::size_t k = grade_.size();
            const double cross = (grade_[k - 1] - grade_[k - 2]) * (y - value_[k - 2]) -
                                 (value_[k - 1] - value_[k - 2]) * (x - grade_[k - 2]);
            if (cross > 0) break;
            grade_.pop_back();
            value_.pop_back();
        }
        grade_.push_back(x);
        value_.push_back(y);
    };
    for (long k = 0; k <= steps; ++k) {
        const double x = -down_ + static_cast<double>(k) * kGradeStep;
        if (x < up_) add(x);
    }
    add(up_);
    double climb = kInf, descent = kInf;
    for (std::size_t k = 0; k < grade_.size(); ++k) {
        if (grade_[k] > 0 && value_[k] / grade_[k] < climb) {
            climb = value_[k] / grade_[k];
            climb_grade_ = grade_[k];
        } else if (grade_[k] < 0 && value_[k] / -grade_[k] < descent) {
            descent = value_[k] / -grade_[k];
            descent_grade_ = grade_[k];
        }
    }
    climb_ratio_ = climb;
    descent_ratio_ = descent;
    grade_.shrink_to_fit();  // bytes() counts what the search holds
    value_.shrink_to_fit();
}

double EffortBound::envelope(double grade) const {
    const auto it = std::upper_bound(grade_.begin(), grade_.end(), grade);
    if (it == grade_.begin()) return value_.front();
    if (it == grade_.end()) return value_.back();
    const auto k = static_cast<std::size_t>(it - grade_.begin()) - 1;
    if (grade == grade_[k]) return value_[k];
    return value_[k] + (grade - grade_[k]) * (value_[k + 1] - value_[k]) / (grade_[k + 1] - grade_[k]);
}

double EffortBound::operator()(double horizontal_m, double rise_m) const {
    if (!std::isfinite(rise_m)) return horizontal_m * flat_;
    if (rise_m == 0 && horizontal_m <= 0) return 0.0;
    // l g(dz / l) is convex in l: least at the shortest feasible length or at the optimal grade's.
    double length = horizontal_m;
    if (rise_m > 0) length = std::max(length, rise_m / up_);
    if (rise_m < 0) length = std::max(length, -rise_m / down_);
    double raw;
    if (rise_m > 0 && rise_m / length > climb_grade_) {
        raw = rise_m * climb_ratio_;
    } else if (rise_m < 0 && rise_m / length < descent_grade_) {
        raw = -rise_m * descent_ratio_;
    } else {
        raw = length * envelope(rise_m / length);
    }
    return raw * (1 - kMargin) * surface_ * cross_ / pace_;
}

double connector_length(const GridView& grid, long row, long col, double x, double y, double z) {
    return std::hypot(std::hypot(x - grid.centre_x(col), y - grid.centre_y(row)), height(grid, row, col) - z);
}

}  // namespace least_effort
