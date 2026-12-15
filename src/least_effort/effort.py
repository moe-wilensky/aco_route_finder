"""Walking effort model, pure Python in float64 (the native engine has its own C++ implementation).

The effort of one straight step is

    L / pace x C(i) / C(0) x surface x cross_slope_factor

in equivalent minutes of level walking at the reference pace. L is the step's length along the
ground (3D) and i its along-step grade, rise / horizontal run. C is the metabolic cost of walking
per metre (J/kg/m) fitted by Minetti et al. 2002 for |i| <= 0.45; settings keep the grade limits
inside that range. A step steeper than the limits is infeasible: its effort is infinite.
"""
import bisect
import functools
import math

import numpy as np

# Minetti et al. 2002, J/kg/m, coefficients of i^5 ... i^0.
MINETTI = (155.4, -30.4, -43.3, 46.3, 19.5, 3.6)


def minetti(i):
    cost = 0.
    for coefficient in MINETTI:
        cost = cost * i + coefficient
    return cost


def grade_factor(i):
    """Cost per metre at grade i relative to level ground."""
    return minetti(i) / MINETTI[-1]


def grade_feasible(i, params):
    return -params.max_downhill_grade <= i <= params.max_uphill_grade


def cross_slope_factor(cross_slope, params):
    """The curve at |cross_slope| (a fraction), linear between its points, its last factor beyond."""
    return float(np.interp(abs(cross_slope), params.cross_slopes, params.cross_slope_factors))


def step_effort(horizontal_m, rise_m, cross_slope, surface, params):
    """Effort (minutes) of a straight step; infinite when its grade breaks a limit."""
    if not horizontal_m > 0:
        raise ValueError("a step needs a positive horizontal length")
    grade = rise_m / horizontal_m
    if not grade_feasible(grade, params):
        return math.inf
    length_m = math.hypot(horizontal_m, rise_m)
    return (length_m / params.reference_pace_m_per_min * grade_factor(grade) * surface
            * cross_slope_factor(cross_slope, params))


GRADE_STEP = 1e-5  # grid of grades the coverage bound's minimum is taken on
BOUND_MARGIN = 1e-6  # relative, below the grid's minimum


def min_effort_per_m(params, network=True):
    """A lower bound on the effort (minutes) of any walk per metre of horizontal distance it covers: the
    least of sqrt(1 + i^2) C(i) / C(0) over the feasible grades i (taken on a GRADE_STEP grid with both
    limits, less BOUND_MARGIN), times the smallest surface factor (off-network, or with a network any of its
    classes) and the curve's smallest cross-slope factor, over the pace. The native engine computes the same
    on its own."""
    down, up = params.max_downhill_grade, params.max_uphill_grade
    grades = np.append(-down + np.arange(int(np.floor((up + down) / GRADE_STEP)) + 1) * GRADE_STEP, up)
    per_m = np.sqrt(1 + grades * grades) * (np.polyval(MINETTI, grades) / MINETTI[-1])
    surface, cross = _least_factors(params, network)
    return float(per_m.min()) * (1 - BOUND_MARGIN) * surface * cross / params.reference_pace_m_per_min


def _least_factors(params, network):
    surface = min(params.off_network_factor, *params.surface_factors) if network else params.off_network_factor
    return surface, float(np.min(params.cross_slope_factors))


@functools.lru_cache(maxsize=16)
def _hull(up, down):
    """The lower convex hull of sqrt(1 + i^2) C(i) / C(0) over min_effort_per_m's grid of grades below the uphill
    limit, then the limit (Andrew's monotone chain): (grades, values) of its vertices, grades increasing."""
    steps = int(np.floor((up + down) / GRADE_STEP))
    grades = -down + np.arange(steps + 1) * GRADE_STEP
    grades = np.append(grades[grades < up], up)
    values = np.sqrt(1 + grades * grades) * (np.polyval(MINETTI, grades) / MINETTI[-1])
    xs, ys = [], []
    for x, y in zip(grades.tolist(), values.tolist()):
        while len(xs) >= 2 and (xs[-1] - xs[-2]) * (y - ys[-2]) - (ys[-1] - ys[-2]) * (x - xs[-2]) <= 0:
            xs.pop()
            ys.pop()
        xs.append(x)
        ys.append(y)
    return tuple(xs), tuple(ys)


class Bound:
    """A lower bound on the effort (minutes) of any walk between two points d metres apart horizontally whose
    heights differ by dz (NaN: unknown):

        L(d, dz) = min over l >= d of l g(dz / l),

    g the lower convex envelope of sqrt(1 + i^2) C(i) / C(0) over the feasible grades (min_effort_per_m's grid),
    scaled as min_effort_per_m is. By Jensen's inequality every walk of horizontal length l >= d and net rise dz
    costs at least l g(dz / l). Without dz: d x min_effort_per_m. The native engine computes the same on its own
    (EffortBound)."""

    def __init__(self, params, network=True):
        self.up, self.down = params.max_uphill_grade, params.max_downhill_grade
        self.grades, self.values = _hull(self.up, self.down)
        self.surface, self.cross = _least_factors(params, network)
        self.pace = params.reference_pace_m_per_min
        self.flat = min_effort_per_m(params, network)
        climb = descent = math.inf
        self.climb_grade = self.descent_grade = 0.
        for g, v in zip(self.grades, self.values):
            if g > 0 and v / g < climb:
                climb, self.climb_grade = v / g, g
            elif g < 0 and v / -g < descent:
                descent, self.descent_grade = v / -g, g
        self.climb_ratio, self.descent_ratio = climb, descent

    def envelope(self, grade):
        k = bisect.bisect_right(self.grades, grade)
        if k == 0:
            return self.values[0]
        if k == len(self.grades):
            return self.values[-1]
        k -= 1
        if grade == self.grades[k]:
            return self.values[k]
        g0, g1, v0, v1 = self.grades[k], self.grades[k + 1], self.values[k], self.values[k + 1]
        return v0 + (grade - g0) * (v1 - v0) / (g1 - g0)

    def __call__(self, d, dz):
        if not math.isfinite(dz):
            return d * self.flat
        if dz == 0 and d <= 0:
            return 0.
        length = d  # l g(dz / l) is convex in l: least at the shortest feasible length or at the optimal grade's
        if dz > 0:
            length = max(length, dz / self.up)
        if dz < 0:
            length = max(length, -dz / self.down)
        if dz > 0 and dz / length > self.climb_grade:
            raw = dz * self.climb_ratio
        elif dz < 0 and dz / length < self.descent_grade:
            raw = -dz * self.descent_ratio
        else:
            raw = length * self.envelope(dz / length)
        return raw * (1 - BOUND_MARGIN) * self.surface * self.cross / self.pace


def min_effort(d, dz, params, network=True):
    """Bound(params, network)(d, dz): the least effort of any walk d metres apart rising dz."""
    return Bound(params, network)(d, dz)
