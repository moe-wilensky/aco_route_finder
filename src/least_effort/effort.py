"""Walking effort model, pure Python in float64 (the native engine has its own C++ implementation).

The effort of one straight step is

    L / pace x C(i) / C(0) x surface x cross_slope_factor

in equivalent minutes of level walking at the reference pace. L is the step's length along the
ground (3D) and i its along-step grade, rise / horizontal run. C is the metabolic cost of walking
per metre (J/kg/m) fitted by Minetti et al. 2002 for |i| <= 0.45; settings keep the grade limits
inside that range. A step steeper than the limits is infeasible: its effort is infinite.
"""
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
    surface = min(params.off_network_factor, *params.surface_factors) if network else params.off_network_factor
    return float(per_m.min()) * (1 - BOUND_MARGIN) * surface * float(np.min(params.cross_slope_factors)) \
        / params.reference_pace_m_per_min
