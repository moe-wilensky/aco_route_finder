import math

import pytest

from least_effort import effort
from least_effort.contract import EffortParams
from least_effort.settings import Settings


@pytest.fixture
def params():
    return EffortParams.from_settings(Settings())


def test_minetti_curve_values():
    assert effort.minetti(0) == 3.6
    # 155.4(.45)^5 - 30.4(.45)^4 - 43.3(.45)^3 + 46.3(.45)^2 + 19.5(.45) + 3.6, worked by hand
    assert effort.minetti(0.45) == pytest.approx(19.426, abs=1e-3)
    assert effort.minetti(-0.45) == pytest.approx(4.032, abs=1e-3)


def test_flat_kilometre_costs_twelve_and_a_half_minutes_at_80_m_per_min(params):
    assert effort.step_effort(1000., 0., 0., 1., params) == pytest.approx(12.5, rel=1e-12)
    assert effort.step_effort(1000., 0., 0., 1.5, params) == pytest.approx(18.75, rel=1e-12)


def test_effort_uses_the_ground_length_and_the_grade_over_the_horizontal_run(params):
    expected = math.hypot(100., 10.) / 80 * effort.minetti(0.1) / 3.6 * 1.5
    assert effort.step_effort(100., 10., 0., 1.5, params) == pytest.approx(expected, rel=1e-12)


def test_uphill_costs_more_than_the_same_downhill(params):
    assert effort.step_effort(100., 10., 0., 1., params) > effort.step_effort(100., -10., 0., 1., params)


def test_moderate_descent_is_economical_and_a_steep_one_expensive(params):
    level = effort.step_effort(100., 0., 0., 1., params)
    moderate = effort.step_effort(100., -15., 0., 1., params)
    steep = effort.step_effort(100., -40., 0., 1., params)
    assert moderate < level < steep


def test_grades_over_the_limits_are_infeasible():
    p = EffortParams.from_settings(Settings.from_dict({"effort": {"max_uphill_grade_pct": 30, "max_downhill_grade_pct": 20}}))
    assert math.isfinite(effort.step_effort(100., 30., 0., 1., p))
    assert effort.step_effort(100., 30.01, 0., 1., p) == math.inf
    assert math.isfinite(effort.step_effort(100., -20., 0., 1., p))
    assert effort.step_effort(100., -20.01, 0., 1., p) == math.inf


def test_cross_slope_curve_interpolates_and_holds_its_last_factor(params):
    # default curve 0:1, 15:1, 30:1.15, 50:1.5, 70:2, 100:3
    assert effort.cross_slope_factor(0.1, params) == 1.
    assert effort.cross_slope_factor(0.4, params) == pytest.approx(1.325)
    assert effort.cross_slope_factor(-0.4, params) == pytest.approx(1.325)
    assert effort.cross_slope_factor(2., params) == 3.
    flat = effort.step_effort(100., 0., 0., 1., params)
    assert effort.step_effort(100., 0., 0.4, 1., params) == pytest.approx(flat * 1.325)


def test_a_step_needs_horizontal_length(params):
    with pytest.raises(ValueError):
        effort.step_effort(0., 1., 0., 1., params)


NARROW = EffortParams(60., .3, .05, 1.2, [0., .5], [1.1, 2.], [1.3, 1.4, 1.5, 1.6])  # least grade at the -5% limit


@pytest.mark.parametrize("which", ["defaults", "narrow"])
@pytest.mark.parametrize("network", [True, False])
def test_min_effort_per_m_bounds_every_movement_and_is_tight(params, which, network):
    p = params if which == "defaults" else NARROW
    bound = effort.min_effort_per_m(p, network)
    surface = min(p.off_network_factor, *p.surface_factors) if network else p.off_network_factor
    grades = [-p.max_downhill_grade + k * 1e-4 for k in range(int((p.max_uphill_grade + p.max_downhill_grade) / 1e-4) + 1)]
    per_m = [effort.step_effort(1., g, 0., surface, p) / effort.cross_slope_factor(0., p) * min(p.cross_slope_factors)
             for g in grades + [p.max_uphill_grade]]
    assert bound <= min(per_m) <= bound * (1 + 1e-5)
    # Any feasible straight movement costs at least the bound per horizontal metre, whatever its surface or cross slope.
    for g in (-p.max_downhill_grade, -.02, 0., .1, p.max_uphill_grade):
        for cross in (0., .2, .9):
            assert effort.step_effort(7., 7 * g, cross, surface, p) >= 7 * bound
