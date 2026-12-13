import pytest

from least_effort.settings import Settings


def test_config_and_template_are_identical():
    assert Settings.from_ini("least_effort.ini").to_dict() == Settings.from_ini("least_effort.ini.template").to_dict()


def test_unknown_sections_and_keys_are_rejected():
    with pytest.raises(ValueError, match="section"):
        Settings.from_dict({"planner": {}})
    with pytest.raises(ValueError, match="effort.speed"):
        Settings.from_dict({"effort": {"speed": 1}})


@pytest.mark.parametrize("values", [
    {"effort": {"reference_pace_m_per_min": 0}},
    {"effort": {"max_uphill_grade_pct": 120}},
    {"effort": {"off_network_factor": 0.5}},
    {"search": {"time_limit_s": 0}},
    {"search": {"memory_limit_mb": -1}},
    {"effort": {"off_network_factor": "nan"}},
    {"search": {"time_limit_s": "inf"}},
])
def test_invalid_values_are_rejected(values):
    with pytest.raises(ValueError):
        Settings.from_dict(values)


def test_values_override_defaults():
    s = Settings.from_dict({"effort": {"reference_pace_m_per_min": "75"}})
    assert s.effort.reference_pace_m_per_min == 75
    assert s.search.time_limit_s == Settings().search.time_limit_s
