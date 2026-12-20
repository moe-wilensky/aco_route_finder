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
    {"effort": {"max_downhill_grade_pct": 46}},  # beyond Minetti's fit
    {"effort": {"cross_slope_curve": "10:1, 20:2"}},  # must start at 0
    {"effort": {"cross_slope_curve": "0:1, 20:2, 20:3"}},
    {"effort": {"cross_slope_curve": "0:1, 20:0.9"}},
    {"effort": {"cross_slope_curve": "0:1, 20:2, 40:1.5"}},
    {"effort": {"cross_slope_curve": "0:1, 20"}},
    {"effort": {"cross_slope_curve": "0:1, 20:inf"}},
    {"effort": {"cross_slope_curve": "0:1, nan:1.5, 50:2"}},
    {"effort": {"cross_slope_curve": "0:1, inf:2"}},
    {"effort": {"off_network_factor": 0.5}},
    {"effort": {"fine_grade_window_m": 0.5}},  # 0 (off) or at least 1 m
    {"effort": {"fine_grade_window_m": -10}},
    {"effort": {"good_road_factor": 0.99}},
    {"effort": {"abandoned_road_factor": "inf"}},
    {"network": {"grade_smoothing_m": -1}},
    {"network": {"grade_smoothing_m": "nan"}},
    {"network": {"junction_m": 1}},
    {"network": {"endpoint_join_m": -1}},
    {"network": {"endpoint_join_m": "inf"}},
    {"drive": {"destination_snap_m": 10}},  # replaced by network.endpoint_join_m (A2)
    {"search": {"time_limit_s": 0}},
    {"search": {"memory_limit_mb": -1}},
    {"search": {"max_expansions": -1}},
    {"search": {"max_expansions": 2.5}},
    {"search": {"max_expansions": 1e30}},
    {"effort": {"off_network_factor": "nan"}},
    {"search": {"time_limit_s": "inf"}},
    {"area": {"exclusions": "[[[-117.5, 49.7], [-117.4, 49.7]]]"}},  # two corners
    {"area": {"exclusions": "[[[-117.5, 49.7], [-117.4, 49.7], [-117.4, 95]]]"}},  # latitude out of range
    {"area": {"exclusions": "[[[0, 0], [1, 1], [1, 0], [0, 1]]]"}},  # crosses itself
    {"area": {"exclusions": "not json"}},
])
def test_invalid_values_are_rejected(values):
    with pytest.raises(ValueError):
        Settings.from_dict(values)


def test_values_override_defaults():
    s = Settings.from_dict({"effort": {"reference_pace_m_per_min": "75"}})
    assert s.effort.reference_pace_m_per_min == 75
    assert s.search.time_limit_s == Settings().search.time_limit_s


def test_cross_slope_curve_reads_from_ini_text_and_round_trips():
    s = Settings.from_dict({"effort": {"cross_slope_curve": "0:1, 25:1.2,60:2.5"}})
    assert s.effort.cross_slope_curve == ((0., 1.), (25., 1.2), (60., 2.5))
    assert Settings.from_dict(s.to_dict()) == s
    assert Settings.from_ini("least_effort.ini").effort.cross_slope_curve == Settings().effort.cross_slope_curve


def test_network_section_reads_from_ini():
    s = Settings.from_ini("least_effort.ini")
    assert s.network.grade_smoothing_m == 30 and s.effort.abandoned_road_factor == 1.25
    assert Settings.from_dict({"network": {"grade_smoothing_m": "0"}}).network.grade_smoothing_m == 0


def test_search_strategy(tmp_path):
    assert Settings.from_dict({"search": {}}).search.strategy == "reverse_dijkstra"
    path = tmp_path / "strategy.ini"
    path.write_text("[search]\nstrategy = reverse_dijkstra\n")
    assert Settings.from_ini(path).to_dict()["search"]["strategy"] == "reverse_dijkstra"
    with pytest.raises(ValueError, match="strategy"):
        Settings.from_dict({"search": {"strategy": "unknown"}})


def test_exclusions_read_as_wgs84_rings_from_ini_text_and_lists():
    ring = [[-117.5, 49.7], [-117.4, 49.7], [-117.4, 49.8]]
    text = Settings.from_dict({"area": {"exclusions": "[[[-117.5, 49.7], [-117.4, 49.7], [-117.4, 49.8]]]"}})
    given = Settings.from_dict({"area": {"exclusions": [ring]}})
    assert text.area.exclusions == given.area.exclusions == (tuple(map(tuple, ring)),)
    assert Settings().area.exclusions == ()


def test_named_profiles_set_their_keys_over_the_values_given():
    s = Settings.from_dict({"effort": {"profile": "easy", "reference_pace_m_per_min": "95"},
                            "drive": {"vehicle": "four_by_four"}})
    assert s.effort.reference_pace_m_per_min == 70 and s.effort.max_uphill_grade_pct == 30
    assert s.time.max_kmh == 5 and s.drive.poor_speed_kmh == {name: 25. for name in s.drive.poor_speed_kmh}
    assert s.drive.paved_speed_kmh == Settings().drive.paved_speed_kmh  # keys a vehicle does not name are kept
    assert Settings.from_dict(s.to_dict()) == s
    plain = Settings.from_dict({"effort": {"reference_pace_m_per_min": "95"}})
    assert plain.effort.reference_pace_m_per_min == 95 and plain.effort.profile == ""
    for section, key in (("effort", "profile"), ("drive", "vehicle")):
        with pytest.raises(ValueError, match=key):
            Settings.from_dict({section: {key: "sprinter"}})


def test_the_time_model_is_checked():
    assert Settings.from_dict({"time": {"enabled": "false"}}).time.enabled is False
    with pytest.raises(ValueError, match="surface_speed"):
        Settings.from_dict({"time": {"surface_speed": "good_road:1"}})
    with pytest.raises(ValueError, match="off_network_speed"):
        Settings.from_dict({"time": {"off_network_speed": "1.5"}})
    with pytest.raises(ValueError, match="Unknown setting"):
        Settings.from_dict({"time": {"pace": "1"}})
