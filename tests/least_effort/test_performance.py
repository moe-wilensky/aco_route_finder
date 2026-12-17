from copy import deepcopy

import pytest

from benchmarks.least_effort.performance import cache_bytes, check


def test_shared_cache_entries_count_once(tmp_path):
    row = {"fingerprints": {"grid": "g", "network": "n", "vehicle": "v"}}
    for kind, key in (("terrain", "g"), ("network", "n"), ("vehicle", "v")):
        root = tmp_path / "least-effort" / kind / key
        root.mkdir(parents=True)
        (root / "info.json").write_bytes(b"{}")
    assert cache_bytes({"rounds": [row, row]}, tmp_path) == 6


def test_performance_rejects_lost_stops_even_with_same_optimum():
    journey = {"status": "optimal", "search_status": "optimal", "effort_min": 1.,
               "coverage": {"unknown_cells_on_path": 0}, "stops_seeded": 2,
               "replay": {"matches": True, "unknown_cells_on_path": 0}}
    row = {"growth": {}, "fingerprints": {}, "tiles": {}, "journeys": {"primary": journey}}
    trial = {"accepted_round": 0, "rounds": [row]}
    warm = deepcopy(trial)
    warm["rounds"][0]["journeys"]["primary"]["stops_seeded"] = 1
    with pytest.raises(ValueError, match="stops_seeded"):
        check({"first": trial, "warm": [warm]}, trial)
