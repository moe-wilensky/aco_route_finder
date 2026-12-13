import configparser
import json
import os
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import psutil
import pytest

from aco_router.settings import Settings
from least_effort import __main__ as cli
from least_effort import benchmark

ROOT = Path(__file__).resolve().parents[2]
CASES = ROOT / benchmark.CASES
MB = 1024 ** 2


def repo_cases():
    return {case["name"]: case for case in json.loads(CASES.read_text())["cases"]}


@pytest.fixture
def config(tmp_path):
    """A copy of config.ini as the baseline runs it: workers = 1, memory_limit_mb = 12000."""
    ini = configparser.ConfigParser()
    ini.read(ROOT / "config.ini")
    ini["planner"].update(workers="1", memory_limit_mb="12000", live_view="false", work_dir=str(tmp_path / "work"))
    path = tmp_path / "config.ini"
    with path.open("w") as out:
        ini.write(out)
    return path


@pytest.fixture
def cases_file(tmp_path):
    cases = repo_cases()
    path = tmp_path / "cases.json"
    path.write_text(json.dumps({"cases": [cases["5km-slocan-valley"], cases["hillside-polygon"], cases["flat-throughput"]]}))
    return path


def route_result(settings, cost=1234.5):
    return {"status": "valid", "settings": settings.to_dict(), "warnings": ["w"], "acquisition_s": 1., "preparation_s": 2.,
            "search_s": 3., "routes": [{
                "id": "r1", "rank": 1, "validated": True, "cost": cost, "cost_terms": {"length": 100.}, "optimal": False,
                "status": "valid", "profile": settings.profile,
                "coordinates": [[settings.start_lon, settings.start_lat], [settings.end_lon, settings.end_lat]],
                "metrics": {"distance_m": 100., "profile": [[0., 500., 0.], [100., 510., 0.]]}}]}


def test_repo_cases_have_runnable_inputs_and_todo_placeholders():
    # Road and trail switches and a drawn area in the config must not reach a case.
    base = replace(Settings.from_ini(ROOT / "config.ini"), use_roads=True, prefer_road_walking=True, walk_mapped_trails=True,
                   walk_skid_tracks=True, road_origin_id="1", search_polygon=[[-117.5, 49.7], [-117.4, 49.7], [-117.4, 49.8]])
    ready = benchmark.load_cases(CASES)
    assert [case["name"] for case in ready] == ["5km-slocan-valley", "15km-slocan-valley", "30km-north-west",
                                                "hillside-polygon", "slocan-drive", "slocan-drive-walk"]
    for case in ready:
        settings = benchmark.existing_settings(base, case, seconds=600)
        assert (settings.start_lat, settings.end_lon, settings.profile) == (case["start_lat"], case["end_lon"], case["profile"])
        assert settings.time_limit_s == 600
        drives = case["journey"] == "drive_walk"
        assert (settings.use_roads, settings.prefer_road_walking, settings.walk_mapped_trails, settings.walk_skid_tracks) == (drives,) * 4
        assert settings.road_time_limit_s == (600 if drives else base.road_time_limit_s)
        assert settings.search_polygon == case.get("settings", {}).get("search_polygon")
        assert settings.bounds is None or case["name"] == "hillside-polygon"
    hillside = benchmark.existing_settings(base, repo_cases()["hillside-polygon"])
    assert hillside.search_polygon == repo_cases()["hillside-polygon"]["settings"]["search_polygon"]
    assert (hillside.time_limit_s, hillside.road_time_limit_s) == (base.time_limit_s, base.road_time_limit_s)
    todo = {case["category"] for case in repo_cases().values() if case["status"] == "todo"}
    assert todo == {"flat_throughput", "dense_logging_roads", "remote_wilderness", "mixed_lidar_coverage",
                    "dense_vegetation", "gpx_reference"}


def test_todo_and_unknown_cases_are_refused(cases_file, config, tmp_path):
    with pytest.raises(ValueError, match="todo"):
        benchmark.load_cases(cases_file, ["flat-throughput"])
    with pytest.raises(ValueError, match="Unknown"):
        benchmark.load_cases(cases_file, ["nowhere"])
    with pytest.raises(SystemExit) as exit_:
        cli.main(["benchmark", "--engine", "existing", "--existing-config", str(config), "--cases-file", str(cases_file),
                  "--cases", "flat-throughput", "--output", str(tmp_path / "out")])
    assert exit_.value.code == 2
    assert not (tmp_path / "out").exists()


def test_benchmark_records_inputs_settings_time_memory_and_route(monkeypatch, cases_file, config, tmp_path):
    received = []

    def fake_find_routes(settings, progress):
        received.append(settings.to_dict())
        progress({"phase": "screening"})
        held = np.ones(300 * MB // 8)  # touched, so resident
        time.sleep(0.5)
        del held
        return route_result(settings)

    monkeypatch.setattr(benchmark, "find_routes", fake_find_routes)
    before_mb = psutil.Process().memory_info().rss / MB
    root, records = benchmark.benchmark("existing", config, cases_file, seconds=42, output=tmp_path / "out", isolate=False)

    assert root == tmp_path / "out"
    assert json.loads((root / "summary.json").read_text()) == json.loads(json.dumps(records))
    assert [r["case"]["name"] for r in records] == ["5km-slocan-valley", "hillside-polygon"]
    for record, settings in zip(records, received):
        assert record["settings"] == settings
        assert settings["time_limit_s"] == 42 and settings["workers"] == 1 and settings["memory_limit_mb"] == 12000
        assert (settings["start_lat"], settings["end_lat"]) == (record["case"]["start_lat"], record["case"]["end_lat"])
        assert record["status"] == "valid" and record["error"] is None
        assert record["wall_s"] >= 0.5
        assert record["peak_rss_mb"] >= before_mb + 250  # the sampler saw the allocation it no longer holds
        assert (record["acquisition_s"], record["preparation_s"], record["search_s"]) == (1., 2., 3.)
        assert record["route"]["cost"] == 1234.5 and record["route"]["metrics"] == {"distance_m": 100.}
        assert record["route"]["coordinates"][0] == [settings["start_lon"], settings["start_lat"]]
        name = record["case"]["name"]
        assert record["files"] == {"result": f"{name}-result.json", "geojson": f"{name}-routes.geojson"}
        assert json.loads((root / record["files"]["result"]).read_text())["routes"][0]["id"] == "r1"
        assert json.loads((root / record["files"]["geojson"]).read_text())["features"][0]["properties"]["id"] == "r1"
    assert received[1]["search_polygon"] == repo_cases()["hillside-polygon"]["settings"]["search_polygon"]
    run = json.loads((root / "run.json").read_text())
    assert run["cases"] == ["5km-slocan-valley", "hillside-polygon"] and run["seconds"] == 42
    assert run["hardware"]["logical_cpus"] == os.cpu_count()
    assert run["hardware"]["mem_total_mb"] == round(psutil.virtual_memory().total / MB)  # MemTotal


def test_a_failed_case_is_recorded_and_the_run_goes_on(monkeypatch, cases_file, config, tmp_path):
    def fake_find_routes(settings, progress):
        if settings.search_polygon is None:
            raise RuntimeError("terrain unavailable")
        return route_result(settings) | {"status": "infeasible", "routes": []}

    monkeypatch.setattr(benchmark, "find_routes", fake_find_routes)
    root, records = benchmark.benchmark("existing", config, cases_file, output=tmp_path / "out", isolate=False)
    failed, empty = records
    assert failed["status"] == "error" and "terrain unavailable" in failed["error"]
    assert failed["route"] is None and failed["files"] == {} and failed["wall_s"] >= 0
    assert empty["status"] == "infeasible" and empty["route"] is None and empty["route_count"] == 0
    assert empty["files"] == {"result": "hillside-polygon-result.json"}
    assert empty["settings"]["time_limit_s"] == Settings.from_ini(config).time_limit_s
    assert sorted(p.name for p in root.iterdir()) == ["hillside-polygon-result.json", "run.json", "summary.json"]


def test_a_case_process_that_fails_returns_its_error():
    outcome = benchmark._isolated({"nonsense_key": 1}, "broken")  # the real spawned process; Settings rejects the key
    assert outcome["result"] is None and outcome["wall_s"] is None
    assert "nonsense_key" in outcome["error"] and "Traceback" in outcome["error"]


def test_hardware_parsers():
    lscpu = ("Architecture:   x86_64\nModel name:     Intel(R) Core(TM) i7-10700 CPU @ 2.90GHz\nThread(s) per core:  2\n"
             "Core(s) per socket:   8\nSocket(s):            1\nFlags: fpu vme: de\n")
    assert benchmark.parse_lscpu(lscpu) == {"cpu_model": "Intel(R) Core(TM) i7-10700 CPU @ 2.90GHz", "sockets": 1,
                                            "cores_per_socket": 8, "threads_per_core": 2}
    assert benchmark.parse_lscpu("") == {"cpu_model": None, "sockets": None, "cores_per_socket": None, "threads_per_core": None}
    assert benchmark.parse_meminfo("MemTotal:       24518212 kB\nMemFree:  1 kB\n") == 23944
    assert benchmark.parse_meminfo("") is None
    assert benchmark.parse_nvidia_smi("NVIDIA GeForce RTX 2060 SUPER, 8192, 617.24\n") == [
        {"name": "NVIDIA GeForce RTX 2060 SUPER", "memory_mb": 8192, "driver": "617.24"}]
    assert benchmark.parse_nvidia_smi("") == []
