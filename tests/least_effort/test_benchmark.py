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
                                                "hillside-polygon", "slocan-drive", "slocan-drive-walk",
                                                "slocan-park-drive-walk", "dense-logging-roads",
                                                "remote-wilderness", "remote-drive-walk"]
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
    assert todo == {"flat_throughput", "mixed_lidar_coverage",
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


# --- engine walk: the native walk on a saved run's area, re-scored ---

def walk_setup(tmp_path):
    """The synthetic area as a case, its config, and a saved existing run of it with a route round the lake."""
    from fixtures import X0, Y0, local_area, lonlat
    area = local_area(tmp_path)
    area.write_layers(lakes=[area.lake], rivers=[], streams=[])
    s = area.settings
    config = tmp_path / "area.ini"
    ini = configparser.ConfigParser()
    ini.read(ROOT / "config.ini")
    ini["planner"].update(data_dir=s.data_dir, work_dir=s.work_dir)
    with config.open("w") as out:
        ini.write(out)
    case = {"name": "area", "status": "ready", "category": "test", "journey": "walk", "profile": "reasonably_fit",
            "start_lat": s.start_lat, "start_lon": s.start_lon, "end_lat": s.end_lat, "end_lon": s.end_lon}
    cases = tmp_path / "walk-cases.json"
    cases.write_text(json.dumps({"cases": [case, case | {"name": "drive", "journey": "drive_walk"}]}))
    route = [list(lonlat(x, y)) for x, y in ((X0 + 255, Y0 - 255), (X0 + 350, Y0 - 420), (X0 + 550, Y0 - 420),
                                              (X0 + 645, Y0 - 255))]  # round the lake's south end
    saved = tmp_path / "baseline"
    saved.mkdir()
    (saved / "area-result.json").write_text(json.dumps(
        {"status": "valid", "settings": s.to_dict(), "routes": [{"cost": 99., "status": "valid", "coordinates": route}]}))
    return area, config, cases, saved, route


def test_walk_benchmark_records_the_walk_and_its_coverage_and_rescores_both_routes(tmp_path):
    pytest.importorskip("least_effort_native")
    import reference
    from least_effort import geodata, validation
    from least_effort.contract import EffortParams
    from least_effort.settings import Settings as EffortSettings
    area, config, cases, saved, route = walk_setup(tmp_path)
    root, records = benchmark.benchmark("walk", config, cases, ["area"], seconds=30, output=tmp_path / "out", isolate=False,
                                        effort_config=ROOT / "least_effort.ini", baselines=[tmp_path / "none", saved],
                                        no_lidar_resolution_m=10)
    (record,) = records
    assert record["error"] is None and record["status"] == "done" and list(record["walks"]) == ["off"]
    assert record["network"] is None and root.name == "out"
    walk = record["walks"]["off"]
    assert walk["limit"] is None
    grid, info = geodata.prepare_grid(area.settings, 10)
    params = EffortParams.from_settings(EffortSettings.from_ini(ROOT / "least_effort.ini"))
    j0_cost, j0_cells = reference.walk(grid, params, *info["endpoints"])
    flags = reference.coverage(grid, params, *info["endpoints"])
    assert {k: walk["coverage"][k] for k in flags} == flags and walk["coverage"]["network"] == "off"
    assert walk["coverage"]["area"] == "auto" and not record["grid"]["fixed_area"]  # no polygon or bounds
    assert walk["status"] == ("incomplete_coverage" if any(flags.values()) else "optimal")
    assert walk["effort_min"] == pytest.approx(j0_cost, rel=1e-9)  # round the lake, on the area's DEM
    assert walk["replay"]["feasible"] and walk["replay"]["rel_diff"] < 1e-9
    assert (walk["legs"], walk["network_legs"], walk["transfers"], walk["network_m"]) == (1, 0, 0, 0)
    saved_walk = json.loads((root / record["files"]["walk"]).read_text())
    cells = [tuple(c) for c in saved_walk["walks"]["off"]["result"]["stats"]["cells"]]
    assert walk["walk"]["feasible"] and walk["walk"]["effort_min"] == pytest.approx(j0_cost, rel=1e-9)
    assert not set(cells) & {tuple(c) for c in np.argwhere(grid.mask == 1)}
    line = validation.replay_line(grid, geodata.to_grid_xy(grid, route), params)
    assert record["baseline_line"]["effort_min"] == pytest.approx(line.effort_min, rel=1e-12)
    assert record["baseline_line"]["feasible"] and record["baseline_line"]["horizontal_m"] > walk["walk"]["horizontal_m"]
    assert walk["zigzag"]["excess"] >= 1 and walk["zigzag"]["simplified_m"] <= walk["walk"]["horizontal_m"]
    assert walk["walk_line"]["horizontal_m"] == pytest.approx(walk["walk"]["horizontal_m"])
    assert record["grid"]["water_known"] and record["grid"]["barrier_cells"] > 0 and record["grid"]["lidar_share"] == 0
    assert record["settings"]["least_effort"]["search"]["time_limit_s"] == 30
    assert record["baseline"]["file"] == str(saved / "area-result.json") and record["baseline"]["cost"] == 99.
    assert walk["expanded"] > 0 and walk["peak_bytes"] >= grid.elevation.size * 9 and walk["peak_rss_mb"] > 0
    assert record["prepare_s"] >= 0 and walk["search_s"] >= 0 and walk["wall_s"] >= walk["search_s"]
    assert walk["latency_s"] is None  # the grid was built, not loaded from its cache
    features = json.loads((root / record["files"]["geojson"]).read_text())["features"]
    assert [(f["properties"]["engine"], f["properties"].get("network")) for f in features] == [
        ("least_effort", "off"), ("existing", None)]
    assert features[1]["geometry"]["coordinates"] == route
    assert json.loads((root / "summary.json").read_text()) == json.loads(json.dumps(records))
    run = json.loads((root / "run.json").read_text())
    assert run["engine"] == "walk" and run["resolution_m"] == 10 and run["baselines"][1] == str(saved)
    assert run["networks"] == ["off"]


def test_walk_benchmark_walks_with_and_without_the_network(tmp_path, monkeypatch):
    pytest.importorskip("least_effort_native")
    import reference
    from fixtures import X0, Y0
    from least_effort import geodata, validation
    from least_effort.contract import EffortParams
    from least_effort.settings import Settings as EffortSettings
    area, config, cases, saved, _ = walk_setup(tmp_path)
    y = Y0 - 255  # the endpoints' row: a road straight across the lake, and a path to it from the north
    area.write_roads([({"DIGITAL_ROAD_ATLAS_LINE_ID": 1, "FEATURE_TYPE": "Road", "ROAD_CLASS": "local",
                        "ROAD_SURFACE": "rough"}, [(X0 + 300, y), (X0 + 600, y)])])
    area.write_osm([(10, {"highway": "path"}, [101, 102], [(X0 + 350, Y0 - 100), (X0 + 350, y)])])
    monkeypatch.chdir(tmp_path)  # the default output directory
    root, (record,) = benchmark.benchmark("walk", config, cases, ["area"], isolate=False, baselines=[saved],
                                          effort_config=ROOT / "least_effort.ini", no_lidar_resolution_m=10,
                                          networks=["off", "on", "off"])
    assert root.name.startswith("network-") and root.parent == Path(benchmark.OUTPUT_ROOT)  # relative to the cwd
    assert record["error"] is None and list(record["walks"]) == ["off", "on"]
    off, on = record["walks"]["off"], record["walks"]["on"]
    info = record["network"]["info"]
    assert info["complete"] and info["cache_hit"] and len(info["water"]["assumed_bridges"]) == 1  # warm: from the cache
    assert record["network"]["cold_s"] > 0 and record["network"]["warm_s"] > 0
    assert on["coverage"]["network"] == {"dra": "available", "osm": "available"}
    # Along the road over the lake: cheaper than round it, and the same walk as J0's over the network.
    grid, ginfo = geodata.prepare_grid(area.settings, 10)
    effort = EffortSettings.from_ini(ROOT / "least_effort.ini")
    params = EffortParams.from_settings(effort)
    net, _ = geodata.prepare_network(area.settings, grid, ginfo, effort.network)
    j0_cost, j0_states = reference.walk(grid, params, *ginfo["endpoints"], network=net)
    assert on["effort_min"] == pytest.approx(j0_cost, rel=1e-9) and on["effort_min"] < off["effort_min"]
    assert on["replay"]["feasible"] and on["replay"]["rel_diff"] < 1e-9
    assert (on["legs"], on["network_legs"], on["transfers"], on["assumed_bridges"], on["sources"]) == (3, 1, 2, 1, 1)
    assert on["replay"]["water"] == {"feasible": True, "assumed": 1, "reason": None}
    assert on["surfaces_m"]["good_road"] == pytest.approx(on["network_m"]) and 290 < on["network_m"] < 310
    assert on["latency_s"] is None  # the grid was built here
    _, (again,) = benchmark.benchmark("walk", config, cases, ["area"], output=tmp_path / "again", isolate=False, baselines=[saved],
                                      effort_config=ROOT / "least_effort.ini", no_lidar_resolution_m=10, networks=["on"])
    assert again["grid"]["cache_hit"] and list(again["walks"]) == ["on"]
    warm = again["walks"]["on"]
    assert warm["latency_s"] == pytest.approx(again["prepare_s"] + again["network"]["warm_s"] + warm["wall_s"])
    assert warm["effort_min"] == pytest.approx(on["effort_min"], rel=1e-12) and again["baseline_line"] is not None
    assert "walk" not in on and off["walk"]["feasible"]  # the terrain re-scores are the terrain-only walk's
    saved_walk = json.loads((root / record["files"]["walk"]).read_text())
    states = [tuple(s) if isinstance(s, list) else s for s in saved_walk["walks"]["on"]["result"]["stats"]["states"]]
    assert validation.replay_walk(grid, net, states, params).effort_min == pytest.approx(on["effort_min"], rel=1e-9)
    assert saved_walk["network"]["info"]["km"] == pytest.approx(info["km"])
    features = json.loads((root / record["files"]["geojson"]).read_text())["features"]
    assert [(f["properties"]["engine"], f["properties"].get("network"), f["properties"].get("on")) for f in features] == [
        ("least_effort", "off", "terrain"), ("least_effort", "on", "terrain"), ("least_effort", "on", "network"),
        ("least_effort", "on", "terrain"), ("existing", None, None)]
    assert json.loads((root / "run.json").read_text())["networks"] == ["off", "on"]


@pytest.mark.parametrize("broken", ["network", "walk", "replay"])
def test_a_failing_network_mode_keeps_the_terrain_walk(tmp_path, monkeypatch, capsys, broken):
    pytest.importorskip("least_effort_native")
    from fixtures import X0, Y0
    from least_effort import engine, geodata, validation
    area, config, cases, saved, _ = walk_setup(tmp_path)
    area.write_roads([({"DIGITAL_ROAD_ATLAS_LINE_ID": 1, "FEATURE_TYPE": "Road", "ROAD_CLASS": "local",
                        "ROAD_SURFACE": "rough"}, [(X0 + 300, Y0 - 255), (X0 + 600, Y0 - 255)])])
    target, name = {"network": (geodata, "prepare_network"), "walk": (engine, "walk"),
                    "replay": (validation, "replay_walk")}[broken]
    real = getattr(target, name)

    def failing(*args, **kw):  # the network's build, or the walk on it, or its replay
        if broken == "network" or kw.get("network") is not None or (broken == "replay" and args[1] is not None):
            raise RuntimeError(f"{broken} broke")
        return real(*args, **kw)

    monkeypatch.setattr(target, name, failing)
    root, (record,) = benchmark.benchmark("walk", config, cases, ["area"], output=tmp_path / "out", isolate=False,
                                          baselines=[saved], no_lidar_resolution_m=10, networks=["on", "off"])
    assert record["status"] == "done" and record["error"] is None and list(record["walks"]) == ["on", "off"]
    assert record["walks"]["on"]["status"] == "error" and f"{broken} broke" in record["walks"]["on"]["error"]
    assert record["walks"]["off"]["effort_min"] > 0 and record["walks"]["off"]["walk"]["feasible"]
    saved_walk = json.loads((root / record["files"]["walk"]).read_text())
    assert "broke" in saved_walk["walks"]["on"]["error"] and saved_walk["walks"]["off"]["result"]["legs"]
    features = json.loads((root / record["files"]["geojson"]).read_text())["features"]
    assert [f["properties"].get("network") for f in features] == ["off", None]
    run = benchmark.benchmark  # the CLI, in-process so the failing step stays patched
    monkeypatch.setattr(benchmark, "benchmark", lambda *args, **kw: run(*args, **kw | {"isolate": False}))
    capsys.readouterr()
    assert cli.main(["benchmark", "--engine", "walk", "--existing-config", str(config), "--cases-file", str(cases),
                     "--cases", "area", "--baseline", str(saved), "--no-lidar-resolution", "10",
                     "--network", "on,off", "--output", str(tmp_path / "cli")]) == 0
    line = json.loads(capsys.readouterr().out.strip().splitlines()[-2])  # the case's line, then the output root
    assert line["status"] == "done" and line["walks"]["on"] == {"status": "error", "error": f"RuntimeError: {broken} broke"}
    assert line["walks"]["off"]["effort_min"] == pytest.approx(record["walks"]["off"]["effort_min"])
    monkeypatch.setattr(target, name, lambda *args, **kw: (_ for _ in ()).throw(RuntimeError("all broke")))
    _, (record,) = benchmark.benchmark("walk", config, cases, ["area"], output=tmp_path / "all", isolate=False,
                                       baselines=[saved], no_lidar_resolution_m=10, networks=["on"])
    assert record["status"] == "error" and record["walks"]["on"]["status"] == "error"  # no walk came through


def test_walk_benchmark_refuses_unknown_network_modes(tmp_path):
    area, config, cases, saved, _ = walk_setup(tmp_path)
    with pytest.raises(ValueError, match="Network modes"):
        benchmark.benchmark("walk", config, cases, ["area"], output=tmp_path / "out", isolate=False, baselines=[saved],
                            networks=["yes"])
    with pytest.raises(SystemExit) as exit_:
        cli.main(["benchmark", "--engine", "walk", "--existing-config", str(config), "--cases-file", str(cases),
                  "--cases", "area", "--baseline", str(saved), "--network", "off,both", "--output", str(tmp_path / "out")])
    assert exit_.value.code == 2 and not (tmp_path / "out").exists()


def test_walk_benchmark_refuses_drive_journeys_and_cases_without_a_baseline(tmp_path):
    area, config, cases, saved, _ = walk_setup(tmp_path)
    with pytest.raises(ValueError, match="walk journeys only"):
        benchmark.benchmark("walk", config, cases, ["drive"], output=tmp_path / "out", isolate=False, baselines=[saved])
    with pytest.raises(ValueError, match="No baseline"):
        benchmark.benchmark("walk", config, cases, ["area"], output=tmp_path / "out", isolate=False,
                            baselines=[tmp_path / "none"])


def test_walk_uses_the_coarser_spacing_where_the_area_has_no_lidar(tmp_path):
    pytest.importorskip("least_effort_native")
    area, config, cases, saved, _ = walk_setup(tmp_path)
    _, (record,) = benchmark.benchmark("walk", config, cases, ["area"], output=tmp_path / "out", isolate=False,
                                       baselines=[saved], no_lidar_resolution_m=20)
    assert record["walks"]["off"]["effort_min"] > 0 and record["grid"]["resolution_m"] == 20 and record["grid"]["shape"][1] == 40  # 790 m


def test_a_failed_walk_case_is_recorded(tmp_path):
    outcome = benchmark._isolated({"settings": {"nonsense_key": 1}}, "broken", "walk")  # a real spawned process
    assert outcome["result"] is None and "nonsense_key" in outcome["error"]
    payload = {"settings": {}, "layer_settings": None, "least_effort": {}, "resolution_m": 10., "no_lidar_resolution_m": 25.,
               "networks": ["off"], "baseline": {"cost": 1.}}
    record = benchmark._walk_record({"name": "broken"}, payload, outcome, tmp_path)
    assert (record["status"], record["walks"], record["network"], record["files"]) == ("error", {}, None, {})
    assert "nonsense_key" in record["error"] and not list(tmp_path.iterdir())


def test_a_walk_that_does_not_replay_is_recorded(tmp_path, monkeypatch):
    pytest.importorskip("least_effort_native")
    from least_effort import validation
    area, config, cases, saved, _ = walk_setup(tmp_path)
    real = validation.replay_walk

    def broken(grid, network, states, params):  # the replay refuses the walk's last movement
        return real(grid, network, states[:-1] + [(0, 0)], params)

    monkeypatch.setattr(validation, "replay_walk", broken)
    root, (record,) = benchmark.benchmark("walk", config, cases, ["area"], output=tmp_path / "out", isolate=False,
                                          baselines=[saved], no_lidar_resolution_m=10)
    replay = record["walks"]["off"]["replay"]
    assert not replay["feasible"] and replay["rel_diff"] is None and replay["effort_min"] is None
    states = json.loads((root / record["files"]["walk"]).read_text())["walks"]["off"]["result"]["stats"]["states"]
    assert replay["failed_step"] == len(states) - 2  # the replaced last movement
    assert json.loads((root / "summary.json").read_text())[0]["walks"]["off"]["replay"] == replay


@pytest.mark.parametrize("grid_m, cap_m", [(205., 200.), (200., 400.)])  # at the cap (aligned beyond it); below it
def test_walk_finds_the_water_layers_an_auto_run_fetched(tmp_path, grid_m, cap_m):
    pytest.importorskip("least_effort_native")
    area, config, cases, saved, _ = walk_setup(tmp_path)  # layers cached for a 200 m margin
    path = saved / "area-result.json"
    result = json.loads(path.read_text())
    result["settings"]["buffer_m"] = "auto"
    result["auto"] = {"buffer_m": grid_m, "buffer_cap_m": cap_m}
    path.write_text(json.dumps(result))
    _, (record,) = benchmark.benchmark("walk", config, cases, ["area"], output=tmp_path / "out", isolate=False,
                                       baselines=[saved], no_lidar_resolution_m=10)
    assert record["grid"]["water_known"] and record["grid"]["barrier_cells"] > 0
    assert record["settings"]["settings"]["buffer_m"] == grid_m and record["settings"]["layer_settings"]["buffer_m"] == 200


def journey_setup(tmp_path, roads=()):
    """walk_setup's area as journeys: roads R1 (local, paved: from beside the origin round the lake's north end to
    55 m east of the destination) and R2 (resource, loose: west from R1's start) in every road tile round it, a
    saved drive_walk run of case "drive" (1 km along R1, then the walk), the config's buffer 200 m (the cached
    water layers' area; the lake is cached for a 400 m buffer too, so a grown grid knows its water) and a
    least-effort config whose buffer grows to 400 m at most."""
    from dataclasses import replace

    from fixtures import X0, Y0, dra, lonlat
    area, config, cases, saved, route = walk_setup(tmp_path)
    first = area.settings
    area.settings = replace(first, buffer_m=400.)
    area.write_layers(lakes=[area.lake], rivers=[], streams=[])
    area.settings = first
    area.write_road_tiles([(dra(1), [(X0 + 100, Y0 - 230), (X0 + 380, Y0 - 230), (X0 + 380, Y0 - 120),
                                     (X0 + 700, Y0 - 120), (X0 + 700, Y0 - 255)]),
                           (dra(2, "resource", "loose"), [(X0 + 100, Y0 - 230), (X0 - 3000, Y0 - 230)])] + list(roads),
                          (X0 - 12_000, Y0 - 12_000, X0 + 12_000, Y0 + 12_000))
    ini = configparser.ConfigParser()
    ini.read(config)
    ini["planner"]["buffer_m"] = "200"
    with config.open("w") as out:
        ini.write(out)
    effort = configparser.ConfigParser()
    effort.read(ROOT / "least_effort.ini")
    effort["area"]["max_buffer_m"] = "400"
    effort_ini = tmp_path / "least_effort.ini"
    with effort_ini.open("w") as out:
        effort.write(out)
    walk = [list(lonlat(x, y)) for x, y in ((X0 + 700, Y0 - 255), (X0 + 645, Y0 - 255))]
    drive = {"mode": "drive", "coordinates": [list(lonlat(X0 + 100, Y0 - 230)), walk[0]],
             "edges": [{"id": "1", "surface": "paved", "road_class": "local", "distance_m": 1000.}]}
    (saved / "drive-result.json").write_text(json.dumps(
        {"status": "valid", "settings": area.settings.to_dict(),
         "routes": [{"cost": 50., "status": "valid", "mode": "drive_walk", "coordinates": walk,
                     "legs": [drive, {"mode": "walk", "coordinates": walk}]}]}))
    return area, config, cases, saved, effort_ini


def test_journey_benchmark_replays_every_journey_and_rescores_the_baseline(tmp_path, capsys, monkeypatch):
    pytest.importorskip("least_effort_native")
    from least_effort import geodata, validation
    from least_effort.contract import DriveParams, EffortParams
    from least_effort.settings import Settings as EffortSettings
    area, config, cases, saved, effort_ini = journey_setup(tmp_path)
    root, records = benchmark.benchmark("journey", config, cases, ["area", "drive"], seconds=30, output=tmp_path / "out",
                                        isolate=False, effort_config=effort_ini, baselines=[saved],
                                        no_lidar_resolution_m=10, fetch=False)
    walk_case, drive_case = records
    for record in records:
        assert record["error"] is None and record["status"] == "done", record["error"]
        assert record["checks"] == {"replays_feasible": True, "water_feasible": True, "max_replay_rel_diff": record["checks"]["max_replay_rel_diff"],
                                    "walk_only_ge_primary": True, "conservative_ge_primary": True, "warm_equal": True}
        assert record["checks"]["max_replay_rel_diff"] < 1e-9
        assert set(record["journeys"]) == {"primary", "walk_only", "conservative"}
        assert [g["buffer_m"] for g in record["growth"]] == [200., 400.]  # walk_only's grid_edge, up to the cap
        assert record["latency"]["warm_rounds"] == 2 and record["latency"]["driving_s"] >= 0
        assert record["vehicle"]["sources"]["osm"]["status"] == "unavailable"  # no index: two-way, assumed
        assert record["settings"]["fetch"] is False and record["peak_rss_mb"] > 0
        primary = record["journeys"]["primary"]
        assert primary["parking"]["parking"] == "confirmed" and primary["totals"]["driving_km"] > 0
        assert primary["coverage_check"]["seeds"] > 1 and primary["coverage_check"]["outside_stops"] is not None
        # B3: the ranked stops lead with the parking used; the shorter-drive alternative replays at its true effort
        options = primary["parking_options"]
        assert options["status"] in ("complete", "partial") and options["options"][0]["vertex"] == primary["parking"]["vertex"]
        assert options["options"][0]["effort_min"] == pytest.approx(primary["effort_min"], rel=1e-9)
        shorter = record["shorter_drive"]
        assert shorter["weight"] == .25 and shorter["status"] in ("optimal", "incomplete_coverage")
        assert shorter["effort_min"] is not None and shorter["minutes_saved"] >= -1e-9  # both cases drive
        assert shorter["replay"]["feasible"] and shorter["replay"]["rel_diff"] < 1e-9
        assert shorter["effort_min"] >= primary["effort_min"] - 1e-9
    assert walk_case["baseline_rescore"]["drive"] is None  # a walk: re-scored as a line, no parking
    effort = EffortSettings.from_ini(effort_ini)
    params, dparams = EffortParams.from_settings(effort), DriveParams.from_drive(effort.drive)
    rescored = drive_case["baseline_rescore"]
    assert rescored["drive"] == {"km": 1., "minutes": pytest.approx(1.2), "effort_min": pytest.approx(.12),
                                 "unrated_m": 0.}
    saved_run = json.loads((root / drive_case["files"]["result"]).read_text())
    grid, _ = geodata.prepare_grid(replace(area.settings, buffer_m=400.), 10)
    line = validation.replay_line(grid, geodata.to_grid_xy(grid, saved_run["payload"]["baseline"]["route"]["legs"][1]
                                                           ["coordinates"]), params)
    assert rescored["walk"]["effort_min"] == pytest.approx(line.effort_min, rel=1e-12)
    assert rescored["effort_min"] == pytest.approx(.12 + dparams.parking_min + line.effort_min)
    features = json.loads((root / drive_case["files"]["geojson"]).read_text())["features"]
    assert {f["properties"]["engine"] for f in features} == {"least_effort", "existing"}
    assert {f["properties"].get("journey") for f in features if f["properties"]["engine"] == "least_effort"} == {
        "primary", "walk_only", "conservative"} | ({"shorter_drive"} if drive_case["shorter_drive"]["effort_min"] else set())
    assert json.loads((root / "summary.json").read_text()) == json.loads(json.dumps(records))
    assert json.loads((root / "run.json").read_text())["engine"] == "journey"
    run = benchmark.benchmark  # the CLI, in-process
    monkeypatch.setattr(benchmark, "benchmark", lambda *args, **kw: run(*args, **kw | {"isolate": False}))
    capsys.readouterr()
    assert cli.main(["--config", str(effort_ini), "benchmark", "--engine", "journey", "--existing-config", str(config),
                     "--cases-file", str(cases), "--cases", "area", "--baseline", str(saved), "--offline",
                     "--no-lidar-resolution", "10", "--output", str(tmp_path / "cli")]) == 0
    printed = json.loads(capsys.readouterr().out.strip().splitlines()[-2])  # the case's line, then the output root
    assert printed["checks"]["replays_feasible"] and printed["rounds"] == 2
    assert set(printed["journeys"]) == {"primary", "walk_only", "conservative"}


def test_strategy_options_and_limits():
    from least_effort import strategies
    assert strategies.options("reverse_dijkstra,forward_astar", "flat,elevation", None) == {
        "variants": [("reverse_dijkstra", "none"), ("forward_astar", "flat"), ("forward_astar", "elevation")],
        "repeat": 5}
    for args in [("unknown", None, 1), ("reverse_astar", "bad", 1), ("forward_astar", None, 0)]:
        with pytest.raises(ValueError):
            strategies.options(*args)
    assert not strategies.matches({"primary": {"search_status": "limit"}}, {"primary": {}})
    assert strategies.checkpoints([(1., 4.), (5.01, 3.)]) == {"1": 4., "5": 4., "10": 3., "30": 3.}


def test_tied_unknown_paths_and_sampled_timing():
    pytest.importorskip("least_effort_native")
    import fixtures as f
    from least_effort import engine, settings, strategies
    from least_effort.contract import Network, EffortParams

    mask = np.zeros((10, 10), np.uint8)
    mask[2, 2] = f.UNKNOWN
    grid = f.grid(np.zeros_like(mask), mask)
    context = dict(grid=grid, network=Network.empty(), vehicle=None, origin=(15., -15.), destination=(35., -25.))
    effort = settings.Settings()
    records = []
    for strategy in ("reverse_dijkstra", "forward_astar"):
        result = engine.journey(grid, EffortParams.from_settings(effort), context["network"], None,
                                context["origin"], context["destination"], settings.Search(strategy=strategy),
                                effort.drive, fixed_area=True)
        records.append(strategies.outcomes(result, context, effort))
        native = result.stats["native"]
        native["heuristic_s"] = native["total_s"] + 1
        metrics = strategies.metrics(result, 2., 1., 1.)
        assert metrics["search_s"] == native["search_s"] > 0
        assert metrics["heuristic_estimate_exceeds_search"]
    a, b = records
    assert a["primary"]["status"] == "incomplete_coverage" and b["primary"]["status"] == "optimal"
    assert strategies.matches(a, b) and strategies.matches(b, a)
    a["primary"]["coverage"]["elevation_gap"] = True
    assert not strategies.matches(a, b)
    a["primary"]["coverage"].update(elevation_gap=False, unknown_cells_on_path=2)
    assert not strategies.matches(a, b)


def test_strategy_trials_and_repeated_queries(tmp_path):
    pytest.importorskip("least_effort_native")
    area, config, cases, saved, ini = journey_setup(tmp_path)
    data = json.loads(cases.read_text())
    case = next(c for c in data["cases"] if c["name"] == "area")
    case["repeat_origins"] = [[area.settings.start_lat, area.settings.start_lon + i * .0001] for i in range(1, 6)]
    cases.write_text(json.dumps(data))
    root, records = benchmark.benchmark("journey", config, cases, ["area", "drive"], output=tmp_path / "out",
                                        isolate=False, baselines=[saved], no_lidar_resolution_m=10,
                                        effort_config=ini, fetch=False, repeat=1,
                                        strategies="reverse_dijkstra,forward_astar,reverse_astar")
    for i, record in enumerate(records):
        assert record["status"] == "done", record["errors"]
        runs = json.loads((root / record["file"]).read_text())["runs"]
        assert list(runs)[1] == ("reverse_dijkstra-none", "forward_astar-elevation")[i]
        assert not any(runs["cold"]["first"]["rounds"][0]["growth"]["cache_hit"].values())
        for key, run in list(runs.items())[1:]:
            if not i:
                assert len(run["repeated"]["queries"]) == 6
                assert run["repeated"]["changed_preference"]["fresh_equal"]
            warm, = run["warm"]
            assert warm["accepted_round"] == 1
            total = warm["total"]
            assert (total["first_s"] <= total["primary_proof_s"] <= total["primary_coverage_s"]
                    <= total["comparisons_done_s"] <= total["primary_accepted_s"] == total["time_s"])
            assert record["warm_median_s"][key] == sum(r["growth"]["journey_s"] for r in warm["rounds"])
            for row in warm["rounds"]:
                assert all(row["growth"]["cache_hit"].values())
                assert all(j["replay"]["matches"] for j in row["journeys"].values())
                m = row["metrics"]
                assert (0 <= m["first_s"] <= m["primary_proof_s"] <= m["primary_coverage_s"]
                        <= m["comparisons_done_s"] == m["time_s"])
                assert m["search_s"] > 0
                assert m["peak_bytes"] > 0 and m["peak_rss_mb"] > 0
                assert m["cells_expanded"] + m["vertices_expanded"] > 0


def test_journey_cli_writes_the_journey_and_its_comparisons(tmp_path, capsys):
    pytest.importorskip("least_effort_native")
    area, config, _, _, effort_ini = journey_setup(tmp_path)
    s = area.settings
    out = tmp_path / "trip"
    assert cli.main(["--config", str(effort_ini), "journey", "--from", f"{s.start_lat},{s.start_lon}", "--to",
                     f"{s.end_lat},{s.end_lon}", "--existing-config", str(config), "--offline", "--resolution", "10",
                     "--no-lidar-resolution", "10", "--policy", "walk_only", "--output", str(out)]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["journey"] == "walk_only" and printed["stop"] is None and printed["legs"][0]["kind"] == "walk"
    assert set(printed["others"]) == {"primary", "conservative"}
    assert printed["others"]["primary"]["effort_min"] < printed["effort_min"]
    assert [g["buffer_m"] for g in printed["growth"]] == [200., 400.]
    saved = json.loads((out / "result.json").read_text())
    assert set(saved["comparisons"]) == {"walk_only", "conservative"} and saved["vehicle"]["edges"] > 0
    assert saved["existing_settings"]["start_lat"] == s.start_lat
    assert (out / "journey.geojson").exists() and "<trk>" in (out / "journey.gpx").read_text()
    with pytest.raises(SystemExit):  # not LAT,LON
        cli.main(["journey", "--from", "49.6", "--to", "1,2"])


def test_the_journey_benchmark_starts_the_car_on_the_cases_road(tmp_path, monkeypatch):
    pytest.importorskip("least_effort_native")
    from fixtures import X0, Y0, dra
    # R3, a dead end 35 m south of the origin: farther than R1 (25 m north), but the case's road.
    area, config, cases, saved, effort_ini = journey_setup(tmp_path, [(dra(3), [(X0 + 100, Y0 - 290),
                                                                               (X0 + 300, Y0 - 290)])])
    listed = json.loads(cases.read_text())
    listed["cases"].append(listed["cases"][0] | {"name": "on-r3", "settings": {"road_origin_id": "3"}})
    cases.write_text(json.dumps(listed))
    _, (nearest, on_r3) = benchmark.benchmark("journey", config, cases, ["area", "on-r3"], output=tmp_path / "out",
                                              isolate=False, effort_config=effort_ini, no_lidar_resolution_m=10,
                                              fetch=False)
    assert nearest["endpoints"]["origin_road"] == "dra:1"
    assert on_r3["endpoints"]["origin_road"] == "dra:3"
    assert on_r3["endpoints"]["origin_offset_m"] == pytest.approx(35, abs=1)
    assert on_r3["checks"]["replays_feasible"] and on_r3["checks"]["max_replay_rel_diff"] < 1e-9
    assert on_r3["journeys"]["primary"]["effort_min"] > nearest["journeys"]["primary"]["effort_min"]


def test_terrain_trials_replay_on_common_grid(tmp_path):
    pytest.importorskip("least_effort_native")
    area, config, cases, saved, ini = journey_setup(tmp_path)
    root, (record,) = benchmark.benchmark("terrain", config, cases, ["area"], output=tmp_path / "terrain",
                                         isolate=False, baselines=[saved], no_lidar_resolution_m=10,
                                         effort_config=ini, repeat=1, terrain="uniform8,uniform16")
    assert record["status"] == "done", record["errors"]
    assert set(record["common_replay"]["terrain_legs"]) == {"uniform8", "uniform16"}
    for variant, file in record["files"].items():
        assert (root / file).with_name("routes.geojson").is_file()
        data = json.loads((root / file).read_text())
        assert data["inputs"]["directions"] == (8 if variant == "uniform8" else 16)
        assert not data["inputs"]["fetch"]
        assert data["runs"]["cold"]["first"]["rounds"][0]["journeys"]["primary"]["replay"]["matches"]


def test_terrain_matrix_requires_one_complete_run(tmp_path):
    pytest.importorskip("least_effort_native")
    from benchmarks.least_effort.terrain_matrix import VARIANTS, rows

    _, config, cases, saved, ini = journey_setup(tmp_path)
    root, (record,) = benchmark.benchmark(
        "terrain", config, cases, ["area"], seconds=600, output=tmp_path / "area",
        isolate=False, baselines=[saved], no_lidar_resolution_m=10,
        effort_config=ini, repeat=1, terrain=",".join(VARIANTS))
    selected = [record["case"]]
    results = list(rows([tmp_path], selected))
    assert [row["variant"] for row in results] == list(VARIANTS)
    assert all(row["common_m"] == 2 and not row["error"] for row in results)
    with pytest.raises(ValueError, match="one completed"):
        list(rows([tmp_path, tmp_path], selected))
    record["errors"].append("uniform8: failed replay")
    (root / "summary.json").write_text(json.dumps([record]))
    failed = next(rows([tmp_path], selected))
    assert failed["status"] == "error" and failed["failed_pieces"] is None


def test_the_journey_gate_judges_order_on_proven_journeys_and_replays_a_limits_best(tmp_path):
    # B1: at a limit a journey keeps its best candidate; that upper bound is replayed and reported, but the
    # ordering checks compare proven journeys only.
    pytest.importorskip("least_effort_native")
    area, config, cases, saved, effort_ini = journey_setup(tmp_path)
    effort = configparser.ConfigParser()
    effort.read(effort_ini)
    effort["search"]["max_expansions"] = "3000"  # primary proves; walk_only stops with a candidate
    with effort_ini.open("w") as out:
        effort.write(out)
    _, records = benchmark.benchmark("journey", config, cases, ["drive"], seconds=30, output=tmp_path / "out",
                                     isolate=False, effort_config=effort_ini, baselines=[saved],
                                     no_lidar_resolution_m=10, fetch=False)
    record = records[0]
    walk, primary = record["journeys"]["walk_only"], record["journeys"]["primary"]
    assert walk["search_status"] == "limit" and walk["effort_min"] is None
    assert walk["candidate_effort_min"] >= walk["lower_bound_min"] > 0 and walk["replay"]["feasible"]
    assert walk["replay"]["rel_diff"] < 1e-9
    assert primary["search_status"] == "optimal" and primary["candidate_effort_min"] is None
    assert record["checks"]["walk_only_ge_primary"] is None and record["checks"]["warm_equal"]
