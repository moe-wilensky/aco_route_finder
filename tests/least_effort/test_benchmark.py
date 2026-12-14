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


# --- engine walk: the native walk on a saved run's area, re-scored ---

def walk_setup(tmp_path):
    """The synthetic area as a case, its config, and a saved existing run of it with a route round the lake."""
    from fixtures import X0, Y0, local_area, lonlat
    area = local_area(tmp_path)
    area.write_layers(lakes=[area.lake], rivers=[])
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
    assert info["complete"] and info["cache_hit"] and info["water_crossings"] == 1  # warm: from the cache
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
    assert (on["legs"], on["network_legs"], on["transfers"], on["water_crossings"], on["sources"]) == (3, 1, 2, 1, 1)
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
