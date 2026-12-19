"""The least-effort job of the map app (least_effort.service and its job in aco_router.web, completion plan C1)."""
import json
import math
import time
from dataclasses import replace

import pytest
from fixtures import X0, Y0, dra, local_area, lonlat

from least_effort import service
from least_effort.settings import Settings


def _area(tmp_path):
    """local_area with the lake cached and a road beside the origin round the lake to near the destination."""
    area = local_area(tmp_path)
    area.write_layers(lakes=[area.lake], rivers=[], streams=[])
    roads = [(dra(1), [(X0 + 100, Y0 - 230), (X0 + 380, Y0 - 230), (X0 + 380, Y0 - 120), (X0 + 700, Y0 - 120),
                       (X0 + 700, Y0 - 255)])]
    area.write_road_tiles(roads, (X0 - 3000, Y0 - 3000, X0 + 3500, Y0 + 3000))
    return area


# No growth (the buffer is the most it may have) and a small road area: one round.
ONE_ROUND = {"area": {"max_buffer_m": 200}, "drive": {"road_margin_m": 1000, "max_road_margin_m": 1000}}


def _payload(area, **options):
    return {"settings": area.settings.to_dict(), "least_effort": ONE_ROUND, "options": {"fetch": False} | options}


def test_describe_reports_the_engine_its_defaults_and_that_it_is_uncalibrated(monkeypatch):
    out = service.describe()
    assert out["defaults"] == Settings.from_ini("least_effort.ini").to_dict() and out["calibrated"] is False
    assert out["profiles"] == ["average", "easy", "fit"] and "four_by_four" in out["vehicles"]
    monkeypatch.setattr(service.importlib.util, "find_spec", lambda name: None)
    hidden = service.describe()
    assert hidden["available"] is False and "not installed" in hidden["reason"]


def test_a_least_effort_ini_that_does_not_parse_hides_the_mode_with_the_reason(tmp_path):
    for name, text in (("nohead.ini", "time_limit_s = 60\n[search]\n"),
                       ("duplicate.ini", "[search]\ntime_limit_s = 60\ntime_limit_s = 90\n")):
        (tmp_path / name).write_text(text)
        out = service.describe(str(tmp_path / name))
        assert out["available"] is False and out["defaults"] is None and out["reason"].startswith("least_effort.ini:")


def test_a_payload_overrides_the_defaults_by_section_and_unknown_options_are_refused(tmp_path):
    area = local_area(tmp_path)
    existing, effort, options = service.settings_of(_payload(area, resolution_m=20))
    assert effort.area.max_buffer_m == 200 and effort.drive.road_margin_m == 1000
    assert effort.effort.reference_pace_m_per_min == Settings().effort.reference_pace_m_per_min
    assert options == {"resolution_m": 20., "no_lidar_resolution_m": 25., "fetch": False, "origin_road_id": None,
                       "accessibility": True}
    assert existing.start_lat == area.settings.start_lat
    for bad in ({"options": {"speed": 1}}, {"least_effort": {"effort": {"pace": 1}}}, {"least_effort": {"effort": 1}},
                {"options": {"resolution_m": 0}}):
        with pytest.raises(ValueError):
            service.settings_of(_payload(area) | bad)


def test_finite_makes_the_job_files_json_safe():
    import numpy as np
    assert service.finite({"a": [math.nan, 1., math.inf], "b": np.float64(2.), "c": (np.int64(3),)}) == {
        "a": [None, 1., None], "b": 2., "c": [3]}


def test_a_job_streams_live_routes_and_writes_its_journey_with_the_accessibility_overlay(tmp_path, monkeypatch):
    pytest.importorskip("least_effort_native")
    monkeypatch.setattr(service, "LIVE_INTERVAL_S", 0.)
    area = _area(tmp_path)
    job = tmp_path / "job"
    job.mkdir()
    updates = []
    result = service.run(job, _payload(area), progress=updates.append)
    json.dumps(result, allow_nan=False)
    assert result["kind"] == "least_effort" and result["status"] in ("optimal", "incomplete_coverage")
    assert result["calibrated"] is False and result["kept_reused"] is False and len(result["growth"]) == 1
    live = [u["live"] for u in updates if "live" in u]
    assert live and all(u["kind"] == "least_effort" and u["round"] == 0 for u in live)
    lines = [f for u in live for j in u["journeys"].values() for f in j["features"]]
    assert lines and all(f["geometry"]["type"] == "LineString" for f in lines)
    lon, lat = lines[0]["geometry"]["coordinates"][0]
    assert -118 < lon < -116 and 49 < lat < 51  # WGS84 near the fixture's UTM 11N origin
    image = result["accessibility_image"]
    assert image["url"].startswith("data:image/png;base64,") and len(image["bounds"]) == 4
    west, south, east, north = image["bounds"]
    assert west < lon < east and south < lat < north
    assert result["accessibility"]["counts"]["settled"] > 0
    saved = json.loads((job / "journey.geojson").read_text())
    assert [f["properties"]["kind"] for f in saved["features"]] == [f["properties"]["kind"] for f in result["geojson"]["features"]]
    assert (job / "journey.gpx").read_text().startswith("<?xml")


def test_a_kept_search_serves_the_next_job_that_moves_only_the_origin(tmp_path):
    pytest.importorskip("least_effort_native")
    from aco_router.geodata import search_bounds
    area = _area(tmp_path)
    area.settings = replace(area.settings, bounds=list(search_bounds(area.settings)[2]))  # a fixed area
    memo = {}
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir(), (tmp_path / "c").mkdir()
    first = service.run(tmp_path / "a", _payload(area), memo=memo)
    slon, slat = lonlat(X0 + 255, Y0 - 300)
    moved = replace(area.settings, start_lat=slat, start_lon=slon)
    area.settings = moved
    again = service.run(tmp_path / "b", _payload(area), memo=memo)
    fresh = service.run(tmp_path / "c", _payload(area))
    assert first["kept_reused"] is False and again["kept_reused"] is True and fresh["kept_reused"] is False
    assert again["effort_min"] == pytest.approx(fresh["effort_min"], rel=1e-12)
    assert again["stats"]["expanded"] <= fresh["stats"]["expanded"]
    assert [leg["coordinates"] for leg in again["legs"]] == [leg["coordinates"] for leg in fresh["legs"]]


def _wait(client, job, seconds=180):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        status = client.get(f"/api/jobs/{job}").json()
        if status["state"] != "running":
            return status
        time.sleep(.2)
    raise AssertionError(f"job {job} still running")


def test_the_app_runs_least_effort_jobs_in_one_persistent_worker(tmp_path):
    pytest.importorskip("least_effort_native")
    from fastapi.testclient import TestClient

    from aco_router.settings import Settings as ExistingSettings
    from aco_router.web import create_app
    area = _area(tmp_path)
    app = create_app(ExistingSettings(work_dir=str(tmp_path / "app")))
    with TestClient(app) as client:
        described = client.get("/api/settings").json()["least_effort"]
        assert described["available"] is True and described["calibrated"] is False
        assert client.post("/api/jobs", json={"kind": "least_effort", **_payload(area, speed=1)}).status_code == 422
        job = client.post("/api/jobs", json={"kind": "least_effort", **_payload(area)}).json()["id"]
        status = _wait(client, job)
        assert status["state"] == "finished" and status["result"]["kind"] == "least_effort", status
        assert status["outcome"] == status["result"]["status"]
        for format, kind in (("geojson", "application/geo+json"), ("gpx", "application/gpx+xml"),
                             ("json", "application/json")):
            exported = client.get(f"/api/jobs/{job}/export/{format}")
            assert exported.status_code == 200 and exported.headers["content-type"].startswith(kind)
        assert client.get(f"/api/jobs/{job}/export/shapefile").status_code == 404
        # the same worker runs the next job (the trail search's jobs still get their own process)
        second = client.post("/api/jobs", json={"kind": "least_effort", **_payload(area)}).json()["id"]
        assert _wait(client, second)["result"]["kept_reused"] is True
        # a finished job's directory removed while the worker lives does not keep the app busy
        (tmp_path / "app" / "jobs" / job / "status.json").unlink()
        third = client.post("/api/jobs", json={"kind": "least_effort", **_payload(area)})
        assert third.status_code == 202 and _wait(client, third.json()["id"])["state"] == "finished"


def test_a_least_effort_job_cancelled_before_its_first_search_finishes_cancelled(tmp_path):
    pytest.importorskip("least_effort_native")
    from aco_router.web import run_job
    area = _area(tmp_path)
    job = tmp_path / "job"
    job.mkdir()
    (job / "cancel").touch()
    run_job(job, _payload(area), "least_effort", memo={})
    assert json.loads((job / "status.json").read_text())["outcome"] == "cancelled"
    assert not (job / "result.json").exists()


def test_without_the_engine_the_mode_is_hidden_and_its_jobs_refused(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from aco_router.settings import Settings as ExistingSettings
    from aco_router.web import create_app
    monkeypatch.setattr(service, "available", lambda: (False, "the least-effort engine is not installed"))
    area = local_area(tmp_path)
    with TestClient(create_app(ExistingSettings(work_dir=str(tmp_path / "app")))) as client:
        assert client.get("/api/settings").json()["least_effort"]["available"] is False
        refused = client.post("/api/jobs", json={"kind": "least_effort", **_payload(area)})
        assert refused.status_code == 409 and "not installed" in refused.json()["detail"]
