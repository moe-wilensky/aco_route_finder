"""Compare (least_effort.compare, completion plan C3): journeys, a trail route and GPX tracks scored by one
evaluator on the journey's grid."""
import json
import time

import pytest
from test_service import _area, _payload

from least_effort import compare, geodata, service, validation
from least_effort.contract import EffortParams, TerrainGrid
from least_effort.settings import Settings


def _gpx(tracks, times=None):
    """A GPX document of (name, [[lon, lat], ...]) tracks; times: seconds per point of the first track."""
    out = ['<?xml version="1.0"?><gpx version="1.1" xmlns="http://www.topografix.com/GPX/1/1">']
    for k, (name, points) in enumerate(tracks):
        out.append(f"<trk><name>{name}</name><trkseg>")
        for i, (lon, lat) in enumerate(points):
            stamp = (f"<time>2026-07-01T10:{int(times[i]) // 60:02d}:{int(times[i]) % 60:02d}Z</time>"
                     if times and k == 0 else "")
            out.append(f'<trkpt lat="{lat}" lon="{lon}">{stamp}</trkpt>')
        out.append("</trkseg></trk>")
    return "".join(out + ["</gpx>"])


@pytest.fixture
def journey(tmp_path):
    pytest.importorskip("least_effort_native")
    area = _area(tmp_path)
    job = tmp_path / "job"
    job.mkdir()
    return area, service.run(job, _payload(area))


def _grid(area, result):
    return TerrainGrid.load(geodata.Path(area.settings.work_dir) / "least-effort" / "terrain" /
                            result["grid"]["cache_key"] / "grid.npz")


def test_every_line_is_scored_by_the_same_evaluator(journey, tmp_path):
    area, result = journey
    grid = _grid(area, result)
    params = EffortParams.from_settings(Settings.from_dict(result["least_effort"]))
    walks = [f["geometry"]["coordinates"] for f in result["geojson"]["features"]
             if f["properties"].get("journey") == "primary" and f["properties"]["kind"] == "walk"]
    drives = [f["properties"] for f in result["geojson"]["features"]
              if f["properties"].get("journey") == "primary" and f["properties"]["kind"] == "drive"]
    # a trail route along the primary's first walk, and the same line as a GPX track
    line = walks[0]
    trail = {"routes": [{"coordinates": line, "cost": 1234.5, "status": "valid", "validated": True}]}
    out = compare.compare(result, "unused", trail=trail, gpx=_gpx([("recorded", line)]))
    by = {one["name"]: one for one in out["lines"]}
    assert {"primary", "walk_only", "conservative", "trail_alignment", "recorded"} <= set(by)
    direct = validation.replay_line(grid, geodata.to_grid_xy(grid, line), params)
    for name in ("trail_alignment", "recorded"):
        assert by[name]["walk"]["effort_min"] == pytest.approx(direct.effort_min, rel=1e-12)
        assert by[name]["effort_min"] == pytest.approx(direct.effort_min, rel=1e-12)
        assert by[name]["walk"]["length_m"] == pytest.approx(direct.length_m, rel=1e-12)
    # the trail engine's own cost stays in its unit, apart from the minutes
    assert by["trail_alignment"]["trail_cost_m"] == 1234.5 and "trail_cost_m" not in by["recorded"]
    # a journey: its walk legs replayed as lines, added up, plus its drive and parking as the engine rated them
    primary = by["primary"]
    replayed = [validation.replay_line(grid, geodata.to_grid_xy(grid, w), params) for w in walks]
    assert primary["walk"]["effort_min"] == pytest.approx(sum(r.effort_min for r in replayed), rel=1e-12)
    assert primary["engine_effort_min"] == result["effort_min"]
    if drives:
        assert primary["drive"]["minutes"] == pytest.approx(sum(d["time_min"] for d in drives))
        assert primary["parking_min"] == result["parking"]["penalty_min"]
    assert primary["effort_min"] == pytest.approx(primary["walk"]["effort_min"] + (primary["drive"] or {}).get("effort_min", 0.)
                                                  + primary["parking_min"])
    # a journey that walks terrain only scores as the engine costs it (lines through cell centres on this plane); the
    # evaluator rates every line as terrain, so a walk on a mapped road may differ (surface, closed cells beside it)
    terrain_only = {f["properties"].get("journey") for f in result["geojson"]["features"]} - {
        f["properties"].get("journey") for f in result["geojson"]["features"] if f["properties"].get("on") == "network"}
    assert "primary" in terrain_only
    for name in terrain_only:
        assert by[name]["effort_min"] == pytest.approx(by[name]["engine_effort_min"], rel=1e-9)
    assert by["walk_only"]["drive"] is None and by["walk_only"]["parking_min"] == 0
    json.dumps(service.finite(out), allow_nan=False)


def test_a_trail_route_that_drives_is_scored_with_its_drive_and_parking(journey):
    from least_effort import vehicle as vehicles
    from least_effort.contract import DriveParams
    area, result = journey
    effort = Settings.from_dict(result["least_effort"])
    dparams = DriveParams.from_drive(effort.drive)
    line = next(f["geometry"]["coordinates"] for f in result["geojson"]["features"] if f["properties"]["kind"] == "walk")
    drive = {"mode": "drive", "coordinates": [line[0], line[0]],
             "edges": [{"road_class": "local", "surface": "paved", "distance_m": 1000.}]}
    kind = vehicles.classify_dra_vehicle("road", "local", "paved")
    minutes = 1000. * .06 / dparams.speed_kmh[kind.road_class, kind.surface]
    drive_walk = {"routes": [{"coordinates": line, "cost": 99., "status": "valid",
                              "legs": [drive, {"mode": "walk", "coordinates": line}]}]}
    scored = next(one for one in compare.compare(result, "unused", trail=drive_walk)["lines"] if one["source"] == "trail")
    assert scored["drive"]["minutes"] == pytest.approx(minutes) and scored["parking_min"] == effort.drive.parking_min
    assert scored["effort_min"] == pytest.approx(scored["walk"]["effort_min"] + minutes * dparams.effort[kind.surface]
                                                 + effort.drive.parking_min)
    # a route that only drives: its stop is a single point, nothing walked
    drive_only = {"routes": [{"coordinates": [line[0]], "cost": 50., "status": "valid", "legs": [drive]}]}
    only = next(one for one in compare.compare(result, "unused", trail=drive_only)["lines"] if one["source"] == "trail")
    assert only["walk"] is None and only["drive"]["minutes"] == pytest.approx(minutes)
    with pytest.raises(ValueError, match="no line"):
        compare.compare(result, "unused", trail={"routes": [{"coordinates": [line[0]], "cost": 1., "status": "valid"}]})


def test_gpx_tracks_report_their_fastest_stretch_and_odd_files_are_refused():
    points = [[-117.5, 49.7], [-117.5, 49.701], [-117.5, 49.702]]  # ~111 m apart
    (name, read, fastest), = compare.gpx_tracks(_gpx([("walk", points)], times=[0, 60, 90]))
    assert name == "walk" and read == points
    assert fastest == pytest.approx(111.2 / 30 * 3.6, rel=1e-2)  # the second stretch: ~13 km/h
    (_, _, untimed), = compare.gpx_tracks(_gpx([("walk", points)]))
    assert untimed is None
    mixed = _gpx([("walk", points)], times=[0, 60, 90]).replace(":30Z</time>", ":30</time>")  # the last without a zone
    (_, _, first_only), = compare.gpx_tracks(mixed)
    assert first_only == pytest.approx(111.2 / 60 * 3.6, rel=1e-2)
    for bad in ("not xml", _gpx([("one point", points[:1])]),
                '<?xml version="1.0"?><!DOCTYPE gpx [<!ENTITY a "b">]><gpx></gpx>',
                _gpx([("far", [[200, 0], [0, 0]])])):
        with pytest.raises(ValueError):
            compare.gpx_tracks(bad)


def test_a_gpx_faster_than_walking_is_flagged(journey):
    area, result = journey
    line = next(f["geometry"]["coordinates"] for f in result["geojson"]["features"] if f["properties"]["kind"] == "walk")
    out = compare.compare(result, "unused", gpx=_gpx([("cycled", line)], times=[i for i in range(len(line))]))
    gpx = next(one for one in out["lines"] if one["source"] == "gpx")
    assert gpx["faster_than_walking"] is (gpx["max_kmh"] > compare.WALK_KMH)


def test_the_app_compares_a_journey_with_a_trail_route_and_a_gpx(tmp_path):
    pytest.importorskip("least_effort_native")
    from fastapi.testclient import TestClient

    from aco_router.settings import Settings as ExistingSettings
    from aco_router.web import create_app
    area = _area(tmp_path)
    with TestClient(create_app(ExistingSettings(work_dir=str(tmp_path / "app")))) as client:
        job = client.post("/api/jobs", json={"kind": "least_effort", **_payload(area)}).json()["id"]
        for _ in range(900):
            status = client.get(f"/api/jobs/{job}").json()
            if status["state"] != "running":
                break
            time.sleep(.2)
        line = next(f["geometry"]["coordinates"] for f in status["result"]["geojson"]["features"]
                    if f["properties"]["kind"] == "walk")
        out = client.post("/api/least_effort/compare", json={"job": job, "gpx": _gpx([("recorded", line)])})
        assert out.status_code == 200, out.text
        assert [one["source"] for one in out.json()["lines"]][-1] == "gpx"
        assert client.post("/api/least_effort/compare", json={"job": job, "gpx": "not xml"}).status_code == 422
        assert client.post("/api/least_effort/compare", json={"job": "not-a-job"}).status_code == 404
        # a trail-alignment job id that is not one, and a job that is not a journey
        trail = tmp_path / "app" / "jobs" / "00000000-0000-0000-0000-000000000000"
        trail.mkdir()
        (trail / "result.json").write_text(json.dumps({"routes": []}))
        assert client.post("/api/least_effort/compare", json={"job": job, "trail_job": trail.name}).status_code == 409
        assert client.post("/api/least_effort/compare", json={"job": trail.name}).status_code == 409
