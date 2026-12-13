"""Offline OSM routing and terrain connector integration."""
from dataclasses import replace
import json
from time import monotonic
from xml.etree import ElementTree

import numpy as np
import pytest

from aco_router import geodata, hybrid, osm, planner
from aco_router.terrain import Terrain
from test_planner import local_settings
from test_roads import line


def trail(points, meta, *, way=17, nodes=(11, 12), **tags):
    return dict(type="way", id=way, nodes=list(nodes), tags={"highway":"path", **tags},
                geometry=[dict(lon=lon, lat=lat) for lon, lat in geodata.to_wgs84(points, meta)])


def trail_layer(*elements):
    return osm.decode(dict(elements=list(elements))) | {"status":"available"}


@pytest.mark.parametrize("drive,alternatives", [(False,False), (False,True), (True,False)])
def test_hybrid_road_and_trail(local_settings, monkeypatch, drive, alternatives):
    settings = replace(local_settings, use_roads=drive, prefer_road_walking=True, walk_mapped_trails=True, alternatives=alternatives,
                       road_transfer_cost_m=0, workers=1, road_time_limit_s=30)
    _, meta, _, _ = geodata.prepare_dem(settings)
    a, b = geodata.from_wgs84([(settings.start_lon, settings.start_lat),
                             (settings.end_lon, settings.end_lat)], meta)
    road_end, trail_start = a+.4*(b-a), a+.75*(b-a)
    atlas = line(geodata.to_wgs84([a, road_end], meta), surface="paved")
    layer = trail_layer(trail([trail_start, b], meta))
    monkeypatch.setattr(osm, "load", lambda *args, **kwargs: layer)
    monkeypatch.setattr(geodata, "load_layers", lambda *args, **kwargs:
                        {"roads":{"status":"available", "features":[atlas]}})
    result = planner.find_routes(settings)
    best = result["routes"][0]
    assert best["validated"] and not best["optimal"]
    assert len(result["routes"]) == 1
    assert best["coordinates"][-1] == pytest.approx([settings.end_lon, settings.end_lat])
    expected = ["terrain", "osm_trail"] if drive else ["dra_road", "terrain", "osm_trail"]
    assert [section["source"] for section in best["walk_sections"]] == expected
    connector = best["walk_sections"][-2]
    assert connector["to_m"]-connector["from_m"] == pytest.approx(np.linalg.norm(trail_start-road_end), abs=1.)
    if drive:
        assert best["mode"]=="drive_walk"
        assert best["legs"][0]["coordinates"][-1] == pytest.approx(best["coordinates"][0])
    report = planner.geojson(result)
    assert report["features"][-1]["properties"]["attribution"] == osm.ATTRIBUTION
    assert report["features"][-2]["geometry"]["coordinates"][-1] == report["features"][-1]["geometry"]["coordinates"][0]
    assert "OpenStreetMap contributors" in "".join(ElementTree.fromstring(planner.gpx(result)).itertext())
    json.dumps(result, allow_nan=False)


def test_mapped_grade_advisory_but_gap_rejected(local_settings):
    settings = replace(local_settings, prefer_road_walking=False)
    _, meta, _, _ = geodata.prepare_dem(settings)
    terrain = Terrain(np.tile(np.arange(31)*5., (11, 1)), 5., 5.)
    a, b = np.array([[15., 25.], [130., 25.]])
    layer = trail_layer(trail([a, b], meta))
    network = hybrid.Network(layer, [], meta, settings, terrain, lambda: False)
    route = hybrid.route(network, terrain, meta, settings, a, b, lambda: False)
    assert route["validated"]
    assert route["metrics"]["max_grade_pct"] == pytest.approx(100)
    assert "grade" in route["walk_sections"][0]["warnings"][0]
    middle = hybrid.route(network, terrain, meta, settings, np.array([27.,25.]), np.array([91.,25.]), lambda:False)
    assert [section["source"] for section in middle["walk_sections"]] == ["osm_trail"]
    assert middle["metrics"]["distance_m"] == pytest.approx(64)
    assert hybrid.route(network, terrain, meta, settings, np.array([0., 25.]), b, lambda: False) is None


def test_osm_topology_access_and_bridge(local_settings):
    settings = replace(local_settings, prefer_road_walking=False)
    _, meta, _, _ = geodata.prepare_dem(settings)
    a, b = np.array([[10., 25.], [140., 25.]])
    closed = trail([a, b], meta, foot="no")
    crossing = trail([[75., 5.], [75., 25.], [75., 45.]], meta, way=18, nodes=(21, 22, 23))
    wet = np.zeros((11, 31), bool)
    wet[:, 14:17] = True
    terrain = Terrain(np.zeros(wet.shape), 5., 5., blocked=wet)
    bridge = trail([a, [75., 25.], b], meta, way=19, nodes=(11, 30, 12), bridge="yes")
    network = hybrid.Network(trail_layer(closed, crossing, bridge), [], meta, settings, terrain, lambda: False)
    assert ("osm", 22) not in [edge.target for edge in network.edges["osm", 30]]
    actual = hybrid.route(network, terrain, meta, settings, a, b, lambda: False)
    assert actual["walk_sections"][0]["feature_id"] == "osm:way:19"
    assert actual["metrics"]["elevation_unknown_m"] == pytest.approx(130)
    assert all(point[1] is None for point in actual["metrics"]["profile"])
    ordinary = trail([a, b], meta, way=20)
    network = hybrid.Network(trail_layer(ordinary), [], meta, settings, terrain, lambda: False)
    assert hybrid.route(network, terrain, meta, settings, a, b, lambda: False) is None


def test_osm_unavailable_keeps_terrain(local_settings, monkeypatch):
    settings = replace(local_settings, alternatives=False, workers=1, walk_mapped_trails=True)
    monkeypatch.setattr(osm, "load", lambda *args, **kwargs: {"status":"unavailable", "features":[]})
    result = planner.find_routes(settings)
    assert result["routes"][0]["validated"]
    assert result["mapped_trails"]["coverage"]=="unavailable"
    disabled = planner.find_routes(replace(settings, walk_mapped_trails=False))
    assert "mapped_trails" not in disabled
    assert result["routes"][0]["coordinates"] == disabled["routes"][0]["coordinates"]


def test_gap_between_disconnected_osm_ways(local_settings):
    _, meta, _, _ = geodata.prepare_dem(local_settings)
    spacing = local_settings.resolution_m/meta["grid_scale_factor"]
    terrain = Terrain(np.zeros((11,51)), spacing, spacing)
    a, b, c, d = np.array([[2,5],[20,5],[30,5],[48,5]])*spacing
    layer = trail_layer(trail([a,b],meta), trail([c,d],meta,way=18,nodes=(21,22)))
    network = hybrid.Network(layer, [], meta, local_settings, terrain, lambda:False)
    actual = hybrid.route(network, terrain, meta, local_settings, a, d, lambda:False)
    assert [part["source"] for part in actual["walk_sections"]] == ["osm_trail","terrain","osm_trail"]


def test_concave_search_area_excludes_outside_trail_chord(local_settings):
    _, meta, _, _ = geodata.prepare_dem(local_settings)
    ring = geodata.to_wgs84([[0,0],[150,0],[150,50],[100,50],[100,20],[50,20],[50,50],[0,50]],meta)
    longitudes, latitudes = np.asarray(ring).T
    bounds = (min(longitudes), min(latitudes), max(longitudes), max(latitudes))
    settings = replace(local_settings, search_polygon=ring, bounds=bounds)
    terrain = Terrain(np.zeros((11,31)), 5., 5.)
    layer = trail_layer(trail([[25,35],[125,35]],meta))
    network = hybrid.Network(layer, [], meta, settings, terrain, lambda:False)
    assert not network.has_trails


def test_connector_search_detours_and_stays_inside(local_settings):
    _, meta, _, _ = geodata.prepare_dem(local_settings)
    blocked = np.zeros((11, 31), bool)
    blocked[3:8, 13:18] = True
    spacing = local_settings.resolution_m/meta["grid_scale_factor"]
    terrain = Terrain(np.zeros(blocked.shape), spacing, spacing, blocked=blocked)
    start, end = np.array([[2., 5.], [28., 5.]])*spacing
    found = hybrid.gap(terrain, meta, local_settings, start, end, lambda:False, monotonic()+10)
    assert found["validated"]
    assert found["metrics"]["distance_m"] > 26*spacing
    limited = terrain.with_blocked(blocked | (np.indices(blocked.shape)[0] < 3) |
                                   (np.indices(blocked.shape)[0] > 7))
    assert hybrid.gap(limited, meta, local_settings, start, end, lambda:False, monotonic()+10) is None


def test_osm_cache_and_provider_failure(local_settings, monkeypatch):
    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def raise_for_status(self):
            return None

        def iter_content(self, **kwargs):
            yield b'{"elements":[]}'

    class Provider:
        calls = 0

        def get(self, *args, **kwargs):
            self.calls += 1
            assert args[0] == osm.ENDPOINT
            return Response()

    monkeypatch.delenv("TRAIL_PLANNER_OFFLINE", raising=False)
    provider = Provider()
    assert osm.load(local_settings, provider)["status"] == "available"
    monkeypatch.setenv("TRAIL_PLANNER_OFFLINE", "1")
    assert osm.load(local_settings, provider)["status"] == "available"
    assert provider.calls == 1
    moved = replace(local_settings, buffer_m=local_settings.buffer_m+200)
    assert osm.load(moved, provider)["status"] == "unavailable"
    assert provider.calls == 1

