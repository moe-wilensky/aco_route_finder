"""Offline OSM routing and terrain connector integration."""
from dataclasses import replace
import json
import math
import threading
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


def write_pbf(path, settings, *, way_tags=None, gate=None):
    """A tiny real extract: one path across the search area (nodes 1-3), one road (4-5), a tagged node, a
    north-south footway through the middle (6-7) and a path well outside the search area (8-9)."""
    import osmium
    from osmium.osm.mutable import Node, Way
    west, south, east, north = geodata.search_bounds(settings)[2]
    mid = (south+north)/2
    xs = [west+(east-west)*f for f in (.2, .5, .8)]
    header = osmium.io.Header()  # Geofabrik extracts carry their area and replication time
    header.add_box(osmium.osm.Box(osmium.osm.Location(west-.01, south-.01), osmium.osm.Location(east+.01, north+.01)))
    header.set("osmosis_replication_timestamp", "2026-12-12T21:21:58Z")
    with osmium.SimpleWriter(str(path), 4096*1024, header) as writer:
        for i, x in enumerate(xs, 1):
            writer.add_node(Node(id=i, location=(x, mid), tags=gate if i == 2 and gate else {}))
        writer.add_node(Node(id=4, location=(xs[0], south+(north-south)*.1)))
        writer.add_node(Node(id=5, location=(xs[2], south+(north-south)*.1)))
        writer.add_node(Node(id=6, location=(xs[1], mid-.002)))
        writer.add_node(Node(id=7, location=(xs[1], mid+.002)))
        writer.add_node(Node(id=8, location=(east+.005, north+.005)))
        writer.add_node(Node(id=9, location=(east+.008, north+.008)))
        writer.add_way(Way(id=10, nodes=[1, 2, 3], tags=way_tags or {"highway": "path"}))
        writer.add_way(Way(id=11, nodes=[4, 5], tags={"highway": "primary"}))
        writer.add_way(Way(id=12, nodes=[6, 7], tags={"highway": "footway"}))
        writer.add_way(Way(id=13, nodes=[8, 9], tags={"highway": "path"}))
    return path.read_bytes()


def box_poly(settings, margin=.01):
    west, south, east, north = geodata.search_bounds(settings)[2]
    ring = [(west-margin, south-margin), (east+margin, south-margin), (east+margin, north+margin), (west-margin, north+margin)]
    return "test\n1\n" + "".join(f"   {x:.7E}   {y:.7E}\n" for x, y in ring) + "END\nEND\n"


class Extract:
    """Fake Geofabrik: the boundary polygon and the extract (counted, streamed in small chunks)."""
    def __init__(self, data, poly, size=None):
        self.data, self.poly, self.size, self.calls = data, poly, size, 0

    def get(self, url, **kwargs):
        server = self
        if url == osm.POLY_URL:
            class Poly:
                text = server.poly

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return None

                def raise_for_status(self):
                    return None
            return Poly()
        assert url == osm.EXTRACT_URL and kwargs.get("stream")
        self.calls += 1

        class Response:
            headers = {"content-length": str(server.size if server.size is not None else len(server.data))}

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return None

            def raise_for_status(self):
                return None

            def iter_content(self, chunk_size):
                for i in range(0, len(server.data), 7):
                    yield server.data[i:i+7]
        return Response()


def test_osm_extract_is_downloaded_once_and_indexed(local_settings, monkeypatch, tmp_path):
    monkeypatch.delenv("TRAIL_PLANNER_OFFLINE", raising=False)
    server = Extract(write_pbf(tmp_path/"x.osm.pbf", local_settings, gate={"barrier": "gate", "access": "private"}),
                     box_poly(local_settings))
    layer = osm.load(local_settings, server)
    assert layer["status"] == "available" and server.calls == 1, layer.get("reason")
    # Only pedestrian ways touching the area, with full geometry and node IDs; the private gate blocks its node.
    assert sorted(f["id"] for f in layer["features"]) == ["osm:way:10", "osm:way:12"]
    assert layer["features"][0]["properties"]["nodes"] == [1, 2, 3]
    assert len(layer["features"][0]["geometry"]["coordinates"]) == 3
    assert layer["blocked_nodes"] == [2] and layer["osm_timestamp"] == "2026-12-12T21:21:58Z"
    assert not list((tmp_path/"work").rglob("*.pbf")) and not list((tmp_path/"work").rglob("*.part"))
    # Another area inside the extract needs no download, even offline.
    monkeypatch.setenv("TRAIL_PLANNER_OFFLINE", "1")
    moved = replace(local_settings, buffer_m=local_settings.buffer_m+20)
    assert osm.load(moved, server)["status"] == "available" and server.calls == 1
    # An area beyond the extract's boundary is unavailable, not empty.
    far = replace(local_settings, buffer_m=local_settings.buffer_m+5000)
    assert "beyond" in osm.load(far, server)["reason"]


def test_osm_extract_coverage_follows_its_boundary_not_its_box(local_settings, monkeypatch, tmp_path):
    # A triangle whose bounding box holds the search area while the triangle itself leaves a corner of it out.
    west, south, east, north = geodata.search_bounds(local_settings)[2]
    w, s, e, n = west-.01, south-.01, east+.01, north+.01
    ring = [(w, s), (e, s), (w, n)]  # the hypotenuse cuts off the area's north-east corner
    poly = "test\n1\n" + "".join(f"   {x:.7E}   {y:.7E}\n" for x, y in ring) + "END\nEND\n"
    monkeypatch.delenv("TRAIL_PLANNER_OFFLINE", raising=False)
    layer = osm.load(local_settings, Extract(write_pbf(tmp_path/"x.osm.pbf", local_settings), poly))
    assert layer["status"] == "unavailable" and "beyond" in layer["reason"]
    assert osm.manifest(local_settings) is not None


def test_osm_extract_offline_over_budget_and_cancelled(local_settings, monkeypatch, tmp_path):
    data = write_pbf(tmp_path/"x.osm.pbf", local_settings)
    server = Extract(data, box_poly(local_settings))
    assert osm.load(local_settings, server)["status"] == "unavailable" and server.calls == 0  # conftest: offline
    monkeypatch.delenv("TRAIL_PLANNER_OFFLINE", raising=False)
    big = Extract(data, box_poly(local_settings), size=10**12)
    layer = osm.load(local_settings, big)
    assert layer["status"] == "unavailable" and "max_download_gb" in layer["reason"]
    began = monotonic()
    layer = osm.load(local_settings, server, cancelled=lambda: monotonic()-began > 0 and server.calls > 0)
    assert layer["status"] == "unavailable" and "interrupted" in layer["reason"]
    # Nothing half-built is read later.
    assert osm.manifest(local_settings) is None and not list((tmp_path/"work").rglob("*.part"))
    assert osm.load(local_settings, server)["status"] == "available"


def test_osm_ways_across_tile_lines_are_read_once(local_settings, monkeypatch, tmp_path):
    # A search area straddling a 0.1 degree tile line: both ways lie in a tile either side of it.
    west, south, east, north = geodata.search_bounds(local_settings)[2]
    line = round((south+north)/2, 1)
    settings = replace(local_settings, bounds=[west, line-.003, east, line+.003])
    assert len({math.floor(v/osm.TILE_DEG) for v in geodata.search_bounds(settings)[2][1::2]}) == 2
    monkeypatch.delenv("TRAIL_PLANNER_OFFLINE", raising=False)
    layer = osm.load(settings, Extract(write_pbf(tmp_path/"x.osm.pbf", settings), box_poly(settings)))
    assert sorted(f["id"] for f in layer["features"]) == ["osm:way:10", "osm:way:12"], layer.get("reason")
