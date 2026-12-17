"""osm_vehicle: the OpenStreetMap vehicle index (drivable ways, their barriers, documented parking) built from an
extract, read by box, judged against the extract's boundary."""
import json

import pytest
from fixtures import X0, Y0, lonlat, write_extract

from least_effort import osm_vehicle

pytest.importorskip("osmium")


class Settings:  # what the index reads of aco_router's Settings
    def __init__(self, work_dir):
        self.work_dir = str(work_dir)
        self.max_download_gb = 1.


def square(lon, lat, half=1.):
    return [[[[lon - half, lat - half], [lon + half, lat - half], [lon + half, lat + half], [lon - half, lat + half]],
             False]]


def extract(path):
    """A track 10 (nodes 1-3, a gate on 2), a footway 11, a residential area 12, a closed car park 13 (nodes 4-7,
    a 40 m square), a private car park node 21, a public one 20, and a one-way service road 14 with a name."""
    nodes = [(1, X0, Y0 - 100, {}), (2, X0 + 100, Y0 - 100, {"barrier": "gate", "access": "private", "note": "x"}),
             (3, X0 + 200, Y0 - 100, {}),
             (4, X0 + 300, Y0 - 300, {}), (5, X0 + 340, Y0 - 300, {}), (6, X0 + 340, Y0 - 340, {}), (7, X0 + 300, Y0 - 340, {}),
             (8, X0 + 500, Y0 - 100, {}), (9, X0 + 600, Y0 - 100, {}),
             (20, X0 + 50, Y0 - 50, {"amenity": "parking"}), (21, X0 + 60, Y0 - 50, {"amenity": "parking", "access": "private"})]
    ways = [(10, [1, 2, 3], {"highway": "track", "tracktype": "grade3"}), (11, [3, 8], {"highway": "footway"}),
            (12, [4, 5, 6, 7, 4], {"highway": "residential", "area": "yes"}),
            (13, [4, 5, 6, 7, 4], {"amenity": "parking"}),
            (14, [8, 9], {"highway": "service", "oneway": "yes", "name": "Lane"})]
    write_extract(path, nodes, ways)


def box(margin=.05):
    lon, lat = lonlat(X0, Y0)
    return lon - margin, lat - margin, lon + margin, lat + margin


def test_the_index_keeps_drivable_ways_their_barriers_and_public_parking(tmp_path):
    settings = Settings(tmp_path / "work")
    extract(tmp_path / "x.osm.pbf")
    info = osm_vehicle.build_index(tmp_path / "x.osm.pbf", settings, square(*lonlat(X0, Y0)))
    assert (info["ways"], info["parking"], info["version"]) == (2, 2, osm_vehicle.INDEX_VERSION)
    assert osm_vehicle.manifest(settings) == json.loads((osm_vehicle.index_dir(settings) / "manifest.json").read_text())
    loaded = osm_vehicle.load(settings, box(), fetch=False)
    assert loaded["status"] == "available" and loaded["reason"] is None
    ways = {w["id"]: w for w in loaded["ways"]}
    assert set(ways) == {10, 14}  # no footway, no area
    assert ways[14]["tags"] == {"highway": "service", "oneway": "yes"}  # only the tags transfer_osm reads
    assert ways[10]["tags"] == {"highway": "track"}
    (node, lon, lat, tags), = ways[10]["barriers"]
    assert node == 2 and tags == {"barrier": "gate", "access": "private"}
    assert [lon, lat] == pytest.approx(list(lonlat(X0 + 100, Y0 - 100)), abs=1e-7)
    assert ways[10]["geometry"][0] == pytest.approx(list(lonlat(X0, Y0 - 100)), abs=1e-7)
    parking = sorted(loaded["parking"])
    expected = sorted([list(lonlat(X0 + 50, Y0 - 50)), list(lonlat(X0 + 320, Y0 - 320))])  # node 20; lot 13's centre
    assert parking == [pytest.approx(p, abs=2e-6) for p in expected]


def test_a_box_reads_its_tiles_and_each_way_once(tmp_path):
    import math

    import osmium
    from osmium.osm.mutable import Node, Way
    settings = Settings(tmp_path / "work")
    lon, lat = lonlat(X0, Y0)
    edge = math.floor(lon / osm_vehicle.TILE_DEG) * osm_vehicle.TILE_DEG  # a tile boundary
    with osmium.SimpleWriter(str(tmp_path / "y.osm.pbf")) as out:
        for node, x in ((1, edge - .01), (2, edge + .01), (3, edge + .33), (4, edge + .34)):
            out.add_node(Node(id=node, location=(x, lat), tags={}))
        out.add_way(Way(id=1, nodes=[1, 2], tags={"highway": "primary"}))  # in two tiles
        out.add_way(Way(id=2, nodes=[3, 4], tags={"highway": "primary"}))
    info = osm_vehicle.build_index(tmp_path / "y.osm.pbf", settings, square(edge, lat))
    assert info["tiles"] == 3
    loaded = osm_vehicle.load(settings, (edge - .05, lat - .05, edge + .05, lat + .05), fetch=False)
    assert [w["id"] for w in loaded["ways"]] == [1]  # way 2 lies outside the box
    beyond = osm_vehicle.load(settings, (edge - .05, lat - .05, edge + 1.5, lat + .05), fetch=False)
    # Reaching beyond the boundary, the edge of what journeys consider: nothing is missing.
    assert beyond["status"] == "available" and beyond["reason"] is None
    assert sorted(w["id"] for w in beyond["ways"]) == [1, 2]


def test_without_an_index_nothing_is_fetched_offline(tmp_path):
    loaded = osm_vehicle.load(Settings(tmp_path / "work"), box(), fetch=True)  # TRAIL_PLANNER_OFFLINE (conftest)
    assert loaded["status"] == "unavailable" and "not been built" in loaded["reason"]
    assert osm_vehicle.load(Settings(tmp_path / "work"), box(), fetch=False)["status"] == "unavailable"


class PolySession:
    """Serves the extract's boundary (.poly) and nothing else."""

    def __init__(self, text):
        self.text, self.calls = text, []

    def get(self, url, **kwargs):
        from aco_router import osm
        self.calls.append(url)
        assert url == osm.POLY_URL, "the kept extract is not downloaded again"
        session = self

        class Response:
            text = session.text

            def raise_for_status(self):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False
        return Response()


def test_the_index_is_built_once_from_the_kept_extract(tmp_path):
    settings = Settings(tmp_path / "work")
    pbf = tmp_path / "work" / "osm" / "extract.osm.pbf"  # aco_router.osm.download_extract's file
    extract(pbf)
    lon, lat = lonlat(X0, Y0)
    poly = f"bc\n1\n {lon - 1} {lat - 1}\n {lon + 1} {lat - 1}\n {lon + 1} {lat + 1}\n {lon - 1} {lat + 1}\nEND\nEND\n"
    session = PolySession(poly)
    info = osm_vehicle.ensure_index(settings, session)
    assert info["ways"] == 2 and info["polygon"][0][1] is False and len(session.calls) == 1
    assert pbf.exists()  # kept for later rebuilds
    assert osm_vehicle.ensure_index(settings, session) == osm_vehicle.manifest(settings) and len(session.calls) == 1


def test_the_index_keeps_bridges_of_any_path_and_cliffs(tmp_path):
    settings = Settings(tmp_path / "work")
    nodes = [(i, X0 + 100 * i, Y0 - 100, {}) for i in range(1, 4)]
    tags = {1: {"highway": "footway", "bridge": "boardwalk"}, 2: {"highway": "track", "bridge": "yes", "ford": "yes"},
            3: {"railway": "rail", "bridge": "yes"}, 4: {"highway": "proposed", "bridge": "yes"},
            5: {"highway": "path", "bridge": "no"}, 6: {"natural": "cliff"}, 7: {"natural": "water"}}
    write_extract(tmp_path / "x.osm.pbf", nodes, [(way, [1, 2, 3], t) for way, t in tags.items()])
    info = osm_vehicle.build_index(tmp_path / "x.osm.pbf", settings, square(*lonlat(X0, Y0)))
    assert (info["bridges"], info["cliffs"], info["ways"]) == (2, 1, 1)
    loaded = osm_vehicle.load(settings, box(), fetch=False)
    assert (len(loaded["bridges"]), len(loaded["cliffs"])) == (2, 1)
    assert loaded["cliffs"][0][0] == pytest.approx(list(lonlat(X0 + 100, Y0 - 100)), abs=1e-7)
    assert loaded["ways"][0]["tags"] == tags[2]
    lon, lat = lonlat(X0 + 5000, Y0)
    away = osm_vehicle.load(settings, (lon, lat, lon + .01, lat + .01), fetch=False)
    assert away["bridges"] == away["cliffs"] == []
    missing = osm_vehicle.load(Settings(tmp_path / "other"), box(), fetch=False)
    assert missing["bridges"] == missing["cliffs"] == []
