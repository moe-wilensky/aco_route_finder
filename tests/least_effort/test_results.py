import xml.etree.ElementTree as ET

import pytest

from least_effort.contract import Leg, Result
from least_effort.results import to_geojson, to_gpx, to_json

# BC Albers (EPSG:3005): lat_0 45, lon_0 -126, x_0 1 000 000, y_0 0.
ALBERS_ORIGIN = (1_000_000.0, 0.0)


def journey():
    return Result("optimal", "EPSG:3005", legs=[
        Leg("drive", [ALBERS_ORIGIN, (1_000_100.0, 0.0)], effort_min=3.0, length_m=100.0,
            assumed_bridges=[ALBERS_ORIGIN]),
        Leg("walk", [(1_000_100.0, 0.0), (1_000_100.0, 50.0)], effort_min=1.5, length_m=50.0),
        Leg("walk", [(1_000_100.0, 50.0), (1_000_100.0, 90.0)], effort_min=.5, length_m=40.0, on="network",
            sources=["dra:7", "osm:way:9"], surfaces={"good_road": 30.0, "maintained_trail": 10.0}),
    ])


def test_json_keeps_leg_order_and_total():
    out = to_json(journey())
    assert [(leg["order"], leg["kind"], leg["on"]) for leg in out["legs"]] == [
        (0, "drive", "road"), (1, "walk", "terrain"), (2, "walk", "network")]
    assert out["effort_min"] == pytest.approx(5.)
    network = out["legs"][2]
    assert (network["sources"], network["surfaces"]) == (
        ["dra:7", "osm:way:9"], {"good_road": 30.0, "maintained_trail": 10.0})
    assert (out["legs"][1]["sources"], out["legs"][1]["surfaces"]) == ([], {})
    assert [leg["assumed_bridges"] for leg in out["legs"]] == [[ALBERS_ORIGIN], [], []]


def test_geojson_is_wgs84_in_leg_order():
    features = to_geojson(journey())["features"]
    assert [(f["properties"]["kind"], f["properties"]["on"]) for f in features] == [
        ("drive", "road"), ("walk", "terrain"), ("walk", "network")]
    assert features[2]["properties"]["sources"] == ["dra:7", "osm:way:9"]
    assert features[2]["properties"]["surfaces"] == {"good_road": 30.0, "maintained_trail": 10.0}
    (bridge,), *others = [f["properties"]["assumed_bridges"] for f in features]
    assert bridge == pytest.approx([-126, 45]) and others == [[], []]
    lon, lat = features[0]["geometry"]["coordinates"][0]
    assert (lon, lat) == (pytest.approx(-126), pytest.approx(45))
    assert features[0]["geometry"]["coordinates"][-1] == features[1]["geometry"]["coordinates"][0]


def test_gpx_has_one_track_per_leg_in_order():
    ns = {"g": "http://www.topografix.com/GPX/1/1"}
    root = ET.fromstring(to_gpx(journey()))
    tracks = root.findall("g:trk", ns)
    assert [t.find("g:type", ns).text for t in tracks] == ["drive", "walk", "walk"]
    assert [t.find("g:name", ns).text for t in tracks] == ["1 drive", "2 walk on terrain", "3 walk on network"]
    first = tracks[0].find("g:trkseg/g:trkpt", ns)
    assert float(first.get("lat")) == pytest.approx(45) and float(first.get("lon")) == pytest.approx(-126)


def test_a_walk_without_legs_exports_nothing():
    empty = Result("optimal", "EPSG:3005")
    assert to_json(empty)["legs"] == [] and to_json(empty)["effort_min"] == 0
    assert to_geojson(empty)["features"] == []
    assert ET.fromstring(to_gpx(empty)).findall("{http://www.topografix.com/GPX/1/1}trk") == []


def test_leg_surface_is_checked():
    with pytest.raises(ValueError, match="leg surface"):
        Leg("walk", [], 0., 0., on="water")
