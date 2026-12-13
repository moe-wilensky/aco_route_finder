import xml.etree.ElementTree as ET

import pytest

from least_effort.contract import Leg, Result
from least_effort.results import to_geojson, to_gpx, to_json

# BC Albers (EPSG:3005): lat_0 45, lon_0 -126, x_0 1 000 000, y_0 0.
ALBERS_ORIGIN = (1_000_000.0, 0.0)


def journey():
    return Result("optimal", "EPSG:3005", legs=[
        Leg("drive", [ALBERS_ORIGIN, (1_000_100.0, 0.0)], effort_min=3.0, length_m=100.0),
        Leg("walk", [(1_000_100.0, 0.0), (1_000_100.0, 50.0)], effort_min=1.5, length_m=50.0),
    ])


def test_json_keeps_leg_order_and_total():
    out = to_json(journey())
    assert [(leg["order"], leg["kind"]) for leg in out["legs"]] == [(0, "drive"), (1, "walk")]
    assert out["effort_min"] == pytest.approx(4.5)


def test_geojson_is_wgs84_in_leg_order():
    features = to_geojson(journey())["features"]
    assert [f["properties"]["kind"] for f in features] == ["drive", "walk"]
    lon, lat = features[0]["geometry"]["coordinates"][0]
    assert (lon, lat) == (pytest.approx(-126), pytest.approx(45))
    assert features[0]["geometry"]["coordinates"][-1] == features[1]["geometry"]["coordinates"][0]


def test_gpx_has_one_track_per_leg_in_order():
    ns = {"g": "http://www.topografix.com/GPX/1/1"}
    root = ET.fromstring(to_gpx(journey()))
    tracks = root.findall("g:trk", ns)
    assert [t.find("g:type", ns).text for t in tracks] == ["drive", "walk"]
    first = tracks[0].find("g:trkseg/g:trkpt", ns)
    assert float(first.get("lat")) == pytest.approx(45) and float(first.get("lon")) == pytest.approx(-126)
