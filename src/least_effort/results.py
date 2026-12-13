"""Result output: JSON, GeoJSON and GPX of ordered journey legs."""
from dataclasses import asdict
from xml.sax.saxutils import escape

from pyproj import Transformer

from .contract import Result


def _wgs84(result: Result):
    transform = Transformer.from_crs(result.crs, "EPSG:4326", always_xy=True)
    return [[transform.transform(x, y) for x, y in leg.coordinates] for leg in result.legs]


def to_json(result: Result):
    return {"status": result.status, "crs": result.crs, "effort_min": result.effort_min,
            "legs": [asdict(leg) | {"order": i} for i, leg in enumerate(result.legs)], "stats": result.stats}


def to_geojson(result: Result):
    features = [{"type": "Feature",
                 "geometry": {"type": "LineString", "coordinates": [list(p) for p in points]},
                 "properties": {"order": i, "kind": leg.kind, "effort_min": leg.effort_min, "length_m": leg.length_m}}
                for i, (leg, points) in enumerate(zip(result.legs, _wgs84(result)))]
    return {"type": "FeatureCollection", "features": features,
            "properties": {"status": result.status, "effort_min": result.effort_min}}


def to_gpx(result: Result):
    tracks = []
    for i, (leg, points) in enumerate(zip(result.legs, _wgs84(result))):
        pts = "".join(f'<trkpt lat="{lat:.7f}" lon="{lon:.7f}"/>' for lon, lat in points)
        tracks.append(f"<trk><name>{escape(f'{i + 1} {leg.kind}')}</name><type>{escape(leg.kind)}</type>"
                      f"<trkseg>{pts}</trkseg></trk>")
    return ('<?xml version="1.0" encoding="UTF-8"?>\n'
            '<gpx version="1.1" creator="least_effort" xmlns="http://www.topografix.com/GPX/1/1">'
            + "".join(tracks) + "</gpx>\n")
