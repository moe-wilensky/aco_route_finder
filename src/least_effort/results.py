"""Result output: JSON, GeoJSON and GPX of ordered journey legs (one GPX track per leg; a walk without legs,
start = goal, gives an empty FeatureCollection and a GPX without tracks).

A journey (a Result with `totals`, from engine.journey) exports the primary journey and each comparison: its
features carry `journey` (primary, walk_only, conservative) and a Point feature marks its parking; its GPX tracks
are named "<journey> <n> <drive|walk on ...>" and its parking is a waypoint. effort_min is None without a walk or
journey (infeasible, a limit before any was found); at a limit it is the best found, and lower_bound_min (GeoJSON
properties; JSON stats) bounds the optimum from below. A GeoJSON feature's `assumed_bridges` are [lon, lat] points; JSON keeps the
legs' own CRS. Walk legs carry (B2) `elevations`, `profile` ([3D metres, elevation m, effort minutes] from the leg's
start), `ascent_m`, `descent_m`, `components` and `time_min` (walking time, None when unavailable); GPX track points
carry their elevation (<ele>). B3: a journey's `parking_options` (JSON; GeoJSON Point features of kind
"parking_option" with their rank), the primary's `alternatives` (JSON, its journey as a journey; GeoJSON features
and GPX tracks of the shorter-drive journey tagged "shorter_drive") and the accessibility field's summary (JSON:
status, counts, frontier; the arrays are not exported here)."""
from dataclasses import asdict
from xml.sax.saxutils import escape

from pyproj import Transformer

from .contract import SHORTER_DRIVE, Result

PRIMARY = "primary"


def _transform(result: Result):
    return Transformer.from_crs(result.crs, "EPSG:4326", always_xy=True)


def _wgs84(result: Result):
    transform = _transform(result)
    return [[transform.transform(x, y) for x, y in leg.coordinates] for leg in result.legs]


def _effort(result: Result):
    """The effort of a proven walk or journey (0 for start = goal), None without one (infeasible, a limit)."""
    return result.effort_min if result.status == "optimal" or result.legs else None


def _journeys(result: Result):
    """(name, Result) of a journey, its comparisons and its shorter-drive alternative; a walk alone as
    (None, result)."""
    if not result.totals:
        return [(None, result)]
    alternative = (result.alternatives.get(SHORTER_DRIVE) or {}).get("journey")
    return ([(PRIMARY, result)] + list(result.comparisons.items())
            + ([(SHORTER_DRIVE, alternative)] if alternative is not None and alternative.legs else []))


def _alternatives(result: Result):
    return {name: {k: v for k, v in one.items() if k != "journey"}
            | {"journey": to_json(one["journey"]) if one.get("journey") is not None else None}
            for name, one in result.alternatives.items()}


def to_json(result: Result):
    out = {"status": result.status, "crs": result.crs, "effort_min": _effort(result),
           "legs": [asdict(leg) | {"order": i} for i, leg in enumerate(result.legs)], "stats": result.stats,
           "coverage": result.coverage, "warnings": result.warnings}
    if result.totals:
        out |= {"parking": result.parking, "totals": result.totals, "endpoints": result.endpoints,
                "parking_options": result.parking_options}
    if result.alternatives:
        out["alternatives"] = _alternatives(result)
    if result.accessibility is not None:
        out["accessibility"] = {k: v for k, v in result.accessibility.items() if k not in ("effort_min", "state")}
    if result.comparisons:
        out["comparisons"] = {name: to_json(other) for name, other in result.comparisons.items()}
    return out


def to_geojson(result: Result):
    features = []
    for name, one in _journeys(result):
        tag = {} if name is None else {"journey": name}
        for i, (leg, points) in enumerate(zip(one.legs, _wgs84(one))):
            properties = tag | {"order": i, "kind": leg.kind, "on": leg.on, "effort_min": leg.effort_min,
                                "length_m": leg.length_m, "sources": leg.sources, "surfaces": leg.surfaces,
                                "assumed_bridges": [list(_transform(one).transform(*p)) for p in leg.assumed_bridges]}
            if leg.kind == "walk":
                properties |= {"time_min": leg.time_min, "ascent_m": leg.ascent_m, "descent_m": leg.descent_m,
                               "components": leg.components, "profile": leg.profile}
            if leg.kind == "drive":
                properties |= {"time_min": leg.time_min, "road_ids": leg.road_ids, "uncertain": leg.uncertain,
                               "direction_assumed": leg.direction_assumed, "water_unchecked_m": leg.water_unchecked_m}
            features.append({"type": "Feature", "properties": properties,
                             "geometry": {"type": "LineString", "coordinates": [list(p) for p in points]}})
        if one.parking:
            lon, lat = _transform(one).transform(*one.parking["point"])
            features.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [lon, lat]},
                             "properties": tag | {"kind": "parking", "parking": one.parking["parking"],
                                                  "evidence": one.parking["evidence"],
                                                  "penalty_min": one.parking["penalty_min"]}})
        for option in one.parking_options.get("options", []):
            lon, lat = _transform(one).transform(*option["point"])
            features.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [lon, lat]},
                             "properties": tag | {"kind": "parking_option"}
                             | {k: v for k, v in option.items() if k != "point"}})
    properties = {"status": result.status, "effort_min": _effort(result),
                  "lower_bound_min": result.stats.get("lower_bound_min"), "coverage": result.coverage,
                  "warnings": result.warnings}
    if result.alternatives:
        properties["alternatives"] = {name: {k: v for k, v in one.items() if k != "journey"}
                                      for name, one in result.alternatives.items()}
    if result.totals:
        properties |= {"parking_options": {k: v for k, v in result.parking_options.items() if k != "options"},
                       "totals": result.totals,
                       "comparisons": {name: {"status": other.status, "effort_min": _effort(other),
                                              "lower_bound_min": other.stats.get("lower_bound_min"),
                                              "coverage": other.coverage, "warnings": other.warnings}
                                       for name, other in result.comparisons.items()}}
    return {"type": "FeatureCollection", "features": features, "properties": properties}


def to_gpx(result: Result):
    waypoints, tracks = [], []
    for name, one in _journeys(result):
        prefix = "" if name is None else f"{name} "
        if one.parking:
            lon, lat = _transform(one).transform(*one.parking["point"])
            waypoints.append(f'<wpt lat="{lat:.7f}" lon="{lon:.7f}"><name>{escape(prefix + "parking")}</name>'
                             f'<type>parking</type></wpt>')
        for i, (leg, points) in enumerate(zip(one.legs, _wgs84(one))):
            heights = leg.elevations if len(leg.elevations) == len(points) else [None] * len(points)
            pts = "".join(f'<trkpt lat="{lat:.7f}" lon="{lon:.7f}">' + (f"<ele>{z:.2f}</ele>" if z is not None else "")
                          + "</trkpt>" for (lon, lat), z in zip(points, heights))
            track = prefix + f"{i + 1} {leg.kind}" + (f" on {leg.on}" if leg.kind == "walk" else "")
            tracks.append(f"<trk><name>{escape(track)}</name><type>{escape(leg.kind)}</type>"
                          f"<trkseg>{pts}</trkseg></trk>")
    return ('<?xml version="1.0" encoding="UTF-8"?>\n'
            '<gpx version="1.1" creator="least_effort" xmlns="http://www.topografix.com/GPX/1/1">'
            + "".join(waypoints) + "".join(tracks) + "</gpx>\n")
