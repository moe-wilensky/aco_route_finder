"""Compare (completion plan C3): a least-effort job's journeys, a trail-alignment route and uploaded GPX tracks,
each scored by one evaluator on the least-effort job's walking grid.

Every line's walking is re-scored by `validation.replay_line` (effort minutes; metres apart), the trail route by
`benchmark.rescore_journey` (its drive leg, when it has one, from its road records), and a journey's drive legs and
parking keep the engine's own minutes (the same DriveParams). Effort minutes and metres are separate fields:
the trail engine's own cost (equivalent metres) is reported as such and never added to or compared with minutes.
The cached grid holds no exclusions: excluded ground is scored like any other.
"""
import math
from pathlib import Path
from xml.etree import ElementTree

MAX_GPX_BYTES = 20_000_000
WALK_KMH = 12.  # a GPX stretch faster than this is not on foot (the plan's assumption until D4 settles it)
LINE_KEYS = ("feasible", "effort_min", "length_m", "horizontal_m", "ascent_m", "descent_m", "infeasible_pieces",
             "infeasible_m", "outside_pieces", "outside_m", "barrier_samples", "unknown_samples")


def _line(grid, params, lonlat):
    from . import geodata, validation
    replay = validation.replay_line(grid, geodata.to_grid_xy(grid, lonlat), params)
    return {k: getattr(replay, k) for k in LINE_KEYS if hasattr(replay, k)}


def _sum(lines):
    """Walk records added up (feasible only when every one is)."""
    total = {k: 0. for k in LINE_KEYS if k != "feasible"}
    for line in lines:
        for k in total:
            total[k] += line.get(k) or 0.
    return total | {"feasible": all(line["feasible"] for line in lines)}


def gpx_tracks(text):
    """[(name, [[lon, lat], ...], max_kmh)] of a GPX document's tracks (each track's segments joined) and routes;
    max_kmh: the fastest stretch between timed points, None without times. Raises ValueError on a document that
    is not GPX or holds no line."""
    import datetime
    if len(text.encode()) > MAX_GPX_BYTES:
        raise ValueError(f"the GPX file is larger than {MAX_GPX_BYTES // 1_000_000} MB")
    if "<!ENTITY" in text or "<!DOCTYPE" in text:
        raise ValueError("GPX with a document type or entities is not read")
    try:
        root = ElementTree.fromstring(text)
    except ElementTree.ParseError as exc:
        raise ValueError(f"not a GPX document: {exc}") from exc
    local = lambda tag: tag.rsplit("}", 1)[-1]
    out = []
    for element in root.iter():
        if local(element.tag) not in ("trk", "rte"):
            continue
        name = next((c.text for c in element if local(c.tag) == "name"), None) or f"{local(element.tag)} {len(out) + 1}"
        points, times = [], []
        for point in element.iter():
            if local(point.tag) not in ("trkpt", "rtept"):
                continue
            try:
                lon, lat = float(point.get("lon")), float(point.get("lat"))
            except (TypeError, ValueError):
                raise ValueError("a GPX point without lat and lon") from None
            if not (-180 <= lon <= 180 and -90 <= lat <= 90):
                raise ValueError("a GPX point outside WGS84's range")
            points.append([lon, lat])
            stamp = next((c.text for c in point if local(c.tag) == "time"), None)
            try:
                times.append(datetime.datetime.fromisoformat(stamp.replace("Z", "+00:00")) if stamp else None)
            except ValueError:
                times.append(None)
        if len(points) >= 2:
            out.append((name, points, _max_kmh(points, times)))
    if not out:
        raise ValueError("the GPX file holds no track or route with two points")
    return out


def _max_kmh(points, times):
    from pyproj import Geod
    geod, fastest = Geod(ellps="WGS84"), None
    for (a, b), (ta, tb) in zip(zip(points, points[1:]), zip(times, times[1:])):
        if ta is None or tb is None or (ta.tzinfo is None) != (tb.tzinfo is None):  # a zone on one only: not comparable
            continue
        if (tb - ta).total_seconds() <= 0:
            continue
        metres = geod.inv(a[0], a[1], b[0], b[1])[2]
        kmh = metres / (tb - ta).total_seconds() * 3.6
        fastest = kmh if fastest is None else max(fastest, kmh)
    return fastest


def _journeys(result):
    """{journey name: (status, engine effort, walk features, drive features, parking minutes)} of a job's GeoJSON."""
    out = {}
    summary = {"primary": result} | (result.get("comparisons") or {})
    alternative = (result.get("alternatives") or {}).get("shorter_drive") or {}
    if alternative.get("journey"):
        summary["shorter_drive"] = alternative["journey"]
    for feature in (result.get("geojson") or {}).get("features", []):
        if feature["geometry"]["type"] != "LineString":
            continue
        name = feature["properties"].get("journey", "primary")
        out.setdefault(name, {"walks": [], "drives": []})
        out[name]["walks" if feature["properties"]["kind"] == "walk" else "drives"].append(feature)
    return {name: (summary.get(name, {}), lines) for name, lines in out.items()}


def compare(result, work_dir, trail=None, gpx=None):
    """The comparison of a least-effort job's `result` (service.run's) with a trail-alignment result and GPX text,
    on the job's grid (`<work_dir>/least-effort/terrain/<grid.cache_key>/grid.npz`; the job's own work_dir, else
    the one given). Returns {"grid", "units",
    "lines": [{"name", "source", "status", "engine_effort_min" (least-effort journeys: the engine's own),
    "effort_min" (the evaluator's: walking replayed as lines + driving + parking), "walk" (the summed line
    replays), "drive" ({"minutes", "km", "effort_min"} or None), "parking_min", "trail_cost_m" (the trail engine's
    own cost, equivalent metres; trail only), "max_kmh" (GPX), "geometry" ([[lon, lat], ...] per line, for the
    map)}]}."""
    from .benchmark import rescore_journey
    from .contract import DriveParams, EffortParams, TerrainGrid
    from .settings import Settings
    key = (result.get("grid") or {}).get("cache_key")
    work_dir = (result.get("settings") or {}).get("work_dir") or work_dir  # where the job cached its grid
    path = Path(work_dir) / "least-effort" / "terrain" / str(key) / "grid.npz"
    if not key or not path.exists():
        raise ValueError("the least-effort job's grid is no longer cached: run the journey again")
    grid = TerrainGrid.load(path)
    effort = Settings.from_dict(result["least_effort"])
    params, dparams = EffortParams.from_settings(effort), DriveParams.from_drive(effort.drive)
    lines = []
    for name, (summary, features) in _journeys(result).items():
        walks = [_line(grid, params, f["geometry"]["coordinates"]) for f in features["walks"]]
        drives = features["drives"]
        drive = {"minutes": sum(f["properties"].get("time_min") or 0. for f in drives),
                 "km": sum(f["properties"].get("length_m") or 0. for f in drives) / 1000,
                 "effort_min": sum(f["properties"].get("effort_min") or 0. for f in drives)} if drives else None
        parking = ((summary.get("parking") or {}).get("penalty_min") or 0.) if drives else 0.
        walk = _sum(walks) if walks else None
        lines.append({"name": name, "source": "least_effort", "status": summary.get("status"),
                      "engine_effort_min": summary.get("effort_min"),
                      "effort_min": (walk["effort_min"] if walk else 0.) + (drive["effort_min"] if drive else 0.) + parking,
                      "walk": walk, "drive": drive, "parking_min": parking,
                      "geometry": [f["geometry"]["coordinates"] for f in features["walks"] + drives]})
    if trail is not None:
        # the raw route: best_route keeps neither the legs nor the drive's road records
        route = (trail.get("routes") or [None])[0]
        if route is None:
            raise ValueError("the trail-alignment job has no route")
        legs = route.get("legs") or [{"mode": "walk", "coordinates": route.get("coordinates")}]
        legs = [leg for leg in legs if leg.get("mode") == "drive" or len(leg.get("coordinates") or []) >= 2]
        if not legs:
            raise ValueError("the trail-alignment route has no line to score")
        scored = rescore_journey(grid, params, dparams, {"route": {"legs": legs, "coordinates": route.get("coordinates")}})
        lines.append({"name": "trail_alignment", "source": "trail", "status": route.get("status"),
                      "trail_cost_m": route.get("cost"), "effort_min": scored["effort_min"],
                      "walk": _sum(walked) if (walked := [_line(grid, params, leg["coordinates"]) for leg in legs
                                                          if leg.get("mode", "walk") == "walk"]) else None,
                      "drive": {"minutes": scored["drive"]["minutes"], "km": scored["drive"]["km"],
                                "effort_min": scored["drive"]["effort_min"], "unrated_m": scored["drive"]["unrated_m"]}
                      if scored["drive"] else None, "parking_min": scored["parking_min"],
                      "geometry": [leg["coordinates"] for leg in legs if leg.get("coordinates")]})
    for name, points, max_kmh in gpx_tracks(gpx) if gpx else []:
        walk = _line(grid, params, points)
        lines.append({"name": name, "source": "gpx", "status": None, "effort_min": walk["effort_min"], "walk": walk,
                      "drive": None, "parking_min": 0., "max_kmh": max_kmh,
                      "faster_than_walking": max_kmh is not None and max_kmh > WALK_KMH, "geometry": [points]})
    for line in lines:
        line["effort_min"] = line["effort_min"] if math.isfinite(line["effort_min"]) else None
    return {"grid": {"cache_key": key, "crs": grid.crs, "cell_m": grid.cell_m, "shape": list(grid.shape)},
            "units": {"effort_min": "effort minutes (this engine's model)", "walk.length_m": "3D metres walked",
                      "trail_cost_m": "the trail engine's own cost, equivalent metres: not comparable with minutes"},
            "walk_kmh": WALK_KMH, "lines": lines}
