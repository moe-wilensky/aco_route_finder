"""OpenStreetMap pedestrian ways and their node topology."""
import json
import math
import os
from pathlib import Path
import time

import requests

from . import geodata

ENDPOINT = "https://overpass-api.de/api/interpreter"
ATTRIBUTION = "© OpenStreetMap contributors"
COPYRIGHT = "https://www.openstreetmap.org/copyright"
HIGHWAYS = ("path", "footway", "steps", "pedestrian", "track", "bridleway", "cycleway")
DENIED = {"no", "private", "closed", "restricted", "customers", "permit", "destination", "use_sidepath"}
MAX_BYTES = 16_000_000


def permitted(tags):
    return tags.get("foot", tags.get("access")) not in DENIED


def decode(payload):
    """Keep node IDs even when two different nodes have the same position."""
    if not isinstance(payload, dict) or payload.get("remark") or not isinstance(payload.get("elements"), list):
        raise ValueError("Incomplete OpenStreetMap response")
    blocked = set()
    ways = []
    for element in payload["elements"]:
        tags = element.get("tags", {})
        if element.get("type") == "node":
            if not permitted(tags) or (tags.get("barrier") in {"wall", "fence", "block", "jersey_barrier"}
                                       and tags.get("foot") not in {"yes", "designated", "permissive"}):
                blocked.add(element["id"])
        elif element.get("type") == "way" and tags.get("highway") in HIGHWAYS and tags.get("area") != "yes":
            nodes, geometry = element.get("nodes", []), element.get("geometry", [])
            if len(nodes) != len(geometry) or len(nodes) < 2:
                raise ValueError("Incomplete OpenStreetMap way geometry")
            coordinates = [[point["lon"], point["lat"]] for point in geometry]
            if any(not math.isfinite(lon) or not math.isfinite(lat) or abs(lon)>180 or abs(lat)>90
                   for lon,lat in coordinates):
                raise ValueError("Invalid OpenStreetMap way coordinates")
            ways.append(dict(type="Feature", id=f"osm:way:{element['id']}",
                             geometry=dict(type="LineString", coordinates=coordinates),
                             properties=dict(tags=tags, nodes=nodes)))
    return dict(type="FeatureCollection", features=ways, blocked_nodes=sorted(blocked))


def load(settings, session=None, *, fetch=True, cancelled=lambda: False):
    west, south, east, north = geodata.search_bounds(settings)[2]
    bounds = [round(v, 5) for v in (south, west, north, east)]
    path = Path(settings.work_dir)/"layers"/("osm-trails-"+geodata.cache_key([1, bounds])+".json")
    try:
        cached = json.loads(path.read_text(encoding="utf-8"))
        if cached.get("type") == "FeatureCollection" and isinstance(cached.get("features"), list):
            return cached
    except (OSError, ValueError, AttributeError):
        pass
    session = session or geodata.default_session()
    result = dict(type="FeatureCollection", features=[], source=ENDPOINT,
                  attribution=ATTRIBUTION, copyright=COPYRIGHT, status="unavailable")
    if not fetch or os.environ.get("TRAIL_PLANNER_OFFLINE") or getattr(session, "offline", False) or cancelled():
        return result | {"reason": "OpenStreetMap trail data are not cached"}
    if (east-west)*(north-south) > 1:
        return result | {"reason": "Search area is too large for one OpenStreetMap request"}
    box = ",".join(map(str, bounds))
    kinds = "|".join(HIGHWAYS)
    query = (f'[out:json][timeout:18];way["highway"~"^({kinds})$"]({box})->.ways;'
             '(.ways;node(w.ways)["barrier"];node(w.ways)["access"];node(w.ways)["foot"];);out geom;')
    try:
        deadline = time.monotonic()+25.
        with session.get(ENDPOINT, params={"data": query}, timeout=(4, 22), stream=True) as response:
            response.raise_for_status()
            data = bytearray()
            for chunk in response.iter_content(chunk_size=65536):
                if cancelled():
                    return result | {"reason": "OpenStreetMap download interrupted"}
                if time.monotonic() >= deadline:
                    return result | {"reason": "OpenStreetMap download timed out"}
                data.extend(chunk)
                if len(data) > MAX_BYTES:
                    raise ValueError("OpenStreetMap response exceeds the download limit")
        result.update(decode(json.loads(data)), status="available", retrieved_at=time.time())
        geodata.atomic_json(path, result)
    except requests.Timeout:
        reason = "OpenStreetMap download timed out"
    except requests.HTTPError as exc:
        reason = f"OpenStreetMap returned HTTP {exc.response.status_code}" if exc.response is not None else "OpenStreetMap HTTP error"
    except requests.RequestException:
        reason = "Could not connect to OpenStreetMap"
    except (OSError, ValueError, KeyError, TypeError) as exc:
        reason = str(exc)
    else:
        return result
    return result | {"status": "unavailable", "reason": reason, "features": []}

