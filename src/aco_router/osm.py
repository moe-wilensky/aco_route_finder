"""OpenStreetMap pedestrian ways and their node topology, from a local Geofabrik extract.

The province extract is downloaded once (refused if larger than max_download_gb on its own), its paths and tracks
are indexed into TILE_DEG tiles under work_dir/osm, and each search reads only the tiles its bounds touch: no
per-search queries to a public server (overpass-api.de refuses automated clients). The extract's boundary polygon
(not its header box, which takes in Alberta and the US) decides whether a search area is covered.
"""
import fcntl
import json
import math
import os
from pathlib import Path
import time

import requests

from . import geodata

EXTRACT_URL = "https://download.geofabrik.de/north-america/canada/british-columbia-latest.osm.pbf"
POLY_URL = "https://download.geofabrik.de/north-america/canada/british-columbia.poly"
EXTRACT_NAME = "British Columbia (Geofabrik)"
ATTRIBUTION = "© OpenStreetMap contributors"
COPYRIGHT = "https://www.openstreetmap.org/copyright"
HIGHWAYS = ("path", "footway", "steps", "pedestrian", "track", "bridleway", "cycleway")
DENIED = {"no", "private", "closed", "restricted", "customers", "permit", "destination", "use_sidepath"}
# Node tags decode reads (access and barriers on a way).
NODE_KEYS = ("barrier", "access", "foot")
# Bump when the tile format or the selection changes, so the index is rebuilt.
INDEX_VERSION = 1
TILE_DEG = .1
CHUNK = 1 << 20
# Points per side of the search box tested against the extract boundary.
EDGE_SAMPLES = 16


def permitted(tags):
    return tags.get("foot", tags.get("access")) not in DENIED


def decode(payload):
    """Ways and blocked nodes from Overpass-style elements. Keep node IDs even when two different nodes have
    the same position."""
    if not isinstance(payload, dict) or not isinstance(payload.get("elements"), list):
        raise ValueError("Incomplete OpenStreetMap data")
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


def index_dir(settings):
    return Path(settings.work_dir)/"osm"/f"index-v{INDEX_VERSION}"


def manifest(settings):
    try:
        info = json.loads((index_dir(settings)/"manifest.json").read_text(encoding="utf-8"))
        return info if info.get("version") == INDEX_VERSION and info.get("polygon") else None
    except (OSError, ValueError):
        return None


def parse_poly(text):
    """Osmosis .poly rings as [(ring, hole)]: ring a list of [lon, lat]; sections named "!..." are holes."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    rings, i = [], 1
    while i < len(lines) and lines[i] != "END":
        hole, ring = lines[i].startswith("!"), []
        i += 1
        while i < len(lines) and lines[i] != "END":
            lon, lat = map(float, lines[i].split()[:2])
            ring.append([lon, lat])
            i += 1
        if len(ring) < 3:
            raise ValueError("Invalid OpenStreetMap extract boundary")
        rings.append((ring, hole))
        i += 1
    if not any(not hole for _, hole in rings):
        raise ValueError("Invalid OpenStreetMap extract boundary")
    return rings


def covers(rings, west, south, east, north):
    """Whether the search box lies inside the boundary, tested at EDGE_SAMPLES points along each side."""
    from .settings import point_in_polygon
    t = [k/EDGE_SAMPLES for k in range(EDGE_SAMPLES+1)]
    points = ([(west+(east-west)*f, y) for f in t for y in (south, north)] +
              [(x, south+(north-south)*f) for f in t for x in (west, east)])
    return all(sum(point_in_polygon(x, y, ring) for ring, hole in rings if not hole) >
               sum(point_in_polygon(x, y, ring) for ring, hole in rings if hole) for x, y in points)


def _tiles(west, south, east, north):
    for x in range(math.floor(west/TILE_DEG), math.floor(east/TILE_DEG)+1):
        for y in range(math.floor(south/TILE_DEG), math.floor(north/TILE_DEG)+1):
            yield x, y


def build_index(pbf, settings, polygon, cancelled=lambda: False, progress=lambda info: None):
    """Index the pedestrian ways of an .osm.pbf into tiles (each way in every tile its box touches) with the tagged
    nodes they pass through, then write the manifest last so a cut-short build is never read."""
    import osmium
    out = index_dir(settings)
    out.mkdir(parents=True, exist_ok=True)
    tagged, tiles = {}, {}
    count = ways = 0
    processor = (osmium.FileProcessor(str(pbf), osmium.osm.NODE | osmium.osm.WAY).with_locations()
                 .with_filter(osmium.filter.KeyFilter("highway", *NODE_KEYS)))
    for obj in processor:
        count += 1
        if count % 100_000 == 0:
            if cancelled():
                raise InterruptedError("OpenStreetMap index build interrupted")
            progress({"phase": f"indexing OpenStreetMap trails (once): {ways} ways"})
        tags = {t.k: t.v for t in obj.tags}
        if obj.is_node():
            if any(k in tags for k in NODE_KEYS):
                tagged[obj.id] = tags
            continue
        if tags.get("highway") not in HIGHWAYS or tags.get("area") == "yes":
            continue
        refs = [n for n in obj.nodes if n.location.valid()]
        if len(refs) != len(obj.nodes) or len(refs) < 2:
            continue
        lons, lats = [n.lon for n in refs], [n.lat for n in refs]
        box = (min(lons), min(lats), max(lons), max(lats))
        record = dict(id=obj.id, tags=tags, nodes=[n.ref for n in refs],
                      geometry=[[round(lon, 7), round(lat, 7)] for lon, lat in zip(lons, lats)], box=box,
                      tagged={str(n.ref): tagged[n.ref] for n in refs if n.ref in tagged})
        for key in _tiles(*box):
            tiles.setdefault(key, []).append(record)
        ways += 1
    for (x, y), records in tiles.items():
        if cancelled():
            raise InterruptedError("OpenStreetMap index build interrupted")
        geodata.atomic_json(out/f"{x}_{y}.json", records)
    header = osmium.io.Reader(str(pbf), osmium.osm.NOTHING).header()
    info = dict(version=INDEX_VERSION, source=EXTRACT_URL, name=EXTRACT_NAME, polygon=polygon, ways=ways,
                tiles=len(tiles), osm_timestamp=header.get("osmosis_replication_timestamp") or None, built_at=time.time())
    geodata.atomic_json(out/"manifest.json", info)
    return info


def download_extract(settings, session, cancelled=lambda: False, progress=lambda info: None):
    """Stream the extract to work_dir/osm (a .part file renamed when complete); refuse it past max_download_gb."""
    target = Path(settings.work_dir)/"osm"/"extract.osm.pbf"
    if target.exists():  # complete (renamed only when the download finished); kept until an index is built
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".part")
    limit = settings.max_download_gb*1e9
    try:
        with session.get(EXTRACT_URL, timeout=(10, 60), stream=True) as response:
            response.raise_for_status()
            size = int(response.headers.get("content-length") or 0)
            if size > limit:
                raise ValueError(f"the {EXTRACT_NAME} extract ({size/1e9:.2f} GB) exceeds max_download_gb = "
                                 f"{settings.max_download_gb:g}")
            done = 0
            with open(partial, "wb") as out:
                for chunk in response.iter_content(chunk_size=CHUNK):
                    if cancelled():
                        raise InterruptedError("OpenStreetMap download interrupted")
                    done += len(chunk)
                    if done > limit:
                        raise ValueError(f"the {EXTRACT_NAME} extract exceeds max_download_gb = {settings.max_download_gb:g}")
                    out.write(chunk)
                    if done % (64*CHUNK) < len(chunk):
                        progress({"phase": f"downloading OpenStreetMap extract (once): {done/1e6:.0f}"
                                           + (f" of {size/1e6:.0f} MB" if size else " MB")})
        os.replace(partial, target)
    finally:
        partial.unlink(missing_ok=True)
    return target


def _download_and_index(settings, session, cancelled, progress):
    """Boundary, extract and index under an exclusive lock on work_dir/osm, so concurrent searches (web job, CLI)
    neither share a partial download nor build twice; the extract is deleted only once the manifest is written."""
    folder = Path(settings.work_dir)/"osm"
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder/".lock", "w") as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if cancelled():
                    raise InterruptedError("OpenStreetMap download interrupted")
                progress({"phase": "waiting for another search to finish the OpenStreetMap extract"})
                time.sleep(1)
        info = manifest(settings)
        if info is not None:
            return info
        with session.get(POLY_URL, timeout=(10, 60)) as response:
            response.raise_for_status()
            polygon = parse_poly(response.text)
        pbf = download_extract(settings, session, cancelled, progress)
        info = build_index(pbf, settings, polygon, cancelled, progress)
        pbf.unlink(missing_ok=True)  # the tiles hold everything a search reads
        return info


def load(settings, session=None, *, fetch=True, clip=False, cancelled=lambda: False, progress=lambda info: None):
    """The indexed trails of the search area. An area reaching beyond the extract's boundary is unavailable, or
    with clip (a caller that itself excludes what lies outside, as least_effort does) holds the trails inside."""
    west, south, east, north = geodata.search_bounds(settings)[2]
    result = dict(type="FeatureCollection", features=[], source=EXTRACT_URL,
                  attribution=ATTRIBUTION, copyright=COPYRIGHT, status="unavailable")
    info = manifest(settings)
    if info is None:
        session = session or geodata.default_session()
        if not fetch or os.environ.get("TRAIL_PLANNER_OFFLINE") or getattr(session, "offline", False) or cancelled():
            return result | {"reason": "the OpenStreetMap extract has not been downloaded"}
        try:
            import osmium  # noqa: F401  (checked before a 1.25 GB download)
        except ImportError:
            return result | {"reason": "the osmium package is not installed"}
        try:
            info = _download_and_index(settings, session, cancelled, progress)
        except InterruptedError as exc:
            return result | {"reason": str(exc)}
        except requests.Timeout:
            return result | {"reason": "OpenStreetMap extract download timed out"}
        except requests.HTTPError as exc:
            return result | {"reason": f"OpenStreetMap extract download returned HTTP {exc.response.status_code}"
                             if exc.response is not None else "OpenStreetMap extract download failed"}
        except requests.RequestException:
            return result | {"reason": "Could not connect to the OpenStreetMap extract server"}
        except MemoryError:
            return result | {"reason": "not enough memory to index the OpenStreetMap extract"}
        except (OSError, ValueError, RuntimeError) as exc:
            return result | {"reason": str(exc)}
    if not clip and not covers(info["polygon"], west, south, east, north):
        return result | {"reason": f"the search area extends beyond the {info['name']} extract"}
    elements, seen = [], set()
    for x, y in _tiles(west, south, east, north):
        if cancelled():
            return result | {"reason": "OpenStreetMap trail loading interrupted"}
        try:
            records = json.loads((index_dir(settings)/f"{x}_{y}.json").read_text(encoding="utf-8"))
        except FileNotFoundError:
            continue
        for r in records:
            a, b, c, d = r["box"]
            if r["id"] in seen or c < west or a > east or d < south or b > north:
                continue
            seen.add(r["id"])
            elements.extend(dict(type="node", id=int(k), tags=v) for k, v in r["tagged"].items())
            elements.append(dict(type="way", id=r["id"], nodes=r["nodes"], tags=r["tags"],
                                 geometry=[dict(lon=lon, lat=lat) for lon, lat in r["geometry"]]))
    try:
        return result | decode(dict(elements=elements)) | dict(status="available", retrieved_at=info["built_at"],
                                                               osm_timestamp=info.get("osm_timestamp"))
    except ValueError as exc:
        return result | {"reason": str(exc)}
