"""OpenStreetMap vehicle attributes for the least-effort engine, from the Geofabrik British Columbia extract.

`aco_router.osm` indexes pedestrian ways and deletes the extract; this index keeps what a driver needs and
keeps the extract (`work_dir/osm/extract.osm.pbf`, downloaded by `aco_router.osm.download_extract` under the
same lock, refused past max_download_gb):

- drivable ways (`DRIVABLE` highway values, not area=yes) with the tags `vehicle.transfer_osm` reads (`WAY_KEYS`)
  and the barrier nodes on them (`BARRIER_KEYS`);
- documented parking: amenity=parking nodes and closed ways (their centroid), not access private or no.
  Multipolygon relations are not read;
- bridges: ways of any highway value (footways too, not proposed ones) with a bridge tag, the evidence for the water
  crossings of mapped lines (`water`);
- cliffs: natural=cliff ways, barriers off the mapped lines.

Ways go into every `TILE_DEG` tile their box touches, parking points into the tile holding them, under
`<work_dir>/least-effort/osm/vehicle-v{INDEX_VERSION}/`; the manifest (with the extract's boundary polygon,
`aco_router.osm.POLY_URL`) is written last, so a build cut short is never read. `load` reads the tiles a box
touches. The boundary polygon (`boundary`) stands for British Columbia's and is the edge of what journeys
consider: `least_effort.geodata` excludes terrain, paths and roads outside it, so a box reaching beyond it is
still complete.

OSM geometry never becomes a road: `least_effort.geodata` projects these records into `vehicle.OsmData`, and
`vehicle.build` moves their attributes onto Digital Road Atlas lines.
"""
import fcntl
import json
import math
import os
import time
from pathlib import Path

INDEX_VERSION = 2
TILE_DEG = .1
DRIVABLE = ("motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential", "living_street",
            "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link", "service", "track",
            "road")
# ford is kept but not used: a mapped ford on a road is treated like any other crossing (the user's decision, 2026-12-17).
WAY_KEYS = ("highway", "oneway", "junction", "access", "motor_vehicle", "4wd_only", "bridge", "tunnel", "ford")
PROPOSED = ("proposed", "construction")  # highway values of ways that are not there yet
LINES = ("bridges", "cliffs")  # records kept as geometry only
BARRIER_KEYS = ("barrier", "access", "motor_vehicle", "locked")
PARKING_DENIED = {"private", "no"}


def index_dir(settings):
    return Path(settings.work_dir) / "least-effort" / "osm" / f"vehicle-v{INDEX_VERSION}"


def manifest(settings):
    try:
        info = json.loads((index_dir(settings) / "manifest.json").read_text(encoding="utf-8"))
        return info if info.get("version") == INDEX_VERSION and info.get("polygon") else None
    except (OSError, ValueError):
        return None


def boundary(settings):
    """The extract's boundary polygon ([ring, hole] pairs, WGS84) from this index or aco_router's trail index;
    None before either was built."""
    from aco_router import osm
    info = manifest(settings) or osm.manifest(settings)
    return info["polygon"] if info else None


def tiles(west, south, east, north):
    for x in range(math.floor(west / TILE_DEG), math.floor(east / TILE_DEG) + 1):
        for y in range(math.floor(south / TILE_DEG), math.floor(north / TILE_DEG) + 1):
            yield x, y


def _centroid(ring):
    """Area centroid of a closed [lon, lat] ring (planar; parking lots are small), its vertices' mean when flat.
    Computed relative to the first vertex: products of whole degrees would cancel a small lot's area away."""
    ox, oy = ring[0]
    a = cx = cy = 0.
    for (x0, y0), (x1, y1) in zip(ring, ring[1:]):
        x0, y0, x1, y1 = x0 - ox, y0 - oy, x1 - ox, y1 - oy
        cross = x0 * y1 - x1 * y0
        a += cross
        cx += (x0 + x1) * cross
        cy += (y0 + y1) * cross
    if abs(a) < 1e-18:
        points = ring[:-1] or ring
        return sum(p[0] for p in points) / len(points), sum(p[1] for p in points) / len(points)
    return ox + cx / (3 * a), oy + cy / (3 * a)


def _lines(tags):
    """Which LINES a way belongs to."""
    if tags.get("bridge", "no") != "no" and tags.get("highway", PROPOSED[0]) not in PROPOSED:
        yield "bridges"
    if tags.get("natural") == "cliff":
        yield "cliffs"


def _parking(tags):
    return tags.get("amenity") == "parking" and tags.get("access") not in PARKING_DENIED


def build_index(pbf, settings, polygon, cancelled=lambda: False, progress=lambda info: None):
    """Index an .osm.pbf (or .osm) file: drivable ways with their barrier nodes, parking points, bridges and cliffs
    into tiles, then the manifest. Returns the manifest."""
    import osmium

    from aco_router import geodata
    out = index_dir(settings)
    out.mkdir(parents=True, exist_ok=True)
    barriers, tiled = {}, {}
    count = ways = parking = 0
    lines = dict.fromkeys(LINES, 0)

    def tile(key):
        return tiled.setdefault(key, {"ways": [], "parking": []} | {name: [] for name in LINES})

    def park(object_id, lon, lat):
        nonlocal parking
        tile((math.floor(lon / TILE_DEG), math.floor(lat / TILE_DEG)))["parking"].append(
            [object_id, round(lon, 7), round(lat, 7)])
        parking += 1

    processor = (osmium.FileProcessor(str(pbf), osmium.osm.NODE | osmium.osm.WAY).with_locations()
                 .with_filter(osmium.filter.KeyFilter("highway", "barrier", "amenity", "natural")))
    for obj in processor:
        count += 1
        if count % 100_000 == 0:
            if cancelled():
                raise InterruptedError("OpenStreetMap vehicle index build interrupted")
            progress({"phase": f"indexing OpenStreetMap roads (once): {ways} ways, {parking} parking"})
        tags = {t.k: t.v for t in obj.tags}
        if obj.is_node():
            if not obj.location.valid():
                continue
            if "barrier" in tags:
                barriers[obj.id] = [round(obj.location.lon, 7), round(obj.location.lat, 7),
                                    {k: tags[k] for k in BARRIER_KEYS if k in tags}]
            if _parking(tags):
                park(f"node/{obj.id}", obj.location.lon, obj.location.lat)
            continue
        refs = [n for n in obj.nodes if n.location.valid()]
        if len(refs) != len(obj.nodes) or len(refs) < 2:
            continue
        geometry = [[round(n.lon, 7), round(n.lat, 7)] for n in refs]
        if _parking(tags) and refs[0].ref == refs[-1].ref and len(refs) >= 4:
            park(f"way/{obj.id}", *_centroid(geometry))
        lons, lats = [g[0] for g in geometry], [g[1] for g in geometry]
        box = (min(lons), min(lats), max(lons), max(lats))
        for name in _lines(tags):
            for key in tiles(*box):
                tile(key)[name].append({"id": obj.id, "geometry": geometry, "box": box})
            lines[name] += 1
        if tags.get("highway") not in DRIVABLE or tags.get("area") == "yes":
            continue
        record = {"id": obj.id, "tags": {k: tags[k] for k in WAY_KEYS if k in tags}, "geometry": geometry, "box": box,
                  "barriers": [[n.ref] + barriers[n.ref] for n in refs if n.ref in barriers]}
        for key in tiles(*box):
            tile(key)["ways"].append(record)
        ways += 1
    for (x, y), records in tiled.items():
        if cancelled():
            raise InterruptedError("OpenStreetMap vehicle index build interrupted")
        geodata.atomic_json(out / f"{x}_{y}.json", records)
    header = osmium.io.Reader(str(pbf), osmium.osm.NOTHING).header()
    from aco_router import osm
    info = {"version": INDEX_VERSION, "source": osm.EXTRACT_URL, "name": osm.EXTRACT_NAME, "polygon": polygon,
            "ways": ways, "parking": parking, **lines, "tiles": len(tiled),
            "osm_timestamp": header.get("osmosis_replication_timestamp") or None, "built_at": time.time()}
    geodata.atomic_json(out / "manifest.json", info)
    return info


def ensure_index(settings, session=None, cancelled=lambda: False, progress=lambda info: None):
    """The manifest, building the index first when there is none: the boundary polygon, the extract
    (aco_router.osm.download_extract, kept) and build_index, under the lock aco_router.osm takes on
    work_dir/osm (one download, one build at a time)."""
    from aco_router import geodata, osm
    session = session or geodata.default_session()
    folder = Path(settings.work_dir) / "osm"
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / ".lock", "w") as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if cancelled():
                    raise InterruptedError("OpenStreetMap download interrupted") from None
                progress({"phase": "waiting for another search to finish the OpenStreetMap extract"})
                time.sleep(1)
        info = manifest(settings)
        if info is not None:
            return info
        with session.get(osm.POLY_URL, timeout=(10, 60)) as response:
            response.raise_for_status()
            polygon = osm.parse_poly(response.text)
        pbf = osm.download_extract(settings, session, cancelled, progress)
        return build_index(pbf, settings, polygon, cancelled, progress)


def load(settings, bounds, session=None, *, fetch=True, cancelled=lambda: False, progress=lambda info: None):
    """The indexed records within WGS84 `bounds` (west, south, east, north): {status, reason, ways (id, tags,
    geometry [[lon, lat]], barriers [[node id, lon, lat, tags]]), parking ([[lon, lat]]), bridges and cliffs (a
    [[lon, lat]] geometry each), osm_timestamp, built_at}. Bounds reaching beyond the extract's boundary are no gap: journeys do not go there (`boundary`).
    Without an index: built first when fetch and online (ensure_index), else unavailable."""
    import requests

    from aco_router import geodata, osm
    west, south, east, north = bounds
    result = {"status": "unavailable", "source": osm.EXTRACT_URL, "attribution": osm.ATTRIBUTION, "ways": [],
              "parking": [], **{name: [] for name in LINES}}
    info = manifest(settings)
    if info is None:
        session = session or geodata.default_session()
        if not fetch or os.environ.get("TRAIL_PLANNER_OFFLINE") or getattr(session, "offline", False) or cancelled():
            return result | {"reason": "the OpenStreetMap vehicle index has not been built"}
        try:
            import osmium  # noqa: F401  (checked before a 1.25 GB download)
        except ImportError:
            return result | {"reason": "the osmium package is not installed"}
        try:
            info = ensure_index(settings, session, cancelled, progress)
        except InterruptedError as exc:
            return result | {"reason": str(exc)}
        except requests.HTTPError as exc:
            return result | {"reason": f"OpenStreetMap extract download returned HTTP {exc.response.status_code}"
                             if exc.response is not None else "OpenStreetMap extract download failed"}
        except requests.RequestException as exc:
            return result | {"reason": f"Could not download the OpenStreetMap extract: {type(exc).__name__}"}
        except MemoryError:
            return result | {"reason": "not enough memory to index the OpenStreetMap extract"}
        except (OSError, ValueError, RuntimeError) as exc:
            return result | {"reason": str(exc)}
    ways, parking, seen = [], [], set()
    lines = {name: {} for name in LINES}
    for x, y in tiles(west, south, east, north):
        if cancelled():
            return result | {"reason": "OpenStreetMap road loading interrupted"}
        try:
            records = json.loads((index_dir(settings) / f"{x}_{y}.json").read_text(encoding="utf-8"))
        except FileNotFoundError:
            continue
        for r in records["ways"]:
            a, b, c, d = r["box"]
            if r["id"] in seen or c < west or a > east or d < south or b > north:
                continue
            seen.add(r["id"])
            ways.append({k: r[k] for k in ("id", "tags", "geometry", "barriers")})
        parking += [[lon, lat] for _, lon, lat in records["parking"] if west <= lon <= east and south <= lat <= north]
        for name, kept in lines.items():
            for r in records[name]:
                a, b, c, d = r["box"]
                if not (c < west or a > east or d < south or b > north):
                    kept[r["id"]] = r["geometry"]
    return result | {"status": "available", "reason": None, "ways": ways, "parking": parking,
                     **{name: list(kept.values()) for name, kept in lines.items()},
                     "osm_timestamp": info.get("osm_timestamp"), "built_at": info["built_at"]}
