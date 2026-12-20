"""Terrain for the least-effort engine from `aco_router`'s data (the only place that reads it).

`prepare_grid` builds a `TerrainGrid` on local data only: elevation from `aco_router.geodata.prepare_dem`
(cached DEM tiles, LiDAR mosaicked in), and as BARRIER the mapped water that stops a walker (`water.Water` on the
cached BC lakes, rivers and streams, `load_layers(fetch=False)`), mapped cliffs (the OpenStreetMap vehicle index) and
cells outside a `search_polygon` or beyond British Columbia's boundary (`osm_vehicle.boundary`, once an
OpenStreetMap index gives it). When a water layer is not cached, every cell that is not a barrier is UNKNOWN:
passable, but not confirmed open.

Grid coordinates are metres of the projected CRS `aco_router` picks for the endpoints (`_metric_crs`,
UTM by default). Steps are measured in those metres; ground metres differ by the CRS scale factor
(`grid_scale_factor`, within 0.1% near a UTM zone's central meridian), recorded but not applied.

Grids are cached as `.npz` under `<work_dir>/least-effort/terrain/<key>/`, keyed by the DEM's cache
key (its sources, bounds, CRS, resolution, mosaic version), the water layers and threshold used, the
OpenStreetMap vehicle index, the polygon and TERRAIN_VERSION.

`prepare_network` builds the pedestrian `Network` on such a grid (`least_effort.network.build`) from the
cached BC Digital Road Atlas layer (`load_layers(fetch=False)["roads"]`) and the indexed OpenStreetMap
extract (`osm.load(fetch=False)`, ways `osm.permitted` allows), cached as `.npz` under
`<work_dir>/least-effort/network/<key>/`, keyed by the grid's key, the sources' area, the polygon, the road
layer, the OSM index (or why it is unavailable), grade_smoothing_m, the [water] settings and NETWORK_VERSION. Surface factors are
not in the key: edges store their class. Edges in cells outside a `search_polygon` or British Columbia are dropped.

Journeys (3c): `road_tiles` reads the Digital Road Atlas in 10 km tiles (fetched when missing and online),
`prepare_vehicle_network` builds the `VehicleNetwork` over a road area from those tiles and the OSM vehicle
index (`osm_vehicle`), cached under `<work_dir>/least-effort/vehicle/<key>/`, and `journey` runs
`engine.journey`, growing the walk grid and the road area while a cheaper journey outside them cannot be ruled out.
"""
import dataclasses
import json
import math
import os
import time
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np

from .contract import BARRIER, OPEN, UNKNOWN, TerrainGrid, WaterLayers
from .exclusions import Exclusions
from .settings import Water as WaterSettings

REDUCED_BUDGET_BYTES = 16 * 2**30  # planning budget of a reduced journey's fine backing grid, at 64 B a cell
TERRAIN_VERSION = 3
# Bump when network.build or the classification changes, so cached networks are rebuilt.
NETWORK_VERSION = 5  # 5: lines cut where they cross the outline of water that stops a walker (A2)
WATER = ("lakes", "rivers", "streams")
KNOWN = ("available", "stale")  # stale: cached copy kept after a failed refresh


def _water(layers):
    """Status per water layer and whether all of them are known."""
    status = {name: layers.get(name, {}).get("status", "unavailable") for name in WATER}
    return status, all(s in KNOWN for s in status.values())


def _layer_key(layer):
    features = layer.get("features") or []
    key = [layer.get("status"), layer.get("layer"), layer.get("retrieved_at"), len(features)]
    return key + [layer["tiles_key"]] if "tiles_key" in layer else key  # road_tiles: every tile's key


def _index_key(settings):
    """The OpenStreetMap vehicle index a cached build rests on: its version and times, None without one."""
    from . import osm_vehicle
    info = osm_vehicle.manifest(settings)
    return info and [info["version"], info.get("osm_timestamp"), info["built_at"]]


def _index_lines(settings, crs, box, names):
    """(status, {name: shapely lines in crs}) of osm_vehicle.LINES records within `box`, from the index on disk."""
    import shapely
    from pyproj import Transformer
    from rasterio.warp import transform_bounds

    from . import osm_vehicle
    records = osm_vehicle.load(settings, transform_bounds(crs, 4326, *box, densify_pts=21), fetch=False)
    project = Transformer.from_crs(4326, crs, always_xy=True).transform
    return records["status"], {name: [shapely.LineString(np.column_stack(project(*np.asarray(line, float).T)))
                                      for line in records[name]] for name in names}


def water_layers(settings, crs, box, layers=None):
    """contract.WaterLayers for `settings`' area from the caches, in crs: the BC layers (layers: load_layers'
    result when at hand) and the OpenStreetMap bridges within `box`."""
    import shapely
    from aco_router import geodata
    from pyproj import Transformer
    layers = layers or geodata.load_layers(settings, fetch=False, names=WATER)
    project = Transformer.from_crs(4326, crs, always_xy=True).transform
    found = {name: [] for name in WATER}
    names, magnitudes = {name: [] for name in WATER}, []
    for name in WATER:
        for feature in layers.get(name, {}).get("features") or []:
            if not feature.get("geometry"):
                continue
            shape = shapely.force_2d(shapely.geometry.shape(feature["geometry"]))
            shape = shapely.transform(shape, lambda xy: np.column_stack(project(*xy.T)))
            if name != "streams":  # polygons only: make_valid may leave lines beside them
                parts = shapely.get_parts(shapely.get_parts(shapely.make_valid(shape)))
                shape = shapely.MultiPolygon([p for p in parts if p.geom_type == "Polygon"])
            if shape.is_empty:
                continue
            props = feature.get("properties") or {}
            found[name].append(shape)
            names[name].append(props.get("GNIS_NAME") or props.get("GNIS_NAME_1"))
            if name == "streams":
                magnitude = props.get("STREAM_MAGNITUDE")
                magnitudes.append(float("nan") if magnitude is None else float(magnitude))
    _, lines = _index_lines(settings, crs, box, ["bridges"])
    return WaterLayers(found["lakes"], found["rivers"], found["streams"], magnitudes, lines["bridges"], names)


def _region(rings):
    """Use the same even-odd rule as _inside, including holes and islands."""
    import shapely
    region = shapely.Polygon()
    for ring, _ in rings:
        region = region.symmetric_difference(shapely.make_valid(shapely.Polygon(ring)))
    shapely.prepare(region)
    return region


def _beyond(settings, crs, box):
    """The BC boundary (osm_vehicle.boundary) when `box` (in crs) reaches beyond it, else None (also when no
    index gives a boundary yet)."""
    from shapely import box as rectangle
    from rasterio.warp import transform_bounds

    from . import osm_vehicle
    rings = osm_vehicle.boundary(settings)
    if not rings:
        return None
    bounds = rectangle(*transform_bounds(crs, 4326, *box, densify_pts=21))
    return None if _region(rings).covers(bounds) else rings


def _inside(rings, lon, lat):
    """Which WGS84 points lie inside the boundary's rings (even-odd, its sides straight in lon/lat)."""
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    inside = np.zeros(lon.shape, bool)
    if not lat.size:
        return inside
    south, north = lat.min(), lat.max()
    for ring, _ in rings:  # a hole's crossings cancel its outer ring's
        for (x1, y1), (x2, y2) in zip(ring, [*ring[1:], ring[0]]):
            if y1 != y2 and max(y1, y2) > south and min(y1, y2) <= north:  # else no point's parallel meets the side
                inside ^= ((y1 > lat) != (y2 > lat)) & (lon < x1 + (lat - y1) * (x2 - x1) / (y2 - y1))
    return inside


def _apart(rings, crs, box):
    """Whether `box` (in crs) lies wholly outside the boundary: no side of the boundary meets its outline, a
    corner is outside and it does not hold the whole boundary."""
    from pyproj import Transformer
    west, south, east, north = box
    t = np.linspace(0, 1, 21)[:-1]  # the box's sides bend in lon/lat
    corners = np.array([(west, south), (east, south), (east, north), (west, north)], float)
    outline = np.concatenate([p + t[:, None] * (q - p) for p, q in zip(corners, np.roll(corners, -1, axis=0))])
    p = np.column_stack(Transformer.from_crs(crs, 4326, always_xy=True).transform(*outline.T))
    q = np.roll(p, -1, axis=0)

    def side(a, b, c):  # which side of a -> b c lies on
        return np.sign((b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0]))
    for ring, _ in rings:
        a = np.asarray(ring, float)[:, None]
        b = np.roll(a, -1, axis=0)
        apart_sides = (np.maximum(a, b) < np.minimum(p, q)) | (np.minimum(a, b) > np.maximum(p, q))
        if ((side(a, b, p) * side(a, b, q) <= 0) & (side(p, q, a) * side(p, q, b) <= 0)
                & ~apart_sides.any(axis=-1) & (a != b).any(axis=-1)).any():
            return False
    x, y = Transformer.from_crs(4326, crs, always_xy=True).transform(*rings[0][0][0])
    return not (_inside(rings, p[:1, 0], p[:1, 1])[0] or (west <= x <= east and south <= y <= north))


def _outside(settings, crs, cell_m, origin, shape, rings):
    """Cells (centres) outside the drawn search_polygon or, with `rings` (_beyond), outside British Columbia;
    None when neither applies. origin: the grid's north-west corner (x, y)."""
    from aco_router import geodata
    outside = None
    if settings.search_polygon:
        metadata = {"crs": crs, "transform": [cell_m, 0., origin[0], 0., -cell_m, origin[1]]}
        outside = ~geodata.polygon_mask(settings.search_polygon, metadata, shape)
    if rings:
        from pyproj import Transformer
        x, y = np.meshgrid(origin[0] + (np.arange(shape[1]) + .5) * cell_m,
                           origin[1] - (np.arange(shape[0]) + .5) * cell_m)
        beyond = ~_inside(rings, *Transformer.from_crs(crs, 4326, always_xy=True).transform(x, y))
        outside = beyond if outside is None else outside | beyond
    return outside


def prepare_grid(settings, resolution_m, layer_settings=None, *, water_settings=None, rebuild=False, tiles=None):
    """(TerrainGrid, info) for an `aco_router` Settings (endpoints, buffer or bounds) at resolution_m.

    Water layers are looked up in the cache for layer_settings' area (default: settings'). The cache is
    keyed by the area a search fetched them for; `aco_router` fetches with an "auto" buffer at its cap
    and then widens the grid by less than a cell (`geodata.aligned_buffer`), so re-using a saved run's
    grid takes the run's own (auto) settings here. water_settings: settings.Water (default: its defaults).

    info: `endpoints` (source and goal cells), `crs`, `grid_scale_factor`, `lidar_share` (cells from
    LiDAR tiers), `valid_fraction`, `water` (status per layer), `water_known`, `rivers_unsized`
    (river polygons are closed only because the streams, which give their size, were not loaded), `cliffs` (the
    vehicle index's status: without it no cliff is a barrier), `barrier_cells`, `unknown_cells`, `dem_cache_key`,
    `cache_key`, `cache_hit`, `fixed_area` (a search_polygon or bounds set the area: engine.walk's fixed_area), `boundary_clipped` (the grid reaches beyond British Columbia,
    whose outside is BARRIER).
    """
    from aco_router import geodata
    from rasterio import Affine
    from rasterio.features import rasterize

    from .water import Water
    settings = replace(settings, resolution_m=float(resolution_m))
    water_settings = water_settings or WaterSettings()
    dem, metadata, endpoints, source = geodata.prepare_dem(settings)
    if tiles is not None:
        tiles["dem"] = [Path(s["path"]).name for s in metadata["sources"]]
        tiles["dem_tiers"] = [{key: tier[key] for key in ("index", "native_m", "lidar")}
                              for tier in metadata["tiers"]]
    layers = geodata.load_layers(layer_settings or settings, fetch=False)
    water, known = _water(layers)
    transform, shape = Affine(*metadata["transform"]), np.shape(dem)
    box = (transform.c, transform.f - shape[0] * float(resolution_m), transform.c + shape[1] * float(resolution_m), transform.f)
    rings = _beyond(settings, metadata["crs"], box)
    key = geodata.cache_key([metadata["cache_key"], float(resolution_m), [_layer_key(layers.get(n, {})) for n in WATER],
                             settings.search_polygon, TERRAIN_VERSION, water_settings.max_foot_magnitude,
                             _index_key(settings)] + ([rings] if rings else []))
    root = Path(settings.work_dir) / "least-effort" / "terrain" / key
    hit = not rebuild and (root / "grid.npz").exists() and (root / "info.json").exists()
    if hit:
        grid = TerrainGrid.load(root / "grid.npz")
        info = json.loads((root / "info.json").read_text())
    else:
        elevation = np.array(dem, np.float32)
        stops = Water(water_layers(layer_settings or settings, metadata["crs"], box, layers), water_settings)
        blocked = stops.blocked_cells(elevation.shape, float(resolution_m), transform.c, transform.f)
        cliffs, lines = _index_lines(settings, metadata["crs"], box, ["cliffs"])
        if lines["cliffs"]:
            blocked |= rasterize(lines["cliffs"], out_shape=elevation.shape, transform=transform, all_touched=True,
                                 dtype="uint8").astype(bool)
        outside = _outside(settings, metadata["crs"], float(resolution_m), (transform.c, transform.f), shape, rings)
        if outside is not None:
            blocked |= outside
        mask = np.where(blocked, BARRIER, OPEN if known else UNKNOWN).astype(np.uint8)
        grid = TerrainGrid(elevation, mask, float(resolution_m), transform.c, transform.f, metadata["crs"])
        flags = np.array([t["lidar"] for t in metadata["tiers"]] + [False])
        info = {"crs": metadata["crs"], "shape": list(elevation.shape), "resolution_m": float(resolution_m),
                "grid_scale_factor": metadata["grid_scale_factor"],
                "lidar_share": float(flags[np.asarray(source)].mean()),
                "valid_fraction": float(np.isfinite(elevation).mean()), "water": water, "water_known": known,
                "rivers_unsized": water["streams"] not in KNOWN and any(w["water"] == "river" for w in stops.items),
                "cliffs": cliffs, "barrier_cells": int(blocked.sum()), "unknown_cells": int((mask == UNKNOWN).sum()),
                "dem_cache_key": metadata["cache_key"], "cache_key": key, "terrain_version": TERRAIN_VERSION}
        root.mkdir(parents=True, exist_ok=True)
        grid.save(root / "grid.npz")
        geodata.atomic_json(root / "info.json", info)
    return grid, info | {"endpoints": [tuple(map(int, cell)) for cell in endpoints], "cache_hit": hit,
                         "fixed_area": bool(settings.search_polygon or settings.bounds),
                         "boundary_clipped": bool(rings)}


def _network_lines(roads, trails, crs):
    """network.Line objects (in crs) of the walkable DRA lines and OSM ways; with the count used per source."""
    from pyproj import Transformer

    from aco_router import osm
    from aco_router.road_walking import attributes, lines

    from . import network
    from .vehicle import classify_dra_vehicle
    found = []  # (source_id, lon/lat coordinates, classification and whether a car may use it, node ids)
    for props, coords in lines(roads.get("features") or []):
        kind = network.classify_dra(*attributes(props), props.get("ACCESS"))
        line_id = str(props.get("DIGITAL_ROAD_ATLAS_LINE_ID") or "")
        if kind and line_id:
            drivable = classify_dra_vehicle(*attributes(props), props.get("ACCESS")) is not None
            found.append((f"dra:{line_id}", coords, (*kind, drivable), None))
    dra = len(found)
    for feature in trails.get("features") or []:
        props = feature.get("properties") or {}
        tags = props.get("tags") or {}
        coords = np.asarray((feature.get("geometry") or {}).get("coordinates") or [], float)
        kind = network.classify_osm(tags) if osm.permitted(tags) else None
        if kind and coords.ndim == 2 and len(coords) >= 2 and len(props.get("nodes") or []) == len(coords):
            # A track counts as a drivable road (the user's decision, 2026-12-17).
            found.append((str(feature.get("id")), coords[:, :2], (*kind, tags.get("highway") == "track"), list(props["nodes"])))
    if not found:
        return [], {"dra": 0, "osm": 0}
    points = np.concatenate([coords for _, coords, _, _ in found])
    x, y = Transformer.from_crs(4326, crs, always_xy=True).transform(points[:, 0], points[:, 1])
    xy = np.column_stack([x, y])
    out, at = [], 0
    for source_id, coords, (surface, bridge, tunnel, drivable), ids in found:
        out.append(network.Line(source_id, xy[at:at + len(coords)], surface, bridge, tunnel, ids, drivable))
        at += len(coords)
    return out, {"dra": dra, "osm": len(found) - dra}


def water_evidence(settings, grid, layer_settings=None, roads=None):
    """(WaterLayers, {source id: (mapped as a bridge or tunnel, drivable)}) of the cached sources a grid and its
    network were built from (arguments as prepare_network's): what validation.replay_water checks a route against."""
    from aco_router import geodata, osm
    from aco_router.road_walking import attributes
    from aco_router.road_walking import lines as road_lines

    from .vehicle import classify_dra_vehicle
    area = layer_settings or settings
    if roads is None:
        roads = geodata.load_layers(area, fetch=False, names=("roads",)).get("roads", {})
    lines, _ = _network_lines(roads, osm.load(area, fetch=False, clip=True), grid.crs)
    kinds = {line.source_id: (line.special, line.drivable) for line in lines}
    for props, _ in road_lines(roads.get("features") or []):  # roads only a car may use (ramps)
        kind = classify_dra_vehicle(*attributes(props), props.get("ACCESS"))
        if kind is not None:
            kinds.setdefault(f"dra:{props.get('DIGITAL_ROAD_ATLAS_LINE_ID')}", (kind.bridge or kind.tunnel, True))
    return water_layers(area, grid.crs, grid_box(grid)), kinds


def prepare_network(settings, grid, grid_info, network_settings, layer_settings=None, rebuild=False, roads=None,
                    water_settings=None, exclusions=None):
    """(Network, info) of the mapped roads and trails on a grid from prepare_grid (grid_info: its info).

    Sources are read for layer_settings' area (default: settings'), as prepare_grid reads water; roads: the
    Digital Road Atlas layer to use instead of the cached one for that area (journeys: road_tiles over the grid).
    rebuild: build from the sources even when the network is cached (the cached copy is replaced).
    water_settings: settings.Water (default: its defaults), as given to prepare_grid. exclusions:
    exclusions.Exclusions in the grid's CRS (lines cut at their outlines, A3). info: `network.info` counts
    plus `sources` (`dra`, `osm`: status, reason, retrieved_at / osm_timestamp, features, used; `osm_bridges`
    only when they are missing and a line was dropped at water they might have opened), `complete` (every source in
    it loaded), `water` (what the lines' water crossings are: network._judged; `bridges_loaded`), `grade_smoothing_m`,
    `cache_key`, `cache_hit`.
    """
    from aco_router import geodata, osm

    from . import network, osm_vehicle
    from .contract import Network
    from .water import Water
    water_settings = water_settings or WaterSettings()
    area = layer_settings or settings
    if roads is None:
        roads = geodata.load_layers(area, fetch=False).get("roads", {})
    trails = osm.load(area, fetch=False, clip=True)  # beyond the boundary: excluded below, as in prepare_grid
    sources = {"dra": {"status": roads.get("status", "unavailable"), "reason": roads.get("reason"),
                       "retrieved_at": roads.get("retrieved_at"), "features": len(roads.get("features") or [])},
               "osm": {"status": trails.get("status", "unavailable"), "reason": trails.get("reason"),
                       "osm_timestamp": trails.get("osm_timestamp"), "features": len(trails.get("features") or [])}}
    smoothing = float(network_settings.grade_smoothing_m)
    key = geodata.cache_key([grid_info["cache_key"], geodata.search_bounds(area)[2], settings.search_polygon, _layer_key(roads),
                             [trails.get("status"), trails.get("reason"), trails.get("retrieved_at"),
                              trails.get("osm_timestamp"), osm.INDEX_VERSION], smoothing, NETWORK_VERSION,
                             dataclasses.asdict(water_settings)]  # grid_info's key holds the layers and the index
                            + ([exclusions.rings] if exclusions else []))
    root = Path(settings.work_dir) / "least-effort" / "network" / key
    hit = not rebuild and (root / "network.npz").exists() and (root / "info.json").exists()
    if hit:
        return Network.load(root / "network.npz"), json.loads((root / "info.json").read_text()) | {"cache_hit": True}
    lines, used = _network_lines(roads, trails, grid.crs)
    outside = _outside(settings, grid.crs, grid.cell_m, (grid.origin_x, grid.origin_y), grid.shape,
                       _beyond(settings, grid.crs, grid_box(grid)))
    found = {}
    built = network.build(lines, grid, smoothing, trails.get("blocked_nodes") or (), outside,
                          Water(water_layers(area, grid.crs, grid_box(grid)), water_settings), found, exclusions)
    for name in sources:
        sources[name]["used"] = used[name]
    found["bridges_loaded"] = osm_vehicle.manifest(settings) is not None
    if found["blocked"] and not found["bridges_loaded"]:
        sources["osm_bridges"] = {"status": "unavailable", "reason": "the OpenStreetMap vehicle index has not been built"}
    info = network.info(built) | {"water": found,
        "sources": sources, "complete": all(v["status"] in KNOWN for v in sources.values()),
        "grade_smoothing_m": smoothing, "cache_key": key, "network_version": NETWORK_VERSION}
    root.mkdir(parents=True, exist_ok=True)
    built.save(root / "network.npz")
    geodata.atomic_json(root / "info.json", info)
    return built, info | {"cache_hit": False}


# --- Journeys (3c): roads by tile, the vehicle network, area growth ---

# Bump when vehicle.build or the vehicle classification changes, so cached vehicle networks are rebuilt.
VEHICLE_VERSION = 6  # 6: roads cut at the outline of water that stops a walker (A2). Also bump it when vehicle.attach
# changes: its output is cached beside the vehicle network (E1)
ROAD_TILE_M = 10_000.  # aco_router.geodata.road_tiles' tiles in the search CRS (the same cached layers)
ROAD_SPLIT_DEPTH = 4  # a tile past the WFS feature limit is split in four, this many times at most


def grid_box(grid):
    """(xmin, ymin, xmax, ymax) of the grid in its CRS."""
    rows, cols = grid.shape
    return (grid.origin_x, grid.origin_y - rows * grid.cell_m, grid.origin_x + cols * grid.cell_m, grid.origin_y)


def road_area(grid, margin_m, origin=None, reach_m=0.):
    """The road area: the grid's box grown by margin_m, but not beyond reach_m (the drive's distance cap; 0: none)
    of `origin` (x, y) on any side, and never smaller than the grid's box."""
    west, south, east, north = grid_box(grid)
    box = [west - margin_m, south - margin_m, east + margin_m, north + margin_m]
    if reach_m > 0 and origin is not None:
        x, y = origin
        box = [max(box[0], min(west, x - reach_m)), max(box[1], min(south, y - reach_m)),
               min(box[2], max(east, x + reach_m)), min(box[3], max(north, y + reach_m))]
    return tuple(float(v) for v in box)


def road_tiles(settings, crs, box, fetch=True, session=None, cancelled=lambda: False):
    """The Digital Road Atlas over `box` ((xmin, ymin, xmax, ymax) in crs) from ROAD_TILE_M tiles on the CRS's
    grid, as aco_router.geodata.road_tiles fetches them (the same cached layers; a tile past the WFS feature
    limit split in four, up to ROAD_SPLIT_DEPTH times): each tile from the cache, else fetched when fetch. Tiles
    wholly beyond British Columbia (_beyond) are left out: they are neither fetched nor missing.

    Returns a layer: `features` (each DRA line once), `status` (available; stale when a tile is a cached copy
    kept after a failed refresh; partial or unavailable when tiles are missing, with `reason`), `tiles`,
    `tiles_missing`, `retrieved_at` (the latest tile's), `layer` and `tiles_key` (every tile's state)."""
    from aco_router import geodata
    from rasterio.warp import transform_bounds
    states, missing, features, seen = [], [], [], set()
    layer_name = geodata.LAYERS["roads"]

    def quarters(part):
        a, b, c, d = part
        return [(x, y, x + (c - a) / 2, y + (d - b) / 2) for x in (a, (a + c) / 2) for y in (b, (b + d) / 2)]

    boxes, layers = {}, Path(settings.work_dir) / "layers"
    cached = {path.name for path in layers.glob("*.json")} if layers.is_dir() else set()

    def wgs84(part):
        if part not in boxes:
            boxes[part] = transform_bounds(crs, 4326, *part, densify_pts=21)
        return boxes[part]

    def hit(part):
        return geodata.cache_key([layer_name, wgs84(part)]) + ".json" in cached

    def split(part, depth):
        """Whether a part of the tile was cached on its own (the tile was split past the feature limit before),
        even when the download stopped before every part was."""
        return depth < ROAD_SPLIT_DEPTH and any(hit(q) or split(q, depth + 1) for q in quarters(part))

    rings = _beyond(settings, crs, box)

    def tile(part, depth):
        if rings and _apart(rings, crs, part):
            return
        if not hit(part) and split(part, depth):
            for q in quarters(part):  # read the cached parts, fetch (or miss) the rest; never the whole tile again
                tile(q, depth + 1)
            return
        bbox = wgs84(part)
        layer = geodata.load_layers(settings, session, cancelled, fetch=fetch, road_bounds=bbox)["roads"]
        status = layer.get("status", "unavailable")
        if status not in KNOWN and depth < ROAD_SPLIT_DEPTH and "Feature limit" in str(layer.get("reason")):
            for q in quarters(part):
                tile(q, depth + 1)
            return
        states.append([list(part), _layer_key(layer)])
        if status not in KNOWN:
            missing.append(layer.get("reason") or "unavailable")
            return
        for feature in layer.get("features") or []:
            props = feature.get("properties") or {}
            line_id = props.get("DIGITAL_ROAD_ATLAS_LINE_ID")
            key = ("line", line_id) if line_id is not None else ("object", props.get("OBJECTID"))
            if key[1] is not None:
                if key in seen:
                    continue
                seen.add(key)
            features.append(feature)

    xmin, ymin, xmax, ymax = box
    for x in range(math.floor(xmin / ROAD_TILE_M), math.ceil(xmax / ROAD_TILE_M)):
        for y in range(math.floor(ymin / ROAD_TILE_M), math.ceil(ymax / ROAD_TILE_M)):
            tile((x * ROAD_TILE_M, y * ROAD_TILE_M, (x + 1) * ROAD_TILE_M, (y + 1) * ROAD_TILE_M), 0)
    known = [s for _, (s, *_rest) in states if s in KNOWN]
    status = ("available" if not missing and all(s == "available" for s in known) else "stale" if not missing
              else "partial" if known else "unavailable")
    times = [state[2] for _, state in states if state[2] is not None]
    return {"status": status, "layer": layer_name, "features": features, "tiles": len(states),
            "tiles_missing": len(missing), "retrieved_at": max(times) if times else None,
            "reason": f"{len(missing)} of {len(states)} road tiles not loaded: {missing[0]}" if missing else None,
            "tiles_key": geodata.cache_key(states)}


def _clip_lines(found, rings):
    """Clip in source order, preserving one-way orientation even on a road that doubles back."""
    from shapely import LineString, get_parts

    region = _region(rings)
    out = []
    for source_id, coords, kind in found:
        line = LineString(coords)
        if region.covers(line):
            out.append((source_id, coords, kind))
            continue
        if region.disjoint(line):
            continue
        runs = []
        for a, b in zip(coords, coords[1:]):
            if np.array_equal(a, b):
                continue
            segment = LineString([a, b])
            pieces = []
            for part in get_parts(segment.intersection(region)):
                if part.geom_type != "LineString" or part.is_empty:
                    continue
                points = list(part.coords)
                if np.dot(np.subtract(points[-1], points[0]), b - a) < 0:
                    points.reverse()
                pieces.append(points)
            for points in sorted(pieces, key=lambda p: np.dot(p[0] - a, b - a)):
                if runs and runs[-1][-1] == points[0]:
                    runs[-1].extend(points[1:])
                else:
                    runs.append(points)
        out.extend((source_id, np.asarray(run), kind) for run in runs)
    return out


def _road_lines(roads, crs, rings=None):
    """vehicle.RoadLine objects (in crs) of the drivable DRA lines, inside `rings` (_beyond) when given."""
    from pyproj import Transformer

    from aco_router.road_walking import attributes, lines

    from . import vehicle
    found = []
    for props, coords in lines(roads.get("features") or []):
        kind = vehicle.classify_dra_vehicle(*attributes(props), props.get("ACCESS"))
        line_id = str(props.get("DIGITAL_ROAD_ATLAS_LINE_ID") or "")
        if kind and line_id:
            found.append((f"dra:{line_id}", coords, kind))
    if rings:
        found = _clip_lines(found, rings)
    if not found:
        return []
    points = np.concatenate([coords for _, coords, _ in found])
    x, y = Transformer.from_crs(4326, crs, always_xy=True).transform(points[:, 0], points[:, 1])
    xy, out, at = np.column_stack([x, y]), [], 0
    for source_id, coords, kind in found:
        out.append(vehicle.RoadLine(source_id, xy[at:at + len(coords)], kind))
        at += len(coords)
    return out


def _osm_data(records, crs):
    """vehicle.OsmData (in crs) of osm_vehicle.load's records: ways, barriers (each node once, with the ways it
    lies on) and parking points."""
    from pyproj import Transformer

    from . import vehicle
    project = Transformer.from_crs(4326, crs, always_xy=True).transform
    ways, barriers, at = [], [], {}
    for record in records["ways"]:
        lonlat = np.asarray(record["geometry"], float)
        x, y = project(lonlat[:, 0], lonlat[:, 1])
        index = len(ways)
        ways.append(vehicle.OsmWay(np.column_stack([x, y]), record["tags"]))
        for node, lon, lat, tags in record["barriers"]:
            if node in at:
                barrier = barriers[at[node]]
                barrier.ways = barrier.ways + (index,)
                continue
            at[node] = len(barriers)
            barriers.append(vehicle.OsmBarrier(tuple(map(float, project(lon, lat))), tags, (index,)))
    parking = [tuple(map(float, project(lon, lat))) for lon, lat in records["parking"]]
    return vehicle.OsmData(ways, barriers, parking)


def prepare_vehicle_network(settings, grid, grid_info, ped, ped_info, drive_settings, area, fetch=True, session=None,
                            rebuild=False, *, tiles=None, layer_settings=None, water_settings=None, exclusions=None):
    """(VehicleNetwork, ped, info) over the road `area` ((xmin, ymin, xmax, ymax) in the grid's CRS) for a grid
    from prepare_grid and its pedestrian network from prepare_network (ped_info: its info): Digital Road Atlas
    tiles (road_tiles) and the OpenStreetMap vehicle index (osm_vehicle.load; built first when fetch and online),
    vehicle.build, cached as .npz under <work_dir>/least-effort/vehicle/<key>/ (keyed by the grid, the
    pedestrian network, the area, every road tile, the OSM index, osm_match_m, parking_match_m and
    VEHICLE_VERSION), then vehicle.attach (documented parking into `ped`, which is returned with it; its output is
    cached beside the vehicle network, E1: a warm run loads it instead of inserting the parking again).
    layer_settings, water_settings, exclusions: as given to prepare_network (the pedestrian network's key holds
    them).

    info: vehicle.info counts plus `sources` (`dra`: status, reason, tiles, tiles_missing, features, used;
    `osm`: status, reason, osm_timestamp, ways, barriers, parking), `complete` (both loaded), `matches`
    (transfer_osm's counts), `area`, `cache_key`, `cache_hit`, `load_s`."""
    from aco_router import geodata
    from rasterio.warp import transform_bounds

    from . import osm_vehicle, vehicle
    from .contract import Network, VehicleNetwork
    from .water import Water
    began = time.monotonic()
    roads = road_tiles(settings, grid.crs, area, fetch, session)
    bounds = transform_bounds(grid.crs, 4326, *area, densify_pts=21)
    records = osm_vehicle.load(settings, bounds, session, fetch=fetch)
    if tiles is not None:
        tiles["dra_vehicle"] = {k: roads[k] for k in ("tiles", "tiles_missing", "tiles_key")}
        tiles["osm_vehicle"] = _indexed_tiles(osm_vehicle.index_dir(settings), osm_vehicle.tiles(*bounds))
    sources = {"dra": {"status": roads["status"], "reason": roads["reason"], "tiles": roads["tiles"],
                       "tiles_missing": roads["tiles_missing"], "retrieved_at": roads["retrieved_at"],
                       "features": len(roads["features"])},
               "osm": {"status": records["status"], "reason": records.get("reason"),
                       "osm_timestamp": records.get("osm_timestamp"), "ways": len(records["ways"]),
                       "barriers": len({b[0] for w in records["ways"] for b in w["barriers"]}),
                       "parking": len(records["parking"])}}
    rings = _beyond(settings, grid.crs, area)
    key = geodata.cache_key([grid_info["cache_key"], ped_info["cache_key"], list(area), roads["tiles_key"],
                             [records["status"], records.get("reason"), records.get("built_at"),
                              records.get("osm_timestamp"), osm_vehicle.INDEX_VERSION],
                             drive_settings.osm_match_m, drive_settings.parking_match_m, VEHICLE_VERSION]
                            + ([rings] if rings else []) + ([exclusions.rings] if exclusions else []))
    root = Path(settings.work_dir) / "least-effort" / "vehicle" / key
    hit = not rebuild and (root / "vehicle.npz").exists() and (root / "info.json").exists()
    if hit:
        built, info = VehicleNetwork.load(root / "vehicle.npz"), json.loads((root / "info.json").read_text())
    else:
        lines = _road_lines(roads, grid.crs, rings)
        osm = _osm_data(records, grid.crs) if records["status"] in KNOWN else None
        water = Water(water_layers(layer_settings or settings, grid.crs, grid_box(grid)), water_settings)
        built, counts = vehicle.build(lines, area, grid, ped, osm, drive_settings, water, exclusions)
        sources["dra"]["used"] = len(lines)
        info = vehicle.info(built) | {"sources": sources, "complete": all(v["status"] in KNOWN for v in sources.values()),
                                      "matches": counts, "area": list(area), "cache_key": key,
                                      "vehicle_version": VEHICLE_VERSION}
        root.mkdir(parents=True, exist_ok=True)
        built.save(root / "vehicle.npz")
        geodata.atomic_json(root / "info.json", info)
    # vehicle.attach's output: the key holds every input it reads (the vehicle network and the pedestrian network)
    attached = root / "attached-vehicle.npz", root / "attached-ped.npz"
    loaded = None
    if hit and all(path.exists() for path in attached):
        try:
            loaded = VehicleNetwork.load(attached[0]), Network.load(attached[1])
        except (OSError, ValueError, KeyError, zipfile.BadZipFile):  # unreadable: attach again and replace it
            loaded = None
    if loaded is not None:
        built, ped = loaded
    else:
        built, ped = vehicle.attach(built, ped)
        for one, path in zip((built, ped), attached):
            _save_atomic(one, path)
    return built, ped, info | {"boundary_clipped": bool(rings), "cache_hit": hit, "load_s": time.monotonic() - began}


def _save_atomic(network, path):
    """network.save to a temporary file of its own beside `path`, then moved into place: a run stopped while saving
    leaves no partial file, and two processes saving the same file do not write into one."""
    import tempfile
    fd, name = tempfile.mkstemp(dir=path.parent, suffix=".npz")
    os.close(fd)
    try:
        network.save(name)
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


PASSABLE_VERSION = 3  # bump when least_effort.passable or the native builder changes what it closes


def passable_steps(settings, grid, grid_info, params, window_m, rebuild=False, progress=None):
    """(grid with closed_steps, info) for a grid from prepare_grid: least_effort.passable.closed_steps under the
    grade limits of `params` (EffortParams) over `window_m`, from the cached LidarBC tiles the grid overlaps,
    cached under <work_dir>/least-effort/passable/<key>/ (keyed by the grid, the window, the limits, the
    directions, every tile's size and time, PASSABLE_VERSION). info: passable's plus cache_key, cache_hit."""
    from aco_router import geodata

    from . import passable
    began = time.monotonic()
    box = grid_box(grid)
    every = passable.lidar_tiles(settings.work_dir)
    tiles = [t for t, (w, s, e, n) in zip(every, passable._boxes(every, grid.crs))
             if w < box[2] and e > box[0] and s < box[3] and n > box[1]]
    key = geodata.cache_key([grid_info["cache_key"], float(window_m), params.max_uphill_grade, params.max_downhill_grade,
                             grid.directions, passable.FINE_PER_CELL, [[str(p), stamp] for p, _, _, stamp in tiles],
                             PASSABLE_VERSION])
    root = Path(settings.work_dir) / "least-effort" / "passable" / key
    hit = not rebuild and (root / "closed.npz").exists() and (root / "info.json").exists()
    if hit:
        try:
            with np.load(root / "closed.npz") as data:
                closed = data["closed"]
            info = json.loads((root / "info.json").read_text())
        except (OSError, ValueError, KeyError, zipfile.BadZipFile):
            hit = False
    if not hit:
        closed, info = passable.closed_steps(grid, params, window_m, tiles, progress=progress)
        root.mkdir(parents=True, exist_ok=True)
        import tempfile
        fd, name = tempfile.mkstemp(dir=root, suffix=".npz")
        os.close(fd)
        try:
            np.savez_compressed(name, closed=closed)
            os.replace(name, root / "closed.npz")
        finally:
            if os.path.exists(name):
                os.unlink(name)
        info = info | {"cache_key": key}
        geodata.atomic_json(root / "info.json", info)
    return replace(grid, closed_steps=closed), info | {"cache_hit": hit, "load_s": time.monotonic() - began}


def _fill_elevation(settings, session, progress):
    """The national 30 m DEM for settings' area where local data leave it without elevation (as
    aco_router.geodata.acquire_data fetches it; no LiDAR is downloaded here). A failed download leaves the gap,
    which the search's elevation_gap then judges."""
    import rasterio
    import requests

    from aco_router import geodata as aco
    if not aco.uncovered(settings):
        return
    progress("downloading the national 30 m DEM where local data leave gaps")
    try:
        aco.acquire_mrdem(settings, session)
    except (requests.RequestException, rasterio.errors.RasterioError, OSError) as exc:
        progress(f"national 30 m DEM download failed ({exc}): cells without elevation stay unknown")


def _indexed_tiles(root, keys):
    return [f"{x}_{y}" for x, y in keys if (root / f"{x}_{y}.json").is_file()]


def journey(settings, effort, resolution_m, no_lidar_resolution_m=None, layer_settings=None, fetch=True,
            session=None, origin_road_id=None, progress=lambda text: None, *, rebuild=False,
            _guidance="elevation", observe=None, directions=8, terrain=None, repeat_origins=(), vegetation=None,
            live=None, cancelled=None, live_interval_s=0.25, accessibility=False, shorter_drive=True,
            kept_searches=None):
    """The least-effort journey from settings' start to its end (aco_router Settings: the endpoints, the area
    (buffer, bounds or search_polygon), work_dir) with least-effort `effort` Settings, on a grid at resolution_m
    (no_lidar_resolution_m when the first grid holds no LiDAR; every round keeps the first round's spacing),
    growing the area while a journey might be cheaper outside it (assumption 8 of the Phase 3 plan):

    - the walk grid: in an auto area (no polygon or bounds) while any journey's coverage has grid_edge, its buffer
      (settings' buffer_m; "auto": aco_router's cap) doubles, up to [area] max_buffer_m;
    - the road area (road_area: the grid's box plus [drive] road_margin_m, within max_drive_km of the origin)
      while any journey's coverage has road_edge, its margin doubles (from at least ROAD_TILE_M), up to [drive]
      max_road_margin_m.

    For benchmarks, rebuild bypasses the derived terrain and network caches. observe(round, result,
    context, began) runs outside the search budget even for a round discarded after a limit.

    Each round rebuilds the grid (when fetch: the national 30 m DEM where local data leave gaps, and the water
    layers for its area; layer_settings' water for the first round when given), the pedestrian network (Digital
    Road Atlas from road_tiles over the grid) and the vehicle network, from their caches when they hold them, and
    runs engine.journey. The rounds share [search] time_limit_s: each searches on the time earlier rounds' searches
    left (data preparation is not counted). Growth stops, keeping the round before, when the grown area's water
    layers cannot be loaded where that round's were, when a reduced (`terrain`) grown grid would pass
    REDUCED_BUDGET_BYTES (on the first round: ValueError), or when the grown round's primary journey is not proven
    where that round's was; and it stops when the time is used up. Every journey's coverage["growth"] lists the
    rounds (buffer_m, road_margin_m, shape, road_area, the flags per journey, cache hits, time_s, `used`: the
    round reported; the last round's `stopped`: why growth stopped early, else None); an early stop also adds a
    warning to every journey.

    Only the primary journey decides whether a grown round is kept: a comparison the grown round leaves unproven
    is reported so.

    British Columbia's boundary (osm_vehicle.boundary; the vehicle index is built first when fetch) is the edge of
    what journeys consider: terrain, paths and roads outside it are excluded, and being cut off there leaves
    nothing uncovered. Endpoints outside it raise ValueError. Without an index (its sources are then missing
    anyway) the boundary is unknown and nothing is cut.

    origin_road_id: the DRA line (dra:<id>) the car starts on (endpoints.prepare).

    shorter_drive (completion plan B3): every round's search keeps its work (a KeptSearch), and once growth has
    ended the reported round's primary gets its shorter-drive alternative (engine.shorter_drive_alternative) on
    that search, with its own [search] time_limit_s and outside the rounds' budget and times (context
    `shorter_drive_s`); skipped when cancelled. accessibility: the primary's accessibility field (engine.journey).
    kept_searches (completion plan C1, the app's persistent worker): a dict holding the last round's KeptSearch by
    what its labels depend on (the grid, the pedestrian network, the destination, the strategy and the effort
    settings but [drive], [time] and [search]); a round with the same key starts from it (a journey changing
    only its origin, on a fixed area or the same grid), and the dict then holds the latest round's alone (context
    `kept_reused`: the reported round started from a held search).

    live (completion plan B1): live(update) receives engine.journey's progress updates, each with the round they
    belong to (`round`, `buffer_m`, `road_margin_m`, `grid` {crs, shape, cell_m}), at most every live_interval_s.
    cancelled(): asked between the
    preparation steps and during the search; True stops: the round before is kept when it was proven, else the
    cancelled round's best (status "limit"); before any round searched, InterruptedError.

    Returns (result, context): context holds the reported round's grid, grid_info, network, network_info,
    vehicle, vehicle_info, origin and destination (grid CRS), layer_settings (whose area's water layers it used),
    origin_road_id, the rounds and `stopped`."""
    from dataclasses import replace as replace_settings

    from aco_router import geodata as aco
    from aco_router.settings import AUTO

    from . import engine, osm_vehicle
    from .contract import EffortParams
    params = EffortParams.from_settings(effort)
    fixed = bool(settings.search_polygon or settings.bounds)
    buffer = None if fixed else float(aco.auto_buffer_cap(settings) if settings.buffer_m == AUTO else settings.buffer_m)
    margin, spacing, rounds = float(effort.drive.road_margin_m), None, []
    lonlat = [[settings.start_lon, settings.start_lat], [settings.end_lon, settings.end_lat]]
    reach = effort.drive.max_drive_km * 1000
    spent, stopped, kept, water, new_area = 0., None, None, None, True
    alternative = shorter_drive and effort.drive.enabled and effort.drive.shorter_drive_weight > 0
    if fetch and osm_vehicle.manifest(settings) is None:  # its boundary and cliffs are needed before the first grid
        progress("preparing the OpenStreetMap vehicle index")
        lons, lats = zip(*lonlat)
        osm_vehicle.load(settings, (min(lons), min(lats), max(lons), max(lats)), session)
    rings = osm_vehicle.boundary(settings)
    if rings:
        for name, inside in zip(("start", "end"), _inside(rings, *zip(*lonlat))):
            if not inside:
                raise ValueError(f"the {name} lies outside British Columbia, the edge of what journeys consider")

    def proven(found):
        return found.stats["search_status"] == "optimal"

    def stop_now():
        if cancelled is None or not cancelled():
            return False
        if kept is None:
            raise InterruptedError("Cancelled")
        return True

    while True:
        if stop_now():
            stopped = "the search was cancelled: the round before is kept"
            break
        began = time.monotonic()
        current = settings if fixed else replace_settings(settings, buffer_m=buffer)
        if new_area:  # the first round, or a grown grid: its elevation and water (else the round before's)
            water = layer_settings if not rounds and layer_settings is not None else current
            if fetch:
                _fill_elevation(current, session, progress)
                if water is current:
                    progress(f"fetching water layers for a {buffer or 0:g} m buffer")
                    aco.load_layers(current, session, fetch=True, names=WATER)
            if (kept and kept["info"]["water_known"]
                    and not _water(aco.load_layers(water, fetch=False, names=WATER))[1]):
                stopped = f"the water layers for a {buffer or 0:g} m buffer could not be loaded: the round before is kept"
                break
        progress(f"preparing the grid (buffer {buffer or 0:g} m)")
        tiles = {} if observe is not None else None
        if terrain:
            _, (x0, y0, x1, y1), _ = aco.search_bounds(current)
            count = math.ceil((x1-x0)/resolution_m) * math.ceil((y1-y0)/resolution_m)
            if count * 64 > REDUCED_BUDGET_BYTES:
                reason = (f"fine backing grid of {count} cells exceeds {REDUCED_BUDGET_BYTES / 2**30:g} GiB "
                          "planning budget at 64 B/cell")
                if not kept:
                    raise ValueError(reason)
                stopped = f"{reason}: the round before is kept"
                break
        # Only the vehicle extent changed. Online fetches can refresh shared road tiles,
        # and adaptive grids depend on the parking connectors added below.
        reuse_walk = not (new_area or fetch or terrain)
        if reuse_walk:
            grid, ped = kept["grid"], base_ped
            info = kept["info"] | {"cache_hit": True}
            ped_info = kept["ped_info"] | {"cache_hit": True}
            if tiles is not None:
                tiles.update(walk_tiles)
        else:
            grid, info = prepare_grid(current, spacing or resolution_m, water, water_settings=effort.water,
                                      rebuild=rebuild, tiles=tiles)
            if spacing is None and info["lidar_share"] == 0 and no_lidar_resolution_m not in (None, resolution_m):
                grid, info = prepare_grid(current, no_lidar_resolution_m, water, water_settings=effort.water,
                                          rebuild=rebuild, tiles=tiles)
            if directions != 8:
                grid = replace(grid, directions=directions)
            if effort.effort.fine_grade_window_m and not terrain:  # D1: steps judged on LiDAR (not on reduced grids)
                progress("judging steps on the fine terrain")
                grid, fine = passable_steps(current, grid, info, params, effort.effort.fine_grade_window_m,
                                            rebuild=rebuild, progress=progress)
                info = info | {"fine_steps": fine}
            spacing = grid.cell_m
            origin, destination = to_grid_xy(grid, lonlat)
            exclusions = Exclusions.from_rings(effort.area.exclusions, grid.crs) if effort.area.exclusions else None
            progress("preparing the pedestrian network")
            roads = road_tiles(current, grid.crs, grid_box(grid), fetch, session)
            if tiles is not None:
                from aco_router import osm
                tiles["dra_walk"] = {k: roads[k] for k in ("tiles", "tiles_missing", "tiles_key")}
                tiles["osm_walk"] = _indexed_tiles(osm.index_dir(water), osm._tiles(*aco.search_bounds(water)[2]))
                walk_tiles = tiles.copy()
            ped, ped_info = prepare_network(current, grid, info, effort.network, water, roads=roads, rebuild=rebuild,
                                            water_settings=effort.water, exclusions=exclusions)
            # Always attach the new area's parking to the original, unsplit graph.
            base_ped = ped if not (fetch or terrain) else None
        area = road_area(grid, margin, origin, reach)
        if stop_now():
            stopped = "the search was cancelled: the round before is kept"
            break
        progress(f"preparing the vehicle network (road margin {margin:g} m)")
        vehicle, ped, vehicle_info = prepare_vehicle_network(current, grid, info, ped, ped_info, effort.drive, area,
                                                             fetch, session, rebuild=rebuild, tiles=tiles,
                                                             layer_settings=water, water_settings=effort.water,
                                                             exclusions=exclusions)
        reduction = None
        if terrain:
            from .adaptive import reduce_grid
            extra = to_grid_xy(grid, [[lon, lat] for lat, lon in repeat_origins]) if repeat_origins else []
            protected = [grid.cell(*pt) for pt in (origin, destination, *extra)]
            protected.extend(map(tuple, ped.connectors[:, 1:]))
            if exclusions:  # kept fine, so an endpoint inside one can walk out over its cells (A3)
                protected.extend(map(tuple, np.argwhere(exclusions.cells(grid))))
            classes = None
            if vegetation:
                from .vegetation import classes as cover_classes
                classes, cover = cover_classes(vegetation, grid)
            grid, reduction = reduce_grid(grid, terrain, protected, classes)
            reduction["lidar_share"] = info["lidar_share"]
            reduction["interpolated_without_lidar"] = info["lidar_share"] < 1.
            if vegetation:
                reduction["vegetation"] = cover
                del classes
        if stop_now():
            stopped = "the search was cancelled: the round before is kept"
            break
        progress(f"searching {grid.shape[0]} x {grid.shape[1]} cells")
        searched = time.monotonic()
        tagged = None
        if live is not None:
            where = {"round": len(rounds), "buffer_m": buffer, "road_margin_m": margin,
                     "grid": {"crs": grid.crs, "shape": list(grid.shape), "cell_m": grid.cell_m}}
            tagged = lambda update, where=where: live(update | where)
        search = replace_settings(effort.search, time_limit_s=effort.search.time_limit_s - spent)
        if kept is not None:  # one kept search at a time: a discarded grown round leaves the alternative a fresh one
            kept["held"] = None
        memo_key = None
        if kept_searches is not None:
            memo_key = repr((info["cache_key"], ped_info["cache_key"], tuple(map(float, destination)),
                             effort.search.strategy, _guidance, grid.directions,
                             json.dumps({k: v for k, v in effort.to_dict().items() if k not in ("drive", "time", "search")},
                                        sort_keys=True, default=str)))
        held = kept_searches.get(memo_key) if memo_key is not None else None
        reused = held is not None
        if kept_searches is not None and not reused:
            kept_searches.clear()  # one kept search at a time: free the last one before this search allocates
        if held is None and (alternative or kept_searches is not None):
            held = engine.native().KeptSearch()  # the shorter-drive alternative and the next job start from it
        call = lambda held: engine.journey(grid, params, ped, vehicle, origin, destination, search, effort.drive,
                                           ped_info, vehicle_info, info["fixed_area"], origin_road_id, grid_info=info,
                                           join_m=effort.network.endpoint_join_m, exclusions=exclusions,
                                           _guidance=_guidance, progress=tagged, cancelled=cancelled,
                                           progress_interval_s=live_interval_s, time_settings=effort.time,
                                           accessibility=accessibility, kept=held)
        try:
            result = call(held)
        except ValueError as exc:  # a held search the engine finds made for another problem: start afresh
            if not reused or "kept search" not in str(exc):
                raise
            kept_searches.pop(memo_key, None)  # only reused searches come from the memo
            held, reused = engine.native().KeptSearch(), False
            result = call(held)
        if kept_searches is not None:
            kept_searches.clear()
            kept_searches[memo_key] = held
        spent += time.monotonic() - searched
        journeys = {"primary": result} | result.comparisons
        flags = {name: {"grid_edge": j.coverage["grid_edge"], "road_edge": j.coverage["road_edge"],
                        "status": j.status, "effort_min": j.effort_min if proven(j) else None}
                 for name, j in journeys.items()}
        rounds.append({"round": len(rounds), "buffer_m": buffer, "road_margin_m": margin, "shape": list(grid.shape),
                       "resolution_m": grid.cell_m, "road_area": list(area), "flags": flags,
                       "water_known": info["water_known"],
                       "cache_hit": {"grid": info["cache_hit"], "network": ped_info["cache_hit"],
                                     "vehicle": vehicle_info["cache_hit"]},
                       "prepare_s": searched - began, "journey_s": time.monotonic() - searched,
                       "time_s": time.monotonic() - began, "used": False})
        if reduction:
            rounds[-1]["terrain"] = reduction
        if observe is not None:
            observe(rounds[-1], result, {"tiles": tiles, "grid": grid, "grid_info": info, "network": ped,
                    "network_info": ped_info, "vehicle": vehicle, "vehicle_info": vehicle_info,
                    "origin": origin, "destination": destination, "origin_road_id": origin_road_id,
                    "layer_settings": water, "exclusions": exclusions}, began)
        halted = cancelled is not None and cancelled()
        if kept and proven(kept["result"]) and not proven(result):
            stopped = ("the search was cancelled: the round before is kept" if halted else
                       f"the grown round's primary journey ended {result.stats['search_status']}: "
                       "the round before is kept")
            break
        kept = {"result": result, "round": rounds[-1], "grid": grid, "info": info, "ped": ped, "ped_info": ped_info,
                "vehicle": vehicle, "vehicle_info": vehicle_info, "origin": origin, "destination": destination,
                "layer_settings": water, "exclusions": exclusions, "held": held, "reused": reused}
        if halted:
            stopped = "the search was cancelled"
            break
        grow_grid = (not fixed and buffer < effort.area.max_buffer_m
                     and any(f["grid_edge"] for f in flags.values()))
        wider = min(max(2 * margin, ROAD_TILE_M), effort.drive.max_road_margin_m)
        grow_roads = (any(f["road_edge"] for f in flags.values())
                      and road_area(grid, wider, origin, reach) != area)
        if not (grow_grid or grow_roads):
            break
        if spent >= effort.search.time_limit_s:
            stopped = f"the searches used up time_limit_s ({effort.search.time_limit_s:g} s)"
            break
        new_area = grow_grid
        if grow_grid:
            buffer = min(2 * buffer, effort.area.max_buffer_m)
        if grow_roads:
            margin = wider
    kept["round"]["used"] = True
    rounds[-1]["stopped"] = stopped
    result = kept["result"]
    alternative_s = None
    if alternative and not (cancelled is not None and cancelled()):
        at = time.monotonic()
        k = kept
        result.alternatives[engine.SHORTER_DRIVE] = engine.shorter_drive_alternative(
            result, effort.drive.shorter_drive_weight, lambda drive_settings: engine.journey(
                k["grid"], params, k["ped"], k["vehicle"], k["origin"], k["destination"], effort.search,
                drive_settings, k["ped_info"], k["vehicle_info"], k["info"]["fixed_area"], origin_road_id,
                grid_info=k["info"], join_m=effort.network.endpoint_join_m, exclusions=k["exclusions"],
                _guidance=_guidance, kept=k["held"], cancelled=cancelled, time_settings=effort.time), effort.drive)
        alternative_s = time.monotonic() - at
    for j in [result, *result.comparisons.values()]:
        j.coverage["growth"] = rounds
        if stopped:
            j.warnings.append(f"Growing the area stopped early: {stopped}.")
    context = {"grid": kept["grid"], "grid_info": kept["info"], "network": kept["ped"],
               "network_info": kept["ped_info"], "vehicle": kept["vehicle"], "vehicle_info": kept["vehicle_info"],
               "origin": kept["origin"], "destination": kept["destination"], "origin_road_id": origin_road_id,
               "layer_settings": kept["layer_settings"], "exclusions": kept["exclusions"], "rounds": rounds,
               "stopped": stopped, "shorter_drive_s": alternative_s, "kept_reused": kept["reused"]}
    return result, context


def to_grid_xy(grid, lonlat):
    """WGS84 [lon, lat, ...] points to the grid's CRS."""
    from pyproj import Transformer
    points = np.asarray(lonlat, float)[:, :2]
    x, y = Transformer.from_crs(4326, grid.crs, always_xy=True).transform(points[:, 0], points[:, 1])
    return list(zip(np.atleast_1d(x).tolist(), np.atleast_1d(y).tolist()))
