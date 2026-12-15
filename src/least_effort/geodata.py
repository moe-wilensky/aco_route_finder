"""Terrain for the least-effort engine from `aco_router`'s data (the only place that reads it).

`prepare_grid` builds a `TerrainGrid` on local data only: elevation from `aco_router.geodata.prepare_dem`
(cached DEM tiles, LiDAR mosaicked in), mapped lakes and rivers from the cached BC water layers
(`load_layers(fetch=False)`) as BARRIER, and cells outside a `search_polygon` as BARRIER. When a water layer is not cached, every cell that is not a
barrier is UNKNOWN: passable, but not confirmed open. Streams are not barriers (Phase 1).

Grid coordinates are metres of the projected CRS `aco_router` picks for the endpoints (`_metric_crs`,
UTM by default). Steps are measured in those metres; ground metres differ by the CRS scale factor
(`grid_scale_factor`, within 0.1% near a UTM zone's central meridian), recorded but not applied.

Grids are cached as `.npz` under `<work_dir>/least-effort/terrain/<key>/`, keyed by the DEM's cache
key (its sources, bounds, CRS, resolution, mosaic version), the water layers used, the polygon and
TERRAIN_VERSION.

`prepare_network` builds the pedestrian `Network` on such a grid (`least_effort.network.build`) from the
cached BC Digital Road Atlas layer (`load_layers(fetch=False)["roads"]`) and the indexed OpenStreetMap
extract (`osm.load(fetch=False)`, ways `osm.permitted` allows), cached as `.npz` under
`<work_dir>/least-effort/network/<key>/`, keyed by the grid's key, the sources' area, the polygon, the road
layer, the OSM index (or why it is unavailable), grade_smoothing_m and NETWORK_VERSION. Surface factors are
not in the key: edges store their class. Edges in cells outside a `search_polygon` are dropped.

Journeys (3c): `road_tiles` reads the Digital Road Atlas in 10 km tiles (fetched when missing and online),
`prepare_vehicle_network` builds the `VehicleNetwork` over a road area from those tiles and the OSM vehicle
index (`osm_vehicle`), cached under `<work_dir>/least-effort/vehicle/<key>/`, and `journey` runs
`engine.journey`, growing the walk grid and the road area while a cheaper journey outside them cannot be ruled out.
"""
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np

from .contract import BARRIER, OPEN, UNKNOWN, TerrainGrid

TERRAIN_VERSION = 1
# Bump when network.build or the classification changes, so cached networks are rebuilt.
NETWORK_VERSION = 1
WATER = ("lakes", "rivers")
KNOWN = ("available", "stale")  # stale: cached copy kept after a failed refresh


def _water(layers):
    """Status per water layer and whether all of them are known."""
    status = {name: layers.get(name, {}).get("status", "unavailable") for name in WATER}
    return status, all(s in KNOWN for s in status.values())


def _layer_key(layer):
    features = layer.get("features") or []
    key = [layer.get("status"), layer.get("layer"), layer.get("retrieved_at"), len(features)]
    return key + [layer["tiles_key"]] if "tiles_key" in layer else key  # road_tiles: every tile's key


def prepare_grid(settings, resolution_m, layer_settings=None):
    """(TerrainGrid, info) for an `aco_router` Settings (endpoints, buffer or bounds) at resolution_m.

    Water layers are looked up in the cache for layer_settings' area (default: settings'). The cache is
    keyed by the area a search fetched them for; `aco_router` fetches with an "auto" buffer at its cap
    and then widens the grid by less than a cell (`geodata.aligned_buffer`), so re-using a saved run's
    grid takes the run's own (auto) settings here.

    info: `endpoints` (source and goal cells), `crs`, `grid_scale_factor`, `lidar_share` (cells from
    LiDAR tiers), `valid_fraction`, `water` (status per layer), `water_known`, `barrier_cells`,
    `unknown_cells`, `dem_cache_key`, `cache_key`, `cache_hit`, `fixed_area` (a search_polygon or bounds
    set the area: engine.walk's fixed_area).
    """
    from aco_router import geodata
    from rasterio import Affine
    from rasterio.features import rasterize
    from rasterio.warp import transform_geom

    settings = replace(settings, resolution_m=float(resolution_m))
    dem, metadata, endpoints, source = geodata.prepare_dem(settings)
    layers = geodata.load_layers(layer_settings or settings, fetch=False)
    water, known = _water(layers)
    key = geodata.cache_key([metadata["cache_key"], float(resolution_m), [_layer_key(layers.get(n, {})) for n in WATER],
                             settings.search_polygon, TERRAIN_VERSION])
    root = Path(settings.work_dir) / "least-effort" / "terrain" / key
    transform = Affine(*metadata["transform"])
    hit = (root / "grid.npz").exists() and (root / "info.json").exists()
    if hit:
        grid = TerrainGrid.load(root / "grid.npz")
        info = json.loads((root / "info.json").read_text())
    else:
        elevation = np.array(dem, np.float32)
        shapes = [transform_geom("EPSG:4326", metadata["crs"], f["geometry"])
                  for name in WATER for f in layers.get(name, {}).get("features", []) if f.get("geometry")]
        # all_touched, as aco_router.geodata.terrain_with_layers blocks water.
        blocked = (rasterize(shapes, out_shape=elevation.shape, transform=transform, all_touched=True, dtype="uint8")
                   .astype(bool) if shapes else np.zeros(elevation.shape, bool))
        if settings.search_polygon:
            blocked |= ~geodata.polygon_mask(settings.search_polygon, metadata, elevation.shape)
        mask = np.where(blocked, BARRIER, OPEN if known else UNKNOWN).astype(np.uint8)
        grid = TerrainGrid(elevation, mask, float(resolution_m), transform.c, transform.f, metadata["crs"])
        flags = np.array([t["lidar"] for t in metadata["tiers"]] + [False])
        info = {"crs": metadata["crs"], "shape": list(elevation.shape), "resolution_m": float(resolution_m),
                "grid_scale_factor": metadata["grid_scale_factor"],
                "lidar_share": float(flags[np.asarray(source)].mean()),
                "valid_fraction": float(np.isfinite(elevation).mean()), "water": water, "water_known": known,
                "barrier_cells": int(blocked.sum()), "unknown_cells": int((mask == UNKNOWN).sum()),
                "dem_cache_key": metadata["cache_key"], "cache_key": key, "terrain_version": TERRAIN_VERSION}
        root.mkdir(parents=True, exist_ok=True)
        grid.save(root / "grid.npz")
        geodata.atomic_json(root / "info.json", info)
    return grid, info | {"endpoints": [tuple(map(int, cell)) for cell in endpoints], "cache_hit": hit,
                         "fixed_area": bool(settings.search_polygon or settings.bounds)}


def _network_lines(roads, trails, crs):
    """network.Line objects (in crs) of the walkable DRA lines and OSM ways; with the count used per source."""
    from pyproj import Transformer

    from aco_router import osm
    from aco_router.road_walking import attributes, lines

    from . import network
    found = []  # (source_id, lon/lat coordinates, classification, node ids)
    for props, coords in lines(roads.get("features") or []):
        kind = network.classify_dra(*attributes(props), props.get("ACCESS"))
        line_id = str(props.get("DIGITAL_ROAD_ATLAS_LINE_ID") or "")
        if kind and line_id:
            found.append((f"dra:{line_id}", coords, kind, None))
    dra = len(found)
    for feature in trails.get("features") or []:
        props = feature.get("properties") or {}
        tags = props.get("tags") or {}
        coords = np.asarray((feature.get("geometry") or {}).get("coordinates") or [], float)
        kind = network.classify_osm(tags) if osm.permitted(tags) else None
        if kind and coords.ndim == 2 and len(coords) >= 2 and len(props.get("nodes") or []) == len(coords):
            found.append((str(feature.get("id")), coords[:, :2], kind, list(props["nodes"])))
    if not found:
        return [], {"dra": 0, "osm": 0}
    points = np.concatenate([coords for _, coords, _, _ in found])
    x, y = Transformer.from_crs(4326, crs, always_xy=True).transform(points[:, 0], points[:, 1])
    xy = np.column_stack([x, y])
    out, at = [], 0
    for source_id, coords, (surface, bridge, tunnel), ids in found:
        out.append(network.Line(source_id, xy[at:at + len(coords)], surface, bridge, tunnel, ids))
        at += len(coords)
    return out, {"dra": dra, "osm": len(found) - dra}


def prepare_network(settings, grid, grid_info, network_settings, layer_settings=None, rebuild=False, roads=None):
    """(Network, info) of the mapped roads and trails on a grid from prepare_grid (grid_info: its info).

    Sources are read for layer_settings' area (default: settings'), as prepare_grid reads water; roads: the
    Digital Road Atlas layer to use instead of the cached one for that area (journeys: road_tiles over the grid).
    rebuild: build from the sources even when the network is cached (the cached copy is replaced). info:
    `network.info` counts plus `sources` (`dra`, `osm`: status, reason, retrieved_at / osm_timestamp,
    features, used), `complete` (both sources loaded), `grade_smoothing_m`, `cache_key`, `cache_hit`.
    """
    from aco_router import geodata, osm

    from . import network
    from .contract import Network
    area = layer_settings or settings
    if roads is None:
        roads = geodata.load_layers(area, fetch=False).get("roads", {})
    trails = osm.load(area, fetch=False)
    sources = {"dra": {"status": roads.get("status", "unavailable"), "reason": roads.get("reason"),
                       "retrieved_at": roads.get("retrieved_at"), "features": len(roads.get("features") or [])},
               "osm": {"status": trails.get("status", "unavailable"), "reason": trails.get("reason"),
                       "osm_timestamp": trails.get("osm_timestamp"), "features": len(trails.get("features") or [])}}
    smoothing = float(network_settings.grade_smoothing_m)
    key = geodata.cache_key([grid_info["cache_key"], geodata.search_bounds(area)[2], settings.search_polygon, _layer_key(roads),
                             [trails.get("status"), trails.get("reason"), trails.get("retrieved_at"),
                              trails.get("osm_timestamp"), osm.INDEX_VERSION], smoothing, NETWORK_VERSION])
    root = Path(settings.work_dir) / "least-effort" / "network" / key
    hit = not rebuild and (root / "network.npz").exists() and (root / "info.json").exists()
    if hit:
        return Network.load(root / "network.npz"), json.loads((root / "info.json").read_text()) | {"cache_hit": True}
    lines, used = _network_lines(roads, trails, grid.crs)
    outside = None
    if settings.search_polygon:  # as prepare_grid: cells outside the drawn area
        metadata = {"crs": grid.crs, "transform": [grid.cell_m, 0., grid.origin_x, 0., -grid.cell_m, grid.origin_y]}
        outside = ~geodata.polygon_mask(settings.search_polygon, metadata, grid.shape)
    built = network.build(lines, grid, smoothing, trails.get("blocked_nodes") or (), outside)
    for name in sources:
        sources[name]["used"] = used[name]
    info = network.info(built, grid, outside) | {
        "sources": sources, "complete": all(v["status"] in KNOWN for v in sources.values()),
        "grade_smoothing_m": smoothing, "cache_key": key, "network_version": NETWORK_VERSION}
    root.mkdir(parents=True, exist_ok=True)
    built.save(root / "network.npz")
    geodata.atomic_json(root / "info.json", info)
    return built, info | {"cache_hit": False}


# --- Journeys (3c): roads by tile, the vehicle network, area growth ---

# Bump when vehicle.build or the vehicle classification changes, so cached vehicle networks are rebuilt.
VEHICLE_VERSION = 1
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
    limit split in four, up to ROAD_SPLIT_DEPTH times): each tile from the cache, else fetched when fetch.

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

    def cached(part, depth):
        """Whether the tile, or (once split past the feature limit) each of its quarters, is cached."""
        bbox = transform_bounds(crs, 4326, *part, densify_pts=21)
        if (Path(settings.work_dir) / "layers" / (geodata.cache_key([layer_name, bbox]) + ".json")).exists():
            return True
        return depth < ROAD_SPLIT_DEPTH and all(cached(q, depth + 1) for q in quarters(part))

    def tile(part, depth):
        bbox = transform_bounds(crs, 4326, *part, densify_pts=21)
        hit = (Path(settings.work_dir) / "layers" / (geodata.cache_key([layer_name, bbox]) + ".json")).exists()
        if not hit and depth < ROAD_SPLIT_DEPTH and all(cached(q, depth + 1) for q in quarters(part)):
            for q in quarters(part):  # split before (past the feature limit): its quarters are cached
                tile(q, depth + 1)
            return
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
            line_id = props.get("DIGITAL_ROAD_ATLAS_LINE_ID") or props.get("OBJECTID")
            if line_id is not None and line_id in seen:
                continue
            seen.add(line_id)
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


def _road_lines(roads, crs):
    """vehicle.RoadLine objects (in crs) of the drivable DRA lines; with the count used."""
    from pyproj import Transformer

    from aco_router.road_walking import attributes, lines

    from . import vehicle
    found = []
    for props, coords in lines(roads.get("features") or []):
        kind = vehicle.classify_dra_vehicle(*attributes(props), props.get("ACCESS"))
        line_id = str(props.get("DIGITAL_ROAD_ATLAS_LINE_ID") or "")
        if kind and line_id:
            found.append((f"dra:{line_id}", coords, kind))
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
                            rebuild=False):
    """(VehicleNetwork, ped, info) over the road `area` ((xmin, ymin, xmax, ymax) in the grid's CRS) for a grid
    from prepare_grid and its pedestrian network from prepare_network (ped_info: its info): Digital Road Atlas
    tiles (road_tiles) and the OpenStreetMap vehicle index (osm_vehicle.load; built first when fetch and online),
    vehicle.build, cached as .npz under <work_dir>/least-effort/vehicle/<key>/ (keyed by the grid, the
    pedestrian network, the area, every road tile, the OSM index, osm_match_m, parking_match_m and
    VEHICLE_VERSION), then vehicle.attach (documented parking into `ped`, which is returned with it).

    info: vehicle.info counts plus `sources` (`dra`: status, reason, tiles, tiles_missing, features, used;
    `osm`: status, reason, osm_timestamp, ways, barriers, parking), `complete` (both loaded), `matches`
    (transfer_osm's counts), `area`, `cache_key`, `cache_hit`, `load_s`."""
    import time

    from aco_router import geodata
    from rasterio.warp import transform_bounds

    from . import osm_vehicle, vehicle
    from .contract import VehicleNetwork
    began = time.monotonic()
    roads = road_tiles(settings, grid.crs, area, fetch, session)
    bounds = transform_bounds(grid.crs, 4326, *area, densify_pts=21)
    records = osm_vehicle.load(settings, bounds, session, fetch=fetch)
    sources = {"dra": {"status": roads["status"], "reason": roads["reason"], "tiles": roads["tiles"],
                       "tiles_missing": roads["tiles_missing"], "retrieved_at": roads["retrieved_at"],
                       "features": len(roads["features"])},
               "osm": {"status": records["status"], "reason": records.get("reason"),
                       "osm_timestamp": records.get("osm_timestamp"), "ways": len(records["ways"]),
                       "barriers": len({b[0] for w in records["ways"] for b in w["barriers"]}),
                       "parking": len(records["parking"])}}
    key = geodata.cache_key([grid_info["cache_key"], ped_info["cache_key"], list(area), roads["tiles_key"],
                             [records["status"], records.get("reason"), records.get("built_at"),
                              records.get("osm_timestamp"), osm_vehicle.INDEX_VERSION],
                             drive_settings.osm_match_m, drive_settings.parking_match_m, VEHICLE_VERSION])
    root = Path(settings.work_dir) / "least-effort" / "vehicle" / key
    hit = not rebuild and (root / "vehicle.npz").exists() and (root / "info.json").exists()
    if hit:
        built, info = VehicleNetwork.load(root / "vehicle.npz"), json.loads((root / "info.json").read_text())
    else:
        lines = _road_lines(roads, grid.crs)
        osm = _osm_data(records, grid.crs) if records["status"] in KNOWN else None
        built, counts = vehicle.build(lines, area, grid, ped, osm, drive_settings)
        sources["dra"]["used"] = len(lines)
        info = vehicle.info(built) | {"sources": sources, "complete": all(v["status"] in KNOWN for v in sources.values()),
                                      "matches": counts, "area": list(area), "cache_key": key,
                                      "vehicle_version": VEHICLE_VERSION}
        root.mkdir(parents=True, exist_ok=True)
        built.save(root / "vehicle.npz")
        geodata.atomic_json(root / "info.json", info)
    built, ped = vehicle.attach(built, ped)
    return built, ped, info | {"cache_hit": hit, "load_s": time.monotonic() - began}


def journey(settings, effort, resolution_m, no_lidar_resolution_m=None, layer_settings=None, fetch=True,
            session=None, origin_road_id=None, progress=lambda text: None):
    """The least-effort journey from settings' start to its end (aco_router Settings: the endpoints, the area
    (buffer, bounds or search_polygon), work_dir) with least-effort `effort` Settings, on a grid at resolution_m
    (no_lidar_resolution_m when the first grid holds no LiDAR; every round keeps the first round's spacing),
    growing the area while a journey might be cheaper outside it (assumption 8 of the Phase 3 plan):

    - the walk grid: in an auto area (no polygon or bounds) while any journey's coverage has grid_edge, its buffer
      (settings' buffer_m; "auto": aco_router's cap) doubles, up to [area] max_buffer_m;
    - the road area (road_area: the grid's box plus [drive] road_margin_m, within max_drive_km of the origin)
      while any journey's coverage has road_edge, its margin doubles, up to [drive] max_road_margin_m.

    Each round rebuilds the grid (water layers for its area: layer_settings' for the first round when given,
    else fetched when fetch), the pedestrian network (Digital Road Atlas from road_tiles over the grid) and the
    vehicle network, from their caches when they hold them, and runs engine.journey. Every journey's
    coverage["growth"] lists the rounds (buffer_m, road_margin_m, shape, road_area, the flags per journey,
    cache hits, time_s).

    origin_road_id: the DRA line (dra:<id>) the car starts on (vehicle.snap_origin).

    Returns (result, context): context holds the last round's grid, grid_info, network, network_info, vehicle,
    vehicle_info, origin and destination (grid CRS), origin_road_id and the rounds."""
    import time
    from dataclasses import replace as replace_settings

    from aco_router import geodata as aco
    from aco_router.settings import AUTO

    from . import engine
    from .contract import EffortParams
    params = EffortParams.from_settings(effort)
    fixed = bool(settings.search_polygon or settings.bounds)
    buffer = None if fixed else float(aco.auto_buffer_cap(settings) if settings.buffer_m == AUTO else settings.buffer_m)
    margin, spacing, rounds = float(effort.drive.road_margin_m), None, []
    lonlat = [[settings.start_lon, settings.start_lat], [settings.end_lon, settings.end_lat]]
    while True:
        began = time.monotonic()
        current = settings if fixed else replace_settings(settings, buffer_m=buffer)
        water = layer_settings if not rounds and layer_settings is not None else current
        if fetch and water is current:
            progress(f"fetching map layers for a {buffer or 0:g} m buffer")
            aco.load_layers(current, session, fetch=True)
        progress(f"preparing the grid (buffer {buffer or 0:g} m)")
        grid, info = prepare_grid(current, spacing or resolution_m, water)
        if spacing is None and info["lidar_share"] == 0 and no_lidar_resolution_m not in (None, resolution_m):
            grid, info = prepare_grid(current, no_lidar_resolution_m, water)
        spacing = grid.cell_m
        origin, destination = to_grid_xy(grid, lonlat)
        progress("preparing the pedestrian network")
        roads = road_tiles(current, grid.crs, grid_box(grid), fetch, session)
        ped, ped_info = prepare_network(current, grid, info, effort.network, water, roads=roads)
        area = road_area(grid, margin, origin, effort.drive.max_drive_km * 1000)
        progress(f"preparing the vehicle network (road margin {margin:g} m)")
        vehicle, ped, vehicle_info = prepare_vehicle_network(current, grid, info, ped, ped_info, effort.drive, area,
                                                             fetch, session)
        progress(f"searching {grid.shape[0]} x {grid.shape[1]} cells")
        searched = time.monotonic()
        result = engine.journey(grid, params, ped, vehicle, origin, destination, effort.search, effort.drive,
                                ped_info, vehicle_info, info["fixed_area"], origin_road_id)
        journeys = {"primary": result} | result.comparisons
        flags = {name: {"grid_edge": j.coverage["grid_edge"], "road_edge": j.coverage["road_edge"],
                        "status": j.status,
                        "effort_min": j.effort_min if j.stats["search_status"] == "optimal" else None}
                 for name, j in journeys.items()}
        rounds.append({"round": len(rounds), "buffer_m": buffer, "road_margin_m": margin, "shape": list(grid.shape),
                       "resolution_m": grid.cell_m, "road_area": list(area), "flags": flags,
                       "water_known": info["water_known"],
                       "cache_hit": {"grid": info["cache_hit"], "network": ped_info["cache_hit"],
                                     "vehicle": vehicle_info["cache_hit"]},
                       "prepare_s": searched - began, "journey_s": time.monotonic() - searched,
                       "time_s": time.monotonic() - began})
        grow_grid = (not fixed and buffer < effort.area.max_buffer_m
                     and any(f["grid_edge"] for f in flags.values()))
        wider = min(2 * margin, effort.drive.max_road_margin_m)
        grow_roads = (any(f["road_edge"] for f in flags.values())
                      and road_area(grid, wider, origin, effort.drive.max_drive_km * 1000) != area)
        if not (grow_grid or grow_roads):
            break
        if grow_grid:
            buffer = min(2 * buffer, effort.area.max_buffer_m)
        if grow_roads:
            margin = wider
    for j in journeys.values():
        j.coverage["growth"] = rounds
    context = {"grid": grid, "grid_info": info, "network": ped, "network_info": ped_info, "vehicle": vehicle,
               "vehicle_info": vehicle_info, "origin": origin, "destination": destination,
               "origin_road_id": origin_road_id, "rounds": rounds}
    return result, context


def to_grid_xy(grid, lonlat):
    """WGS84 [lon, lat, ...] points to the grid's CRS."""
    from pyproj import Transformer
    points = np.asarray(lonlat, float)[:, :2]
    x, y = Transformer.from_crs(4326, grid.crs, always_xy=True).transform(points[:, 0], points[:, 1])
    return list(zip(np.atleast_1d(x).tolist(), np.atleast_1d(y).tolist()))
