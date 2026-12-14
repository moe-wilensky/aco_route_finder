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
"""
import json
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
    return [layer.get("status"), layer.get("layer"), layer.get("retrieved_at"), len(features)]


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


def prepare_network(settings, grid, grid_info, network_settings, layer_settings=None, rebuild=False):
    """(Network, info) of the mapped roads and trails on a grid from prepare_grid (grid_info: its info).

    Sources are read for layer_settings' area (default: settings'), as prepare_grid reads water. rebuild:
    build from the sources even when the network is cached (the cached copy is replaced). info:
    `network.info` counts plus `sources` (`dra`, `osm`: status, reason, retrieved_at / osm_timestamp,
    features, used), `complete` (both sources loaded), `grade_smoothing_m`, `cache_key`, `cache_hit`.
    """
    from aco_router import geodata, osm

    from . import network
    from .contract import Network
    area = layer_settings or settings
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


def to_grid_xy(grid, lonlat):
    """WGS84 [lon, lat, ...] points to the grid's CRS."""
    from pyproj import Transformer
    points = np.asarray(lonlat, float)[:, :2]
    x, y = Transformer.from_crs(4326, grid.crs, always_xy=True).transform(points[:, 0], points[:, 1])
    return list(zip(np.atleast_1d(x).tolist(), np.atleast_1d(y).tolist()))
