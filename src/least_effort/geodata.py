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
"""
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from .contract import BARRIER, OPEN, UNKNOWN, TerrainGrid

TERRAIN_VERSION = 1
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
    `unknown_cells`, `dem_cache_key`, `cache_key`, `cache_hit`.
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
    return grid, info | {"endpoints": [tuple(map(int, cell)) for cell in endpoints], "cache_hit": hit}


def to_grid_xy(grid, lonlat):
    """WGS84 [lon, lat, ...] points to the grid's CRS."""
    from pyproj import Transformer
    points = np.asarray(lonlat, float)[:, :2]
    x, y = Transformer.from_crs(4326, grid.crs, always_xy=True).transform(points[:, 0], points[:, 1])
    return list(zip(np.atleast_1d(x).tolist(), np.atleast_1d(y).tolist()))
