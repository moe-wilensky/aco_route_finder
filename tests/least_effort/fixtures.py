"""Synthetic walking grids (10 m cells) for the native search and the J0 reference.

Each fixture is a `Case`: the grid, source and goal cells, whether a path exists under the
default effort settings (45% grade limits) and, for some without one, whether missing elevation may hide it.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from least_effort.contract import BARRIER, UNKNOWN, TerrainGrid

CELL = 10.


@dataclass
class Case:
    grid: TerrainGrid
    source: tuple
    goal: tuple
    feasible: bool
    coverage_gap: bool | None = None


def grid(z, mask=None):
    z = np.asarray(z, np.float32)
    return TerrainGrid(z, np.zeros(z.shape, np.uint8) if mask is None else mask, CELL, 0., 0., "EPSG:3005")


def flat():
    return Case(grid(np.zeros((21, 21))), (10, 2), (10, 18), True)


def _ramp(grade):
    return grid(np.tile(np.arange(25) * CELL * grade, (15, 1)))  # rises eastwards


def slope_up():
    return Case(_ramp(.2), (7, 2), (7, 22), True)


def slope_down():
    return Case(_ramp(.2), (7, 22), (7, 2), True)


def saddle():
    """z = k (x^2 - y^2): high to the east and west, low to the north and south; the walk crosses the pass."""
    y, x = (np.mgrid[0:31, 0:31] - 15) * CELL
    return Case(grid(.0013 * (x ** 2 - y ** 2)), (1, 15), (29, 15), True)


def narrow_pass():
    """A barrier wall with a single open cell at (4, 10)."""
    mask = np.zeros((21, 21), np.uint8)
    mask[:, 10] = BARRIER
    mask[4, 10] = 0
    return Case(grid(np.zeros((21, 21)), mask), (16, 2), (16, 18), True)


def cliff():
    """A 30 m step between columns 9 and 10 (300%) across the whole grid."""
    z = np.zeros((21, 21))
    z[:, 10:] = 30.
    return Case(grid(z), (10, 2), (10, 18), False)


def cliff_up():
    case = cliff()
    return Case(case.grid, case.goal, case.source, False)


def river():
    """A river (barrier) along column 10 with one bridge cell at (15, 10)."""
    mask = np.zeros((21, 21), np.uint8)
    mask[:, 10] = BARRIER
    mask[15, 10] = 0
    return Case(grid(np.zeros((21, 21)), mask), (5, 2), (5, 18), True)


def diagonal_wall():
    """Barriers on the diagonal: only a step past a barrier corner would cross it."""
    mask = np.zeros((15, 15), np.uint8)
    np.fill_diagonal(mask, BARRIER)
    return Case(grid(np.zeros((15, 15)), mask), (12, 2), (2, 12), False)


def elevation_gap():
    """A band without elevation (column 10) across the grid: no path as loaded, but the data may hide one."""
    z = np.zeros((21, 21))
    z[:, 10] = np.nan
    return Case(grid(z), (10, 2), (10, 18), False, True)


def gap_behind_wall():
    """The goal's side borders the gap, but a barrier wall (column 5) closes the source's side."""
    case = elevation_gap()
    case.grid.mask[:, 5] = BARRIER
    return Case(case.grid, case.source, case.goal, False, False)


def wall_behind_gap():
    """gap_behind_wall reversed: the goal's side is closed by the wall alone."""
    case = gap_behind_wall()
    return Case(case.grid, case.goal, case.source, False, False)


def gap_past_a_corner():
    """A cell without elevation on the goal's side, reached from the source's side only by the diagonal
    (1, 0) -> (0, 1) past the barrier corners (0, 0) and (1, 1): the source's side is closed by barriers."""
    case = diagonal_wall()
    case.grid.elevation[0, 1] = np.nan
    return Case(case.grid, case.source, case.goal, False, False)


def source_without_elevation():
    z = np.zeros((21, 21))
    z[10, 2] = np.nan
    return Case(grid(z), (10, 2), (10, 18), False, True)


def goal_without_elevation():
    case = source_without_elevation()
    return Case(case.grid, case.goal, case.source, False, True)


def river_between_voids():
    """A river (barrier column 10) with a cell without elevation on each side: the voids do not join
    the sides, so the river alone rules a walk out."""
    z = np.zeros((21, 21))
    z[0, 0] = z[0, 20] = np.nan
    mask = np.zeros(z.shape, np.uint8)
    mask[:, 10] = BARRIER
    return Case(grid(z, mask), (10, 2), (10, 18), False, False)


RIDGE_ROWS = 21  # rows 0..20 carry the ridge; rows 21.. are flat


def steep_shortcut():
    """A north-south ridge 40 m high at 40% (within the limit) between source and goal; it ends at
    row 20, so a flat detour round its end exists and must win."""
    cols = np.arange(41)
    ridge = np.maximum(0., 40. - np.abs(cols - 20) * CELL * .4)
    z = np.zeros((33, 41))
    z[:RIDGE_ROWS] = ridge
    return Case(grid(z), (10, 5), (10, 35), True)


def rough(seed):
    """Random hills with barriers, UNKNOWN cells and missing elevation; feasibility is J0's verdict."""
    rng = np.random.default_rng(seed)
    z = np.cumsum(np.cumsum(rng.normal(0, 1.5, (25, 25)), 0), 1)
    z = (z - z.mean()) * .5
    z[rng.random(z.shape) < .03] = np.nan
    mask = rng.choice([0, BARRIER, UNKNOWN], size=z.shape, p=[.85, .1, .05]).astype(np.uint8)
    source, goal = (1, 1), (23, 22)
    for cell in (source, goal):
        z[cell], mask[cell] = 0. if np.isnan(z[cell]) else z[cell], 0
    return Case(grid(z, mask), source, goal, None)


FIXTURES = {f.__name__: f for f in (flat, slope_up, slope_down, saddle, narrow_pass, cliff, cliff_up, river,
                                    diagonal_wall, steep_shortcut, elevation_gap, gap_behind_wall, wall_behind_gap,
                                    gap_past_a_corner, source_without_elevation,
                                    goal_without_elevation, river_between_voids)}
FIXTURES |= {f"rough_{seed}": (lambda seed=seed: rough(seed)) for seed in range(6)}


# --- A local area on disk for least_effort.geodata and the walk benchmark ---

X0, Y0 = 450_000., 5_500_000.  # UTM 11N (EPSG:32611), the CRS aco_router picks at this longitude
AREA_ROWS, AREA_COLS = 50, 90


def plane(x, y):
    """The area's ground: rises 5% eastwards and 2% northwards from 500 m."""
    return 500. + .05 * (x - X0) + .02 * (y - (Y0 - AREA_ROWS * CELL))


def lonlat(x, y):
    from pyproj import Transformer
    return Transformer.from_crs(32611, 4326, always_xy=True).transform(x, y)


@dataclass
class Area:
    settings: object  # aco_router Settings
    lake: list  # projected ring of the lake

    def _write_layer(self, name, features, status="available", retrieved_at=1.):
        from aco_router import geodata
        bounds = geodata.search_bounds(self.settings)[2]
        path = Path(self.settings.work_dir) / "layers" / (geodata.cache_key([geodata.LAYERS[name], bounds]) + ".json")
        geodata.atomic_json(path, {"status": status, "layer": geodata.LAYERS[name], "retrieved_at": retrieved_at,
                                   "type": "FeatureCollection", "features": features})

    def write_layers(self, **features):
        """Cache water layers for the area (name -> list of projected rings) as load_layers stores them."""
        for name, rings in features.items():
            geometry = [{"type": "Polygon", "coordinates": [[list(lonlat(x, y)) for x, y in ring]]} for ring in rings]
            self._write_layer(name, [{"type": "Feature", "geometry": g, "properties": {}} for g in geometry])

    def write_roads(self, roads, retrieved_at=1.):
        """Cache the Digital Road Atlas layer: (properties, projected points) pairs as LineStrings."""
        self._write_layer("roads", [{"type": "Feature", "properties": props,
                                     "geometry": {"type": "LineString", "coordinates": [list(lonlat(x, y)) for x, y in points]}}
                                    for props, points in roads], retrieved_at=retrieved_at)

    def write_osm(self, ways, blocked=(), polygon=None):
        """An OpenStreetMap index (manifest and tiles) as osm.build_index writes it. ways: (way id, tags, node ids,
        projected points); blocked: node ids tagged barrier=wall; polygon: the extract boundary ([lon, lat] ring,
        default a box well round the area)."""
        from aco_router import geodata, osm
        root = osm.index_dir(self.settings)
        root.mkdir(parents=True, exist_ok=True)
        tiles = {}
        for way_id, tags, nodes, points in ways:
            geometry = [[round(v, 7) for v in lonlat(x, y)] for x, y in points]
            lons, lats = [g[0] for g in geometry], [g[1] for g in geometry]
            box = (min(lons), min(lats), max(lons), max(lats))
            record = dict(id=way_id, tags=tags, nodes=list(nodes), geometry=geometry, box=box,
                          tagged={str(n): {"barrier": "wall"} for n in nodes if n in blocked})
            for key in osm._tiles(*box):
                tiles.setdefault(key, []).append(record)
        for (x, y), records in tiles.items():
            geodata.atomic_json(root / f"{x}_{y}.json", records)
        if polygon is None:
            lon, lat = lonlat(X0, Y0)
            polygon = [[lon - 1, lat - 1], [lon + 1, lat - 1], [lon + 1, lat + 1], [lon - 1, lat + 1]]
        geodata.atomic_json(root / "manifest.json", dict(version=osm.INDEX_VERSION, source=osm.EXTRACT_URL, name=osm.EXTRACT_NAME,
                                                         polygon=[[polygon, False]], ways=len(ways), tiles=len(tiles),
                                                         osm_timestamp="2026-12-01T00:00:00Z", built_at=2.))


def local_area(tmp_path):
    """A planar 10 m GeoTIFF DEM (900 x 500 m) and settings for a walk across it (a 790 x 400 m area); a
    lake ring between the endpoints with land north and south of it, cached by Area.write_layers."""
    import rasterio
    from rasterio.transform import from_origin

    from aco_router.settings import Settings
    data = tmp_path / "dem"
    data.mkdir()
    cols, rows = np.meshgrid(np.arange(AREA_COLS), np.arange(AREA_ROWS))
    z = plane(X0 + (cols + .5) * CELL, Y0 - (rows + .5) * CELL).astype(np.float32)
    with rasterio.open(data / "area.tif", "w", driver="GTiff", width=AREA_COLS, height=AREA_ROWS, count=1,
                       dtype="float32", crs="EPSG:32611", transform=from_origin(X0, Y0, CELL, CELL), nodata=-9999) as dst:
        dst.write(z, 1)
    (slon, slat), (elon, elat) = lonlat(X0 + 255, Y0 - 255), lonlat(X0 + 645, Y0 - 255)
    settings = Settings.from_dict(dict(start_lat=slat, start_lon=slon, end_lat=elat, end_lon=elon, data_dir=str(data),
                                       work_dir=str(tmp_path / "work"), resolution_m=10, buffer_m=200))
    lake = [(X0 + 400, Y0 - 150), (X0 + 500, Y0 - 150), (X0 + 500, Y0 - 350), (X0 + 400, Y0 - 350)]
    return Area(settings, lake)
