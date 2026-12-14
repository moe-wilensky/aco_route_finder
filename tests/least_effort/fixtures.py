"""Synthetic walking grids (10 m cells) for the native search and the J0 reference.

Each fixture is a `Case`: the grid, source and goal cells, whether a path exists under the
default effort settings (45% grade limits) and, for some without one, whether missing elevation may hide it.
NETWORK_FIXTURES add a pedestrian network built by `least_effort.network.build` from synthetic lines.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from least_effort import network as networks
from least_effort.contract import BARRIER, SURFACES, UNKNOWN, TerrainGrid

CELL = 10.


@dataclass
class Case:
    grid: TerrainGrid
    source: tuple
    goal: tuple
    feasible: bool
    coverage_gap: bool | None = None
    network: object = None  # contract.Network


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


# --- Networks (cell (row, col) has its top-left corner at x = 10 col, y = -10 row) ---

SMOOTHING_M = 30.
ROAD, TRAIL, ROUGH, ABANDONED = (SURFACES.index(name) for name in SURFACES)


def road(points, surface=ROAD, source="road", **kw):
    return networks.Line(source, np.asarray(points, float), surface, **kw)


def with_network(case, lines, smoothing_m=SMOOTHING_M):
    case.network = networks.build(lines, case.grid, smoothing_m)
    return case


def _cliff_grid():
    """Foot rows 0-6 at 0 m, top rows 7-14 at 20 m (200% between them), joined by a ramp in columns 24-29
    rising 2.5 m a row from row 2."""
    z = np.zeros((15, 30))
    z[7:] = 20.
    z[:, 24:] = np.clip((np.arange(15)[:, None] - 2) * 2.5, 0., 20.)
    return grid(z)


def road_below_cliff():
    """A road along the cliff foot (row 5); the goal is on the top. The walk follows the road to the ramp."""
    return with_network(Case(_cliff_grid(), (5, 1), (12, 3), True), [road([(12, -52), (252, -52)])])


def road_on_cliff_edge():
    """The road on the boundary between the foot and the top (y = -70): its edges' cells are the top's row 7,
    whose connectors climb 10 m in about 7 m, past the limit, except on the ramp."""
    return with_network(Case(_cliff_grid(), (5, 1), (12, 3), True), [road([(12, -70), (252, -70)])])


def abandoned_road(factor=None):
    """Flat ground; a winding abandoned road (two legs of about 187 m) between points near source and goal,
    against 360 m straight through the cells."""
    case = Case(grid(np.zeros((21, 41))), (10, 2), (10, 38), True)
    return with_network(case, [road([(22, -102), (205, -52), (388, -102)], ABANDONED, "abandoned")])


def hairpin():
    """A road east along y = -252 with a hairpin north to y = -35 between x = 155 and x = 245: the walk leaves
    it at the hairpin's foot, crosses 90 m of cells and rejoins it."""
    points = [(3, -252), (155, -252), (155, -35), (245, -35), (245, -252), (407, -252)]
    return with_network(Case(grid(np.zeros((31, 41))), (25, 1), (25, 39), True), [road(points)])


def _bridge_lines(y, x0, x1):
    """Approach roads to x0 and from x1, and a bridge between them, along y."""
    return [road([(x0 - 75, y), (x0, y)], source="west"), road([(x0, y), (x1, y)], source="bridge", bridge=True),
            road([(x1, y), (x1 + 75, y)], source="east")]


def bridge_over_river():
    """A barrier river (column 10) crossed only by a bridge (x 95-115 on row 10) with approach roads."""
    mask = np.zeros((21, 21), np.uint8)
    mask[:, 10] = BARRIER
    return with_network(Case(grid(np.zeros((21, 21)), mask), (10, 2), (10, 18), True), _bridge_lines(-105, 95, 115))


def bridge_over_gorge():
    """A dry gorge (columns 9-11, 20 m deep in rows 0-6, its floor rising 2.5 m a row to the plain at row 14)
    under a bridge on row 3. The goal is on the gorge floor below the deck: reached by the slope, never the deck."""
    z = np.zeros((21, 21))
    z[:, 9:12] = np.minimum(0., -20. + np.maximum(0, np.arange(21) - 6) * 2.5)[:, None]
    return with_network(Case(grid(z), (3, 2), (3, 10), True), _bridge_lines(-35, 85, 125))


def bridge_to_a_gap():
    """bridge_over_river with a band without elevation (column 14) east of the river: no walk as loaded, and
    only the bridge leads from the source to the gap, so only a coverage flood that walks the network can
    tell that the data may hide one (without the network the walk is plainly infeasible)."""
    case = bridge_over_river()
    z = case.grid.elevation.astype(float)
    z[:, 14] = np.nan
    return with_network(Case(grid(z, case.grid.mask), (10, 2), (10, 18), False, True), _bridge_lines(-105, 95, 115))


def crossing(barrier=False, bridge=False):
    """Two roads crossing in cell (10, 10) without a junction: A east along y = -103 (row 10), B south along
    x = 103 (column 10); every other cell is a barrier. Switching costs A's connector at (100, -103) and B's
    at (103, -100), each sqrt(29) m off-network. barrier: the crossing cell is a barrier too; bridge: B is a
    bridge (no connectors)."""
    mask = np.full((21, 21), BARRIER, np.uint8)
    mask[10, :] = mask[:, 10] = 0
    if barrier:
        mask[10, 10] = BARRIER
    lines = [road([(3, -103), (207, -103)], source="A"), road([(103, -3), (103, -207)], source="B", bridge=bridge)]
    return with_network(Case(grid(np.zeros((21, 21)), mask), (10, 0), (20, 10), not barrier), lines)


def random_network(case, seed):
    """Random lines (some bridges, some surfaces of each class) over a fixture's grid; a few nodes lose their height."""
    rng = np.random.default_rng(seed)
    rows, cols = case.grid.shape
    lines = []
    for k in range(8):
        points = np.column_stack([rng.uniform(0, cols * CELL, 5), -rng.uniform(0, rows * CELL, 5)])
        lines.append(road(points, int(rng.integers(len(SURFACES))), f"line{k}", bridge=k == 0))
    lines.append(road([case.grid.centre(*case.source), case.grid.centre(*case.goal)], ROAD, "direct"))
    case = with_network(case, lines)
    case.network.node_z[rng.random(len(case.network.node_z)) < .03] = np.nan
    return case


NETWORK_FIXTURES = {f.__name__: f for f in (road_below_cliff, road_on_cliff_edge, abandoned_road, hairpin,
                                            bridge_over_river, bridge_over_gorge, bridge_to_a_gap, crossing)}
NETWORK_FIXTURES |= {"crossing_barrier": lambda: crossing(barrier=True), "crossing_bridge": lambda: crossing(bridge=True)}
NETWORK_FIXTURES |= {f"rough_{seed}_network": (lambda seed=seed: random_network(rough(seed), seed)) for seed in range(6)}


# --- Coverage: a walk of 10 cells east through the middle of a 41 x 41 flat field, far enough from the
# grid's edge that no walk leaving it could be cheaper (optimal); each variant adds one gap near the walk or
# away from it. COVERAGE_FIXTURES: name -> (factory, the expected status, the flags set) ---

def open_field(z=None, mask=None, cols=41):
    return Case(grid(np.zeros((41, cols)) if z is None else z, mask), (20, 15), (20, 25), True)


def void_row(offset):
    """Cells without elevation along row 20 - offset, columns 10-30, beside the walk."""
    z = np.zeros((41, 41))
    z[20 - offset, 10:31] = np.nan
    return open_field(z)


def unknown_cell(row):
    """One UNKNOWN cell in column 20 (the walk runs along row 20)."""
    mask = np.zeros((41, 41), np.uint8)
    mask[row, 20] = UNKNOWN
    return open_field(mask=mask)


def road_across_field():
    """A road along the walk's row, from just west of the source to just east of the goal."""
    return with_network(open_field(), [road([(143, -203), (267, -203)])])


def nan_bridge_node():
    """A bridge two rows north of the walk (y = -185, x 180-230, approach roads beyond) whose node at x = 210
    lacks a height: bridges have no connectors, so only the bridge's edges border it."""
    case = with_network(open_field(), _bridge_lines(-185, 180, 230))
    case.network.node_z[np.flatnonzero((case.network.nodes == (210., -185.)).all(axis=1))] = np.nan
    return case


def nan_road(y):
    """A road along y (x 170-240) none of whose nodes has a height: only connectors from cells border it."""
    case = with_network(open_field(), [road([(170, y), (240, y)])])
    case.network.node_z[:] = np.nan
    return case


def road_into_void():
    """A road from row 19 (beside the walk) north into cell (17, 20), which lacks elevation and is ringed by
    barriers: only the road's connector into it borders it (node heights set to 0; the DEM is NaN there)."""
    z, mask = np.zeros((41, 41)), np.zeros((41, 41), np.uint8)
    mask[16:19, 19:22] = BARRIER
    mask[17, 20], z[17, 20] = 0, np.nan
    case = with_network(open_field(z, mask), [road([(205, -198), (205, -174)])])
    case.network.node_z[:] = 0.
    return case


def road_off_edge(end_x=300.):
    """A 41 x 28 field whose east edge column (27) is a river; a road east along the goal's row (y = -203) from
    x = 252, across the river and out of the grid at x = 280 (end_x past it; 279: it ends a metre short): no
    edge cell lies near the walk, but the road's boundary vertex does."""
    mask = np.zeros((41, 28), np.uint8)
    mask[:, 27] = BARRIER
    return with_network(open_field(np.zeros((41, 28)), mask, cols=28), [road([(252, -203), (end_x, -203)])])


COVERAGE_FIXTURES = {
    "open_field": (open_field, "optimal", ()),
    "void_beside": (lambda: void_row(2), "incomplete_coverage", ("elevation_gap",)),
    "void_away": (lambda: void_row(8), "optimal", ()),
    "edge_near": (lambda: open_field(cols=28), "incomplete_coverage", ("grid_edge",)),  # goal 2 cells from it
    "unknown_on_path": (lambda: unknown_cell(20), "incomplete_coverage", ("unknown_cells_on_path",)),
    "unknown_off_path": (lambda: unknown_cell(10), "optimal", ()),
    "road_across_field": (road_across_field, "optimal", ()),
    "nan_bridge_node": (nan_bridge_node, "incomplete_coverage", ("elevation_gap",)),
    "nan_road_beside": (lambda: nan_road(-183), "incomplete_coverage", ("elevation_gap",)),
    "nan_road_away": (lambda: nan_road(-53), "optimal", ()),
    "road_into_void": (road_into_void, "incomplete_coverage", ("elevation_gap",)),
    "road_off_edge": (road_off_edge, "incomplete_coverage", ("grid_edge",)),
    "road_short_of_edge": (lambda: road_off_edge(279.), "optimal", ()),
}


# --- Infeasible walks: whether a walk leaving the grid might join the ends (grid_edge in an auto area).
# EXHAUSTED_FIXTURES: name -> (factory, the expected status in an auto area, grid_edge) ---

def moat(goal_inside=True):
    """A 21 x 21 field with a barrier ring round cell (10, 10) (rows and columns 9-11); the goal inside it
    (goal_inside) or the source: one end's states hold no edge cell."""
    mask = np.zeros((21, 21), np.uint8)
    mask[9:12, 9:12] = BARRIER
    mask[10, 10] = 0
    ends = ((2, 2), (10, 10)) if goal_inside else ((10, 10), (2, 2))
    return Case(grid(np.zeros((21, 21)), mask), *ends, False, False)


def road_out_of_moat():
    """moat's goal with a road from its cell east across the ring and a river along row 10 (columns 9-20) out
    of the grid at x = 210: the road enters no open cell past the ring, so it gives no walk, but its boundary
    vertex puts the goal's states on the grid's edge."""
    case = moat()
    case.grid.mask[10, 9:] = BARRIER
    case.grid.mask[10, 10] = 0
    return with_network(case, [road([(102, -105), (230, -105)])])  # off the centre: a connector


def wall_across():
    """bridge_over_river without its bridge: a river down column 10 splits the grid; both sides reach its edge."""
    mask = np.zeros((21, 21), np.uint8)
    mask[:, 10] = BARRIER
    return Case(grid(np.zeros((21, 21)), mask), (10, 2), (10, 18), False, False)


EXHAUSTED_FIXTURES = {
    "wall_across": (wall_across, "incomplete_coverage", True),
    "moat_goal": (moat, "infeasible", False),
    "moat_source": (lambda: moat(goal_inside=False), "infeasible", False),
    "road_out_of_moat": (road_out_of_moat, "incomplete_coverage", True),
}


def enclosed_goal(source):
    """A 201 x 201 flat grid whose goal (5, 195) is ringed by cells without elevation: the search settles the
    goal alone and the coverage flood from the source decides."""
    z = np.zeros((201, 201))
    z[4:7, 194:197] = np.nan
    z[5, 195] = 0.
    return Case(grid(z), source, (5, 195), False, True)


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
