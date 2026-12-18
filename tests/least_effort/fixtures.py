"""Synthetic walking grids (10 m cells) for the native search and the J0 reference.

Each fixture is a `Case`: the grid, source and goal cells, whether a path exists under the
default effort settings (45% grade limits) and, for some without one, whether missing elevation may hide it.
NETWORK_FIXTURES add a pedestrian network built by `least_effort.network.build` from synthetic lines.
"""
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import shapely

from least_effort import network as networks
from least_effort.exclusions import Exclusions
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

def open_field(z=None, mask=None, cols=41, source=(20, 15), goal=(20, 25)):
    return Case(grid(np.zeros((41, cols)) if z is None else z, mask), source, goal, True)


def edge_up_slope():
    """A 41 x 28 field rising 1 m a cell (10%) to the east, the goal 2 cells from the east edge: the flat bound
    (Phase 2) flags the edge, the elevation-aware one sees that a walk out over the rise costs more."""
    return open_field(np.tile(np.arange(28.), (41, 1)), cols=28)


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
    """A 41 x 28 field whose east edge column (27) is a river; the walk from (20, 16) to (20, 26) beside it; a
    road east along the goal's row (y = -203) from x = 252, across the river and out of the grid at x = 280
    (end_x past it; 279: it ends a metre short): no edge cell lies near enough the walk, but the road's boundary
    vertex does."""
    mask = np.zeros((41, 28), np.uint8)
    mask[:, 27] = BARRIER
    field = open_field(np.zeros((41, 28)), mask, cols=28, source=(20, 16), goal=(20, 26))
    return with_network(field, [road([(252, -203), (end_x, -203)])])


COVERAGE_FIXTURES = {
    "open_field": (open_field, "optimal", ()),
    "void_beside": (lambda: void_row(2), "incomplete_coverage", ("elevation_gap",)),
    "void_away": (lambda: void_row(8), "optimal", ()),
    # The goal 2 cells from the edge: level ground costs about twice the flat bound, so no walk out is cheaper.
    "edge_near": (lambda: open_field(cols=28), "optimal", ()),
    "edge_at_goal": (lambda: open_field(cols=26), "incomplete_coverage", ("grid_edge",)),  # the goal on it
    "edge_up_slope": (edge_up_slope, "optimal", ()),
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
        """Cache water layers for the area (name -> list of projected rings; streams: (projected points, magnitude)
        pairs) as load_layers stores them."""
        for name, items in features.items():
            if name == "streams":
                self._write_layer(name, [{"type": "Feature", "properties": {"STREAM_MAGNITUDE": magnitude,
                                                                            "GNIS_NAME": "Test Creek"},
                                          "geometry": {"type": "LineString", "coordinates": [list(lonlat(x, y)) for x, y in points]}}
                                         for points, magnitude in items])
                continue
            geometry = [{"type": "Polygon", "coordinates": [[list(lonlat(x, y)) for x, y in ring]]} for ring in items]
            self._write_layer(name, [{"type": "Feature", "geometry": g, "properties": {"GNIS_NAME_1": f"Test {name}"}}
                                     for g in geometry])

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


    def write_road_tiles(self, roads, box, skip=(), retrieved_at=1.):
        """Cache the Digital Road Atlas as least_effort.geodata.road_tiles reads it: the same (properties,
        projected points) lines in every 10 km tile over `box` (projected), but the tiles in `skip` ((x, y)
        tile indices: left unloaded)."""
        import math

        from aco_router import geodata
        from rasterio.warp import transform_bounds

        from least_effort.geodata import ROAD_TILE_M
        features = [{"type": "Feature", "properties": props,
                     "geometry": {"type": "LineString", "coordinates": [list(lonlat(x, y)) for x, y in points]}}
                    for props, points in roads]
        xmin, ymin, xmax, ymax = box
        for x in range(math.floor(xmin / ROAD_TILE_M), math.ceil(xmax / ROAD_TILE_M)):
            for y in range(math.floor(ymin / ROAD_TILE_M), math.ceil(ymax / ROAD_TILE_M)):
                if (x, y) in skip:
                    continue
                part = (x * ROAD_TILE_M, y * ROAD_TILE_M, (x + 1) * ROAD_TILE_M, (y + 1) * ROAD_TILE_M)
                bbox = transform_bounds("EPSG:32611", 4326, *part, densify_pts=21)
                path = Path(self.settings.work_dir) / "layers" / (geodata.cache_key([geodata.LAYERS["roads"], bbox]) + ".json")
                geodata.atomic_json(path, {"status": "available", "layer": geodata.LAYERS["roads"],
                                           "retrieved_at": retrieved_at, "type": "FeatureCollection", "features": features})


def write_extract(path, nodes, ways):
    """An .osm.pbf: nodes (id, x, y, tags) at projected points, ways (id, node ids, tags)."""
    import osmium
    from osmium.osm.mutable import Node, Way
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with osmium.SimpleWriter(str(path)) as out:
        for node_id, x, y, tags in nodes:
            out.add_node(Node(id=node_id, location=lonlat(x, y), tags=tags))
        for way_id, refs, tags in ways:
            out.add_way(Way(id=way_id, nodes=list(refs), tags=tags))


def dra(line_id, cls="local", surface="paved", kind="Road"):
    """Digital Road Atlas properties of a line."""
    return {"DIGITAL_ROAD_ATLAS_LINE_ID": line_id, "FEATURE_TYPE": kind, "ROAD_CLASS": cls, "ROAD_SURFACE": surface}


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


# --- Vehicle networks (3a). Lengths are whole metres along axis-parallel lines, so every edge's length,
# minutes and effort are the same doubles for the native search, J0 and replay; caps lie between drives'
# totals. Default DriveParams: paved local 50 km/h at 0.10, loose resource 40 km/h at 0.15, rough 20 at 0.20. ---

from least_effort import vehicle as vehicles  # noqa: E402
from least_effort.contract import DriveParams, VehicleNetwork  # noqa: E402
from least_effort.settings import Settings  # noqa: E402


@dataclass
class DriveCase:
    vehicle: VehicleNetwork
    start: int
    params: DriveParams
    points: dict  # name -> vertex
    grid: TerrainGrid = None
    ped: object = None  # contract.Network


def drive_params(**caps):
    """Default settings' tables with caps (max_drive_min, max_drive_m)."""
    params = DriveParams.from_settings(Settings())
    params.max_drive_m, params.max_drive_min = 0., 0.
    for name, value in caps.items():
        setattr(params, name, float(value))
    return params


def far_grid():
    """A one-cell walk grid far from the roads: no cell-boundary vertices, no stops."""
    return TerrainGrid(np.zeros((1, 1)), np.zeros((1, 1)), CELL, 1e6, 1e6, "EPSG:3005")


AREA = (-1e7, -1e7, 1e7, 1e7)


def road_line(source, points, road_class="local", surface="paved", kind="road", access=""):
    return vehicles.RoadLine(source, np.asarray(points, float),
                             vehicles.classify_dra_vehicle(kind, road_class, surface, access))


def vertex_at(vehicle, xy):
    """The vertex at a point (the first of several, e.g. a closed gate's two)."""
    gaps = np.hypot(*(vehicle.nodes - np.asarray(xy, float)).T)
    v = int(np.argmin(gaps))
    assert gaps[v] < 1e-6, f"no vertex at {xy}"
    return v


def vertices_at(vehicle, xy):
    return [int(v) for v in np.flatnonzero(np.hypot(*(vehicle.nodes - np.asarray(xy, float)).T) < 1e-6)]


def _case(lines, start, points, osm=None, params=None, grid_=None, ped=None):
    g = grid_ or far_grid()
    built, _ = vehicles.build(lines, AREA, g, ped, osm)
    return DriveCase(built, vertex_at(built, start), params or drive_params(),
                     {name: vertex_at(built, xy) for name, xy in points.items()}, g, ped)


# Two drives from S (0, 0) to J (1000, 0): A paved local over 3000 m (3.6 min, effort 0.36: cheap but slow),
# B loose resource over 2000 m (3.0 min, effort 0.45: dear but fast); J -> P (2000, 0) paved, 1000 m.
def _two_drives():
    return [road_line("dra:A", [(0, 0), (0, 1000), (1000, 1000), (1000, 0)]),
            road_line("dra:B", [(0, 0), (0, -500), (1000, -500), (1000, 0)], "resource", "loose"),
            road_line("dra:JP", [(1000, 0), (2000, 0)])]


def competing_drives(max_drive_min=0.):
    """No cap: A to J is cheapest. max_drive_min 3.3: only B arrives in time. 2.5: J is out of reach."""
    return _case(_two_drives(), (0, 0), {"J": (1000, 0), "P": (2000, 0), "A": (0, 1000), "B": (0, -500)},
                 params=drive_params(max_drive_min=max_drive_min))


def junction_budget(max_drive_m=3500.):
    """With max_drive_km 3.5, A reaches J cheaper (3000 m) but has 500 m left; only B (2000 m) has the 1000 m to
    P: P is reached via B while J's best arrival stays A's. Caps off (0): A alone serves J and P."""
    return _case(_two_drives(), (0, 0), {"J": (1000, 0), "P": (2000, 0), "A": (0, 1000), "B": (0, -500)},
                 params=drive_params(max_drive_m=max_drive_m))


def _osm_way(points, **tags):
    return vehicles.OsmWay(np.asarray(points, float), tags)


def access_policies():
    """S (0, 0) to P (4000, 0). A closed gate (2000, 0) on the direct road; a rough resource shortcut S -> M
    (0, 100) and an unknown gate (2000, 100) on the road M -> P (primary: 0.552); a confirmed detour by y = -3000
    (10 km, 1.2). Primary takes the shortcut and the unknown gate, conservative the detour, neither the closed
    gate; both may drive up to it."""
    lines = [road_line("dra:direct", [(0, 0), (4000, 0)]),
             road_line("dra:shortcut", [(0, 0), (0, 100)], "resource", "rough"),
             road_line("dra:gated", [(0, 100), (4000, 100), (4000, 0)]),
             road_line("dra:detour", [(0, 0), (0, -3000), (4000, -3000), (4000, 0)])]
    osm = vehicles.OsmData(
        [_osm_way([(0, 0), (4000, 0)], highway="unclassified"), _osm_way([(0, 100), (4000, 100)], highway="unclassified")],
        [vehicles.OsmBarrier((2000, 0), {"barrier": "gate", "access": "no"}, (0,)),
         vehicles.OsmBarrier((2000, 100), {"barrier": "gate"}, (1,))])
    return _case(lines, (0, 0), {"P": (4000, 0), "M": (0, 100), "closed": (2000, 0), "unknown": (2000, 100)}, osm)


def one_way():
    """Two roads between S (0, 0) and P (1000, 0): the short one (y = 0) follows an OSM oneway way digitised
    S -> P; the long one (by y = 500, 2000 m) has no OSM way: two-way, direction assumed. A third road P -> Q
    (2000, 0) is digitised P -> Q but its OSM way runs Q -> P with oneway=yes: one-way Q -> P."""
    lines = [road_line("dra:short", [(0, 0), (1000, 0)]),
             road_line("dra:long", [(0, 0), (0, 500), (1000, 500), (1000, 0)]),
             road_line("dra:back", [(1000, 0), (2000, 0)])]
    osm = vehicles.OsmData([_osm_way([(0, 3), (1000, 3)], highway="tertiary", oneway="yes"),
                            _osm_way([(2000, -2), (1000, -2)], highway="tertiary", oneway="yes")])
    return _case(lines, (1000, 0), {"S": (0, 0), "P": (1000, 0), "Q": (2000, 0)}, osm)


def osm_transfer():
    """A main road (0, 0) -> (1000, 0) and a side road leaving it at (500, 0) northwards. The side road's OSM way
    lies 12 m east of it, so its gate (access=no) 10 m from the main road is nearer the main road; but the way
    leaves the main road within the gate's window, so the gate closes the side road, not the main one. An
    oneway OSM way at 40 degrees across the main road sets no direction."""
    lines = [road_line("dra:main", [(0, 0), (1000, 0)]), road_line("dra:side", [(500, 0), (500, 400)])]
    slant = np.array([(0, 0), (math.cos(math.radians(40)), math.sin(math.radians(40)))]) * 600 + (300, -200)
    osm = vehicles.OsmData([_osm_way([(512, 0), (512, 400)], highway="track"),
                            _osm_way(slant, highway="tertiary", oneway="yes")],
                           [vehicles.OsmBarrier((512, 10), {"barrier": "gate", "access": "no"}, (0,))])
    return _case(lines, (0, 0), {"E": (1000, 0), "junction": (500, 0), "N": (500, 400), "gate": (500, 10)}, osm)


def gate_on_the_main_road():
    """osm_transfer's gate moved onto a way along the main road: within the window the way follows the main
    road, so the gate closes it."""
    lines = [road_line("dra:main", [(0, 0), (1000, 0)]), road_line("dra:side", [(500, 0), (500, 400)])]
    osm = vehicles.OsmData([_osm_way([(0, 8), (1000, 8)], highway="tertiary")],
                           [vehicles.OsmBarrier((520, 8), {"barrier": "gate", "access": "no"}, (0,))])
    return _case(lines, (0, 0), {"E": (1000, 0), "N": (500, 400)}, osm)


def parking_grid():
    """A 30 x 30 flat grid (x 0..300, y 0..-300)."""
    return grid(np.zeros((30, 30)))


def parking_classes():
    """Lines across a 300 m grid, each with its pedestrian twin: a highway (y = -15), a bridge (y = -45), a
    tunnel (y = -75; walkers have no twin, so no stops), a loose resource road (y = -105: confirmed stops), a
    rough local road (y = -135: uncertain stops), and a documented parking point 15 m off the rough road at
    x = 155 (inserted, confirmed after attach)."""
    specs = [("dra:hwy", -15, "highway", "paved", "road"), ("dra:bridge", -45, "local", "paved", "bridge"),
             ("dra:tunnel", -75, "local", "paved", "tunnel"), ("dra:fsr", -105, "resource", "loose", "road"),
             ("dra:rough", -135, "local", "rough", "road")]
    g = parking_grid()
    lines, walk = [], []
    for source, y, cls, surface, kind in specs:
        points = [(-500, y), (800, y)]
        lines.append(road_line(source, points, cls, surface, kind))
        ped_kind = networks.classify_dra(kind, cls, surface)
        if ped_kind is not None:
            walk.append(networks.Line(source, np.asarray(points, float), ped_kind[0], bridge=ped_kind[1]))
    ped = networks.build(walk, g, SMOOTHING_M)
    osm = vehicles.OsmData(parking=[(155, -150)])
    built, _ = vehicles.build(lines, AREA, g, ped, osm)
    return DriveCase(built, vertex_at(built, (-500, -105)), drive_params(), {"parking": vertex_at(built, (155, -135))},
                     g, ped)


def origin_snap():
    """Two parallel roads: dra:near at y = 0 and dra:far at y = 50, from x 0 to 1000."""
    return _case([road_line("dra:near", [(0, 0), (1000, 0)]), road_line("dra:far", [(0, 50), (1000, 50)])],
                 (0, 0), {})


def equal_effort():
    """Effort fractions 0 under max_drive_km 5: two roads S (0, 0) -> T (1000, 0) of equal effort, a straight poor
    one (1000 m, 6 min) and a paved highway by y = 500 (2000 m, 1.33 min): the faster arrival is reported."""
    params = drive_params(max_drive_m=5000)
    params.effort = np.zeros_like(params.effort)
    return _case([road_line("dra:slow", [(0, 0), (1000, 0)], "local", "seasonal"),
                  road_line("dra:fast", [(0, 0), (0, 500), (1000, 500), (1000, 0)], "highway")],
                 (0, 0), {"T": (1000, 0)}, params=params)


VEHICLE_FIXTURES = {
    "competing_drives": competing_drives, "competing_drives_cap": lambda: competing_drives(3.3),
    "competing_drives_below": lambda: competing_drives(2.5), "junction_budget": junction_budget,
    "junction_budget_uncapped": lambda: junction_budget(0.), "access_policies": access_policies, "one_way": one_way,
    "osm_transfer": osm_transfer, "gate_on_the_main_road": gate_on_the_main_road, "parking_classes": parking_classes, "origin_snap": origin_snap,
    "equal_effort": equal_effort,
}


# --- Journeys: drive, park, walk. Roads are DRA-like lines, each with its pedestrian twin where walkers may use
# it; the car starts at S (15, -160), 15 m south of the origin cell (14, 1) of a 15 x 120 field (x 0..1200,
# y 0..-150), unless a case says otherwise. JOURNEY_FIXTURES: name -> factory of a JourneyCase ---

from least_effort.settings import Drive  # noqa: E402

S = (15., -160.)
ORIGIN = (15., -145.)
GOAL = (1105., -55.)  # cell (5, 110)


@dataclass
class JourneyCase:
    grid: TerrainGrid
    ped: object  # contract.Network
    vehicle: VehicleNetwork
    origin: tuple
    destination: tuple
    drive: Drive
    expect: dict  # what the case is about: e.g. {"primary": "dra:B"} (a road the primary drive takes)
    exclusions: object = None  # exclusions.Exclusions the networks were built with (A3)


def journey_drive(**values):
    """Default drive settings with some changed (caps off unless given)."""
    out = Drive()
    out.max_drive_km = 0.
    for name, value in values.items():
        setattr(out, name, value)
    out.validate()
    return out


# The car starts on a ramp (drivable, not walked) this far from the origin, running to the roads' start: on the
# grid's edge below an origin in the bottom row, so no sliver of road lies inside the grid (J0's exact-minute drive
# labels multiply on short edges).
SPUR_M = 5.


def journey_case(roads, destination=GOAL, z=None, origin=ORIGIN, area=AREA, osm=None, expect=None, mask=None,
                 start=S, spur=True, exclusions=(), **drive):
    """roads: (source, points, road_class, surface, kind) on a field of z (default flat 15 x 120) and mask. spur: a
    ramp dra:ramp from SPUR_M beside the origin (towards `start`) to `start`, where the roads begin outside the
    grid: the car's start lies in the grid, so the walk to it can be checked, and walkers never use the ramp.
    exclusions: boxes (xmin, ymin, xmax, ymax) or rings [(x, y), ...] the user excludes (A3)."""
    g = grid(np.zeros((15, 120)) if z is None else z, mask)
    if spur:
        o, s = np.asarray(origin, float), np.asarray(start, float)
        foot = o + (s - o) / np.hypot(*(s - o)) * SPUR_M
        roads = [("dra:ramp", [tuple(foot), tuple(s)], "ramp", "paved", "road"), *roads]
    lines, walk = [], []
    for source, points, cls, surface, kind in roads:
        lines.append(road_line(source, points, cls, surface, kind))
        ped_kind = networks.classify_dra(kind, cls, surface)
        if ped_kind is not None:
            walk.append(networks.Line(source, np.asarray(points, float), ped_kind[0], bridge=ped_kind[1]))
    excluded = Exclusions([shapely.Polygon(e) if isinstance(e[0], (tuple, list)) else shapely.box(*e)
                           for e in exclusions]) if exclusions else None
    ped = networks.build(walk, g, SMOOTHING_M, exclusions=excluded)
    built, _ = vehicles.build(lines, area, g, ped, osm, exclusions=excluded)
    built, ped = vehicles.attach(built, ped)
    return JourneyCase(g, ped, built, origin, destination, journey_drive(**drive), expect or {}, excluded)


def paved(source, points):
    return source, points, "local", "paved", "road"


def competing_journeys(max_drive_min=0., z=None, mask=None, expect=None):
    """Two drives to roads that end 50 m either side of the goal's column: A paved by y = -1600 (6010 m, 7.2 min,
    effort 0.72), B a loose resource road by y = -1200 (3280 m, 4.92 min, effort 0.738). No cap: A; under
    max_drive_min 6: only B arrives in time."""
    expect = {"primary": "dra:A" if not max_drive_min else "dra:B"} | (expect or {})
    return journey_case([paved("dra:A", [S, (-1000, -160), (-1000, -1600), (1055, -1600), (1055, -100)]),
                         ("dra:B", [S, (600, -160), (600, -1200), (1155, -1200), (1155, -100)], "resource", "loose", "road")],
                        z=z, mask=mask, max_drive_min=max_drive_min, expect=expect)


def walled_origin(void=False):
    """competing_journeys with column 5 a river (void: without elevation) from edge to edge: no walk leaves the
    origin's side, so walk_only is exhausted: both its ends reach the grid's edge (incomplete in an auto area);
    without elevation the flood would join them (incomplete either way). The drives cross on the roads."""
    z, mask = np.zeros((15, 120)), np.zeros((15, 120), np.uint8)
    if void:
        z[:, 5] = np.nan
    else:
        mask[:, 5] = BARRIER
    return competing_journeys(z=z, mask=mask, expect={"walk_only": "exhausted"})


def gap_by_stop():
    """competing_journeys with cells without elevation in row 7, columns 112-118, beside the walk from A's
    stops to the goal: the primary journey (a comparison of many seeds) borders the gap."""
    z = np.zeros((15, 120))
    z[7, 112:119] = np.nan
    return competing_journeys(z=z, expect={"elevation_gap": True})


def ringed_goal(void=False):
    """competing_journeys with the goal's cell (5, 110) ringed by barriers (void: by cells without elevation): no
    walk reaches it, so every comparison is exhausted, the primary and conservative ones with several starts (the
    origin and the stops). Barriers: infeasible (the goal's region holds no edge cell); without elevation the
    flood from each comparison's starts meets the goal (incomplete_coverage)."""
    z, mask = np.zeros((15, 120)), np.zeros((15, 120), np.uint8)
    ring = (slice(4, 7), slice(109, 112))
    if void:
        z[ring] = np.nan
        z[5, 110] = 0.
    else:
        mask[ring] = BARRIER
        mask[5, 110] = 0
    return competing_journeys(z=z, mask=mask, expect={name: "exhausted" for name in ("primary", "walk_only",
                                                                                     "conservative")})


def park_outside():
    """A 40 x 120 field (y 0..-400), the destination (905, -205) 200 m from every edge but the east one. A road N
    runs outside the grid (west of it, then 5 m north of its top edge) to (905, 5); the road into the grid, F,
    comes up from the south to (1105, -305), 224 m from the destination. Parking on N and walking 210 m in
    might be cheaper than any journey the grid holds: grid_edge, which no stop inside the grid sets."""
    return journey_case([paved("dra:F", [S, (15, -450), (1105, -450), (1105, -305)]),
                         paved("dra:N", [S, (-50, -160), (-50, 5), (905, 5)])], destination=(905., -205.),
                        z=np.zeros((40, 120)), expect={"primary": "dra:F", "outside": True})


def junction_journey(max_drive_km=3.5):
    """A (paved, 3000 m) reaches J (1105, -1100) cheaper than B (loose resource, 2030 m), but the road JP on to the
    grid (J -> (1105, -100), its first stop 950 m on) is out of A's reach under max_drive_km 3.5: the journey
    drives B; without the cap A."""
    return journey_case([paved("dra:A", [S, (15, -1585), (1105, -1585), (1105, -1100)]),
                         ("dra:B", [S, (600, -160), (600, -1100), (1105, -1100)], "resource", "loose", "road"),
                         paved("dra:JP", [(1105, -1100), (1105, -100)])],
                        max_drive_km=max_drive_km, expect={"primary": "dra:B" if max_drive_km else "dra:A"})


def expensive_first_stop():
    """The road nearest the goal (N, ending 45 m from it) is a 100 km loop (effort about 12); a cheap road F
    reaches the grid at x = 600 (about 500 m of walking): the search settles N's stops first but F wins."""
    return journey_case([paved("dra:N", [S, (15, -50000), (1105, -50000), (1105, -100)]),
                         paved("dra:F", [S, (600, -160), (600, -100)])], expect={"primary": "dra:F"})


def road_behind_cliff():
    """_cliff_grid (foot rows 0-6 at 0 m, top rows 7-14 at 20 m, a ramp in columns 24-29); the goal on the top
    at (12, 3). Road A ends on the foot 60 m below the goal (a walk round by the ramp); road B reaches the top
    from the east and ends 125 m from it. The car starts at (-30, -25), 35 m west of the origin (2, 0)."""
    start = (-30., -25.)
    return journey_case([paved("dra:A", [start, (-30, -65), (50, -65)]),
                         paved("dra:B", [start, (-200, -25), (-200, -400), (400, -400), (400, -135), (160, -135)])],
                        destination=(35., -125.), z=_cliff_grid().elevation, origin=(5., -25.), start=start,
                        expect={"primary": "dra:B"})


def drive_only(destination=(1109., -84.)):
    """A paved road S -> (1105, -160) -> (1105, -60). A destination 4 m from it joins it: a stop is made where it
    joins and the journey ends with the 4 m walk from there. At (1120, -80), 15 m off, it joins no line."""
    return journey_case([paved("dra:R", [S, (1105, -160), (1105, -60)])], destination=destination)


def walk_wins():
    """The goal 190 m east of the origin; a road S -> (225, -160) -> (225, -100) 20 m beside it: parking
    (5 min) costs more than the walk."""
    return journey_case([paved("dra:R", [S, (225, -160), (225, -100)])], destination=(205., -145.),
                        expect={"primary": None})


def no_road_near():
    """walk_wins with the origin 200 m from the nearest road (origin_snap_m 50): every journey walks."""
    return journey_case([paved("dra:R", [(215, -350), (1105, -350)])], destination=(205., -145.), spur=False,
                        expect={"primary": None, "vehicle_access": "no_road"})


def journey_policies():
    """Primary drives G (paved, 1180 m) through an OSM gate of unknown state at (500, -200); a rough resource
    road R (uncertain, its stops' parking uncertain) also reaches the goal; conservative takes neither: it
    drives the confirmed detour D by y = -3000 (6200 m)."""
    roads = [paved("dra:G", [S, (15, -200), (1055, -200), (1055, -100)]),
             ("dra:R", [S, (1105, -160), (1105, -100)], "resource", "rough", "road"),
             paved("dra:D", [S, (-15, -160), (-15, -3000), (1155, -3000), (1155, -100)])]
    osm = vehicles.OsmData([_osm_way([(15, -200), (1055, -200)], highway="unclassified")],
                           [vehicles.OsmBarrier((500, -200), {"barrier": "gate"}, (0,))])
    return journey_case(roads, osm=osm, expect={"primary": "dra:G", "conservative": "dra:D"})


def road_area_edge(max_drive_km=0.):
    """The road area ends at x = -1500 (box (-1500, -5000, 3000, 1000)); a road from S west leaves it there. A
    drive out of the area might come back cheaper than parking and walking (road_edge), unless max_drive_km
    (1.4) keeps the drive from reaching the boundary (1515 m from the start)."""
    roads = [paved("dra:R", [S, (1105, -160), (1105, -100)]), paved("dra:W", [S, (-3000, -160)])]
    return journey_case(roads, area=(-1500, -5000, 3000, 1000), max_drive_km=max_drive_km,
                        expect={"road_edge": not max_drive_km})


# --- Exact endpoints (completion plan A2): the requested points join their cell, mapped lines within
# endpoint_join_m and each other by checked straight walks; the car starts where such a walk reaches a road ---

def riverbank(near=True):
    """Column 4 (x 40-50) is a river from edge to edge. The origin (33, -103) is on its west bank. Road A runs up
    the east bank (x = 55, 22 m away) and road B up the west bank to (25, -130) (28 m away); both leave a trunk T
    that runs south of the grid to the goal. The car cannot start on A (the walk to it crosses the river), so it
    starts on B; without B (near=False) no road can be reached: no journey drives, and none crosses the river."""
    mask = np.zeros((15, 120), np.uint8)
    mask[:, 4] = BARRIER
    roads = [paved("dra:T", [(25, -200), (1105, -200), (1105, -100)]), paved("dra:A", [(55, -200), (55, -100)])]
    if near:
        roads.append(paved("dra:B", [(25, -200), (25, -130)]))
    expect = ({"primary": "dra:B", "origin_road": "dra:B"} if near else
              {"vehicle_access": "no_access"} | {name: "exhausted" for name in ("primary", "walk_only", "conservative")})
    return journey_case(roads, origin=(33., -103.), mask=mask, spur=False, expect=expect)


def cliff_road():
    """_cliff_grid (foot rows 0-6 at 0 m, top rows 7-14 at 20 m, a ramp in columns 24-29) with a road along the top
    (y = -71, 7 m from both endpoints and 12 m above them) and one along the foot (y = -55, 9 m from them), joined
    west of the grid; no parking penalty, so driving 150 m beats walking it. The origin (5, -64) and destination
    (155, -64) are on the foot: the climb to the top road is far too steep, so the car starts on the foot road, the
    destination joins only the foot road, and the car parks there."""
    roads = [paved("dra:top", [(-50, -71), (-50, -150), (-300, -150), (-300, 300), (-60, 300), (-60, -55)]),
             paved("dra:toplink", [(-50, -71), (280, -71)]), paved("dra:foot", [(-60, -55), (280, -55)])]
    return journey_case(roads, destination=(155., -64.), z=_cliff_grid().elevation, origin=(5., -64.), spur=False,
                        parking_min=0., expect={"primary": "dra:foot", "origin_road": "dra:foot",
                                                "destination_joins": ["dra:foot"], "parking_point": [155., -55.]})


def parallel_roads():
    """The destination (1104, -56) lies between a highway H 4 m west of it (no stopping) and a local road F 7 m
    east: it joins both, and the car parks on F where the destination joins it, 7 m away."""
    roads = [paved("dra:T", [S, (1250, -160)]), ("dra:H", [(1100, -160), (1100, -20)], "highway", "paved", "road"),
             paved("dra:F", [(1111, -160), (1111, -20)])]
    return journey_case(roads, destination=(1104., -56.),
                        expect={"primary": "dra:F", "parking_point": [1111., -56.],
                                "destination_joins": ["dra:H", "dra:F"]})


def same_cell():
    """Origin (1101, -51) and destination (1108, -57), two points of cell (5, 110), no road: the walk is the
    straight line between them (9.22 m; by the cell's centre 9.26 m)."""
    return journey_case([], origin=(1101., -51.), destination=(1108., -57.), spur=False, enabled=False,
                        expect={"primary": None, "straight": True})


def drive_only_on_road(road_class="local"):
    """drive_only's road with the destination on it at (1105, -84): a car may stop there, so the journey ends with
    the drive. On a highway (no stopping) the journey walks to it from the ramp."""
    return journey_case([(("dra:R", [S, (1105, -160), (1105, -60)], road_class, "paved", "road"))],
                        destination=(1105., -84.), expect={"drive_only": road_class != "highway"})


def steep_destination():
    """No network; a 60% slope rising east. The destination, 0.3 m east of the centre of cell (7, 10), is out of
    reach from that centre (60% up), so the walk enters from a neighbouring cell's centre (north and south level
    with it, the diagonals about 43%)."""
    g = grid(np.tile(np.arange(20) * CELL * .6 + 3., (15, 1)))
    return JourneyCase(g, None, None, g.centre(7, 2), (105.3, -75.), journey_drive(enabled=False),
                       {"primary": None, "not_from": (7, 10)})


def parking_evidence(documented=True):
    """A road from the start to (1105, -100), 45 m south of the goal; the car parks where it enters the goal's
    cells at (1105, -110), where documented parking is mapped (OSM), or without it on a rough resource road
    (uncertain): what the parking rests on (A3)."""
    road = (paved("dra:R", [S, (1105, -160), (1105, -100)]) if documented else
            ("dra:R", [S, (1105, -160), (1105, -100)], "resource", "rough", "road"))
    osm = vehicles.OsmData(parking=[(1105., -110.)]) if documented else None
    return journey_case([road], osm=osm, expect={"primary": "dra:R", "evidence": (
        "documented" if documented else "roadside_uncertain_road")})


def excluded_road():
    """competing_journeys with road A excluded where it runs along y = -1600: every drive takes B."""
    return journey_case(
        [paved("dra:A", [S, (-1000, -160), (-1000, -1600), (1055, -1600), (1055, -100)]),
         ("dra:B", [S, (600, -160), (600, -1200), (1155, -1200), (1155, -100)], "resource", "loose", "road")],
        exclusions=[(0, -1700, 400, -1500)], expect={"primary": "dra:B", "excluded": True})


def excluded_field(origin=(205., -75.), destination=(605., -75.)):
    """No road; a 100 m wide exclusion (x 350..450, y -150..-20) between the origin and the destination: the walk
    goes round it at its north end. An endpoint inside it walks straight out to its outline first."""
    return journey_case([], origin=origin, destination=destination, spur=False, enabled=False,
                        exclusions=[(350, -150, 450, -20)], expect={"primary": None, "excluded": True})


def excluded_shortcut():
    """The origin 1 m inside a 40 m wide exclusion (x 300..340, y -140..-10); a road 5 m past its far side: walking
    out west and straight back through the exclusion to the road is not allowed (the car would start there); the
    walk goes round it."""
    return journey_case([paved("dra:E", [(345, -140), (345, -20), (1105, -20)])], origin=(301., -75.), spur=False,
                        exclusions=[(300, -140, 340, -10)], expect={"excluded": True})


def excluded_beside_closed():
    """A trail along y = -75 from the origin; the cell east of it already a barrier, its centre (305, -75) inside an
    exclusion (x 303..340) that the origin (301, -75) is not in: the origin needs no way out."""
    mask = np.zeros((15, 120), np.uint8)
    mask[7, 30] = BARRIER
    return journey_case([paved("dra:T", [(200., -75.), (400., -75.)])], origin=(301., -75.), spur=False,
                        enabled=False, mask=mask, exclusions=[(303, -100, 340, -50)], expect={"excluded": True})


def excluded_slanted():
    """An exclusion whose east edge runs slanted from (300, -150) to (323, 0); a trail from inside it crosses that
    edge at y = -75 and runs east; the origin 1 m inside, 4 m along the edge from the crossing: it walks out to the
    edge and along it to the trail's cut node, which lies on the outline (an exact inside test refused this join:
    the cut node and the exit are each a hair off the outline)."""
    dx, y0 = 23., -75.
    x0 = 300 + dx * (y0 + 150) / 150
    normal = np.array([150., -dx]) / math.hypot(150, dx)
    tangent = np.array([dx, 150.]) / math.hypot(150, dx)
    origin = tuple(map(float, np.array([x0, y0]) - 4 * tangent - normal))
    return journey_case([("osm:way:1", [(x0 - 40, y0), (x0 + 400, y0 - 30)], "local", "paved", "road")],
                        origin=origin, spur=False, enabled=False,
                        exclusions=[[(150, -150), (300, -150), (300 + dx, 0), (150, 0)]],
                        expect={"excluded": True, "origin_joins": ["osm:way:1"]})


def excluded_origin_drives(cell_only=False):
    """competing_journeys' roads with the origin inside an exclusion (x 0..40, y -148..-130), 3 m from its edge;
    the ramp's foot is 2 m beyond: the car starts where the origin walks out to. cell_only: the origin at (12, -145),
    the exclusion (x 14..40) holds its cell's centre (15, -145) but not the origin, which leaves from where it is."""
    box = (14, -148, 40, -130) if cell_only else (0, -148, 40, -130)
    return journey_case([paved("dra:A", [S, (-1000, -160), (-1000, -1600), (1055, -1600), (1055, -100)]),
                         ("dra:B", [S, (600, -160), (600, -1200), (1155, -1200), (1155, -100)], "resource", "loose",
                          "road")], origin=(12., -145.) if cell_only else ORIGIN, exclusions=[box],
                        expect={"primary": "dra:A", "excluded": True})


JOURNEY_FIXTURES = {
    "competing": competing_journeys, "competing_cap": lambda: competing_journeys(6.),
    "junction_budget": junction_journey, "junction_uncapped": lambda: junction_journey(0.),
    "expensive_first_stop": expensive_first_stop, "road_behind_cliff": road_behind_cliff,
    "drive_only": drive_only, "drive_only_off_line": lambda: drive_only((1120., -80.)),
    "walk_wins": walk_wins, "no_road_near": no_road_near, "policies": journey_policies,
    "road_area_edge": road_area_edge, "road_area_edge_capped": lambda: road_area_edge(1.4),
    "walled_origin": walled_origin, "void_origin": lambda: walled_origin(void=True), "gap_by_stop": gap_by_stop,
    "park_outside": park_outside, "ringed_goal": ringed_goal, "void_ringed_goal": lambda: ringed_goal(void=True),
    "riverbank": riverbank, "riverbank_no_access": lambda: riverbank(near=False), "cliff_road": cliff_road,
    "parallel_roads": parallel_roads, "same_cell": same_cell, "drive_only_on_road": drive_only_on_road,
    "drive_only_highway": lambda: drive_only_on_road("highway"), "steep_destination": steep_destination,
    "parking_documented": parking_evidence, "parking_uncertain": lambda: parking_evidence(False),
    "excluded_road": excluded_road, "excluded_field": excluded_field,
    "origin_excluded": lambda: excluded_field(origin=(372., -60.)),
    "destination_excluded": lambda: excluded_field(destination=(437., -100.)),
    "excluded_shortcut": excluded_shortcut, "excluded_beside_closed": excluded_beside_closed,
    "excluded_slanted": excluded_slanted, "origin_excluded_drives": excluded_origin_drives,
    "origin_cell_excluded": lambda: excluded_origin_drives(True),
}
