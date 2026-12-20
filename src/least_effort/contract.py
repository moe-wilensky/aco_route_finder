"""Data crossing the Python/C++ boundary.

Units and conventions:
- Coordinates are metres in the grid's projected CRS (`crs`, e.g. "EPSG:3005").
- Cell (0, 0) is the top-left cell; `origin_x`, `origin_y` is its top-left corner; rows run south.
- `elevation` is float32 metres, NaN where data are missing.
- `mask` is uint8: OPEN, BARRIER (confirmed obstacle) or UNKNOWN (no data on obstacles). A `movement_mask` may
  also hold INACTIVE: a cell a reduced grid leaves out, which no path stands on but which, unlike a BARRIER,
  does not close a diagonal beside it.
- Effort is float64 equivalent minutes of level walking at the reference pace.
- Source IDs stay strings on the Python side; the native side sees int32 indices into `source_ids`.
"""
import math
from dataclasses import dataclass, field

import numpy as np

from .settings import (MAX_GRADE_PCT, POLICIES, ROAD_CLASSES, ROAD_SURFACES, SURFACE_FACTORS, WALK_SURFACES, Effort,
                       Settings)

OPEN, BARRIER, UNKNOWN, INACTIVE = 0, 1, 2, 3
# Neighbour directions as (row, col) offsets in the native order (terrain.hpp kDr/kDc): eight ordinary, then eight
# knight moves of a 16-direction grid; a direction is its index (TerrainGrid.closed_steps' bits).
DIRECTIONS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1),
              (-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1))
# A journey's alternative answers (Result.alternatives, completion plan B3); exports tag its journey so.
SHORTER_DRIVE = "shorter_drive"
# optimal: proven graph optimum with adequate coverage; limit: stopped by time, expansions or memory;
# infeasible: every permitted option exhausted with adequate coverage; incomplete_coverage: the answer
# depends on data not loaded (a walk found is kept; Result.coverage says which gap applies).
STATUSES = ("optimal", "limit", "infeasible", "incomplete_coverage")
# Surface classes of mapped roads and trails (Network.edge_surface indexes this; factors in settings.SURFACE_FACTORS).
SURFACES = WALK_SURFACES
# Edge flag bits of both networks. ASSUMED_BRIDGE: over water that stops a walker, on a drivable road without
# evidence of a bridge (water.py).
BRIDGE, TUNNEL, ASSUMED_BRIDGE = 1, 2, 32
# Network.edge_flags only: APPROACH, a requested endpoint's straight walk off the network to a mapped line
# (endpoints.py), walked at the off-network surface factor whatever its surface class.
APPROACH = 64
NETWORK_FLAGS = BRIDGE | TUNNEL | ASSUMED_BRIDGE | APPROACH
# VehicleNetwork.edge_flags bits beyond the bridge and tunnel ones: UNCERTAIN (the conservative policy does not
# use the edge), DIRECTION_ASSUMED (two-way for want of a matched OSM way), GATE_UNKNOWN (the zero-length edge
# through a gate of unknown state; also UNCERTAIN).
UNCERTAIN, DIRECTION_ASSUMED, GATE_UNKNOWN = 4, 8, 16
ROAD_FLAGS = BRIDGE | TUNNEL | ASSUMED_BRIDGE | UNCERTAIN | DIRECTION_ASSUMED | GATE_UNKNOWN
PARKING_UNCERTAIN, PARKING_CONFIRMED = 0, 1  # VehicleNetwork.stops' parking class


def _array(value, dtype, ndim, name):
    array = np.ascontiguousarray(value, dtype=dtype)
    if array.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimensions, not {array.ndim}")
    return array


def _integers(value, name, low, high, columns=None):
    """An int32 array whose raw values (checked before the cast, which would wrap) lie in [low, high)."""
    raw = np.asarray(value)
    if columns is not None:
        if raw.size == 0:
            raw = raw.reshape(0, columns)
        if raw.ndim != 2 or raw.shape[1] != columns:
            raise ValueError(f"{name} must have shape (n, {columns}), not {raw.shape}")
    elif raw.ndim != 1:
        raise ValueError(f"{name} must have 1 dimension, not {raw.ndim}")
    if raw.size and not (np.all(raw == np.round(raw)) and raw.min() >= low and raw.max() < high):
        raise ValueError(f"{name} must hold integers in [{low}, {high})")
    return np.ascontiguousarray(raw, dtype=np.int32)


@dataclass
class TerrainGrid:
    elevation: np.ndarray
    mask: np.ndarray
    cell_m: float
    origin_x: float
    origin_y: float
    crs: str
    directions: int = 8
    movement_mask: np.ndarray | None = None
    # Optional uint16 per cell: bit d closes the step from that cell in direction d (the native kDr/kDc order;
    # steps fine terrain does not allow, completion plan D1, built by least_effort.passable). None: none.
    closed_steps: np.ndarray | None = None

    @property
    def movement(self):
        return self.mask if self.movement_mask is None else self.movement_mask

    def __post_init__(self):
        if self.directions not in (8, 16):
            raise ValueError("directions must be 8 or 16")
        self.elevation = _array(self.elevation, np.float32, 2, "elevation")
        if not np.isin(np.asarray(self.mask), (OPEN, BARRIER, UNKNOWN)).all():  # before the uint8 cast wraps
            raise ValueError("mask values must be OPEN, BARRIER or UNKNOWN")
        self.mask = _array(self.mask, np.uint8, 2, "mask")
        if self.movement_mask is not None:
            movement = np.ascontiguousarray(self.movement_mask, dtype=np.uint8)
            if movement.shape != self.mask.shape or not np.all((movement == self.mask) | np.isin(movement, (BARRIER, INACTIVE))):
                raise ValueError("movement_mask may only exclude additional cells")
            self.movement_mask = movement
        if self.mask.shape != self.elevation.shape:
            raise ValueError(f"mask shape {self.mask.shape} differs from elevation {self.elevation.shape}")
        if self.closed_steps is not None:
            closed = np.asarray(self.closed_steps)
            if closed.shape != self.mask.shape:
                raise ValueError("closed_steps must have the grid's shape")
            if closed.size and (closed.min() < 0 or closed.max() >= 1 << self.directions):
                raise ValueError("closed_steps may only set bits of the grid's directions")
            self.closed_steps = np.ascontiguousarray(closed, dtype=np.uint16)
        if not (np.isfinite(self.cell_m) and self.cell_m > 0):
            raise ValueError("cell_m must be positive")
        if not self.crs:
            raise ValueError("crs is required")
        self.cell_m, self.origin_x, self.origin_y = float(self.cell_m), float(self.origin_x), float(self.origin_y)

    @property
    def shape(self):
        return self.elevation.shape

    def cell(self, x, y):
        """Cell (row, col) containing a projected point."""
        return int(np.floor((self.origin_y - y) / self.cell_m)), int(np.floor((x - self.origin_x) / self.cell_m))

    def interior(self, a, b):
        """Cells crossed between endpoints of a 2:1 move."""
        dr, dc = b[0] - a[0], b[1] - a[1]
        if abs(dr) == 2:
            return ((a[0] + dr//2, a[1]), (a[0] + dr//2, b[1]))
        if abs(dc) == 2:
            return ((a[0], a[1] + dc//2), (b[0], a[1] + dc//2))
        return ()

    def step_closed(self, a, b):
        """Whether closed_steps closes the step from cell a to neighbouring cell b."""
        if self.closed_steps is None:
            return False
        return bool(int(self.closed_steps[a]) >> DIRECTIONS.index((b[0] - a[0], b[1] - a[1])) & 1)

    def centre(self, row, col):
        return self.origin_x + (col + .5) * self.cell_m, self.origin_y - (row + .5) * self.cell_m

    def save(self, path):
        """A prepared grid as .npz (the arrays plus cell_m, origin_x, origin_y and crs)."""
        np.savez_compressed(path, elevation=self.elevation, mask=self.mask, cell_m=self.cell_m,
                            **({"movement_mask": self.movement_mask} if self.movement_mask is not None else {}),
                            **({"closed_steps": self.closed_steps} if self.closed_steps is not None else {}),
                            origin_x=self.origin_x, origin_y=self.origin_y, crs=self.crs, directions=self.directions)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(data["elevation"], data["mask"], float(data["cell_m"]), float(data["origin_x"]),
                       float(data["origin_y"]), str(data["crs"]), int(data.get("directions", 8)), data.get("movement_mask"),
                       data.get("closed_steps"))


@dataclass
class Network:
    """A pedestrian line network on a TerrainGrid (built by `least_effort.network.build`).

    nodes: (V, 2) float64 positions in the grid's CRS; node_z: (V,) float64 feature heights (smoothed DEM
    profile, NaN where missing). edges: (E, 2) node indices, undirected (walked both ways), each lying in one
    closed grid cell; edge_surface: class index into SURFACES; edge_flags: BRIDGE, TUNNEL, ASSUMED_BRIDGE, APPROACH bits;
    edge_sources: index into source_ids (-1: none). connectors: (C, 3) int32 rows of (node, row, col), a
    movement between a node where a line enters a cell and that cell's centre (none on flagged edges).
    """
    nodes: np.ndarray
    edges: np.ndarray
    source_ids: list = field(default_factory=list)
    edge_sources: np.ndarray | None = None
    node_z: np.ndarray | None = None
    edge_surface: np.ndarray | None = None
    edge_flags: np.ndarray | None = None
    connectors: np.ndarray | None = None

    def __post_init__(self):
        nodes = np.asarray(self.nodes, dtype=np.float64)
        if nodes.size == 0:
            nodes = nodes.reshape(0, 2)
        if nodes.ndim != 2 or nodes.shape[1] != 2:
            raise ValueError(f"nodes must have shape (n, 2), not {nodes.shape}")
        self.nodes = np.ascontiguousarray(nodes)
        self.edges = _integers(self.edges, "edges (node indices)", 0, len(self.nodes), columns=2)
        if np.any(self.edges[:, 0] == self.edges[:, 1]):
            raise ValueError("an edge joins a node to itself")
        self.source_ids = [str(s) for s in self.source_ids]
        n = len(self.edges)
        if self.edge_sources is None:
            self.edge_sources = np.full(n, -1, np.int32)
        # -1: no source.
        self.edge_sources = _integers(self.edge_sources, "edge_sources (source id indices)", -1, len(self.source_ids))
        self.node_z = np.full(len(self.nodes), np.nan) if self.node_z is None else _array(self.node_z, np.float64, 1, "node_z")
        if len(self.node_z) != len(self.nodes):
            raise ValueError("node_z must have one entry per node")
        surface = np.zeros(n) if self.edge_surface is None else self.edge_surface
        self.edge_surface = _integers(surface, "edge_surface (SURFACES indices)", 0, len(SURFACES)).astype(np.int8)
        flags = np.zeros(n) if self.edge_flags is None else self.edge_flags
        self.edge_flags = _integers(flags, "edge_flags (BRIDGE | TUNNEL | ASSUMED_BRIDGE | APPROACH)", 0, NETWORK_FLAGS + 1).astype(np.uint8)
        if np.any(self.edge_flags & ~np.uint8(NETWORK_FLAGS)):
            raise ValueError("edge_flags may hold BRIDGE, TUNNEL, ASSUMED_BRIDGE and APPROACH only")
        for name in ("edge_sources", "edge_surface", "edge_flags"):
            if len(getattr(self, name)) != n:
                raise ValueError(f"{name} must have one entry per edge")
        connectors = np.zeros((0, 3)) if self.connectors is None else self.connectors
        self.connectors = _integers(connectors, "connectors (node, row, col)", 0, 2**31 - 1, columns=3)
        if len(self.connectors) and self.connectors[:, 0].max() >= len(self.nodes):
            raise ValueError("connectors must name existing nodes")

    @classmethod
    def empty(cls):
        return cls(np.zeros((0, 2)), np.zeros((0, 2)))

    def save(self, path):
        np.savez_compressed(path, nodes=self.nodes, edges=self.edges, source_ids=np.array(self.source_ids, dtype=str),
                            edge_sources=self.edge_sources, node_z=self.node_z, edge_surface=self.edge_surface,
                            edge_flags=self.edge_flags, connectors=self.connectors)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(data["nodes"], data["edges"], data["source_ids"].tolist(), data["edge_sources"], data["node_z"],
                       data["edge_surface"], data["edge_flags"], data["connectors"])


@dataclass
class WaterLayers:
    """Mapped water as its sources give it, projected to the grid's CRS (geodata.water_layers): shapely lakes and
    rivers (polygons), streams (lines) with their `magnitudes` (NaN: not given), OpenStreetMap `bridges` (lines);
    `names` per lake, river and stream (None: unnamed). What stops a walker follows from settings.Water."""
    lakes: list = field(default_factory=list)
    rivers: list = field(default_factory=list)
    streams: list = field(default_factory=list)
    magnitudes: list = field(default_factory=list)
    bridges: list = field(default_factory=list)
    names: dict = field(default_factory=dict)

    def __post_init__(self):
        if len(self.magnitudes) != len(self.streams):
            raise ValueError("magnitudes must have one entry per stream")
        self.names = {kind: list(self.names.get(kind) or [None] * len(getattr(self, kind)))
                      for kind in ("lakes", "rivers", "streams")}
        if any(len(names) != len(getattr(self, kind)) for kind, names in self.names.items()):
            raise ValueError("names must have one entry per lake, river and stream")


@dataclass
class VehicleNetwork:
    """Roads a car may use (built by `least_effort.vehicle.build`), not clipped to the walk grid.

    nodes: (V, 2) float64 in the grid's CRS. edges: (E, 2) int32 (from, to), directed: a two-way road has an
    edge each way. length_m: horizontal CRS metres (the grid's scale factor is recorded, not applied);
    edge_class and edge_surface index ROAD_CLASSES and ROAD_SURFACES (speeds and effort fractions are run-time
    tables, DriveParams); edge_flags: BRIDGE, TUNNEL, ASSUMED_BRIDGE, UNCERTAIN, DIRECTION_ASSUMED, GATE_UNKNOWN bits;
    edge_sources: index into source_ids (-1: none). stops: (S, 3) int32 rows of (vertex, pedestrian node,
    PARKING_CONFIRMED or PARKING_UNCERTAIN): where a driver may leave the car for the pedestrian network.
    parking: vertices of documented parking (vehicle.attach makes them confirmed stops). area: the road area
    (xmin, ymin, xmax, ymax) its lines were clipped to (None: not clipped); a vertex on its boundary is where a
    road leaves it.
    """
    nodes: np.ndarray
    edges: np.ndarray
    length_m: np.ndarray | None = None
    edge_class: np.ndarray | None = None
    edge_surface: np.ndarray | None = None
    edge_flags: np.ndarray | None = None
    source_ids: list = field(default_factory=list)
    edge_sources: np.ndarray | None = None
    stops: np.ndarray | None = None
    parking: np.ndarray | None = None
    area: tuple | None = None

    def __post_init__(self):
        nodes = np.asarray(self.nodes, dtype=np.float64)
        if nodes.size == 0:
            nodes = nodes.reshape(0, 2)
        if nodes.ndim != 2 or nodes.shape[1] != 2:
            raise ValueError(f"nodes must have shape (n, 2), not {nodes.shape}")
        self.nodes = np.ascontiguousarray(nodes)
        self.edges = _integers(self.edges, "edges (node indices)", 0, len(self.nodes), columns=2)
        n = len(self.edges)
        if self.area is not None:
            self.area = tuple(float(v) for v in self.area)
            if len(self.area) != 4 or not all(map(math.isfinite, self.area)) or not (
                    self.area[0] < self.area[2] and self.area[1] < self.area[3]):
                raise ValueError("area must be (xmin, ymin, xmax, ymax) with xmin < xmax and ymin < ymax")
        if self.length_m is None:
            self.length_m = np.hypot(*(self.nodes[self.edges[:, 1]] - self.nodes[self.edges[:, 0]]).T) if n else np.zeros(0)
        self.length_m = _array(self.length_m, np.float64, 1, "length_m")
        if not np.all(np.isfinite(self.length_m) & (self.length_m >= 0)):
            raise ValueError("length_m must be finite and not negative")
        self.edge_class = _integers(np.zeros(n) if self.edge_class is None else self.edge_class,
                                    "edge_class (ROAD_CLASSES indices)", 0, len(ROAD_CLASSES)).astype(np.int8)
        self.edge_surface = _integers(np.zeros(n) if self.edge_surface is None else self.edge_surface,
                                      "edge_surface (ROAD_SURFACES indices)", 0, len(ROAD_SURFACES)).astype(np.int8)
        self.edge_flags = _integers(np.zeros(n) if self.edge_flags is None else self.edge_flags,
                                    "edge_flags (road flag bits)", 0, ROAD_FLAGS + 1).astype(np.uint8)
        self.source_ids = [str(s) for s in self.source_ids]
        sources = np.full(n, -1) if self.edge_sources is None else self.edge_sources
        self.edge_sources = _integers(sources, "edge_sources (source id indices)", -1, len(self.source_ids))
        for name in ("length_m", "edge_class", "edge_surface", "edge_flags", "edge_sources"):
            if len(getattr(self, name)) != n:
                raise ValueError(f"{name} must have one entry per edge")
        stops = np.zeros((0, 3)) if self.stops is None else self.stops
        self.stops = _integers(stops, "stops (vertex, node, parking)", 0, 2**31 - 1, columns=3)
        if len(self.stops) and (self.stops[:, 0].max() >= len(self.nodes) or self.stops[:, 2].max() > PARKING_CONFIRMED):
            raise ValueError("stops must name existing vertices and a parking class")
        self.parking = _integers(np.zeros(0) if self.parking is None else self.parking, "parking (vertices)", 0,
                                 max(len(self.nodes), 1))

    @classmethod
    def empty(cls):
        return cls(np.zeros((0, 2)), np.zeros((0, 2)))

    def save(self, path):
        np.savez_compressed(path, nodes=self.nodes, edges=self.edges, length_m=self.length_m,
                            edge_class=self.edge_class, edge_surface=self.edge_surface, edge_flags=self.edge_flags,
                            source_ids=np.array(self.source_ids, dtype=str), edge_sources=self.edge_sources,
                            stops=self.stops, parking=self.parking,
                            area=np.full(4, np.nan) if self.area is None else np.array(self.area))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            area = data["area"] if "area" in data else np.full(4, np.nan)
            return cls(data["nodes"], data["edges"], data["length_m"], data["edge_class"], data["edge_surface"],
                       data["edge_flags"], data["source_ids"].tolist(), data["edge_sources"], data["stops"],
                       data["parking"], None if np.isnan(area).any() else tuple(area.tolist()))

    def with_parts(self, **parts):
        """A copy with some fields replaced (the others shared)."""
        values = {f: getattr(self, f) for f in ("nodes", "edges", "length_m", "edge_class", "edge_surface",
                                                 "edge_flags", "source_ids", "edge_sources", "stops", "parking",
                                                 "area")}
        return VehicleNetwork(**(values | parts))


@dataclass
class DriveParams:
    """Run-time driving tables: speed_kmh (len(ROAD_CLASSES), len(ROAD_SURFACES)), effort (len(ROAD_SURFACES),)
    the fraction of driving minutes counted as effort; parking_min; caps max_drive_m and max_drive_min (0: none).
    An edge takes length_m * 0.06 / speed minutes and minutes * effort equivalent minutes."""
    speed_kmh: np.ndarray
    effort: np.ndarray
    parking_min: float = 5.
    max_drive_m: float = 0.
    max_drive_min: float = 0.

    def __post_init__(self):
        self.speed_kmh = _array(self.speed_kmh, np.float64, 2, "speed_kmh")
        self.effort = _array(self.effort, np.float64, 1, "effort")
        if self.speed_kmh.shape != (len(ROAD_CLASSES), len(ROAD_SURFACES)):
            raise ValueError(f"speed_kmh must have shape ({len(ROAD_CLASSES)}, {len(ROAD_SURFACES)})")
        if not np.all(np.isfinite(self.speed_kmh) & (self.speed_kmh > 0)):
            raise ValueError("speeds must be positive")
        if len(self.effort) != len(ROAD_SURFACES) or not np.all(np.isfinite(self.effort) & (self.effort >= 0)):
            raise ValueError(f"effort must hold {len(ROAD_SURFACES)} finite fractions, not negative")
        for name in ("parking_min", "max_drive_m", "max_drive_min"):
            value = float(getattr(self, name))
            if not 0 <= value < math.inf:
                raise ValueError(f"{name} must be finite and not negative")
            setattr(self, name, value)

    @classmethod
    def from_settings(cls, settings: Settings):
        return cls.from_drive(settings.drive)

    @classmethod
    def from_drive(cls, d):
        """From a settings.Drive section."""
        speeds = [[getattr(d, f"{surface}_speed_kmh")[name] for surface in ROAD_SURFACES] for name in ROAD_CLASSES]
        return cls(speeds, [getattr(d, f"{surface}_effort") for surface in ROAD_SURFACES], d.parking_min,
                   d.max_drive_km * 1000, d.max_drive_min)


@dataclass
class Drive:
    """A drive from `start` (a VehicleNetwork vertex) under `policy`: per vertex the cheapest feasible arrival's
    `cost` (equivalent minutes of effort), `minutes` and `metres` (the least in that order on equal cost;
    infinite where none is; after a "limit" only the vertices settled before it are finite, and their values
    are proven), and, for a `target`, the edges of that arrival in order (`path`; empty at the start, where none
    is and after a limit). stats: the native search's record (`search_status`, `limit`, `limit_phase`,
    `expanded` (labels settled), `labels`, `peak_bytes`, `runtime_s`)."""
    status: str  # "optimal" or "limit"
    policy: str
    start: int
    cost: np.ndarray
    minutes: np.ndarray
    metres: np.ndarray
    target: int | None = None
    path: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    # Labels of the search: per vertex the label of its arrival (-1: none), per label its parent label (-1: the
    # start) and the edge from the parent's vertex.
    label: np.ndarray | None = None
    label_parent: np.ndarray | None = None
    label_edge: np.ndarray | None = None

    def __post_init__(self):
        if self.status not in ("optimal", "limit"):
            raise ValueError(f"unknown drive status {self.status!r}")
        if self.policy not in POLICIES:
            raise ValueError(f"unknown policy {self.policy!r}")

    def path_to(self, vertex):
        """The edges of the arrival at `vertex` from the start, in order ([] at the start or where none is)."""
        if self.label is None:
            raise ValueError("this drive holds no labels")
        edges, label = [], int(self.label[vertex])
        while label >= 0 and self.label_parent[label] >= 0:
            edges.append(int(self.label_edge[label]))
            label = int(self.label_parent[label])
        return edges[::-1]


@dataclass
class Endpoints:
    """Origin and destination in the grid's projected CRS."""
    origin: tuple
    destination: tuple

    def __post_init__(self):
        self.origin = tuple(float(v) for v in self.origin)
        self.destination = tuple(float(v) for v in self.destination)
        if len(self.origin) != 2 or len(self.destination) != 2:
            raise ValueError("endpoints are (x, y) pairs")


@dataclass
class EffortParams:
    """Grades and cross slopes as fractions (rise / horizontal run); the cross-slope curve as float64
    arrays of increasing slopes from 0 and their factors; surface_factors per SURFACES class (default: the
    settings' defaults)."""
    reference_pace_m_per_min: float
    max_uphill_grade: float
    max_downhill_grade: float
    off_network_factor: float
    cross_slopes: np.ndarray
    cross_slope_factors: np.ndarray
    surface_factors: np.ndarray | None = None

    def __post_init__(self):
        # Minetti's C(i) is fitted within +-45% and turns negative below about -64%: a negative step
        # cost would void the search's optimality.
        for name in ("max_uphill_grade", "max_downhill_grade"):
            if not 0 < getattr(self, name) <= MAX_GRADE_PCT / 100:
                raise ValueError(f"{name} must be in (0, {MAX_GRADE_PCT / 100:g}]")
        self.cross_slopes = _array(self.cross_slopes, np.float64, 1, "cross_slopes")
        self.cross_slope_factors = _array(self.cross_slope_factors, np.float64, 1, "cross_slope_factors")
        if len(self.cross_slopes) != len(self.cross_slope_factors) or not len(self.cross_slopes):
            raise ValueError("cross_slopes and cross_slope_factors must be equally long and not empty")
        if self.surface_factors is None:
            self.surface_factors = [getattr(Effort, name) for name in SURFACE_FACTORS]
        self.surface_factors = _array(self.surface_factors, np.float64, 1, "surface_factors")
        if len(self.surface_factors) != len(SURFACES) or not np.all((self.surface_factors >= 1) & np.isfinite(self.surface_factors)):
            raise ValueError(f"surface_factors must hold {len(SURFACES)} finite factors of at least 1")

    @classmethod
    def from_settings(cls, settings: Settings):
        e = settings.effort
        curve = np.array(e.cross_slope_curve, np.float64)
        return cls(e.reference_pace_m_per_min, e.max_uphill_grade_pct / 100, e.max_downhill_grade_pct / 100,
                   e.off_network_factor, curve[:, 0] / 100, curve[:, 1], [getattr(e, name) for name in SURFACE_FACTORS])


LEG_ON = ("terrain", "network", "road")


@dataclass
class Leg:
    """A stretch of the journey. A walk leg is `on` the terrain (cell steps and the connectors to and from the
    network) or `on` the network (mapped roads and trails); neighbouring legs share their transfer point.
    A network leg names its `sources` (source ids, in the order walked) and `surfaces` (metres along the
    ground by SURFACES class). Network and drive legs give their `assumed_bridges`: a point (x, y) per run of
    edges flagged ASSUMED_BRIDGE (the middle of its middle edge). A drive leg is `on` the road: its length is horizontal (VehicleNetwork.length_m), `time_min`
    its driving minutes, `road_ids` the source ids driven (in order), `surfaces` metres by ROAD_SURFACES class,
    `uncertain` and `direction_assumed` the runs [i, j] of coordinates (i to j) on edges with those flags,
    `water_unchecked_m` the metres outside the walk grid or in its UNKNOWN cells: water crossings not judged."""
    kind: str  # "walk" or "drive"
    coordinates: list  # [(x, y), ...] in the grid's CRS
    effort_min: float
    length_m: float  # walk: along the ground (3D); drive: horizontal
    on: str | None = None  # default: "terrain" for a walk, "road" for a drive
    sources: list = field(default_factory=list)
    surfaces: dict = field(default_factory=dict)
    assumed_bridges: list = field(default_factory=list)
    time_min: float | None = None
    road_ids: list = field(default_factory=list)
    uncertain: list = field(default_factory=list)
    direction_assumed: list = field(default_factory=list)
    water_unchecked_m: float = 0.
    # Walk legs (completion plan B2, effort.describe): the height at each coordinate, the profile ([3D metres,
    # elevation m, effort minutes] from the leg's start at each coordinate), ascent and descent (m) and the effort's
    # components (minutes: level, grade, surface, cross_slope; they add up to effort_min). A walk leg's time_min is
    # its walking time from [time] (None when unavailable). Drive legs leave them empty.
    elevations: list = field(default_factory=list)
    profile: list = field(default_factory=list)
    ascent_m: float | None = None
    descent_m: float | None = None
    components: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.kind not in ("walk", "drive"):
            raise ValueError(f"unknown leg kind {self.kind!r}")
        if self.on is None:
            self.on = "road" if self.kind == "drive" else "terrain"
        if self.on not in LEG_ON:
            raise ValueError(f"unknown leg surface {self.on!r}")
        if (self.kind == "drive") != (self.on == "road"):
            raise ValueError(f"a {self.kind} leg cannot be on {self.on!r}")


@dataclass
class Result:
    """A walk or a journey. coverage (walks): `network` ("off", "given" or the status per source), `area` ("auto",
    or "fixed" when the grid is the area the walk may use), and what a proven walk may depend on beyond the data
    loaded: `unknown_cells_on_path`, `elevation_gap`, `grid_edge` (None without one; `grid_edge` also for an
    infeasible search: whether a walk outside the grid might join its ends; None in a fixed area); warnings
    say so in words. A journey's coverage adds `vehicle_sources` ("off", "given" or the status per source),
    `road_edge` (a drive leaving the road area might be cheaper; None without driving) and `growth` (the area's
    growth rounds; None until areas grow).

    Journeys (engine.journey) also carry `parking` (where the drive ends: `point`, `penalty_min`, `parking`
    "confirmed" or "uncertain", `evidence` (what that rests on: documented, roadside_confirmed_road or
    roadside_uncertain_road), `stop` (VehicleNetwork.stops row), `vertex`, `node`; None without a drive),
    `totals` (`driving_min`, `driving_km`, `effort` {`driving`, `parking`, `walking`}, `walk_m`), `endpoints`
    (endpoints.prepare's record: origin and destination with their cells, `destination_joins`/`origin_joins` (per
    line within reach: `line`, `status`, `offset_m`), `drive_only_stop`, `vehicle_access` (road, disabled,
    no_vehicle_network, no_road, no_access), `car_tried`, `car_start`, `origin_offset_m`, `origin_road`,
    `vehicle_note`, `origin_exit`/`destination_exit` (an endpoint inside an exclusion: exit, distance_m, status))
    and, on the primary journey, `comparisons`
    ({"walk_only": Result, "conservative": Result})."""
    status: str
    crs: str
    legs: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    coverage: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    parking: dict | None = None
    totals: dict = field(default_factory=dict)
    endpoints: dict = field(default_factory=dict)
    comparisons: dict = field(default_factory=dict)
    # Journeys (completion plan B3): `parking_options` (engine.rank_parking: the cheapest stops by total effort,
    # `status` complete, partial or unavailable), `alternatives` ({"shorter_drive": ...} on the primary) and
    # `accessibility` (engine.accessibility: effort to the destination on foot per cell, settled or not; only when
    # asked for).
    parking_options: dict = field(default_factory=dict)
    alternatives: dict = field(default_factory=dict)
    accessibility: dict | None = None

    def __post_init__(self):
        if self.status not in STATUSES:
            raise ValueError(f"unknown status {self.status!r}")

    @property
    def effort_min(self):
        """The legs' effort, and the parking penalty of a drive."""
        return sum(leg.effort_min for leg in self.legs) + (self.parking["penalty_min"] if self.parking else 0.)
