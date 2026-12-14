"""Data crossing the Python/C++ boundary.

Units and conventions:
- Coordinates are metres in the grid's projected CRS (`crs`, e.g. "EPSG:3005").
- Cell (0, 0) is the top-left cell; `origin_x`, `origin_y` is its top-left corner; rows run south.
- `elevation` is float32 metres, NaN where data are missing.
- `mask` is uint8: OPEN, BARRIER (confirmed obstacle) or UNKNOWN (no data on obstacles).
- Effort is float64 equivalent minutes of level walking at the reference pace.
- Source IDs stay strings on the Python side; the native side sees int32 indices into `source_ids`.
"""
from dataclasses import dataclass, field

import numpy as np

from .settings import MAX_GRADE_PCT, Settings

OPEN, BARRIER, UNKNOWN = 0, 1, 2
# optimal: proven graph optimum; limit: stopped by time or memory; infeasible: every permitted option
# exhausted with adequate coverage; incomplete_coverage: the answer depends on data not loaded (Phase 1:
# no walk exists on the grid as loaded, but cells without elevation might hold one).
STATUSES = ("optimal", "limit", "infeasible", "incomplete_coverage")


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

    def __post_init__(self):
        self.elevation = _array(self.elevation, np.float32, 2, "elevation")
        if not np.isin(np.asarray(self.mask), (OPEN, BARRIER, UNKNOWN)).all():  # before the uint8 cast wraps
            raise ValueError("mask values must be OPEN, BARRIER or UNKNOWN")
        self.mask = _array(self.mask, np.uint8, 2, "mask")
        if self.mask.shape != self.elevation.shape:
            raise ValueError(f"mask shape {self.mask.shape} differs from elevation {self.elevation.shape}")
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

    def centre(self, row, col):
        return self.origin_x + (col + .5) * self.cell_m, self.origin_y - (row + .5) * self.cell_m

    def save(self, path):
        """A prepared grid as .npz (the arrays plus cell_m, origin_x, origin_y and crs)."""
        np.savez_compressed(path, elevation=self.elevation, mask=self.mask, cell_m=self.cell_m,
                            origin_x=self.origin_x, origin_y=self.origin_y, crs=self.crs)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(data["elevation"], data["mask"], float(data["cell_m"]), float(data["origin_x"]),
                       float(data["origin_y"]), str(data["crs"]))


@dataclass
class Network:
    """A directed line network: node positions and edges between them (Phase 2 adds attributes)."""
    nodes: np.ndarray
    edges: np.ndarray
    source_ids: list = field(default_factory=list)
    edge_sources: np.ndarray | None = None

    def __post_init__(self):
        nodes = np.asarray(self.nodes, dtype=np.float64)
        if nodes.size == 0:
            nodes = nodes.reshape(0, 2)
        if nodes.ndim != 2 or nodes.shape[1] != 2:
            raise ValueError(f"nodes must have shape (n, 2), not {nodes.shape}")
        self.nodes = np.ascontiguousarray(nodes)
        self.edges = _integers(self.edges, "edges (node indices)", 0, len(self.nodes), columns=2)
        if self.edge_sources is None:
            self.edge_sources = np.full(len(self.edges), -1, np.int32)
        # -1: no source.
        self.edge_sources = _integers(self.edge_sources, "edge_sources (source id indices)", -1, len(self.source_ids))
        if len(self.edge_sources) != len(self.edges):
            raise ValueError("edge_sources must have one entry per edge")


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
    arrays of increasing slopes from 0 and their factors."""
    reference_pace_m_per_min: float
    max_uphill_grade: float
    max_downhill_grade: float
    off_network_factor: float
    cross_slopes: np.ndarray
    cross_slope_factors: np.ndarray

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

    @classmethod
    def from_settings(cls, settings: Settings):
        e = settings.effort
        curve = np.array(e.cross_slope_curve, np.float64)
        return cls(e.reference_pace_m_per_min, e.max_uphill_grade_pct / 100, e.max_downhill_grade_pct / 100,
                   e.off_network_factor, curve[:, 0] / 100, curve[:, 1])


@dataclass
class Leg:
    kind: str  # "walk" or "drive"
    coordinates: list  # [(x, y), ...] in the grid's CRS
    effort_min: float
    length_m: float

    def __post_init__(self):
        if self.kind not in ("walk", "drive"):
            raise ValueError(f"unknown leg kind {self.kind!r}")


@dataclass
class Result:
    status: str
    crs: str
    legs: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.status not in STATUSES:
            raise ValueError(f"unknown status {self.status!r}")

    @property
    def effort_min(self):
        return sum(leg.effort_min for leg in self.legs)
