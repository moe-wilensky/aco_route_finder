"""Least-effort engine settings: one model for the CLI, saved runs and result metadata.

Independent of `aco_router.settings`; unknown sections and keys are rejected.
"""
import configparser
import math
from dataclasses import asdict, dataclass, field, fields

DEFAULT_CONFIG = "least_effort.ini"
# Minetti et al. 2002's cost of walking is fitted for grades within +-45%; limits beyond it would extrapolate.
MAX_GRADE_PCT = 45.
# Effort keys of the network surface classes, in contract.SURFACES order.
SURFACE_FACTORS = ("good_road_factor", "maintained_trail_factor", "rough_trail_factor", "abandoned_road_factor")


def parse_curve(value):
    """A piecewise-linear curve: "x:y, x:y, ..." (as in the ini) or pairs; returns a tuple of float pairs."""
    if isinstance(value, str):
        value = [part.split(":") for part in value.split(",") if part.strip()]
    try:
        return tuple((float(x), float(y)) for x, y in value)
    except (TypeError, ValueError):
        raise ValueError(f"not a curve of x:y pairs: {value!r}") from None


@dataclass
class Effort:
    # Level walking pace that one equivalent minute is normalised against.
    reference_pace_m_per_min: float = 80.
    # Along-route grade limits (%, at most MAX_GRADE_PCT); steeper movements are infeasible.
    max_uphill_grade_pct: float = 45.
    max_downhill_grade_pct: float = 45.
    # Surface factor for cells off any mapped network until vegetation data are used.
    off_network_factor: float = 1.5
    # Surface factors of mapped roads and trails by class (contract.SURFACES; calibration hypotheses).
    good_road_factor: float = 1.
    maintained_trail_factor: float = 1.05
    rough_trail_factor: float = 1.2
    abandoned_road_factor: float = 1.25
    # Effort factor by cross slope (%), "slope:factor" pairs from 0, linear between them, the last
    # factor beyond (calibration hypothesis).
    cross_slope_curve: tuple = ((0., 1.), (15., 1.), (30., 1.15), (50., 1.5), (70., 2.), (100., 3.))

    def validate(self):
        if not 0 < self.reference_pace_m_per_min < math.inf:
            raise ValueError("reference_pace_m_per_min must be positive")
        for name in ("max_uphill_grade_pct", "max_downhill_grade_pct"):
            if not 0 < getattr(self, name) <= MAX_GRADE_PCT:
                raise ValueError(f"{name} must be in (0, {MAX_GRADE_PCT:g}] (the range of Minetti's fit)")
        for name in ("off_network_factor",) + SURFACE_FACTORS:
            if not 1 <= getattr(self, name) < math.inf:
                raise ValueError(f"{name} must be at least 1")
        self.cross_slope_curve = parse_curve(self.cross_slope_curve)
        slopes = [x for x, _ in self.cross_slope_curve]
        factors = [y for _, y in self.cross_slope_curve]
        if (not slopes or not all(math.isfinite(x) for x in slopes) or slopes[0] != 0
                or any(b <= a for a, b in zip(slopes, slopes[1:]))):
            raise ValueError("cross_slope_curve slopes must be finite, start at 0 and increase")
        if not all(1 <= f < math.inf for f in factors) or any(b < a for a, b in zip(factors, factors[1:])):
            raise ValueError("cross_slope_curve factors must be finite, at least 1 and never decrease")


@dataclass
class Search:
    time_limit_s: float = 60.
    # 0: no limit of the engine's own (the search's own arrays: the network graph, distances, directions, heap).
    memory_limit_mb: float = 0.
    # States (cells and network vertices) a search may settle; 0: no limit.
    max_expansions: int = 0

    def validate(self):
        if not 0 < self.time_limit_s < math.inf:
            raise ValueError("time_limit_s must be positive")
        if not 0 <= self.memory_limit_mb < math.inf:
            raise ValueError("memory_limit_mb must not be negative")
        if not (0 <= self.max_expansions <= 2**53 and self.max_expansions == int(self.max_expansions)):
            raise ValueError("max_expansions must be a whole number from 0 to 2^53")
        self.max_expansions = int(self.max_expansions)


@dataclass
class Network:
    # Window (m, along the line) of the moving average that smooths a road's or trail's DEM profile; 0: none.
    grade_smoothing_m: float = 30.

    def validate(self):
        if not 0 <= self.grade_smoothing_m < math.inf:
            raise ValueError("grade_smoothing_m must not be negative")


SECTIONS = {"effort": Effort, "search": Search, "network": Network}


@dataclass
class Settings:
    effort: Effort = field(default_factory=Effort)
    search: Search = field(default_factory=Search)
    network: Network = field(default_factory=Network)

    def validate(self):
        self.effort.validate()
        self.search.validate()
        self.network.validate()
        return self

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, values):
        unknown = set(values) - set(SECTIONS)
        if unknown:
            raise ValueError(f"Unknown configuration section: {sorted(unknown)[0]}")
        parts = {}
        for name, model in SECTIONS.items():
            given = dict(values.get(name, {}))
            known = {f.name for f in fields(model)}
            extra = set(given) - known
            if extra:
                raise ValueError(f"Unknown setting: {name}.{sorted(extra)[0]}")
            parts[name] = model(**{k: parse_curve(v) if k.endswith("_curve") else float(v) for k, v in given.items()})
        return cls(**parts).validate()

    @classmethod
    def from_ini(cls, path=DEFAULT_CONFIG):
        ini = configparser.ConfigParser()
        if not ini.read(path):
            raise FileNotFoundError(path)
        return cls.from_dict({name: dict(ini[name]) for name in ini.sections()})
