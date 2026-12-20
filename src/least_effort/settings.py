"""Least-effort engine settings: one model for the CLI, saved runs and result metadata.

Independent of `aco_router.settings`; unknown sections and keys are rejected.
"""
import configparser
import json
import math
from dataclasses import asdict, dataclass, field, fields

DEFAULT_CONFIG = "least_effort.ini"
# Minetti et al. 2002's cost of walking is fitted for grades within +-45%; limits beyond it would extrapolate.
MAX_GRADE_PCT = 45.
# Effort keys of the network surface classes, in contract.SURFACES order.
SURFACE_FACTORS = ("good_road_factor", "maintained_trail_factor", "rough_trail_factor", "abandoned_road_factor")
# Vehicle road classes and surfaces (contract.VehicleNetwork's edge_class and edge_surface index these; DRA
# classes map onto them in vehicle.classify_dra_vehicle). poor: seasonal, overgrown or unknown surfaces.
ROAD_CLASSES = ("highway", "arterial", "collector", "local", "ramp", "lane", "service", "resource", "recreation",
                "unknown")
ROAD_SURFACES = ("paved", "loose", "rough", "poor")
POLICIES = ("primary", "conservative")
# Mapped walking surfaces (contract.SURFACES; repeated here, settings import nothing of the package).
WALK_SURFACES = ("good_road", "maintained_trail", "rough_trail", "abandoned_road")


def parse_bool(value):
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("1", "yes", "true", "on"):
        return True
    if text in ("0", "no", "false", "off"):
        return False
    raise ValueError(f"not a boolean: {value!r}")


def parse_table(value):
    """A table of named values: "name:value, ..." (as in the ini), pairs or a dict; returns a dict of floats."""
    if isinstance(value, dict):
        value = value.items()
    elif isinstance(value, str):
        value = [part.split(":") for part in value.split(",") if part.strip()]
    try:
        return {str(name).strip(): float(v) for name, v in value}
    except (TypeError, ValueError):
        raise ValueError(f"not a table of name:value pairs: {value!r}") from None


def parse_curve(value):
    """A piecewise-linear curve: "x:y, x:y, ..." (as in the ini) or pairs; returns a tuple of float pairs."""
    if isinstance(value, str):
        value = [part.split(":") for part in value.split(",") if part.strip()]
    try:
        return tuple((float(x), float(y)) for x, y in value)
    except (TypeError, ValueError):
        raise ValueError(f"not a curve of x:y pairs: {value!r}") from None


def parse_rings(value):
    """Polygons as WGS84 rings: JSON text (as in the ini) or a list of rings, each at least three finite [lon, lat]
    pairs in range, not crossing itself; returns a tuple of tuples of float pairs."""
    import shapely
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            raise ValueError(f"exclusions must be a JSON list of [lon, lat] rings: {value!r}") from None
    try:
        rings = tuple(tuple((float(lon), float(lat)) for lon, lat in ring) for ring in value)
    except (TypeError, ValueError):
        raise ValueError("exclusions must be a list of rings of [lon, lat] pairs") from None
    for ring in rings:
        if len(ring) < 3 or not all(math.isfinite(v) for point in ring for v in point):
            raise ValueError("an exclusion must have at least three finite [lon, lat] pairs")
        if not all(-180 <= lon <= 180 and -90 <= lat <= 90 for lon, lat in ring):
            raise ValueError("an exclusion lies outside WGS84 longitude and latitude")
        if not shapely.Polygon(ring).is_valid:
            raise ValueError("an exclusion must not cross itself")
    return rings


@dataclass
class Effort:
    # A named hiking profile (HIKING_PROFILES) sets the keys it names, in this section and [time], over the values
    # given; "": none, the values as given.
    profile: str = ""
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
    # Steps judged on cached LiDAR (completion plan D1, least_effort.passable): a step no fine path makes with grade
    # measured over this window (m) is closed (10 m: the user's decision, 2026-12-19). 0: off.
    fine_grade_window_m: float = 10.

    def validate(self):
        if self.profile and self.profile not in HIKING_PROFILES:
            raise ValueError(f"effort.profile must be one of {', '.join(HIKING_PROFILES)} or empty")
        if not 0 < self.reference_pace_m_per_min < math.inf:
            raise ValueError("reference_pace_m_per_min must be positive")
        for name in ("max_uphill_grade_pct", "max_downhill_grade_pct"):
            if not 0 < getattr(self, name) <= MAX_GRADE_PCT:
                raise ValueError(f"{name} must be in (0, {MAX_GRADE_PCT:g}] (the range of Minetti's fit)")
        if not (self.fine_grade_window_m == 0 or 1 <= self.fine_grade_window_m < math.inf):
            raise ValueError("fine_grade_window_m must be 0 (off) or at least 1")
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
    strategy: str = "reverse_dijkstra"

    def validate(self):
        if self.strategy not in ("reverse_dijkstra", "forward_astar", "reverse_astar"):
            raise ValueError("search.strategy must be reverse_dijkstra, forward_astar or reverse_astar")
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
    # The requested origin and destination each join their cell, every mapped line within this distance (m) and,
    # this close, each other, by a checked straight walk (the user's decision, 2026-12-17).
    endpoint_join_m: float = 10.

    def validate(self):
        for name in ("grade_smoothing_m", "endpoint_join_m"):
            if not 0 <= getattr(self, name) < math.inf:
                raise ValueError(f"{name} must be finite and not negative")


PAVED_KMH = {"highway": 90., "arterial": 70., "collector": 60., "local": 50., "ramp": 50., "lane": 30.,
             "service": 30., "resource": 60., "recreation": 20., "unknown": 50.}
LOOSE_KMH = {name: 40. for name in ROAD_CLASSES} | {"lane": 20., "service": 20., "recreation": 20.}
ROUGH_KMH = {name: 20. for name in ROAD_CLASSES}
POOR_KMH = {name: 10. for name in ROAD_CLASSES}


@dataclass
class Drive:
    """Driving (calibration hypotheses). Speeds (km/h) per road class for each surface; effort is a fraction of
    the travel time by surface; parking_min is charged at every driving finish."""
    enabled: bool = True
    # A named vehicle (VEHICLES) sets the keys it names over the values given; "": none.
    vehicle: str = ""
    # The car starts on the nearest drivable road within origin_snap_m of the origin that a checked straight walk
    # from the origin reaches (else no driving).
    origin_snap_m: float = 50.
    # Hard caps on the drive; 0: none.
    max_drive_km: float = 60.
    max_drive_min: float = 0.
    parking_min: float = 5.
    paved_speed_kmh: dict = field(default_factory=lambda: dict(PAVED_KMH))
    loose_speed_kmh: dict = field(default_factory=lambda: dict(LOOSE_KMH))
    rough_speed_kmh: dict = field(default_factory=lambda: dict(ROUGH_KMH))
    poor_speed_kmh: dict = field(default_factory=lambda: dict(POOR_KMH))
    paved_effort: float = .10
    loose_effort: float = .15
    rough_effort: float = .20
    poor_effort: float = .20
    # OSM attributes move onto DRA lines within osm_match_m; parking points within parking_match_m of a road
    # where a car may stop.
    osm_match_m: float = 15.
    parking_match_m: float = 50.
    # Roads are loaded over the walk grid's box plus road_margin_m, growing up to max_road_margin_m.
    road_margin_m: float = 10000.
    max_road_margin_m: float = 60000.
    # The shorter-drive alternative (completion plan B3): the journey again with this much effort added per driving
    # minute (on every surface); 0: none.
    shorter_drive_weight: float = .25

    def validate(self):
        self.enabled = parse_bool(self.enabled)
        if self.vehicle and self.vehicle not in VEHICLES:
            raise ValueError(f"drive.vehicle must be one of {', '.join(VEHICLES)} or empty")
        for name in ("origin_snap_m", "max_drive_km", "max_drive_min", "parking_min",
                     "osm_match_m", "parking_match_m", "road_margin_m", "max_road_margin_m",
                     "shorter_drive_weight"):
            if not 0 <= getattr(self, name) < math.inf:
                raise ValueError(f"{name} must be finite and not negative")
        if self.max_road_margin_m < self.road_margin_m:
            raise ValueError("max_road_margin_m must be at least road_margin_m")
        for surface in ROAD_SURFACES:
            name = f"{surface}_speed_kmh"
            table = parse_table(getattr(self, name))
            if set(table) != set(ROAD_CLASSES):
                raise ValueError(f"{name} must give a speed for each road class: {', '.join(ROAD_CLASSES)}")
            if not all(0 < v < math.inf for v in table.values()):
                raise ValueError(f"{name} speeds must be positive")
            setattr(self, name, {c: table[c] for c in ROAD_CLASSES})
            effort_name = f"{surface}_effort"
            if not 0 <= getattr(self, effort_name) < math.inf:
                raise ValueError(f"{effort_name} must be finite and not negative")


@dataclass
class Area:
    # An auto area (endpoints plus a buffer; not a drawn polygon or bounds) doubles its buffer while a journey
    # might be cheaper outside the walk grid (coverage grid_edge), up to max_buffer_m.
    max_buffer_m: float = 20000.
    # Areas the user excludes (WGS84 [lon, lat] rings, JSON in the ini): a walk stands on no cell whose centre lies
    # inside one, and mapped paths and roads are cut at their outlines (the part inside dropped). An endpoint inside
    # one walks straight out to its outline. Excluded ground is not considered: it never makes an answer
    # incomplete (the user's decisions, 2026-12-17).
    exclusions: tuple = ()

    def validate(self):
        if not 0 <= self.max_buffer_m < math.inf:
            raise ValueError("max_buffer_m must be finite and not negative")
        self.exclusions = parse_rings(self.exclusions)


@dataclass
class Water:
    """Crossing mapped water (water.py)."""
    # Streams of a smaller magnitude may be crossed on foot anywhere; from it up only on a bridge. River polygons
    # count by the largest stream inside them, lakes always stop a walker.
    max_foot_magnitude: float = 100.
    # A mapped path stays open over the outline of a lake or river no deeper in than this (m): map error at the shore.
    shore_m: float = 5.
    # An OpenStreetMap bridge this near (m) documents the crossing of a mapped line.
    bridge_match_m: float = 20.

    def validate(self):
        for name in ("max_foot_magnitude", "shore_m", "bridge_match_m"):
            if not 0 <= getattr(self, name) < math.inf:
                raise ValueError(f"{name} must be finite and not negative")


@dataclass
class Time:
    """Walking time, apart from effort (completion plan B2; a hypothesis until calibrated on GPX tracks): Tobler's
    hiking function, speed = max_kmh x exp(-3.5 |grade + 0.05|) x a factor: off_network_speed off mapped lines,
    surface_speed by mapped surface class. Time is over horizontal distance. enabled false: walking time is
    unavailable (None)."""
    enabled: bool = True
    max_kmh: float = 6.
    off_network_speed: float = .6
    surface_speed: dict = field(default_factory=lambda: {"good_road": 1., "maintained_trail": 1., "rough_trail": .8,
                                                         "abandoned_road": .75})

    def validate(self):
        self.enabled = parse_bool(self.enabled)
        if not 0 < self.max_kmh < math.inf:
            raise ValueError("max_kmh must be positive")
        if not 0 < self.off_network_speed <= 1:
            raise ValueError("off_network_speed must be in (0, 1]")
        table = parse_table(self.surface_speed)
        if set(table) != set(WALK_SURFACES) or not all(0 < v <= 1 for v in table.values()):
            raise ValueError(f"surface_speed must give a factor in (0, 1] for each of {', '.join(WALK_SURFACES)}")
        self.surface_speed = {name: table[name] for name in WALK_SURFACES}


def _speeds(kmh):
    return {name: float(kmh) for name in ROAD_CLASSES}


# Named profiles (completion plan B2; hypotheses until calibrated, D4): the keys each sets, by section.
HIKING_PROFILES = {
    "easy": {"effort": {"reference_pace_m_per_min": 70., "max_uphill_grade_pct": 30., "max_downhill_grade_pct": 30.,
                        "off_network_factor": 1.8}, "time": {"max_kmh": 5.}},
    "average": {"effort": {"reference_pace_m_per_min": 80., "max_uphill_grade_pct": 45., "max_downhill_grade_pct": 45.,
                           "off_network_factor": 1.5}, "time": {"max_kmh": 6.}},
    "fit": {"effort": {"reference_pace_m_per_min": 90., "max_uphill_grade_pct": 45., "max_downhill_grade_pct": 45.,
                       "off_network_factor": 1.4}, "time": {"max_kmh": 7.}},
}
VEHICLES = {
    "car": {"rough_speed_kmh": _speeds(20), "poor_speed_kmh": _speeds(10)},
    "high_clearance": {"rough_speed_kmh": _speeds(30), "poor_speed_kmh": _speeds(15)},
    "four_by_four": {"rough_speed_kmh": _speeds(35), "poor_speed_kmh": _speeds(25)},
}

SECTIONS = {"effort": Effort, "search": Search, "network": Network, "drive": Drive, "area": Area, "water": Water,
            "time": Time}


def _parse(key, value):
    if key.endswith("_curve"):
        return parse_curve(value)
    if key.endswith("_speed_kmh"):
        return parse_table(value)
    if key in ("strategy", "profile", "vehicle"):
        return value.strip()
    if key == "surface_speed":
        return parse_table(value)
    if key == "enabled":
        return parse_bool(value)
    if key == "exclusions":
        return parse_rings(value)
    return float(value)


@dataclass
class Settings:
    effort: Effort = field(default_factory=Effort)
    search: Search = field(default_factory=Search)
    network: Network = field(default_factory=Network)
    drive: Drive = field(default_factory=Drive)
    area: Area = field(default_factory=Area)
    water: Water = field(default_factory=Water)
    time: Time = field(default_factory=Time)

    def validate(self):
        # Named profiles first: they set their keys over the values given.
        presets = [HIKING_PROFILES.get(self.effort.profile, {}), {"drive": VEHICLES.get(self.drive.vehicle, {})}]
        for preset in presets:
            for section, values in preset.items():
                for key, value in values.items():
                    setattr(getattr(self, section), key, dict(value) if isinstance(value, dict) else value)
        self.effort.validate()
        self.search.validate()
        self.network.validate()
        self.drive.validate()
        self.area.validate()
        self.water.validate()
        self.time.validate()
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
            parts[name] = model(**{k: _parse(k, v) for k, v in given.items()})
        return cls(**parts).validate()

    @classmethod
    def from_ini(cls, path=DEFAULT_CONFIG):
        ini = configparser.ConfigParser()
        if not ini.read(path):
            raise FileNotFoundError(path)
        return cls.from_dict({name: dict(ini[name]) for name in ini.sections()})
