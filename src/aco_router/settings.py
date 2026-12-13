"""One strict, serializable configuration for the CLI, UI, and saved runs."""
from dataclasses import asdict, dataclass, field, fields
import configparser
import math
import json
from pathlib import Path
import psutil


@dataclass
class Constraints:
    max_grade_pct: float = 15
    sustained_grade_pct: float = 8
    max_steep_m: float = 40
    recovery_m: float = 20
    min_turn_radius_m: float = 8
    max_side_slope_pct: float = 65
    # Tighter grade and side-slope limits (percentage points) on cells without LiDAR data.
    coarse_grade_margin_pct: float = 0


# Retired ACO parameters are rejected explicitly rather than reported as unknown.
OBSOLETE_ACO_KEYS = {"num_ants", "iterations", "alpha", "beta", "rho", "evaporation", "evaporation_rate",
                     "q0", "pheromone_deposit", "initial_pheromone", "use_gpu", "elite_ants", "tabu", "seed"}
# Retired settings and why: 3.2 dropped penalty alternatives and optional layer acquisition (now
# always on); 3.3 replaced the three objectives with one route that weighs every cost.
REMOVED_KEYS = {"online_layers": "Removed in 3.2: geographic layers are always acquired."}
REMOVED_KEYS.update({key: "Removed in 4.0: whole-area screening replaced corridor mode and its coarse guides."
                     for key in ("mode", "coarse_factor", "corridor_count")})
REMOVED_KEYS["objectives"] = "Removed in 3.3: the planner returns one route whose cost combines every weight."
AUTO = "auto"


# Ordered easiest to hardest: a route that is infeasible under one profile retries under the next.
PROFILES = {
    "easy": asdict(Constraints(10, 5, 20, 30, 10, 45)),
    "beginner": asdict(Constraints()),
    "reasonably_fit": asdict(Constraints(25, 12, 80, 15, 5, 85)),
    "advanced": asdict(Constraints(35, 18, 150, 10, 3, 110)),
}


def harder_profile(profile):
    names = list(PROFILES)
    index = names.index(profile)
    return names[index+1] if index+1 < len(names) else None


def polygon_bounds(ring):
    lons, lats = [p[0] for p in ring], [p[1] for p in ring]
    return [min(lons), min(lats), max(lons), max(lats)]


def point_in_polygon(x, y, ring):
    """Even-odd rule; points on an edge count as inside."""
    inside = False
    n = len(ring)
    for i in range(n):
        (x1, y1), (x2, y2) = ring[i], ring[(i+1) % n]
        cross = (x2-x1)*(y-y1)-(y2-y1)*(x-x1)
        if abs(cross) <= 1e-12 and min(x1, x2)-1e-12 <= x <= max(x1, x2)+1e-12 and min(y1, y2)-1e-12 <= y <= max(y1, y2)+1e-12:
            return True
        if (y1 > y) != (y2 > y) and x < x1+(y-y1)*(x2-x1)/(y2-y1):
            inside = not inside
    return inside


def polygon_self_intersects(ring):
    """True when two non-adjacent edges of the closed ring touch or cross (repeated closing vertex ignored)."""
    points = [tuple(p) for p in ring]
    if len(points) > 3 and points[0] == points[-1]:
        points = points[:-1]
    n = len(points)
    def orient(p, q, r):
        v = (q[0]-p[0])*(r[1]-p[1])-(q[1]-p[1])*(r[0]-p[0])
        return 0 if abs(v) < 1e-15 else (1 if v > 0 else -1)
    def on(p, q, r):
        return min(p[0], q[0]) <= r[0] <= max(p[0], q[0]) and min(p[1], q[1]) <= r[1] <= max(p[1], q[1])
    for i in range(n):
        a, b = points[i], points[(i+1) % n]
        for j in range(i+1, n):
            if j == i or (j+1) % n == i or j == (i+1) % n:
                continue
            c, d = points[j], points[(j+1) % n]
            o1, o2, o3, o4 = orient(a, b, c), orient(a, b, d), orient(c, d, a), orient(c, d, b)
            if (o1 != o2 and o3 != o4) or (o1 == 0 and on(a, b, c)) or (o2 == 0 and on(a, b, d)) or (o3 == 0 and on(c, d, a)) or (o4 == 0 and on(c, d, b)):
                return True
    return n < 3


@dataclass
class Weights:
    """Route cost = length + these penalties, all in equivalent metres of trail.

    grade multiplies sum(grade^2 x length): climbing a fixed height is cheapest near 1/sqrt(grade)
    (150 -> about 8% on open ground; about 11-13% across 30-50% hillsides, where side slope also counts).
    """
    grade: float = 150
    ascent: float = 4
    descent: float = 1
    side_slope: float = 3
    curvature: float = 20
    stream_crossing: float = 200


@dataclass
class Settings:
    start_lat: float = 49.73978
    start_lon: float = -117.63933
    end_lat: float = 49.75359
    end_lon: float = -117.61227
    profile: str = "beginner"
    constraints: Constraints | None = None
    weights: Weights = field(default_factory=Weights)
    # "auto": finest available elevation data, and the widest buffer that data covers.
    resolution_m: float | str = AUTO
    buffer_m: float | str = AUTO
    auto_buffer_min_m: float = 500
    auto_buffer_max_m: float = 5000
    # The auto margin is at most this × the straight-line endpoint distance (within auto_buffer_min_m..max_m); 0 = auto_buffer_max_m.
    auto_buffer_factor: float = 1.0
    # With a drawn or fixed area, the finest data covering at least this share of it is used; gaps take coarser data.
    auto_coverage_min_pct: float = 95
    bounds: list[float] | None = None  # west, south, east, north, WGS84
    # Drawn search area: [[lon, lat], ...] (WGS84, at least 3 vertices); bounds become its bounding box.
    search_polygon: list[list[float]] | None = None
    time_limit_s: float = 1800  # per corridor (and proof) of each profile attempt
    memory_limit_mb: float | None = None
    construction: bool = True
    data_dir: str = "data"
    work_dir: str = ".trail-planner"
    max_download_gb: float = 20
    target_crs: str | None = None
    # Fine-grid window around a refined stretch (m): twice this on each side.
    corridor_width_m: float = 500
    # Viable corridors: routes within max_cost_increase_pct of the best route's cost; two routes share a
    # corridor when at least max_overlap_pct of each lies within alternative_separation_m of the other.
    alternatives: bool = True
    max_cost_increase_pct: float = 25
    max_overlap_pct: float = 80
    alternative_separation_m: float = 100
    calibration_runs: int = 6
    calibration_time_s: float = 120  # per route
    calibration_resolution_m: float = 10
    # Variable resolution (resolution_m = auto): finer data under the route is re-searched at its own spacing.
    refine_resolution_min_m: float = 2
    # The winning corridor is re-solved end to end at about this spacing (m) before refinement; 0 = off.
    cascade_resolution_m: float = 5
    seam_tolerance_m: float = 0.5
    seam_slope_tolerance_pct: float = 2
    seam_correction_m: float = 300
    live_view: bool = True
    # CPU threads for searches; auto = logical CPUs - 1, 1 = serial. Also how many corridor bands and refinement
    # pieces run at once (planner.corridor_workers) and how memory_limit_mb is shared between them (worker_memory).
    workers: int | str = AUTO
    road_origin_id: str = ""
    road_stop: list[float] | None = None
    road_refresh: bool = False
    use_roads: bool = False
    prefer_road_walking: bool = False
    walk_mapped_trails: bool = False
    walk_skid_tracks: bool = False
    walk_unknown_roads: bool = False
    walk_seasonal_roads: bool = False
    walk_overgrown_roads: bool = False
    allow_rough_roads: bool = False
    allow_unknown_roads: bool = False
    road_snap_m: float = 50.0
    road_max_drive_km: float = 60.0
    road_max_expansion_km: float = 30.0
    road_time_limit_s: float = 1800.0
    road_transfer_cost_m: float = 100.0
    road_paved_rate: float = 0.06
    road_loose_rate: float = 0.12
    road_rough_rate: float = 0.3
    road_unknown_rate: float = 0.45
    road_local_factor: float = 1.1
    road_resource_factor: float = 1.25
    road_long_drive_threshold_km: float = 0.0
    road_long_drive_rate: float = 0.0
    walk_paved_factor: float = 0.5
    walk_loose_factor: float = 0.5
    walk_rough_factor: float = 0.5
    walk_trail_factor: float = 0.5
    walk_skid_factor: float = 0.95
    walk_unknown_factor: float = 0.9
    walk_seasonal_factor: float = 0.9
    walk_overgrown_factor: float = 0.95
    walk_road_elevation_factor: float = 0.0
    road_blocked_ids: list[str] = field(default_factory=list)
    road_walk_no_discount_ids: list[str] = field(default_factory=list)
    road_walk_blocked_ids: list[str] = field(default_factory=list)


    def __post_init__(self):
        if self.constraints is None:
            if self.profile not in PROFILES:
                raise ValueError("Unknown hiking profile")
            self.constraints = Constraints(**PROFILES[self.profile])
        if self.search_polygon and self.bounds is None:
            self.bounds = polygon_bounds(self.search_polygon)

    def validate(self):
        for key in ("construction", "live_view", "alternatives", "road_refresh", 'use_roads', 'prefer_road_walking', 'walk_mapped_trails', 'walk_skid_tracks', 'walk_unknown_roads', 'walk_seasonal_roads', 'walk_overgrown_roads', 'allow_rough_roads', 'allow_unknown_roads'):
            if not isinstance(getattr(self,key),bool):
                raise ValueError(f"{key} must be a boolean")
        if self.road_stop is not None:
            if (not isinstance(self.road_stop,list) or len(self.road_stop)!=2 or
                    any(type(v) not in (float,int) or not math.isfinite(v) or abs(v)>lim
                        for v,lim in zip(self.road_stop,(180,90)))):
                raise ValueError("road_stop must be [longitude, latitude]")
        if not isinstance(self.road_origin_id, str):
            raise ValueError("Invalid origin ID")
        for key, value in vars(self).items():
            if not key.startswith(("walk_", "road_")):
                continue
            if key.endswith("_ids"):
                if not isinstance(value, list) or not all(isinstance(i, str) and i.strip() for i in value):
                    raise ValueError(f"{key} requires a list of string IDs")
            elif type(getattr(type(self), key, None)) is float:
                zero = key in ("road_transfer_cost_m", "road_long_drive_threshold_km", "road_long_drive_rate",
                               "walk_road_elevation_factor", "road_max_expansion_km")
                if type(value) not in (int, float) or value < 0 or (not zero and value == 0) or (key.startswith("walk_") and value > 1):
                    raise ValueError(f"Invalid {key}")
        if not self.road_paved_rate <= self.road_loose_rate <= self.road_rough_rate <= self.road_unknown_rate:
            raise ValueError("Road rates must increase with difficulty")
        if bool(self.road_long_drive_threshold_km) != bool(self.road_long_drive_rate):
            raise ValueError("Set both long drive threshold and rate")
        for key in ("resolution_m", "buffer_m"):
            value = getattr(self,key)
            if value != AUTO and (isinstance(value,(str,bool)) or not isinstance(value,(int,float)) or not value > 0):
                raise ValueError(f"{key} must be positive or 'auto'")
        for name, obj in (("settings", self), ("constraints", self.constraints), ("weights", self.weights)):
            for f in fields(obj):
                value = getattr(obj, f.name)
                if isinstance(value, (int, float)) and not isinstance(value, bool) and not math.isfinite(value):
                    raise ValueError(f"{name}.{f.name} must be finite")
        if self.profile not in PROFILES:
            raise ValueError("Unknown hiking profile")
        for key in ("start_lat", "end_lat"):
            if not -90 <= getattr(self, key) <= 90:
                raise ValueError(f"Invalid {key}")
        for key in ("start_lon", "end_lon"):
            if not -180 <= getattr(self, key) <= 180:
                raise ValueError(f"Invalid {key}")
        for key in ("time_limit_s", "corridor_width_m", "auto_buffer_min_m", "auto_buffer_max_m", "max_download_gb",
                    "calibration_time_s", "calibration_resolution_m", "refine_resolution_min_m", "alternative_separation_m"):
            if getattr(self, key) <= 0:
                raise ValueError(f"{key} must be positive")
        for key in ("seam_tolerance_m", "seam_slope_tolerance_pct", "seam_correction_m", "auto_buffer_factor"):
            if getattr(self, key) < 0:
                raise ValueError(f"{key} must not be negative")
        if self.workers != AUTO and (isinstance(self.workers,bool) or not isinstance(self.workers,int) or self.workers < 1):
            raise ValueError("workers must be an integer of at least 1 or 'auto'")
        if self.cascade_resolution_m != 0 and not self.cascade_resolution_m >= self.refine_resolution_min_m:
            raise ValueError("cascade_resolution_m must be 0 (off) or at least refine_resolution_min_m")
        if self.memory_limit_mb is not None and self.memory_limit_mb <= 0:
            raise ValueError("memory_limit_mb must be positive")
        if self.max_cost_increase_pct < 0:
            raise ValueError("max_cost_increase_pct must not be negative")
        if not 0 < self.max_overlap_pct <= 100:
            raise ValueError("max_overlap_pct must be above 0 and at most 100")
        if not 0 < self.auto_coverage_min_pct <= 100:
            raise ValueError("auto_coverage_min_pct must be above 0 and at most 100")
        if self.auto_buffer_min_m > self.auto_buffer_max_m:
            raise ValueError("auto_buffer_min_m must not exceed auto_buffer_max_m")
        if not isinstance(self.calibration_runs, int) or isinstance(self.calibration_runs, bool) or not 1 <= self.calibration_runs <= 50:
            raise ValueError("calibration_runs must be an integer from 1 to 50")
        if any(v < 0 for v in asdict(self.weights).values()):
            raise ValueError("Cost weights must be nonnegative")
        c = self.constraints
        if any(v < 0 for v in asdict(c).values()) or c.sustained_grade_pct > c.max_grade_pct:
            raise ValueError("Invalid grade or construction constraints")
        if c.recovery_m <= 0:
            raise ValueError("recovery_m must be positive")
        if not self.construction and c.min_turn_radius_m:
            raise ValueError("construction=false requires min_turn_radius_m=0")
        if self.bounds is not None:
            if len(self.bounds) != 4 or not all(math.isfinite(x) for x in self.bounds):
                raise ValueError("bounds must contain four finite coordinates")
            w, s, e, n = self.bounds
            if not (-180 <= w < e <= 180 and -90 <= s < n <= 90):
                raise ValueError("Invalid WGS84 search bounds")
            if not all(w <= lon <= e and s <= lat <= n for lat, lon in ((self.start_lat, self.start_lon), (self.end_lat, self.end_lon))):
                raise ValueError("Endpoints must lie inside search bounds")
        if self.search_polygon is not None:
            ring = self.search_polygon
            if (not isinstance(ring, list) or len(ring) < 3 or
                    not all(isinstance(p, (list, tuple)) and len(p) == 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in p) for p in ring)):
                raise ValueError("search_polygon must be a list of at least three finite [lon, lat] pairs")
            if not all(-180 <= lon <= 180 and -90 <= lat <= 90 for lon, lat in ring):
                raise ValueError("Invalid WGS84 search_polygon")
            if polygon_self_intersects(ring):
                raise ValueError("search_polygon must not intersect itself")
            if self.bounds is None:
                raise ValueError("search_polygon requires bounds")
            w, s, e, n = polygon_bounds(ring)
            b = self.bounds
            if not (b[0] <= w+1e-9 and b[1] <= s+1e-9 and e <= b[2]+1e-9 and n <= b[3]+1e-9):
                raise ValueError("bounds must contain search_polygon")
            if not all(point_in_polygon(lon, lat, ring) for lat, lon in ((self.start_lat, self.start_lon), (self.end_lat, self.end_lon))):
                raise ValueError("Endpoints must lie inside search_polygon")
        return self

    def worker_count(self):
        """workers as a number: auto is max(1, logical CPUs - 1)."""
        return max(1,(psutil.cpu_count(logical=True) or 1)-1) if self.workers == AUTO else self.workers

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        data = dict(data)
        obsolete = OBSOLETE_ACO_KEYS & (set(data) | set(data.get("constraints") or {}))
        if obsolete:
            raise ValueError("Obsolete ACO configuration: " + ", ".join(sorted(obsolete)) + ". ACO parameters are not supported.")
        removed = sorted(set(REMOVED_KEYS) & set(data))
        if removed:
            raise ValueError(f"{', '.join(removed)}: {REMOVED_KEYS[removed[0]]}")
        profile = data.get("profile", "beginner")
        if profile not in PROFILES:
            raise ValueError("Unknown hiking profile")
        try:
            data["constraints"] = Constraints(**(PROFILES[profile] | data.get("constraints", {})))
            data["weights"] = Weights(**data.get("weights", {}))
            return cls(**data).validate()
        except TypeError as exc:
            raise ValueError(f"Unknown or invalid configuration field: {exc}") from exc

    @classmethod
    def from_ini(cls, path):
        ini = configparser.ConfigParser()
        if not ini.read(Path(path)):
            raise ValueError(f"Configuration not found: {path}")
        if set(ini.sections()) & {"ACO", "aco_parameters", "optimization", "Constraints", "DEM"}:
            raise ValueError("Obsolete ACO configuration. Use config.ini.template for the trail planner; ACO parameters are not supported.")
        allowed = {"roads", "route", "planner", "constraints", "weights"}
        if set(ini.sections()) - allowed:
            raise ValueError("Unknown configuration section")
        base = cls().to_dict()
        data = {}
        for section in ini.sections():
            target = {} if section in ("constraints", "weights") else data
            defaults = base[section] if section in ("constraints", "weights") else base
            for key, value in ini[section].items():
                if key in REMOVED_KEYS:
                    raise ValueError(f"{key}: {REMOVED_KEYS[key]}")
                if key not in defaults:
                    raise ValueError(f"Unknown setting: {key}")
                default = defaults[key]
                if isinstance(default, bool):
                    target[key] = ini[section].getboolean(key)
                elif key.endswith("_ids") or key=="road_stop":
                    target[key] = json.loads(value)
                elif key == "bounds":
                    target[key] = [float(s) for s in value.split(",")]
                elif key == "search_polygon":
                    # lon lat pairs separated by semicolons; empty means no drawn area.
                    target[key] = [[float(v) for v in pair.split()] for pair in value.split(";") if pair.strip()] or None
                elif key in ("resolution_m", "buffer_m", "workers") and value.strip().lower() == AUTO:
                    target[key] = AUTO
                elif key == "workers":
                    try:
                        target[key] = int(value)
                    except ValueError as exc:
                        raise ValueError("workers must be an integer of at least 1 or 'auto'") from exc
                elif isinstance(default, (int, float)) or key in ("memory_limit_mb", "resolution_m", "buffer_m"):
                    target[key] = int(value) if key in ("calibration_runs",) else float(value)
                else:
                    target[key] = value
            if section in ("constraints", "weights"):
                data[section] = target
        return cls.from_dict(data)
