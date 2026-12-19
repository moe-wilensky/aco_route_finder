"""The least-effort job for the map app (completion plan C1): what aco_router.web runs for a job of kind
`least_effort`, in its persistent worker.

Imports nothing heavy at module level: aco_router.web asks `describe()` whether the native engine is installed
(without it the mode is hidden and the rest of the app works) and imports the engine only inside `run`.
"""
import configparser
import importlib.util
import json
import math
from pathlib import Path

KIND = "least_effort"
RESOLUTION_M = 10.  # the walking grid's spacing, and where the area has no LiDAR NO_LIDAR_RESOLUTION_M
NO_LIDAR_RESOLUTION_M = 25.
LIVE_INTERVAL_S = .5  # live routes at most this often
MAX_IMAGE_CELLS = 1000  # the accessibility image's longest side (cells, strided above it)
# Accessibility colours: settled cells from least to most effort, unreachable ones grey; unsettled ones clear.
RAMP = ((26, 152, 80), (145, 207, 96), (254, 224, 139), (252, 141, 89), (215, 48, 39))
UNREACHABLE_RGBA = (90, 90, 90, 110)
SETTLED_ALPHA = 150


def available():
    """(True, None) when the native engine is installed, else (False, why)."""
    if importlib.util.find_spec("least_effort_native") is None:
        return False, "the least-effort engine (least_effort_native) is not installed"
    return True, None


def defaults(config=None):
    """The least-effort Settings the app starts from: least_effort.ini (or `config`) when present, else the
    built-in defaults."""
    from .settings import DEFAULT_CONFIG, Settings
    path = Path(config or DEFAULT_CONFIG)
    return Settings.from_ini(path) if path.exists() else Settings()


def describe(config=None):
    """What /api/settings reports: availability, default settings, the named profiles and that the effort
    factors are not calibrated yet (completion plan D4)."""
    from .settings import HIKING_PROFILES, VEHICLES
    ok, reason = available()
    out = {"available": ok, "reason": reason, "calibrated": False,
           "profiles": sorted(HIKING_PROFILES), "vehicles": sorted(VEHICLES)}
    try:
        out["defaults"] = defaults(config).to_dict()
    except (OSError, ValueError, configparser.Error) as exc:  # a broken least_effort.ini hides the mode, with the reason
        out |= {"available": False, "reason": f"least_effort.ini: {exc}", "defaults": None}
    return out


def settings_of(payload, config=None):
    """(aco_router Settings, least-effort Settings, options) of a job payload: `settings` (the app's settings:
    endpoints, area, data and work directories), `least_effort` (overrides of the defaults, by section) and
    `options` (`resolution_m`, `no_lidar_resolution_m`, `fetch`, `origin_road_id`, `accessibility`). Raises
    ValueError on anything unknown."""
    from aco_router.settings import Settings as ExistingSettings

    from .settings import Settings
    existing = ExistingSettings.from_dict(payload.get("settings") or {})
    base = defaults(config).to_dict()
    for section, values in (payload.get("least_effort") or {}).items():
        if not isinstance(values, dict):
            raise ValueError(f"least_effort.{section} must be a section of settings")
        base[section] = {**base.get(section, {}), **values}
    effort = Settings.from_dict(base)
    options = dict(payload.get("options") or {})
    unknown = set(options) - {"resolution_m", "no_lidar_resolution_m", "fetch", "origin_road_id", "accessibility"}
    if unknown:
        raise ValueError(f"Unknown least-effort option: {sorted(unknown)[0]}")
    options = {"resolution_m": float(options.get("resolution_m", RESOLUTION_M)),
               "no_lidar_resolution_m": float(options.get("no_lidar_resolution_m", NO_LIDAR_RESOLUTION_M)),
               "fetch": bool(options.get("fetch", True)), "origin_road_id": options.get("origin_road_id") or None,
               "accessibility": bool(options.get("accessibility", True))}
    for name in ("resolution_m", "no_lidar_resolution_m"):
        if not 0 < options[name] < math.inf:
            raise ValueError(f"{name} must be positive")
    return existing, effort, options


def finite(value):
    """JSON-safe: non-finite floats become None (the job files are written without NaN or infinity)."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite(v) for v in value]
    if hasattr(value, "item") and callable(value.item):  # numpy scalars
        return finite(value.item())
    return value


def _lines(result, name):
    """A journey's legs as GeoJSON LineStrings in WGS84 (the live view's routes)."""
    from pyproj import Transformer
    wgs = Transformer.from_crs(result.crs, "EPSG:4326", always_xy=True)
    return [{"type": "Feature", "geometry": {"type": "LineString",
                                             "coordinates": [list(wgs.transform(*p)) for p in leg.coordinates]},
             "properties": {"journey": name, "order": i, "kind": leg.kind, "on": leg.on,
                            "effort_min": leg.effort_min}} for i, leg in enumerate(result.legs)]


def live_view(update):
    """engine/geodata.journey's progress update as the job's live view: each journey's best so far (status,
    effort, lower bound, its legs in WGS84) with the growth round it belongs to."""
    journeys = {name: {"status": one.status, "effort_min": one.effort_min if one.legs else None,
                       "lower_bound_min": one.stats.get("lower_bound_min"),
                       "features": _lines(one, name)} for name, one in update["journeys"].items()}
    return finite({"kind": KIND, "elapsed_s": update["elapsed_s"], "round": update["round"],
                   "buffer_m": update["buffer_m"], "road_margin_m": update["road_margin_m"],
                   "lower_bounds": update["lower_bounds"], "journeys": journeys})


def accessibility_image(field, grid):
    """The accessibility field as a PNG overlay (data URL and WGS84 bounds), None when unavailable: settled cells
    coloured from least to most effort to the destination, unreachable ones grey, unsettled ones clear."""
    import base64

    import numpy as np
    from rasterio.transform import Affine

    from aco_router.geodata import _png
    from .engine import SETTLED, UNREACHABLE
    if not field or field.get("status") != "ok":
        return None
    step = max(1, math.ceil(max(grid.shape) / MAX_IMAGE_CELLS))
    effort, state = field["effort_min"][::step, ::step], field["state"][::step, ::step]
    rgba = np.zeros((4, *effort.shape), np.uint8)
    settled = state == SETTLED
    if settled.any():
        top = float(np.nanmax(effort[settled])) or 1.
        ramp = np.array(RAMP, float)
        where = np.clip(np.nan_to_num(effort, nan=0.) / top, 0, 1) * (len(RAMP) - 1)
        low = np.minimum(where.astype(int), len(RAMP) - 2)
        mix = ramp[low] + (ramp[low + 1] - ramp[low]) * (where - low)[..., None]
        for band in range(3):
            rgba[band][settled] = mix[..., band][settled].astype(np.uint8)
        rgba[3][settled] = SETTLED_ALPHA
    for band, value in enumerate(UNREACHABLE_RGBA):
        rgba[band][state == UNREACHABLE] = value
    transform = Affine(grid.cell_m * step, 0, grid.origin_x, 0, -grid.cell_m * step, grid.origin_y)
    image = _png(rgba, transform, grid.crs)
    return {"url": "data:image/png;base64," + base64.b64encode(image["png"]).decode(), "bounds": image["bounds"],
            "max_effort_min": float(np.nanmax(effort[settled])) if settled.any() else None,
            "legend": {"settled": "effort to the destination on foot, least (green) to most (red)",
                       "unreachable": "no walk reaches the destination from here", "unsettled": "not searched"}}


def run(directory, payload, cancelled=lambda: False, progress=lambda info: None, memo=None, config=None):
    """One least-effort job: geodata.journey for the payload (settings_of), live routes through progress
    ({"phase", "live"}), and the result (returned, JSON-safe; the caller publishes it) with the journey's GeoJSON
    and GPX written beside it (`journey.geojson`, `journey.gpx`). memo: the persistent worker's dict; it keeps
    the last search (geodata.journey's kept_searches), so a job that changes only the origin starts from it."""
    from . import geodata, results
    existing, effort, options = settings_of(payload, config)
    directory = Path(directory)
    memo = {} if memo is None else memo
    kept_searches = memo.setdefault("kept_searches", {})

    def live(update):
        progress({"phase": f"searching (round {update['round'] + 1})", "live": live_view(update)})

    result, context = geodata.journey(existing, effort, options["resolution_m"], options["no_lidar_resolution_m"],
                                      fetch=options["fetch"], origin_road_id=options["origin_road_id"],
                                      progress=lambda text: progress({"phase": text}), live=live,
                                      cancelled=cancelled, live_interval_s=LIVE_INTERVAL_S,
                                      accessibility=options["accessibility"], kept_searches=kept_searches)
    progress({"phase": "writing the result"})
    collection = results.to_geojson(result)
    (directory / "journey.geojson").write_text(json.dumps(finite(collection)))
    (directory / "journey.gpx").write_text(results.to_gpx(result))
    grid = context["grid"]
    return finite(results.to_json(result) | {
        "kind": KIND, "geojson": collection, "calibrated": False,
        "accessibility_image": accessibility_image(result.accessibility, grid) if options["accessibility"] else None,
        "kept_reused": context["kept_reused"],
        "settings": existing.to_dict(), "least_effort": effort.to_dict(), "options": options,
        "grid": {"crs": grid.crs, "shape": list(grid.shape), "cell_m": grid.cell_m,
                 "cache_key": context["grid_info"]["cache_key"]},  # compare.py reads the grid back from the cache
        "growth": context["rounds"], "stopped": context["stopped"],
        "shorter_drive_s": context.get("shorter_drive_s")})
