"""Pedestrian centreline index in local ground metres, shared by terrain windows and kernels."""
import math
import hashlib
from pathlib import Path
import tempfile
import os
from dataclasses import dataclass
import numpy as np
from numba import njit

BIN = 64
# Kernel limits[0:7] retain the original constraints. Optional suffix is a CSR spatial index:
# minimum rate, crop x/y, columns, rows, absolute bucket offsets, then 8 floats per line.
HEADER = 12
STRIDE = 8
KEYS = ("weighted_distance_m", "charged_ascent_m", "charged_descent_m", "charged_grade_exposure_m",
        "road_walk_m", "trail_walk_m", "skid_walk_m", "bush_walk_m",
        "road_distance_discount_m", "trail_distance_discount_m", "skid_distance_discount_m",
        "uncertain_road_distance_discount_m")


def attributes(props):
    return tuple(str(props.get(k) or "unknown").strip().lower()
                 for k in ("FEATURE_TYPE", "ROAD_CLASS", "ROAD_SURFACE"))


def policy(props, settings):
    kind, cls, surface = attributes(props)
    fid = str(props.get("DIGITAL_ROAD_ATLAS_LINE_ID") or "")
    if not fid:
        return
    if fid in settings.road_walk_blocked_ids or str(props.get("ACCESS","")).lower() in ("restricted","closed","private"):
        return "blocked", 0., 1., 3.
    if cls in ("restricted","driveway","water","closed") or surface in ("boat","closed"):
        return
    if not settings.prefer_road_walking or fid in settings.road_walk_no_discount_ids:
        return
    if kind not in ("road", "trail"):
        return
    if cls == "skid":
        if settings.walk_skid_tracks:
            return "skid", settings.walk_skid_factor, 1., 3.
        return
    if kind == "trail" or cls == "trail":
        if settings.walk_mapped_trails:
            return "trail", settings.walk_trail_factor, 1., 3.
        return
    if cls not in ("local", "collector", "resource", "unknown", "unclassified"):
        return
    if surface in ("seasonal", "overgrown", "unknown"):
        if not getattr(settings, f"walk_{surface}_roads"):
            return
    elif surface not in ("paved", "loose", "rough"):
        return
    if cls in ("unknown", "unclassified"):
        if not settings.walk_unknown_roads:
            return
        surface = "unknown"
    elevation = settings.walk_road_elevation_factor if surface in ("paved", "loose", "rough") else 1.
    return surface, getattr(settings, f"walk_{surface}_factor"), elevation, 5.01  # centimetre allowance for ground vs projected grid scale


def lines(features):
    for f in features:
        geom = f.get("geometry") or {}
        parts = geom.get("coordinates") or []
        if geom.get("type") == "LineString":
            parts = [parts]
        elif geom.get("type") != "MultiLineString":
            continue
        for part in parts:
            if len(part) >= 2:
                try:
                    coords = np.asarray(part, float)
                except (ValueError,TypeError):
                    continue
                if coords.ndim==2 and coords.shape[1]>=2 and np.isfinite(coords[:,:2]).all():
                    yield f.get("properties") or {}, coords[:, :2]


def projected_lines(features, metadata, settings):
    """Cache projected source lines independently of policy, search resolution and crop."""
    from pyproj import Transformer
    from rasterio.transform import Affine
    entries = list(lines(features))
    if not entries:
        return
    crs = str(metadata["crs"])
    vertices = np.concatenate([coords for _,coords in entries])
    digest = hashlib.sha256(crs.encode())
    digest.update(vertices.tobytes())
    path = Path(settings.work_dir)/"layers"/("dra-xy-v1-"+digest.hexdigest()[:32]+".npy")
    xy = None
    if path.exists():
        try:
            xy = np.load(path,allow_pickle=False)
            if xy.shape != vertices.shape or xy.dtype != np.float64 or not np.isfinite(xy).all():
                xy = None
        except (OSError,ValueError,EOFError):
            xy = None
    if xy is None:
        tr = Transformer.from_crs(4326,crs,always_xy=True)
        xy = np.column_stack(tr.transform(*vertices.T))
        if np.isfinite(xy).all():
            path.parent.mkdir(parents=True,exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as out:
                tmp = Path(out.name)
                try:
                    np.save(out,xy,allow_pickle=False)
                    out.close()
                    os.replace(tmp,path)
                finally:
                    tmp.unlink(missing_ok=True)
    origin = Affine(*metadata["transform"])*(.5,.5)
    xy -= origin
    xy[:,1] *= -1
    xy /= metadata.get("grid_scale_factor",1.)
    pos = 0
    for props,vertices in entries:
        points = xy[pos:pos+len(vertices)]
        pos += len(vertices)
        if np.isfinite(points).all():
            yield props,points


@dataclass
class Index:
    data: np.ndarray
    labels: list
    paths: list

    @property
    def minimum(self):
        return self.data[7]


def build(features, metadata, terrain, settings):
    if not (settings.prefer_road_walking or settings.road_walk_blocked_ids):
        return
    h, w = terrain.elevation.shape
    cols, rows = int(w*terrain.dx/BIN)+1, int(h*terrain.dy/BIN)+1
    labels, buckets, paths = [], {}, []
    for props, coords in projected_lines(features,metadata,settings):
        rule = policy(props, settings)
        if rule:
            paths.append((str(props["DIGITAL_ROAD_ATLAS_LINE_ID"]), rule, coords))
    if not paths:
        return
    geometry = []
    for fid, rule, points in paths:
        name, rate, elev, width = rule
        if (points[:,0].min()>w*terrain.dx+width or points[:,0].max() < -width or
                points[:,1].min()>h*terrain.dy+width or points[:,1].max() < -width):
            continue
        if rate and np.isfinite(points).all() and np.any((points[:,0]>=-width)&(points[:,0]<=w*terrain.dx+width)&
                                                     (points[:,1]>=-width)&(points[:,1]<=h*terrain.dy+width)):
            geometry.append(points)
        label = len(labels)
        labels.append((fid, name, rate, elev))
        for (x,y),(u,v) in zip(points, points[1:]):
            if not math.isfinite(x+y+u+v) or (x == u and y == v):
                continue
            for r in range(max(0, math.floor((min(y,v)-width)/BIN)), min(rows, int((max(y,v)+width)/BIN)+1)):
                for c in range(max(0, math.floor((min(x,u)-width)/BIN)), min(cols, int((max(x,u)+width)/BIN)+1)):
                    buckets.setdefault(r*cols+c, []).append((x,y,u-x,v-y,width,rate,elev,label))
    count = rows*cols
    sizes = np.zeros(count, np.int64)
    records = []
    for key in sorted(buckets):
        records.extend(buckets[key])
        sizes[key] = STRIDE*len(buckets[key])
    minimum = min((l[2] for l in labels if l[2]), default=1.)
    data = np.concatenate((np.zeros(7), [minimum,0,0,cols,rows],
                           HEADER+count+1+np.r_[0,sizes.cumsum()], np.ravel(records)))
    return Index(data, labels, geometry)


def pack(terrain, limits):
    if terrain.walk is None:
        return limits
    data = terrain.walk.data.copy()
    data[:7] = limits
    return data


@njit(cache=True)
def match(data, x, y, dx, dy):
    cols = int(data[10])
    c, r = int((x+data[8])//BIN), int((y+data[9])//BIN)
    if c < 0 or r < 0 or c >= cols or r >= data[11]:
        return 1., 1., -1
    bucket = HEADER+r*cols+c
    best, rate, elev, label = math.inf, 1., 1., -1
    for i in range(int(data[bucket]), int(data[bucket+1]), STRIDE):
        a, b = x+data[8]-data[i], y+data[9]-data[i+1]
        u, v = data[i+2], data[i+3]
        length2 = u*u+v*v
        projection = (a*u+b*v)/length2
        if data[i+5] and (projection < -1e-8 or projection > 1+1e-8):
            continue
        t = max(0., min(1., projection))
        dist = (a-t*u)**2+(b-t*v)**2
        if dist > data[i+4]**2+1e-7:
            continue
        if data[i+5] == 0:
            return 0., 1., int(data[i+7])
        if (u*dx+v*dy)**2 < .75*length2*(dx*dx+dy*dy):
            continue
        if dist < best-1e-7 or (abs(dist-best) <= 1e-7 and (data[i+6],data[i+5]) > (elev,rate)):
            best, rate, elev, label = dist, data[i+5], data[i+6], int(data[i+7])
    return rate, elev, label


@njit(cache=True)
def factors(data, x, y, dx, dy, d):
    n = max(1, int(math.ceil(d/2-1e-7)))
    rate = elev = 0.
    for j in range(n):
        t = (j+.5)/n
        a,b,_ = match(data, x+t*dx, y+t*dy, dx, dy)
        if not a:
            return 0., 1.
        rate += a
        elev += b
    return rate/n, elev/n


def measure(index, points, distances, dz, lookup=match):
    from .terrain import InvalidRoute
    metrics = dict.fromkeys(KEYS, 0.)
    runs = []
    along = 0.
    for (x,y),(dx,dy),d,h in zip(points, np.diff(points, axis=0), distances, dz):
        n = max(1, math.ceil(d/2-1e-7))
        for j in range(n):
            t = (j+.5)/n
            rate, elev, label = lookup(index.data, x+t*dx, y+t*dy, dx, dy)
            if not rate:
                raise InvalidRoute("blocked pedestrian feature")
            fid, name = index.labels[label][:2] if label >= 0 else (None, "bush")
            kind = name if name in ("bush","trail","skid") else "road"
            metrics[kind+"_walk_m"] += d/n
            if kind != "bush":
                group = "uncertain_road" if name in ("seasonal","overgrown","unknown") else kind
                metrics[group+"_distance_discount_m"] += (1-rate)*d/n
            metrics["weighted_distance_m"] += rate*d/n
            metrics["charged_ascent_m"] += elev*max(0.,h)/n
            metrics["charged_descent_m"] += elev*max(0.,-h)/n
            metrics["charged_grade_exposure_m"] += elev*h*h/(d*n)
            if not runs or runs[-1]["id"] != fid or runs[-1]["surface"] != name:
                runs.append(dict(id=fid, surface=name, mode=kind, start_m=along, factor=rate, elevation_factor=elev))
            along += d/n
            runs[-1]["end_m"] = along
    metrics["surface_segments"] = runs
    return metrics


def accumulate(total, m, offset):
    if "surface_segments" not in m:
        return
    for k in KEYS:
        total[k] = total.get(k, 0.)+m[k]
    runs = total.setdefault("surface_segments", [])
    for run in m["surface_segments"]:
        if runs and runs[-1]["id"] == run["id"] and runs[-1]["surface"] == run["surface"]:
            runs[-1]["end_m"] = offset+run["end_m"]
        else:
            runs.append(dict(run, start_m=offset+run["start_m"], end_m=offset+run["end_m"]))
