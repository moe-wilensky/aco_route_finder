"""Windowed DEM preparation and explicit, cached BC public-data access."""
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import threading
import time
import warnings
from urllib.parse import urlparse
import numpy as np
import requests
import rasterio
from rasterio.features import rasterize
from rasterio.transform import Affine, from_origin, rowcol, xy
from rasterio.warp import reproject, transform_bounds, transform_geom, Resampling
from rasterio.vrt import WarpedVRT
from pyproj import CRS, Proj, Transformer
import psutil
from scipy.ndimage import binary_erosion, distance_transform_edt, uniform_filter
from .settings import AUTO, point_in_polygon
from .terrain import Terrain

WFS = "https://openmaps.gov.bc.ca/geo/pub/wfs"
LIDAR = "https://services6.arcgis.com/ubm4tcTYICKBpist/arcgis/rest/services/LiDAR_BC_S3_Public/FeatureServer"
# Bare-earth DEM indexes (layers 1-3 are surface models, 4 is point clouds); verified 2026-11-19.
LIDAR_DEM_LAYERS = {5:"LiDAR DEM Index 1:2,500", 6:"LiDAR DEM Index 1:20,000"}
# NRCan Medium Resolution DEM (30 m DTM, cloud-optimised, EPSG:3979): nationwide fallback; verified 2026-11-19.
MRDEM = "https://canelevation-dem.s3.ca-central-1.amazonaws.com/mrdem-30/mrdem-30-dtm.tif"
MRDEM_PIXEL_M = 30.
MRDEM_PRODUCT = "NRCan MRDEM 30 m DTM"
LIDAR_TILE_BYTES_ESTIMATE = 150_000_000  # used only when a tile's size cannot be queried
# Pixel sizes within this ratio of a class's finest member form one resolution class.
CLASS_BAND = 1.1
# Valid-data masks of local rasters are measured at about this cell size (metres).
MASK_CELL_M = 50.
# How datasets meet in the mosaic: "corrected" (coarser data shifted to the finer data near its
# edge), or "hard"/"feather" (used only by benchmarks/seam_holdout.py for comparison).
MOSAIC_METHOD = "corrected"
FEATHER_M = 100.
# Slopes differenced only within one dataset (terrain.source_gradient). Off: the LiDAR holdout test
# (benchmarks/seam_holdout.py, 8 tiles, 2026-11-20) found it slightly worse than plain slopes once
# correct_edges has removed the step (slope error within 50 m of the edge 7.06% vs 6.85%).
SAME_DATASET_SLOPES = False
MOSAIC_VERSION = 4
LAYERS = {
    "lakes":"pub:WHSE_BASEMAPPING.FWA_LAKES_POLY",
    "rivers":"pub:WHSE_BASEMAPPING.FWA_RIVERS_POLY",
    "streams":"pub:WHSE_BASEMAPPING.FWA_STREAM_NETWORKS_SP",
    "roads":"pub:WHSE_BASEMAPPING.DRA_DGTL_ROAD_ATLAS_MPAR_SP",
    "trails":"pub:WHSE_FOREST_TENURE.FTEN_RECREATION_LINES_SVW",
}


class MissingData(FileNotFoundError):
    """Required elevation coverage is absent; reported as the missing_data outcome."""


class OfflineSession:
    """Stands in for requests when TRAIL_PLANNER_OFFLINE is set (tests, air-gapped use)."""
    offline = True

    def get(self, *args, **kwargs):
        raise requests.ConnectionError("offline (TRAIL_PLANNER_OFFLINE is set)")

    head = get


def default_session():
    return OfflineSession() if os.environ.get("TRAIL_PLANNER_OFFLINE") else requests


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,name = tempfile.mkstemp(dir=path.parent,suffix=".tmp")
    try:
        with os.fdopen(fd,"w") as out:
            json.dump(value,out,allow_nan=False)
        os.replace(name,path)
    finally:
        Path(name).unlink(missing_ok=True)


def cache_key(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()[:24]


def _metric_crs(settings):
    lon = (settings.start_lon+settings.end_lon)/2
    lat = (settings.start_lat+settings.end_lat)/2
    crs = CRS.from_user_input(settings.target_crs or f"EPSG:{(32600 if lat>=0 else 32700)+min(60,max(1,int((lon+180)//6)+1))}")
    if not crs.is_projected or any(abs(a.unit_conversion_factor-1)>1e-9 for a in crs.axis_info):
        raise ValueError("target_crs must be projected in metres")
    return crs


def _endpoint_xy(settings, crs):
    return Transformer.from_crs(4326,crs,always_xy=True).transform([settings.start_lon,settings.end_lon],[settings.start_lat,settings.end_lat])


def auto_buffer_cap(settings):
    """The widest margin (m) an "auto" buffer may take: auto_buffer_factor × the straight-line endpoint
    distance in the search CRS, clamped to auto_buffer_min_m..auto_buffer_max_m; factor 0 gives auto_buffer_max_m."""
    if not settings.auto_buffer_factor:
        return float(settings.auto_buffer_max_m)
    x,y = _endpoint_xy(settings,_metric_crs(settings))
    distance = math.hypot(x[1]-x[0],y[1]-y[0])
    return float(min(max(settings.auto_buffer_factor*distance,settings.auto_buffer_min_m),settings.auto_buffer_max_m))


def aligned_buffer(settings, resolution):
    """A margin set by auto_buffer_cap, widened (by less than one cell) so the whole-area grid at this spacing keeps
    the cells the auto_buffer_max_m margin gives: auto_buffer_max_m − R × floor((auto_buffer_max_m − margin) / R).
    The grid's origin is the endpoint box's corner minus the margin, so any other margin moves every cell."""
    top = float(settings.auto_buffer_max_m)
    return top-resolution*math.floor((top-settings.buffer_m)/resolution+1e-9)


def search_bounds(settings, buffer=None):
    """Projected CRS, metric bounds and WGS84 bounds. An "auto" buffer uses auto_buffer_cap."""
    crs = _metric_crs(settings)
    if settings.bounds:
        bounds = transform_bounds("EPSG:4326",crs,*settings.bounds,densify_pts=21)
    else:
        x,y = _endpoint_xy(settings,crs)
        b = settings.buffer_m if buffer is None else buffer
        b = auto_buffer_cap(settings) if b==AUTO else b
        bounds = min(x)-b,min(y)-b,max(x)+b,max(y)+b
    wgs = transform_bounds(crs,4326,*bounds,densify_pts=21)
    return crs,bounds,wgs


# discover_local's per-file facts, by (path, inode, size, mtime_ns): a file not changed since is not opened again (E1: warm
# least-effort rounds and app requests discovered every raster each time). Transformers are kept per thread.
_raster_facts = {}
_sidecars = {}
_local = threading.local()


def _to_metric(src_crs, metric_crs):
    cache = _local.__dict__.setdefault("transformers", {})
    key = (src_crs, str(metric_crs))
    if key not in cache:
        cache[key] = Transformer.from_crs(src_crs, metric_crs, always_xy=True)
    return cache[key]


def _facts(path, stat):
    key = (str(path), stat.st_ino, stat.st_size, stat.st_mtime_ns)
    if key not in _raster_facts:
        with rasterio.open(path) as src:
            _raster_facts[key] = None if not src.crs else {
                "crs": str(src.crs), "res": list(src.res), "transform": tuple(src.transform)[:6],
                "size": (src.width, src.height), "units": CRS.from_user_input(src.crs).axis_info[0].unit_name,
                "bounds": list(transform_bounds(src.crs,4326,*src.bounds,densify_pts=21))}
    return _raster_facts[key]


def _sidecar(path):
    stat = path.stat()
    key = (str(path), stat.st_ino, stat.st_size, stat.st_mtime_ns)
    if key not in _sidecars:
        _sidecars[key] = path.read_text()
    return json.loads(_sidecars[key])


def discover_local(settings):
    """Return (sources, skipped); unusable rasters are reported, never dropped silently."""
    metric_crs,_,bounds = search_bounds(settings)
    sources, skipped = [], []
    roots = [Path(settings.data_dir),Path(settings.work_dir)/"downloads"]
    for root in roots:
        if not root.exists():
            continue
        for path in sorted(root.rglob("*")):
            if path.suffix.lower() not in (".dem",".tif",".tiff"):
                continue
            resolved, stat = path.resolve(), path.stat()
            facts = _facts(resolved, stat)
            if facts is None:
                skipped.append({"path":str(resolved),"reason":"raster has no CRS"})
                continue
            b = facts["bounds"]
            if b[0]>=bounds[2] or b[2]<=bounds[0] or b[1]>=bounds[3] or b[3]<=bounds[1]:
                continue
            transform = Affine(*facts["transform"])
            x,y = transform*(facts["size"][0]/2,facts["size"][1]/2)
            mx,my = _to_metric(facts["crs"],metric_crs).transform([x,x+transform.a,x+transform.b],[y,y+transform.d,y+transform.e])
            native_m = [math.hypot(mx[1]-mx[0],my[1]-my[0]),math.hypot(mx[2]-mx[0],my[2]-my[0])]
            source = {"path":str(resolved),"bounds":list(b),"crs":facts["crs"],"pixel_size":list(facts["res"]),"pixel_size_m":native_m,"units":facts["units"],"bytes":stat.st_size,"mtime_ns":stat.st_mtime_ns,"lidar":root.name=="downloads" and path.parent.name!="mrdem"}
            sidecar = path.with_suffix('.json')
            if root.name=="downloads" and sidecar.exists():
                source['acquisition'] = _sidecar(sidecar)
                source['product'] = source['acquisition'].get('product')
            source["label"] = source_label(source)
            sources.append(source)
    return sources, skipped


def source_label(source):
    if source.get("product"):
        return source["product"]
    if source["lidar"]:
        return "cached LiDAR"
    return "CDED (local .dem)" if source["path"].lower().endswith(".dem") else "local DEM"


def resolution_classes(pixels):
    """Ascending class pixel sizes: a pixel more than CLASS_BAND x the previous class starts a new one."""
    classes = []
    for pixel in sorted(pixels):
        if not classes or pixel > classes[-1]*CLASS_BAND:
            classes.append(pixel)
    return classes


def class_index(pixel, classes):
    return max(i for i,c in enumerate(classes) if c <= pixel*(1+1e-9))


def source_tiers(sources):
    """Datasets in mosaic order (lowest priority first): non-LiDAR before LiDAR, coarse before fine.

    A tier is one resolution class of one kind (LiDAR or not); it is the unit the mosaic stacks,
    the availability map colours and refinement re-searches. Each source gets its "tier" index.
    """
    classes = resolution_classes(max(s["pixel_size_m"]) for s in sources)
    kind = lambda s:(bool(s["lidar"]),float(classes[class_index(max(s["pixel_size_m"]),classes)]))
    keys = sorted({kind(s) for s in sources},key=lambda k:(k[0],-k[1]))
    tiers = []
    for index,key in enumerate(keys):
        members = [s for s in sources if kind(s)==key]
        tiers.append({"index":index,"lidar":key[0],"native_m":key[1],"label":", ".join(sorted({m["label"] for m in members})),"key":list(key)})
        for m in members:
            m["tier"] = index
    return tiers


def discover_lidar(bounds, session=None):
    session = session or default_session()
    found = []
    for layer,product in LIDAR_DEM_LAYERS.items():
        params = {"f":"json","geometry":",".join(map(str,bounds)),"geometryType":"esriGeometryEnvelope","inSR":4326,"spatialRel":"esriSpatialRelIntersects","outFields":"OBJECTID,filename,s3Url,spacing,year","returnGeometry":"true","outSR":4326,"orderByFields":"OBJECTID","resultRecordCount":200}
        offset = 0
        while True:
            response = session.get(f"{LIDAR}/{layer}/query",params=params|{"resultOffset":offset},timeout=30)
            response.raise_for_status()
            data = response.json()
            if "error" in data:
                raise ValueError(f"LidarBC discovery failed: {data['error'].get('message')}")
            batch = [x["attributes"]|{"layer":layer,"product":product}|footprint(x.get("geometry")) for x in data.get("features",[])]
            found.extend(batch)
            if not data.get("exceededTransferLimit"):
                break
            if not batch or offset>=10000:
                raise ValueError("LidarBC extent too large; narrow the search boundary")
            offset += len(batch)
    return list({x["s3Url"]:x for x in found if x.get("s3Url")}.values())


def remember_tiles(settings, tiles):
    """Keep discovered tile listings (with footprints) so the offline availability map can show them."""
    path = Path(settings.work_dir)/"layers"/"lidar-index.json"
    known = json.loads(path.read_text()) if path.exists() else {}
    known.update({t["s3Url"]:t for t in tiles if t.get("s3Url")})
    atomic_json(path,known)


def known_tiles(settings):
    """Listed LiDAR tiles intersecting the search bounds (from earlier discoveries; no network)."""
    path = Path(settings.work_dir)/"layers"/"lidar-index.json"
    if not path.exists():
        return []
    wgs = search_bounds(settings)[2]
    return [t for t in json.loads(path.read_text()).values() if t.get("footprint") and intersects(t,wgs)]


def footprint(geometry):
    """Esri polygon rings (WGS84) as a GeoJSON footprint; empty when the service omitted geometry."""
    rings = (geometry or {}).get("rings")
    return {"footprint":{"type":"Polygon","coordinates":rings}} if rings else {}


def tile_pixel_m(tile):
    """LidarBC spacing attribute, e.g. "1 metre"; LiDAR DEMs default to 1 m."""
    try:
        return float(str(tile.get("spacing") or "1").split()[0])
    except ValueError:
        return 1.


def tile_path(settings, tile):
    return Path(settings.work_dir)/"downloads"/(cache_key(tile["s3Url"])+".tif")


def tile_bytes(settings, tiles, session):
    """Bytes still to download per tile (0 when cached); HEAD sizes, estimated when unknown."""
    sizes = {}
    for tile in tiles:
        if tile_path(settings,tile).exists():
            sizes[tile["s3Url"]] = 0; continue
        try:
            response = session.head(tile["s3Url"],timeout=30,allow_redirects=True)
            response.raise_for_status()
            sizes[tile["s3Url"]] = int(response.headers["Content-Length"])
        except (requests.RequestException,KeyError,ValueError,TypeError,AttributeError):
            sizes[tile["s3Url"]] = LIDAR_TILE_BYTES_ESTIMATE
    return sizes


def route_order(settings, tiles):
    """Tiles nearest the start-end line first, so a download cap keeps the route corridor."""
    a = np.array([settings.start_lon,settings.start_lat]); b = np.array([settings.end_lon,settings.end_lat])
    scale = np.array([math.cos(math.radians((a[1]+b[1])/2)),1.])
    def distance(tile):
        ring = np.asarray(tile.get("footprint",{}).get("coordinates",[[a.tolist()]])[0],float)
        p = (ring.mean(axis=0)-a)*scale; d = (b-a)*scale
        t = min(max(float(p@d)/max(float(d@d),1e-18),0.),1.)
        return float(np.linalg.norm(p-t*d))
    return sorted(tiles,key=distance)


def intersects(tile, wgs_bounds):
    ring = tile.get("footprint",{}).get("coordinates")
    if not ring:
        return True
    xs,ys = zip(*[point[:2] for point in ring[0]])
    w,s,e,n = wgs_bounds
    return not (min(xs)>=e or max(xs)<=w or min(ys)>=n or max(ys)<=s)


def acquire_lidar(settings, *, tiles=None, max_bytes=None, cancelled=lambda:False, progress=lambda x:None, session=None):
    """Bounded streaming downloads of LidarBC DEM tiles; stops cleanly when the cap is reached."""
    session = session or default_session()
    max_bytes = settings.max_download_gb*1e9 if max_bytes is None else max_bytes
    bounds = search_bounds(settings)[2]
    tiles = discover_lidar(bounds,session) if tiles is None else tiles
    tiles = route_order(settings,[tile for tile in tiles if intersects(tile,bounds)])
    root = Path(settings.work_dir)/"downloads"
    root.mkdir(parents=True,exist_ok=True)
    downloaded,total,exceeded = [],0,False
    for number,tile in enumerate(tiles,1):
        url = tile["s3Url"]
        parsed = urlparse(url)
        if parsed.scheme!="https" or parsed.hostname!="nrs.objectstore.gov.bc.ca" or not parsed.path.lower().endswith((".tif",".tiff")):
            raise ValueError("Unexpected LidarBC download location")
        target = tile_path(settings,tile)
        if target.exists():
            downloaded.append(str(target)); continue
        temp = target.with_suffix(".part")
        try:
            with session.get(url,stream=True,timeout=30) as response:
                response.raise_for_status()
                with temp.open("wb") as out:
                    for chunk in response.iter_content(1024*1024):
                        if cancelled():
                            raise InterruptedError("Download cancelled")
                        if total+len(chunk)>max_bytes:
                            exceeded = True
                            break
                        total += len(chunk)
                        out.write(chunk)
                        progress({"phase":f"downloading LiDAR ({number}/{len(tiles)}, {total/1e6:.0f} MB)","bytes":total,"tile":tile.get("filename")})
            if exceeded:
                break
            with rasterio.open(temp) as src:
                if not src.crs:
                    raise ValueError("Downloaded raster has no CRS")
            os.replace(temp,target)
            atomic_json(target.with_suffix(".json"),{k:v for k,v in tile.items() if k!="footprint"})
            downloaded.append(str(target))
        finally:
            temp.unlink(missing_ok=True)
    return {"files":downloaded,"downloaded_bytes":total,"tiles":len(tiles),"budget_exceeded":exceeded}


def acquire_mrdem(settings, session=None):
    """Clip the national 30 m DEM to the search bounds (windowed COG read) and cache it as GeoTIFF."""
    session = session or default_session()
    if getattr(session,"offline",False):
        raise requests.ConnectionError("offline (TRAIL_PLANNER_OFFLINE is set)")
    wgs = search_bounds(settings)[2]
    target = Path(settings.work_dir)/"downloads"/"mrdem"/(cache_key([MRDEM,[round(v,6) for v in wgs]])+".tif")
    if target.exists():
        return str(target)
    target.parent.mkdir(parents=True,exist_ok=True)
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"), rasterio.open("/vsicurl/"+MRDEM) as src:
        left,bottom,right,top = transform_bounds(4326,src.crs,*wgs,densify_pts=21)
        pad = 2*MRDEM_PIXEL_M
        window = rasterio.windows.from_bounds(left-pad,bottom-pad,right+pad,top+pad,src.transform).round_offsets().round_lengths()
        data = src.read(1,window=window)
        profile = src.profile|{"driver":"GTiff","width":data.shape[1],"height":data.shape[0],"transform":src.window_transform(window),"compress":"deflate","tiled":False}
        profile.pop("blockxsize",None); profile.pop("blockysize",None)
    temp = target.with_suffix(".part")
    try:
        with rasterio.open(temp,"w",**profile) as out:
            out.write(data,1)
        os.replace(temp,target)
    finally:
        temp.unlink(missing_ok=True)
    atomic_json(target.with_suffix(".json"),{"product":MRDEM_PRODUCT,"source":MRDEM,"bounds":list(wgs)})
    return str(target)


def _coverage_grid(settings, max_cells=2000):
    """A coarse metric grid over the search bounds, for coverage tests and the availability map."""
    crs,bounds,_ = search_bounds(settings)
    cell = max(MASK_CELL_M,max(bounds[2]-bounds[0],bounds[3]-bounds[1])/max_cells)
    width,height = math.ceil((bounds[2]-bounds[0])/cell),math.ceil((bounds[3]-bounds[1])/cell)
    return crs,from_origin(bounds[0],bounds[3],cell,cell),(height,width)


def source_mask(settings, source):
    """Valid-data mask of one local raster, measured from its pixels (not its bounds) at ~MASK_CELL_M.

    Returns (mask, transform, crs); cached per file path and modification time.
    """
    root = Path(settings.work_dir)/"rasters"
    cache = root/f"coverage-{cache_key([source['path'],source['mtime_ns'],MASK_CELL_M])}.npz"
    if cache.exists():
        with np.load(cache) as saved:
            return saved["mask"],Affine(*saved["transform"]),str(saved["crs"])
    with rasterio.open(source["path"]) as src:
        factor = max(1,int(MASK_CELL_M//max(source["pixel_size_m"])))
        height,width = max(1,math.ceil(src.height/factor)),max(1,math.ceil(src.width/factor))
        data = src.read(1,out_shape=(height,width),resampling=Resampling.nearest,masked=True)
        mask = ~np.ma.getmaskarray(data) & np.isfinite(np.ma.filled(data.astype(np.float64),np.nan))
        transform = src.transform*Affine.scale(src.width/width,src.height/height)
        crs = str(src.crs)
    root.mkdir(parents=True,exist_ok=True)
    fd,tmp = tempfile.mkstemp(dir=root,suffix=".npz")
    os.close(fd)
    try:
        np.savez(tmp,mask=mask,transform=np.array(list(transform)[:6]),crs=np.array(crs))
        os.replace(tmp,cache)
    finally:
        Path(tmp).unlink(missing_ok=True)
    return mask,transform,crs


def _mask_on_grid(mask, grid):
    crs,transform,shape = grid
    m,m_transform,m_crs = mask
    out = np.zeros(shape,np.uint8)
    reproject(m.astype(np.uint8),out,src_transform=m_transform,src_crs=m_crs,dst_transform=transform,dst_crs=crs,resampling=Resampling.nearest)
    return out.astype(bool)


def _covered(members, grid):
    """Cells covered by any member: a measured "mask", a "footprint" polygon, or None (everywhere)."""
    crs,transform,shape = grid
    covered = np.zeros(shape,bool)
    shapes = []
    for member in members:
        if member.get("mask") is not None:
            covered |= _mask_on_grid(member["mask"],grid)
        elif member.get("footprint") is None:
            return np.ones(shape,bool)
        else:
            shapes.append(transform_geom("EPSG:4326",crs,member["footprint"]))
    if shapes:
        # Cell centres only: coverage is never overstated at footprint edges, and adjacent tiles leave no seam.
        covered |= rasterize(shapes,out_shape=shape,transform=transform,dtype="uint8").astype(bool)
    return covered


def _box_share(covered, grid, settings, buffer):
    """Covered fraction of the endpoint box grown by buffer (clipped to the grid); None when nothing of it is on the grid."""
    crs,transform,shape = grid
    _,bounds,_ = search_bounds(settings,buffer)
    c0,r0 = ~transform*(bounds[0],bounds[3]); c1,r1 = ~transform*(bounds[2],bounds[1])
    c0,r0 = max(int(math.floor(c0+1e-6)),0),max(int(math.floor(r0+1e-6)),0)
    c1,r1 = min(int(math.ceil(c1-1e-6)),shape[1]),min(int(math.ceil(r1-1e-6)),shape[0])
    return float(covered[r0:r1,c0:c1].mean()) if c1>c0 and r1>r0 else None


def _fits(covered, grid, settings, buffer, min_share=1.0):
    """True when the endpoint box grown by buffer lies on the grid and at least min_share of it is covered."""
    share = _box_share(covered,grid,settings,buffer)
    return share is not None and share >= min_share-1e-9


def _endpoint_cells(grid, settings):
    """(row, col) of the start and end on the coverage grid; None for an endpoint off the grid."""
    crs,transform,shape = grid
    xs,ys = Transformer.from_crs(4326,crs,always_xy=True).transform([settings.start_lon,settings.end_lon],[settings.start_lat,settings.end_lat])
    cells = []
    for x,y in zip(xs,ys):
        c,r = ~transform*(x,y)
        r,c = int(math.floor(r)),int(math.floor(c))
        cells.append((r,c) if 0<=r<shape[0] and 0<=c<shape[1] else None)
    return cells


def local_candidates(settings, local=None):
    local = discover_local(settings)[0] if local is None else local
    return [{"pixel":max(s["pixel_size_m"]),"mask":source_mask(settings,s),"label":s["label"],"lidar":s["lidar"],"source":s} for s in local]


def resolve_auto(settings, tiles=(), sizes=None, mrdem=True):
    """Concrete resolution_m/buffer_m for "auto" values, and a description of the choice.

    Candidates are local rasters (with their measured valid-data masks), discovered LiDAR tiles
    (footprints) and (optionally) the national 30 m DEM, grouped into resolution classes. The
    finest class whose data cover both endpoint cells and at least auto_coverage_min_pct of the
    endpoint box grown by auto_buffer_min_m wins; its widest such margin (100 m steps, up to
    auto_buffer_cap: auto_buffer_factor × the endpoint distance within auto_buffer_min_m..max_m,
    recorded as "buffer_cap_m") is recorded as "class_buffer_m". When resolution_m is also auto the buffer is
    the widest margin that all cached data together with the chosen class (every class, and the
    national DEM when allowed) cover to auto_coverage_min_pct, so a wide area is screened at the
    finest spacing; if that wider area's downloads exceed max_download_gb the class's own margin is
    used. With a fixed area (drawn polygon, bounds or a numeric buffer_m) the finest class
    covering at least auto_coverage_min_pct of it (inside the polygon) wins; the mosaic fills
    the rest from coarser data. A class whose uncached downloads exceed max_download_gb is skipped. Finer classes
    that remain are listed in "refine": the search re-solves the route at their spacing there.
    """
    sizes = sizes or {}
    auto_res, auto_buf = settings.resolution_m==AUTO, settings.buffer_m==AUTO and not settings.bounds
    if not auto_res and not auto_buf:
        return replace(settings,buffer_m=auto_buffer_cap(settings) if settings.buffer_m==AUTO else settings.buffer_m), \
            {"dataset":"manual","resolution_m":settings.resolution_m,"buffer_m":settings.buffer_m}
    candidates = local_candidates(settings)
    candidates += [{"pixel":tile_pixel_m(t),"footprint":t["footprint"],"label":t.get("product","LiDAR"),"tile":t,"lidar":True}
                   for t in tiles if t.get("footprint") and not tile_path(settings,t).exists()]
    if mrdem:
        candidates.append({"pixel":MRDEM_PIXEL_M,"footprint":None,"label":MRDEM_PRODUCT,"lidar":False})
    classes = resolution_classes(c["pixel"] for c in candidates)
    for c in candidates:
        c["class"] = class_index(c["pixel"],classes)
    grid = _coverage_grid(settings)
    # A fixed area (drawn polygon, bounds or a numeric buffer): the cells whose coverage counts.
    area = None if auto_buf else (polygon_mask(settings.search_polygon,{"crs":str(grid[0]),"transform":list(grid[1])[:6]},grid[2])
                                  if settings.search_polygon else np.ones(grid[2],bool))
    cap = auto_buffer_cap(settings)
    steps = np.arange(cap,settings.auto_buffer_min_m-1e-9,-100.)
    if not len(steps) or steps[-1] > settings.auto_buffer_min_m:
        steps = np.r_[steps,settings.auto_buffer_min_m]
    min_share = settings.auto_coverage_min_pct/100
    reasons = []
    for index,pixel in enumerate(classes):
        # Cached data at or finer than this class, plus uncached tiles of this class only: a coarser
        # class must not depend on (or pay for) finer downloads.
        members = [c for c in candidates if c["class"] <= index and ("tile" not in c or c["class"]==index)]
        covered = _covered(members,grid)
        if auto_buf:
            if not all(e is not None and covered[e] for e in _endpoint_cells(grid,settings)):
                reasons.append(f"{pixel:g} m data does not cover both endpoints")
                continue
            buffer = next((float(b) for b in steps if _fits(covered,grid,settings,b,min_share)),None)
        else:
            buffer = cap if settings.buffer_m==AUTO else settings.buffer_m
            share = float(covered[area].mean()) if area.any() else 0.
            if share*100 < settings.auto_coverage_min_pct-1e-9:
                reasons.append(f"{pixel:g} m data covers {share*100:.0f}% of the search area (auto_coverage_min_pct = {settings.auto_coverage_min_pct:g})")
                continue
        if buffer is None:
            share = _box_share(covered,grid,settings,settings.auto_buffer_min_m) or 0.
            reasons.append(f"{pixel:g} m data covers {share*100:.0f}% of the endpoints with a {settings.auto_buffer_min_m:g} m buffer "
                           f"(auto_coverage_min_pct = {settings.auto_coverage_min_pct:g})")
            continue
        class_buffer = buffer
        def download(b):
            _,_,wgs = search_bounds(settings,b)
            return sum(sizes.get(c["tile"]["s3Url"],0) for c in members if "tile" in c and intersects(c["tile"],wgs))
        if auto_buf and auto_res:
            # The class fixes the spacing; coarser cached data (filled in by the mosaic) widen the area.
            union = _covered([c for c in candidates if "tile" not in c or c["class"]==index],grid)
            buffer = max(buffer,next((float(b) for b in steps if _fits(union,grid,settings,b,min_share)),buffer))
        need = download(buffer)
        if need > settings.max_download_gb*1e9 and buffer > class_buffer:
            buffer = class_buffer; need = download(buffer)
        if need > settings.max_download_gb*1e9:
            reasons.append(f"{pixel:g} m data needs {need/1e9:.1f} GB, above max_download_gb={settings.max_download_gb:g}")
            continue
        resolution = max(.5,round(pixel*2)/2) if auto_res else settings.resolution_m
        labels = sorted({m["label"] for m in members if m["class"]==index})
        chosen = replace(settings,resolution_m=resolution,buffer_m=buffer)
        refine = [{"native_m":float(c),"label":", ".join(sorted({m["label"] for m in candidates if m["class"]==i}))}
                  for i,c in enumerate(classes[:index]) if auto_res and c <= resolution/2]
        extra = {"class_buffer_m":class_buffer,"buffer_cap_m":cap} if auto_buf else {}
        return chosen,{"dataset":", ".join(labels),"native_m":pixel,"resolution_m":resolution,"buffer_m":chosen.buffer_m,**extra,
                       "download_bytes":need,"reason":"; ".join(reasons) or "finest available data","refine":refine}
    raise MissingData("No elevation data covers the endpoints: "+"; ".join(reasons))


def uncovered(settings):
    """True when local rasters (including cached downloads) leave part of the search bounds without valid data."""
    grid = _coverage_grid(settings)
    return not _fits(_covered(local_candidates(settings),grid),grid,settings,None)


def acquire_data(settings, *, cancelled=lambda:False, progress=lambda x:None, session=None):
    """Everything a search needs, fetched automatically: LiDAR tiles, fallback DEM and BC layers.

    Returns (settings with concrete resolution_m/buffer_m, layers, info). Network failures become
    warnings; the search then uses whatever is cached locally.
    """
    session = session or default_session()
    warnings_ = []
    progress({"phase":"discovering LiDAR"})
    try:
        tiles = discover_lidar(search_bounds(settings)[2],session)
        remember_tiles(settings,tiles)
    except (requests.RequestException,ValueError) as exc:
        tiles = []
        warnings_.append(f"LidarBC discovery failed ({exc}); using cached and local elevation only.")
    sizes = tile_bytes(settings,tiles,session) if tiles else {}
    resolved,auto = resolve_auto(settings,tiles,sizes,mrdem=not getattr(session,"offline",False))
    info = {"auto":auto,"lidar_tiles":len(tiles),"warnings":warnings_}
    if tiles:
        try:
            info["lidar"] = acquire_lidar(resolved,tiles=tiles,cancelled=cancelled,progress=progress,session=session)
            if info["lidar"]["budget_exceeded"]:
                warnings_.append(f"LiDAR downloads stopped at max_download_gb={settings.max_download_gb:g}; tiles nearest the route were fetched first and coarser elevation fills the rest.")
        except requests.RequestException as exc:
            warnings_.append(f"LiDAR download failed ({exc}); using cached and local elevation.")
    if cancelled():
        raise InterruptedError("Cancelled")
    if uncovered(resolved):
        progress({"phase":"downloading national 30 m DEM"})
        try:
            info["mrdem"] = acquire_mrdem(resolved,session)
        except (requests.RequestException,rasterio.errors.RasterioError,OSError) as exc:
            warnings_.append(f"National 30 m DEM download failed ({exc}); uncovered cells stay unknown (impassable).")
    progress({"phase":"downloading layers"})
    layers = load_layers(resolved,session,cancelled)
    if resolved.walk_mapped_trails and not cancelled():
        from . import osm
        progress({"phase":"loading OpenStreetMap trails"})
        layers["osm_trails"] = osm.load(resolved, session, cancelled=cancelled, progress=progress)
    return resolved,layers,info


def load_layers(settings, session=None, cancelled=lambda:False, fetch=True, *, road_bounds=None,
                refresh=False, budget=None, names=None):
    """BC water and context layers for the search bounds: cached, otherwise fetched (fetch=False: cache only).
    names: only these layers (default: all)."""
    session = session or default_session()
    bounds = road_bounds or search_bounds(settings)[2]
    result = {}
    for name, typename in LAYERS.items():
        if (road_bounds and name != "roads") or (names is not None and name not in names):
            continue
        path = Path(settings.work_dir)/"layers"/(cache_key([typename,bounds])+".json")
        cached = None
        if path.exists():
            try:
                cached = json.loads(path.read_text())
                if not isinstance(cached,dict) or not isinstance(cached.get("features"),list):
                    cached = None
            except (ValueError,OSError):
                cached = None
        if cached and not (name == "roads" and (refresh or settings.road_refresh) and fetch):
            result[name] = cached
            continue
        if not fetch:
            result[name] = {"status":"unavailable","reason":"Not cached yet; layers are fetched when a search starts","features":[]}
            continue
        features,offset = [],0
        pages = set()
        try:
            while True:
                if cancelled():
                    raise InterruptedError("Cancelled")
                params = {"service":"WFS","version":"2.0.0","request":"GetFeature","typeNames":typename,"outputFormat":"application/json","srsName":"EPSG:4326","bbox":",".join(map(str,bounds))+",EPSG:4326","count":1000,"startIndex":offset,"sortBy":"OBJECTID"}  # paging needs a stable order
                response = session.get(WFS,params=params,timeout=30)
                response.raise_for_status()
                if budget is not None:
                    budget[0] -= len(getattr(response,"content",b""))
                    if budget[0]<0:
                        raise ValueError("Road download budget reached")
                data = response.json()
                if data.get("type")!="FeatureCollection":
                    raise ValueError("Invalid feature response")
                batch = data["features"]
                if name=="roads" and batch and batch[0].get("properties",{}).get("OBJECTID") is not None:
                    first = batch[0]["properties"]["OBJECTID"]
                    if first in pages:
                        raise ValueError("Repeated road page")
                    pages.add(first)
                features.extend(batch)
                offset += len(batch)
                matched = data.get("numberMatched",data.get("totalFeatures"))
                if matched not in (None,"unknown") and offset>=int(matched):
                    break
                if not batch and matched not in (None,"unknown") and offset<int(matched):
                    raise ValueError("Truncated geographic layer")
                if not batch or (matched in (None,"unknown") and len(batch)<1000):
                    break
                if offset>=50000:
                    raise ValueError("Feature limit exceeded; narrow extent")
            result[name] = {"status":"available","source":WFS,"layer":typename,"retrieved_at":time.time(),"type":"FeatureCollection","features":features}
            atomic_json(path,result[name])
        except (requests.RequestException,ValueError,KeyError) as exc:
            result[name] = (dict(cached, status="stale",reason=str(exc)) if cached else
                            {"status":"unavailable","reason":str(exc),"features":[]})
    return result


def resolve_local(settings):
    """Settings with "auto" values resolved from local and cached data only (no network)."""
    return resolve_auto(settings,mrdem=False)[0] if AUTO in (settings.resolution_m,settings.buffer_m) else settings


def grid_estimate(settings, bounds=None, resolution=None):
    """Prepared-grid size and the memory preflight prepare_dem applies (raster, slopes, masks, warp buffer)."""
    bounds = search_bounds(settings)[1] if bounds is None else bounds
    resolution = settings.resolution_m if resolution is None else resolution
    width,height = math.ceil((bounds[2]-bounds[0])/resolution),math.ceil((bounds[3]-bounds[1])/resolution)
    budget_mb = settings.memory_limit_mb or psutil.virtual_memory().available*.6/1024**2
    need_mb = width*height*32/1024**2
    return {"width":width,"height":height,"cells":width*height,"memory_mb":need_mb,"budget_mb":budget_mb*.6,"fits":need_mb <= budget_mb*.6}


def _nan_mean3(values):
    """3x3 mean that ignores NaN (NaN where the whole window is unknown)."""
    known = np.isfinite(values)
    total = uniform_filter(np.where(known,values,0.),3,mode="nearest")
    count = uniform_filter(known.astype(float),3,mode="nearest")
    with np.errstate(invalid="ignore",divide="ignore"):
        return np.where(count>1e-9,total/count,np.nan)


def correct_edges(base, fine_valid, fine, resolution, correction_m):
    """Shift base (coarser data) toward fine data near the fine data's edge; fine data are untouched.

    The residual fine - base on the overlap is smoothed 3 x 3. Each base cell outside the fine
    data takes its nearest overlap cell's residual, tapered linearly from full at one cell out to
    zero at correction_m. Returns the corrected copy of base and the applied correction.
    """
    base = np.array(base,np.float32)
    correction = np.zeros(base.shape,np.float32)
    overlap = fine_valid & np.isfinite(base)
    target = np.isfinite(base) & ~fine_valid
    if correction_m <= 0 or not overlap.any() or not target.any():
        return base,correction
    pad = int(math.ceil(correction_m/resolution))+2
    rows,cols = np.flatnonzero(fine_valid.any(axis=1)),np.flatnonzero(fine_valid.any(axis=0))
    r0,r1 = max(rows[0]-pad,0),min(rows[-1]+pad+1,base.shape[0])
    c0,c1 = max(cols[0]-pad,0),min(cols[-1]+pad+1,base.shape[1])
    window = (slice(r0,r1),slice(c0,c1))
    residual = _nan_mean3(np.where(overlap[window],fine[window].astype(np.float64)-base[window],np.nan))
    residual = np.where(overlap[window],residual,np.nan)
    distance,(ir,ic) = distance_transform_edt(~overlap[window],return_indices=True)
    taper = np.clip(1-(distance*resolution-resolution)/correction_m,0,1)
    shift = np.nan_to_num(residual[ir,ic])*taper
    local = target[window]
    sub = base[window]
    sub[local] += shift[local].astype(np.float32)
    correction[window][local] = shift[local]
    return base,correction


def _read_layer(sources, crs, transform, width, height, resolution, cancelled):
    """Hard mosaic of one tier on the target grid; finer sources overwrite coarser (valid pixels only)."""
    layer = np.full((height,width),np.nan,np.float32)
    for source in sorted(sources,key=lambda s:-max(s["pixel_size_m"])):
        if cancelled():
            raise InterruptedError("Cancelled")
        # Average when shrinking (a cell spans several source pixels), interpolate otherwise.
        resampling = Resampling.average if max(source["pixel_size_m"]) < resolution/2 else Resampling.bilinear
        with rasterio.open(source["path"]) as src:
            with WarpedVRT(src,crs=crs,transform=transform,width=width,height=height,resampling=resampling,nodata=np.nan,dtype="float32",warp_mem_limit=64) as vrt:
                tile = vrt.read(1,masked=True).filled(np.nan)
                valid = np.isfinite(tile)
                if resampling==Resampling.average:
                    # A cell on the data's edge averages only its covered part, which biases it toward
                    # that part: leave the edge ring to the data beneath.
                    valid &= binary_erosion(valid,np.ones((3,3),bool),border_value=1)
                layer[valid] = tile[valid]
    return layer


def mosaic(sources, tiers, crs, transform, width, height, resolution, correction_m, cancelled=lambda:False, method=None):
    """Stack tiers in priority order. Returns (elevation, source tier index per cell, -1 = none).

    Inside each tier its own data are used unchanged; with method "corrected", data beneath it are
    shifted to meet it at its edge (correct_edges), so no false step remains where datasets join.
    """
    method = method or MOSAIC_METHOD
    dem = np.full((height,width),np.nan,np.float32)
    source = np.full((height,width),-1,np.int16)
    for tier in tiers:
        members = [s for s in sources if s["tier"]==tier["index"]]
        if not members:
            continue
        layer = _read_layer(members,crs,transform,width,height,resolution,cancelled)
        valid = np.isfinite(layer)
        if not valid.any():
            continue
        if method=="corrected":
            dem,_ = correct_edges(dem,valid,layer,resolution,correction_m)
        elif method=="feather":
            have = valid & np.isfinite(dem)
            if have.any():
                inside = distance_transform_edt(valid)*resolution
                w = np.clip(inside/FEATHER_M,0,1)
                layer = np.where(have,w*layer+(1-w)*dem,layer).astype(np.float32)
        elif method!="hard":
            raise ValueError(f"Unknown mosaic method {method}")
        dem[valid] = layer[valid]
        source[valid] = tier["index"]
    return dem,source


def _save_npy(root, name, array):
    fd,tmp = tempfile.mkstemp(dir=root,suffix=".npy")
    os.close(fd)
    try:
        np.save(tmp,array)
        os.replace(tmp,root/name)
    finally:
        Path(tmp).unlink(missing_ok=True)


def prepare_dem(settings, cancelled=lambda:False, window=None, tiers=None):
    """Elevation on the search grid (or a window of it), with the dataset each cell came from.

    window = {"bounds": (left, bottom, right, top) in the search CRS, "resolution_m": ...,
    "grid_scale_factor": ...} builds a piece grid in the same frame. tiers (list of tier "key"s)
    restricts the mosaic to those datasets; other cells are unknown. Returns (dem, metadata,
    endpoints, source); endpoints are [] for a window.
    """
    settings = resolve_local(settings)
    crs,bounds,wgs = search_bounds(settings)
    if window:
        bounds = tuple(window["bounds"])
        wgs = transform_bounds(crs,4326,*bounds,densify_pts=21)
        resolution = window["resolution_m"]
    else:
        resolution = settings.resolution_m
    estimate = grid_estimate(settings,bounds,resolution)
    width,height = estimate["width"],estimate["height"]
    if not estimate["fits"]:
        raise MemoryError("DEM preparation exceeds memory budget; increase resolution or reduce extent")
    transform = from_origin(bounds[0],bounds[3],resolution,resolution)
    sources,skipped = discover_local(settings)
    if not sources:
        raise MissingData("No local elevation coverage. Discover and acquire LidarBC tiles or supply local DEMs.")
    all_tiers = source_tiers(sources)
    if tiers is not None:
        keep = {tuple(k) for k in tiers}
        sources = [s for s in sources if tuple(all_tiers[s["tier"]]["key"]) in keep]
    key = cache_key([[{k:v for k,v in s.items() if k!="tier"} for s in sources],list(bounds),str(crs),resolution,MOSAIC_METHOD,
                     settings.seam_correction_m,tiers,MOSAIC_VERSION])
    root = Path(settings.work_dir)/"rasters"
    root.mkdir(parents=True,exist_ok=True)
    cache, cache_source = root/(key+".npy"), root/(key+"-source.npy")
    hit = cache.exists() and cache_source.exists()
    if hit:
        dem, source = np.load(cache,mmap_mode="r"), np.load(cache_source,mmap_mode="r")
    else:
        dem,source = mosaic(sources,all_tiers,crs,transform,width,height,resolution,settings.seam_correction_m,cancelled)
        _save_npy(root,key+"-source.npy",source)
        _save_npy(root,key+".npy",dem)
    endpoints,snaps = [],[]
    if not window:
        convert = Transformer.from_crs(4326,crs,always_xy=True)
        for lat,lon in ((settings.start_lat,settings.start_lon),(settings.end_lat,settings.end_lon)):
            x,y = convert.transform(lon,lat)
            row,col = rowcol(transform,x,y)
            row,col = int(row),int(col)
            if not (0<=row<height and 0<=col<width):
                raise MissingData("Endpoint lies outside the prepared elevation extent")
            px,py = xy(transform,row,col)
            endpoints.append((row,col)); snaps.append(math.hypot(px-x,py-y))
    if window and window.get("grid_scale_factor"):
        scale = float(window["grid_scale_factor"])
    else:
        # Local metres are ground distances: grid distance divided by the projection scale factor.
        centre = transform_bounds(crs,4326,*bounds)
        scale = float(Proj(crs).get_factors((centre[0]+centre[2])/2,(centre[1]+centre[3])/2).meridional_scale)
    used = sorted({int(v) for v in np.unique(source) if v >= 0})
    metadata = {"crs":str(crs),"grid_scale_factor":scale,"skipped_sources":skipped,"transform":list(transform)[:6],"bounds":list(rasterio.transform.array_bounds(height,width,transform)),
                "wgs84_bounds":list(wgs),"resolution_m":resolution,"shape":[height,width],"sources":sources,"tiers":all_tiers,"tiers_present":used,
                "cache_key":key,"cache_hit":hit,"valid_fraction":float(np.isfinite(dem).mean()),"endpoint_snap_m":snaps}
    return dem,metadata,endpoints,source


def from_wgs84(coordinates,metadata):
    """Inverse of to_wgs84: WGS84 lon/lat to local ground metres."""
    transform = rasterio.Affine(*metadata["transform"])
    origin = transform*(.5,.5)
    k = metadata.get("grid_scale_factor",1.)
    lon,lat = np.asarray(coordinates,float)[:,:2].T
    transformer = Transformer.from_crs(4326,metadata["crs"],always_xy=True)
    if len(lon)==1:
        x,y = transformer.transform(float(lon[0]),float(lat[0]))
    else:
        x,y = transformer.transform(lon,lat)
    return np.column_stack([(np.asarray(x)-origin[0])/k,(origin[1]-np.asarray(y))/k])


def polygon_mask(polygon, metadata, shape):
    """Cells whose centre lies inside a WGS84 polygon ring (the drawn search area)."""
    ring = [list(p) for p in polygon]
    if ring[0] != ring[-1]:
        ring.append(ring[0])
    geometry = transform_geom("EPSG:4326",metadata["crs"],{"type":"Polygon","coordinates":[ring]})
    return rasterize([geometry],out_shape=tuple(shape),transform=rasterio.Affine(*metadata["transform"]),dtype="uint8").astype(bool)


def terrain_with_layers(dem,metadata,layers,source=None,polygon=None,walking=None):
    """Terrain with mapped water as barriers; outside a drawn polygon is blocked too.

    source (tier index per cell, from prepare_dem) keeps slopes within one dataset and marks
    which cells have LiDAR.
    """
    transform = rasterio.Affine(*metadata["transform"])
    masks = {}
    for name in ("lakes","rivers","streams"):
        shapes = [transform_geom("EPSG:4326",metadata["crs"],f["geometry"]) for f in layers.get(name,{}).get("features",[]) if f.get("geometry")]
        masks[name] = rasterize(shapes,out_shape=dem.shape,transform=transform,all_touched=True,dtype="uint8").astype(bool) if shapes else np.zeros(dem.shape,bool)
    blocked = masks["lakes"]|masks["rivers"]
    if polygon:
        blocked |= ~polygon_mask(polygon,metadata,dem.shape)
    lidar = None
    if source is not None and metadata.get("tiers"):
        flags = np.array([t["lidar"] for t in metadata["tiers"]]+[False])
        lidar = flags[np.asarray(source)]  # index -1 (no data) reads the trailing False
    k = metadata.get("grid_scale_factor",1.)
    terrain = Terrain(dem,abs(transform.a)/k,abs(transform.e)/k,blocked,masks["streams"],
                   source=None if source is None or not SAME_DATASET_SLOPES else np.asarray(source),lidar=lidar,
                   datasets=None if source is None else np.asarray(source))
    if walking and (walking.prefer_road_walking or walking.road_walk_blocked_ids):
        from .road_walking import build
        features = layers.get("roads", {}).get("features", [])
        terrain.walk = build(features, metadata, terrain, replace(walking, walk_mapped_trails=False))
    return terrain


def to_wgs84(points,metadata):
    transform = rasterio.Affine(*metadata["transform"])
    origin = transform*(.5,.5)
    k = metadata.get("grid_scale_factor",1.)
    points = np.asarray(points,float).reshape(-1,2)
    x = origin[0]+points[:,0]*k
    y = origin[1]-points[:,1]*k
    convert = Transformer.from_crs(metadata["crs"],4326,always_xy=True)
    if len(points)==1:  # pyproj treats one-element arrays as deprecated scalars
        return [list(convert.transform(float(x[0]),float(y[0])))]
    lon,lat = convert.transform(x,y)
    return np.column_stack([lon,lat]).tolist()


def _png(rgba, transform, crs):
    """Reproject an RGBA image to Web Mercator and encode it as PNG with its WGS84 bounds."""
    from rasterio.io import MemoryFile
    from rasterio.warp import calculate_default_transform, reproject
    height, width = rgba.shape[1:]
    left, top = transform*(0, 0)
    right, bottom = transform*(width, height)
    dst_transform, dst_width, dst_height = calculate_default_transform(crs, "EPSG:3857", width, height, left, bottom, right, top)
    out = np.zeros((4, dst_height, dst_width), np.uint8)
    reproject(rgba, out, src_transform=transform, src_crs=crs, dst_transform=dst_transform, dst_crs="EPSG:3857", resampling=Resampling.nearest)
    with MemoryFile() as memory, warnings.catch_warnings():
        # The PNG is positioned by the returned bounds, not by embedded georeferencing.
        warnings.simplefilter("ignore", rasterio.errors.NotGeoreferencedWarning)
        with memory.open(driver="PNG", width=dst_width, height=dst_height, count=4, dtype="uint8") as dst:
            dst.write(out)
        data = memory.read()
    west, south, east, north = transform_bounds("EPSG:3857", 4326, *rasterio.transform.array_bounds(dst_height, dst_width, dst_transform))
    return {"png": data, "bounds": [west, south, east, north]}


# Availability-map colours per tier rank (finest first); gaps are red, unverified tiles hatched.
AVAILABILITY_COLOURS = [(25,108,82),(87,106,177),(47,138,158),(138,122,31),(168,69,122),(107,79,163)]
GAP_COLOUR = (190,40,40)


def availability(settings, max_cells=800):
    """Finest dataset with valid data in each part of the search area, measured from the pixels.

    Local rasters use their valid-data masks; listed but undownloaded LiDAR tiles (from earlier
    discoveries) show as "listed, not verified" until downloaded. Tiers follow the mosaic order,
    so the map shows what the search will use. Returns a PNG overlay (data URL) and per-tier areas.
    """
    import base64
    grid = _coverage_grid(settings,max_cells)
    crs,transform,shape = grid
    local,_ = discover_local(settings)
    tiers = source_tiers(local) if local else []
    best = np.full(shape,-1,np.int16)
    for tier in tiers:
        covered = _covered([{"mask":source_mask(settings,s)} for s in local if s["tier"]==tier["index"]],grid)
        best[covered] = tier["index"]
    listed = [t for t in known_tiles(settings) if not tile_path(settings,t).exists()]
    unverified = _covered([{"footprint":t["footprint"]} for t in listed],grid) if listed else np.zeros(shape,bool)
    # Unverified LiDAR matters only where no verified LiDAR is already known.
    lidar_known = np.isin(best,[t["index"] for t in tiers if t["lidar"]]) if tiers else np.zeros(shape,bool)
    unverified &= ~lidar_known
    cell_km2 = (abs(transform.a)*abs(transform.e))/1e6
    _,bounds,_ = search_bounds(settings)
    c0,r0 = ~transform*(bounds[0],bounds[3]); c1,r1 = ~transform*(bounds[2],bounds[1])
    inside = np.zeros(shape,bool)
    inside[max(int(round(r0)),0):int(round(r1)),max(int(round(c0)),0):int(round(c1))] = True
    if settings.search_polygon:
        ring = [list(p) for p in settings.search_polygon]+[list(settings.search_polygon[0])]
        inside &= rasterize([transform_geom("EPSG:4326",crs,{"type":"Polygon","coordinates":[ring]})],out_shape=shape,transform=transform,dtype="uint8").astype(bool)
    area = float(inside.sum())*cell_km2 or 1e-12
    ranked = sorted(tiers,key=lambda t:(-t["lidar"],t["native_m"]))
    rgba = np.zeros((4,)+shape,np.uint8)
    summary = []
    for rank,tier in enumerate(ranked):
        colour = AVAILABILITY_COLOURS[rank % len(AVAILABILITY_COLOURS)]
        cells = (best==tier["index"]) & inside
        for band,value in enumerate(colour):
            rgba[band][cells] = value
        rgba[3][cells] = 110
        summary.append({"tier":tier["index"],"label":tier["label"],"native_m":tier["native_m"],"lidar":tier["lidar"],
                        "colour":"#%02x%02x%02x" % colour,"km2":float(cells.sum())*cell_km2,"percent":100*float(cells.sum())*cell_km2/area})
    gaps = (best<0) & inside
    for band,value in enumerate(GAP_COLOUR):
        rgba[band][gaps] = value
    rgba[3][gaps] = 130
    rr,cc = np.indices(shape)
    hatch = unverified & inside & ((rr+cc) % 6 < 2)
    rgba[0][hatch], rgba[1][hatch], rgba[2][hatch], rgba[3][hatch] = 40, 40, 40, 170
    image = _png(rgba,transform,crs)
    return {"tiers":summary,"gaps_km2":float(gaps.sum())*cell_km2,"gaps_percent":100*float(gaps.sum())*cell_km2/area,
            "unverified_km2":float((unverified & inside).sum())*cell_km2,"unverified_tiles":len(listed),"area_km2":area,
            "cell_m":abs(transform.a),"overlay":{"url":"data:image/png;base64,"+base64.b64encode(image["png"]).decode(),"bounds":image["bounds"]},
            "note":"Coverage is measured from each raster's valid pixels; hatched areas are LiDAR tiles listed by LidarBC but not downloaded, so their gaps are unknown."}


def datasets_at(settings, lon, lat):
    """Every dataset with a value at a point, finest first (local pixels are sampled; listed tiles are unverified)."""
    local,_ = discover_local(settings)
    found = []
    for source in local:
        with rasterio.open(source["path"]) as src:
            x,y = Transformer.from_crs(4326,src.crs,always_xy=True).transform(lon,lat)
            row,col = src.index(x,y)
            if not (0<=row<src.height and 0<=col<src.width):
                continue
            value = src.read(1,window=((row,row+1),(col,col+1)),masked=True)
            known = not np.ma.getmaskarray(value)[0,0] and np.isfinite(float(np.ma.filled(value.astype(float),np.nan)[0,0]))
            found.append({"label":source["label"],"native_m":max(source["pixel_size_m"]),"lidar":source["lidar"],"path":source["path"],
                          "elevation_m":float(value[0,0]) if known else None,"status":"value" if known else "no data here"})
    for tile in known_tiles(settings):
        if tile_path(settings,tile).exists():
            continue
        ring = tile["footprint"]["coordinates"][0]
        if point_in_polygon(lon,lat,[p[:2] for p in ring]):
            found.append({"label":tile.get("product","LiDAR"),"native_m":tile_pixel_m(tile),"lidar":True,"path":tile.get("filename"),
                          "elevation_m":None,"status":"listed, not verified"})
    return sorted(found,key=lambda f:(f["status"]!="value",-f["lidar"],f["native_m"]))


def verify_coverage(settings, *, cancelled=lambda:False, progress=lambda x:None, session=None):
    """Download the listed LiDAR tiles of the search area (within max_download_gb) so their gaps are measured.

    A later search reuses the downloads. Returns a job result with the new availability summary.
    """
    session = session or default_session()
    progress({"phase":"discovering LiDAR"})
    warnings_ = []
    try:
        tiles = discover_lidar(search_bounds(settings)[2],session)
        remember_tiles(settings,tiles)
    except (requests.RequestException,ValueError) as exc:
        tiles = known_tiles(settings)
        warnings_.append(f"LidarBC discovery failed ({exc}); verifying previously listed tiles only.")
    info = {"tiles":len(tiles)}
    if tiles:
        try:
            info = acquire_lidar(settings,tiles=tiles,cancelled=cancelled,progress=progress,session=session)
        except requests.RequestException as exc:
            warnings_.append(f"LiDAR download failed ({exc}).")
    if info.get("budget_exceeded"):
        warnings_.append(f"Downloads stopped at max_download_gb={settings.max_download_gb:g}; tiles nearest the route were fetched first.")
    progress({"phase":"measuring coverage"})
    summary = {k:v for k,v in availability(settings).items() if k!="overlay"}
    status = "verified" if not summary["unverified_tiles"] else "partly_verified"
    return {"status":status,"lidar":info,"availability":summary,"warnings":warnings_,"settings":settings.to_dict()}


def terrain_images(settings, max_pixels=1000):
    """Hillshade and slope-over-limit overlays from the local DEM, at a preview resolution."""
    settings = resolve_local(settings)
    _, bounds, _ = search_bounds(settings)
    extent = max(bounds[2]-bounds[0], bounds[3]-bounds[1])
    preview = replace(settings, resolution_m=max(settings.resolution_m, extent/max_pixels))
    dem, metadata, _, _ = prepare_dem(preview)
    dem = np.asarray(dem, float)
    transform = rasterio.Affine(*metadata["transform"])
    k = metadata["grid_scale_factor"]
    gy, gx = np.gradient(dem, abs(transform.e)/k, abs(transform.a)/k)
    known = np.isfinite(dem) & np.isfinite(gx) & np.isfinite(gy)
    # Standard hillshade, sun from the north-west (compass 315 deg) at 45 deg. Rows increase
    # southward, so the northward gradient is -gy; azimuth converts to mathematical angle.
    azimuth, altitude = math.radians(360-315+90), math.radians(45)
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gy, -gx)
    shade = np.sin(altitude)*np.cos(slope) + np.cos(altitude)*np.sin(slope)*np.cos(azimuth-aspect)
    grey = np.nan_to_num(np.clip(shade, 0, 1)*255).astype(np.uint8)
    hillshade = np.stack([grey, grey, grey, np.where(known, 150, 0).astype(np.uint8)])
    grade = np.hypot(gx, gy)*100
    c = settings.constraints
    over = known & (grade > c.max_grade_pct)
    severe = known & (grade > c.max_side_slope_pct)
    steep = np.zeros((4,)+dem.shape, np.uint8)
    steep[0][over], steep[1][over], steep[2][over], steep[3][over] = 214, 120, 40, 120
    steep[0][severe], steep[1][severe], steep[2][severe], steep[3][severe] = 160, 30, 30, 170
    return {"resolution_m": preview.resolution_m, "max_grade_pct": c.max_grade_pct, "max_side_slope_pct": c.max_side_slope_pct,
            "hillshade": _png(hillshade, transform, metadata["crs"]), "slope": _png(steep, transform, metadata["crs"])}


def road_tiles(settings, initial, session, cancelled, allowance, margin, seen):
    """Retrieve just roads in 10 km projected tiles, retaining full source geometry."""
    crs,(w,s,e,n),_ = search_bounds(settings)
    failures = []
    def fetch(box,depth):
        if cancelled():
            raise InterruptedError
        if allowance[0]<=0:
            failures.append("download limit")
            return
        bbox = transform_bounds(crs,4326,*box,densify_pts=21)
        layer = load_layers(settings,session,cancelled,fetch=not getattr(session,"offline",False),road_bounds=bbox,budget=allowance)["roads"]
        if layer["status"]!="available":
            reason = layer.get("reason","unavailable")
            if depth<4 and "Feature limit" in reason:
                a,b,c,d = box
                for x in (a,(a+c)/2):
                    for y in (b,(b+d)/2):
                        fetch((x,y,x+(c-a)/2,y+(d-b)/2),depth+1)
                return
            failures.append(reason)
        initial.extend(layer["features"])
    for x in range(math.floor((w-margin)/10000),math.ceil((e+margin)/10000)):
        for y in range(math.floor((s-margin)/10000),math.ceil((n+margin)/10000)):
            if (x,y) not in seen:
                seen.add((x,y))
                fetch((x*10000,y*10000,(x+1)*10000,(y+1)*10000),0)
    return failures
