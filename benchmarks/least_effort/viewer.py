"""Run with .venv/bin/python benchmarks/least_effort/viewer.py from the checkout."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import rasterio
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from rasterio.io import MemoryFile
from rasterio.transform import from_bounds
from rasterio.warp import reproject, Resampling

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / ".trail-planner/least-effort/benchmarks/terrain-20261216"
ASSETS = ROOT / "src/aco_router/static"
CASES = {c["name"]: c for c in json.loads((HERE / "cases.json").read_text())["cases"]
         if c["status"] == "ready"}
VARIANTS = ("uniform8", "uniform16", "summary8", "summary16", "quadtree20", "quadtree16")
app = FastAPI(openapi_url=None)


def trial(name, variant):
    if name not in CASES or variant not in VARIANTS:
        raise HTTPException(404)
    for batch in ("retry", "finish", "matrix"):
        folder = DATA / batch / name / variant / name
        summary = folder / "summary.json"
        route = folder / "routes.geojson"
        if not summary.exists():
            continue
        if not all(p.resolve().is_relative_to(DATA.resolve()) for p in (summary, route)):
            raise HTTPException(404)
        try:
            record, = json.loads(summary.read_text())
            status = record["status"]
            if status == "done" and (not route.exists() or not route.stat().st_size):
                status = "no map"
            return dict(status=status, batch=batch, updated=summary.stat().st_mtime_ns // 1000000,
                        error=" · ".join(record.get("errors", []))), route
        except (OSError, ValueError, TypeError, KeyError):
            return dict(status="incomplete"), None
    return dict(status="pending"), None


@app.get("/")
def home():
    return FileResponse(HERE / "viewer.html")


@app.get("/assets/{file}")
def asset(file: str):
    if file not in ("leaflet.js", "leaflet.css"):
        raise HTTPException(404)
    return FileResponse(ASSETS / file)


@app.get("/catalog")
def catalog():
    return {name: {v: trial(name, v)[0] for v in VARIANTS} for name in CASES}


@app.get("/route/{name}/{variant}")
def geojson(name: str, variant: str):
    info, path = trial(name, variant)
    if info["status"] != "done":
        raise HTTPException(404)
    return FileResponse(path, media_type="application/geo+json")


@app.get("/relief/{name}")
def relief(name: str):
    if name not in CASES:
        raise HTTPException(404)
    return shade(name)


@lru_cache(maxsize=4)
def shade(name):
    # Local CDED context only. No downloads or writes to the planner cache.
    c = CASES[name]
    x = (c["start_lon"] + c["end_lon"]) / 2
    y = (c["start_lat"] + c["end_lat"]) / 2
    r = max(.045, abs(c["start_lat"] - c["end_lat"]), abs(c["start_lon"] - c["end_lon"]) * .66)
    bounds = (x - r * 1.5, y - r, x + r * 1.5, y + r)
    z = np.full((900, 900), np.nan, dtype="float32")
    for path in sorted((ROOT / "data").glob("*/*.dem")):
        with rasterio.open(path) as src:
            reproject(rasterio.band(src, 1), z, dst_crs="EPSG:4326",
                      dst_transform=from_bounds(*bounds, 900, 900),
                      init_dest_nodata=False, resampling=Resampling.bilinear)
    if not np.isfinite(z).any():
        raise HTTPException(404)
    dy, dx = np.gradient(z, 222000 * r / 900)
    light = np.clip((dy + dx) * 72, -75, 45)
    rgb = np.array([205, 220, 202])[:, None, None] + light
    rgb[:, ~np.isfinite(light)] = np.array([236, 239, 232])[:, None]
    with MemoryFile() as mem:
        with mem.open(driver="PNG", width=900, height=900, count=3, dtype="uint8") as dst:
            dst.write(rgb.clip(0, 255).astype("uint8"))
        return Response(mem.read(), media_type="image/png", headers={"X-Bounds": json.dumps(bounds)})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8766, access_log=False)
