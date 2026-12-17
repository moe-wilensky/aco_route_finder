"""Bounded, resumable acquisition of licensed VRI polygons for a WGS84 window."""
import argparse
import hashlib
import json
from pathlib import Path

import requests

from .benchmark import OUTPUT_ROOT, _atomic_json

CATALOGUE = "https://catalogue.data.gov.bc.ca/api/3/action/package_show"
DATASET = "2ebb35d8-c82f-4a17-9c96-612ac3532d55"
LAYER = "https://delivery.maps.gov.bc.ca/arcgis/rest/services/mpcm/bcgwpub/MapServer/342"
FIELDS = "OBJECTID,POLYGON_ID,BCLCS_LEVEL_1,BCLCS_LEVEL_2,BCLCS_LEVEL_3,BCLCS_LEVEL_4,BCLCS_LEVEL_5,CROWN_CLOSURE,PROJ_AGE_1,PROJ_HEIGHT_1"


def acquire(bounds, output, budget, session):
    west, south, east, north = bounds
    if not (-140 <= west < east <= -113 and 48 <= south < north <= 61 and budget > 0):
        raise ValueError("expected a BC window and positive byte budget")

    def fetch(url, **params):
        nonlocal budget
        body = bytearray()
        with session.get(url, params=params, timeout=45, stream=True) as response:
            response.raise_for_status()
            for chunk in response.iter_content(65536):
                budget -= len(chunk)
                if budget < 0:
                    raise ValueError("download budget exhausted")
                body.extend(chunk)
        data = json.loads(body)
        if "error" in data:
            raise ValueError(data["error"].get("message", "ArcGIS request failed"))
        return data

    metadata = fetch(CATALOGUE, id=DATASET)["result"]
    if metadata["license_title"] != "Open Government Licence - British Columbia":
        raise ValueError("VRI licence changed, verify reuse rights")
    layer = fetch(LAYER, f="json")
    if "VEG_COMP_LYR_R1_POLY" not in layer["description"]:
        raise ValueError("unexpected VRI service layer")
    ids = sorted(fetch(LAYER + "/query", f="json", where="1=1", returnIdsOnly="true",
                       geometry=",".join(map(str, bounds)), geometryType="esriGeometryEnvelope",
                       spatialRel="esriSpatialRelIntersects", inSR="4326")["objectIds"] or [])
    if not ids:
        raise ValueError("no vegetation coverage")
    source = {"version": 1, "catalogue": DATASET, "layer": LAYER, "bounds": bounds, "fields": FIELDS,
              "attribution": "Contains information licensed under the Open Government Licence - British Columbia.",
              **{k: metadata[k] for k in ("title", "license_url", "license_title", "metadata_modified")}}
    key = hashlib.sha256(json.dumps([source, ids], sort_keys=True).encode()).hexdigest()[:24]
    root = Path(output) / key
    root.mkdir(parents=True, exist_ok=True)
    files = {}
    for start in range(0, len(ids), 25):
        part = ids[start:start+25]
        path = root / f"{start:07d}.geojson"
        data = json.loads(path.read_text()) if path.exists() else fetch(
            LAYER + "/query", objectIds=",".join(map(str, part)), f="geojson", outSR="4326",
            outFields=FIELDS, returnGeometry="true")
        if sorted(f["properties"]["OBJECTID"] for f in data["features"]) != part:
            raise ValueError("VRI page is incomplete")
        if not path.exists():
            _atomic_json(path, data)
        files[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    _atomic_json(root / "manifest.json", source | {"count": len(ids), "sha256": files})
    return root


def classes(root, grid):
    """Rasterize mapped land-cover boundaries. No inferred understory penalties."""
    import numpy as np
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    from rasterio.warp import transform_geom

    root = Path(root)
    raw = (root / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    if manifest["catalogue"] != DATASET or manifest["version"] != 1:
        raise ValueError("unsupported vegetation manifest")
    codes = {}
    polygons = []
    for filename, digest in sorted(manifest["sha256"].items()):
        body = (root / filename).read_bytes()
        if hashlib.sha256(body).hexdigest() != digest:
            raise ValueError("vegetation fingerprint mismatch")
        for feature in json.loads(body)["features"]:
            attrs = feature["properties"]
            key = tuple(attrs.get(f"BCLCS_LEVEL_{i}") for i in range(1, 6))
            if any(key) and feature["geometry"]:
                code = codes.setdefault(key, len(codes)+1)
                polygons.append((transform_geom("EPSG:4326", grid.crs, feature["geometry"]), code))
    affine = from_origin(grid.origin_x, grid.origin_y, grid.cell_m, grid.cell_m)
    classes = (rasterize(polygons, out_shape=grid.shape, transform=affine, dtype="uint16")
               if polygons else np.zeros(grid.shape, np.uint16))
    return classes, {"sha256": hashlib.sha256(raw).hexdigest(),
                     "covered_fraction": np.count_nonzero(classes) / classes.size,
                     "attribution": manifest["attribution"], "licence": manifest["license_url"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bounds", type=float, nargs=4, required=True, metavar=("W", "S", "E", "N"))
    parser.add_argument("--output", default=Path(OUTPUT_ROOT).parent / "sources" / "vri")
    parser.add_argument("--max-mib", type=int, default=32)
    args = parser.parse_args()
    with requests.Session() as client:
        print(acquire(args.bounds, args.output, args.max_mib * 2**20, client))
