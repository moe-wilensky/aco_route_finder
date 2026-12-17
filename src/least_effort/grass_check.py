"""Run GRASS in a disposable location, with no dependency on a user mapset."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def _inside(directory):
    def run(*args):
        return subprocess.check_output(args, text=True).strip()

    run("r.in.gdal", "input=" + str(directory / "dem.tif"), "output=dem")
    run("g.region", "raster=dem")
    run("r.mapcalc", "expression=friction = if(isnull(dem), null(), 1.0)")
    records = {}
    endpoints = json.loads((directory / "points.json").read_text())
    for name, start, end in (("forward", *endpoints), ("reverse", *reversed(endpoints))):
        for module in ("r.cost", "r.walk"):
            key = module[2:] + "_" + name
            inputs = ["input=friction"] if module == "r.cost" else ["elevation=dem", "friction=friction"]
            run(module, *inputs, "start_coordinates=" + start, "output=" + key, "outdir=d_" + key)
            value = run("r.what", "map=" + key, "coordinates=" + end).split("|")[-1]
            if value == "*":
                records[key] = None
                continue
            run("r.path", "-n", "input=d_" + key, "format=degree", "raster_path=p_" + key,
                "start_coordinates=" + end)
            cells = run("r.stats", "-1gn", "input=p_" + key)
            coords = sorted((float(k), float(x), float(y)) for x, y, k in
                            (line.split() for line in cells.splitlines()))
            records[key] = {"cost": float(value), "xy": [[x, y] for _, x, y in reversed(coords)]}
    (directory / "output.json").write_text(json.dumps(records))


def check(grid, start, goal, params):
    import numpy as np
    import rasterio
    from .contract import BARRIER
    from .validation import replay

    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        transform = rasterio.transform.from_origin(grid.origin_x, grid.origin_y, grid.cell_m, grid.cell_m)
        with rasterio.open(directory / "dem.tif", "w", driver="GTiff", height=grid.shape[0], width=grid.shape[1],
                           crs=grid.crs, transform=transform, count=1, dtype="float32", nodata=np.nan) as dst:
            dst.write(np.where(grid.mask == BARRIER, np.nan, grid.elevation), 1)
        points = [",".join(map(str, grid.centre(*cell))) for cell in (start, goal)]
        (directory / "points.json").write_text(json.dumps(points))
        proc = subprocess.run(["grass", "--tmp-location", grid.crs, "--exec", sys.executable,
                               str(Path(__file__).resolve()), tmp], capture_output=True, text=True)
        if proc.returncode:
            raise ValueError(proc.stderr[-1500:])
        records = json.loads((directory / "output.json").read_text())
    for key, row in records.items():
        if row is None:
            continue
        cells = [grid.cell(*point) for point in row["xy"]]
        a, b = (start, goal) if key.endswith("forward") else (goal, start)
        if cells[0] != a or cells[-1] != b:
            raise ValueError(f"{key} failed path orientation check")
        result = replay(grid, cells, params)
        row.update(feasible=result.feasible, effort_min=result.effort_min if result.feasible else None,
                   reason=result.reason)
    return records


def benchmark(output, config):
    import numpy as np
    from .benchmark import OUTPUT_ROOT, _atomic_json
    from .contract import TerrainGrid, EffortParams
    from .settings import Settings

    grid = TerrainGrid(np.tile(np.arange(11), (5, 1)), np.zeros((5, 11)), 10, 1200000, 500000, "EPSG:3005")
    rows = check(grid, (2, 0), (2, 10), EffortParams.from_settings(Settings.from_ini(config)))
    passed = (all(r and r["feasible"] for r in rows.values())
              and rows["walk_forward"]["cost"] > rows["walk_reverse"]["cost"]
              and rows["cost_forward"]["cost"] == rows["cost_reverse"]["cost"])
    root = Path(output or Path(OUTPUT_ROOT) / "grass")
    root.mkdir(parents=True, exist_ok=True)
    version = subprocess.run(["grass", "--version"], capture_output=True, text=True)
    _atomic_json(root / "summary.json", {"version": version.stdout or version.stderr,
                                         "direction_check": passed, "runs": rows})
    print(root.resolve())
    return int(not passed)


if __name__ == "__main__":
    _inside(Path(sys.argv[1]))
