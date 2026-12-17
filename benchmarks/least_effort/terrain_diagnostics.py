"""Locate primary terrain grade failures on each trial's own accepted grid."""
import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

from pyproj import Transformer

from least_effort import effort, validation
from least_effort.contract import EffortParams, TerrainGrid
from least_effort.settings import Settings


def violations(grid, points, params):
    """Use the same half-cell sampling as common replay, preserving vertex indices."""
    for index, (a, b) in enumerate(zip(points, points[1:])):
        score = validation.replay_line(grid, [a, b], params, spacing_m=grid.cell_m / 2)
        if not score.infeasible_pieces:
            continue
        distance = math.dist(a, b)
        za, zb = (validation._bilinear(grid, *p)[0] for p in (a, b))
        grade = (zb - za) / distance
        yield dict(edge=index, start=grid.cell(*a), end=grid.cell(*b),
                   endpoint_grade=grade if math.isfinite(grade) else None,
                   endpoints_pass=math.isfinite(grade) and effort.grade_feasible(grade, params),
                   uphill=score.max_uphill_grade, downhill=score.max_downhill_grade,
                   failed_pieces=score.infeasible_pieces, failed_m=score.infeasible_m)


def detour(grid, start, end, params):
    """Check both two-step replacements for an ordinary diagonal."""
    choices = []
    for corner in [(start[0], end[1]), (end[0], start[1])]:
        cells = [start, corner, end]
        graph = validation.replay(grid, cells, params)
        xy = [grid.centre(*cell) for cell in cells]
        if graph.feasible and validation.replay_line(grid, xy, params, grid.cell_m / 2).feasible:
            choices.append(dict(cells=cells, effort_min=graph.effort_min))
    return min(choices, key=lambda d: d["effort_min"], default=None)


def revised_leg(grid, points, params, failures):
    """Insert verified cell centres only, leaving network connectors intact."""
    revised = points.copy()
    for failure in reversed(failures):
        a, b = failure["start"], failure["end"]
        i = failure["edge"]
        if abs(b[0] - a[0]) != 1 or abs(b[1] - a[1]) != 1:
            continue
        if any(math.dist(p, grid.centre(*c)) > 1e-5 for p, c in zip(points[i:i+2], (a, b))):
            continue
        direct = validation.replay(grid, [a, b], params)
        if not direct.feasible:
            continue
        failure["direct_min"] = direct.effort_min
        choice = failure["detour"] = detour(grid, a, b, params)
        if choice:
            revised.insert(i + 1, grid.centre(*choice["cells"][1]))
    return revised


def diagnose(path, common=None):
    data = json.loads(path.read_text())
    inputs = data["inputs"]
    first = data["runs"]["cold"]["first"]
    accepted = next(r for r in first["rounds"] if r["growth"]["used"])
    key = accepted["fingerprints"]["grid"]
    work = Path(inputs["settings"]["work_dir"])
    grid = TerrainGrid.load(work / "least-effort" / "terrain" / key / "grid.npz")
    grid.directions = inputs["directions"]
    params = EffortParams.from_settings(Settings.from_dict(inputs["least_effort"]))
    project = Transformer.from_crs("EPSG:4326", grid.crs, always_xy=True)
    failures = []
    checked = []
    comparison = []
    if common is not None and common.crs != grid.crs:
        raise ValueError("Common replay requires the same projected CRS")
    margin = math.inf
    rows, cols = grid.shape
    for feature in json.loads(path.with_name("routes.geojson").read_text())["features"]:
        props = feature["properties"]
        if props["journey"] != "primary" or feature["geometry"]["type"] != "LineString":  # parking is a Point
            continue
        points = [project.transform(*xy[:2]) for xy in feature["geometry"]["coordinates"]]
        if props["kind"] == "walk":
            for x, y in points:
                u, v = x - grid.origin_x, grid.origin_y - y
                margin = min(margin, u, v, cols * grid.cell_m - u, rows * grid.cell_m - v)
        if props["on"] == "terrain":
            issues = list(violations(grid, points, params))
            if not inputs.get("reduction"):
                revised = revised_leg(grid, points, params, issues)
                checked.append(validation.replay_line(grid, revised, params, grid.cell_m / 2).feasible)
                if common is not None:
                    comparison.append(dict(order=props["order"], **{
                        label: asdict(validation.replay_line(common, line, params, common.cell_m / 2))
                        for label, line in (("original", points), ("revised", revised))
                    }))
            failures.extend(dict(leg=props["order"], **f) for f in issues)
    return dict(trial=str(path), grid=key, spacing_m=grid.cell_m,
                revised_terrain_pass=all(checked) if checked else None, common_legs=comparison,
                primary=first["accepted"]["primary"], buffer_m=accepted["growth"]["buffer_m"],
                stopped=first["rounds"][-1]["growth"].get("stopped"),
                walk_margin_m=margin if math.isfinite(margin) else None, failures=failures)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", nargs="+", type=Path)
    parser.add_argument("--common-grid", type=Path, help="Recheck uniform-route substitutions on this grid")
    args = parser.parse_args()
    common = TerrainGrid.load(args.common_grid) if args.common_grid else None
    print(json.dumps([diagnose(path, common) for path in args.trials], allow_nan=False))
