"""Areas the user excludes (completion plan A3; `[area] exclusions`, WGS84 rings).

A walk stands on no cell whose centre lies inside an exclusion (`cells`: the search sees them as BARRIER), and
mapped paths and roads are cut where they cross an outline, the part inside dropped (`cuts`, `inside`, as the
builders cut lines at a shore). An endpoint inside an exclusion, or on a cell it bars, first walks straight to the
nearest point of the outline (`exit`); its own walks may cross the cells an exclusion bars, nothing else may.
Excluded ground is not considered: being cut off by it never makes an answer incomplete (the user's decisions,
2026-12-17). `validation` judges routes against the polygons with its own code.
"""
from dataclasses import replace

import numpy as np
import shapely

from .contract import BARRIER, INACTIVE
from .water import cut_params

OUTLINE_M = 1e-6  # a point this near an outline is on it, not inside (cut nodes and exits are ~1e-10 m off it)


class Exclusions:
    """The union of the exclusion polygons in a grid's CRS (`region`, None without any) and their WGS84 rings."""

    def __init__(self, polygons=(), rings=()):
        polygons = [p for p in polygons if not p.is_empty]
        self.region = shapely.union_all(polygons) if polygons else None
        self.rings = tuple(rings)
        if self.region is not None:
            shapely.prepare(self.region)
            self.outline = shapely.boundary(self.region)

    @classmethod
    def from_rings(cls, rings, crs):
        """From WGS84 [lon, lat] rings (settings.Area.exclusions), projected to crs."""
        from pyproj import Transformer
        project = Transformer.from_crs(4326, crs, always_xy=True).transform
        polygons = []
        for ring in rings:
            lonlat = np.asarray(ring, float)
            polygons.append(shapely.Polygon(np.column_stack(project(lonlat[:, 0], lonlat[:, 1]))))
        return cls(polygons, rings)

    def __bool__(self):
        return self.region is not None

    def inside(self, points):
        """Per (x, y) point: whether it lies inside an exclusion, more than OUTLINE_M from its outline."""
        points = np.asarray(points, float).reshape(-1, 2)
        if self.region is None or not len(points):
            return np.zeros(len(points), bool)
        inside = shapely.contains_xy(self.region, points[:, 0], points[:, 1])
        if inside.any():
            inside[inside] = shapely.distance(self.outline, shapely.points(points[inside])) > OUTLINE_M
        return inside

    def cells(self, grid):
        """The grid's cells whose centre lies inside an exclusion (a boolean array of its shape)."""
        rows, cols = grid.shape
        if self.region is None:
            return np.zeros((rows, cols), bool)
        x, y = np.meshgrid(grid.origin_x + (np.arange(cols) + .5) * grid.cell_m,
                           grid.origin_y - (np.arange(rows) + .5) * grid.cell_m)
        return shapely.contains_xy(self.region, x, y)

    def apply(self, grid):
        """(grid, barred): the grid with the cells an exclusion holds made BARRIER, and those of them that were not
        closed already (the cells an endpoint inside an exclusion may cross on its way out)."""
        inside = self.cells(grid)
        barred = inside & ~np.isin(grid.movement, (BARRIER, INACTIVE))
        if not inside.any():
            return grid, barred
        mask = np.where(inside, BARRIER, grid.mask).astype(np.uint8)
        movement = None if grid.movement_mask is None else np.where(inside, BARRIER, grid.movement_mask)
        return replace(grid, mask=mask, movement_mask=movement), barred

    def cuts(self, a, b, min_m=0.):
        """Per edge a[i]-b[i] ((n, 2) arrays) the sorted parameters t in (0, 1) where it crosses an outline, as
        water.Water.cuts gives them for a shore."""
        out = [np.zeros(0) for _ in range(len(a))]
        if self.region is None or not len(a):
            return out
        edges = shapely.linestrings(np.stack([a, b], axis=1))
        crossings = shapely.intersection(edges, self.outline)
        for i in np.flatnonzero(~shapely.is_empty(crossings)).tolist():
            out[i] = cut_params(a[i], b[i], shapely.get_coordinates(crossings[i]), min_m)
        return out

    def exit(self, point, barred):
        """Where an endpoint walks out: the nearest point of the outline when it lies inside an exclusion, itself
        when only its cell is barred (`barred`), else None (it needs no exit)."""
        x, y = map(float, point)
        if self.region is not None and shapely.contains_xy(self.region, x, y):
            near = shapely.get_coordinates(shapely.shortest_line(self.outline, shapely.Point(x, y)))[0]
            return (float(near[0]), float(near[1]))
        return (x, y) if barred else None
