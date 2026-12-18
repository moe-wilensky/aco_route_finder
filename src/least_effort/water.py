"""Which mapped water stops a walker, and what each crossing of a mapped line is (the builder's side of the rules;
`validation.replay_water` states them again from the same raw layers, for the replay).

On foot (the user's decisions, 2026-12-17):
- Lakes stop a walker. A stream does when its magnitude is `max_foot_magnitude` or more, a river polygon when the
  largest magnitude of the streams running inside it is. Water whose magnitude is not known stops one too.
- Open ground in a cell that such water touches is closed (`blocked_cells`).
- A mapped line is judged by its geometry, edge by edge (`judge`), not by the cells it passes:

  raster_contact   its cell is closed, the line itself touches no such water
  shore            over the outline of such water but nowhere deeper in than `shore_m`, and across no such stream
  small_stream     over water that does not stop a walker
  documented_bridge  over water that does, on a line mapped as a bridge or tunnel, or with every part over the
                   water within `bridge_match_m` of an OpenStreetMap bridge
  assumed_bridge   the same without that evidence, on a drivable road: a bridge is assumed and flagged
  blocked          the same on any other line: the edge is dropped
  unknown          over no loaded water, in a cell the grid leaves UNKNOWN (a water layer is missing): not dry ground
"""
import numpy as np
import shapely

from .contract import WaterLayers
from .settings import Water as WaterSettings

CLASSES = ("dry", "raster_contact", "shore", "small_stream", "documented_bridge", "assumed_bridge", "blocked",
           "unknown")
DRY, RASTER_CONTACT, SHORE, SMALL_STREAM, DOCUMENTED, ASSUMED, BLOCKED, NOT_KNOWN = range(len(CLASSES))
# A stream runs inside a river polygon when more than this (m) of it lies there: one that meets or follows its outline does not.
INSIDE_M = 1.


def _geometries(values):
    out = np.empty(len(values), object)
    out[:] = list(values)
    return out


def river_magnitudes(layers):
    """Per river polygon the largest magnitude of the streams running inside it (NaN: none is known)."""
    rivers, streams = _geometries(layers.rivers), _geometries(layers.streams)
    out = np.full(len(rivers), np.nan)
    if len(rivers) and len(streams):
        r, s = shapely.STRtree(streams).query(rivers, predicate="intersects")
        inside = (shapely.length(shapely.intersection(rivers[r], streams[s]))
                  - shapely.length(shapely.intersection(shapely.boundary(rivers[r]), streams[s]))) > INSIDE_M
        np.fmax.at(out, r[inside], np.asarray(layers.magnitudes, float)[s[inside]])
    return out


def _meets(tree, edges):
    """(edge indices, tree indices) of the edges that touch a geometry of the STRtree. The predicate runs on the
    tree's prepared geometries: the edges are short, its polygons large (tree.query would prepare the edges)."""
    e, g = tree.query(edges)
    hit = shapely.intersects(tree.geometries[g], edges[e])
    return e[hit], g[hit]


def cut_params(a, b, points, min_m):
    """The sorted parameters t in (0, 1) along a -> b of `points` on it, none within min_m of an end or of the
    one before (the builders' cuts at an outline)."""
    d = b - a
    length = float(np.hypot(*d))
    if not length > 0 or not len(points):
        return np.zeros(0)
    kept, last = [], 0.
    for value in np.unique(np.clip((points - a) @ d / length ** 2, 0., 1.)):
        if (value - last) * length > min_m and (1 - value) * length > min_m:
            kept.append(value)
            last = value
    return np.array(kept)


class Water:
    """The layers (contract.WaterLayers) sorted by whether they stop a walker under `settings` (settings.Water)."""

    def __init__(self, layers: WaterLayers, settings: WaterSettings | None = None):
        self.settings = settings or WaterSettings()
        limit = self.settings.max_foot_magnitude
        stream_magnitudes, river = np.asarray(layers.magnitudes, float), river_magnitudes(layers)
        stops = ~(river < limit)  # NaN: not known, so it stops
        streams, rivers = _geometries(layers.streams), _geometries(layers.rivers)
        big = ~(stream_magnitudes < limit)
        self.polygons = _geometries([*layers.lakes, *rivers[stops]])
        self.streams = streams[big]
        self.crossable = _geometries([*streams[~big], *rivers[~stops]])
        # What each blocking geometry is, polygons then streams: kind, name, magnitude (None: not known).
        known = lambda m: None if np.isnan(m) else int(m)
        names = layers.names
        self.items = ([{"water": "lake", "name": n, "magnitude": None} for n in names["lakes"]]
                      + [{"water": "river", "name": names["rivers"][i], "magnitude": known(river[i])} for i in np.flatnonzero(stops)]
                      + [{"water": "stream", "name": names["streams"][i], "magnitude": known(stream_magnitudes[i])}
                         for i in np.flatnonzero(big)])
        self.bridges = _geometries(layers.bridges)
        self._trees = None

    def blocked_cells(self, shape, cell_m, origin_x, origin_y):
        """Cells (bool array) that water stopping a walker touches (all_touched, as aco_router blocks water)."""
        from rasterio import Affine
        from rasterio.features import rasterize
        shapes = [*self.polygons, *self.streams]
        if not shapes:
            return np.zeros(shape, bool)
        return rasterize(shapes, out_shape=shape, transform=Affine(cell_m, 0., origin_x, 0., -cell_m, origin_y),
                         all_touched=True, dtype="uint8").astype(bool)

    def _index(self):
        if self._trees is None:
            shore = self.settings.shore_m
            # Deeper in than shore_m: the polygon shrunk by it.
            deep = shapely.buffer(self.polygons, -shore) if shore and len(self.polygons) else self.polygons
            near = shapely.union_all(shapely.buffer(self.bridges, self.settings.bridge_match_m)) if len(self.bridges) else shapely.Point()
            shapely.prepare(near)
            for geometries in (self.polygons, deep, self.streams, self.crossable):
                shapely.prepare(geometries)
            self._trees = (shapely.STRtree(self.polygons), shapely.STRtree(deep), shapely.STRtree(self.streams),
                           shapely.STRtree(self.crossable), near)
        return self._trees

    def cuts(self, a, b, min_m=0.):
        """Per edge a[i]-b[i] ((n, 2) arrays) the sorted parameters t in (0, 1) where it crosses the outline of a
        lake or river that stops a walker, none within min_m of an end or of the cut before: the builders cut the
        lines there so that a bridge flag covers only the part over the water (the user's decision, 2026-12-17)."""
        out = [np.zeros(0) for _ in range(len(a))]
        if not len(a) or not len(self.polygons):
            return out
        edges = shapely.linestrings(np.stack([a, b], axis=1))
        e, g = _meets(self._index()[0], edges)
        found = {}
        for i, k in zip(e.tolist(), g.tolist()):
            crossing = shapely.intersection(edges[i], shapely.boundary(self.polygons[k]))
            found.setdefault(i, []).append(shapely.get_coordinates(crossing))
        for i, points in found.items():
            out[i] = cut_params(a[i], b[i], np.concatenate(points), min_m)
        return out

    def over(self, points):
        """Whether each of the (n, 2) points lies in a lake or river that stops a walker, deeper in than shore_m."""
        out = np.zeros(len(points), bool)
        if len(points):
            out[_meets(self._index()[1], shapely.points(points))[0]] = True
        return out

    def judge(self, a, b, closed, structure, drivable):
        """(class per edge, index into `items` of the water it lies over, -1: none) over the loaded layers of the edges a[i]-b[i] ((n, 2)
        arrays): closed (their cell is closed on the grid), structure (mapped as a bridge or tunnel), drivable."""
        n = len(a)
        classes, over = np.full(n, DRY, np.int8), np.full(n, -1, np.int64)
        if not n:
            return classes, over
        edges = shapely.linestrings(np.stack([a, b], axis=1))
        outline, deep, streams, crossable, near = self._index()
        classes[np.asarray(closed, bool)] = RASTER_CONTACT
        classes[_meets(crossable, edges)[0]] = SMALL_STREAM
        e_outline, p_outline = _meets(outline, edges)
        classes[e_outline] = SHORE
        e_deep, p_deep = _meets(deep, edges)
        e_stream, p_stream = _meets(streams, edges)
        over[e_deep] = p_deep
        over[e_stream] = len(self.polygons) + p_stream
        wet = over >= 0
        if not wet.any():
            return classes, over
        # Evidence: every part of the edge over such water lies near a mapped bridge.
        documented = np.ones(n, bool)
        for e, parts in ((e_outline, self.polygons[p_outline]), (e_stream, self.streams[p_stream])):
            hit = wet[e]
            covered = shapely.covers(near, shapely.intersection(edges[e[hit]], parts[hit]))
            np.logical_and.at(documented, e[hit], covered)
        documented |= np.asarray(structure, bool)
        classes[wet] = np.where(documented, DOCUMENTED, np.where(np.asarray(drivable, bool), ASSUMED, BLOCKED))[wet]
        return classes, over
