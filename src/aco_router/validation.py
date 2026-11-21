"""Independent check of exported routes.

Works only from the exported WGS84 coordinates and the prepared rasters, with its own
sampling, slope and constraint rules. It deliberately shares no code with the search
or `terrain.evaluate_segment`, so a measurement bug there cannot also pass here.
Tolerances absorb the different (chord-based) discretisation.
"""
import math
import numpy as np
from pyproj import Geod, Transformer
import rasterio

GRADE_TOLERANCE_PCT = 0.5
RADIUS_TOLERANCE = 0.02
DISTANCE_TOLERANCE = 1e-3
VERSION = "independent-v3"
SEAM_TOLERANCE_M = 1e-3


def _pixels(coordinates, metadata):
    lon, lat = np.asarray(coordinates, float)[:, :2].T
    x, y = Transformer.from_crs(4326, metadata["crs"], always_xy=True).transform(lon, lat)
    col, row = ~rasterio.Affine(*metadata["transform"]) * (np.asarray(x), np.asarray(y))
    return np.asarray(row) - .5, np.asarray(col) - .5  # cell centres at integers


def _densify(row, col, step=.25):
    out_r, out_c = [row[0]], [col[0]]
    for i in range(1, len(row)):
        n = max(1, int(math.ceil(math.hypot(row[i]-row[i-1], col[i]-col[i-1])/step - 1e-9)))
        for j in range(1, n+1):
            out_r.append(row[i-1] + (row[i]-row[i-1])*j/n)
            out_c.append(col[i-1] + (col[i]-col[i-1])*j/n)
    return np.array(out_r), np.array(out_c)


def _bilinear(elevation, blocked, row, col):
    rows, cols = elevation.shape
    z = np.empty(len(row))
    for i, (r, c) in enumerate(zip(row, col)):
        if r < -1e-6 or c < -1e-6 or r > rows-1+1e-6 or c > cols-1+1e-6:
            return None, f"sample {i} outside elevation extent"
        r, c = min(max(r, 0.), rows-1.), min(max(c, 0.), cols-1.)
        r0, c0 = int(math.floor(r)), int(math.floor(c))
        fr, fc = r-r0, c-c0
        total = 0.
        for rr, cc, w in ((r0, c0, (1-fr)*(1-fc)), (r0+1, c0, fr*(1-fc)), (r0, c0+1, (1-fr)*fc), (r0+1, c0+1, fr*fc)):
            if w <= 1e-6:
                continue
            if blocked[rr, cc] or not math.isfinite(elevation[rr, cc]):
                return None, f"sample {i} touches unknown elevation or a barrier"
            total += w*float(elevation[rr, cc])
        z[i] = total
    return z, None


def _slope(elevation, r, c, dx, dy, source=None):
    """Central difference, one-sided at the raster edge or where a neighbour is another dataset."""
    rows, cols = elevation.shape
    same = (lambda rr, cc: True) if source is None else (lambda rr, cc: source[rr, cc] == source[r, c])
    left = c-1 if c > 0 and same(r, c-1) else c
    right = c+1 if c < cols-1 and same(r, c+1) else c
    up = r-1 if r > 0 and same(r-1, c) else r
    down = r+1 if r < rows-1 and same(r+1, c) else r
    gx = (float(elevation[r, right]) - float(elevation[r, left])) / ((right-left)*dx) if right != left else 0.
    gy = (float(elevation[down, c]) - float(elevation[up, c])) / ((down-up)*dy) if down != up else 0.
    return gx, gy  # gy is d(elevation)/d(southward metres), matching row order


def _orientation(p, q, r):
    value = (q[0]-p[0])*(r[1]-p[1]) - (q[1]-p[1])*(r[0]-p[0])
    scale = max(math.hypot(q[0]-p[0], q[1]-p[1])*math.hypot(r[0]-p[0], r[1]-p[1]), 1e-12)
    return 0 if abs(value) <= 1e-9*scale else (1 if value > 0 else -1)


def _on_segment(p, q, r):
    return min(p[0], q[0])-1e-9 <= r[0] <= max(p[0], q[0])+1e-9 and min(p[1], q[1])-1e-9 <= r[1] <= max(p[1], q[1])+1e-9


def _touch(p1, p2, q1, q2):
    """Classic orientation test, including touching and collinear overlap."""
    o1, o2, o3, o4 = _orientation(p1, p2, q1), _orientation(p1, p2, q2), _orientation(q1, q2, p1), _orientation(q1, q2, p2)
    if o1 != o2 and o3 != o4:
        return True
    return any(o == 0 and _on_segment(a, b, c) for o, a, b, c in
               ((o1, p1, p2, q1), (o2, p1, p2, q2), (o3, q1, q2, p1), (o4, q1, q2, p2)))


def _self_touches(xs, ys):
    """Count non-adjacent segment pairs that cross or touch.

    Sweep over segments sorted along the route's longer axis; candidates are filtered on the
    other axis with arrays, and only overlapping boxes reach the exact orientation test.
    """
    n = len(xs)-1
    if n < 3:
        return 0
    if np.ptp(ys) > np.ptp(xs):
        xs, ys = ys, xs
    west = np.minimum(xs[:-1], xs[1:]); east = np.maximum(xs[:-1], xs[1:])
    south = np.minimum(ys[:-1], ys[1:]); north = np.maximum(ys[:-1], ys[1:])
    order = np.argsort(west, kind="stable")
    sorted_west = west[order]
    count = 0
    for k, i in enumerate(order):
        end = np.searchsorted(sorted_west, east[i]+1e-9, side="right")
        j = order[k+1:end]
        j = j[(np.abs(j-i) > 1) & (north[j] >= south[i]-1e-9) & (south[j] <= north[i]+1e-9)]
        for m in j:
            if _touch((xs[i], ys[i]), (xs[i+1], ys[i+1]), (xs[m], ys[m]), (xs[m+1], ys[m+1])):
                count += 1
    return count


def _inside(lon, lat, ring):
    inside, n = False, len(ring)
    for i in range(n):
        (x1, y1), (x2, y2) = ring[i][:2], ring[(i+1) % n][:2]
        if (y1 > lat) != (y2 > lat) and lon < x1+(lat-y1)*(x2-x1)/(y2-y1):
            inside = not inside
    return inside


def _outside_polygon(coordinates, ring, tolerance_m):
    """Vertices outside the drawn area by more than tolerance_m (local equirectangular metres)."""
    lat0 = math.radians(float(np.mean([p[1] for p in ring])))
    sx, sy = 6371008.8*math.cos(lat0)*math.pi/180, 6371008.8*math.pi/180
    edges = [((a[0]*sx, a[1]*sy), (b[0]*sx, b[1]*sy)) for a, b in zip(ring, ring[1:]+ring[:1])]
    bad = 0
    for lon, lat in (p[:2] for p in coordinates):
        if _inside(lon, lat, ring):
            continue
        x, y = lon*sx, lat*sy
        near = min(_point_segment(x, y, a, b) for a, b in edges)
        if near > tolerance_m:
            bad += 1
    return bad


def _point_segment(x, y, a, b):
    ex, ey = b[0]-a[0], b[1]-a[1]
    t = 0. if ex == ey == 0 else min(max(((x-a[0])*ex+(y-a[1])*ey)/(ex*ex+ey*ey), 0.), 1.)
    return math.hypot(x-a[0]-t*ex, y-a[1]-t*ey)


def check_export(coordinates, elevation, blocked, metadata, settings, reported=None, source=None, lidar=None):
    """Return a list of violations (empty when the exported route passes)."""
    return check_route([{"coordinates": coordinates, "elevation": elevation, "blocked": blocked, "metadata": metadata,
                         "source": source, "lidar": lidar}], settings, reported)


def check_route(pieces, settings, reported=None):
    """Check a route exported as consecutive pieces, each on its own raster.

    A piece is {coordinates, elevation, blocked, metadata, source, lidar}; consecutive pieces
    share their junction vertex. Endpoints use the first and last piece; self-touch, turn
    radius and the drawn area use the whole route; terrain rules run per piece with the steep
    state carried across junctions, and each junction's elevation step must be within
    settings.seam_tolerance_m.
    """
    c = settings.constraints
    errors = []
    if not pieces or len(pieces[0]["coordinates"]) < 1:
        return ["empty route"]
    geod = Geod(ellps="WGS84")
    first, last = pieces[0], pieces[-1]
    k = first["metadata"].get("grid_scale_factor", 1.)
    # Snapping moves an endpoint at most half a cell diagonal (grid metres; ground = grid / k).
    tolerance_m = math.sqrt(2)/2*settings.resolution_m/k*(1+DISTANCE_TOLERANCE) + 1e-3
    for label, point, lat, lon in (("start", first["coordinates"][0], settings.start_lat, settings.start_lon),
                                   ("end", last["coordinates"][-1], settings.end_lat, settings.end_lon)):
        offset = geod.inv(point[0], point[1], lon, lat)[2]
        if offset > tolerance_m:
            errors.append(f"{label} is {offset:.1f} m from the requested point (> {tolerance_m:.1f} m)")
    coordinates = list(first["coordinates"])
    for piece in pieces[1:]:
        coordinates += list(piece["coordinates"][1:])
    if len(coordinates) == 1:
        return errors
    frame = first["metadata"]
    transform = rasterio.Affine(*frame["transform"])
    dx, dy = abs(transform.a)/k, abs(transform.e)/k
    vr, vc = _pixels(coordinates, frame)
    xs, ys = vc*dx, vr*dy
    # Geometry only, so it runs before terrain sampling can end the check early.
    touches = _self_touches(xs, ys)
    if touches:
        errors.append(f"route crosses or touches itself ({touches} segment pair(s)); a trail cannot cross its own track")
    polygon = getattr(settings, "search_polygon", None)
    if polygon:
        outside = _outside_polygon(coordinates, [list(p) for p in polygon], tolerance_m)
        if outside:
            errors.append(f"{outside} vertex(es) lie outside the drawn search area")
    if c.min_turn_radius_m > 0:
        a = np.hypot(np.diff(xs)[:-1], np.diff(ys)[:-1])
        b = np.hypot(np.diff(xs)[1:], np.diff(ys)[1:])
        chord = np.hypot(xs[2:]-xs[:-2], ys[2:]-ys[:-2])
        area = np.abs((xs[1:-1]-xs[:-2])*(ys[2:]-ys[:-2]) - (ys[1:-1]-ys[:-2])*(xs[2:]-xs[:-2]))/2
        with np.errstate(divide="ignore", invalid="ignore"):
            radius = np.where(area > 1e-9*np.maximum(a*b, 1e-12), a*b*chord/(4*area), np.inf)
        if radius.size and radius.min() < c.min_turn_radius_m*(1-RADIUS_TOLERANCE):
            errors.append(f"turn radius {radius.min():.1f} m below {c.min_turn_radius_m:g} m")
    margin_of = lambda lidar, r, cc: 0. if lidar is None or lidar[r, cc] else c.coarse_grade_margin_pct
    steep = recovery = 0.
    worst_grade = worst_side = 0.
    measured = 0.
    ends = []
    for number, piece in enumerate(pieces):
        meta = piece["metadata"]
        if len(piece["coordinates"]) < 2:
            continue
        elevation, blocked, source, lidar = piece["elevation"], piece["blocked"], piece.get("source"), piece.get("lidar")
        t = rasterio.Affine(*meta["transform"])
        pk = meta.get("grid_scale_factor", 1.)
        pdx, pdy = abs(t.a)/pk, abs(t.e)/pk
        pr, pc = _pixels(piece["coordinates"], meta)
        row, col = _densify(pr, pc)
        z, problem = _bilinear(elevation, blocked, row, col)
        if problem:
            return errors + [f"piece {number+1}: {problem}" if len(pieces) > 1 else problem]
        ends.append((z[0], z[-1]))
        near_r, near_c = np.floor(row+.5).astype(int), np.floor(col+.5).astype(int)
        for i in range(1, len(row)):
            if near_r[i] != near_r[i-1] and near_c[i] != near_c[i-1] and (blocked[near_r[i], near_c[i-1]] or blocked[near_r[i-1], near_c[i]]):
                errors.append(f"sample {i} cuts diagonally between barrier cells")
                break
        ex, sy = np.diff(col)*pdx, np.diff(row)*pdy
        step = np.hypot(ex, sy)
        if np.any(step <= 1e-9):
            errors.append("repeated coordinate")
            step = np.maximum(step, 1e-9)
        grade = np.abs(np.diff(z))/step*100
        for i, g in enumerate(grade):
            over = g - (c.max_grade_pct - margin_of(lidar, near_r[i+1], near_c[i+1]))
            worst_grade = max(worst_grade, over)
        for distance, g in zip(step, grade):
            if g > c.sustained_grade_pct + GRADE_TOLERANCE_PCT:
                steep += distance
                recovery = 0.
                if steep > c.max_steep_m*(1+DISTANCE_TOLERANCE) + 1e-6:
                    errors.append(f"sustained steep run exceeds {c.max_steep_m:g} m")
                    break
            elif g <= c.sustained_grade_pct and steep:
                recovery += distance
                if recovery >= c.recovery_m*(1-DISTANCE_TOLERANCE):
                    steep = recovery = 0.
        for i in range(len(step)):
            heading = math.atan2(sy[i], ex[i])
            for j in (i, i+1):
                gx, gy = _slope(elevation, near_r[j], near_c[j], pdx, pdy, source)
                side = abs(-gx*math.sin(heading) + gy*math.cos(heading))*100
                worst_side = max(worst_side, side - (c.max_side_slope_pct - margin_of(lidar, near_r[j], near_c[j])))
        measured += float(np.hypot(np.diff(pc)*pdx, np.diff(pr)*pdy).sum())
    if worst_grade > GRADE_TOLERANCE_PCT:
        errors.append(f"grade exceeds the limit by {worst_grade:.1f} percentage points (maximum {c.max_grade_pct:g}%)")
    if worst_side > GRADE_TOLERANCE_PCT:
        errors.append(f"side slope exceeds the limit by {worst_side:.1f} percentage points (maximum {c.max_side_slope_pct:g}%)")
    for i in range(1, len(ends)):
        step_m = abs(ends[i][0]-ends[i-1][1])
        if step_m > getattr(settings, "seam_tolerance_m", 0.) + SEAM_TOLERANCE_M:
            errors.append(f"junction {i}: elevation step {step_m:.2f} m exceeds seam_tolerance_m")
    if reported is not None and not math.isclose(measured, reported["distance_m"], rel_tol=DISTANCE_TOLERANCE, abs_tol=1e-3):
        errors.append(f"reported distance {reported['distance_m']:.1f} m differs from exported geometry {measured:.1f} m")
    return errors
