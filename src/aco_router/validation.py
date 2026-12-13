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
# fine_check measures grade over max(FINE_CHECK_WINDOW_CELLS raster cells, FINE_CHECK_WINDOW_M metres),
# centred on each sample, so single-pixel noise in fine data does not count as a breach.
FINE_CHECK_WINDOW_M = 2.
FINE_CHECK_WINDOW_CELLS = 2
# Nearest cell of a fractional pixel coordinate: round half up, as the search does, with a tolerance for
# the WGS84 round trip (a search point on a cell boundary comes back ~1e-10 cells short of it).
CELL_EPS = 1e-6


def _pixels(coordinates, metadata):
    lon, lat = np.asarray(coordinates, float)[:, :2].T
    x, y = Transformer.from_crs(4326, metadata["crs"], always_xy=True).transform(lon, lat)
    col, row = ~rasterio.Affine(*metadata["transform"]) * (np.asarray(x), np.asarray(y))
    return np.asarray(row) - .5, np.asarray(col) - .5  # cell centres at integers


def _cell(v):
    """Nearest cell index of fractional pixel coordinates (cell centres at integers)."""
    return np.floor(np.asarray(v) + .5 + CELL_EPS).astype(int)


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


def _sample(elevation, row, col):
    """Bilinear samples; NaN outside the raster or where a weighted neighbour is unknown."""
    rows, cols = elevation.shape
    z = np.full(len(row), np.nan)
    inside = (row >= -1e-6) & (col >= -1e-6) & (row <= rows-1+1e-6) & (col <= cols-1+1e-6)
    r, c = np.clip(row[inside], 0, rows-1), np.clip(col[inside], 0, cols-1)
    r0, c0 = np.minimum(np.floor(r).astype(int), max(rows-2, 0)), np.minimum(np.floor(c).astype(int), max(cols-2, 0))
    fr, fc = r-r0, c-c0
    total = np.zeros(len(r))
    for dr, dc, w in ((0, 0, (1-fr)*(1-fc)), (1, 0, fr*(1-fc)), (0, 1, (1-fr)*fc), (1, 1, fr*fc)):
        rr, cc = np.minimum(r0+dr, rows-1), np.minimum(c0+dc, cols-1)
        value = np.asarray(elevation, float)[rr, cc]
        total += np.where(w > 1e-6, w*value, 0.)
        total[(w > 1e-6) & ~np.isfinite(value)] = np.nan
    z[inside] = total
    return z


def _runs(bad, s, value, key, limit):
    """Contiguous runs of bad samples as {from_m, to_m, key: worst value, limit}."""
    edges = np.flatnonzero(np.diff(np.r_[0, bad.astype(np.int8), 0]))
    return [{"from_m": float(s[a]), "to_m": float(s[b-1]), key: float(value[a:b].max()), "limit": float(limit)}
            for a, b in zip(edges[::2], edges[1::2])]


def fine_check(coordinates, elevation, metadata, limits, lidar=True):
    """Grade and side-slope breaches of an exported route on one fine raster (unknown cells NaN).

    The route is densified to a quarter cell and sampled bilinearly. Grade is the height change
    over a window of max(FINE_CHECK_WINDOW_CELLS cells, FINE_CHECK_WINDOW_M) centred on each
    sample; side slope uses _slope at the nearest cell. Samples whose window or stencil touches
    unknown elevation are not judged. lidar=False tightens both limits by coarse_grade_margin_pct.
    Returns runs {from_m, to_m, max_grade_pct | max_side_slope_pct, limit}, in metres along the
    route from its first coordinate.
    """
    t = rasterio.Affine(*metadata["transform"])
    k = metadata.get("grid_scale_factor", 1.)
    dx, dy = abs(t.a)/k, abs(t.e)/k
    row, col = _densify(*_pixels(coordinates, metadata))
    if len(row) < 2:
        return []
    s = np.r_[0., np.cumsum(np.hypot(np.diff(col)*dx, np.diff(row)*dy))]
    z = _sample(elevation, row, col)
    margin = 0. if lidar else limits.coarse_grade_margin_pct
    half = max(FINE_CHECK_WINDOW_CELLS*max(dx, dy), FINE_CHECK_WINDOW_M)/2
    lo, hi = s-half, s+half
    unknown = np.r_[0, np.cumsum(~np.isfinite(z))]
    first, last = np.searchsorted(s, lo, side="right")-1, np.searchsorted(s, hi, side="left")
    judged = (lo >= -1e-9) & (hi <= s[-1]+1e-9) & (unknown[np.minimum(last, len(s)-1)+1]-unknown[np.maximum(first, 0)] == 0)
    filled = np.where(np.isfinite(z), z, 0.)
    grade = np.where(judged, np.abs(np.interp(hi, s, filled)-np.interp(lo, s, filled))/(2*half)*100, 0.)
    grade_limit = limits.max_grade_pct-margin
    violations = _runs(grade > grade_limit+GRADE_TOLERANCE_PCT, s, grade, "max_grade_pct", grade_limit)
    rows, cols = elevation.shape
    near_r, near_c = _cell(row), _cell(col)
    step_c, step_r = np.diff(col)*dx, np.diff(row)*dy
    heading = np.arctan2(np.r_[step_r, step_r[-1:]], np.r_[step_c, step_c[-1:]])
    side = np.zeros(len(row))
    for i in range(len(row)):
        r, c = near_r[i], near_c[i]
        if 0 <= r < rows and 0 <= c < cols and np.isfinite(z[i]):
            gx, gy = _slope(elevation, r, c, dx, dy)
            value = abs(-gx*math.sin(heading[i]) + gy*math.cos(heading[i]))*100
            side[i] = value if math.isfinite(value) else 0.
    side_limit = limits.max_side_slope_pct-margin
    violations += _runs(side > side_limit+GRADE_TOLERANCE_PCT, s, side, "max_side_slope_pct", side_limit)
    return sorted(violations, key=lambda v: v["from_m"])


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
    replay = dict.fromkeys(("weighted_distance_m","charged_ascent_m","charged_descent_m","charged_grade_exposure_m",
                            "road_walk_m","trail_walk_m","skid_walk_m","bush_walk_m"),0.)
    runs = []
    for number, piece in enumerate(pieces):
        meta = piece["metadata"]
        if len(piece["coordinates"]) < 2:
            continue
        elevation, blocked, source, lidar = piece["elevation"], piece["blocked"], piece.get("source"), piece.get("lidar")
        t = rasterio.Affine(*meta["transform"])
        pk = meta.get("grid_scale_factor", 1.)
        pdx, pdy = abs(t.a)/pk, abs(t.e)/pk
        pr, pc = _pixels(piece["coordinates"], meta)
        if piece.get("walk") is not None:
            heights, problem = _bilinear(elevation,blocked,pr,pc)
            if problem:
                return errors+[problem]
            local = []
            if not _walk_replay(piece["walk"],np.column_stack((pc*pdx,pr*pdy)),heights,replay,local):
                errors.append("blocked walking feature")
            if runs and local:
                seam = heights[0]-ends[-1][1]
                factor = max(runs[-1][2],local[0][2]) if runs[-1][0]==local[0][0] else 1.
                replay["charged_ascent_m"] += factor*max(0.,seam)
                replay["charged_descent_m"] += factor*max(0.,-seam)
            for run in local:
                if not runs or runs[-1] != run:
                    runs.append(run)
        row, col = _densify(pr, pc)
        z, problem = _bilinear(elevation, blocked, row, col)
        if problem:
            return errors + [f"piece {number+1}: {problem}" if len(pieces) > 1 else problem]
        ends.append((z[0], z[-1]))
        near_r, near_c = _cell(row), _cell(col)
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
    if runs and reported is not None:
        for key,value in replay.items():
            if not math.isclose(value,reported.get(key,-1),rel_tol=1e-5,abs_tol=.001):
                errors.append(f"walking replay mismatch for {key}")
        if runs != [(r["id"],r["surface"],r["elevation_factor"]) for r in reported.get("surface_segments",[])]:
            errors.append("walking feature provenance mismatch")
    if reported is not None and not math.isclose(measured, reported["distance_m"], rel_tol=DISTANCE_TOLERANCE, abs_tol=1e-3):
        errors.append(f"reported distance {reported['distance_m']:.1f} m differs from exported geometry {measured:.1f} m")
    return errors


def check_drive(edges, cost, settings, origin, ring):
    """Replay directed geometry and eligible travel independently of path selection."""
    from .settings import point_in_polygon
    distance = total = 0.
    prev = origin
    if not edges:
        return False
    for edge in edges:
        fid, surface, cls, _, stop, direction = edge.info
        raw = edge.source_props
        if str(raw.get("DIGITAL_ROAD_ATLAS_LINE_ID")) != fid:
            return False
        if (str(raw.get("ROAD_CLASS") or "unknown").strip().lower() != cls or
                str(raw.get("ROAD_SURFACE") or "unknown").strip().lower() != surface or
                str(raw.get("DIRECTION") or "").lower() != direction or
                str(raw.get("FEATURE_TYPE")).strip().lower() not in ("road","bridge") or
                str(raw.get("ACCESS","")).lower() in ("restricted","closed","private")):
            return False
        if fid in settings.road_blocked_ids or not np.allclose(prev,edge.points[0],rtol=0,atol=1e-6):
            return False
        if cls not in ("local","resource","collector","highway","arterial","unclassified","unknown"):
            return False
        if surface not in ("paved","loose","rough","unknown"):
            return False
        if surface == "rough" and not settings.allow_rough_roads:
            return False
        if (surface == "unknown" or cls in ("unknown","unclassified")) and not settings.allow_unknown_roads:
            return False
        a,b = edge.interval
        if not (0<=a<=1 and 0<=b<=1) or (direction=="forward" and a>=b) or (direction=="reverse" and b>=a):
            return False
        if ring and any(not point_in_polygon(x,y,ring) for x,y in edge.points):
            return False
        source = edge.source
        distances = np.r_[0.,np.cumsum(np.hypot(*np.diff(source,axis=0).T))]
        start,end = sorted((a*distances[-1],b*distances[-1]))
        interior = source[(distances>start+1e-7)&(distances<end-1e-7)]
        forward = edge.points if a<b else edge.points[::-1]
        if not np.array_equal(interior,forward[1:-1]):
            return False
        for position,pt in ((start,forward[0]),(end,forward[-1])):
            expected = [np.interp(position,distances,axis) for axis in source.T]
            tolerance = .500001 if min(position,distances[-1]-position)<1e-6 else 1e-6
            if math.dist(expected,pt)>tolerance:
                return False
        length = sum(math.dist(a,b) for a,b in zip(edge.points,edge.points[1:]))
        if not math.isclose(length,edge.length,abs_tol=1e-6):
            return False
        distance += length
        factor = {"collector":1., "arterial":1., "highway":1., "local":settings.road_local_factor}.get(cls,settings.road_resource_factor)
        total += length*factor*getattr(settings,"road_"+surface+"_rate")
        prev = edge.points[-1]
    total += max(0.,distance-settings.road_long_drive_threshold_km*1000)*settings.road_long_drive_rate
    return stop and cls != "highway" and distance<=1000*settings.road_max_drive_km and math.isclose(total,cost,abs_tol=1e-6)


def _walk_replay(index, points, heights, totals, runs):
    """Independent scalar replay over original export chords, before validator densification."""
    from .road_walking import HEADER, STRIDE, BIN
    data = index.data
    cols = int(data[10])
    for i,(a,b) in enumerate(zip(points,points[1:])):
        dx,dy = b-a
        d = math.hypot(dx,dy)
        if d < 1e-10:
            continue
        n = max(1,math.ceil(d/2-1e-7))
        dz = heights[i+1]-heights[i]
        for j in range(n):
            x,y = a+(b-a)*((j+.5)/n)
            key = HEADER+max(0,int(y//BIN))*cols+max(0,int(x//BIN))
            best = math.inf
            fid,surface,rate,elev = None,"bush",1.,1.
            for k in range(int(data[key]),int(data[key+1]),STRIDE):
                u,v,h,w,radius = data[k:k+5]
                length = math.hypot(h,w)
                projected = ((x-u)*h+(y-v)*w)/length
                if data[k+5] and (projected < -1e-8*length or projected > length*(1+1e-8)):
                    continue
                along = min(length,max(0.,projected))
                distance = math.hypot(x-u-along*h/length,y-v-along*w/length)**2
                if distance > radius**2+1e-7:
                    continue
                candidate = index.labels[int(data[k+7])]
                if not candidate[2]:
                    return False
                if abs(dx*h+dy*w) < math.sqrt(.75)*length*d:
                    continue
                if distance < best-1e-7 or (abs(distance-best)<=1e-7 and candidate[3:1:-1]>(elev,rate)):
                    fid,surface,rate,elev = candidate
                    best = distance
            kind = surface if surface in ("bush","trail","skid") else "road"
            if not runs or runs[-1][:2] != (fid,surface):
                runs.append((fid,surface,elev))
            totals[kind+"_walk_m"] += d/n
            totals["weighted_distance_m"] += d*rate/n
            totals["charged_ascent_m"] += max(dz,0)*elev/n
            totals["charged_descent_m"] += max(-dz,0)*elev/n
            totals["charged_grade_exposure_m"] += dz*dz*elev/(d*n)
    return True
