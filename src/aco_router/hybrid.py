"""Sampled existing-path search with independently checked terrain connections."""
from collections import ChainMap, defaultdict
from dataclasses import dataclass, replace
import heapq
import itertools
import math
import time

import numpy as np
from scipy.spatial import cKDTree

from . import geodata, osm, road_walking, roads, validation
from .search import search
from .settings import point_in_polygon
from .terrain import InvalidRoute, bezier, straight, steep_sections

SPACING_M = 50.
END_CHOICES = 12
GAP_CHOICES = 4
MAX_ATTEMPTS = 8


@dataclass
class Edge:
    target: tuple
    distance: float
    source: str
    feature: str = ""
    tags: dict | None = None
    factor: float = 1.


class Network:
    def __init__(self, layer, atlas, meta, settings, terrain, cancelled):
        self.edges = defaultdict(list)
        self.points = {}
        self.completed = None
        self.ring = roads.domain(settings, meta)
        self.has_trails = False
        blocked = set(layer.get("blocked_nodes", []))
        obstacle_points = []
        features = layer.get("features", [])
        coordinates = [point for feature in features for point in feature["geometry"]["coordinates"]]
        projected = geodata.from_wgs84(coordinates, meta) if coordinates else []
        offset = 0
        for feature in features:
            if cancelled():
                return
            props = feature["properties"]
            tags = props["tags"]
            nodes = [("osm", node) for node in props["nodes"]]
            points = projected[offset:offset+len(nodes)]
            offset += len(nodes)
            obstacle_points.extend(point for node, point in zip(props["nodes"], points) if node in blocked)
            if not osm.permitted(tags):
                continue
            if tags["highway"] == "track" and terrain.walk is not None:
                # The atlas takes precedence when both sources trace the same road.
                if all(matches_road(terrain.walk.data, a, b) for a,b in zip(points,points[1:])):
                    continue
            used = self.add_line(nodes, points, feature["id"], "osm_trail", tags,
                                 settings.walk_trail_factor, blocked)
            self.has_trails |= used
        if not self.has_trails:
            return
        self.gap_terrain = terrain
        cells = {terrain.cell(point) for point in obstacle_points}
        if cells:
            mask = terrain.blocked.copy()
            for row, col in cells:
                if 0 <= row < mask.shape[0] and 0 <= col < mask.shape[1]:
                    mask[row,col] = True
            self.gap_terrain = terrain.with_blocked(mask)
        road_lines = road_walking.projected_lines(atlas, meta, settings) if settings.prefer_road_walking else ()
        for part, (props, points) in enumerate(road_lines):
            if cancelled():
                return
            policy = road_walking.policy(props, settings)
            if not policy or policy[0] in {"blocked", "trail", "skid"}:
                continue
            fid = str(props["DIGITAL_ROAD_ATLAS_LINE_ID"])
            # DRA road lines join at their endpoints, never at a geometric crossing.
            nodes = [("dra", fid, part, n) for n in range(len(points))]
            nodes[0], nodes[-1] = [("dra_end", *point) for point in points[[0, -1]]]
            self.add_line(nodes, points, fid, "dra_road", {}, policy[1], ())
        self.nodes = list(self.edges)
        self.tree = cKDTree([self.points[node] for node in self.nodes])
        self.tips = [node for node in self.nodes if len({edge.target for edge in self.edges[node]}) <= 1]
        components = {}
        self.incoming = defaultdict(list)
        for node, edges in self.edges.items():
            for edge in edges:
                self.incoming[edge.target].append((node, edge))
        for node in self.nodes:
            if node in components:
                continue
            pending = [node]
            components[node] = node
            while pending:
                here = pending.pop()
                incoming = (source for source, _ in self.incoming[here])
                outgoing = (edge.target for edge in self.edges[here])
                for other in itertools.chain(incoming, outgoing):
                    if other not in components:
                        components[other] = node
                        pending.append(other)
        self.gaps = defaultdict(dict)
        if len({components[node] for node in self.tips})>1:
            self.find_gaps(components, cancelled)
        if cancelled():
            return
        self.completed = True

    def find_gaps(self, components, cancelled):
        tree = cKDTree([self.points[node] for node in self.tips])
        for node in self.tips:
            if cancelled():
                return
            for count in (24, 96):
                distances, indices = tree.query(self.points[node], k=min(count,len(self.tips)))
                candidates = [(float(d), self.tips[int(i)]) for d,i in zip(distances,indices)
                              if components[self.tips[int(i)]] != components[node]]
                if len(candidates)>=GAP_CHOICES:
                    break
            for distance, other in candidates[:GAP_CHOICES]:
                if distance < .05:
                    # Distinct OSM nodes at the same position can represent different levels.
                    if node[0]==other[0] or not self.gap_terrain.valid_cell(*self.gap_terrain.cell(self.points[node])):
                        continue
                self.gaps[node][other] = Edge(other, distance, "terrain")
                self.gaps[other][node] = Edge(node, distance, "terrain")

    def terminal_edges(self, point, points, splits):
        distances, indices = self.tree.query(point, k=min(END_CHOICES, len(self.nodes)))
        nearby = [(float(d), self.nodes[int(i)]) for d,i in
                  zip(np.atleast_1d(distances), np.atleast_1d(indices))]
        projections = []
        seen = set()
        for _, node in nearby:
            incident = [(node, e) for e in self.edges[node]] + self.incoming[node]
            for first, edge in incident:
                last = edge.target
                pair = frozenset((first, last))
                if pair in seen:
                    continue
                seen.add(pair)
                a, b = self.points[first], self.points[last]
                u = b-a
                fraction = float(np.dot(point-a,u)/np.dot(u,u))
                if 1e-7 < fraction < 1-1e-7:
                    foot = a+fraction*u
                    projections.append((float(np.linalg.norm(point-foot)), pair, foot))
        for distance, pair, foot in sorted(projections, key=lambda item: item[0])[:GAP_CHOICES]:
            key = next((node for node in splits[pair] if np.linalg.norm(points[node]-foot)<1e-5), None)
            if key is None:
                key = ("projection", len(points.maps[0]))
                points[key] = foot
                splits[pair].append(key)
            nearby.append((distance, key))
        return nearby

    def inside(self, a, b):
        if not self.ring:
            return True
        points = np.array([a, b])
        if not all(point_in_polygon(*p, self.ring) for p in points):
            return False
        distance = float(np.linalg.norm(points[1]-points[0]))
        return not roads.cuts(points, np.array([0., distance]), self.ring)

    def add_line(self, nodes, points, fid, source, tags, factor, blocked):
        direction = tags.get("oneway:foot")
        added = False
        for index, (a, b) in enumerate(zip(points, points[1:])):
            first, last = nodes[index:index+2]
            if first[-1] in blocked or last[-1] in blocked or not self.inside(a, b):
                continue
            delta = b-a
            distance = float(np.linalg.norm(delta))
            if distance < 1e-6:
                continue
            steps = math.ceil(distance/SPACING_M)
            keys = [first, *((source, fid, index, step) for step in range(1, steps)), last]
            for step, key in enumerate(keys):
                self.points[key] = a+delta*(step/steps)
                self.edges[key]  # Include sinks of one-way paths in the spatial index.
            for u, v in zip(keys, keys[1:]):
                if direction != "-1":
                    self.edges[u].append(Edge(v, distance/steps, source, fid, tags, factor))
                if direction not in ("yes", "1", "true"):
                    self.edges[v].append(Edge(u, distance/steps, source, fid, tags, factor))
            added = True
        return added

    def path(self, origin, destination, banned, cancelled):
        start, end = ("start",), ("end",)
        points = ChainMap({start: origin, end: destination}, self.points)
        arrivals = {}
        splits = defaultdict(list)
        terminals = [self.terminal_edges(point, points, splits) for point in (origin, destination)]
        replacements, added = {}, defaultdict(list)
        for pair, nodes in splits.items():
            for first in pair:
                for edge in self.edges[first]:
                    if edge.target not in pair:
                        continue
                    ordered = sorted(nodes, key=lambda node: np.linalg.norm(points[node]-points[first]))
                    chain = [first, *ordered, edge.target]
                    for a,b in zip(chain, chain[1:]):
                        distance = float(np.linalg.norm(points[a]-points[b]))
                        added[a].append(replace(edge, target=b, distance=distance))
                    replacements[first, edge.target, edge.feature] = True
        for distance, node in terminals[1]:
            arrivals[node] = Edge(end, distance, "terrain")
        departures = [Edge(node, distance, "terrain") for distance, node in terminals[0]]
        uid = itertools.count()
        heap, scores, parents = [(0., next(uid), start)], {start: 0.}, {}
        while heap and not cancelled():
            score, _, node = heapq.heappop(heap)
            if score != scores[node]:
                continue
            if node == end:
                path = []
                while node != start:
                    previous, edge = parents[node]
                    path.append((previous, edge))
                    node = previous
                return points, path[::-1]
            edges = departures if node == start else [
                e for e in self.edges.get(node, ()) if (node,e.target,e.feature) not in replacements]+added[node]
            if node in arrivals:
                edges.append(arrivals[node])
            edges = [*edges, *self.gaps.get(node, {}).values()]
            for edge in edges:
                if (node, edge.target, edge.feature) in banned:
                    continue
                cost = score + edge.distance*edge.factor
                if cost < scores.get(edge.target, math.inf):
                    scores[edge.target] = cost
                    parents[edge.target] = node, edge
                    heapq.heappush(heap, (cost, next(uid), edge.target))
        return points, []


def measure_strict(terrain, meta, settings, start, goal, segments):
    from .planner import Piece, describe_route
    segment_start = (start[1]/terrain.dy, start[0]/terrain.dx)
    segment_goal = (goal[1]/terrain.dy, goal[0]/terrain.dx)
    (lon1, lat1), (lon2, lat2) = geodata.to_wgs84([start, goal], meta)
    check = replace(settings, start_lat=lat1, start_lon=lon1, end_lat=lat2, end_lon=lon2)
    try:
        route = describe_route(Piece(terrain, meta, segment_start, segment_goal, segments,
                                     resolution_m=settings.resolution_m), check)
    except InvalidRoute:
        return None
    return route if route["validated"] else None


def matches_road(index, a, b):
    dx, dy = b-a
    for fraction in (.1, .5, .9):
        x,y = a+fraction*(b-a)
        _, _, label = road_walking.match(index,x,y,dx,dy)
        if label < 0:
            return False
    return True


def gap(terrain, meta, settings, start, goal, cancelled, deadline):
    """Compare a checked straight connector with the terrain lattice when it can improve it."""
    spacing = min(terrain.dx, terrain.dy)/4
    direct = measure_strict(terrain, meta, settings, start, goal, [straight(start, goal, spacing)])
    minimum = terrain.walk.minimum if terrain.walk else 1.
    if direct is not None and direct["cost"] <= minimum*np.linalg.norm(goal-start)+1e-7:
        return direct
    a, b = terrain.cell(start), terrain.cell(goal)
    if not terrain.valid_cell(*a) or not terrain.valid_cell(*b) or a == b or cancelled():
        return direct
    seconds = deadline-time.monotonic()
    if seconds <= 0:
        return direct
    found = search(terrain, a, b, settings.constraints, settings.weights,
                   construction=settings.construction, time_limit_s=seconds,
                   memory_limit_mb=settings.memory_limit_mb, cancelled=cancelled)
    if not found.segments:
        return direct
    source = found.segments
    trim = min(3, len(source)-1)
    for left in range(trim+1):
        for right in range(min(trim, len(source)-1-left)+1):
            head, tail = source[left], source[len(source)-1-right]
            segments = source[left:len(source)-right]
            begin, finish = head.points[0], tail.points[-1]
            if np.linalg.norm(begin-start) > 1e-6:
                angle = math.atan2(*(begin-start)[::-1])
                connector = (bezier(start, begin, angle, head.headings[0], spacing)
                             if settings.construction else straight(start, begin, spacing))
                segments = [connector, *segments]
            if np.linalg.norm(goal-finish) > 1e-6:
                angle = math.atan2(*(goal-finish)[::-1])
                connector = (bezier(finish, goal, tail.headings[-1], angle, spacing)
                             if settings.construction else straight(finish, goal, spacing))
                segments = [*segments, connector]
            checked = measure_strict(terrain, meta, settings, start, goal, segments)
            if checked is not None and (direct is None or checked["cost"] < direct["cost"]):
                return checked
    return direct


def mapped(terrain, meta, settings, nodes, protected, factor):
    """Measure ground beneath the mapped path. Bridge and tunnel grades are unknown."""
    points = np.vstack([straight(a, b, min(2., terrain.dx/4, terrain.dy/4)).points[:-1]
                        for a, b in zip(nodes, nodes[1:])]+[nodes[-1:]])
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    if terrain.walk is not None and any(label[2]==0 for label in terrain.walk.labels):
        delta = np.diff(points, axis=0)
        for (x,y),(dx,dy) in zip((points[:-1]+points[1:])/2,delta):
            if road_walking.match(terrain.walk.data,x,y,dx,dy)[0]==0.:
                return None
    cells = np.floor(points/[terrain.dx,terrain.dy]+.5).astype(int)
    cols, rows = cells.T
    if (rows.min()<0 or cols.min()<0 or rows.max()>=terrain.elevation.shape[0] or cols.max()>=terrain.elevation.shape[1]):
        return None
    heights = np.full(len(points), np.nan)
    if not protected:
        if np.any(terrain.blocked[rows,cols] & np.isfinite(terrain.elevation[rows,cols])):
            return None
        try:
            heights, _, _ = terrain.sample(points)
        except InvalidRoute:
            for i,point in enumerate(points):
                try:
                    heights[i] = terrain.sample([point])[0][0]
                except InvalidRoute:
                    continue
    rises = np.diff(heights)
    grades = np.abs(rises)/steps
    known = np.isfinite(grades)
    absolute = np.nan_to_num(grades)
    climb = np.nan_to_num(rises)
    constraints = settings.constraints
    worst = float(absolute.max(initial=0.)*100)
    side = np.zeros(len(steps))
    delta = np.diff(points, axis=0)/steps[:, None]
    for i, point in enumerate((points[1:]+points[:-1])/2):
        r, c = terrain.cell(point)
        slope = terrain.gx[r,c]*delta[i,1]-terrain.gy[r,c]*delta[i,0]
        if known[i] and np.isfinite(slope):
            side[i] = abs(slope)
    steep = steep_sections(steps, absolute, constraints)
    limits = []
    if worst > constraints.max_grade_pct:
        limits.append(f"mapped trail grade {worst:.1f}% exceeds {constraints.max_grade_pct:g}%")
    if side.max(initial=0.)*100 > constraints.max_side_slope_pct:
        limits.append("mapped trail exceeds the profile side-slope limit")
    if any(item["length_m"] > constraints.max_steep_m for item in steep):
        limits.append("mapped trail exceeds the profile sustained-grade limit")
    vectors = np.diff(nodes, axis=0)
    angles = np.arctan2(vectors[:,1], vectors[:,0])
    turns = np.abs((np.diff(angles)+math.pi)%(2*math.pi)-math.pi)
    lengths = np.linalg.norm(vectors, axis=1)
    radii = np.divide(np.linalg.norm(vectors[:-1]+vectors[1:], axis=1), 2*np.sin(turns),
                      out=np.full(len(turns), np.inf), where=(turns > 1e-7) & (turns < math.pi-1e-7))
    if np.any(radii < constraints.min_turn_radius_m) or np.any(turns >= math.pi-1e-7):
        limits.append("mapped trail exceeds the profile turning limit")
    distance = float(steps.sum())
    metrics = dict(distance_m=distance, weighted_distance_m=distance*factor,
                   ascent_m=float(np.maximum(climb, 0.).sum()), descent_m=float(np.maximum(-climb, 0.).sum()),
                   grade_exposure_m=float(np.dot(absolute**2, steps)), side_exposure_m=float(np.dot(side**2, steps)),
                   max_grade_pct=worst, max_side_slope_pct=float(side.max(initial=0.)*100),
                   max_steep_m=max((item["length_m"] for item in steep), default=0.),
                   min_turn_radius_m=float(radii.min()) if np.isfinite(radii).any() else None,
                   curvature_rad=float(turns.sum()), stream_crossings=0, steep_sections=steep,
                   elevation_unknown_m=float(steps[~known].sum()),
                   profile=[[float(d), float(z) if np.isfinite(z) else None, float(g)*100 if ok else None]
                            for d, z, g, ok in zip(np.r_[0., steps.cumsum()], heights,
                                                   np.r_[0., absolute], np.r_[True, known])])
    return dict(coordinates=geodata.to_wgs84(points, meta), metrics=metrics, crossings=[], warnings=limits)


def assemble(parts, network, meta, settings):
    from .planner import ADDITIVE, cost_terms
    coordinates, sections, crossings = [], [], []
    metrics = dict.fromkeys(ADDITIVE + ("weighted_distance_m", "elevation_unknown_m",
                                       "charged_ascent_m", "charged_descent_m", "charged_grade_exposure_m"), 0.)
    metrics.update(profile=[], steep_sections=[], max_grade_pct=0., max_side_slope_pct=0.,
                   max_steep_m=0., min_turn_radius_m=None, self_crossings=0)
    for source, feature, part in parts:
        values = part["metrics"]
        distance = metrics["distance_m"]
        route_points = part["coordinates"]
        if coordinates and not np.allclose(coordinates[-1], route_points[0], atol=1e-9, rtol=0.):
            return None
        drop = 1 if coordinates else 0
        coordinates.extend(route_points[drop:])
        metrics["profile"].extend([d+distance, z, g] for d, z, g in values["profile"][drop:])
        for key in ADDITIVE + ("elevation_unknown_m",):
            metrics[key] += values.get(key, 0.)
        metrics["weighted_distance_m"] += values.get("weighted_distance_m", values["distance_m"])
        for key in ("ascent_m", "descent_m", "grade_exposure_m"):
            metrics["charged_"+key] += values.get("charged_"+key, values[key])
        for key in ("max_grade_pct", "max_side_slope_pct", "max_steep_m"):
            metrics[key] = max(metrics[key], values[key])
        radius = values.get("min_turn_radius_m")
        if radius is not None:
            prior = metrics["min_turn_radius_m"]
            metrics["min_turn_radius_m"] = min(prior, radius) if prior is not None else radius
        metrics["steep_sections"].extend({**item, "start_m": item["start_m"]+distance,
                                          "end_m": item["end_m"]+distance}
                                         for item in values["steep_sections"])
        crossings.extend(part["crossings"])
        warnings = list(part.get("warnings", []))
        if values.get("elevation_unknown_m"):
            warnings.append(f"{values['elevation_unknown_m']:.0f} m of trail elevation could not be measured")
        sections.append(dict(source=source, feature_id=feature or None, from_m=distance,
                             to_m=metrics["distance_m"], warnings=warnings, end_index=len(coordinates)-1))
    local = geodata.from_wgs84(coordinates, meta)
    if validation._self_touches(*local.T) or (network.ring and
            not all(network.inside(a,b) for a,b in zip(local, local[1:]))):
        return None
    radius = settings.constraints.min_turn_radius_m
    if radius:
        for before, after in zip(sections, sections[1:]):
            i = before["end_index"]
            u, v = local[i]-local[i-1], local[i+1]-local[i]
            area = abs(u[0]*v[1]-u[1]*v[0])
            if area <= 1e-9*np.linalg.norm(u)*np.linalg.norm(v):
                continue
            at_join = np.linalg.norm(u)*np.linalg.norm(v)*np.linalg.norm(u+v)/(2*area)
            if at_join < radius*(1-validation.RADIUS_TOLERANCE):
                mapped_section = next((item for item in (before, after) if item["source"]=="osm_trail"), None)
                if mapped_section is None:
                    return None
                mapped_section["warnings"].append("a junction with the mapped trail exceeds the profile turning limit")
    for section in sections:
        section.pop("end_index")
    terms = cost_terms(metrics, settings.weights)
    return dict(id=geodata.cache_key(coordinates)[:12], status="valid", profile=settings.profile,
                optimal=False, validated=True, coordinates=coordinates, crossings=crossings,
                self_crossings=[], metrics=metrics, cost_terms=terms, cost=sum(terms.values()),
                pieces=[], walk_sections=sections, corridor_id=None)


def route(network, terrain, meta, settings, origin, destination, cancelled, *, report=None):
    if not network.completed:
        return None
    deadline = time.monotonic()+min(60., settings.time_limit_s)
    done = lambda: cancelled() or time.monotonic() >= deadline
    banned, measured = set(), {}
    report = {} if report is None else report
    report.update(search="sampled_no_route", attempts=0)
    spacing = min(terrain.dx, terrain.dy)/4

    def measure(edge, nodes):
        if edge.source == "terrain":
            return gap(network.gap_terrain, meta, settings, nodes[0], nodes[-1], done, deadline)
        if edge.source == "osm_trail":
            protected = any(edge.tags.get(tag, "no") not in ("no", "") for tag in ("bridge", "tunnel"))
            return mapped(terrain, meta, settings, nodes, protected, edge.factor)
        segments = [straight(a, b, spacing) for a, b in zip(nodes, nodes[1:])]
        return measure_strict(terrain, meta, settings, nodes[0], nodes[-1], segments)

    for _ in range(MAX_ATTEMPTS):
        points, edges = network.path(origin, destination, banned, done)
        if done():
            break
        if not any(edge.source == "osm_trail" for _, edge in edges):
            return None
        report["attempts"] += 1
        parts = []
        for _, group in itertools.groupby(edges, key=lambda item: (item[1].source, item[1].feature)):
            if done():
                break
            items = list(group)
            first, edge = items[0]
            key = tuple((node, item.target, item.feature) for node, item in items)
            nodes = np.asarray([points[first], *[points[item.target] for _, item in items]])
            if len(nodes) == 2 and np.linalg.norm(nodes[1]-nodes[0]) < 1e-6:
                continue  # The requested endpoint is already on the mapped way.
            if key not in measured:
                measured[key] = measure(edge, nodes)
            if measured[key]:
                parts.append((edge.source, edge.feature, measured[key]))
                continue
            # Locate the failed mapped edge so a longer way can still be joined midway.
            failed = key[0]
            if edge.source != "terrain" and len(items) > 1:
                failed = next((item for item, a, b in zip(key, nodes, nodes[1:])
                               if not measure(edge, np.array([a,b]))), failed)
            banned.add(failed)
            break
        else:
            combined = assemble(parts, network, meta, settings) if parts else None
            if combined:
                report["search"] = "valid"
                return combined
            for node, edge in edges:
                if edge.source == "terrain" and edge.distance > 1e-6:
                    banned.add((node, edge.target, edge.feature))
                    break
            else:
                return None
    if done():
        report["search"] = "interrupted" if cancelled() else "time_limit"
    return None

