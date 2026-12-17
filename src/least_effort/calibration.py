"""Offline preference calibration for small georeferenced reference windows."""
import hashlib
import json
import math
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from . import validation
from .contract import TerrainGrid, EffortParams, OPEN

# One surface class per cell. Roughness is an additive surcharge per level-equivalent minute.
FACTORS = {"good_road": 1., "maintained_trail": 1.05, "rough_trail": 1.2, "abandoned_road": 1.25,
           "meadow": 1.3, "open_forest": 1.5, "logging_debris": 2., "dense_understory": 2.5,
           "talus": 3., "dense_alder": 4., "roughness": 0., "stream_min": 0.}
PRIOR = np.array(list(FACTORS.values()))


def track(path, grid):
    from pyproj import Transformer

    # Never concatenate across recording gaps or retain identifying metadata.
    xml = path.read_text(encoding="utf-8-sig")
    if "<!DOCTYPE" in xml:
        raise ValueError("GPX must not contain a document type")
    segments = ElementTree.fromstring(xml).findall(".//{*}trkseg")
    if len(segments) != 1:
        raise ValueError("expected a single continuous GPX segment")
    project = Transformer.from_crs("EPSG:4326", grid.crs, always_xy=True)
    points = [project.transform(float(p.attrib["lon"]), float(p.attrib["lat"]))
              for p in segments[0].findall("{*}trkpt")]
    if len(points) < 2 or any(not all(map(math.isfinite, p)) or
                              not validation._inside(grid, grid.cell(*p)) for p in points):
        raise ValueError("missing points or outside the reference window")
    if any(math.dist(a, b) > max(50, 3*grid.cell_m) for a, b in zip(points, points[1:])):
        raise ValueError("recording gap")
    return validation.cells_from_points(grid, points)


class Window:
    """Directed eight-neighbour graph. Feature vectors are independent of the fitted weights."""
    def __init__(self, grid, surface, roughness, streams, bridges, cells, params):
        if grid.directions != 8 or grid.movement_mask is not None:
            raise ValueError("reference windows require a uniform8 grid")
        if any(x.shape != grid.shape for x in (surface, roughness, streams, bridges)):
            raise ValueError("feature rasters must be aligned to the grid")
        if not (np.isin(surface, range(10)).all() and np.isfinite(roughness).all()
                and (roughness >= 0).all() and np.isin(streams, [0, 1]).all() and np.isin(bridges, [0, 1]).all()):
            raise ValueError("invalid surface, roughness, stream or bridge")
        if len(cells) < 2 or cells[0] == cells[-1]:
            raise ValueError("reference must connect distinct endpoints")
        if not validation.replay(grid, cells, params).feasible:
            raise ValueError("reference fails terrain replay")
        rows, cols = grid.shape
        self.n = rows*cols
        self.start, self.end = [r*cols+c for r, c in (cells[0], cells[-1])]
        edges, features = {}, []
        for r, c in np.ndindex(grid.shape):
            a = r, c
            if grid.mask[a] != OPEN or not np.isfinite(grid.elevation[a]):
                continue
            for dr, dc in sorted(validation.NEIGHBOURS):
                b = r+dr, c+dc
                if not validation._inside(grid, b) or grid.mask[b] != OPEN:
                    continue
                move = validation._cell_step(grid, a, b, params)
                if isinstance(move, str):
                    continue
                feature = np.zeros(len(PRIOR))
                for cell in (a, b):
                    base = move["effort_min"] / params.off_network_factor / 2
                    klass = int(surface[cell])
                    feature[klass] += base
                    if klass >= 4:
                        feature[-2] += base * roughness[cell]
                feature[-1] = int(streams[b] and not streams[a] and not bridges[b])
                edges[a, b] = len(features)
                features.append(feature)
        try:
            self.observed = np.sum([features[edges[a, b]] for a, b in zip(cells, cells[1:])], axis=0)
        except KeyError as exc:
            raise ValueError("reference includes unknown terrain") from exc
        self.features = np.asarray(features)
        self.indices = np.array([(r*cols+c, y*cols+x) for (r,c),(y,x) in edges]).T
        self.lookup = {tuple(edge): i for i, edge in enumerate(self.indices.T)}

    def optimum(self, weights):
        costs = self.features @ weights
        graph = csr_matrix((costs, self.indices), shape=(self.n, self.n))
        dist, prev = dijkstra(graph.T, indices=self.end, return_predecessors=True)
        value = float(dist[self.start])
        observed = float(self.observed @ weights)
        if value > observed and not math.isclose(value, observed, abs_tol=1e-9, rel_tol=1e-9):
            raise ValueError("optimum exceeds feasible reference")
        node = self.start
        total = np.zeros_like(weights)
        while node != self.end:
            nxt = int(prev[node])
            total += self.features[self.lookup[node, nxt]]
            node = nxt
        return total


def fit(samples):
    groups = sorted({g for g, _ in samples}, key=lambda g: hashlib.sha256(g.encode()).digest())
    if len(groups) < 2:
        raise ValueError("need at least two independent geographic groups")
    holdout = set(groups[:max(1, round(.3*len(groups)))])
    train = [w for g, w in samples if g not in holdout]

    def objective(weights):
        # Convex inverse shortest path loss with a subgradient from each current optimum.
        delta = np.mean([w.observed - w.optimum(weights) for w in train], axis=0)
        diff = weights - PRIOR
        return delta @ weights + .5*(diff @ diff), delta + diff

    solution = minimize(objective, PRIOR, jac=True, method="L-BFGS-B",
                        bounds=[(1, 1)] + [(1, 6)]*9 + [(0, 5), (0, 30)])
    # The loss has kinks where the best route changes, and L-BFGS-B can stop at one without converging. Its point
    # still counts when it lowers the loss; `converged` and `solver` report how the solver ended.
    prior_loss, loss = float(objective(PRIOR)[0]), float(objective(solution.x)[0])
    fitted = bool(solution.success) or loss < prior_loss
    weights = solution.x if fitted else PRIOR
    rows = []
    # The alternatives depend only on frozen prior/training parameters. A
    # reference tied with itself supplies no evidence of a preference.
    probes = [PRIOR, weights]
    for j in range(1, len(PRIOR)):
        for factor in (1.5, 3.):
            candidate = PRIOR.copy()
            candidate[j] = factor
            probes.append(candidate)
    for g, window in samples:
        before = window.optimum(PRIOR)
        after = window.optimum(weights)
        observed = float(window.observed @ weights)
        best = float(after @ weights)
        choices = {}
        if g in holdout:
            for probe in probes:
                alternative = window.optimum(probe)
                if not np.allclose(alternative, window.observed, rtol=1e-9, atol=1e-9):
                    choices[tuple(alternative.round(9))] = alternative
        def score(w):
            if not choices:
                return None
            gaps = [(alt - window.observed) @ w for alt in choices.values()]
            return sum(.5 if abs(gap) < 1e-9 else float(gap > 0.) for gap in gaps) / len(gaps)
        rows.append({"alternatives": len(choices), "preference": score(weights), "baseline_preference": score(PRIOR),
                     "held_out": g in holdout, "observed_min": observed, "optimal_min": best,
                     "baseline_gap_min": float((window.observed-before) @ PRIOR),
                     "agreement": math.isclose(observed, best, rel_tol=1e-9, abs_tol=1e-9)})
    held = [r for r in rows if r["held_out"]]
    # Cluster bootstrap avoids treating neighbouring hikes as independent observations.
    by_group = {}
    for (group, _), row in zip(samples, rows):
        if row["preference"] is not None:
            by_group.setdefault(group, []).append(row["preference"])
    means = [np.mean(values) for values in by_group.values()]
    interval = None
    if len(means) >= 2:
        rng = np.random.default_rng(0)
        resampled = rng.choice(means, size=(2000, len(means))).mean(axis=1)
        interval = np.quantile(resampled, [.025, .975]).tolist()
    return {"held_out_preference": float(np.mean(means)) if means else None,
            "preference_interval_95": interval, "preference_groups": len(means),
            "fitted": fitted, "loss": loss if fitted else prior_loss, "prior_loss": prior_loss,
            "converged": bool(solution.success), "solver": str(solution.message),
            "weights": dict(zip(FACTORS, weights.tolist())), "journeys": rows,
            "held_out_optimal_fraction": sum(r["agreement"] for r in held)/len(held),
            "held_out_count": len(held), "training_count": len(train),
            "below_evidence_target": len(samples) < 30}


def benchmark(manifest, output, config):
    from .benchmark import OUTPUT_ROOT, _atomic_json
    from .settings import Settings

    if not manifest:
        raise ValueError("--references requires a local JSON manifest of licensed GPX reference windows")
    path = Path(manifest)
    params = EffortParams.from_settings(Settings.from_ini(config))
    samples, seen, rejected = [], set(), []
    items = json.loads(path.read_text())
    if not isinstance(items, list):
        raise ValueError("expected a list of reference records")
    for i, item in enumerate(items):
        if not isinstance(item, dict) or not isinstance(item.get("sha256"), dict):
            raise ValueError(f"invalid reference {i}")
        if item.get("reuse_verified") is not True or not all(item.get(k) for k in ("group", "licence", "source", "attribution", "reuse_verified")):
            raise ValueError(f"reference {i} lacks provenance or reuse approval")
        files = {}
        for key in ("grid", "layers", "gpx"):
            if not isinstance(item.get(key), str) or not item["sha256"].get(key):
                raise ValueError(f"reference {i}: missing {key} path or fingerprint")
            file = path.parent / item[key]
            digest = hashlib.sha256(file.read_bytes()).hexdigest()
            if digest != item["sha256"][key]:
                raise ValueError(f"reference {i}: {key} fingerprint mismatch")
            if key == "gpx":
                if digest in seen:
                    raise ValueError("duplicate reference")
                seen.add(digest)
            files[key] = file
        try:
            grid = TerrainGrid.load(files["grid"])
            cells = track(files["gpx"], grid)
            with np.load(files["layers"], allow_pickle=False) as data:
                window = Window(grid, data["surface"], data["roughness"], data["streams"], data["bridges"],
                                cells, params)
            samples.append((item["group"], window))
        except Exception as exc:  # malformed data can fail anywhere in numpy, zipfile, pyproj or the parser
            rejected.append({"index": i, "reason": f"{type(exc).__name__}: {exc}"})
    if len({group for group, _ in samples}) >= 2:
        result = fit(samples)
    else:
        result = {"fitted": False, "converged": False, "reason": "need at least two independent geographic groups"}
    result.update(rejected=rejected, manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    root = Path(output or Path(OUTPUT_ROOT) / "calibration")
    root.mkdir(parents=True, exist_ok=True)
    _atomic_json(root / "summary.json", result)
    print(root.resolve())
    return int(not result["fitted"])
