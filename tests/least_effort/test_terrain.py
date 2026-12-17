import math

import numpy as np
import pytest

import reference
from least_effort import engine, validation
from least_effort.contract import BARRIER, UNKNOWN, EffortParams, TerrainGrid
from least_effort.settings import Settings


def grid16():
    return TerrainGrid(np.zeros((6, 7)), np.zeros((6, 7)), 10, 0, 60, "EPSG:3005", 16)


PARAMS = EffortParams.from_settings(Settings())


@pytest.mark.parametrize("directions", [8, 16])
def test_diagonal_grade_diagnostic(directions):
    from benchmarks.least_effort.terrain_diagnostics import revised_leg, violations

    grid = grid16()
    grid.directions = directions
    a, b = (1, 1), (2, 2)
    grid.elevation[b] = -6
    grid.elevation[1, 2] = -3
    points = [grid.centre(*a), grid.centre(*b)]
    assert validation.replay(grid, [a, b], PARAMS).feasible
    issues = list(violations(grid, points, PARAMS))
    assert len(issues) == 1 and issues[0]["endpoints_pass"]
    assert issues[0]["downhill"] > PARAMS.max_downhill_grade
    revised = revised_leg(grid, points, PARAMS, issues)
    assert len(points) == 2 and len(revised) == 3
    assert validation.replay_line(grid, revised, PARAMS, grid.cell_m / 2).feasible
    fine = TerrainGrid(np.zeros((12, 14)), np.zeros((12, 14)), 5, 0, 60, grid.crs)
    fine.elevation[2:4, 4:6] = -10
    assert not validation.replay_line(fine, revised, PARAMS, fine.cell_m / 2).feasible
    assert issues[0]["detour"]["cells"] == [a, (1, 2), b]
    grid.elevation[1, 2] = 0
    issues = list(violations(grid, points, PARAMS))
    assert revised_leg(grid, points, PARAMS, issues) == points
    assert not validation.replay_line(grid, points, PARAMS, grid.cell_m / 2).feasible
    assert issues[0]["detour"] is None


def test_long_profile(tmp_path):
    grid = grid16()
    a, b = (1, 1), (2, 3)
    grid.save(tmp_path / "grid.npz")
    assert TerrainGrid.load(tmp_path / "grid.npz").directions == 16
    for cell in [(1, 2), (2, 2)]:
        grid.mask[cell] = BARRIER
        assert not validation.replay(grid, [a, b], PARAMS).feasible
        grid.mask[cell] = UNKNOWN
        assert validation.replay(grid, [a, b], PARAMS).unknown_cells == 1
        grid.mask[cell] = 0
        for height in (math.nan, 100):
            grid.elevation[cell] = height
            assert not validation.replay(grid, [a, b], PARAMS).feasible
        grid.elevation[cell] = 0


@pytest.mark.skipif(not engine.available(), reason="native extension required")
@pytest.mark.parametrize("seed", range(12))
def test_uniform16_j0(seed):
    grid = grid16()
    rng = np.random.default_rng(seed)
    grid.elevation[:] = rng.normal(0, 1.5, grid.shape)
    grid.mask[rng.random(grid.shape) < .15] = BARRIER
    source, target = (0, 0), (5, 6)
    grid.mask[source] = grid.mask[target] = 0
    for a, b in [(source, target), (target, source)]:
        cost, path = reference.walk(grid, PARAMS, a, b)
        result = engine.walk(grid, PARAMS, a, b, fixed_area=True)
        if not path:
            assert result.status == "infeasible"
            continue
        assert result.effort_min == pytest.approx(cost, rel=1e-9)
        replay = validation.replay(grid, result.stats["cells"], PARAMS)
        assert replay.feasible
        assert replay.effort_min == pytest.approx(cost, rel=1e-9)
        assert replay.length_m == pytest.approx(sum(leg.length_m for leg in result.legs))


@pytest.mark.skipif(not engine.available(), reason="native extension required")
def test_flat_direction_bias_and_intermediate_coverage():
    grid = grid16()
    grid.mask[1, 2] = UNKNOWN
    a, b = (1, 1), (2, 3)
    result = engine.walk(grid, PARAMS, a, b, fixed_area=True)
    assert result.stats["cells"] == [a, b]
    assert result.coverage["unknown_cells_on_path"] == 1
    assert result.status == "incomplete_coverage"
    grid.directions = 8
    baseline = engine.walk(grid, PARAMS, a, b, fixed_area=True)
    assert result.effort_min < baseline.effort_min


@pytest.mark.parametrize("variant", ["summary8", "summary16", "quadtree16", "quadtree20"])
def test_adaptive(variant):
    from least_effort.adaptive import SPACING, partition, reduce_grid

    grid = TerrainGrid(np.zeros((23, 27)), np.zeros((23, 27)), SPACING[variant], 0, 80, "EPSG:3005",
                       16 if variant == "summary16" else 8)
    grid.mask[:, 10] = BARRIER
    grid.mask[11, 10] = 0
    grid.elevation[8, 8] = 100
    a, b = (3, 3), (19, 23)
    size = partition(grid, variant, [a, b])
    assert size[a] == size[b] == size[8, 8] == 1
    if variant.startswith("quadtree"):
        for m in (size, size.T):
            assert np.all(m[1:] <= 2*m[:-1]) and np.all(m[:-1] <= 2*m[1:])
    reduced, stats = reduce_grid(grid, variant, [a, b])
    assert stats["inactive"] > 0
    assert reduced.movement[a] == reduced.movement[b] == 0
    if engine.available():
        cost, states = reference.walk(reduced, PARAMS, a, b)
        result = engine.walk(reduced, PARAMS, a, b, fixed_area=True)
        assert result.status == "optimal"
        assert result.effort_min == pytest.approx(cost, rel=1e-9)
        assert validation.replay(grid, result.stats["cells"], PARAMS).feasible
        assert (11, 10) in states


def test_calibration_streams_and_holdout():
    from least_effort.calibration import Window, fit

    grid = grid16()
    grid.directions = 8
    surface = np.full(grid.shape, 5)
    roughness = np.zeros(grid.shape)
    wet = np.zeros(grid.shape)
    wet[:, 2:5] = 1
    path = [(2, c) for c in range(7)]
    plain = Window(grid, surface, roughness, wet, np.zeros_like(wet), path, PARAMS)
    bridge = Window(grid, surface, roughness, wet, wet, path, PARAMS)
    assert plain.observed[-1] == 1
    assert bridge.observed[-1] == 0
    with pytest.raises(ValueError, match="geographic"):
        fit([("a", plain), ("a", bridge)])
    result = fit([("a", plain), ("b", bridge)])
    assert result["converged"] and result["below_evidence_target"]
    assert result["held_out_count"] == 1
    assert result["held_out_optimal_fraction"] == 1


def test_calibration_keeps_an_improved_fit_the_solver_gave_up_on():
    from least_effort.calibration import PRIOR, Window, fit

    stopped = 0
    for seed in (2, 26, 44):  # the fit sits where two routes tie: L-BFGS-B's line search ends abnormally there
        samples = []
        for group in range(4):
            grid = TerrainGrid(np.zeros((8, 8)), np.zeros((8, 8)), 10, 0, 80, "EPSG:3005")
            surface = np.random.default_rng([seed, group]).integers(4, 10, grid.shape)
            zero = np.zeros(grid.shape)
            samples.append((str(group), Window(grid, surface, zero, zero, zero, [(i, i) for i in range(8)], PARAMS)))
        result = fit(samples)
        assert result["fitted"] and result["loss"] < result["prior_loss"]
        assert not np.allclose(list(result["weights"].values()), PRIOR)
        stopped += not result["converged"]
    assert stopped  # else these seeds no longer reproduce the early stop


def test_vegetation_licence_budget_and_resume(tmp_path):
    import json
    from least_effort.vegetation import CATALOGUE, LAYER, acquire

    class Response:
        def __init__(self, data):
            self.data = data

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def raise_for_status(self):
            pass

        def iter_content(self, size):
            yield json.dumps(self.data).encode()

    class Client:
        licence = "restricted"
        pages = 0

        def get(self, url, params, **kwargs):
            if url == CATALOGUE:
                return Response({"result": {"license_title": self.licence, "license_url": "test",
                                            "title": "VRI", "metadata_modified": "2026"}})
            if url == LAYER:
                return Response({"description": "VEG_COMP_LYR_R1_POLY"})
            if "returnIdsOnly" in params:
                return Response({"objectIds": [1]})
            self.pages += 1
            return Response({"features": [{"properties": {"OBJECTID": 1}}]})

    client = Client()
    bounds = [-118, 49, -117, 50]
    with pytest.raises(ValueError, match="licence"):
        acquire(bounds, tmp_path, 1024, client)
    client.licence = "Open Government Licence - British Columbia"
    with pytest.raises(ValueError, match="budget"):
        acquire(bounds, tmp_path, 5, client)
    root = acquire(bounds, tmp_path, 1024, client)
    assert acquire(bounds, tmp_path, 1024, client) == root
    assert client.pages == 1


def test_gpx_orientation_and_breaks(tmp_path):
    from least_effort.calibration import track
    from pyproj import Transformer

    path = tmp_path / "trip.gpx"
    grid = TerrainGrid(np.zeros((4, 4)), np.zeros((4, 4)), 10, 1200000, 500000, "EPSG:3005")
    ll = Transformer.from_crs(grid.crs, "EPSG:4326", always_xy=True)
    points = [ll.transform(*grid.centre(*cell)) for cell in ((3, 3), (0, 0))]
    segment = "<trkseg>" + "".join(f'<trkpt lon="{x}" lat="{y}"/>' for x, y in points) + "</trkseg>"
    path.write_text(f"<gpx><trk>{segment}</trk></gpx>")
    assert track(path, grid) == [(3, 3), (2, 2), (1, 1), (0, 0)]
    path.write_text(f"<gpx><trk>{segment}{segment}</trk></gpx>")
    with pytest.raises(ValueError, match="continuous"):
        track(path, grid)


@pytest.mark.skipif(not engine.available(), reason="native extension required")
def test_long_step_interior_native():
    grid = grid16()
    a, b = (1, 1), (2, 3)
    for cell in [(1, 2), (2, 2)]:
        for height, mask in [(0, BARRIER), (math.nan, 0), (80, 0)]:
            grid.elevation[cell], grid.mask[cell] = height, mask
            result = engine.walk(grid, PARAMS, a, b, fixed_area=True)
            assert result.stats["cells"] != [a, b]
            assert result.effort_min == pytest.approx(reference.walk(grid, PARAMS, a, b)[0])
        grid.elevation[cell], grid.mask[cell] = 0, 0


@pytest.mark.skipif(not engine.available(), reason="native extension required")
def test_second_ring_can_be_reached_from_outside():
    grid = grid16()
    a, b = (1, 2), (1, 4)
    # Outer cells cannot be stood on at the local grade, but a long step
    # could still arrive from an unsurveyed cell beyond the first row.
    grid.elevation[0, :] = 100
    probe_states, _, _ = engine.edge_states(grid, None)
    assert grid.shape[1] + 2 in probe_states
    result = engine.walk(grid, PARAMS, a, b)
    assert result.coverage["grid_edge"] is True
    assert result.coverage["grid_edge"] == reference.coverage(grid, PARAMS, a, b)["grid_edge"]
    grid.directions = 8
    assert grid.shape[1] + 2 not in engine.edge_states(grid, None)[0]


def test_balanced_partition_and_cover_boundaries():
    from least_effort.adaptive import partition
    grid = TerrainGrid(np.zeros((33, 41)), np.zeros((33, 41)), 2, 0, 80, "EPSG:3005")
    cover = np.zeros(grid.shape, dtype=np.uint16)
    cover[:, 7:] = 1
    sizes = partition(grid, "quadtree16", vegetation=cover)
    assert (sizes[:, 6:8] == 1).all()
    for m in (sizes, sizes.T):
        assert np.all(m[1:] <= 2*m[:-1]) and np.all(m[:-1] <= 2*m[1:])


@pytest.mark.skipif(not engine.available(), reason="native extension required")
def test_profile_reversed_all_bearings():
    from least_effort.validation import EXTENDED, NEIGHBOURS
    grid = grid16()
    a = 2, 3
    rows, cols = np.indices(grid.shape)
    grid.elevation[:] = .15*rows + .2*cols + .025*rows*cols
    for dr, dc in sorted(EXTENDED - NEIGHBOURS):
        b = a[0]+dr, a[1]+dc
        for u, v in ((a,b), (b,a)):
            result = engine.walk(grid, PARAMS, u, v, fixed_area=True)
            assert result.stats["states"] == [u, v]
            checked = validation.replay(grid, [u, v], PARAMS)
            assert result.effort_min == pytest.approx(checked.effort_min, rel=1e-9)


def test_balance_holds_after_a_late_split():
    from least_effort.adaptive import partition
    grid = TerrainGrid(np.zeros((16, 16)), np.zeros((16, 16)), 2, 0, 32, "EPSG:3005")
    grid.mask[8, 7] = BARRIER  # its fine cells split a 4-cell leaf beside the top-right 8-cell leaf last
    sizes = partition(grid, "quadtree16")
    for m in (sizes, sizes.T):
        assert np.all(m[1:] <= 2*m[:-1]) and np.all(m[:-1] <= 2*m[1:])


def test_leaf_diagonals_can_be_walked():
    from least_effort.adaptive import reduce_grid
    grid = TerrainGrid(np.zeros((8, 8)), np.zeros((8, 8)), 2, 0, 16, "EPSG:3005")
    reduced, stats = reduce_grid(grid, "quadtree16", [])
    assert stats["leaves"]["16.0"] == 1 and stats["inactive"] > 0
    for cells in ([(i, i) for i in range(8)], [(i, 7-i) for i in range(8)]):
        assert validation.replay(reduced, cells, PARAMS).feasible
        if engine.available():
            result = engine.walk(reduced, PARAMS, cells[0], cells[-1], fixed_area=True)
            assert result.stats["cells"] == cells
            assert result.effort_min == pytest.approx(reference.walk(reduced, PARAMS, cells[0], cells[-1])[0], rel=1e-9)
    # A cell the reduction leaves out cannot be stood on, and a real barrier still closes its corner.
    assert not validation.replay(reduced, [(1, 1), (1, 2)], PARAMS).feasible
    reduced.movement_mask[1, 2] = BARRIER
    assert not validation.replay(reduced, [(1, 1), (2, 2)], PARAMS).feasible
    if engine.available():
        assert engine.walk(reduced, PARAMS, (0, 0), (7, 7), fixed_area=True).stats["cells"] != [(i, i) for i in range(8)]


def test_diagnostics_skip_the_parking_point(tmp_path):
    import json
    from benchmarks.least_effort.terrain_diagnostics import diagnose
    from pyproj import Transformer

    grid = TerrainGrid(np.zeros((6, 7)), np.zeros((6, 7)), 10, 1200000, 500000, "EPSG:3005")
    directory = tmp_path / "least-effort" / "terrain" / "key"
    directory.mkdir(parents=True)
    grid.save(directory / "grid.npz")
    ll = Transformer.from_crs(grid.crs, "EPSG:4326", always_xy=True)
    xy = [list(ll.transform(*grid.centre(2, col))) for col in range(1, 5)]
    tag = {"journey": "primary"}
    features = [{"properties": tag | {"order": 0, "kind": "drive", "on": "road"},
                 "geometry": {"type": "LineString", "coordinates": xy[:2]}},
                {"properties": tag | {"order": 1, "kind": "walk", "on": "terrain"},
                 "geometry": {"type": "LineString", "coordinates": xy[1:]}},
                {"properties": tag | {"kind": "parking"}, "geometry": {"type": "Point", "coordinates": xy[1]}}]
    (tmp_path / "routes.geojson").write_text(json.dumps({"features": features}))
    first = {"accepted": {"primary": {}}, "rounds": [{"growth": {"used": True, "buffer_m": 1},
                                                     "fingerprints": {"grid": "key"}}]}
    path = tmp_path / "case-strategies.json"
    path.write_text(json.dumps({"runs": {"cold": {"first": first}}, "inputs": {
        "settings": {"work_dir": str(tmp_path)}, "directions": 8, "least_effort": Settings().to_dict()}}))
    found = diagnose(path)
    assert found["revised_terrain_pass"] is True and found["failures"] == []
    assert found["walk_margin_m"] == pytest.approx(25, abs=1e-3)


def test_common_replay_reports_what_its_grid_does_not_cover(tmp_path):
    import json
    from least_effort.terrain_benchmark import replay_routes
    from pyproj import Transformer

    grid = TerrainGrid(np.zeros((6, 7)), np.zeros((6, 7)), 10, 1200000, 500000, "EPSG:3005")
    ll = Transformer.from_crs(grid.crs, "EPSG:4326", always_xy=True)
    def leg(order, *cols):
        return {"properties": {"journey": "primary", "order": order, "on": "terrain"}, "geometry": {
            "type": "LineString", "coordinates": [ll.transform(*grid.centre(2, col)) for col in cols]}}
    (tmp_path / "routes.geojson").write_text(json.dumps({"features": [leg(0, 1, 5), leg(1, 5, 11)]}))
    inside, leaving = replay_routes(tmp_path, grid, PARAMS)["primary"]
    assert inside["feasible"] and inside["outside_pieces"] == 0 and inside["outside_m"] == 0
    assert not leaving["feasible"] and leaving["infeasible_pieces"] == 0
    assert leaving["outside_pieces"] == 9 and leaving["outside_m"] == pytest.approx(45, abs=1e-3)


def test_conservation_of_reduced_topology(tmp_path):
    from least_effort.adaptive import reduce_grid
    grid = grid16()
    grid.cell_m = 2.5
    reduced, stats = reduce_grid(grid, "summary16", [])
    assert stats["inactive"] == 4
    assert (reduced.mask == grid.mask).all()
    reduced.save(tmp_path / "reduced.npz")
    restored = TerrainGrid.load(tmp_path / "reduced.npz")
    assert np.array_equal(reduced.movement, restored.movement)
    assert restored.directions == 16
    assert not validation.replay(restored, [(0, 0), (1, 2)], PARAMS).feasible


def test_calibration_cli_and_provenance(tmp_path):
    import hashlib
    import json
    from pyproj import Transformer
    from least_effort.__main__ import main

    meta = []
    ll = Transformer.from_crs("EPSG:3005", "EPSG:4326", always_xy=True)
    for i in range(2):
        grid = TerrainGrid(np.zeros((5, 5)), np.zeros((5, 5)), 10, 1200000+i*10000, 500000, "EPSG:3005")
        grid.save(tmp_path / f"{i}.npz")
        zero = np.zeros(grid.shape)
        np.savez(tmp_path / f"{i}-layers.npz", surface=np.full(grid.shape, 5), roughness=zero,
                 streams=zero, bridges=zero)
        xy = [ll.transform(*grid.centre(2, col)) for col in range(5)]
        track = "".join(f'<trkpt lon="{x}" lat="{y}"/>' for x, y in xy)
        (tmp_path / f"{i}.gpx").write_text(f"<gpx><trk><trkseg>{track}</trkseg></trk></gpx>")
        files = dict(gpx=f"{i}.gpx", grid=f"{i}.npz", layers=f"{i}-layers.npz")
        meta.append(dict(**files, group=str(i), source="synthetic", attribution="test",
                         licence="test fixture", reuse_verified=True,
                         sha256={k: hashlib.sha256((tmp_path / v).read_bytes()).hexdigest()
                                 for k, v in files.items()}))
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(meta))
    argv = ["benchmark", "--engine", "calibration", "--references", str(path), "--output", str(tmp_path)]
    assert main(argv) == 0
    result = json.loads((tmp_path / "summary.json").read_text())
    assert result["converged"] and result["training_count"] == result["held_out_count"] == 1
    assert result["held_out_preference"] is None  # identical alternatives provide no evidence
    assert result["fitted"] and result["rejected"] == []
    # Malformed records are listed, and the valid ones still fitted.
    def broken(name, key, data):
        (tmp_path / name).write_bytes(data)
        record = meta[0] | {key: name, "group": name}
        if key != "gpx":  # a track may appear only once
            record["gpx"] = f"{name}.gpx"
            (tmp_path / record["gpx"]).write_text((tmp_path / "0.gpx").read_text() + f"<!-- {name} -->")
        return record | {"sha256": {k: hashlib.sha256((tmp_path / record[k]).read_bytes()).hexdigest()
                                    for k in ("gpx", "grid", "layers")}}
    np.savez(tmp_path / "short.npz", surface=zero, roughness=zero, streams=zero)
    np.save(tmp_path / "plain.npy", zero)
    TerrainGrid(zero, zero, 10, 1200000, 500000, "EPSG:999999").save(tmp_path / "unknown-crs.npz")
    whole = (tmp_path / "0-layers.npz").read_bytes()
    bad = [broken("no-bridges.npz", "layers", (tmp_path / "short.npz").read_bytes()),
           broken("cut-layers.npz", "layers", whole[:len(whole)//2]),
           broken("empty-grid.npz", "grid", b""),
           broken("no-crs.npz", "grid", (tmp_path / "unknown-crs.npz").read_bytes()),
           broken("array.npz", "layers", (tmp_path / "plain.npy").read_bytes()),
           broken("no-lat.gpx", "gpx", b'<gpx><trk><trkseg><trkpt lon="1"/></trkseg></trk></gpx>')]
    path.write_text(json.dumps([*bad, *meta]))
    assert main(argv) == 0
    result = json.loads((tmp_path / "summary.json").read_text())
    assert [r["index"] for r in result["rejected"]] == [0, 1, 2, 3, 4, 5]
    assert "bridges" in result["rejected"][0]["reason"] and "lat" in result["rejected"][5]["reason"]
    assert all(r["reason"] for r in result["rejected"])
    assert result["training_count"] == result["held_out_count"] == 1
    (tmp_path / "1.gpx").write_text("changed")
    with pytest.raises(SystemExit):
        main(argv)
