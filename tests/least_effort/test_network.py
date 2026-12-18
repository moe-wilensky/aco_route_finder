import numpy as np
import pytest

from least_effort import network
from least_effort.contract import BARRIER, BRIDGE, SURFACES, TUNNEL, Network, TerrainGrid
from least_effort.network import Line, build, classify_dra, classify_osm

CELL = 10.
ROAD, TRAIL, ROUGH, ABANDONED = (SURFACES.index(n) for n in SURFACES)


def grid(z=None, rows=12, cols=12, mask=None):
    """Cells of 10 m; the grid's top-left corner at (0, rows * 10), so x and y run 0 .. 10 * cols / rows."""
    z = np.zeros((rows, cols)) if z is None else np.asarray(z, float)
    rows, cols = z.shape
    return TerrainGrid(z, np.zeros(z.shape) if mask is None else mask, CELL, 0., rows * CELL, "EPSG:3005")


def plane(rows=12, cols=12, gx=.1, gy=.05):
    """z = gx * x + gy * y at the cell centres."""
    r, c = np.indices((rows, cols))
    return gx * (c + .5) * CELL + gy * (rows - r - .5) * CELL


def line(points, surface=ROAD, source="a", **kw):
    return Line(source, np.asarray(points, float), surface, **kw)


def nodes_at(net, point, tolerance=1e-9):
    return np.flatnonzero(np.hypot(*(net.nodes - point).T) <= tolerance)


def edge_nodes(net, source):
    k = net.source_ids.index(source)
    return set(net.edges[net.edge_sources == k].ravel())


def adjacency(net):
    out = {}
    for a, b in net.edges:
        out.setdefault(a, set()).add(b)
        out.setdefault(b, set()).add(a)
    return out


def test_lines_crossing_in_plan_view_share_no_node():
    net = build([line([[5, 55], [115, 55]], source="a"), line([[55, 5], [55, 115]], source="b")], grid(), 30)
    assert not edge_nodes(net, "a") & edge_nodes(net, "b")
    assert len(nodes_at(net, (55, 55), 1e-6)) == 0  # no vertex at the crossing


def test_a_line_end_on_another_line_joins_it_and_one_5_cm_off_does_not():
    road = line([[5, 55], [115, 55]], source="road")
    joined = build([road, line([[25, 115], [25, 55]], source="trail")], grid(), 30)
    shared = edge_nodes(joined, "road") & edge_nodes(joined, "trail")
    assert len(shared) == 1 and np.allclose(joined.nodes[shared.pop()], (25, 55))
    apart = build([road, line([[25, 115], [25, 55.05]], source="trail")], grid(), 30)
    assert not edge_nodes(apart, "road") & edge_nodes(apart, "trail")


def test_shared_osm_nodes_and_coincident_vertices_join_and_near_misses_do_not():
    a = line([[5, 5], [55, 55], [105, 5]], source="osm:way:1", node_ids=[1, 2, 3])
    b = line([[55, 55], [55, 115]], source="osm:way:2", node_ids=[2, 4])
    net = build([a, b], grid(), 30)
    assert edge_nodes(net, "osm:way:1") & edge_nodes(net, "osm:way:2")
    dra = [line([[5, 35], [45, 35]], source="dra:1"), line([[45, 35], [45, 95]], source="dra:2")]
    assert edge_nodes(build(dra, grid(), 30), "dra:1") & edge_nodes(build(dra, grid(), 30), "dra:2")
    dra[1] = line([[45.02, 35], [45.02, 95]], source="dra:2")  # 2 cm apart, beyond JOIN_M
    net = build(dra, grid(), 30)
    assert not edge_nodes(net, "dra:1") & edge_nodes(net, "dra:2")


def test_a_bridge_interior_joins_nothing_but_its_ends_join_the_approaches():
    under = line([[5, 55], [55, 55], [115, 55]], source="under")
    deck = line([[55, 5], [55, 55], [55, 115]], source="deck", bridge=True)  # interior vertex on the road below
    approaches = [line([[55, 115], [55, 118]], source="north"), line([[55, 2], [55, 5]], source="south")]
    net = build([under, deck] + approaches, grid(), 30)
    assert not edge_nodes(net, "under") & edge_nodes(net, "deck")
    assert edge_nodes(net, "deck") & edge_nodes(net, "north") and edge_nodes(net, "deck") & edge_nodes(net, "south")


def test_every_edge_lies_in_one_cell_and_connectors_are_where_a_line_enters_a_cell():
    g = grid(plane())
    points = [[3.3, 7.1], [47.9, 31.2], [52.6, 88.4], [111.1, 102.7], [64.2, 61.8], [96.5, 13.3]]
    net = build([line(points)], g, 30)
    for a, b in net.edges:
        r, c = g.cell(*((net.nodes[a] + net.nodes[b]) / 2))
        for x, y in net.nodes[[a, b]]:
            assert c * CELL - 1e-6 <= x <= (c + 1) * CELL + 1e-6 and g.origin_y - (r + 1) * CELL - 1e-6 <= y <= g.origin_y - r * CELL + 1e-6
    visited = []  # cells a dense walk along the line enters, in order
    for p, q in zip(points, points[1:]):
        for t in np.linspace(0, 1, 20000):
            cell = g.cell(*(np.array(p) + t * (np.array(q) - p)))
            if not visited or visited[-1] != cell:
                visited.append(cell)
    assert len(net.connectors) == len(visited)  # one connector per entry
    assert {(r, c) for _, r, c in net.connectors} == set(visited)
    for n, r, c in net.connectors:
        x, y = net.nodes[n]
        assert c * CELL - 1e-6 <= x <= (c + 1) * CELL + 1e-6 and g.origin_y - (r + 1) * CELL - 1e-6 <= y <= g.origin_y - r * CELL + 1e-6


def test_no_connector_at_a_cell_centre():
    net = build([line([[45, 55], [75, 55]])], grid(), 30)  # starts on the centre of cell (6, 4)
    assert (6, 4) not in {(r, c) for _, r, c in net.connectors}
    assert (6, 5) in {(r, c) for _, r, c in net.connectors}


@pytest.mark.parametrize("flag", ["bridge", "tunnel"])
def test_bridges_and_tunnels_have_no_connectors_and_a_straight_profile(flag):
    z = np.tile(np.arange(12) * 5., (12, 1))  # rises 0.5 m per metre eastwards
    z[:, 4:8] += -40. if flag == "bridge" else 100.  # a gorge under the deck, a ridge over the tunnel
    g = grid(z)
    approaches = [line([[5, 55], [35, 55]], source="west"), line([[85, 55], [115, 55]], source="east")]
    net = build(approaches + [line([[35, 55], [85, 55]], source="deck", **{flag: True})], g, 30)
    deck = sorted(edge_nodes(net, "deck"), key=lambda n: net.nodes[n, 0])
    assert not {(r, c) for _, r, c in net.connectors} & {(r, c) for r in range(12) for c in range(4, 8)}
    x = net.nodes[deck, 0]
    np.testing.assert_allclose(net.node_z[deck], np.interp(x, [35, 85], [15, 40]))  # the DEM at the deck's ends
    assert len(deck) == 7 and (net.edge_flags[net.edge_sources == net.source_ids.index("deck")] == (BRIDGE if flag == "bridge" else TUNNEL)).all()


def test_missing_elevation_outside_the_search_area_leaves_no_gap_inside():
    outside = np.zeros((12, 12), bool)
    outside[:, 8:] = True
    z = plane(gx=0, gy=.05)
    z[outside] = np.nan
    road = line([[5, 55], [115, 55]])
    net = build([road], grid(z), 30, outside=outside)
    assert net.nodes[:, 0].max() == 80 and np.allclose(net.node_z, .05 * 55, atol=1e-5)
    z[:, 7] = np.nan  # elevation missing inside, next to the edge: still a gap
    net = build([road], grid(z), 30, outside=outside)
    assert np.isnan(net.node_z[net.nodes[:, 0] >= 70]).all() and np.isfinite(net.node_z[net.nodes[:, 0] <= 45]).all()


def test_edges_outside_the_search_area_are_dropped():
    mask = np.zeros((12, 12), np.uint8)
    outside = np.zeros((12, 12), bool)
    outside[:, 8:] = True
    mask[outside] = BARRIER  # as prepare_grid marks cells outside a polygon
    g = grid(mask=mask)
    net = build([line([[5, 55], [115, 55]])], g, 30, outside=outside)
    assert net.nodes[:, 0].max() == pytest.approx(80)
    assert not {c for _, _, c in net.connectors} & set(range(8, 12))


def test_a_straight_line_on_a_plane_keeps_its_heights():
    g = grid(plane())
    net = build([line([[7, 13], [109, 97]])], g, 30)
    x, y = net.nodes.T
    np.testing.assert_allclose(net.node_z, .1 * x + .05 * y, atol=1e-6)


def test_smoothing_flattens_a_bump_and_keeps_run_ends_and_junctions_raw():
    z = np.zeros((12, 12))
    z[5, 6] = 8.  # a spike in the road's path
    g = grid(z)
    road = [line([[5, 65], [95, 65], [115, 65]], source="road"), line([[95, 65], [95, 115]], source="spur")]
    raw = build(road, g, 0)
    smooth = build(road, g, 30)
    # The profile is linear between vertices (cell boundaries): 0 at x = 50, 4 at 60 and 70, 0 at 80; the
    # 30 m window at x = 60 covers [45, 75]: (20 + 40 + 15) / 30.
    for x in (60, 70):
        assert raw.node_z[nodes_at(raw, (x, 65))[0]] == pytest.approx(4)
        assert smooth.node_z[nodes_at(smooth, (x, 65))[0]] == pytest.approx(2.5)
    for n in [nodes_at(smooth, p, 1e-9)[0] for p in ((5, 65), (95, 65), (115, 65), (95, 115))]:
        assert smooth.node_z[n] == pytest.approx(network._bilinear(g, *smooth.nodes[n])[0], abs=1e-12)
    assert len(nodes_at(smooth, (95, 65), 1e-9)) == 1  # one junction, one height


def test_missing_elevation_reaches_the_nodes_within_the_window():
    z = np.zeros((12, 12))
    z[5, 6] = np.nan
    net = build([line([[5, 65], [115, 65]])], grid(z), 30)
    gone = np.isnan(net.node_z)
    assert gone.any() and not gone.all()
    assert np.all(np.abs(net.nodes[gone, 0] - 65) < 30)  # segments touching the NaN cell's bilinear reach, plus half the window
    assert network.info(net)["edges_without_elevation"] == int((gone[net.edges[:, 0]] | gone[net.edges[:, 1]]).sum())


def test_a_blocked_node_removes_its_edges():
    a = line([[5, 55], [55, 55], [115, 55]], source="osm:way:1", node_ids=[1, 2, 3])
    net = build([a], grid(), 30, blocked_nodes={2})
    assert len(nodes_at(net, (55, 55))) == 0
    reach = adjacency(net)
    start = nodes_at(net, (5, 55))[0]
    seen, todo = {start}, [start]
    while todo:
        for m in reach.get(todo.pop(), ()):
            if m not in seen:
                seen.add(m)
                todo.append(m)
    assert not nodes_at(net, (115, 55))[0] in seen


def test_lines_are_clipped_to_the_grid():
    net = build([line([[-50, 55], [55, 55], [55, 300]])], grid(), 30)
    x, y = net.nodes.T
    assert x.min() == pytest.approx(0) and y.max() == pytest.approx(120)
    assert np.all((x >= 0) & (x <= 120) & (y >= 0) & (y <= 120))
    assert len(build([line([[-50, 55], [-5, 55]])], grid(), 30).edges) == 0


def test_info_counts_bridges_and_a_deck_has_no_connectors():
    mask = np.zeros((12, 12), np.uint8)
    mask[:, 6] = BARRIER
    g = grid(mask=mask)
    lines = [line([[5, 55], [115, 55]], source="road"), line([[5, 95], [55, 95]], source="w"),
             line([[55, 95], [75, 95]], source="deck", bridge=True), line([[75, 95], [115, 95]], source="e")]
    info = network.info(build(lines, g, 30))
    assert info["bridge_edges"] == 3 and info["bridge_km"] == pytest.approx(.02)
    assert info["km_by_surface"]["good_road"] == pytest.approx(.22)
    cells = {(r, c) for _, r, c in build(lines, g, 30).connectors}
    assert (2, 6) not in cells and (6, 6) in cells  # none on the deck; the road's is charged (and refused) by the search


@pytest.mark.parametrize("kind, cls, surface, expected", [
    ("road", "local", "paved", ("good_road", False)),
    ("road", "resource", "rough", ("good_road", False)),
    ("road", "highway", "loose", ("good_road", False)),
    ("bridge", "resource", "loose", ("good_road", True)),
    ("road", "resource", "overgrown", ("abandoned_road", False)),
    ("road", "unclassified", "seasonal", ("abandoned_road", False)),
    ("road", "resource", "unknown", ("abandoned_road", False)),
    ("trail", "trail", "paved", ("maintained_trail", False)),
    ("road", "skid", "rough", ("rough_trail", False)),
    ("virtual", "local", "paved", None),
    ("road", "driveway", "rough", None),
    ("road", "strata", "paved", None),
    ("road", "restricted", "paved", None),
    ("road", "water", "boat", None),
    ("road", "ferry", "paved", None),
    ("road", "runway", "paved", None),
    ("road", "ramp", "paved", None),
    ("road", "resource", "boat", None),
])
def test_dra_classification(kind, cls, surface, expected):
    got = classify_dra(kind, cls, surface)
    assert (got if got is None else (SURFACES[got[0]], got[1])) == expected
    assert got is None or got[2] is False


def test_dra_lines_with_denied_access_are_dropped():
    assert classify_dra("road", "local", "paved", "Private") is None
    assert classify_dra("road", "local", "paved", "") is not None


@pytest.mark.parametrize("tags, expected", [
    ({"highway": "track", "tracktype": "grade1"}, "good_road"),
    ({"highway": "track", "tracktype": "grade2"}, "good_road"),
    ({"highway": "track", "tracktype": "grade3"}, "abandoned_road"),
    ({"highway": "track"}, "abandoned_road"),
    ({"highway": "footway"}, "maintained_trail"),
    ({"highway": "cycleway"}, "maintained_trail"),
    ({"highway": "steps"}, "maintained_trail"),
    ({"highway": "path"}, "maintained_trail"),
    ({"highway": "bridleway", "sac_scale": "hiking"}, "maintained_trail"),
    ({"highway": "path", "sac_scale": "mountain_hiking"}, "rough_trail"),
    ({"highway": "path", "sac_scale": "alpine_hiking"}, "rough_trail"),
    ({"highway": "path", "informal": "yes"}, "rough_trail"),
    ({"highway": "path", "trail_visibility": "intermediate"}, "rough_trail"),
    ({"highway": "path", "trail_visibility": "good"}, "maintained_trail"),
    ({"highway": "path", "sac_scale": "demanding_alpine_hiking"}, None),
    ({"highway": "path", "sac_scale": "difficult_alpine_hiking"}, None),
])
def test_osm_classification(tags, expected):
    got = classify_osm(tags)
    assert (got if got is None else SURFACES[got[0]]) == expected


@pytest.mark.parametrize("tags, bridge, tunnel", [
    ({"bridge": "yes"}, True, False), ({"bridge": "boardwalk"}, True, False), ({"bridge": "no"}, False, False),
    ({"tunnel": "yes"}, False, True), ({"tunnel": "no"}, False, False), ({}, False, False)])
def test_osm_bridges_and_tunnels(tags, bridge, tunnel):
    assert classify_osm({"highway": "path"} | tags)[1:] == (bridge, tunnel)


def test_network_saves_and_loads(tmp_path):
    net = build([line([[5, 55], [115, 55]], source="dra:1"), line([[55, 5], [55, 115]], TRAIL, "osm:way:2", bridge=True)],
                grid(plane()), 30)
    net.save(tmp_path / "n.npz")
    back = Network.load(tmp_path / "n.npz")
    for name in ("nodes", "node_z", "edges", "edge_surface", "edge_flags", "edge_sources", "connectors"):
        np.testing.assert_array_equal(getattr(back, name), getattr(net, name))
    assert back.source_ids == net.source_ids == ["dra:1", "osm:way:2"]


def test_build_is_deterministic():
    lines = [line([[3, 7], [111, 99]], source="a"), line([[111, 7], [3, 99]], TRAIL, "b"), line([[57, 53], [57, 115]], source="c")]
    one, two = build(lines, grid(plane()), 30), build(lines, grid(plane()), 30)
    for name in ("nodes", "node_z", "edges", "connectors"):
        np.testing.assert_array_equal(getattr(one, name), getattr(two, name))
    assert np.isfinite(one.node_z).all()


def test_an_exclusion_cuts_lines_at_its_outline_and_drops_the_part_inside():
    import shapely
    from least_effort.exclusions import Exclusions
    zone = Exclusions([shapely.box(42, 0, 67, 120)])  # x 42..67: no cell boundary there
    net = build([line([(5, 55), (115, 55)], source="a"), line([(50, 15), (60, 15)], source="b")], grid(),
                30., exclusions=zone)
    assert len(nodes_at(net, (42, 55))) == 1 and len(nodes_at(net, (67, 55))) == 1
    mid = net.nodes[net.edges].mean(axis=1)
    assert not zone.inside(mid).any()
    assert "b" not in [net.source_ids[k] for k in set(net.edge_sources.tolist())]  # wholly inside
    lengths = np.hypot(*(net.nodes[net.edges[:, 1]] - net.nodes[net.edges[:, 0]]).T)
    assert lengths.sum() == pytest.approx(110 - 25)
