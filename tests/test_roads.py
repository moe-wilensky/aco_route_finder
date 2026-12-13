"""Offline pedestrian and vehicle fixtures in the local DEM coordinate system."""
from dataclasses import replace
import numpy as np
import pytest
from test_planner import local_settings, cliff_settings
from aco_router import planner, geodata, road_walking, roads, screen, validation
from aco_router.terrain import Terrain, straight, evaluate_segment, objective_cost, InvalidRoute
from aco_router.search import search, lattice_field
from aco_router.settings import Settings


def line(coords, fid="1", cls="resource", surface="loose", kind="Road", **attrs):
    return dict(type="Feature",geometry=dict(type="LineString",coordinates=coords),
                properties=dict(DIGITAL_ROAD_ATLAS_LINE_ID=fid,FEATURE_TYPE=kind,
                                ROAD_CLASS=cls,ROAD_SURFACE=surface,**attrs))


@pytest.fixture
def scene(local_settings):
    s = replace(local_settings,prefer_road_walking=True,walk_mapped_trails=True,walk_skid_tracks=True,workers=1)
    _,meta,_,_ = geodata.prepare_dem(s)
    t = Terrain(np.tile(np.arange(31)*.2,(11,1)),5.,5.)
    return s,t,meta


@pytest.mark.parametrize("kind,cls,factor,elevation",[
    ("Road","resource",.5,0),("Trail","trail",.5,1),("Road","skid",.95,1)])
def test_walking_cost(scene,kind,cls,factor,elevation):
    s,t,meta = scene
    f = line(geodata.to_wgs84([[0,25],[150,25]],meta),cls=cls,kind=kind)
    t.walk = road_walking.build([f],meta,t,s)
    m = evaluate_segment(t,straight([0,25],[150,25],1),s.constraints)
    assert m["ascent_m"] == pytest.approx(6)
    assert m["charged_ascent_m"] == pytest.approx(6*elevation)
    assert m["weighted_distance_m"] == pytest.approx(150*factor)
    assert objective_cost(m,s.weights) == pytest.approx(150*factor+elevation*(6*4+150*.04**2*150))
    cross = evaluate_segment(t,straight([50,0],[50,50],1),s.constraints)
    assert cross["bush_walk_m"] == pytest.approx(50)
    costs = []
    for tables,heuristic in [(False,False),(True,True)]:
        result = search(t,(5,0),(5,30),s.constraints,s.weights,construction=False,use_tables=tables,heuristic=heuristic)
        costs.append(result.metrics["objective_cost"])
    assert costs[0] == pytest.approx(costs[1])
    assert costs[0] == pytest.approx(objective_cost(m,s.weights))
    assert screen.field(t,(5,30),s.constraints,s.weights,reverse=True)[0][5,0] == pytest.approx(costs[0])
    with pytest.raises(InvalidRoute):
        evaluate_segment(t,straight([0,25],[150,25],1),replace(s.constraints,max_grade_pct=1))


def test_opt_ins_and_restrictions(scene):
    s,t,meta = scene
    p = line([],cls="skid")["properties"]
    assert road_walking.policy(p,replace(s,walk_skid_tracks=False)) is None
    assert roads.vehicle(p,s) is None
    f = line(geodata.to_wgs84([[0,25],[150,25]],meta))
    t.walk = road_walking.build([f],meta,t,replace(s,road_walk_blocked_ids=["1"]))
    with pytest.raises(InvalidRoute):
        evaluate_segment(t,straight([50,0],[50,50],1),s.constraints)


def test_directed_graph(scene):
    s,t,meta = scene
    xy = geodata.from_wgs84([[s.start_lon,s.start_lat]],meta)[0]
    def feature(points, fid, **kw):
        return line(geodata.to_wgs84(xy+np.array(points),meta),fid,**kw)
    network,_ = roads.graph([feature([[-100,0],[200,0]],"1",DIRECTION="forward"),
                             feature([[150,-100],[150,100]],"2")],meta,s,lambda:False)
    best,path,_ = roads.reachable(network,s,lambda:False)
    assert best
    for node,(cost,_) in best.items():
        assert network[1][node][0]>xy[0]
        assert {e.info[0] for e in path(node)} == {"1"}
        assert validation.check_drive(path(node),cost,s,network[1][network[2]],None)
        assert not validation.check_drive(path(node),cost+1,s,network[1][network[2]],None)


@pytest.mark.parametrize("driving,end",[(False,290),(True,290),(True,155)])
def test_road_search(local_settings,monkeypatch,tmp_path,driving,end):
    s = replace(local_settings,use_roads=driving,prefer_road_walking=True,workers=1,road_time_limit_s=60)
    _,meta,_,_ = geodata.prepare_dem(s)
    xy = geodata.from_wgs84([[s.start_lon,s.start_lat],[s.end_lon,s.end_lat]],meta)
    finish = xy[1] if end==290 else xy[0]+[end,0]
    features = [line(geodata.to_wgs84([xy[0],finish],meta),surface="paved")]
    if end < 290:
        features.append(line(geodata.to_wgs84([finish,xy[1]],meta),"2",surface="rough"))
    monkeypatch.setattr(geodata,"load_layers",lambda *a,**kw:{"roads":dict(type="FeatureCollection",features=features,status="available")})
    result = planner.find_routes(s)
    assert result["status"] == "valid", result.get("error")
    r = result["routes"][0]
    assert r["validated"]
    if driving:
        # At 155 m the largest possible distance saving is under the 100 m transfer alone.
        assert r["mode"] == ("drive" if end==290 else "walk"),result["road_search"]
        if end == 155:
            assert r["cost"] == pytest.approx(result["walking_baseline"]["cost"])
            assert r["cost"] < 100 + .06*155*1.25 + .5*120
        else:
            assert r["trip_cost"]["transfer"] == 100
            assert r["cost"] == pytest.approx(100 + .06*1.25*np.linalg.norm(xy[1]-xy[0]))
        assert not r["optimal"]
        assert result["walking_baseline"]["metrics"]["road_walk_m"]>270
        if r["mode"] == "walk":
            assert r["legs"][0]["coordinates"] == r["coordinates"]
        else:
            assert r["legs"][0]["coordinates"][-1] == pytest.approx(r["coordinates"][0])
    else:
        assert r["metrics"]["road_walk_m"]>270
    assert sum(r["cost_terms"].values()) == pytest.approx(r["cost"])
    geodata.atomic_json(tmp_path/"result.json",result)
    assert planner.gpx(result)
    assert planner.geojson(result)["features"]


@pytest.mark.parametrize("construction",[False,True])
def test_drive_then_rough_walk(local_settings,monkeypatch,construction):
    import rasterio
    from pathlib import Path
    from pyproj import Transformer
    with rasterio.open(Path(local_settings.data_dir)/"east.tif","w",driver="GTiff",width=100,height=30,
                       count=1,dtype="float32",crs="EPSG:32710",
                       transform=rasterio.transform.from_origin(500400,4500000,10,10),nodata=-9999) as dst:
        dst.write(np.full((30,100),100,np.float32),1)
    lon,lat = Transformer.from_crs(32710,4326,always_xy=True).transform(501055,4499845)
    s = replace(local_settings,end_lon=lon,end_lat=lat,construction=construction,workers=1,
                constraints=replace(local_settings.constraints,min_turn_radius_m=3 if construction else 0),
                use_roads=True,prefer_road_walking=True,road_time_limit_s=60)
    _,meta,_,_ = geodata.prepare_dem(s)
    a,b = geodata.from_wgs84([[s.start_lon,s.start_lat],[lon,lat]],meta)
    stop = a+[702,0]
    features = [line(geodata.to_wgs84([a,stop],meta),surface="paved"),
                line(geodata.to_wgs84([stop,b],meta),"2",surface="rough")]
    monkeypatch.setattr(geodata,"load_layers",lambda *a,**kw:{"roads":dict(features=features,status="available")})
    result = planner.find_routes(s)
    r = result["routes"][0]
    assert r["mode"]=="drive_walk",result["road_search"]
    assert r["trip_cost"]["transfer"] == 100
    assert r["trip_cost"]["driving"] == pytest.approx(r["legs"][0]["distance_m"]*.075)
    assert r["cost"] < result["walking_baseline"]["cost"]
    assert r["metrics"]["road_walk_m"] > 250
    assert r["legs"][0]["coordinates"][-1] == pytest.approx(r["legs"][1]["coordinates"][0])
    assert len(planner.geojson(result)["features"]) >= 3
    assert planner.gpx(result).count(b"<trk>") == 2


def test_settings_and_stale_cache(local_settings):
    from test_planner import Reply
    from requests import ConnectionError
    for change in (dict(walk_rough_factor=0),dict(walk_skid_factor=1.1),
                   dict(walk_mapped_trails="false"),dict(road_blocked_ids=[1])):
        with pytest.raises(ValueError):
            replace(local_settings,**change).validate()
    class Session:
        def get(self,*a,**kw):
            return Reply(dict(type="FeatureCollection",features=[],numberMatched=0))
    class Failed:
        def get(self,*a,**kw):
            raise ConnectionError("offline")
    loaded = geodata.load_layers(local_settings,Session())
    assert loaded["roads"]["status"]=="available"
    assert geodata.load_layers(replace(local_settings,road_refresh=True),Failed())["roads"]["status"]=="stale"
    assert geodata.load_layers(local_settings,Failed())==loaded


def test_partial_exemption_and_replay(scene):
    s,t,meta = scene
    f = line(geodata.to_wgs84([[0,25],[75,25]],meta))
    t.walk = road_walking.build([f],meta,t,s)
    points = straight([0,25],[150,25],1)
    m = evaluate_segment(t,points,s.constraints)
    assert m["road_walk_m"] == pytest.approx(75)
    assert m["bush_walk_m"] == pytest.approx(75)
    assert m["charged_ascent_m"] == pytest.approx(3.)
    assert m["weighted_distance_m"] == pytest.approx(112.5)
    assert m["road_distance_discount_m"] == pytest.approx(37.5)
    assert m["ascent_m"] == pytest.approx(6)


def test_missing_roads_and_cancellation(local_settings,monkeypatch):
    s = replace(local_settings,use_roads=True,workers=1)
    monkeypatch.setattr(geodata,"load_layers",lambda *a,**kw:{})
    result = planner.find_routes(s)
    assert result["routes"][0]["mode"]=="walk"
    assert result["road_search"]["coverage"]=="unavailable"
    assert planner.find_routes(s,cancelled=lambda:True)["status"]=="cancelled"


def test_road_aware_field_crop(scene):
    s,t,meta = scene
    f = line(geodata.to_wgs84([[0,25],[150,25]],meta))
    t.walk = road_walking.build([f],meta,t,s)
    corridor = np.zeros(t.elevation.shape,bool)
    corridor[5,5:26] = True
    field = lattice_field(t,(5,25),s.constraints,s.weights,construction=False,corridor=corridor)
    assert field.cell[5,5] == pytest.approx(50)


def test_polygon_never_rejoins_disjoint_parts(scene):
    s,t,meta = scene
    start = geodata.from_wgs84([[s.start_lon,s.start_lat]],meta)[0]
    xy = start+np.array([[-10,-10],[100,-10],[100,10],[60,10],[60,-5],[40,-5],[40,10],[-10,10]])
    s = replace(s,search_polygon=geodata.to_wgs84(xy,meta))
    road = line(geodata.to_wgs84([start,start+[90,0]],meta))
    graph,reason = roads.graph([road],meta,s,lambda:False)
    assert not reason
    best,_,_ = roads.reachable(graph,s,lambda:False)
    assert best and max(graph[1][node][0]-start[0] for node in best) == pytest.approx(40)


def test_ambiguous_origin_and_selected_stop(scene):
    s,t,meta = scene
    start = geodata.from_wgs84([[s.start_lon,s.start_lat]],meta)[0]
    fs = [line(geodata.to_wgs84([start+[0,i],start+[100,i]],meta),str(i)) for i in (0,7)]
    graph,error = roads.graph(fs,meta,s,lambda:False)
    assert graph is None and "Ambiguous" in error
    s = replace(s,road_origin_id="0",road_stop=geodata.to_wgs84([start+[33,1]],meta)[0])
    graph,error = roads.graph(fs,meta,s,lambda:False)
    assert not error
    best,path,_ = roads.reachable(graph,s,lambda:False)
    selected = [k for k in best if graph[3][k]<0]
    assert len(selected)==1
    assert path(selected[0])[0].length == pytest.approx(33)


def test_roads_meeting_beside_the_start_are_not_ambiguous(scene):
    s,t,meta = scene
    start = geodata.from_wgs84([[s.start_lon,s.start_lat]],meta)[0]
    junction = start+[10,-20]
    fs = [line(geodata.to_wgs84([junction,junction+[0,150]],meta),"1"),
          line(geodata.to_wgs84([junction,junction+[-150,0]],meta),"2"),
          line(geodata.to_wgs84([junction,junction+[100,-100]],meta),"3")]
    graph,error = roads.graph(fs,meta,replace(s,road_snap_m=50),lambda:False)
    assert not error
    # The nearest road (line 1, 10 m east of the start) is used.
    assert graph[-1] == pytest.approx(10, abs=.01)


def test_off_network_start_names_the_nearest_road(scene):
    s,t,meta = scene
    start = geodata.from_wgs84([[s.start_lon,s.start_lat]],meta)[0]
    fs = [line(geodata.to_wgs84([start+[0,20],start+[100,20]],meta),"42")]
    graph,error = roads.graph(fs,meta,replace(s,road_snap_m=15),lambda:False)
    assert graph is None and "atlas line 42" in error and "20 m away" in error and "road_snap_m = 15 m" in error
    graph,error = roads.graph(fs,meta,replace(s,road_snap_m=25),lambda:False)
    assert graph is not None and not error


def test_rejects_truncated_and_repeated_pages(local_settings):
    from test_planner import Reply
    class Session:
        def __init__(self, repeated):
            self.repeated = repeated
        def get(self,*a,**kwargs):
            batch = [dict(properties={"OBJECTID":1})] if self.repeated or not kwargs["params"]["startIndex"] else []
            return Reply(dict(type="FeatureCollection",features=batch,numberMatched=2))
    for repeat in (False,True):
        layer = geodata.load_layers(local_settings,Session(repeat),road_bounds=(0,0,1,1))["roads"]
        assert layer["status"]=="unavailable" and not layer["features"]


def test_centreline_detour_preserves_limits(scene):
    s,t,meta = scene
    s = replace(s,resolution_m=5,construction=False)
    t.elevation.fill(0)
    t.gx.fill(0)
    t.gy.fill(0)
    pts = [[0,25],[45,25],[60,35],[90,35],[105,25],[150,25]]
    coords = geodata.to_wgs84(pts,meta)
    s = replace(s,start_lon=coords[0][0],start_lat=coords[0][1],end_lon=coords[-1][0],end_lat=coords[-1][1])
    t.walk = road_walking.build([line(coords)],meta,t,s)
    segments = [straight([x,25],[x+5,25],1) for x in range(0,150,5)]
    piece = planner.Piece(t,meta,(5,0),(5,30),segments,resolution_m=5)
    candidate = planner.follow_features(piece,s,lambda:False)
    assert candidate is not piece
    route = planner.describe_route(candidate,s)
    assert route["validated"] and route["metrics"]["bush_walk_m"] < 1e-5
    t.blocked[7,15] = True
    assert planner.follow_features(piece,s,lambda:False) is piece


def test_alternate_drive_to_same_stop(local_settings, monkeypatch):
    s = replace(local_settings,use_roads=True,workers=1,alternatives=True,
                alternative_separation_m=5,max_overlap_pct=80,road_time_limit_s=60)
    _,meta,_,_ = geodata.prepare_dem(s)
    a,b = geodata.from_wgs84([[s.start_lon,s.start_lat],[s.end_lon,s.end_lat]],meta)
    features = [line(geodata.to_wgs84([a,b],meta),"1",surface="paved"),
                line(geodata.to_wgs84([a,(a+b)/2+[0,20],b],meta),"2",surface="paved")]
    monkeypatch.setattr(geodata,"load_layers",lambda *a,**kw:{"roads":dict(features=features,status="available")})
    result = planner.find_routes(s)
    drives = [r for r in result["routes"] if r["mode"]=="drive"]
    assert len(drives)==2
    assert drives[0]["cost"]<drives[1]["cost"]
    assert drives[0]["transfer"]==drives[1]["transfer"]
    assert [r["legs"][0]["edges"][0]["id"] for r in drives]==["1","2"]


def test_parking_spots_that_cannot_reach_the_goal_are_skipped(cliff_settings,monkeypatch):
    s = replace(cliff_settings,use_roads=True,road_time_limit_s=60)
    _,meta,_,_ = geodata.prepare_dem(s)
    a = geodata.from_wgs84([[s.start_lon,s.start_lat]],meta)[0]
    features = [line(geodata.to_wgs84([a,a-[0,120]],meta),surface="paved")]
    monkeypatch.setattr(geodata,"load_layers",lambda *a,**kw:{"roads":dict(features=features,status="available")})
    result = planner.find_routes(s)
    report = result["road_search"]
    assert not result["routes"]
    assert report["unreachable"] > 0 and report["tested"] == 0, report
    assert any("parking spots found can reach the destination" in w for w in result["warnings"])
    assert any("closest point the screen reaches" in w for w in result["warnings"])
    stop = geodata.to_wgs84([a-[0,60]],meta)[0]
    selected = planner.find_routes(replace(s,road_stop=list(stop)))
    assert any("selected stop cannot reach the destination" in w for w in selected["warnings"])
    assert not any("not reachable on an eligible road" in w for w in selected["warnings"])
