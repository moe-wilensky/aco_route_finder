"""Deterministic behavior tests: no network or production data dependencies."""
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import time
import xml.etree.ElementTree as ET
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from fastapi.testclient import TestClient
from aco_router.settings import Settings, Constraints, Weights
from aco_router.terrain import (Terrain,InvalidRoute,straight,bezier,evaluate_segment,lower_bound,
                                advance_steep,validate_route,objective_cost)
from aco_router.search import MemoryPool,search,primitives,primitive_keys
from aco_router.geodata import prepare_dem,load_layers,discover_lidar,terrain_with_layers,to_wgs84
from aco_router.planner import find_routes,geojson,gpx,corridor_mask
from aco_router.web import create_app

# Cost = length alone: the shortest feasible route.
DISTANCE=Weights(0,0,0,0,0,0)


def flat(shape=(12,12),dx=10,dy=10):
    return Terrain(np.zeros(shape),dx,dy)


def limits(**kwargs):
    return replace(Constraints(min_turn_radius_m=0),**kwargs)


def solve(terrain,start=(1,1),goal=(9,9),**kwargs):
    return search(terrain,start,goal,kwargs.pop('limits',limits()),Weights(),construction=False,**kwargs)


def test_known_optimum_and_anisotropic_pixels():
    t=flat(dx=10,dy=20)
    result=solve(t,start=(1,1),goal=(4,6))
    assert result.optimal and result.status=='valid'
    assert result.metrics['distance_m']==pytest.approx(3*math.hypot(10,20)+20)
    assert np.allclose(result.segments[-1].points[-1],[60,80])


@pytest.mark.parametrize('seed',range(4))
def test_astar_matches_dijkstra(seed):
    rng=np.random.default_rng(seed)
    t=Terrain(rng.uniform(0,.1,(10,10)),10,10,blocked=rng.random((10,10))<.08)
    t.blocked[1,1]=t.blocked[8,8]=False
    a=solve(t,goal=(8,8))
    d=solve(t,goal=(8,8),heuristic=False)
    assert a.status==d.status
    if a.metrics:
        assert a.metrics['objective_cost']==pytest.approx(d.metrics['objective_cost'])


@pytest.mark.parametrize('seed',range(6))
@pytest.mark.parametrize('construction',[False,True])
def test_grade_heuristic_matches_dijkstra_on_relief(seed,construction):
    """The grade/climb lower bound prunes hard on steep ground but never changes the optimum."""
    rng=np.random.default_rng(seed)
    yy,xx=np.mgrid[:11,:11]
    z=xx*rng.uniform(.5,2.5)+np.sin(yy/2+seed)*rng.uniform(0,4)+rng.uniform(0,.5,(11,11))
    t=Terrain(z,5,5,blocked=rng.random((11,11))<.06)
    t.blocked[1,1]=t.blocked[9,9]=False
    c=limits(max_grade_pct=60,sustained_grade_pct=30,max_steep_m=40,recovery_m=5,max_side_slope_pct=200,
             min_turn_radius_m=2 if construction else 0)
    a=search(t,(1,1),(9,9),c,Weights(),construction=construction,time_limit_s=30)
    d=search(t,(1,1),(9,9),c,Weights(),construction=construction,time_limit_s=30,heuristic=False)
    assert a.status==d.status
    if d.metrics:
        assert a.metrics['objective_cost']==pytest.approx(d.metrics['objective_cost'],rel=1e-9)
        assert a.expanded<=d.expanded


@pytest.mark.parametrize('seed',range(6))
def test_screen_bounds_the_lattice_and_is_deterministic(seed):
    from aco_router import screen
    rng=np.random.default_rng(seed)
    yy,xx=np.mgrid[:14,:14]
    z=xx*rng.uniform(.5,2.5)+np.sin(yy/2+seed)*rng.uniform(0,4)+rng.uniform(0,.5,(14,14))
    t=Terrain(z,5,5,blocked=rng.random((14,14))<.06)
    t.blocked[1,1]=t.blocked[12,12]=False
    c=limits(max_grade_pct=60,sustained_grade_pct=30,max_steep_m=40,recovery_m=5,max_side_slope_pct=200,min_turn_radius_m=2)
    exact=search(t,(1,1),(12,12),c,Weights(),time_limit_s=30)
    f=screen.fields(t,(1,1),(12,12),c,Weights())
    if exact.metrics is None:
        return
    # The relaxed fields (straight steps, no turn radius or steep rule) bound the lattice optimum.
    assert f.forward[12,12] == pytest.approx(f.backward[1,1])
    assert screen.SCREEN_SAFETY*f.forward[12,12] <= exact.metrics['objective_cost']
    cells=[t.cell(p) for p in exact.metrics['points']]
    mask=screen.viable(f,exact.metrics['objective_cost'],25)
    assert all(mask[cell] for cell in cells)  # the optimum lies inside the viable region
    a,ra=screen.corridors(t,f,mask,10,80); b,rb=screen.corridors(t,f,mask,10,80)
    assert ra==rb and [x['cells'] for x in a]==[x['cells'] for x in b]
    assert ra['complete'] or ra['corridors']==screen.MAX_CORRIDORS


def test_lower_bound_is_admissible_and_consistent():
    rng=np.random.default_rng(0)
    w=Weights()
    t=Terrain(rng.uniform(0,30,(30,30)),4,4)
    c=limits(max_grade_pct=1000,sustained_grade_pct=1000,max_side_slope_pct=1000)
    for _ in range(200):
        p,q=rng.uniform(5,110,2),rng.uniform(5,110,2)
        try:
            m=evaluate_segment(t,straight(p,q,.5),c)
        except InvalidRoute:
            continue
        rise=m['elevations'][-1]-m['elevations'][0]
        assert lower_bound(float(np.linalg.norm(q-p)),rise,w.grade,w.ascent,w.descent,c.max_grade_pct)<=objective_cost(m,w)
    for _ in range(500):
        # h(a->c) <= h(a->b) + h(b->c) for straight-line distances and net rises along any triangle.
        a,b,e=rng.uniform(0,1000,(3,2)); za,zb,ze=rng.uniform(0,300,3)
        h=lambda p,q,zp,zq: lower_bound(float(np.linalg.norm(q-p)),zq-zp,w.grade,w.ascent,w.descent,35)
        assert h(a,e,za,ze)<=h(a,b,za,zb)+h(b,e,zb,ze)+1e-6


def test_exact_endpoint_and_empty_route():
    t=flat()
    with pytest.raises(InvalidRoute,match='endpoint'):
        validate_route(t,[straight((10,10),(80,80),2)],(1,1),(9,9),limits())
    assert solve(t,start=(1,1),goal=(1,1)).metrics['distance_m']==0


def test_unknown_and_diagonal_barriers():
    t=flat();t.blocked[5,:]=True
    assert solve(t).status=='infeasible'
    t=flat();t.blocked[1,2]=t.blocked[2,1]=True
    with pytest.raises(InvalidRoute):
        evaluate_segment(t,straight((10,10),(20,20),2),limits())
    z=np.zeros((8,8));z[4,:]=np.nan
    t=Terrain(z,10,10)
    assert solve(t,goal=(6,6)).status=='infeasible'
    assert solve(t,start=(4,1),goal=(6,6)).status=='missing_data'


def test_uphill_downhill_objective_and_grade():
    z=np.tile(np.arange(10),(10,1)).astype(float)
    t=Terrain(z,10,10)
    up=evaluate_segment(t,straight((10,20),(70,20),2),limits())
    down=evaluate_segment(t,straight((70,20),(10,20),2),limits())
    assert up['ascent_m']==pytest.approx(6)
    assert down['descent_m']==pytest.approx(6)
    assert up['max_grade_pct']==pytest.approx(10)
    assert objective_cost(up,Weights())>objective_cost(down,Weights())
    with pytest.raises(InvalidRoute,match='grade'):
        evaluate_segment(t,straight((10,20),(70,20),2),limits(max_grade_pct=9))


def test_climbing_weights_take_longer_lower_ascent_route():
    z=np.zeros((15,15));z[5:10,5:10]=5
    t=Terrain(z,10,10)
    c=limits(max_grade_pct=100,sustained_grade_pct=100,max_side_slope_pct=100)
    short=search(t,(7,2),(7,12),c,DISTANCE,construction=False)
    gentle=search(t,(7,2),(7,12),c,replace(DISTANCE,ascent=100,descent=100),construction=False)
    assert short.optimal and gentle.optimal
    assert gentle.metrics['distance_m']>short.metrics['distance_m']
    assert gentle.metrics['ascent_m']<short.metrics['ascent_m']


def test_steep_recovery_cannot_be_diluted():
    c=limits(sustained_grade_pct=5,max_steep_m=20,recovery_m=10)
    m=lambda d,g:{'distances':np.array(d),'grades':np.array(g)}
    s,r,_=advance_steep(m([15,5],[.1,0]),c)
    assert (s,r)==(15,5)
    with pytest.raises(InvalidRoute,match='sustained'):
        advance_steep(m([6],[.1]),c,s,r)
    s,r,_=advance_steep(m([5,15],[0,.1]),c,s,r)
    assert (s,r)==(15,0)


def test_curve_turn_radius_and_interior_obstacle():
    segment=bezier((30,30),(70,70),0,math.pi/2,1)
    t=flat((12,12))
    m=evaluate_segment(t,segment,limits(min_turn_radius_m=5))
    assert m['max_curvature']>0
    with pytest.raises(InvalidRoute,match='radius'):
        evaluate_segment(t,segment,limits(min_turn_radius_m=100))
    t.blocked[t.cell(segment.points[len(segment.points)//2])]=True
    with pytest.raises(InvalidRoute): evaluate_segment(t,segment,limits())


def test_switchback_primitives_join_with_continuous_tangents():
    library=primitives(5,5,5)
    first=next(p for p in library[0] if p[2]==4)
    second=next(p for p in library[4] if p[2]==8)
    from aco_router.terrain import Segment
    offset=np.array([100,100])
    a=Segment(first[3].points+offset,first[3].headings,first[3].curvature)
    b=Segment(second[3].points+a.points[-1],second[3].headings,second[3].curvature)
    goal=flat((80,80),5,5).cell(b.points[-1])
    m=validate_route(flat((80,80),5,5),[a,b],(20,20),goal,limits(min_turn_radius_m=5))
    assert m['min_turn_radius_m']>=5
    assert math.cos(b.headings[-1])<-.99


def test_construction_search_and_reference():
    t=flat((10,10),5,5)
    c=limits(min_turn_radius_m=2)
    a=search(t,(2,2),(7,6),c,Weights(),time_limit_s=10)
    d=search(t,(2,2),(7,6),c,Weights(),time_limit_s=10,heuristic=False)
    assert a.metrics and d.metrics
    assert a.metrics['objective_cost']==pytest.approx(d.metrics['objective_cost'])
    assert a.optimal and d.optimal


def test_stream_crossings_count_entry_not_samples():
    t=flat();t.streams[:,4:6]=True
    m=evaluate_segment(t,straight((10,30),(90,30),1),limits())
    assert m['stream_crossings']==1
    assert objective_cost(m,Weights())==pytest.approx(m['distance_m']+Weights().stream_crossing)


@pytest.mark.parametrize('kwargs,status',[(dict(cancelled=lambda:True),'cancelled'),(dict(time_limit_s=0),'time_limit'),(dict(memory_limit_mb=.001),'memory_limit')])
def test_resource_limits(kwargs,status):
    assert solve(flat(),**kwargs).status==status


def test_timeout_keeps_valid_incumbent_without_optimality():
    t=flat();inc=[straight((10,10),(90,90),2)]
    result=solve(t,time_limit_s=0,incumbent=inc)
    assert result.status=='time_limit' and result.metrics and not result.optimal


def test_candidate_is_checkpointed_before_proof():
    checkpoints=[]
    result=solve(flat(),candidate=lambda segments,metrics:checkpoints.append(metrics['distance_m']))
    assert checkpoints and checkpoints[-1]==pytest.approx(result.metrics['distance_m'])


def test_weighted_candidate_never_claims_a_lower_bound_or_optimality():
    t=flat()
    seed=solve(t,heuristic_weight=3)
    assert seed.metrics and not seed.optimal and seed.lower_bound is None
    proven=solve(t,incumbent=seed.segments)
    assert proven.optimal and proven.metrics['distance_m']==pytest.approx(seed.metrics['distance_m'])


def test_corridor_never_claims_global_optimality():
    t=flat();mask=corridor_mask([[10,10],[90,90]],t.elevation.shape,10,10,20)
    result=solve(t,corridor=mask)
    assert result.metrics and not result.optimal


def test_configuration_strictness(tmp_path):
    assert Settings.from_dict({'profile':'reasonably_fit'}).constraints.max_grade_pct==25
    assert Settings(profile='reasonably_fit').constraints.max_grade_pct==25
    for data in ({'alpha':1},{'resolution_m':0},{'time_limit_s':float('nan')},{'weights':{'grade':-1}},{'constraints':{'max_grade_pct':2,'sustained_grade_pct':8}},
                 {'resolution_m':'fine'},{'buffer_m':-5},{'auto_buffer_min_m':6000},{'auto_buffer_factor':-1},{'calibration_runs':0},{'max_download_gb':0}):
        with pytest.raises(ValueError): Settings.from_dict(data)
    path=tmp_path/'old.ini';path.write_text('[ACO]\nnum_ants=20\n')
    with pytest.raises(ValueError,match='Obsolete'): Settings.from_ini(path)
    assert Settings.from_ini('config.ini').to_dict()==Settings.from_ini('config.ini.template').to_dict()
    assert Settings.from_ini('config.ini').resolution_m=='auto' and Settings.from_ini('config.ini').buffer_m=='auto'
    for key,version in (('online_layers','3.2'),('mode','4.0'),('coarse_factor','4.0'),('corridor_count','4.0')):
        with pytest.raises(ValueError,match=f'Removed in {version}'): Settings.from_dict({key:1})
        path=tmp_path/'removed.ini';path.write_text(f'[planner]\n{key} = 1\n')
        with pytest.raises(ValueError,match=f'Removed in {version}'): Settings.from_ini(path)
    # Alternatives are back (4.0) with validated values.
    assert Settings.from_ini('config.ini').alternatives and Settings.from_ini('config.ini').max_cost_increase_pct==25
    for data in ({'alternatives':1},{'max_cost_increase_pct':-1},{'max_overlap_pct':0},{'alternative_separation_m':0}):
        with pytest.raises(ValueError): Settings.from_dict(data)
    with pytest.raises(ValueError,match='Removed in 3.3'): Settings.from_dict({'objectives':['shortest']})
    path=tmp_path/'removed.ini';path.write_text('[planner]\nobjectives = shortest\n')
    with pytest.raises(ValueError,match='Removed in 3.3'): Settings.from_ini(path)


@pytest.fixture
def local_settings(tmp_path):
    data=tmp_path/'dem';data.mkdir()
    # Flat adjacent tiles in the southern hemisphere test automatic CRS selection.
    for i in range(2):
        with rasterio.open(data/f'{i}.tif','w',driver='GTiff',width=20,height=30,count=1,dtype='float32',crs='EPSG:32710',transform=from_origin(500000+i*200,4500000,10,10),nodata=-9999) as dst:
            dst.write(np.full((30,20),100,np.float32),1)
    from pyproj import Transformer
    tr=Transformer.from_crs(32710,4326,always_xy=True)
    lon,lat=tr.transform(500055,4499845);elon,elat=tr.transform(500345,4499845)
    return Settings.from_dict(dict(start_lat=lat,start_lon=lon,end_lat=elat,end_lon=elon,data_dir=str(data),work_dir=str(tmp_path/'work'),resolution_m=10,buffer_m=40,time_limit_s=5,construction=False,constraints={'min_turn_radius_m':0}))


def test_windowed_preparation_cache_tile_boundary_and_export(local_settings):
    settings=local_settings
    dem,metadata,ends,_=prepare_dem(settings)
    assert metadata['crs']=='EPSG:32710'
    assert dem.shape[0]<30 and len(metadata['sources'])==2
    assert np.allclose(dem,100)
    assert not metadata['cache_hit'] and prepare_dem(settings)[1]['cache_hit']
    result=find_routes(settings)
    assert result['status']=='valid' and len(result['routes'])==1
    assert result['routes'][0]['optimal'] and result['search']['status']=='valid'
    assert any('Unavailable' in w for w in result['warnings'])
    output=geojson(result)
    coordinates=output['features'][0]['geometry']['coordinates']
    assert coordinates[0][:2]==pytest.approx([settings.start_lon,settings.start_lat],abs=.00015)
    assert coordinates[-1][:2]==pytest.approx([settings.end_lon,settings.end_lat],abs=.00015)
    doc=ET.fromstring(gpx(result));assert len(doc.findall('.//{*}trkpt'))==len(coordinates)
    assert all(p[2]==pytest.approx(100) for p in coordinates)


def test_preparation_memory_guard(local_settings):
    with pytest.raises(MemoryError): prepare_dem(replace(local_settings,memory_limit_mb=.001))


class Reply:
    def __init__(self,data): self.data=data
    def raise_for_status(self): pass
    def json(self): return self.data


def test_layers_mock_pagination_and_cache(local_settings):
    class Session:
        calls=0
        def get(self,url,params,timeout):
            self.calls+=1
            return Reply({'type':'FeatureCollection','features':[{'type':'Feature','geometry':None,'properties':{}}], 'numberMatched':2})
    session=Session();settings=local_settings
    layers=load_layers(settings,session)
    assert session.calls==10 and all(len(v['features'])==2 for v in layers.values())
    load_layers(settings,session);assert session.calls==10


def test_failed_layers_are_not_empty_available_data(local_settings):
    class Session:
        def get(self,*args,**kwargs): raise ValueError('service unavailable')
    layers=load_layers(local_settings,Session())
    assert all(v['status']=='unavailable' for v in layers.values())


def test_lidar_discovery_pagination():
    class Session:
        def get(self,url,params,timeout):
            offset=params.get('resultOffset',0)
            return Reply({'features':[{'attributes':{'s3Url':url+str(offset)}}],'exceededTransferLimit':offset==0})
    assert len(discover_lidar([-118,49,-117,50],Session()))==4


def test_download_budget_cancellation_and_cache(local_settings,monkeypatch):
    from aco_router import geodata
    tile={'s3Url':'https://nrs.objectstore.gov.bc.ca/test/dem.tif','filename':'dem.tif'}
    monkeypatch.setattr(geodata,'discover_lidar',lambda *args:[tile])
    content=next(Path(local_settings.data_dir).glob('*.tif')).read_bytes()
    class Download:
        def __enter__(self): return self
        def __exit__(self,*args): pass
        def raise_for_status(self): pass
        def iter_content(self,size): yield content
    class Session:
        calls=0
        def get(self,*args,**kwargs): self.calls+=1;return Download()
    session=Session()
    capped=geodata.acquire_lidar(local_settings,max_bytes=1,session=session)
    assert capped['budget_exceeded'] and not capped['files'] and capped['downloaded_bytes']==0
    with pytest.raises(InterruptedError):
        geodata.acquire_lidar(local_settings,cancelled=lambda:True,session=session)
    result=geodata.acquire_lidar(local_settings,session=session)
    assert result['tiles']==1 and result['downloaded_bytes']==len(content)
    calls=session.calls
    assert geodata.acquire_lidar(local_settings,session=session)['downloaded_bytes']==0
    assert session.calls==calls
    assert not list((Path(local_settings.work_dir)/'downloads').glob('*.part'))


def test_water_rasterization_blocks_polygon(local_settings):
    dem,metadata,_,_=prepare_dem(local_settings)
    ring=to_wgs84([[50,10],[100,10],[100,60],[50,60],[50,10]],metadata)
    layers={'lakes':{'features':[{'geometry':{'type':'Polygon','coordinates':[ring]}}]}}
    t=terrain_with_layers(dem,metadata,layers)
    assert t.blocked[3,7]


def test_api_validation_origin_and_static(local_settings):
    with TestClient(create_app(local_settings)) as client:
        assert client.get('/').status_code==200
        assert client.get('/leaflet.js').status_code==200
        assert client.get('/api/settings').json()['profiles']['beginner']
        assert client.post('/api/coverage',json=local_settings.to_dict()).status_code==200
        assert client.post('/api/jobs',json={'settings':{'alpha':1}}).status_code==422
        assert client.post('/api/jobs',json={},headers={'Origin':'https://other.example'}).status_code==403
        assert client.get('/api/jobs/not-a-uuid').status_code==404
        assert client.post('/api/log',json={'events':[{'event':'click','target':'search'}]}).status_code==204
    records=[json.loads(line) for line in (Path(local_settings.work_dir)/'logs'/'diagnostics.jsonl').read_text().splitlines()]
    assert {'source':'client','event':'click','target':'search'}.items()<=records[-1].items()
    assert any(r['event']=='http_error' and r['status']==422 for r in records)
    assert any(r['event']=='request' and r['path']=='/api/coverage' and r['status']==200 for r in records)
    assert not any(r.get('path')=='/api/log' for r in records)


def test_real_worker_lifecycle_and_exports(local_settings):
    with TestClient(create_app(local_settings)) as client:
        response=client.post('/api/jobs',json={'settings':local_settings.to_dict()})
        assert response.status_code==202
        job=response.json()['id']
        for _ in range(150):
            response=client.get('/api/jobs/'+job).json()
            if response['state']!='running': break
            time.sleep(.1)
        assert response['state']=='finished',response
        assert response['result']['routes']
        for format in ('json','settings','gpx','geojson'):
            assert client.get(f'/api/jobs/{job}/export/{format}').status_code==200
    records=[json.loads(line) for line in (Path(local_settings.work_dir)/'logs'/'diagnostics.jsonl').read_text().splitlines()]
    assert any(r['source']=='job' and r['event']=='finished' and r['job']==job and r['routes'] for r in records)


# --- Gap report 01 acceptance tests -------------------------------------------------
from aco_router.settings import PROFILES
from aco_router.planner import coarsen
from aco_router.geodata import from_wgs84, MissingData
from aco_router.validation import check_export, _pixels
from pyproj import Geod


def write_tif(path, z, crs='EPSG:32611', x0=450000, y0=5500000, res=10):
    z = np.asarray(z, np.float32)
    with rasterio.open(path, 'w', driver='GTiff', width=z.shape[1], height=z.shape[0], count=1, dtype='float32',
                       crs=crs, transform=from_origin(x0, y0, res, res), nodata=-9999) as dst:
        dst.write(np.where(np.isfinite(z), z, -9999).astype(np.float32), 1)


def lonlat(x, y, crs=32611):
    from pyproj import Transformer
    return Transformer.from_crs(crs, 4326, always_xy=True).transform(x, y)


def profile_limits(name, **kwargs):
    return replace(Constraints(**PROFILES[name]), min_turn_radius_m=0, **kwargs)


def test_profile_changes_feasibility_predictably():
    # A 22% ramp: steeper than beginner allows even diagonally, within reasonably_fit limits.
    t = Terrain(np.tile((np.arange(10)*2.2)[:, None], (1, 2)), 10, 10)
    beginner = search(t, (1, 0), (8, 0), profile_limits('beginner'), Weights(), construction=False)
    fit = search(t, (1, 0), (8, 0), profile_limits('reasonably_fit'), Weights(), construction=False)
    assert beginner.status == 'infeasible'
    assert fit.status == 'valid' and fit.metrics['max_grade_pct'] <= 25


def test_side_slope_weight_avoids_cross_slope():
    z = np.clip(np.arange(15)*3., 9, 33)[:, None]*np.ones((1, 21))
    t = Terrain(z, 10, 10)
    c = limits(max_grade_pct=100, sustained_grade_pct=100, max_side_slope_pct=100)
    short = search(t, (7, 1), (7, 19), c, DISTANCE, construction=False)
    build = search(t, (7, 1), (7, 19), c, replace(DISTANCE, side_slope=3), construction=False)
    assert short.optimal and build.optimal
    assert build.metrics['side_exposure_m'] < short.metrics['side_exposure_m']
    assert build.metrics['distance_m'] > short.metrics['distance_m']


def test_curvature_weight_reduces_turning():
    t = flat((30, 30), 5, 5)
    t.blocked[10:20, 14] = True
    c = limits(min_turn_radius_m=5)
    short = search(t, (15, 3), (15, 26), c, DISTANCE, time_limit_s=60)
    build = search(t, (15, 3), (15, 26), c, replace(DISTANCE, curvature=1000), time_limit_s=60)
    assert short.optimal and build.optimal
    assert build.metrics['curvature_rad'] < short.metrics['curvature_rad']


def test_switchback_search_on_narrow_slope():
    # 30% plane, 60 m wide: steep runs above 12% are capped at 30 m, so the climb must
    # traverse below the sustained grade and reverse direction to stay inside the slope.
    t = Terrain(np.tile((np.arange(40)[::-1]*1.5)[:, None], (1, 12)), 5, 5)
    c = limits(max_grade_pct=35, sustained_grade_pct=12, max_steep_m=30, recovery_m=10, min_turn_radius_m=5, max_side_slope_pct=100)
    result = search(t, (37, 6), (2, 6), c, DISTANCE, time_limit_s=120)
    assert result.status == 'valid' and result.optimal, result.status
    m = result.metrics
    assert m['distance_m'] > 1.5*35*5
    assert m['min_turn_radius_m'] >= 5*(1-1e-6) and m['max_grade_pct'] <= 35 and m['max_steep_m'] <= 30
    headings = np.concatenate([s.headings for s in result.segments])
    east = np.cos(headings) > .9
    west = np.cos(headings) < -.9
    assert east.any() and west.any(), 'route never reverses its traverse direction'


def test_steep_sections_listed_with_recovery_semantics():
    z = np.tile(np.r_[np.zeros(3), np.arange(1, 6)*1.0, np.full(4, 5.)], (3, 1))
    t = Terrain(z, 10, 10)
    m = validate_route(t, [straight((0, 10), (110, 10), 2)], (1, 0), (1, 11), limits(sustained_grade_pct=5, max_steep_m=100, recovery_m=15))
    assert len(m['steep_sections']) == 1
    section = m['steep_sections'][0]
    assert section['length_m'] == pytest.approx(m['max_steep_m']) and section['max_grade_pct'] > 5


def test_coarsen_keeps_thin_barriers():
    t = flat((16, 16))
    t.blocked[:, 10] = True
    t.blocked[5, 10] = False
    coarse = coarsen(t, 4)
    assert coarse.blocked[:, 2].all()
    assert coarse.dx == 40 and coarse.elevation.shape == (4, 4)
    nan = np.zeros((8, 8)); nan[1, 1] = np.nan
    assert coarsen(Terrain(nan, 10, 10), 4).blocked[0, 0]


@pytest.fixture
def obstacle_settings(tmp_path):
    data = tmp_path/'dem'; data.mkdir()
    z = np.full((70, 70), 100.); z[25:45, 30:40] = np.nan
    write_tif(data/'obstacle.tif', z)
    slon, slat = lonlat(450000+105, 5500000-355)
    elon, elat = lonlat(450000+605, 5500000-355)
    return Settings.from_dict(dict(start_lat=slat, start_lon=slon, end_lat=elat, end_lon=elon, data_dir=str(data),
                                   work_dir=str(tmp_path/'work'), resolution_m=10, buffer_m=150, time_limit_s=30,
                                   construction=False, constraints={'min_turn_radius_m': 0}, corridor_width_m=30))


def test_screen_finds_both_corridors_around_an_obstacle(obstacle_settings):
    # A no-data block between the endpoints: north and south of it are two equally good corridors.
    result = find_routes(obstacle_settings)
    assert result['status'] == 'valid'
    screen_record = result['screen']
    assert screen_record['corridors'] >= 2 and screen_record['complete'] and screen_record['overlay']['url'].startswith('data:image/png')
    routes = result['routes']
    assert [r['rank'] for r in routes] == list(range(1, len(routes)+1)) and len({r['corridor_id'] for r in routes}) == len(routes) >= 2
    assert all(r['validated'] and r['gap_pct'] <= 25 for r in routes)
    assert [r['cost'] for r in routes] == sorted(r['cost'] for r in routes)
    # Lines pass on both sides of the block (rows 25-45 of the DEM, centred on the endpoints' row).
    ys = [np.mean([lat for _, lat in r['coordinates']]) for r in routes]
    assert min(ys) < obstacle_settings.start_lat < max(ys)
    # The whole-area proof completes on this small grid, so the best route is optimal.
    assert screen_record['proof']['status'] == 'valid' and routes[0]['optimal'] and not routes[1]['optimal']
    best_only = find_routes(replace(obstacle_settings, alternatives=False))
    assert len(best_only['routes']) == 1 and best_only['routes'][0]['cost'] == pytest.approx(routes[0]['cost'])
    names = [n.text for n in ET.fromstring(gpx(result)).iter('{http://www.topografix.com/GPX/1/1}name')]
    assert names[0] == 'Trail alignment' and names[1].startswith('Alternative 1')


def test_planner_cancel_keeps_validated_candidate(obstacle_settings):
    state = {'cancel': False}
    def publish(result):
        if result.get('routes'):
            state['cancel'] = True
    result = find_routes(obstacle_settings, cancelled=lambda: state['cancel'], publish=publish)
    assert result['status'] == 'cancelled'
    assert result['routes'] and result['routes'][0]['validated'] and not result['routes'][0]['optimal']


def test_cost_terms_add_up_to_route_cost(local_settings):
    route = find_routes(local_settings)['routes'][0]
    assert set(route['cost_terms']) == {'distance'} | set(asdict(Weights()))
    assert sum(route['cost_terms'].values()) == pytest.approx(route['cost'])


def test_export_interior_accuracy_and_scale_factor(local_settings):
    result = find_routes(local_settings)
    route = result['routes'][0]
    coordinates = geojson(result)['features'][0]['geometry']['coordinates']
    gpx_points = [(float(p.get('lon')), float(p.get('lat'))) for p in ET.fromstring(gpx(result)).findall('.//{*}trkpt')]
    assert [tuple(p[:2]) for p in coordinates] == pytest.approx(gpx_points, abs=1e-12)
    # The flat fixture's optimum runs due east along one row: every vertex lies on it.
    local = from_wgs84(coordinates, result['metadata'])
    assert np.allclose(local[:, 1], local[0, 1], atol=.01)
    assert np.all(np.diff(local[:, 0]) > 0)
    geod = Geod(ellps='WGS84')
    # Snapping moves endpoints at most half a cell diagonal in grid metres (ground = grid / k).
    half_diagonal = math.sqrt(2)/2*local_settings.resolution_m/result['metadata']['grid_scale_factor']*(1+1e-6)
    assert geod.inv(*coordinates[0][:2], local_settings.start_lon, local_settings.start_lat)[2] <= half_diagonal
    assert geod.inv(*coordinates[-1][:2], local_settings.end_lon, local_settings.end_lat)[2] <= half_diagonal
    ground = geod.inv(*coordinates[0][:2], *coordinates[-1][:2])[2]
    assert route['metrics']['distance_m'] == pytest.approx(ground, rel=1e-4)
    assert result['metadata']['grid_scale_factor'] != 1


def test_missing_coverage_and_nodata_endpoint(local_settings):
    far = replace(local_settings, start_lat=local_settings.start_lat+1, end_lat=local_settings.end_lat+1)
    with pytest.raises(MissingData):
        prepare_dem(far)
    assert find_routes(far)['status'] == 'missing_data'
    source = next(Path(local_settings.data_dir).glob('0.tif'))
    with rasterio.open(source, 'r+') as dst:
        z = dst.read(1); z[14:17, 4:7] = -9999; dst.write(z, 1)
    result = find_routes(local_settings)
    assert result['status'] == 'missing_data'
    assert any('Start cell is blocked by unknown elevation' in w for w in result['warnings'])


@pytest.mark.filterwarnings("ignore::rasterio.errors.NotGeoreferencedWarning")
def test_raster_without_crs_is_reported(local_settings):
    with rasterio.open(Path(local_settings.data_dir)/'nocrs.tif', 'w', driver='GTiff', width=4, height=4, count=1, dtype='float32') as dst:
        dst.write(np.zeros((4, 4), np.float32), 1)
    result = find_routes(local_settings)
    assert any(s['path'].endswith('nocrs.tif') for s in result['metadata']['skipped_sources'])
    assert any('Skipped elevation sources' in w for w in result['warnings'])


def test_lidar_overrides_finer_non_lidar(tmp_path):
    data = tmp_path/'dem'; data.mkdir(); downloads = tmp_path/'work'/'downloads'; downloads.mkdir(parents=True)
    write_tif(data/'fine.tif', np.full((60, 60), 100.), res=5)
    write_tif(downloads/'lidar.tif', np.full((30, 30), 200.), res=10)
    slon, slat = lonlat(450100, 5499900); elon, elat = lonlat(450200, 5499900)
    settings = Settings.from_dict(dict(start_lat=slat, start_lon=slon, end_lat=elat, end_lon=elon, data_dir=str(data),
                                       work_dir=str(tmp_path/'work'), resolution_m=10, buffer_m=30))
    dem, metadata, _, _ = prepare_dem(settings)
    assert np.allclose(dem, 200)
    assert [s['lidar'] for s in metadata['sources']].count(True) == 1


def test_obsolete_aco_json_is_rejected():
    with pytest.raises(ValueError, match='Obsolete'):
        Settings.from_dict({'num_ants': 10})
    with pytest.raises(ValueError, match='Obsolete'):
        Settings.from_dict({'use_gpu': True, 'profile': 'beginner'})


def test_independent_validator_rejects_bad_exports(local_settings):
    result = find_routes(local_settings)
    route, metadata = result['routes'][0], result['metadata']
    dem, _, _, _ = prepare_dem(local_settings)
    terrain = terrain_with_layers(dem, metadata, {})
    assert check_export(route['coordinates'], terrain.elevation, terrain.blocked, metadata, local_settings) == []
    local = from_wgs84(route['coordinates'], metadata)
    middle = len(local)//2
    blocked = terrain.blocked.copy(); blocked[terrain.cell(local[middle])] = True
    assert any('barrier' in e for e in check_export(route['coordinates'], terrain.elevation, blocked, metadata, local_settings))
    steep = terrain.elevation.copy(); steep[:, terrain.cell(local[middle])[1]:] += 50
    assert any('grade' in e for e in check_export(route['coordinates'], steep, terrain.blocked, metadata, local_settings))
    moved = [list(p) for p in route['coordinates']]; moved[-1] = [moved[-1][0]+.001, moved[-1][1]]
    assert any(e.startswith('end is') for e in check_export(moved, terrain.elevation, terrain.blocked, metadata, local_settings))


def test_validator_cell_uses_the_search_tie_rule():
    from aco_router.validation import _cell
    t = Terrain(np.zeros((8, 8)), 10, 10)
    for k in range(1, 6):
        _, rr, cc = t.sample(np.array([[(k+.5)*10, (k+.5)*10]]))
        # The WGS84 round trip brings a point on a cell boundary back ~1e-10 cells short of it.
        assert _cell(np.array([k+.5-1e-10])).tolist() == rr.tolist() == cc.tolist() == [k+1]
        assert _cell(np.array([k+.5+1e-10, k+.4, k+.6])).tolist() == [k+1, k, k+1]


def test_route_through_cell_corners_takes_the_search_cell(local_settings):
    dem, metadata, _, _ = prepare_dem(local_settings)
    t = terrain_with_layers(dem, metadata, {})
    z = np.zeros_like(t.elevation)
    z[4], z[5], z[6:] = 10, 20, 10  # side slope 100% on row 4, 0% on row 5
    # Vertices on the corners between rows 4 and 5: the search takes row 5 (round half up), where the route passes.
    points = [[(m+.5)*t.dx, 4.5*t.dy] for m in range(2, 31)]
    coordinates = to_wgs84(points, metadata)
    row, _ = _pixels(coordinates, metadata)
    assert np.any(np.floor(row+.5) == 4)  # the round trip puts some corners on the failing row's side
    _, rr, _ = Terrain(z, t.dx, t.dy).sample(np.asarray(points))
    assert set(rr.tolist()) == {5}
    (slon, slat), (elon, elat) = coordinates[0], coordinates[-1]
    settings = replace(local_settings, start_lat=slat, start_lon=slon, end_lat=elat, end_lon=elon,
                       constraints=limits(max_side_slope_pct=50))
    assert check_export(coordinates, z, t.blocked, metadata, settings) == []
    steep = z.copy(); steep[6:] = 40  # now row 5 fails too
    assert any('side slope' in e for e in check_export(coordinates, steep, t.blocked, metadata, settings))


def test_api_cancel_job(obstacle_settings):
    with TestClient(create_app(obstacle_settings)) as client:
        job = client.post('/api/jobs', json={'settings': replace(obstacle_settings, time_limit_s=60).to_dict()}).json()['id']
        assert client.post(f'/api/jobs/{job}/cancel').status_code == 202
        for _ in range(300):
            response = client.get('/api/jobs/'+job).json()
            if response['state'] != 'running': break
            time.sleep(.1)
        assert response['state'] == 'finished' and response['outcome'] == 'cancelled', response
        assert client.get(f'/api/jobs/{job}/export/json').status_code == 200
        assert client.get(f'/api/jobs/{job}/export/gpx').status_code == 409


# --- Search-area bound ----------------------------------------------------------------
from aco_router.planner import exit_bound, proving_margin


def test_exit_bound_and_proving_margin():
    t = flat((11, 11))  # 100 m square; start 20 m and goal 80 m from the west edge
    assert exit_bound(t, (5, 2), (5, 8), Weights()) == pytest.approx(100)
    assert proving_margin(t, (5, 2), (5, 8), Weights(), 60) == 0
    assert proving_margin(t, (5, 2), (5, 8), Weights(), 150) == pytest.approx(25, abs=1e-6)
    t = Terrain(np.tile(np.linspace(0, 10, 11), (11, 1)), 10, 10)  # goal 6 m higher than start
    # Length 100 m, ascent 6 m, and grade^2 exposure of at least 6^2/100 (Cauchy-Schwarz).
    assert exit_bound(t, (5, 2), (5, 8), Weights(ascent=4)) == pytest.approx(100 + 150*36/100 + 4*6)
    assert exit_bound(t, (5, 2), (5, 8), Weights(grade=0, ascent=4)) == pytest.approx(100 + 4*6)


# --- 3.2: per-route budget, profile escalation, automatic data, recommendations, calibration ---
from aco_router.settings import harder_profile
from aco_router.geodata import resolve_auto
from aco_router.planner import budget_recommendation, nice_resolution
from aco_router.calibration import variants, variant_settings


def test_four_profiles_ordered_for_escalation():
    assert list(PROFILES) == ['easy', 'beginner', 'reasonably_fit', 'advanced']
    assert [harder_profile(p) for p in PROFILES] == ['beginner', 'reasonably_fit', 'advanced', None]
    limits_ = [PROFILES[p]['max_grade_pct'] for p in PROFILES]
    assert limits_ == sorted(limits_)


def test_budget_is_per_profile_attempt(ramp_settings, monkeypatch):
    from aco_router import planner
    real, budgets = planner.solve_route, []
    def spy(terrain, start, goal, settings, deadline, *args, **kwargs):
        budgets.append((settings.profile, deadline - time.monotonic()))
        return real(terrain, start, goal, settings, deadline, *args, **kwargs)
    monkeypatch.setattr(planner, 'solve_route', spy)
    find_routes(ramp_settings)
    # Loop repairs re-solve within the attempt's deadline, so only each profile's first call starts a fresh budget.
    firsts = {}
    for profile, budget in budgets:
        firsts.setdefault(profile, budget)
    assert list(firsts) == ['beginner', 'reasonably_fit']
    assert all(b == pytest.approx(ramp_settings.time_limit_s, abs=.5) for b in firsts.values())


@pytest.fixture
def ramp_settings(tmp_path):
    # A 22% ramp northwards: beyond beginner even diagonally; reasonably_fit climbs it with flat recoveries.
    data = tmp_path/'dem'; data.mkdir()
    write_tif(data/'ramp.tif', np.tile((np.arange(30)[::-1]*2.2)[:, None], (1, 30)))
    slon, slat = lonlat(450000+105, 5500000-255); elon, elat = lonlat(450000+105, 5500000-55)
    return Settings.from_dict(dict(start_lat=slat, start_lon=slon, end_lat=elat, end_lon=elon, data_dir=str(data), work_dir=str(tmp_path/'work'),
                                   resolution_m=10, buffer_m=40, time_limit_s=20, construction=False,
                                   constraints={'min_turn_radius_m': 0}, weights=asdict(DISTANCE)))


@pytest.fixture
def cliff_settings(tmp_path):
    # Flat ground with the destination on top of a 300 m block: no profile can climb onto it.
    data = tmp_path/'dem'; data.mkdir()
    z = np.full((30, 30), 100.)
    z[3:8, 12:17] = 400.
    write_tif(data/'cliff.tif', z)
    slon, slat = lonlat(450000+145, 5500000-255); elon, elat = lonlat(450000+145, 5500000-55)
    return Settings.from_dict(dict(start_lat=slat, start_lon=slon, end_lat=elat, end_lon=elon, data_dir=str(data), work_dir=str(tmp_path/'work'),
                                   resolution_m=10, buffer_m=80, time_limit_s=20, construction=False, profile='advanced',
                                   constraints=asdict(profile_limits('advanced')), weights=asdict(DISTANCE), workers=1))


def test_no_route_names_the_nearest_reachable_point(cliff_settings):
    result = find_routes(cliff_settings)
    assert result['status'] == 'infeasible' and not result['routes']
    near = result['search']['profile_attempts'][-1]['diagnosis']['nearest_reachable']
    # Off the block (half-width 25 m) but next to it, on the flat ground.
    assert 20 < near['distance_m'] < 60 and near['elevation_m'] == pytest.approx(100)
    lon, lat = near['coordinates']
    assert any('closest point the screen reaches' in w and f"{near['distance_m']:.0f} m" in w and f"({lat:.5f}, {lon:.5f})" in w
               for w in result['warnings'])
    # The reported point is the reported cell's centre (rows run along y, columns along x).
    _, meta, _, _ = prepare_dem(cliff_settings)
    r, c = near['cell']
    cell_m = 10/meta['grid_scale_factor']  # the search grid's spacing in local ground metres
    assert from_wgs84([[lon, lat]], meta)[0] == pytest.approx([c*cell_m, r*cell_m], abs=1e-3)
    moved = find_routes(replace(cliff_settings, end_lon=lon, end_lat=lat))
    assert moved['status'] == 'valid' and moved['routes'][0]['validated']


def test_no_route_escalates_to_next_profile(ramp_settings):
    result = find_routes(ramp_settings)
    assert result['status'] == 'valid'
    route = result['routes'][0]
    assert route['profile'] == 'reasonably_fit' and route['escalated_from'] == 'beginner'
    assert [a['profile'] for a in result['search']['profile_attempts']] == ['beginner', 'reasonably_fit']
    assert result['search']['profile_attempts'][0]['status'] == 'infeasible'
    assert result['routes'][0]['metrics']['max_grade_pct'] > PROFILES['beginner']['max_grade_pct']
    assert any('found under reasonably_fit' in w for w in result['warnings'])
    # The grid optimum "recovers" with out-and-back stubs; the repair re-search removes them.
    assert result['routes'][0]['metrics']['self_crossings'] == 0 and result['routes'][0]['validated']
    assert route['loop_repairs'] >= 1 and not route['optimal']
    assert 'Trail alignment (reasonably_fit)' in [n.text for n in ET.fromstring(gpx(result)).iter('{http://www.topografix.com/GPX/1/1}name')]
    # Already the hardest profile: nothing to escalate to.
    hardest = find_routes(replace(ramp_settings, profile='advanced', constraints=profile_limits('advanced')))
    assert len(hardest['search']['profile_attempts']) == 1


def test_calibration_resolution_floor_and_escalation(ramp_settings):
    # The floor coarsens the resolved resolution but never refines it below the data.
    assert find_routes(ramp_settings, min_resolution_m=20)['auto']['resolution_m'] == 20
    assert find_routes(ramp_settings, min_resolution_m=5)['auto']['resolution_m'] == 10
    # Calibration escalates only on a proven absence of routes, not on a time limit.
    from aco_router.calibration import CALIBRATION_ESCALATE
    assert 'time_limit' not in CALIBRATION_ESCALATE and 'infeasible' in CALIBRATION_ESCALATE
    assert len(find_routes(ramp_settings, escalate=())['search']['profile_attempts']) == 1


def test_blocked_endpoint_does_not_escalate(local_settings):
    source = next(Path(local_settings.data_dir).glob('0.tif'))
    with rasterio.open(source, 'r+') as dst:
        z = dst.read(1); z[14:17, 4:7] = -9999; dst.write(z, 1)
    result = find_routes(local_settings)
    assert len(result['search']['profile_attempts']) == 1


def test_auto_resolution_and_buffer_follow_finest_coverage(tmp_path):
    """The finest class fixes the spacing; the buffer is the widest margin all data cover (here the 6 km coarse
    tile: auto_buffer_max_m), and the fine class's own margin is recorded as class_buffer_m (it used to be the buffer)."""
    data = tmp_path/'dem'; data.mkdir()
    write_tif(data/'coarse.tif', np.full((300, 300), 100.), x0=447000, y0=5503000, res=20)  # 6 km square
    write_tif(data/'fine.tif', np.full((240, 240), 100.), x0=449400, y0=5500600, res=5)     # 1.2 km square
    slon, slat = lonlat(449900, 5500000); elon, elat = lonlat(450100, 5500000)
    base = Settings.from_dict(dict(start_lat=slat, start_lon=slon, end_lat=elat, end_lon=elon, data_dir=str(data),
                                   work_dir=str(tmp_path/'work'), auto_buffer_min_m=100, auto_buffer_max_m=1500, auto_buffer_factor=0))
    settings, auto = resolve_auto(base, mrdem=False)
    assert settings.resolution_m == 5 and settings.buffer_m == 1500 and 300 <= auto['class_buffer_m'] <= 600 and auto['native_m'] == 5
    # The fine tile cannot hold the minimum buffer: fall back to the coarser data and its wider cover.
    settings, auto = resolve_auto(replace(base, auto_buffer_min_m=700), mrdem=False)
    assert settings.resolution_m == 20 and settings.buffer_m >= 1000 and 'of the endpoints with a 700 m buffer' in auto['reason']
    # A numeric resolution keeps the class's own margin.
    settings, auto = resolve_auto(replace(base, resolution_m=5), mrdem=False)
    assert settings.buffer_m == auto['class_buffer_m'] <= 600
    # A finer LiDAR tile is used only when its download fits max_download_gb.
    ring = [list(lonlat(x, y)) for x, y in ((449000, 5499000), (451000, 5499000), (451000, 5501000), (449000, 5501000), (449000, 5499000))]
    tile = {'s3Url': 'https://nrs.objectstore.gov.bc.ca/t/a.tif', 'spacing': '1 metre', 'footprint': {'type': 'Polygon', 'coordinates': [ring]}}
    assert resolve_auto(base, [tile], {tile['s3Url']: 10**8}, mrdem=False)[0].resolution_m == 1
    skipped, auto = resolve_auto(base, [tile], {tile['s3Url']: 30*10**9}, mrdem=False)
    assert skipped.resolution_m == 5 and 'max_download_gb' in auto['reason']
    # Explicit values are kept; nothing local covers a distant area.
    assert resolve_auto(replace(base, resolution_m=7, buffer_m=90), mrdem=False)[0].resolution_m == 7
    with pytest.raises(MissingData):
        resolve_auto(replace(base, start_lat=slat+1, end_lat=elat+1), mrdem=False)


def test_auto_buffer_factor_scales_the_margin_to_the_route(tmp_path):
    """auto_buffer_cap = clamp(auto_buffer_factor × endpoint distance, auto_buffer_min_m, auto_buffer_max_m) bounds the
    auto margin in resolve_auto and search_bounds; factor 0 gives auto_buffer_max_m; numeric buffers and drawn areas ignore it."""
    from aco_router.geodata import auto_buffer_cap, search_bounds
    data = tmp_path/'dem'; data.mkdir()
    write_tif(data/'coarse.tif', np.full((300, 300), 100.), x0=447000, y0=5503000, res=20)  # 6 km square
    slon, slat = lonlat(449700, 5500000); elon, elat = lonlat(450300, 5500000)              # 600 m apart
    base = Settings.from_dict(dict(start_lat=slat, start_lon=slon, end_lat=elat, end_lon=elon, data_dir=str(data),
                                   work_dir=str(tmp_path/'work'), auto_buffer_min_m=100, auto_buffer_max_m=1500))
    assert base.auto_buffer_factor == 1
    assert auto_buffer_cap(base) == pytest.approx(600, abs=.5)
    settings, auto = resolve_auto(base, mrdem=False)
    assert settings.buffer_m == auto['buffer_m'] == auto['buffer_cap_m'] == auto_buffer_cap(base)
    # Clamped to the minimum and the maximum.
    assert auto_buffer_cap(replace(base, auto_buffer_min_m=900)) == 900
    assert resolve_auto(replace(base, auto_buffer_min_m=900), mrdem=False)[0].buffer_m == 900
    assert auto_buffer_cap(replace(base, auto_buffer_factor=4)) == 1500
    # Factor 0 keeps today's margin: the widest the data cover, up to auto_buffer_max_m.
    settings, auto = resolve_auto(replace(base, auto_buffer_factor=0), mrdem=False)
    assert settings.buffer_m == auto['buffer_cap_m'] == 1500
    # search_bounds of an auto buffer (discovery and acquisition) uses the cap; a numeric buffer is unaffected.
    _, box, _ = search_bounds(base)
    assert box[2]-box[0] == pytest.approx(600+2*auto_buffer_cap(base), abs=1e-6)
    _, box, _ = search_bounds(replace(base, buffer_m=900))
    assert box[2]-box[0] == pytest.approx(600+2*900, abs=1e-6)
    settings, auto = resolve_auto(replace(base, buffer_m=900), mrdem=False)
    assert settings.buffer_m == 900 and 'buffer_cap_m' not in auto
    # A drawn polygon sets the bounds, whatever the factor.
    ring = [list(lonlat(x, y)) for x, y in ((449000, 5499000), (451000, 5499000), (451000, 5501000), (449000, 5501000))]
    drawn = replace(base, search_polygon=ring, bounds=None)
    drawn = Settings.from_dict(drawn.to_dict())
    assert search_bounds(drawn)[2] == search_bounds(replace(drawn, auto_buffer_factor=0))[2]
    assert search_bounds(drawn)[1][2]-search_bounds(drawn)[1][0] == pytest.approx(2000, abs=50)  # the polygon box, not 600 + 2 × 600


def test_auto_margin_set_by_the_cap_keeps_the_grid_alignment(tmp_path):
    """A margin set by the cap is widened (by less than a cell) to auto_buffer_max_m − R × floor((max − cap) / R), so the
    prepared grid's cell centres are a subset of the factor-0 grid's at the same spacing; at the maximum the grids are equal."""
    from aco_router.geodata import aligned_buffer, auto_buffer_cap, prepare_dem
    data = tmp_path/'dem'; data.mkdir()
    write_tif(data/'coarse.tif', np.full((300, 300), 100.), x0=447000, y0=5503000, res=20)  # 6 km square
    slon, slat = lonlat(449700, 5500000); elon, elat = lonlat(450300, 5500050)              # about 602 m apart
    base = Settings.from_dict(dict(start_lat=slat, start_lon=slon, end_lat=elat, end_lon=elon, data_dir=str(data),
                                   work_dir=str(tmp_path/'work'), auto_buffer_min_m=100, auto_buffer_max_m=1500,
                                   time_limit_s=20, construction=False, alternatives=False, constraints={'min_turn_radius_m': 0},
                                   weights=asdict(DISTANCE)))
    cap = auto_buffer_cap(base)
    for spacing in (10., 23., 7.3):
        margin = aligned_buffer(replace(base, buffer_m=cap), spacing)
        assert cap <= margin < cap+spacing and ((1500-margin)/spacing) == pytest.approx(round((1500-margin)/spacing), abs=1e-9)
        assert aligned_buffer(replace(base, buffer_m=1500.), spacing) == 1500
        grids = [prepare_dem(replace(base, resolution_m=spacing, buffer_m=b))[1] for b in (margin, 1500.)]
        (a, _, ax, _, _, ay), (b, _, bx, _, _, by) = (g['transform'] for g in grids)
        assert a == b == spacing
        for offset in ((ax-bx)/spacing, (by-ay)/spacing):
            assert offset == pytest.approx(round(offset), abs=1e-6) and round(offset) >= 0
        assert all(m <= f for m, f in zip(grids[0]['shape'], grids[1]['shape']))
    # find_routes applies it to the grid it prepares and records the margin used next to the cap.
    result = find_routes(replace(base, resolution_m=23))
    assert result['auto']['buffer_cap_m'] == pytest.approx(cap) and result['auto']['buffer_m'] == aligned_buffer(replace(base, buffer_m=cap), 23)
    full = prepare_dem(replace(base, resolution_m=23, buffer_m=1500.))[1]['transform']
    assert ((result['metadata']['transform'][2]-full[2])/23) == pytest.approx(round((result['metadata']['transform'][2]-full[2])/23), abs=1e-6)
    # A numeric buffer is kept as given.
    assert find_routes(replace(base, resolution_m=23, buffer_m=600))['metadata']['transform'][2] == \
        prepare_dem(replace(base, resolution_m=23, buffer_m=600))[1]['transform'][2]


def test_area_warning_names_the_auto_cap():
    from aco_router.planner import area_warning
    requested = Settings()
    resolved = replace(requested, buffer_m=1400.)
    capped = area_warning(resolved, requested, {'buffer_cap_m': 1400.}, 120, 350)
    assert 'auto_buffer_factor = 1' in capped and 'buffer_m ≈ 1800' in capped
    assert 'auto_buffer_max_m = 5000' in area_warning(replace(requested, buffer_m=5000.), requested, {'buffer_cap_m': 5000.}, 120, 350)
    # A cap clamped up to auto_buffer_min_m names that setting, not the factor.
    held = area_warning(replace(requested, buffer_m=500.), requested, {'buffer_cap_m': float(requested.auto_buffer_min_m)}, 120, 350)
    assert requested.auto_buffer_min_m == 500 and 'auto_buffer_min_m = 500' in held and 'capped at' not in held
    # The data, not the cap, set a narrower margin; a numeric buffer or a drawn area never names the cap.
    assert 'capped' not in area_warning(replace(requested, buffer_m=900.), requested, {'buffer_cap_m': 1400.}, 120, 350)
    assert 'capped' not in area_warning(replace(requested, buffer_m=1400.), replace(requested, buffer_m=1400.), {}, 120, 350)
    assert 'drawn search area' in area_warning(replace(resolved, bounds=[-117.5, 49.7, -117.4, 49.8]), requested, {}, 120, 350)


def test_auto_accepts_near_complete_endpoint_coverage(tmp_path):
    """A fine tile missing a 2% strip of the minimum endpoint box is still chosen when both endpoints lie on it;
    uncovered() keeps requiring full coverage, and a tile that misses an endpoint cell is rejected."""
    data = tmp_path/'dem'; data.mkdir()
    write_tif(data/'coarse.tif', np.full((300, 300), 100.), x0=447000, y0=5503000, res=20)  # 6 km square
    # Minimum box (1000 m buffer): x 448900..451100, y 5499000..5501000. The fine tile misses its west 50 m strip (2.3%).
    write_tif(data/'fine.tif', np.full((440, 500), 100.), x0=448950, y0=5501050, res=5)     # x 448950..451450
    slon, slat = lonlat(449900, 5500000); elon, elat = lonlat(450100, 5500000)
    base = Settings.from_dict(dict(start_lat=slat, start_lon=slon, end_lat=elat, end_lon=elon, data_dir=str(data),
                                   work_dir=str(tmp_path/'work'), auto_buffer_min_m=1000, auto_buffer_max_m=1500, auto_buffer_factor=0))
    settings, auto = resolve_auto(base, mrdem=False)
    assert settings.resolution_m == 5 and auto['class_buffer_m'] == 1000 and settings.buffer_m == 1500
    only_fine = tmp_path/'fine_only'; only_fine.mkdir()
    (only_fine/'fine.tif').write_bytes((data/'fine.tif').read_bytes())
    assert uncovered(replace(base, data_dir=str(only_fine), resolution_m=5, buffer_m=1000))
    # A start in the uncovered strip: the fine class is rejected however much of the box it covers.
    wlon, wlat = lonlat(448910, 5500000)
    settings, auto = resolve_auto(replace(base, start_lon=wlon, start_lat=wlat, auto_coverage_min_pct=50), mrdem=False)
    assert settings.resolution_m == 20 and '5 m data does not cover both endpoints' in auto['reason']


def test_offline_acquisition_warns_and_continues(local_settings):
    result = find_routes(local_settings)
    assert result['status'] == 'valid'
    assert any('LidarBC discovery failed' in w for w in result['warnings'])
    assert result['auto']['dataset'] == 'manual'


def test_budget_recommendation_estimates_coarser_grid():
    settings = Settings(resolution_m=10, buffer_m=1000, time_limit_s=60, memory_limit_mb=1000)
    record = {'status': 'time_limit', 'expanded': 10**6, 'runtime_s': 60, 'lower_bound': 1100}
    # Lower bound covered 10% of the gap from h0=1000 to the 2000 incumbent: about 10x the work remains, x1.5 safety.
    assert budget_recommendation(settings, record, 2000, 1000, (1000, 0))['resolution_m'] == 40
    assert budget_recommendation(settings, record, 2000, 1000, (1000, 0), native=50)['resolution_m'] == 50
    assert nice_resolution(23.2) == 25 and nice_resolution(1, native=2) == 2
    # A proven-sufficient area with spare edge room shrinks the buffer before coarsening.
    shrunk = budget_recommendation(settings, record | {'area_sufficient': True, 'edge_distance_m': 800}, 2000, 1000, (1000, 0))
    assert shrunk['buffer_m'] == 600 and shrunk['resolution_m'] <= 40


def test_calibration_variants_are_deterministic_and_distinct():
    settings = Settings(calibration_runs=5, weights=Weights(stream_crossing=0))
    first, second = variants(settings, 'weights'), variants(settings, 'weights')
    assert first == second and len(first) == 5
    assert first[0]['label'] == 'current settings' and first[0]['values']['weights']['stream_crossing'] == 0
    assert len({json.dumps(v['values'], sort_keys=True) for v in first}) == 5
    assert any(v['values']['weights']['stream_crossing'] > 0 for v in first[1:])
    for v in first:
        run = variant_settings(settings, v)
        assert run.time_limit_s == settings.calibration_time_s and run.resolution_m == settings.resolution_m
        # Calibration runs compare weights on the cheapest corridor only.
        assert run.corridor_width_m == settings.corridor_width_m and not run.alternatives
    with pytest.raises(ValueError, match='Unknown calibration kind'):
        variants(settings, 'corridors')


def test_calibrate_job(local_settings):
    settings = replace(local_settings, calibration_runs=2, calibration_time_s=5)
    with TestClient(create_app(settings)) as client:
        job = client.post('/api/jobs', json={'kind': 'calibrate_weights', 'settings': settings.to_dict()}).json()['id']
        for _ in range(300):
            response = client.get('/api/jobs/'+job).json()
            if response['state'] != 'running': break
            time.sleep(.1)
        assert response['state'] == 'finished' and response['outcome'] == 'valid', response
        found = response['result']['variants']
        assert len(found) == 2 and all(v['result']['routes'] for v in found)
        assert found[1]['values'] != found[0]['values'] and set(found[1]['values']) == {'weights'}
        for kind in ('download', 'calibrate', 'calibrate_corridors'):  # corridor calibration was retired in 4.0
            assert client.post('/api/jobs', json={'kind': kind, 'settings': settings.to_dict()}).status_code == 422


# --- Self-crossing routes and switchback primitives -------------------------------------
from aco_router.terrain import self_crossings
from aco_router.validation import _self_touches


def test_self_crossing_detection_in_both_checks():
    cases = {
        'cross': ([[0, 0], [10, 10], [10, 0], [0, 10]], 1),
        'touch at a vertex': ([[0, 0], [10, 0], [10, 10], [5, 0], [5, -10]], 1),
        'retrace': ([[0, 0], [20, 0], [20, 5], [20, 0], [30, 0]], 1),
        'out and back': ([[0, 0], [10, 0], [20, 0], [10, 0]], 1),
        'u-turn onto a parallel leg': ([[0, 0], [20, 0], [25, 5], [20, 10], [0, 10]], 0),
        'straight': ([[0, 0], [5, 0], [10, 0], [15, 0]], 0),
    }
    for name, (points, expected) in cases.items():
        points = np.asarray(points, float)
        assert (len(self_crossings(points)) > 0) == bool(expected), name
        assert (_self_touches(points[:, 0], points[:, 1]) > 0) == bool(expected), name
    assert self_crossings([[0, 0], [10, 10], [10, 0], [0, 10]]) == [pytest.approx([5, 5])]


def test_export_check_rejects_self_crossing_route(local_settings):
    dem, metadata, _, _ = prepare_dem(local_settings)
    t = terrain_with_layers(dem, metadata, {})
    loop = to_wgs84([[50, 10], [100, 60], [100, 10], [50, 60]], metadata)
    errors = check_export(loop, t.elevation, t.blocked, metadata, replace(local_settings, constraints=limits()))
    assert any('crosses or touches itself' in e for e in errors)


def test_switchback_primitives_reverse_onto_adjacent_leg():
    for cell, radius in ((23., 5.), (5., 5.), (1., 5.)):
        library = primitives(cell, cell, radius)
        for heading, edges in enumerate(library):
            reverse = [e for e in edges if e[2] == (heading+8) % 16]
            assert len(reverse) == 2  # one to each side
            for dr, dc, _, segment in reverse:
                assert 1/segment.curvature.max() >= radius*(1-1e-9)
                assert math.cos(segment.headings[-1]-segment.headings[0]) < -.999
                assert not self_crossings(segment.points)
    # On a 23 m grid the return leg is the adjacent row, not two cells away.
    assert sorted((e[0], e[1]) for e in primitives(23., 23., 5.)[0] if e[2] == 8) == [(-1, 0), (1, 0)]


def test_lattice_search_reverses_without_crossing():
    # Narrow 30% slope: the optimum must switch back; it may not loop through its own track.
    t = Terrain(np.tile((np.arange(40)[::-1]*1.5)[:, None], (1, 12)), 5, 5)
    c = limits(max_grade_pct=35, sustained_grade_pct=12, max_steep_m=30, recovery_m=10, min_turn_radius_m=5, max_side_slope_pct=100)
    result = search(t, (37, 6), (2, 6), c, Weights(), time_limit_s=120)
    assert result.status == 'valid' and result.metrics['self_crossings'] == 0


# --- 3.4: corrected mosaic, variable resolution, drawn area, live view, availability ------------
from aco_router import geodata
from aco_router.geodata import source_tiers, uncovered, availability, datasets_at, grid_estimate
from aco_router.planner import fine_window, refinable_tiers
from aco_router.search import heading_index
from aco_router.terrain import source_gradient
from aco_router.validation import check_route, _slope


def plane(x, y):
    return 100+.03*(x-450000)+.01*(y-5500000)


def write_lidar(path, z, x0, y0, res):
    path.parent.mkdir(parents=True, exist_ok=True)
    write_tif(path, z, x0=x0, y0=y0, res=res)


@pytest.fixture
def two_tier(tmp_path):
    """A 20 m base tile and a 4 m LiDAR patch (+8 m offset, so the datasets disagree) across the route."""
    def make(lidar=lambda x, y: plane(x, y)+8, nodata_east=False, **extra):
        data = tmp_path/'dem'; data.mkdir(exist_ok=True)
        xs = 450000+20*(np.arange(100)+.5); ys = 5502000-20*(np.arange(100)+.5)
        write_tif(data/'coarse.tif', plane(xs[None, :], ys[:, None]), x0=450000, y0=5502000, res=20)
        fx = 450600+4*(np.arange(200)+.5); fy = 5501300-4*(np.arange(150)+.5)
        z = lidar(fx[None, :], fy[:, None])
        if nodata_east:
            z = np.where(fx[None, :] > 451000, np.nan, z)
        write_lidar(tmp_path/'work'/'downloads'/'lidar.tif', z, 450600, 5501300, 4)
        slon, slat = lonlat(450310, 5501010); elon, elat = lonlat(451690, 5501010)
        return Settings.from_dict(dict(start_lat=slat, start_lon=slon, end_lat=elat, end_lon=elon, data_dir=str(data),
                                       work_dir=str(tmp_path/'work'), resolution_m='auto', buffer_m=240, time_limit_s=20, live_view=False,
                                       # refinement tests follow the best corridor only, refined from the coarse route (no cascade)
                                       alternatives=False, cascade_resolution_m=0) | extra)
    return make


def test_cded_correction_meets_lidar_edge_and_leaves_lidar_untouched(two_tier):
    settings = replace(two_tier(), resolution_m=20)
    dem, metadata, _, source = prepare_dem(settings)
    tiers = metadata['tiers']
    assert [t['lidar'] for t in tiers] == [False, True] and [t['native_m'] for t in tiers] == [20, 4]
    t = rasterio.Affine(*metadata['transform'])
    cols, rows = np.meshgrid(np.arange(dem.shape[1]), np.arange(dem.shape[0]))
    x, y = t*(cols+.5, rows+.5)
    fine = np.asarray(source) == 1
    # Inside the LiDAR the mosaic is the LiDAR (averaged to the cell), unchanged by any correction.
    assert np.allclose(np.asarray(dem)[fine], (plane(x, y)+8)[fine], atol=1e-3)
    # Across the edge no step remains: neighbours differ only by the plane's own slope.
    r = int(np.median(rows[fine])); c = cols[fine].max()
    assert abs((dem[r, c+1]-dem[r, c])-(plane(x[r, c+1], y[r, c+1])-plane(x[r, c], y[r, c]))) <= settings.seam_tolerance_m
    # Beyond seam_correction_m the coarse data are untouched.
    from scipy.ndimage import distance_transform_edt
    far = (np.asarray(source) == 0) & (distance_transform_edt(~fine)*20 > settings.seam_correction_m+20)
    assert far.any() and np.allclose(np.asarray(dem)[far], plane(x, y)[far], atol=1e-3)
    near = (np.asarray(source) == 0) & (distance_transform_edt(~fine)*20 < 100)
    assert np.all(np.asarray(dem)[near]-plane(x, y)[near] > 5)  # corrected toward the +8 m LiDAR


def test_coarsening_averages_instead_of_point_sampling(tmp_path):
    data = tmp_path/'dem'; data.mkdir()
    write_tif(data/'base.tif', np.zeros((40, 40)), res=20, x0=449800, y0=5500200)
    checker = (np.indices((200, 200)).sum(axis=0) % 2)*10.
    write_lidar(tmp_path/'work'/'downloads'/'checker.tif', checker, 450000, 5500000, 1)
    slon, slat = lonlat(450050, 5499950); elon, elat = lonlat(450150, 5499950)
    settings = Settings.from_dict(dict(start_lat=slat, start_lon=slon, end_lat=elat, end_lon=elon, data_dir=str(data),
                                       work_dir=str(tmp_path/'work'), resolution_m=20, buffer_m=20))
    dem, _, (start, goal), source = prepare_dem(settings)
    assert np.asarray(source)[start] == 1 and dem[start] == pytest.approx(5, abs=.01)


def test_same_dataset_slopes_ignore_steps_between_datasets():
    z = np.tile(np.arange(8, dtype=float), (5, 1)); z[:, 4:] += 10
    source = np.zeros(z.shape, int); source[:, 4:] = 1
    gy, gx = source_gradient(z, source, 1, 1)
    assert np.allclose(gx, 1) and np.allclose(gy, 0)
    assert np.allclose(source_gradient(z, None, 1, 1)[1], np.gradient(z, axis=1))
    for r in range(5):
        for c in range(8):
            assert _slope(z, r, c, 1, 1, source) == pytest.approx((gx[r, c], gy[r, c]))
    t = Terrain(z, 1, 1, source=source)
    assert np.allclose(t.gx, 1)
    assert Terrain(z, 1, 1, source=np.zeros(z.shape, int)).source is None  # one dataset: plain slopes


def test_fine_grid_snaps_to_coarse_cell_centres():
    metadata = {'transform': [23, 0, 1000, 0, -23, 5000], 'bounds': [1000, 5000-23*40, 1000+23*40, 5000], 'grid_scale_factor': 1}
    for n in (11, 10):
        bounds, fine = fine_window(np.array([[1300., 4700.], [1400., 4600.]]), metadata, n, 50)
        assert fine == pytest.approx(23/n)
        centre = 1000+23*(5+.5)  # a coarse cell centre inside the window
        assert ((centre-bounds[0])/fine-.5) == pytest.approx(round((centre-bounds[0])/fine-.5), abs=1e-6)
    assert refinable_tiers({'resolution_m': 23, 'tiers': [{'index': 0, 'native_m': 23}, {'index': 1, 'native_m': 1}], 'tiers_present': [0, 1]},
                           Settings()) == {1: 11}


@pytest.mark.parametrize('workers', [1, 4])
def test_auto_resolution_refines_lidar_stretch_and_reports_pieces(two_tier, numba_threads, workers):
    result = find_routes(two_tier(workers=workers))
    assert result['status'] == 'valid', result['warnings']
    route = result['routes'][0]
    assert route['validated'] and not route['optimal'] and result['search']['coarse_optimal'] is not None
    assert route['fine_check']['passed'] is True and route['fine_check']['resolution_m'] == 4 and route['status'] != 'valid_coarse_only'
    pieces = route['pieces']
    # Coarse, then the LiDAR stretch in ~500 m pieces at 4 m, then coarse again.
    assert len(pieces) >= 3 and [p['refined'] for p in pieces] == [False]+[True]*(len(pieces)-2)+[False]
    assert {p['resolution_m'] for p in pieces[1:-1]} == {4} and pieces[0]['resolution_m'] == pieces[-1]['resolution_m'] == 20
    assert pieces[1]['native_m'] == 4 and pieces[0]['native_m'] == 20
    assert all(abs(p['seam_step_m']) <= .5 for p in pieces) and pieces[1]['seam_slope_diff_pct'] <= 2
    # Junctions lie inside the LiDAR data (between 600 m and 1000 m east of the tile's west edge... in route distance terms).
    assert 290 < pieces[1]['from_m'] < pieces[-2]['to_m'] < route['metrics']['distance_m']-290
    assert any('Elevation sampling varies along the route' in w for w in result['warnings'])
    assert sum(route['cost_terms'].values()) == pytest.approx(route['cost'])
    assert route['metrics']['distance_m'] == pytest.approx(pieces[-1]['to_m'])
    output = geojson(result)
    assert len(output['features'][0]['geometry']['coordinates']) == len(route['coordinates']) == len(route['metrics']['profile'])
    assert len(ET.fromstring(gpx(result)).find('.//{*}trk').findall('.//{*}trkpt')) == len(route['coordinates'])
    assert result['auto']['refine'] == [{'native_m': 4.0, 'label': 'cached LiDAR'}]
    # A numeric resolution is one grid: no refinement.
    single = find_routes(replace(two_tier(), resolution_m=20))
    assert len(single['routes'][0]['pieces']) == 1 and single['routes'][0]['optimal']


@pytest.mark.parametrize('workers', [1, 4])
def test_refined_cost_is_pieces_plus_junction_terms(two_tier, numba_threads, workers):
    settings = two_tier(workers=workers)
    result = find_routes(settings)
    route = result['routes'][0]
    stretch = result['search']['refinement'][0]['stretches'][0]
    assert stretch['status'] == 'refined' and stretch['pieces'][0]['coarse_line_on_fine_data'] == 'valid'
    steps = [p['seam_step_m'] for p in route['pieces']]
    junction = sum(settings.weights.ascent*max(s, 0)+settings.weights.descent*max(-s, 0) for s in steps)
    assert route['cost'] >= junction


def test_fine_grid_field_expands_no_more_than_the_upsampled_one(two_tier, monkeypatch):
    from aco_router import planner
    # A wall the coarse grid smooths over, with a 30 m gap north of the line: the fine search must detour.
    wall = lambda x, y: plane(x, y)+np.where((np.abs(x-450800) <= 3) & ((y < 5501050) | (y > 5501080)), 4., 0.)
    settings = two_tier(lidar=wall, corridor_width_m=60, time_limit_s=60)
    def pieces(result):
        return [p for s in result['search']['refinement'][0]['stretches'] for p in s['pieces']]
    with_field = pieces(find_routes(settings))
    monkeypatch.setattr(planner, 'piece_field', lambda *a, **k: None)
    upsampled = pieces(find_routes(settings))
    assert len(with_field) == len(upsampled) and all(p['status'] == 'refined' for p in with_field)
    assert all(p['field_s'] >= 0 for p in with_field)
    assert sum(p['expanded'] for p in with_field) <= sum(p['expanded'] for p in upsampled)


def test_no_transition_agreement_keeps_coarse_stretch(two_tier):
    # 40 m ridges: a 20 m cell's average is about 2/3 of the crest the 4 m data show at its centre.
    rough = lambda x, y: plane(x, y)+.6*np.cos(2*np.pi*(x-450600)/40)
    result = find_routes(two_tier(lidar=rough, seam_tolerance_m=.1))
    route = result['routes'][0]
    assert route['validated'] and len(route['pieces']) == 1 and not route['pieces'][0]['refined']
    assert any('kept at 20 m' in w and 'agreement' in w for w in result['warnings'])


def test_refinement_rejects_a_wall_the_coarse_grid_smooths_over(two_tier):
    # 4 m high, 8 m thick walls across the whole LiDAR patch, one in each piece: averaged into 20 m
    # cells they are gentle bumps.
    wall = lambda x, y: plane(x, y)+np.where((np.abs(x-450800) <= 3) | (np.abs(x-451300) <= 3), 4., 0.)
    # 60 s: the refinement budget is shared by all attempts, and one cut short by it rejects nothing.
    result = find_routes(two_tier(lidar=wall, corridor_width_m=60, time_limit_s=60))
    assert result['status'] == 'valid_coarse_only'  # the best route's fine-check downgrade is the run's status
    attempts = result['search']['refinement']
    first = attempts[0]['stretches'][0]
    assert first['status'] == 'infeasible on finer data'
    assert 'coarse_line_on_fine_data' in first['pieces'][0] and first['pieces'][0]['coarse_line_on_fine_data'] != 'valid'
    # The wall spans the patch, so re-solving pass 1 around the stretch cannot avoid it: every attempt is
    # rejected, and the coarse stretch is kept with a warning.
    from aco_router.planner import MAX_REFINE_RETRIES
    assert 2 <= len(attempts) <= 1+MAX_REFINE_RETRIES and all(a['rejected'] for a in attempts)
    assert any('kept at 20 m: the finer data show no route' in w and 'breaks a limit' in w for w in result['warnings'])
    route = result['routes'][0]
    assert route['validated'] and not any(p['refined'] for p in route['pieces'])
    # The kept coarse line is checked on the LiDAR alone: both walls break max grade there.
    assert route['fine_check']['passed'] is False and route['status'] == 'valid_coarse_only' and route['optimal'] is False
    assert route['fine_check']['resolution_m'] == 4 and len([v for v in route['fine_check']['violations'] if 'max_grade_pct' in v]) >= 2
    assert any('of route 1 breaks max grade on cached LiDAR' in w for w in result['warnings'])
    assert geojson(result)['features'][0]['properties']['status'] == 'valid_coarse_only'  # still exportable


def test_blockage_traces_the_line_and_its_blocking_stretch():
    from aco_router import screen
    c = limits()
    # A 12 m step between two columns blocks every crossing under 15%; the gentlest crossing needs about 54%.
    z = np.zeros((20, 30)); z[:, 15:] = 12.
    start, goal = (10, 2), (10, 27)
    blocked = screen.blockage(Terrain(z, 10, 10), start, goal, c, Weights())
    assert blocked['line'] == 'minimax_grade' and len(blocked['stretches']) == 1
    s = blocked['stretches'][0]
    assert 'max_grade' in s['limit'] and blocked['cells'][s['first']][1] <= 14 and blocked['cells'][s['last']+1][1] >= 15
    assert blocked['blocking_m'] == pytest.approx(s['to_m']-s['from_m']) and 0 < blocked['share'] < .5
    # Joined relaxed fields: the best relaxed route, with no blocking stretch on flat ground.
    flat_ = screen.blockage(flat((20, 30)), start, goal, c, Weights())
    assert flat_['line'] == 'relaxed' and flat_['stretches'] == [] and flat_['cells'][0] == start and flat_['cells'][-1] == goal
    # A step into a barrier; nothing joins the endpoints across a wall of barriers.
    walled = flat((20, 30)).with_blocked(np.zeros((20, 30), bool) | (np.arange(30) == 15)[None, :])
    assert screen.step_limits(walled, [(10, 14), (10, 15)], c, Weights()) == ['barrier']
    assert screen.step_limits(walled, [(10, 13), (10, 14)], c, Weights()) == [None]
    assert screen.blockage(walled, start, goal, c, Weights())['line'] is None


def test_fine_gate_checks_blocking_stretches_on_the_finer_data(two_tier):
    from aco_router import planner
    def gates(lidar):
        settings = replace(two_tier(lidar=lidar, corridor_width_m=60), resolution_m=20)
        dem, metadata, (start, goal), source = prepare_dem(settings)
        terrain = terrain_with_layers(dem, metadata, {}, source)
        row = start[0]
        on = np.flatnonzero(terrain.datasets[row] == 1)
        def line(cols):
            cells = [(row, int(col)) for col in cols]
            return {'cells': cells, 'stretches': [{'from_m': 0., 'to_m': 20.*(len(cells)-1), 'first': 0, 'last': len(cells)-2, 'limit': 'max_grade'}]}
        return [planner.fine_gate(terrain, metadata, settings, {}, line(cols)) for cols in (range(on[0]+2, on[-1]-1), range(start[1], on[0]-2))]
    joined, off = gates(lambda x, y: plane(x, y)+8)
    assert joined['passed'] and joined['gate_s'] >= 0
    assert joined['stretches'][0] | {'field_s': 0} == {'from_m': 0., 'to_m': joined['stretches'][0]['to_m'], 'limit': 'max_grade',
                                                       'on_fine_data': True, 'joined': True, 'resolution_m': 4, 'field_s': 0}
    assert not off['passed'] and off['stretches'][0]['on_fine_data'] is False and off['stretches'][0]['joined'] is None
    # A 4 m wall across the whole LiDAR patch: the finer data block the stretch too.
    walled, _ = gates(lambda x, y: plane(x, y)+np.where(np.abs(x-450800) <= 3, 4., 0.))
    assert not walled['passed'] and walled['stretches'][0]['on_fine_data'] and walled['stretches'][0]['joined'] is False


def test_piece_search_does_not_widen_after_a_time_out(two_tier, monkeypatch):
    # The wall makes the coarse line invalid on the fine data, so each piece runs the weighted seed and
    # the exact search; both time out, and a wider corridor would not help.
    import sys
    from aco_router import planner
    from aco_router.search import SearchResult
    real, calls = planner.search, []
    def fake(*args, **kwargs):
        frame = sys._getframe(1)
        if frame.f_code.co_name != '_search_piece':
            return real(*args, **kwargs)
        calls.append((frame.f_locals['u'], frame.f_locals['multiplier'], kwargs.get('heuristic_weight', 1.)))
        return SearchResult('time_limit', runtime_s=.01)
    monkeypatch.setattr(planner, 'search', fake)
    # The walls leave no lattice route at all: the reach check would rule the pieces out before any search.
    monkeypatch.setattr(planner, 'REFINE_REACH_CHECK', False)
    wall = lambda x, y: plane(x, y)+np.where((np.abs(x-450800) <= 3) | (np.abs(x-451300) <= 3), 4., 0.)
    result = find_routes(two_tier(lidar=wall, corridor_width_m=60))
    pieces = [p for a in result['search']['refinement'] for s in a['stretches'] for p in s.get('pieces', [])]
    assert pieces and all(p['search_status'] == 'time_limit' and p['corridor_multiplier'] == 1 for p in pieces)
    assert len(calls) == 2*len(pieces) and {m for _, m, _ in calls} == {1}
    assert sorted(w for _, _, w in calls) == [1.]*len(pieces)+[planner.REFINE_SEED_WEIGHT]*len(pieces)
    assert planner.REFINE_CORRIDOR_MULTIPLIERS == (1, 2)
    # Timed-out pieces whose coarse line breaks a limit on the LiDAR: the stretch counts as rejected
    # (pass 1 is re-solved around it), and the reported route is valid at the coarse spacing only.
    assert all(p['status'] == planner.KEPT_BREAKS for p in pieces)
    attempts = result['search']['refinement']
    assert attempts[0]['stretches'][0]['status'] == 'infeasible on finer data' and len(attempts) >= 2
    route = result['routes'][0]
    assert route['validated'] and route['status'] == 'valid_coarse_only' and route['fine_check']['passed'] is False
    assert any('of route 1 breaks max grade' in w and 'kept at the coarse spacing' in w for w in result['warnings'])


def test_a_worse_steep_state_is_not_a_limit_break(two_tier, monkeypatch):
    # The coarse line holds on the LiDAR but (forced here) arrives mid steep run, and the fine search times
    # out: the piece keeps its own status, is not rejected, and pass 1 is not re-solved around it.
    import sys
    from aco_router import planner
    from aco_router.search import SearchResult
    real_validate, real_search = planner.validate_route, planner.search
    def validate(*args, **kwargs):
        out = real_validate(*args, **kwargs)
        return out | {'end_state': (1e6, 0.)} if sys._getframe(1).f_code.co_name == '_search_piece' else out
    def fake(*args, **kwargs):
        if sys._getframe(1).f_code.co_name != '_search_piece':
            return real_search(*args, **kwargs)
        return SearchResult('time_limit', runtime_s=.01)
    monkeypatch.setattr(planner, 'validate_route', validate)
    monkeypatch.setattr(planner, 'search', fake)
    result = find_routes(two_tier())
    attempts = result['search']['refinement']
    pieces = [p for s in attempts[0]['stretches'] for p in s['pieces']]
    assert pieces and all(p['coarse_line_on_fine_data'] == planner.WORSE_STATE for p in pieces)
    assert all(p['status'] == 'time_limit' and 'search_status' not in p and not planner.rejects(p) for p in pieces)
    assert all('arrives in a worse steep state' in p['reason'] and 'breaks a limit' not in p['reason'] for p in pieces)
    assert len(attempts) == 1 and attempts[0]['rejected'] == 0 and attempts[0]['stretches'][0]['status'] == 'kept coarse'
    assert not any('breaks a limit' in w for w in result['warnings'])
    assert result['routes'][0]['status'] == 'valid' and result['status'] == 'valid'


def test_piece_search_keeps_the_weighted_seed_after_a_time_out(two_tier, monkeypatch):
    # The exact search times out without improving on the seed it started from: the seed's route is the piece.
    import sys
    from aco_router import planner
    from aco_router.search import SearchResult
    real, exact = planner.search, []
    def fake(*args, **kwargs):
        frame = sys._getframe(1)
        if frame.f_code.co_name != '_search_piece' or kwargs.get('heuristic_weight') == planner.REFINE_SEED_WEIGHT:
            return real(*args, **kwargs)
        exact.append((frame.f_locals['u'], frame.f_locals['multiplier']))
        seed = frame.f_locals['seed']
        if seed is None:  # a piece whose coarse line holds on the fine data: no seed to fall back to
            return real(*args, **kwargs)
        incumbent = kwargs.get('incumbent')
        assert incumbent is None or incumbent is seed.segments
        return SearchResult('time_limit', segments=incumbent or [], metrics=seed.metrics if incumbent is not None else None, runtime_s=.01)
    monkeypatch.setattr(planner, 'search', fake)
    # The walls of the wall test, each with a 16 m gap 60 m beside the coarse line (y ≈ 5501010), so the seed finds a way through.
    wall = lambda x, y: plane(x, y)+np.where(((np.abs(x-450800) <= 3) | (np.abs(x-451300) <= 3)) & (np.abs(y-5501070) > 8), 4., 0.)
    result = find_routes(two_tier(lidar=wall, corridor_width_m=60))
    pieces = [p for a in result['search']['refinement'] for s in a['stretches'] for p in s.get('pieces', [])]
    assert any(p['status'] == 'refined' and p.get('weighted') is True for p in pieces), pieces
    us = [u for u, _ in exact]
    assert len(us) == len(set(us)) == len(pieces) and {m for _, m in exact} == {1}
    assert result['routes'][0]['validated']


def test_fine_check_reports_a_ramp_on_fine_data():
    from aco_router.validation import fine_check, FINE_CHECK_WINDOW_M
    x0, y0 = 450000, 5500200
    x = x0+np.arange(300)+.5
    z = np.tile(.02*(x-x0)+np.clip(x-(x0+100), 0, 10), (40, 1))  # a 2% plane with a 10 m step-ramp at 100–110 m (100% grade)
    meta = {'transform': [1, 0, x0, 0, -1, y0], 'crs': 'EPSG:32611'}
    coords = [list(lonlat(x0+20, y0-20.5)), list(lonlat(x0+250, y0-20.5))]
    c = PROFILES['reasonably_fit']
    found = fine_check(coords, z, meta, Constraints(**c))
    assert len(found) == 1 and found[0]['max_grade_pct'] == pytest.approx(102, abs=1) and found[0]['limit'] == c['max_grade_pct']
    assert found[0]['from_m'] == pytest.approx(80, abs=FINE_CHECK_WINDOW_M) and found[0]['to_m'] == pytest.approx(90, abs=FINE_CHECK_WINDOW_M)
    # A one-pixel spike is smoothed by the window; unknown cells are not judged.
    spike = .02*(x-x0)+np.where(np.abs(x-(x0+100.5)) < .1, .4, 0)
    assert fine_check(coords, np.tile(spike, (40, 1)), meta, Constraints(**c)) == []
    assert fine_check(coords, np.where(np.abs(x-(x0+105)) < 20, np.nan, z), meta, Constraints(**c)) == []


def test_measured_coverage_masks_replace_bounding_boxes(two_tier):
    settings = two_tier(nodata_east=True)
    resolved, auto = resolve_auto(replace(settings, buffer_m=100, start_lat=lonlat(450700, 5501000)[1], start_lon=lonlat(450700, 5501000)[0],
                                          end_lat=lonlat(451150, 5501000)[1], end_lon=lonlat(451150, 5501000)[0], auto_buffer_min_m=50), mrdem=False)
    # The LiDAR's footprint covers both endpoints, but its east half has no data: the 20 m class wins.
    assert resolved.resolution_m == 20
    only_lidar = replace(settings, data_dir=str(Path(settings.data_dir).parent/'none'), resolution_m=4, buffer_m=20,
                         start_lat=lonlat(450700, 5501000)[1], start_lon=lonlat(450700, 5501000)[0],
                         end_lat=lonlat(451150, 5501000)[1], end_lon=lonlat(451150, 5501000)[0])
    assert uncovered(only_lidar)


def test_heading_constraint_on_goal_and_start():
    t = flat((20, 20), 5, 5)
    c = limits(min_turn_radius_m=5)
    north = heading_index(-math.pi/2, 5, 5)
    result = search(t, (15, 10), (5, 10), c, Weights(), start_heading=north, goal_heading=north, time_limit_s=30)
    assert result.status == 'valid'
    assert math.isclose(result.segments[-1].headings[-1], -math.pi/2, abs_tol=1e-6)
    assert math.isclose(result.segments[0].headings[0], -math.pi/2, abs_tol=1e-6)
    # Arriving at the top-left corner heading south-east would need a predecessor outside the grid.
    southeast = heading_index(math.pi/4, 5, 5)
    assert search(t, (10, 10), (0, 0), c, Weights(), goal_heading=southeast, time_limit_s=30).status == 'infeasible'


def test_composite_validator_checks_junctions(local_settings):
    result = find_routes(local_settings)
    route, metadata = result['routes'][0], result['metadata']
    dem, _, _, _ = prepare_dem(local_settings)
    t = terrain_with_layers(dem, metadata, {})
    coords = route['coordinates']
    middle = len(coords)//2
    piece = lambda c, z: {'coordinates': c, 'elevation': z, 'blocked': t.blocked, 'metadata': metadata, 'source': None, 'lidar': None}
    assert check_route([piece(coords[:middle+1], t.elevation), piece(coords[middle:], t.elevation)], local_settings) == []
    stepped = check_route([piece(coords[:middle+1], t.elevation), piece(coords[middle:], t.elevation+1)], local_settings)
    assert any('junction 1: elevation step' in e for e in stepped)
    back = [coords[middle], coords[middle-3], coords[middle-6]]
    assert any('crosses or touches itself' in e for e in check_route([piece(coords[:middle+1], t.elevation), piece(back, t.elevation)], local_settings))
    # A steep run that is legal in each piece alone but too long across the junction.
    x = from_wgs84(coords, metadata)[:, 0]
    ramp = t.elevation.astype(float).copy()
    cols = np.arange(ramp.shape[1])*t.dx
    ramp += np.clip(cols-x[middle]+30, 0, 60)[None, :]*.12
    strict = replace(local_settings, constraints=replace(local_settings.constraints, max_grade_pct=20, sustained_grade_pct=8, max_steep_m=40, recovery_m=20))
    alone = check_route([piece(coords[:middle+1], ramp)], strict)
    assert not any('sustained' in e for e in alone)
    assert any('sustained' in e for e in check_route([piece(coords[:middle+1], ramp), piece(coords[middle:], ramp)], strict))


def test_non_lidar_margin_tightens_limits_in_search_and_validation():
    z = np.tile((np.arange(20)*1.2)[None, :], (5, 1))  # 12% eastward ramp
    # Diagonal moves climb at 8.5%: a 10-point margin (limit 5%) leaves no way east off LiDAR.
    c = limits(max_grade_pct=15, sustained_grade_pct=15, max_side_slope_pct=100, coarse_grade_margin_pct=10)
    lidar = Terrain(z, 10, 10, lidar=np.ones(z.shape, bool))
    coarse = Terrain(z, 10, 10, lidar=np.zeros(z.shape, bool))
    assert search(lidar, (2, 1), (2, 18), c, DISTANCE, construction=False).status == 'valid'
    assert search(coarse, (2, 1), (2, 18), c, DISTANCE, construction=False).status == 'infeasible'
    with pytest.raises(InvalidRoute, match='grade'):
        evaluate_segment(coarse, straight((10, 20), (180, 20), 2), c)
    evaluate_segment(lidar, straight((10, 20), (180, 20), 2), c)
    assert all(p['coarse_grade_margin_pct'] == 0 for p in PROFILES.values())


def test_drawn_polygon_limits_the_route(obstacle_settings):
    slat, elat = obstacle_settings.start_lat, obstacle_settings.end_lat
    # A corridor polygon south of the obstacle's row band forces the route around the south side.
    ring = [list(lonlat(450000+60, 5500000-300)), list(lonlat(450000+650, 5500000-300)), list(lonlat(450000+650, 5500000-560)),
            list(lonlat(450000+60, 5500000-560))]
    ring[0][1] = ring[1][1] = max(slat, elat)+.0002
    settings = Settings.from_dict(obstacle_settings.to_dict() | {'search_polygon': ring, 'bounds': None})
    assert settings.bounds == pytest.approx([min(p[0] for p in ring), min(p[1] for p in ring), max(p[0] for p in ring), max(p[1] for p in ring)])
    result = find_routes(settings)
    assert result['status'] == 'valid'
    coords = result['routes'][0]['coordinates']
    from aco_router.settings import point_in_polygon
    assert sum(not point_in_polygon(lon, lat, ring) for lon, lat in coords) <= 2  # vertices only touch the edge within tolerance
    outside = [[c[0]+.01, c[1]] for c in coords]
    errors = check_export(outside, np.zeros((5, 5)), np.zeros((5, 5), bool), result['metadata'], settings)
    assert any('outside the drawn search area' in e for e in errors)
    with pytest.raises(ValueError, match='inside search'):
        Settings.from_dict(obstacle_settings.to_dict() | {'search_polygon': [[p[0]+1, p[1]] for p in ring], 'bounds': None})
    with pytest.raises(ValueError, match='intersect'):
        Settings.from_dict(obstacle_settings.to_dict() | {'search_polygon': [ring[0], ring[2], ring[1], ring[3]], 'bounds': None})
    rectangle = Settings.from_dict(obstacle_settings.to_dict() | {'bounds': settings.bounds})
    assert rectangle.search_polygon is None


def test_live_view_does_not_change_the_search(monkeypatch):
    from aco_router import search as search_module
    t = Terrain(np.random.default_rng(3).uniform(0, 2, (30, 30)), 10, 10)
    c = limits(max_grade_pct=40, sustained_grade_pct=40, max_side_slope_pct=100)
    plain = search(t, (2, 2), (27, 27), c, Weights(), construction=False)
    monkeypatch.setattr(search_module, 'LIVE_VIEW_S', 0.)
    shots = []
    live = search(t, (2, 2), (27, 27), c, Weights(), construction=False, live=lambda visits, points: shots.append((visits, points)))
    assert live.expanded == plain.expanded and live.metrics['objective_cost'] == plain.metrics['objective_cost']
    assert shots and all(len(p) <= 500 for _, p in shots) and shots[-1][0].sum() > 0


def test_live_view_does_not_change_the_corridors(obstacle_settings, monkeypatch):
    from aco_router import search as search_module
    plain = find_routes(replace(obstacle_settings, live_view=False))
    monkeypatch.setattr(search_module, 'LIVE_VIEW_S', 0.)
    live = find_routes(replace(obstacle_settings, live_view=True))
    keys = ('viable_cells', 'corridors', 'variants', 'complete', 'upper_bound')
    assert {k: plain['screen'][k] for k in keys} == {k: live['screen'][k] for k in keys}
    assert [(r['corridor_id'], r['cost']) for r in plain['routes']] == [(r['corridor_id'], r['cost']) for r in live['routes']]


def test_live_snapshots_and_stage_routes_reach_progress(obstacle_settings, monkeypatch):
    from aco_router import search as search_module
    monkeypatch.setattr(search_module, 'LIVE_VIEW_S', 0.)
    messages = []
    find_routes(replace(obstacle_settings, live_view=True), progress=messages.append)
    live = [m['live'] for m in messages if 'live' in m]
    stages = [m['stage'] for m in messages if 'stage' in m]
    assert live and live[-1]['visits']['url'].startswith('data:image/png;base64,') and len(live[-1]['frontier']) <= 500
    assert any(s['label'].startswith('screen: best relaxed route') for s in stages) and any(s['label'].startswith('corridor 1 of') for s in stages)
    assert any(s['label'].startswith('candidate') for s in stages)
    assert all(len(s['coordinates']) <= 500 for s in stages)
    assert any(str(m.get('phase', '')).startswith('proof: whole-area') for m in messages)
    quiet = []
    find_routes(replace(obstacle_settings, live_view=False), progress=quiet.append)
    assert not any('live' in m for m in quiet)


def test_availability_map_is_measured_from_pixels(two_tier):
    settings = two_tier(nodata_east=True)
    a = availability(settings)
    tiers = {t['label']: t for t in a['tiers']}
    assert set(tiers) == {'local DEM', 'cached LiDAR'}
    # The LiDAR footprint is 800 m wide, but only its west 400 m have data (480 m of it inside the search box).
    assert tiers['cached LiDAR']['km2'] == pytest.approx(.4*.48, rel=.15)
    assert sum(t['km2'] for t in a['tiers'])+a['gaps_km2'] == pytest.approx(a['area_km2'], rel=1e-6)
    assert a['overlay']['url'].startswith('data:image/png;base64,') and a['unverified_tiles'] == 0
    ring = [list(lonlat(x, y)) for x, y in ((451100, 5500900), (451300, 5500900), (451300, 5501100), (451100, 5501100), (451100, 5500900))]
    geodata.remember_tiles(settings, [{'s3Url': 'https://nrs.objectstore.gov.bc.ca/x/listed.tif', 'spacing': '1 metre', 'product': 'LiDAR DEM Index 1:2,500',
                                       'footprint': {'type': 'Polygon', 'coordinates': [ring]}}])
    listed = availability(settings)
    assert listed['unverified_tiles'] == 1 and listed['unverified_km2'] > 0
    here = datasets_at(settings, *lonlat(450700, 5501000))
    assert [d['status'] for d in here][:2] == ['value', 'value'] and here[0]['lidar']
    east = datasets_at(settings, *lonlat(451200, 5501000))
    assert {d['status'] for d in east} == {'value', 'no data here', 'listed, not verified'}
    # The map and the mosaic order datasets identically.
    sources, _ = geodata.discover_local(settings)
    assert [t['label'] for t in source_tiers(sources)] == ['local DEM', 'cached LiDAR']


def test_discovery_reads_a_raster_again_once_it_changes(tmp_path):
    # E1: discover_local keeps what it read of each file until the file changes
    import os
    from pyproj import Transformer
    data = tmp_path/'dem'; data.mkdir()
    def write(origin_x, value):
        with rasterio.open(data/'a.tif', 'w', driver='GTiff', width=20, height=20, count=1, dtype='float32', crs='EPSG:32611',
                           transform=from_origin(origin_x, 5500000, 10, 10)) as out:
            out.write(np.full((20, 20), value, np.float32), 1)
    write(450000, 100)
    convert = Transformer.from_crs(32611, 4326, always_xy=True)
    (slon, slat), (elon, elat) = convert.transform(450050, 5499950), convert.transform(450150, 5499950)
    settings = Settings.from_dict(dict(start_lat=slat, start_lon=slon, end_lat=elat, end_lon=elon, data_dir=str(data),
                                       work_dir=str(tmp_path/'work'), resolution_m=10, buffer_m=200))
    first, _ = geodata.discover_local(settings)
    again, _ = geodata.discover_local(settings)
    assert first == again and len(first) == 1 and first[0]['pixel_size'] == [10, 10]
    stat = (data/'a.tif').stat()
    write(450100, 100)  # moved 100 m east, and its time made to differ
    os.utime(data/'a.tif', ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    moved, _ = geodata.discover_local(settings)
    assert moved[0]['bounds'][0] > first[0]['bounds'][0] and moved[0]['mtime_ns'] != first[0]['mtime_ns']


def test_area_point_and_verify_endpoints(two_tier):
    settings = two_tier()
    with TestClient(create_app(settings)) as client:
        coverage = client.post('/api/coverage', json=settings.to_dict()).json()
        assert coverage['availability']['tiers'] and 'note' in coverage['availability']
        area = client.post('/api/area', json=settings.to_dict()).json()
        assert area['resolution_m'] == 20 and area['fits'] and area['cells'] == area['width']*area['height']
        assert area['auto']['refine'][0]['native_m'] == 4
        point = client.post('/api/coverage/point', json={'settings': settings.to_dict(), 'lon': settings.start_lon, 'lat': settings.start_lat}).json()
        assert point['datasets'][0]['status'] == 'value'
        job = client.post('/api/jobs', json={'kind': 'verify_coverage', 'settings': settings.to_dict()}).json()['id']
        for _ in range(300):
            response = client.get('/api/jobs/'+job).json()
            if response['state'] != 'running': break
            time.sleep(.1)
        assert response['state'] == 'finished' and response['outcome'] == 'verified', response
        assert response['result']['availability']['tiers'] and response['phases']
    assert grid_estimate(replace(settings, resolution_m=20))['fits']


def test_job_status_carries_live_view_and_stages(obstacle_settings):
    with TestClient(create_app(obstacle_settings)) as client:
        job = client.post('/api/jobs', json={'settings': obstacle_settings.to_dict()}).json()['id']
        for _ in range(300):
            response = client.get('/api/jobs/'+job).json()
            if response['state'] != 'running': break
            time.sleep(.1)
        assert response['state'] == 'finished'
        assert response['stage_count'] == len(response['stages']) > 0
        assert client.get(f'/api/jobs/{job}?stages_since={response["stage_count"]}').json()['stages'] == []
        assert [p['phase'] for p in response['phases']][0] == 'preparing data'


def test_new_settings_are_validated_and_in_the_template():
    ini = Settings.from_ini('config.ini.template')
    assert (ini.refine_resolution_min_m, ini.seam_tolerance_m, ini.seam_slope_tolerance_pct, ini.seam_correction_m, ini.live_view) == (2, .5, 2, 300, True)
    assert ini.cascade_resolution_m == 5 and Settings.from_dict({'cascade_resolution_m': 0}).cascade_resolution_m == 0
    for data in ({'refine_resolution_min_m': 0}, {'cascade_resolution_m': 1}, {'cascade_resolution_m': -5},
                 {'cascade_resolution_m': 4, 'refine_resolution_min_m': 5}, {'seam_tolerance_m': -1}, {'seam_correction_m': -1}, {'live_view': 'yes'},
                 {'constraints': {'coarse_grade_margin_pct': -1}}, {'search_polygon': [[0, 0], [1, 1]]}):
        with pytest.raises(ValueError):
            Settings.from_dict(data)


def test_pieces_carry_the_steep_state_across_junctions():
    # A 12% eastward ramp (diagonals 8.5%): every eastward move is steep under an 8% sustained grade.
    t = Terrain(np.tile((np.arange(12)*1.2)[None, :], (7, 1)), 10, 10)
    c = limits(max_grade_pct=15, sustained_grade_pct=8, max_steep_m=40, recovery_m=20, max_side_slope_pct=100)
    fresh = search(t, (3, 1), (3, 4), c, DISTANCE, construction=False)
    assert fresh.metrics['end_state'][0] > 0
    # Arriving with 35 m of steep already climbed, the route must recover on flat moves before continuing.
    tired = search(t, (3, 1), (3, 4), c, DISTANCE, construction=False, start_state=(35, 0))
    assert tired.status == 'valid' and tired.metrics['distance_m'] > fresh.metrics['distance_m']
    assert validate_route(t, tired.segments, (3, 1), (3, 4), c, DISTANCE, (35, 0))['end_state'] == tired.metrics['end_state']
    with pytest.raises(InvalidRoute):
        validate_route(t, fresh.segments, (3, 1), (3, 4), c, DISTANCE, (35, 0))
    # goal_state: arrive no worse than outside a steep run.
    flat_end = search(t, (3, 1), (3, 4), c, DISTANCE, construction=False, goal_state=(0, 0))
    assert flat_end.status == 'valid' and flat_end.metrics['end_state'][0] == 0


def _deadline_passed_on_calls(monkeypatch, which):
    """refine_route calls numbered in `which` (0-based) start with their deadline already passed."""
    from aco_router import planner
    real, count = planner.refine_route, [0]
    def cut_short(coarse, settings, segments, layers, deadline, *args, **kwargs):
        count[0] += 1
        return real(coarse, settings, segments, layers, time.monotonic() if count[0]-1 in which else deadline, *args, **kwargs)
    monkeypatch.setattr(planner, 'refine_route', cut_short)


def test_an_attempt_cut_short_never_beats_a_measured_one(two_tier, monkeypatch):
    # Cascade off, 10 s: the re-solve after a rejected attempt ran out of refinement time before its stretch
    # was checked, and used to win as "0 rejected". The deadline is forced so the case is deterministic.
    _deadline_passed_on_calls(monkeypatch, {1})
    wall = lambda x, y: plane(x, y)+np.where((np.abs(x-450800) <= 3) | (np.abs(x-451300) <= 3), 4., 0.)
    result = find_routes(two_tier(lidar=wall, corridor_width_m=60, time_limit_s=10))
    attempts = result['search']['refinement']
    assert len(attempts) == 2 and attempts[0]['unmeasured'] == 0 and attempts[0]['rejected']
    assert attempts[1]['unmeasured'] == 1 and attempts[1]['rejected'] == 0
    assert attempts[1]['stretches'][0] | {'unmeasured': True, 'status': 'kept coarse'} == attempts[1]['stretches'][0]
    route = result['routes'][0]
    assert route['cost'] == pytest.approx(attempts[0]['cost'])  # the measured attempt wins
    assert route['status'] == 'valid_coarse_only'


def test_a_cascade_cut_short_competes_with_the_refined_coarse_route(two_tier, monkeypatch):
    # The cascade's refinement runs out of time before checking anything: unknown, so the coarse route is
    # refined too and its measured attempt wins.
    _deadline_passed_on_calls(monkeypatch, {0})
    result = find_routes(two_tier(lidar=GAPPED_WALL, corridor_width_m=60, time_limit_s=60, cascade_resolution_m=10))
    cascade, attempts = result['search']['cascade'], result['search']['refinement']
    assert attempts[0]['attempt'] == 'cascade' and attempts[0]['unmeasured'] and not attempts[0]['rejected']
    assert attempts[1]['attempt'] == 0 and attempts[1]['unmeasured'] == 0
    assert not cascade['used'] and 'never checked' in cascade['reason']
    assert result['routes'][0]['cost'] == pytest.approx(attempts[1]['cost']) and result['routes'][0]['fine_check']['passed']


def test_a_rejected_piece_keeps_only_itself_coarse(two_tier):
    # The wall is in the east half of the LiDAR stretch: the west piece is refined, the east piece stays coarse.
    wall = lambda x, y: plane(x, y)+np.where(np.abs(x-451300) <= 3, 4., 0.)
    result = find_routes(two_tier(lidar=wall, corridor_width_m=60))
    stretch = result['search']['refinement'][0]['stretches'][0]
    assert stretch['status'] == 'partly refined' and [p['status'] for p in stretch['pieces']][0] == 'refined'
    route = result['routes'][0]
    assert route['validated'] and [p['refined'] for p in route['pieces']] == [False, True, False]
    assert any('1 of 2 pieces refined, the rest kept at 20 m' in w for w in result['warnings'])


# A wall the 20 m grid smooths over, with a 30 m gap north of the coarse line (y ≈ 5501010).
GAPPED_WALL = lambda x, y: plane(x, y)+np.where((np.abs(x-450800) <= 3) & ((y < 5501050) | (y > 5501080)), 4., 0.)


def test_cascade_re_solves_the_corridor_and_refines_from_it(two_tier):
    # 20 m coarse grid, 10 m intermediate grid (n = floor(20 / max(10, 4)) = 2), then 5 m LiDAR pieces.
    result = find_routes(two_tier(lidar=GAPPED_WALL, corridor_width_m=60, time_limit_s=60, cascade_resolution_m=10))
    cascade = result['search']['cascade']
    assert cascade['status'] == 'valid' and cascade['used'] and cascade['resolution_m'] == 10
    assert cascade['coarse_line'] != 'valid'  # the 10 m data already show the coarse line crossing the wall
    assert cascade['band_km2'] > 0 and cascade['expanded'] > 0 and cascade['cost'] > 0 and cascade['runtime_s'] > 0
    route = result['routes'][0]
    assert route['status'] == 'valid' and route['validated'] and not route['optimal'] and 'coarse_optimal' in result['search']
    assert route['fine_check']['passed'] is True
    pieces = route['pieces']
    assert {p['resolution_m'] for p in pieces} == {10, 5} and all(p['refined'] for p in pieces)
    # Off the LiDAR the intermediate pieces are resampled 20 m data and say so.
    assert [p['native_m'] for p in pieces if p['resolution_m'] == 10] == [20, 20] and {p['native_m'] for p in pieces if p['resolution_m'] == 5} == {4}
    attempts = result['search']['refinement']
    assert [a['attempt'] for a in attempts] == ['cascade'] and attempts[0]['stretches'][0]['status'] == 'refined'
    assert any('Elevation sampling varies along the route' in w and 'at 10 m' in w and 'at 5 m' in w for w in result['warnings'])


def test_fine_check_uses_the_spacing_the_cascade_pieces_were_searched_at(two_tier):
    # The LiDAR pieces of the cascade route were searched at 5 m (10 m cascade / 2), not at the 4 m
    # refinement spacing of the 20 m grid: the fine check judges them on the grid they were searched on.
    result = find_routes(two_tier(lidar=GAPPED_WALL, corridor_width_m=60, time_limit_s=60, cascade_resolution_m=10))
    route = result['routes'][0]
    assert result['search']['cascade']['used'] and route['fine_check']['passed'] is True
    # Vertices on LiDAR cells inside a 10 m intermediate piece (searched on the 20 m data) were not refined on
    # the LiDAR: they are checked at the 4 m refinement spacing, as a coarse stretch would be.
    stretches = route['fine_check']['stretches']
    assert any(s['refined'] for s in stretches)
    assert all(s['resolution_m'] == (5 if s['refined'] else 4) for s in stretches)


def test_fine_check_judges_intermediate_cascade_pieces_at_the_refinement_spacing(two_tier, monkeypatch):
    # Every fine piece search times out, so the cascade route is reported as one 10 m intermediate piece,
    # mostly on the LiDAR. It was never searched on the LiDAR alone: the fine check judges it at the 4 m
    # refinement spacing, not at the 10 m it was searched at.
    from aco_router import planner
    def timed_out(u, v, points, headings, states, line, line_along, along, *args, **kwargs):
        return {'from_m': float(along[u]), 'to_m': float(along[v]), 'status': 'time_limit', 'reason': 'refinement time ran out',
                'coarse_line_on_fine_data': 'valid'}
    monkeypatch.setattr(planner, '_search_piece', timed_out)
    result = find_routes(two_tier(lidar=GAPPED_WALL, corridor_width_m=60, time_limit_s=60, cascade_resolution_m=10))
    assert result['search']['cascade']['used']
    route = result['routes'][0]
    assert [(p['grid'], p['resolution_m'], p['native_m'], p['refined']) for p in route['pieces']] == [('intermediate', 10, 4, True)]
    stretches = route['fine_check']['stretches']
    assert stretches and all(s['resolution_m'] == 4 and not s['refined'] for s in stretches)


def test_a_cascade_route_replaces_the_grid_fallback(two_tier, monkeypatch):
    # The coarse lattice (forced) finds no route and the rounded 8-direction fallback (here the real coarse
    # route) validates; the cascade's route is used, so it is reported as a valid lattice route.
    from aco_router import planner
    from aco_router.search import SearchResult
    real, kept = planner.screen_and_solve, {}
    def no_route(*args, **kwargs):
        solved, screened = real(*args, **kwargs)
        kept['found'] = min((e['found'] for e in solved if planner.usable(e['found'])), key=lambda f: f.metrics['objective_cost'])
        return [e | {'found': SearchResult('infeasible')} for e in solved], screened
    monkeypatch.setattr(planner, 'screen_and_solve', no_route)
    monkeypatch.setattr(planner, 'grid_check', lambda *a: ({'status': 'valid', 'length_m': kept['found'].metrics['distance_m'], 'self_crossings': 0,
                                                            'expanded': 0, 'runtime_s': 0.}, kept['found']))
    monkeypatch.setattr(planner, 'grid_fallback', lambda *a: (kept['found'].segments, kept['found'].metrics))
    settings = two_tier(lidar=GAPPED_WALL, corridor_width_m=60, time_limit_s=60, cascade_resolution_m=10)
    result = find_routes(settings, escalate=())
    route = result['routes'][0]
    assert result['search']['status'] == 'grid_fallback' and result['search']['cascade']['used']
    assert route['status'] == 'valid' and not route['optimal'] and result['status'] == 'valid' and not result['search']['optimal']
    assert any('the coarse lattice found no route, but the 10 m intermediate-resolution lattice did' in w.lower() for w in result['warnings'])
    assert not any('8-direction route with its corners rounded' in w for w in result['warnings'])
    # Without the cascade the rounded fallback is reported as such.
    off = find_routes(replace(settings, cascade_resolution_m=0), escalate=())
    assert off['routes'][0]['status'] == 'grid_fallback'
    assert any('8-direction route with its corners rounded' in w for w in off['warnings'])


def test_fine_check_warning_says_whether_the_piece_was_refined():
    from aco_router.planner import fine_check_warnings
    kept = {'dataset': 'LiDAR', 'from_m': 100, 'to_m': 110, 'max_grade_pct': 46, 'limit': 35, 'refined': False, 'resolution_m': 2}
    refined = {'dataset': 'LiDAR', 'from_m': 3973.6, 'to_m': 3973.9, 'max_side_slope_pct': 113, 'limit': 110, 'refined': True, 'resolution_m': 2.5}
    warnings = fine_check_warnings({'rank': 1, 'fine_check': {'passed': False, 'violations': [kept, refined]}})
    assert warnings == [
        '10 m of route 1 breaks max grade on LiDAR (worst 46% at 0.10 km); the stretch was kept at the coarse spacing.',
        '1 m of route 1 breaks max side slope on LiDAR (worst 113% at 3.97 km); '
        'the piece was refined at 2.5 m but breaks the limit on the finer data.']


def test_cascade_off_or_failing_reproduces_the_coarse_refinement(two_tier, monkeypatch):
    import sys
    from aco_router import planner
    from aco_router.search import SearchResult
    settings = two_tier(lidar=GAPPED_WALL, corridor_width_m=60, time_limit_s=60)
    off = find_routes(settings)
    assert off['search']['cascade'] == off['search']['cascade'] | {'status': 'skipped', 'reason': 'cascade_resolution_m = 0', 'used': False}
    assert [a['attempt'] for a in off['search']['refinement']] == [0]
    on = find_routes(replace(settings, cascade_resolution_m=10))
    assert on['search']['cascade']['used'] and on['routes'][0]['cost'] <= off['routes'][0]['cost']
    # A cascade search that finds nothing falls back to refining the coarse route, exactly as without it.
    real = planner.solve_route
    def failing(*args, **kwargs):
        if sys._getframe(1).f_code.co_name == 'cascade_route':
            return SearchResult('time_limit'), [{'phase': 'corridor', 'status': 'time_limit', 'expanded': 0}]
        return real(*args, **kwargs)
    monkeypatch.setattr(planner, 'solve_route', failing)
    failed = find_routes(replace(settings, cascade_resolution_m=10))
    cascade = failed['search']['cascade']
    assert cascade['status'] == 'time_limit' and not cascade['used'] and 'no route on the intermediate data' in cascade['reason']
    assert failed['routes'][0]['coordinates'] == off['routes'][0]['coordinates']
    assert failed['routes'][0]['cost'] == off['routes'][0]['cost']
    assert [a['attempt'] for a in failed['search']['refinement']] == [0]


def test_a_cascade_route_failing_validation_is_not_refined(two_tier, monkeypatch):
    import sys
    from aco_router import planner
    settings = two_tier(lidar=GAPPED_WALL, corridor_width_m=60, time_limit_s=60)
    off = find_routes(settings)
    real = planner.describe_route
    def failing(pieces, *args, **kwargs):
        route = real(pieces, *args, **kwargs)
        # Only the unrefined cascade route (one intermediate piece, checked in refine_with_retries) fails.
        if sys._getframe(1).f_code.co_name == 'refine_with_retries' and len(pieces) == 1 and pieces[0].grid == 'intermediate':
            route = route | {'validated': False, 'validation_errors': ['side slope exceeds the limit by 1.0 percentage points']}
        return route
    monkeypatch.setattr(planner, 'describe_route', failing)
    refined = []
    real_refine = planner.refine_route
    monkeypatch.setattr(planner, 'refine_route', lambda coarse, *a, **k: refined.append(coarse['metadata']['resolution_m']) or real_refine(coarse, *a, **k))
    result = find_routes(replace(settings, cascade_resolution_m=10))
    cascade = result['search']['cascade']
    assert cascade['status'] == 'valid' and cascade['cost'] > 0 and not cascade['used']
    assert cascade['reason'].startswith('the intermediate route failed validation before refinement (side slope exceeds')
    assert refined == [20] and [a['attempt'] for a in result['search']['refinement']] == [0]
    assert result['routes'][0]['coordinates'] == off['routes'][0]['coordinates'] and result['routes'][0]['cost'] == off['routes'][0]['cost']


def test_a_rejected_cascade_route_competes_with_the_refined_coarse_route(two_tier):
    # Walls across the whole patch: the 10 m route detours, and the LiDAR still rejects part of it, so the
    # coarse route is refined too and the cheaper result (the same coarse line) is kept.
    wall = lambda x, y: plane(x, y)+np.where((np.abs(x-450800) <= 3) | (np.abs(x-451300) <= 3), 4., 0.)
    result = find_routes(two_tier(lidar=wall, corridor_width_m=60, cascade_resolution_m=10))
    cascade = result['search']['cascade']
    attempts = result['search']['refinement']
    assert cascade['status'] == 'valid' and cascade['moved'] and not cascade['used'] and 'scores better' in cascade['reason']
    assert attempts[0]['attempt'] == 'cascade' and attempts[0]['rejected'] and attempts[1]['attempt'] == 0
    route = result['routes'][0]
    assert route['cost'] < cascade['cost'] and {p['resolution_m'] for p in route['pieces']} == {20}
    assert not any('intermediate search moved the route' in w for w in result['warnings'])


def test_alternatives_refine_from_their_coarse_route_without_the_cascade(two_tier, monkeypatch):
    from aco_router import planner
    real, calls = planner.refine_with_retries, []
    def spy(*args, **kwargs):
        out = real(*args, **kwargs)
        calls.append((kwargs['winning'], args[9]))  # args[9]: the route's search record
        return out
    monkeypatch.setattr(planner, 'refine_with_retries', spy)
    result = find_routes(two_tier(lidar=GAPPED_WALL, corridor_width_m=60, alternatives=True, cascade_resolution_m=10))
    assert len(result['routes']) >= 2 and [w for w, _ in calls] == [True]+[False]*(len(calls)-1)
    winner, alternatives = calls[0][1], [r for _, r in calls[1:]]
    assert winner['cascade']['status'] == 'valid' and winner['cascade']['used']
    for record in alternatives:
        assert record['cascade'] == record['cascade'] | {'status': 'skipped', 'reason': 'alternatives refine from their coarse route', 'used': False}
        assert record['cascade']['expanded'] == 0
        assert [a['attempt'] for a in record['refinement']] == list(range(len(record['refinement'])))  # coarse attempts only
    for route in result['routes'][1:]:
        # An alternative keeps only its refinement records, each attempt timed.
        assert list(route['search']) == ['refinement'] and {p['resolution_m'] for p in route['pieces']} <= {20, 4}
        assert route['search']['refinement'] and all(a['runtime_s'] > 0 for a in route['search']['refinement'])


def test_cascade_is_skipped_without_enough_finer_data(two_tier):
    # LiDAR only in a 200 m strip: about 15% of the 1.4 km route, below CASCADE_MIN_SHARE.
    strip = lambda x, y: np.where(x < 450800, plane(x, y)+8, np.nan)
    result = find_routes(two_tier(lidar=strip, cascade_resolution_m=10))
    cascade = result['search']['cascade']
    assert cascade['status'] == 'skipped' and 'of the route lies on finer data' in cascade['reason'] and not cascade['used']
    assert [a['attempt'] for a in result['search']['refinement']] == [0]


def test_upsample_mask_takes_the_nearest_coarse_cell():
    from aco_router.planner import upsample_mask
    coarse, fine = Terrain(np.zeros((3, 3)), 20, 20), Terrain(np.zeros((8, 8)), 10, 10)
    mask = np.zeros((3, 3), bool); mask[1, 2] = True
    # Fine local = coarse local + (5, 5): fine cell (r, c) sits at coarse (10r-5, 10c-5).
    out = upsample_mask(mask, coarse, fine, np.array([5., 5.]))
    assert out.shape == (8, 8) and set(zip(*np.nonzero(out))) == {(r, c) for r in (2, 3) for c in (4, 5)}


def test_resampled_segments_keep_their_curve():
    from aco_router.terrain import resample, translated
    curve = bezier((0, 0), (40, 20), 0, math.pi/2, 10, arm=12)
    moved = translated(curve, (100, 50))
    fine = resample(moved, 1)
    assert len(fine.points) > 4*len(curve.points)
    assert np.allclose(fine.points[[0, -1]], moved.points[[0, -1]]) and np.allclose(fine.headings[[0, -1]], curve.headings[[0, -1]])
    assert fine.curvature.max() == pytest.approx(curve.curvature.max(), rel=.05)
    line = resample(translated(straight((0, 0), (30, 0), 10), (5, 5)), 1)
    assert len(line.points) == 31 and np.allclose(line.points[-1], [35, 5])


from aco_router import search as search_module
from aco_router.planner import grid_check, grid_check_warning, grid_fallback, round_corners

FIXTURES = Path(__file__).parent/'fixtures'


def steep_hillside():
    """A real 23 m CDED hillside (585 m climb in 1.4 km, mapped river as barrier) where the lattice once failed."""
    with np.load(FIXTURES/'steep_hillside_23m.npz') as f:
        terrain = Terrain(f['elevation'], float(f['dx']), float(f['dy']), f['blocked'], f['streams'])
        return terrain, tuple(int(v) for v in f['start']), tuple(int(v) for v in f['goal'])


def test_one_step_bends_respect_radius_and_reach_every_turn():
    dx = dy = 23.
    library = primitives(dx, dy, 3)
    offsets = [(0,1),(1,2),(1,1),(2,1),(1,0),(2,-1),(1,-1),(1,-2),(0,-1),(-1,-2),(-1,-1),(-2,-1),(-1,0),(-2,1),(-1,1),(-1,2)]
    for heading, edges in enumerate(library):
        for turn in (-6, -4, -2, -1, 1, 2, 4, 6):
            end = (heading+turn) % 16
            step = [e for e in edges if (e[0], e[1], e[2]) == (*offsets[end], end)]
            # Bends up to 45 degrees land on the new heading's own lattice step; sharper ones only
            # where a cubic over that step keeps the radius (a 90 degree bend from an axis cannot at 23 m).
            assert len(step) == 1 or (abs(turn) > 2 and not step)
            if not step:
                continue
            shape = step[0][3].shape
            dense = bezier(shape[1], shape[2], shape[3], shape[4], dx/64, arm=shape[5])
            assert dense.curvature.max() <= 1/3+1e-9
    assert sum(map(len, library)) == 16*(1+8+2)+80  # 80 one-step bends at 23 m and a 3 m radius
    # A radius wider than a cell leaves only the wide turns and switchbacks.
    assert sum(map(len, primitives(dx, dy, 60))) == 16*(1+8+2)


def test_primitive_samples_match_the_validators_spacing():
    # The validator densifies exported routes to a quarter cell; if a primitive's samples were farther
    # apart it would test grades the search never saw (a 15 km route failed its steep-run check so).
    for spacing in (23., 10., 2.):
        library = primitives(spacing, spacing, 3)
        worst = max(float(np.linalg.norm(np.diff(e[3].points, axis=0), axis=1).max()) for h in library for e in h)
        assert worst <= spacing/4*(1+1e-9)


def test_lattice_follows_a_steep_hillside_the_grid_can(monkeypatch):
    terrain, start, goal = steep_hillside()
    advanced = Constraints(**PROFILES['advanced'])
    found = search(terrain, start, goal, advanced, Weights(), time_limit_s=120)
    assert found.status == 'valid' and found.metrics['max_grade_pct'] <= advanced.max_grade_pct+1e-6
    assert found.metrics['max_side_slope_pct'] <= advanced.max_side_slope_pct+1e-6
    # Without the one-step bends the turns were two cells wide and this hillside was "infeasible".
    monkeypatch.setattr(search_module, 'one_step_turn', lambda *a, **k: None)
    search_module.packed_library.cache_clear()
    try:
        assert search(terrain, start, goal, advanced, Weights(), time_limit_s=120).status == 'infeasible'
        check, grid_route = grid_check(terrain, start, goal, Settings(profile='advanced'), lambda: False, lambda info: None)
        assert check['status'] == 'valid' and check['length_m'] > 1400
        assert 'probably exists' in grid_check_warning(check, Settings(profile='advanced'), 23)
        # Its zig-zags cross 60-100% slopes: any 3 m fillet climbs the fall line, so no fallback is offered.
        rounded = grid_fallback(terrain, start, goal, replace(Settings(profile='advanced'), constraints=advanced), grid_route, lambda: False)
        assert rounded is None or rounded[1]['max_grade_pct'] <= advanced.max_grade_pct+1e-6
    finally:
        monkeypatch.undo()
        search_module.packed_library.cache_clear()


def test_rounded_grid_route_is_a_valid_fallback():
    # An 8-direction route with 45 and 90 degree corners; rounding keeps a 3 m radius and cuts each corner.
    terrain = flat((12, 12))
    cells = [(1, 1), (1, 2), (1, 3), (2, 4), (3, 5), (4, 5), (5, 5), (5, 6), (5, 7)]
    xy = [np.array([c*10., r*10.]) for r, c in cells]
    segments = [straight(a, b, 2.5) for a, b in zip(xy, xy[1:])]
    c = limits(min_turn_radius_m=3)
    segments, metrics = round_corners(terrain, cells[0], cells[-1], segments, c, Weights())
    assert metrics['min_turn_radius_m'] >= 3 and not metrics['self_crossings']
    assert metrics['distance_m'] < sum(np.linalg.norm(b-a) for a, b in zip(xy, xy[1:]))
    # Corners cannot be rounded when the radius does not fit in half of each leg.
    assert round_corners(terrain, cells[0], cells[-1], [straight(a, b, 2.5) for a, b in zip(xy, xy[1:])], limits(min_turn_radius_m=60), Weights()) is None


def test_grid_check_tells_no_route_from_unformable_route(local_settings):
    from pyproj import Transformer
    lon, lat = Transformer.from_crs(32710, 4326, always_xy=True).transform(500345, 4499765)
    # A 10 km turn radius leaves the lattice straight lines only, and the destination is off every heading.
    settings = replace(local_settings, end_lat=lat, end_lon=lon, construction=True, constraints=replace(local_settings.constraints, min_turn_radius_m=10000))
    result = find_routes(settings, escalate=())
    assert result['status'] == 'infeasible' and result['search']['grid_check']['status'] == 'valid'
    assert any('8-direction grid search' in w and 'probably exists' in w for w in result['warnings'])
    walled = Terrain(np.zeros((12, 12)), 10, 10, np.zeros((12, 12), bool) | (np.arange(12) == 6)[None, :])
    check, _ = grid_check(walled, (5, 1), (5, 10), Settings(), lambda: False, lambda info: None)
    assert check['status'] == 'infeasible' and 'has none' in grid_check_warning(check, Settings(), 10)


def test_auto_uses_data_covering_most_of_a_drawn_area(two_tier):
    # A diamond inside the 4 m LiDAR patch except for its east tip: its bounding box is 10% uncovered,
    # the polygon itself about 1%.
    ring = [lonlat(x, y) for x, y in ((450700, 5501000), (451000, 5501280), (451480, 5501000), (451000, 5500720))]
    (slon, slat), (elon, elat) = lonlat(450800, 5501000), lonlat(451300, 5501000)
    settings = replace(two_tier(), search_polygon=[list(p) for p in ring], bounds=None, start_lat=slat, start_lon=slon, end_lat=elat, end_lon=elon)
    resolved, auto = resolve_auto(settings, mrdem=False)
    assert resolved.resolution_m == 4 and auto['native_m'] == 4
    strict, auto = resolve_auto(replace(settings, auto_coverage_min_pct=100), mrdem=False)
    assert strict.resolution_m == 20 and 'of the search area (auto_coverage_min_pct = 100)' in auto['reason']
    with pytest.raises(ValueError):
        replace(settings, auto_coverage_min_pct=0).validate()


# --- Edge tables (plan step B1): the table path must reproduce the measured path exactly --------

def _relief(seed, shape=(11, 11)):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    z = xx*rng.uniform(.5, 2.5)+np.sin(yy/2+seed)*rng.uniform(0, 4)+rng.uniform(0, .5, shape)
    t = Terrain(z, 5, 5, blocked=rng.random(shape) < .06)
    t.blocked[1, 1] = t.blocked[9, 9] = False
    return t


def _table_cases():
    relief_limits = limits(max_grade_pct=60, sustained_grade_pct=30, max_steep_m=40, recovery_m=5, max_side_slope_pct=200)
    narrow = Terrain(np.tile((np.arange(40)[::-1]*1.5)[:, None], (1, 12)), 5, 5)
    obstacle = np.full((40, 40), 100.); obstacle[12:28, 15:22] = np.nan
    hillside, h_start, h_goal = steep_hillside()
    return {
        'relief_grid': (_relief(0), (1, 1), (9, 9), relief_limits, Weights(), dict(construction=False)),
        'relief_lattice': (_relief(1), (1, 1), (9, 9), replace(relief_limits, min_turn_radius_m=2), Weights(), {}),
        'narrow_switchbacks': (narrow, (37, 6), (2, 6), limits(max_grade_pct=35, sustained_grade_pct=12, max_steep_m=30,
                                                                recovery_m=10, min_turn_radius_m=5, max_side_slope_pct=100), DISTANCE, {}),
        'obstacle': (Terrain(obstacle, 10, 10), (20, 5), (20, 35), limits(min_turn_radius_m=5), Weights(), {}),
        'steep_hillside': (hillside, h_start, h_goal, Constraints(**PROFILES['advanced']), Weights(), {}),
        'tired_start': (narrow, (37, 6), (2, 6), limits(max_grade_pct=35, sustained_grade_pct=12, max_steep_m=30,
                                                         recovery_m=10, min_turn_radius_m=5, max_side_slope_pct=100),
                        Weights(), dict(start_state=(20, 0), goal_state=(0, 0))),
        # A 5 m radius on 2 m and 1 m grids: 99 and 198 sub-steps, two and four words of steep bits (plan step E5);
        # the steep rule binds on both (a 1 000 m max_steep_m makes them 12% and 21% cheaper).
        'wide_turns_2m': (_ramp(2., 40, 20, .2), (37, 10), (2, 10), limits(max_grade_pct=35, sustained_grade_pct=12, max_steep_m=30,
                                                                         recovery_m=10, min_turn_radius_m=5, max_side_slope_pct=100),
                          Weights(), {}),
        'wide_turns_1m': (_ramp(1., 60, 30, .16), (57, 15), (2, 15), limits(max_grade_pct=35, sustained_grade_pct=12, max_steep_m=20,
                                                                          recovery_m=5, min_turn_radius_m=5, max_side_slope_pct=100),
                          Weights(), {}),
    }


def _ramp(spacing, rows, cols, slope):
    """A plane rising toward row 0 at slope, with 0.3 m of seeded noise, on spacing-metre cells."""
    z = np.tile((np.arange(rows)[::-1]*spacing*slope)[:, None], (1, cols))
    return Terrain(z+np.random.default_rng(0).uniform(0, .3, z.shape), spacing, spacing)


def _same_search(a, b):
    assert (a.status, a.expanded, a.optimal) == (b.status, b.expanded, b.optimal)
    assert (a.metrics is None) == (b.metrics is None)
    if a.metrics:
        assert a.metrics['objective_cost'] == b.metrics['objective_cost']
        assert len(a.segments) == len(b.segments)
        assert all(np.array_equal(x.points, y.points) and np.array_equal(x.headings, y.headings) for x, y in zip(a.segments, b.segments))


@pytest.mark.parametrize('tile', [64, 8])
@pytest.mark.parametrize('case', list(_table_cases()))
def test_edge_tables_reproduce_the_measured_search(case, tile, monkeypatch):
    terrain, start, goal, c, w, kwargs = _table_cases()[case]
    monkeypatch.setattr(search_module, 'EDGE_TILE', tile)
    measured = search(terrain, start, goal, c, w, time_limit_s=120, use_tables=False, **kwargs)
    tabled = search(terrain, start, goal, c, w, time_limit_s=120, use_tables=True, **kwargs)
    assert measured.edge_tables == {'used': False, 'reason': 'off'}
    assert tabled.edge_tables['used'] and tabled.edge_tables['tile'] == tile and tabled.edge_tables['tiles_built'] > 0
    assert measured.status in ('valid', 'infeasible')
    _same_search(measured, tabled)


def test_edge_tables_respect_corridor_and_forbid(monkeypatch):
    monkeypatch.setattr(search_module, 'EDGE_TILE', 8)
    terrain, start, goal, c, w, _ = _table_cases()['obstacle']
    free = search(terrain, start, goal, c, w, time_limit_s=60)
    # A corridor north of the block and a ban on the free route's middle primitives both move the route.
    corridor = np.zeros(terrain.elevation.shape, bool); corridor[:14] = True; corridor[18:23, :8] = corridor[18:23, 32:] = True
    corridor[14:18, 2:8] = corridor[14:18, 32:38] = True
    keys = primitive_keys(terrain, free.segments, c)
    forbid = keys[len(keys)//3:2*len(keys)//3]
    for extra in (dict(corridor=corridor), dict(forbid=forbid), dict(corridor=corridor, forbid=forbid)):
        measured = search(terrain, start, goal, c, w, time_limit_s=60, use_tables=False, **extra)
        tabled = search(terrain, start, goal, c, w, time_limit_s=60, use_tables=True, **extra)
        _same_search(measured, tabled)
        assert tabled.edge_tables['used'] and measured.metrics['objective_cost'] >= free.metrics['objective_cost']
        if 'forbid' in extra:
            assert set(primitive_keys(terrain, tabled.segments, c)).isdisjoint(forbid)


def test_edge_table_fallbacks(monkeypatch):
    terrain, start, goal, c, w, _ = _table_cases()['obstacle']
    # Small grids measure directly unless forced.
    assert search(terrain, start, goal, c, w).edge_tables == {'used': False, 'reason': 'grid under 20000 cells'}
    # Past the pool cap the remaining tiles are measured directly, with the same outcome.
    monkeypatch.setattr(search_module, 'EDGE_TILE', 8)
    measured = search(terrain, start, goal, c, w, use_tables=False)
    per_tile_mb = 8*8*len(search_module.packed_library(10., 10., 5., True)[1])*search_module.edge_entry_bytes(1)/1024**2
    monkeypatch.setattr(search_module, 'EDGE_TABLE_MAX_MB', 3.5*per_tile_mb)
    capped = search(terrain, start, goal, c, w, use_tables=True)
    assert capped.edge_tables['tiles_built'] == 3 and capped.edge_tables['tiles_direct'] > 0
    _same_search(measured, capped)


def test_edge_tables_reproduce_the_planner(obstacle_settings, monkeypatch):
    # Corridor bands, screen-guided heuristics and the whole-area proof, all with tables on 8-cell tiles.
    settings = replace(obstacle_settings, construction=True, constraints=replace(obstacle_settings.constraints, min_turn_radius_m=5))
    measured = find_routes(settings)
    monkeypatch.setattr(search_module, 'EDGE_TABLE_MIN_CELLS', 0)
    monkeypatch.setattr(search_module, 'EDGE_TILE', 8)
    monkeypatch.setattr(search_module, 'EDGE_TABLE_AFTER', 0)
    tabled = find_routes(settings)
    assert [(r['cost'], r['coordinates']) for r in measured['routes']] == [(r['cost'], r['coordinates']) for r in tabled['routes']]
    assert measured['search']['expanded'] == tabled['search']['expanded']
    assert not measured['model']['edge_tables']['used'] and tabled['model']['edge_tables']['used']
    # Plan step E7: tables that come on partway through every search give the same result again.
    monkeypatch.setattr(search_module, 'EDGE_TABLE_AFTER', tabled['search']['expanded']//2)
    later = find_routes(settings)
    assert [(r['cost'], r['coordinates']) for r in later['routes']] == [(r['cost'], r['coordinates']) for r in tabled['routes']]
    assert later['search']['expanded'] == tabled['search']['expanded']
    assert later['model']['edge_tables']['after'] == tabled['search']['expanded']//2


def test_live_view_does_not_change_the_table_search(monkeypatch):
    monkeypatch.setattr(search_module, 'EDGE_TILE', 8)
    t = Terrain(np.random.default_rng(3).uniform(0, 2, (30, 30)), 10, 10)
    c = limits(max_grade_pct=40, sustained_grade_pct=40, max_side_slope_pct=100)
    plain = search(t, (2, 2), (27, 27), c, Weights(), use_tables=False)
    monkeypatch.setattr(search_module, 'LIVE_VIEW_S', 0.)
    shots = []
    live = search(t, (2, 2), (27, 27), c, Weights(), use_tables=True, live=lambda visits, points: shots.append((visits, points)))
    _same_search(plain, live)
    assert shots and shots[-1][0].sum() > 0


# --- Parallel tile builds (plan step B1b): kernels.build_tiles equals build_tiles_serial bit for bit --

@pytest.fixture
def numba_threads():
    """search.set_threads, with the calling thread's Numba thread count restored afterwards."""
    import numba
    before = numba.get_num_threads()
    yield search_module.set_threads
    numba.set_num_threads(before)


def _build_all(builder, terrain, c, w, corridor=None, tile=8):
    """Every tile of the grid, in reverse order into shuffled slots, on zeroed tables."""
    from aco_router import kernels
    arrays = search_module.packed_library(terrain.dx, terrain.dy, c.min_turn_radius_m, True)[0]
    rows, cols = terrain.elevation.shape
    count = -(-rows//tile)*-(-cols//tile)
    size = count*tile*tile*len(arrays['e_len'])
    out = (np.zeros(size, np.uint8), np.zeros(size), np.zeros((size, kernels.steep_words(arrays['e_len'])), np.uint64))
    tiles = np.arange(count, dtype=np.int64)[::-1].copy()
    slots = np.random.default_rng(0).permutation(count).astype(np.int64)
    builder(tiles, slots, tile, *out, *search_module.measure_args(terrain, arrays, c, w, corridor))
    return out


@pytest.mark.parametrize('case', list(_table_cases()))
def test_parallel_tile_builder_matches_serial_bit_for_bit(case, numba_threads):
    from aco_router import kernels
    terrain, _, _, c, w, kwargs = _table_cases()[case]
    if kwargs.get('construction') is False:
        c = replace(c, min_turn_radius_m=0)
    assert numba_threads(4) == 4
    corridors = [None]
    if case == 'obstacle':
        corridors.append(np.random.default_rng(1).random(terrain.elevation.shape) < .7)
    for corridor in corridors:
        serial = _build_all(kernels.build_tiles_serial, terrain, c, w, corridor)
        parallel = _build_all(kernels.build_tiles, terrain, c, w, corridor)
        assert serial[0].any() and serial[0].max() == 1
        assert np.array_equal(serial[0], parallel[0])
        assert np.array_equal(serial[1].view(np.uint64), parallel[1].view(np.uint64))
        assert np.array_equal(serial[2], parallel[2])
        if case.startswith('wide_turns'):
            # Every word of the steep bits is in use, not just the first.
            assert serial[2].shape[1] == {'wide_turns_2m': 2, 'wide_turns_1m': 4}[case] and (serial[2] != 0).any(axis=0).all()


@pytest.mark.parametrize('case, words', [('wide_turns_2m', 2), ('wide_turns_1m', 4), ('obstacle', 1)])
def test_edge_tables_hold_primitives_past_64_sub_steps(case, words, monkeypatch):
    # Plan step E5: a library longer than one uint64 of steep bits gets more words instead of measuring directly.
    from aco_router import kernels
    terrain, start, goal, c, w, kwargs = _table_cases()[case]
    arrays = search_module.packed_library(terrain.dx, terrain.dy, c.min_turn_radius_m, True)[0]
    assert kernels.steep_words(arrays['e_len']) == words and (arrays['e_len'].max()-1 > 64) == (words > 1)
    monkeypatch.setattr(search_module, 'EDGE_TILE', 8)
    tabled = search(terrain, start, goal, c, w, time_limit_s=120, use_tables=True, **kwargs)
    assert tabled.edge_tables['used'] and tabled.edge_tables['steep_words'] == words and tabled.status == 'valid'
    # The pool is sized and charged at the library's entry size: ok, cost and `words` uint64 words.
    entry = search_module.edge_entry_bytes(words)
    assert entry == 9+8*words
    per_tile = 8*8*len(arrays['e_len'])*entry
    tables = search_module._EdgeTables(terrain.elevation.shape, len(arrays['e_len']), 8, 20.5*per_tile/1024**2, words)
    assert tables.max_slots == 20 and tables.growth() == min(8, tables.index.size)*per_tile
    tables.build(0, search_module.measure_args(terrain, arrays, c, w))
    assert tables.bits.shape == (len(tables.ok), words) and tables.nbytes == len(tables.ok)*entry == 8*per_tile


def test_table_search_is_the_same_on_one_and_many_threads(numba_threads, monkeypatch):
    monkeypatch.setattr(search_module, 'EDGE_TILE', 8)
    for case in ('steep_hillside', 'obstacle', 'wide_turns_2m', 'wide_turns_1m'):
        terrain, start, goal, c, w, kwargs = _table_cases()[case]
        measured = search(terrain, start, goal, c, w, time_limit_s=120, use_tables=False, **kwargs)
        for threads in (1, 4):
            assert numba_threads(threads) == threads == search_module.build_threads()
            tabled = search(terrain, start, goal, c, w, time_limit_s=120, use_tables=True, **kwargs)
            assert tabled.edge_tables['threads'] == threads
            _same_search(measured, tabled)


@pytest.mark.parametrize('case', list(_table_cases()))
def test_tables_that_come_on_partway_give_the_same_search(case, numba_threads, monkeypatch):
    # Plan step E7: the search measures every edge until it has expanded `after` states, then uses tables; the switch
    # falls exactly on the count (chunks stop there) and changes nothing, on serial and parallel builds alike.
    monkeypatch.setattr(search_module, 'EDGE_TILE', 8)
    terrain, start, goal, c, w, kwargs = _table_cases()[case]
    measured = search(terrain, start, goal, c, w, time_limit_s=120, use_tables=False, **kwargs)
    assert measured.expanded > 2
    for threads in (1, 4):
        numba_threads(threads)
        for after in (0, 1, measured.expanded//2, measured.expanded-1):
            switched = search(terrain, start, goal, c, w, time_limit_s=120, use_tables=True, tables_after=after, **kwargs)
            _same_search(measured, switched)
            assert switched.pruned == measured.pruned
            assert switched.edge_tables['used'] and switched.edge_tables['after'] == after
            assert switched.edge_tables['from_expanded'] == after and switched.edge_tables['threads'] == threads
    # A search that ends first never builds a tile and says so.
    never = search(terrain, start, goal, c, w, time_limit_s=120, use_tables=True, tables_after=measured.expanded+1, **kwargs)
    _same_search(measured, never)
    assert never.edge_tables == {'used': False, 'reason': f'ended before {measured.expanded+1} expansions', 'after': measured.expanded+1}


def test_edge_table_after_is_the_default_switch(monkeypatch):
    # By default (use_tables None, a grid of at least EDGE_TABLE_MIN_CELLS) the switch is EDGE_TABLE_AFTER; forcing
    # tables on (use_tables True) starts them at once; small grids stay as before.
    terrain, start, goal, c, w, _ = _table_cases()['obstacle']
    measured = search(terrain, start, goal, c, w, use_tables=False)
    monkeypatch.setattr(search_module, 'EDGE_TILE', 8)
    monkeypatch.setattr(search_module, 'EDGE_TABLE_MIN_CELLS', 0)
    monkeypatch.setattr(search_module, 'EDGE_TABLE_AFTER', 10)
    default = search(terrain, start, goal, c, w)
    assert default.edge_tables['after'] == default.edge_tables['from_expanded'] == 10
    assert search(terrain, start, goal, c, w, use_tables=True).edge_tables['after'] == 0
    _same_search(measured, default)
    monkeypatch.setattr(search_module, 'EDGE_TABLE_MIN_CELLS', 20_000)
    assert search(terrain, start, goal, c, w).edge_tables == {'used': False, 'reason': 'grid under 20000 cells'}


def test_tables_are_built_serially_without_a_threading_layer(numba_threads, monkeypatch):
    from aco_router import kernels
    assert kernels.threading_layer() in ('tbb', 'omp')  # tbb is a dependency on x86-64
    monkeypatch.setattr(kernels, 'threading_layer', lambda: None)
    monkeypatch.setattr(search_module, 'EDGE_TILE', 8)
    assert numba_threads(8) == 1 and search_module.build_threads() == 1
    terrain, start, goal, c, w, _ = _table_cases()['obstacle']
    assert search(terrain, start, goal, c, w, use_tables=True).edge_tables['threads'] == 1


def test_workers_setting(obstacle_settings, numba_threads, tmp_path):
    import numba
    import psutil
    from aco_router import kernels
    ini = Settings.from_ini('config.ini.template')
    assert ini.workers == 'auto' and ini.worker_count() == max(1, psutil.cpu_count(logical=True)-1)
    assert Settings.from_dict({'workers': 3}).worker_count() == 3
    (tmp_path/'w.ini').write_text('[planner]\nworkers = 2\n')
    assert Settings.from_ini(tmp_path/'w.ini').workers == 2
    for value in (0, -1, 1.5, True, 'two'):
        with pytest.raises(ValueError):
            Settings.from_dict({'workers': value})
    (tmp_path/'w.ini').write_text('[planner]\nworkers = two\n')
    with pytest.raises(ValueError):
        Settings.from_ini(tmp_path/'w.ini')
    result = find_routes(replace(obstacle_settings, workers=2))
    assert result['model']['threading_layer'] == kernels.threading_layer() and result['model']['threads'] == 2 == numba.get_num_threads()


# --- Corridor searches in parallel (plan step B2) ---------------------------------------------

@pytest.fixture
def three_corridor_settings(tmp_path):
    """Two no-data blocks between the endpoints: corridors north, between and south of them."""
    data = tmp_path/'dem'; data.mkdir()
    z = np.full((70, 70), 100.); z[16:31, 30:40] = np.nan; z[40:55, 30:40] = np.nan
    write_tif(data/'obstacles.tif', z)
    slon, slat = lonlat(450000+105, 5500000-355)
    elon, elat = lonlat(450000+605, 5500000-355)
    return Settings.from_dict(dict(start_lat=slat, start_lon=slon, end_lat=elat, end_lon=elon, data_dir=str(data),
                                   work_dir=str(tmp_path/'work'), resolution_m=10, buffer_m=150, time_limit_s=30,
                                   construction=False, constraints={'min_turn_radius_m': 0}, corridor_width_m=30,
                                   alternative_separation_m=30))


def _corridor_view(result):
    routes = [(r['rank'], r['corridor_id'], r['cost'], r['coordinates'], r['status'], r['optimal']) for r in result['routes']]
    return routes, [{k: v for k, v in e.items() if k not in ('runtime_s', 'resolved_alone')} for e in result['screen']['corridor_results']]


def test_parallel_corridors_match_serial(three_corridor_settings, numba_threads):
    from aco_router import kernels
    serial = find_routes(replace(three_corridor_settings, workers=1))
    parallel = find_routes(replace(three_corridor_settings, workers=4))
    assert serial['screen']['corridors'] >= 3 and len(serial['routes']) >= 3
    assert serial['screen']['corridor_workers'] == 1
    assert parallel['screen']['corridor_workers'] == (4 if kernels.threading_layer() in ('tbb', 'omp') else 1)
    assert _corridor_view(parallel) == _corridor_view(serial)


def test_parallel_corridors_need_a_thread_safe_layer(three_corridor_settings, monkeypatch):
    from aco_router import kernels, planner
    for layer in (None, 'workqueue'):
        monkeypatch.setattr(kernels, 'threading_layer', lambda layer=layer: layer)
        assert planner.corridor_workers(replace(three_corridor_settings, workers=4), 8) == 1
    monkeypatch.setattr(kernels, 'threading_layer', lambda: 'tbb')
    assert planner.corridor_workers(replace(three_corridor_settings, workers=4), 3) == 3


def test_parallel_corridor_failure_propagates(three_corridor_settings, numba_threads, monkeypatch, tmp_path):
    import threading
    from aco_router import kernels, planner
    from aco_router.web import run_job
    if kernels.threading_layer() not in ('tbb', 'omp'):
        pytest.skip('corridors run in parallel only on tbb or omp')
    real = planner.solve_route
    def solve_route(*args, **kwargs):
        if threading.current_thread().name.startswith('corridor'):
            raise RuntimeError('corridor task failed')
        return real(*args, **kwargs)
    monkeypatch.setattr(planner, 'solve_route', solve_route)
    with pytest.raises(RuntimeError, match='corridor task failed'):
        find_routes(replace(three_corridor_settings, workers=4))
    job, log = tmp_path/'job', tmp_path/'diagnostics.jsonl'
    job.mkdir()
    run_job(job, replace(three_corridor_settings, workers=4).to_dict(), 'search', log)
    assert json.loads((job/'status.json').read_text())['state'] == 'failed'
    record = json.loads(log.read_text().splitlines()[-1])
    assert record['event'] == 'failed' and 'corridor task failed' in record['traceback']
    assert not [t for t in threading.enumerate() if t.name.startswith('corridor')]


def test_search_memory_limit_counts_own_arrays_and_shared_rss_valve():
    import threading
    t = Terrain(np.full((40, 40), 100.), 10, 10)
    c, args = Constraints(min_turn_radius_m=0), ((5, 5), (35, 35))
    assert search(t, *args, c, DISTANCE, construction=False, memory_limit_mb=1, rss_limit_mb=1e9).status == 'memory_limit'
    assert search(t, *args, c, DISTANCE, construction=False, memory_limit_mb=1e9, rss_limit_mb=1e9).status == 'valid'
    event = threading.Event()
    assert search(t, *args, c, DISTANCE, construction=False, memory_limit_mb=1e9, rss_limit_mb=1, memory_event=event).status == 'memory_limit'
    assert event.is_set()
    # Another search sharing the event stops with memory_limit, even when cancelled too.
    assert search(t, *args, c, DISTANCE, construction=False, memory_limit_mb=1e9, rss_limit_mb=1e9, memory_event=event,
                  cancelled=event.is_set).status == 'memory_limit'


def test_search_stops_before_a_growth_step_would_cross_a_memory_limit(monkeypatch):
    # A 300 x 300 Dijkstra (90 000 states) grows the 3.625 MiB store (1.625 MiB table of 65 536 26-byte slots, 2 MiB
    # heap) to 5.25 MiB, allocating 3.25 MiB while the old table is still alive (6.875 MiB): a 6 MiB limit is crossed
    # only during that step. Refused, the table fills to load 0.75 (49 152 states), too few, so the search stops.
    # Allowed, the second doubling (11.75 MiB) is refused under 7 MiB and the 131 072-slot table at load 0.75 holds it.
    from aco_router import search as search_module
    t = Terrain(np.full((300, 300), 100.), 10, 10)
    c, args = Constraints(min_turn_radius_m=0), ((1, 1), (298, 298))
    run = lambda **kw: search(t, *args, c, DISTANCE, construction=False, heuristic=False, **({'use_tables': False} | kw))
    from aco_router import kernels
    assert search_module._Store().nbytes == 65536*(26+32)+search_module.FRONT_SLOTS*(8+8*kernels.FRONT_K)
    assert run(memory_limit_mb=6, rss_limit_mb=1e9).status == 'memory_limit'
    assert run(memory_limit_mb=7, rss_limit_mb=1e9).status == 'valid'
    # The first edge-table pool (eight 0.53 MiB tiles under a 4.5 MiB limit) would not fit beside the store: never
    # allocated, the tiles are measured directly, and the store's growth still stops the search.
    tables = run(memory_limit_mb=4.5, rss_limit_mb=1e9, use_tables=True)
    assert tables.status == 'memory_limit' and tables.edge_tables['pool_mb'] == 0 and tables.edge_tables['tiles_direct'] > 0
    assert run(memory_limit_mb=1e9, rss_limit_mb=1e9, use_tables=True).edge_tables['pool_mb'] > 0
    # The process RSS plus the new arrays must stay under rss_limit_mb (RSS fixed at 1000 MiB here).
    class Process:
        def memory_info(self):
            return type('info', (), {'rss': 1000*1024**2})()
    monkeypatch.setattr(search_module.psutil, 'Process', Process)
    assert run(memory_limit_mb=1e9, rss_limit_mb=1003).status == 'memory_limit'
    assert run(memory_limit_mb=1e9, rss_limit_mb=1004).status == 'valid'


def test_a_refused_table_doubling_fills_the_table_to_three_quarters(monkeypatch):
    # The 300 x 300 Dijkstra's second doubling (5.25 + 6.5 MiB) does not fit 9 MiB. Filling the 131 072-slot table to
    # load 0.75 instead holds all 90 000 states: the search finishes with the unlimited search's expansions and
    # route, where stopping at the refused doubling (load 0.5 only, as before) ended it with memory_limit.
    from aco_router import search as search_module
    t = Terrain(np.full((300, 300), 100.), 10, 10)
    c = Constraints(min_turn_radius_m=0)
    run = lambda mb: search(t, (1, 1), (298, 298), c, DISTANCE, construction=False, heuristic=False, use_tables=False,
                            memory_limit_mb=mb, rss_limit_mb=1e9)
    # Under 6 MiB even the first doubling is refused: the 65 536-slot table at 0.75 holds more, then the search stops.
    free, filled, small = run(1e9), run(9), run(6)
    assert free.table_load == search_module.TABLE_LOAD == .5 and filled.table_load == search_module.TABLE_LOAD_FULL == .75
    _same_search(free, filled)
    monkeypatch.setattr(search_module, 'TABLE_LOAD_FULL', search_module.TABLE_LOAD)
    stopped, small_stopped = run(9), run(6)
    assert stopped.status == 'memory_limit' and stopped.table_load == .5 and stopped.expanded < filled.expanded
    assert small.status == small_stopped.status == 'memory_limit' and small.expanded > small_stopped.expanded


def test_edges_are_int16_and_a_larger_library_is_rejected():
    from aco_router import search as search_module
    assert search_module._Store().edge.dtype == np.int16
    edge = (0, 1, 0, straight((0, 0), (10, 0), 2.5))
    assert len(search_module.pack([[edge]*100])[1]) == 100
    with pytest.raises(ValueError, match='int16'):
        search_module.pack([[edge]*search_module.EDGE_INDEX_LIMIT])


def test_parallel_tasks_share_one_memory_pool():
    # memory_limit_mb 10 over two tasks (a fixed share would be 5 MiB). One task holds `held` MiB of the pool while
    # the other runs the 300 x 300 Dijkstra, whose first doubling needs 6.875 MiB and whose 90 000 states need it:
    # beside 2 MiB it grows past the 5 MiB share and finishes; beside 4 MiB the sum would pass 10 MiB, so it stops.
    import threading
    from aco_router import planner
    t = Terrain(np.full((300, 300), 100.), 10, 10)
    c = Constraints(min_turn_radius_m=0)
    free = search(t, (1, 1), (298, 298), c, DISTANCE, construction=False, heuristic=False, use_tables=False)
    def run(held):
        ready, finished, pools = threading.Event(), threading.Event(), []
        def solve(item, run):
            pool = run['memory']['memory_pool']
            pools.append(pool)
            if item == 'hold':
                token = object()
                assert pool.request(token, 0, held)
                ready.set()
                finished.wait(60)
                pool.release(token)
                return None
            assert ready.wait(60)
            try:
                return search(t, (1, 1), (298, 298), c, DISTANCE, construction=False, heuristic=False, use_tables=False,
                              **(run['memory'] | {'rss_limit_mb': 1e9}))
            finally:
                finished.set()
        entries, _ = planner.parallel_tasks(['hold', 'search'], solve, Settings(workers=2, memory_limit_mb=10), 2,
                                            lambda: False, lambda info: None, None, lambda done, running: '', 'task')
        assert pools[0] is pools[1] and (pools[0].limit_mb, pools[0].share_mb) == (10, 5) and pools[0].used_mb == 0
        return entries[1]
    beside_small = run(2)
    _same_search(free, beside_small)
    assert run(4).status == 'memory_limit'


def test_a_pool_growth_past_a_memory_limit_measures_tiles_directly(monkeypatch):
    # A pool that cannot grow within memory_limit_mb (never allocated) or rss_limit_mb (frozen after its first
    # eight tiles) leaves the remaining tiles measured directly: the search goes on to the same route.
    from aco_router import search as search_module
    monkeypatch.setattr(search_module, 'EDGE_TILE', 8)
    terrain, start, goal, c, w, _ = _table_cases()['obstacle']
    measured = search(terrain, start, goal, c, w, use_tables=False)
    store_mb = search_module._Store().nbytes/1024**2
    slot_mb = 8*8*len(search_module.packed_library(10., 10., 5., True)[0]['e_len'])*search_module.edge_entry_bytes(1)/1024**2
    never = search(terrain, start, goal, c, w, use_tables=True, memory_limit_mb=store_mb+3*slot_mb, rss_limit_mb=1e9)
    assert never.edge_tables['tiles_built'] == 0 and never.edge_tables['tiles_direct'] > 0
    _same_search(measured, never)
    class Process:
        def memory_info(self):
            return type('info', (), {'rss': 1000*1024**2})()
    monkeypatch.setattr(search_module.psutil, 'Process', Process)
    frozen = search(terrain, start, goal, c, w, use_tables=True, memory_limit_mb=1e9, rss_limit_mb=1000+12*slot_mb)
    assert frozen.edge_tables['tiles_built'] == 8 and frozen.edge_tables['tiles_direct'] > 0
    _same_search(measured, frozen)
    # The first pool holds no more slots than the grid has tiles (2 x 2 of 32 cells).
    monkeypatch.setattr(search_module, 'EDGE_TILE', 32)
    small = search(terrain, start, goal, c, w, use_tables=True)
    assert round(small.edge_tables['pool_mb']/(16*slot_mb)) == 4  # 16 x the 8-cell slot; not the minimum of 8
    _same_search(measured, small)


def test_search_time_up_ends_with_time_limit():
    t = Terrain(np.full((40, 40), 100.), 10, 10)
    found = search(t, (5, 5), (35, 35), Constraints(min_turn_radius_m=0), DISTANCE, construction=False, time_up=lambda: True)
    assert found.status == 'time_limit'


@pytest.mark.parametrize('trip', ['own', 'rss'])
def test_memory_limited_parallel_corridors_are_resolved_alone(three_corridor_settings, numba_threads, monkeypatch, trip):
    # own: the shared pool is too small, so each corridor search (the owner's too) ends memory_limit.
    # rss: the shared RSS valve trips at once, so the running tasks end memory_limit and the rest never start.
    from aco_router import kernels, planner
    if kernels.threading_layer() not in ('tbb', 'omp'):
        pytest.skip('corridors run in parallel only on tbb or omp')
    serial = find_routes(replace(three_corridor_settings, workers=1))
    monkeypatch.setattr(planner, 'worker_memory', lambda settings, workers: (MemoryPool(1e-6, 1e-6), settings.memory_limit_mb)
                        if trip == 'own' else (MemoryPool(settings.memory_limit_mb, settings.memory_limit_mb/workers), 1e-6))
    if trip == 'own':
        # A memory-limited search keeps the incumbent it was seeded with; drop it in the workers so the owner corridor
        # ends without a route and its entry becomes the incumbent's (as when the incumbent needed loop repair).
        import threading
        real = planner.solve_route
        def solve_route(*args, **kwargs):
            found, attempts = real(*args, **kwargs)
            if threading.current_thread().name.startswith('corridor') and found.status == 'memory_limit':
                found.metrics, found.segments = None, []
            return found, attempts
        monkeypatch.setattr(planner, 'solve_route', solve_route)
    parallel = find_routes(replace(three_corridor_settings, workers=4))
    assert parallel['screen']['corridor_workers'] == 4
    assert _corridor_view(parallel) == _corridor_view(serial)
    marks = [e['resolved_alone'] for e in parallel['screen']['corridor_results'] if e['corridor_id'] is not None]
    assert len(marks) == serial['screen']['corridors'] >= 3
    # No entry without a corridor: the incumbent has an owner corridor, and it is among those re-solved.
    assert all(e['corridor_id'] is not None for e in serial['screen']['corridor_results'] + parallel['screen']['corridor_results'])
    # Every corridor, the incumbent's owner included, was re-solved alone; none was dropped.
    assert set(marks) == ({'memory_limit'} if trip == 'own' else {'memory_limit', 'not_started'})
    assert all(e['resolved_alone'] is None for e in serial['screen']['corridor_results'])


def test_a_corridor_finishing_after_the_rss_trip_is_resolved_alone(three_corridor_settings, numba_threads, monkeypatch):
    # The valve trips just as a corridor's first search ends exhausted: its wider band is skipped (the run is
    # stopping), so the corridor is re-solved alone, as are the others the trip stopped or kept from starting.
    import threading
    from aco_router import kernels, planner
    if kernels.threading_layer() not in ('tbb', 'omp'):
        pytest.skip('corridors run in parallel only on tbb or omp')
    serial = find_routes(replace(three_corridor_settings, workers=1))
    real, lock, fired = planner.solve_route, threading.Lock(), []
    def solve_route(*args, **kwargs):
        found, attempts = real(*args, **kwargs)
        with lock:
            fire = threading.current_thread().name.startswith('corridor') and not fired
            if fire:
                fired.append(True)
        if fire:
            found.status, found.metrics, found.segments = 'corridor_exhausted', None, []
            kwargs['memory']['memory_event'].set()
        return found, attempts
    monkeypatch.setattr(planner, 'solve_route', solve_route)
    parallel = find_routes(replace(three_corridor_settings, workers=4))
    assert fired and parallel['screen']['corridor_workers'] == 4
    assert _corridor_view(parallel) == _corridor_view(serial)
    assert all(e['resolved_alone'] in ('memory_limit', 'not_started') for e in parallel['screen']['corridor_results'])
    assert 'memory_limit' in {e['resolved_alone'] for e in parallel['screen']['corridor_results']}


# --- Refinement pieces in parallel (plan step B3) -----------------------------------------------

PARALLEL_ONLY = ('runtime_s', 'field_s', 'rerun', 'piece_workers')


def _refinement_view(result):
    """Routes and refinement records without timings or the keys only a parallel stretch records."""
    routes = [{k: r[k] for k in ('cost', 'cost_terms', 'coordinates', 'pieces', 'status', 'validated')} for r in result['routes']]
    attempts = [[{k: v for k, v in s.items() if k not in PARALLEL_ONLY} | {'pieces': [{k: v for k, v in p.items() if k not in PARALLEL_ONLY}
                                                                                     for p in s.get('pieces', [])]}
                 for s in a['stretches']] for a in result['search']['refinement']]
    return routes, attempts


def _parallel_layer():
    from aco_router import kernels
    if kernels.threading_layer() not in ('tbb', 'omp'):
        pytest.skip('refinement pieces run in parallel only on tbb or omp')


def _stretch(result):
    return result['search']['refinement'][0]['stretches'][0]


def test_parallel_refinement_matches_serial(two_tier, numba_threads):
    _parallel_layer()
    serial, parallel = find_routes(two_tier(workers=1)), find_routes(two_tier(workers=4))
    pieces = _stretch(parallel)['pieces']
    assert len(pieces) >= 2 and _stretch(parallel)['piece_workers'] == min(4, len(pieces))
    assert 'piece_workers' not in _stretch(serial) and not any('rerun' in p for p in pieces)
    assert _refinement_view(parallel) == _refinement_view(serial)


def test_parallel_piece_budgets_are_the_serial_loops_evaluated_live():
    # Piece i may run (D - T_before_i) x l_i / (L_from_i + later_m), as in the serial loop: D the refinement time
    # left at the stretch's start, T_before_i what pieces 0..i-1 have used so far (finished or still running),
    # L_from_i the length of pieces i, i+1, ... and later_m the length still to refine after the stretch.
    import threading
    from aco_router import planner
    def run(lengths, workers, time_s, later_m, piece):
        pairs, threads = [(i, i+1) for i in range(len(lengths))], set()
        def search_piece(u, v, budget, new, run):
            assert new == [] and run['memory']['memory_pool'].share_mb == 1000/workers
            threads.add(threading.current_thread().name)
            began = time.monotonic()
            return piece(u, budget, began) | {'runtime_s': time.monotonic()-began}
        began = time.monotonic()
        stretch_end = began+time_s*sum(lengths)/(sum(lengths)+later_m)  # the stretch's serial share, as refine_route sets it
        outcomes = planner.parallel_pieces(pairs, lengths, search_piece, Settings(workers=workers, memory_limit_mb=1000), workers,
                                           began+time_s, stretch_end, lambda: False, lambda info: None, None, 'stretch', later_m=later_m)
        assert all(t.startswith('piece') for t in threads)
        return outcomes
    lengths = [100., 300., 200., 400.]
    for workers in (2, 4):
        for later_m in (0., 1000.):
            # Instant pieces: each gets the serial budget with nothing used before it.
            out = run(lengths, workers, 10, later_m, lambda u, budget, began: {'status': 'refined', 'budget': budget()-began})
            assert [o['budget'] for o in out] == pytest.approx([10*l/(sum(lengths[i:])+later_m) for i, l in enumerate(lengths)], abs=.1)
    def until_spent(u, budget, began):
        while time.monotonic() < budget():
            time.sleep(.002)
        return {'status': 'time_limit'}
    def quick_first(u, budget, began):
        if u == 0:
            time.sleep(.1)
            return {'status': 'refined'}
        return until_spent(u, budget, began)
    # Last stretch (later_m = 0, B = D = 1 s). Piece 0 uses its whole half while piece 1 runs beside it: piece 1's
    # budget shrinks with piece 0's elapsed time, so both stop after B/2, as in the serial loop (not after B, as a
    # lane of one could). When piece 0 finishes after 0.1 s, piece 1 may use the rest of the stretch.
    assert [o['runtime_s'] for o in run([100., 100.], 2, 1., 0., until_spent)] == pytest.approx([.5, .5], abs=.06)
    assert [o['runtime_s'] for o in run([100., 100.], 2, 1., 0., quick_first)] == pytest.approx([.1, .9], abs=.06)
    # 200 m still to refine after the stretch (D = 2 s, B = 1 s): piece 1 gets (2 - 0.1) x 100/300 s, not B - 0.1.
    assert [o['runtime_s'] for o in run([100., 100.], 2, 2., 200., until_spent)] == pytest.approx([.5, .5], abs=.06)
    assert [o['runtime_s'] for o in run([100., 100.], 2, 2., 200., quick_first)] == pytest.approx([.1, 1.9/3], abs=.06)


def test_a_parallel_piece_whose_live_budget_runs_out_ends_time_limit(two_tier, numba_threads, monkeypatch):
    # The fine searches run until their budget is spent: each piece ends time_limit (never cancelled), within
    # the serial budget given what the pieces before it used.
    import sys
    from aco_router import planner
    from aco_router.search import SearchResult
    _parallel_layer()
    real = planner.search
    def fake(*args, **kwargs):
        if sys._getframe(1).f_code.co_name != '_search_piece':
            return real(*args, **kwargs)
        began = time.monotonic()
        while not kwargs['time_up']() and time.monotonic()-began < kwargs['time_limit_s']:
            time.sleep(.002)
        return SearchResult('time_limit', runtime_s=time.monotonic()-began)
    monkeypatch.setattr(planner, 'search', fake)
    # The walls leave no lattice route at all: the reach check would rule the pieces out before any search.
    monkeypatch.setattr(planner, 'REFINE_REACH_CHECK', False)
    wall = lambda x, y: plane(x, y)+np.where((np.abs(x-450800) <= 3) | (np.abs(x-451300) <= 3), 4., 0.)
    result = find_routes(two_tier(lidar=wall, corridor_width_m=60, time_limit_s=3, workers=4))
    stretch = _stretch(result)
    pieces = stretch['pieces']
    assert stretch['piece_workers'] >= 2 and len(pieces) >= 2
    assert all(p['search_status'] == 'time_limit' and p['status'] == planner.KEPT_BREAKS for p in pieces)
    assert all(p['reason'].startswith(('the fine search ended with time_limit', 'refinement time ran out')) for p in pieces)
    lengths = [p['to_m']-p['from_m'] for p in pieces]
    used = [p['runtime_s']+p['field_s'] for p in pieces]
    for i, p in enumerate(pieces):
        assert p['runtime_s'] <= (3-sum(used[:i]))*lengths[i]/sum(lengths[i:])+.25
    assert result['search']['refinement'][0]['runtime_s'] > 0


def test_parallel_pieces_that_cross_are_re_run_in_the_merge(two_tier, numba_threads, monkeypatch):
    """Piece 1 bulges north of its coarse line; piece 2's route through that bulge is free while the pieces are searched
    independently (its barrier is the coarse route only), so the merge finds the composite crossing and re-runs piece 2
    with piece 1 in its barrier, as the serial loop searches it from the start."""
    _parallel_layer()
    from aco_router import planner
    settings = lambda **extra: two_tier(construction=False, constraints={'min_turn_radius_m': 0}, **extra)
    real, calls = planner.search, []
    def spy(terrain, start, goal, *args, **kwargs):
        calls.append((terrain.dx, tuple(start), tuple(goal)))
        return real(terrain, start, goal, *args, **kwargs)
    monkeypatch.setattr(planner, 'search', spy)
    find_routes(settings(workers=1))
    first, second = sorted({(s, g) for dx, s, g in calls if dx < 10})  # the 4 m grid (local metres)
    assert first[1] == second[0]
    local = lambda cell, dx, dy: np.array([cell[1]*dx, cell[0]*dy], float)
    def crafted(terrain, start, goal):
        """Straight legs (x east, y south) relative to the cut vertex v; None for searches the test leaves alone."""
        a, b = local(start, terrain.dx, terrain.dy), local(goal, terrain.dx, terrain.dy)
        if (start, goal) == first:
            return [a, b+(-100, 0), b+(-100, -30), b+(-40, -30), b+(-20, 0), b]
        if (start, goal) == second:
            legs = [a, a+(-30, -5), a+(-70, -20), a+(-70, -50), a+(60, -50), a+(60, -5), b]
            dense = np.concatenate([np.linspace(p, q, 40) for p, q in zip(legs[:-1], legs[1:])])
            if not any(terrain.blocked[terrain.cell(p)] for p in dense):
                return legs
    def search_(terrain, start, goal, *args, **kwargs):
        found = real(terrain, start, goal, *args, **kwargs)
        legs = crafted(terrain, tuple(start), tuple(goal)) if terrain.dx < 10 and found.metrics is not None else None
        if legs is not None:
            found.segments = [straight(p, q, 1.) for p, q in zip(legs[:-1], legs[1:])]
        return found
    monkeypatch.setattr(planner, 'search', search_)
    serial, parallel = find_routes(settings(workers=1)), find_routes(settings(workers=4))
    pieces = _stretch(parallel)['pieces']
    assert [p['status'] for p in pieces] == ['refined', 'refined'] and [p.get('rerun') for p in pieces] == [None, 'merge']
    assert not any('rerun' in p for p in _stretch(serial)['pieces'])
    assert _refinement_view(parallel) == _refinement_view(serial)
    for result in (serial, parallel):
        route = result['routes'][0]
        assert route['validated'] and route['metrics']['self_crossings'] == 0 and route['self_crossings'] == []
        assert [p['grid'] for p in route['pieces']] == ['coarse', 'fine', 'fine', 'coarse']


def test_a_composite_failure_found_only_in_the_merge_re_runs_the_piece(two_tier, numba_threads, monkeypatch):
    """Each piece passes against the coarse route; the composite of both fine pieces fails (any composite failure, here
    a stand-in for a junction the validator rejects), so the merge re-runs the second piece as the serial loop runs it,
    which rejects it the same way and keeps it coarse."""
    _parallel_layer()
    from aco_router import planner
    real = planner.describe_route
    def describe_route(pieces, settings, frame=None):
        route = real(pieces, settings, frame)
        if not isinstance(pieces, planner.Piece) and sum(p.grid == 'fine' for p in pieces) >= 2:
            route = route | {'validated': False, 'validation_errors': ['two fine pieces meet']}
        return route
    monkeypatch.setattr(planner, 'describe_route', describe_route)
    serial, parallel = find_routes(two_tier(workers=1)), find_routes(two_tier(workers=4))
    pieces = _stretch(parallel)['pieces']
    assert [p['status'] for p in pieces] == ['refined', 'validation_failed'] and [p.get('rerun') for p in pieces] == [None, 'merge']
    assert pieces[1]['reason'] == 'two fine pieces meet' and _stretch(parallel)['status'] == 'partly refined'
    assert _refinement_view(parallel) == _refinement_view(serial)
    assert [p['grid'] for p in parallel['routes'][0]['pieces']] == ['coarse', 'fine', 'coarse']


def test_parallel_refinement_failure_propagates(two_tier, numba_threads, monkeypatch):
    import threading
    _parallel_layer()
    from aco_router import planner
    real = planner._search_piece
    def search_piece(*args, **kwargs):
        if threading.current_thread().name.startswith('piece'):
            raise RuntimeError('piece task failed')
        return real(*args, **kwargs)
    monkeypatch.setattr(planner, '_search_piece', search_piece)
    with pytest.raises(RuntimeError, match='piece task failed'):
        find_routes(two_tier(workers=4))
    assert not [t for t in threading.enumerate() if t.name.startswith('piece')]


@pytest.mark.parametrize('trip', ['own', 'rss'])
def test_memory_limited_parallel_pieces_are_re_run_with_the_full_limit(two_tier, numba_threads, monkeypatch, trip):
    # own: the shared pool is too small, so each piece search ends memory_limit (its accepted incumbent too).
    # rss: the shared RSS valve trips at once, so running pieces end memory_limit and the rest never start.
    _parallel_layer()
    from aco_router import planner
    serial = find_routes(two_tier(workers=1))
    monkeypatch.setattr(planner, 'worker_memory', lambda settings, workers: (MemoryPool(1e-6, 1e-6), settings.memory_limit_mb)
                        if trip == 'own' else (MemoryPool(settings.memory_limit_mb, settings.memory_limit_mb/workers), 1e-6))
    parallel = find_routes(two_tier(workers=4))
    marks = {p.get('rerun') for p in _stretch(parallel)['pieces']}
    assert marks == {'memory_limit'} if trip == 'own' else marks <= {'memory_limit', 'not_started'} and None not in marks
    assert _refinement_view(parallel) == _refinement_view(serial)


def test_a_piece_stopped_by_the_rss_trip_before_its_search_is_re_run(two_tier, numba_threads, monkeypatch):
    # The valve trips after a lane has started a piece but before its first search (while its field is computed):
    # the piece ends without searching, so it is marked memory_limited and re-run in the merge with the full limit.
    import threading
    _parallel_layer()
    from aco_router import planner
    serial = find_routes(two_tier(workers=1))
    real, lock, fired = planner._search_piece, threading.Lock(), []
    def search_piece(*args):
        run = args[-1]
        with lock:
            fire = threading.current_thread().name.startswith('piece') and not fired
            if fire:
                fired.append(True)
        if fire:
            run['memory']['memory_event'].set()
        return real(*args)
    monkeypatch.setattr(planner, '_search_piece', search_piece)
    parallel = find_routes(two_tier(workers=4))
    pieces = _stretch(parallel)['pieces']
    assert fired and 'memory_limit' in {p.get('rerun') for p in pieces} and None not in {p.get('rerun') for p in pieces}
    assert not any(p.get('reason') == 'refinement time ran out' for p in pieces)
    assert _refinement_view(parallel) == _refinement_view(serial)


def test_a_piece_left_no_time_by_the_pieces_before_it_is_not_searched(two_tier, numba_threads, monkeypatch):
    # Three pieces in two lanes; pieces 0 and 1 overrun (0.6 D and 1.1 D of the stretch's time D). When lane 0
    # reaches piece 2 they have used 1.2 D, so the serial loop would leave it nothing: it is not started, and with
    # the stretch's time gone by the merge it stays unsearched, so the attempt counts the stretch unmeasured.
    import threading
    _parallel_layer()
    from aco_router import planner
    monkeypatch.setattr(planner, 'REFINE_PIECE_M', 250)
    settings = lambda **extra: two_tier(time_limit_s=3, **extra)
    real, calls = planner._search_piece, []
    def record_cuts(*args):
        calls.append(args[:2])
        return real(*args)
    monkeypatch.setattr(planner, '_search_piece', record_cuts)
    find_routes(settings(workers=1))
    cuts = sorted(set(calls))
    assert len(cuts) == 3
    began, seen = {}, []
    def search_piece(*args):
        seen.append((threading.current_thread().name, cuts.index(args[:2])))
        if threading.current_thread().name.startswith('piece'):
            time.sleep({0: .6, 1: 1.1}.get(cuts.index(args[:2]), 0)*began['D'])
        return real(*args)
    real_parallel = planner.parallel_pieces
    def parallel_pieces(pairs, lengths, search_piece_, settings_, workers, deadline, *rest, **kwargs):
        began['D'] = deadline-time.monotonic()
        return real_parallel(pairs, lengths, search_piece_, settings_, workers, deadline, *rest, **kwargs)
    monkeypatch.setattr(planner, '_search_piece', search_piece)
    monkeypatch.setattr(planner, 'parallel_pieces', parallel_pieces)
    result = find_routes(settings(workers=2))
    attempt = result['search']['refinement'][0]
    stretch = attempt['stretches'][0]
    assert stretch['piece_workers'] == 2 and stretch['unmeasured'] and attempt['unmeasured'] == 1
    assert sorted(i for _, i in seen) == [0, 1]  # piece 2 was never searched, in a lane or the merge
    assert len(stretch['pieces']) == 2 and 'refinement time ran out before every piece was checked' in stretch['reason']


def test_the_last_parallel_task_running_takes_the_idle_threads(numba_threads, monkeypatch):
    # D1 item 5: a task builds edge tables on workers // min(W, tasks not yet finished) threads, set when it
    # starts and read again before each tile build. Two tasks on 4 workers start on 2 threads each; once the
    # first has finished, the second builds its remaining tiles on all 4, and the search is unchanged.
    import threading
    from aco_router import planner
    _parallel_layer()
    monkeypatch.setattr(search_module, 'EDGE_TILE', 8)
    terrain, start, goal, c, w, kwargs = _table_cases()['obstacle']
    fixed = search(terrain, start, goal, c, w, time_limit_s=120, use_tables=True, **kwargs)
    real, calls, names = search_module.set_threads, [], {}
    def spy(n):
        calls.append((threading.current_thread().name, n))
        return real(n)
    monkeypatch.setattr(search_module, 'set_threads', spy)
    monkeypatch.setattr(planner, 'set_threads', spy)
    second_started = threading.Event()
    def solve(i, run):
        names[i] = threading.current_thread().name
        if i == 0:
            assert second_started.wait(10)  # both tasks have started on their share
            return None
        second_started.set()
        give_up = time.monotonic()+10
        while run['memory']['threads']() != 4 and time.monotonic() < give_up:
            time.sleep(.01)
        return search(terrain, start, goal, c, w, time_limit_s=120, use_tables=True, threads=run['memory']['threads'], **kwargs)
    entries, _ = planner.parallel_tasks([0, 1], solve, Settings(workers=4, memory_limit_mb=1000), 2, lambda: False, lambda info: None, None,
                                        lambda done, running: '', 'lane')
    first, last = [n for name, n in calls if name == names[0]], [n for name, n in calls if name == names[1]]
    assert first == [2] and last[0] == 2 and len(last) > 1 and set(last[1:]) == {4}
    assert entries[1].edge_tables['threads'] == 4
    _same_search(fixed, entries[1])


def test_cascade_ladder_finds_a_weighted_route_where_the_exact_search_runs_out(two_tier, monkeypatch):
    # D1 item 6: the coarse line crosses the wall on the 10 m grid (no incumbent) and the exact cascade search
    # cannot finish (its rung gets no time). The weighted rungs before it find a route, which is refined,
    # validated and used; without the ladder the cascade found nothing.
    import sys
    from aco_router import planner
    real = planner.solve_route
    def exact_runs_out(terrain, start, goal, settings, deadline, *args, heuristic_weight=1., **kwargs):
        if sys._getframe(1).f_code.co_name == 'cascade_route' and heuristic_weight == 1:
            deadline = time.monotonic()
        return real(terrain, start, goal, settings, deadline, *args, heuristic_weight=heuristic_weight, **kwargs)
    monkeypatch.setattr(planner, 'solve_route', exact_runs_out)
    result = find_routes(two_tier(lidar=GAPPED_WALL, corridor_width_m=60, time_limit_s=60, cascade_resolution_m=10))
    cascade = result['search']['cascade']
    ladder = cascade['ladder']
    assert cascade['coarse_line'] != 'valid' and [r['weight'] for r in ladder] == list(planner.CASCADE_LADDER)
    # Weighted rungs restart unseeded; the exact rung is seeded with the cheapest of their routes and keeps it.
    assert all(r['status'] == 'valid' and r['cost'] and not r['seeded'] for r in ladder[:-1])
    assert ladder[-1]['seeded'] and ladder[-1]['status'] == 'time_limit' and ladder[-1]['cost'] == min(r['cost'] for r in ladder[:-1])
    assert cascade['status'] == 'time_limit' and cascade['weighted'] and cascade['used'] and cascade['cost'] == ladder[-1]['cost']
    route = result['routes'][0]
    assert route['validated'] and not route['optimal'] and route['fine_check']['passed'] is True
    assert all(p['refined'] for p in route['pieces'])


def test_cascade_ladder_falls_back_to_its_cheapest_route_that_does_not_cross_itself(two_tier, monkeypatch):
    # The exact rung (out of time) reports a route that crosses itself and loop repair (off here) cannot fix it: the
    # cheapest non-crossing route of the weighted rungs is used instead of giving up the cascade.
    import sys
    from aco_router import planner
    real = planner.solve_route
    def exact_crosses(terrain, start, goal, settings, deadline, *args, heuristic_weight=1., **kwargs):
        if sys._getframe(1).f_code.co_name != 'cascade_route' or heuristic_weight != 1:
            return real(terrain, start, goal, settings, deadline, *args, heuristic_weight=heuristic_weight, **kwargs)
        found, tried = real(terrain, start, goal, settings, time.monotonic(), *args, heuristic_weight=1., **kwargs)
        return replace(found, segments=list(found.segments), metrics=found.metrics | {'self_crossings': 1}), tried
    monkeypatch.setattr(planner, 'solve_route', exact_crosses)
    # Loop repair tries two re-solves and fixes nothing: the record still counts them.
    monkeypatch.setattr(planner, 'repair_loops', lambda terrain, start, goal, settings, found, *args, **kwargs: (found, 2))
    result = find_routes(two_tier(lidar=GAPPED_WALL, corridor_width_m=60, time_limit_s=60, cascade_resolution_m=10))
    cascade = result['search']['cascade']
    assert cascade['uncrossed_fallback'] and cascade['weighted'] and cascade['used'] and cascade['loop_repairs'] == 2
    assert cascade['cost'] == min(r['cost'] for r in cascade['ladder'][:-1])
    assert result['routes'][0]['validated'] and not result['routes'][0]['metrics']['self_crossings']


def test_cascade_with_a_holding_coarse_line_runs_one_exact_search(two_tier):
    # The coarse line holds on the intermediate grid (no wall): it is the incumbent of a single exact search, as before the ladder.
    result = find_routes(two_tier(corridor_width_m=60, time_limit_s=60, cascade_resolution_m=10))
    cascade = result['search']['cascade']
    assert cascade['coarse_line'] == 'valid' and 'ladder' not in cascade and not cascade['weighted']


def test_an_attempt_with_a_stretch_never_compared_for_want_of_a_transition_loses(two_tier, monkeypatch):
    # D1 item 7: the re-solve after a rejected attempt finds no transition point where the datasets agree, so its
    # stretch was never compared with the finer data. It rejects nothing but must not beat the measured attempt.
    from aco_router import planner
    real, real_agreement, count = planner.refine_route, planner._agreement, [0]
    def no_transition_on_resolve(*args, **kwargs):
        count[0] += 1
        if count[0] > 1:
            monkeypatch.setattr(planner, '_agreement', lambda *a: None)
        try:
            return real(*args, **kwargs)
        finally:
            monkeypatch.setattr(planner, '_agreement', real_agreement)
    monkeypatch.setattr(planner, 'refine_route', no_transition_on_resolve)
    wall = lambda x, y: plane(x, y)+np.where((np.abs(x-450800) <= 3) | (np.abs(x-451300) <= 3), 4., 0.)
    result = find_routes(two_tier(lidar=wall, corridor_width_m=60, time_limit_s=10))
    attempts = result['search']['refinement']
    assert len(attempts) == 2 and attempts[0]['unmeasured'] == 0 and attempts[0]['rejected']
    assert attempts[1]['rejected'] == 0 and attempts[1]['unmeasured'] >= 1
    assert all(s['no_transition'] and 'no transition point' in s['reason'] for s in attempts[1]['stretches'])
    assert result['routes'][0]['cost'] == pytest.approx(attempts[0]['cost'])  # the measured attempt wins


# --- Part E: lattice field (search.lattice_field / kernels.lattice_field) ---------------------------

def relief(seed, n=11):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:n, :n]
    z = xx*rng.uniform(.5, 2.5)+np.sin(yy/2+seed)*rng.uniform(0, 4)+rng.uniform(0, .5, (n, n))
    t = Terrain(z, 5, 5, blocked=rng.random((n, n)) < .06)
    t.blocked[1, 1] = t.blocked[n-2, n-2] = False
    return t


# Limits under which the steep rule never binds (sustained = maximum grade), and the same with it binding.
FREE = limits(max_grade_pct=60, sustained_grade_pct=60, max_steep_m=40, recovery_m=5, max_side_slope_pct=200, min_turn_radius_m=2)
STEEP = replace(FREE, sustained_grade_pct=15, max_steep_m=10, recovery_m=5)


@pytest.mark.parametrize('seed', range(4))
def test_lattice_field_is_the_lattice_cost_without_the_steep_rule(seed):
    """field_cell at a start equals the exact search's cost where the steep rule does not bind and never exceeds it
    where it does; it ignores only that rule, so the field is the same under both limits."""
    t, goal = relief(seed), (9, 9)
    for goal_heading in (None, 4):
        f = search_module.lattice_field(t, goal, FREE, Weights(), goal_heading=goal_heading)
        assert f.status == 'complete' and f.bound == math.inf
        assert np.array_equal(f.state, search_module.lattice_field(t, goal, STEEP, Weights(), goal_heading=goal_heading).state)
        for start in ((1, 1), (1, 8), (6, 2)):
            exact = search(t, start, goal, FREE, Weights(), goal_heading=goal_heading, time_limit_s=30)
            assert exact.status in ('valid', 'infeasible')
            if exact.metrics is None:
                assert f.cell[start] == math.inf
            else:
                assert f.cell[start] == pytest.approx(exact.metrics['objective_cost'], rel=1e-9)
            steep = search(t, start, goal, STEEP, Weights(), goal_heading=goal_heading, time_limit_s=30)
            if steep.metrics is not None:
                assert f.cell[start] <= steep.metrics['objective_cost']*(1+1e-12)


def _edge_costs(t, c, w, construction=True, corridor=None):
    """(r, c, heading, edge, target cell, target heading, cost) of every edge _measure accepts, as astar_chunk measures it."""
    from aco_router import kernels
    arrays, _, n_heading, _ = search_module.packed_library(t.dx, t.dy, c.min_turn_radius_m, construction)
    args = search_module.measure_args(t, arrays, c, w, corridor)
    elevation, blocked, streams, gx, gy, dx, dy, mask, use_mask = args[:9]
    limit_array, weight_array, lidar = args[-3:]
    buf = int(arrays['e_len'].max())
    scratch = (np.empty(buf), np.empty(buf), np.zeros(buf, bool), np.empty(buf, np.int64), np.empty(buf, np.int64))
    rows, cols = t.elevation.shape
    out = []
    for r in range(rows):
        for col in range(cols):
            for h in range(n_heading):
                for e in range(arrays['h_start'][h], arrays['h_start'][h]+arrays['h_count'][h]):
                    nr, nc = r+arrays['e_dr'][e], col+arrays['e_dc'][e]
                    if not (0 <= nr < rows and 0 <= nc < cols) or blocked[nr, nc]:
                        continue
                    ok, *terms, _ = kernels._measure(r, col, e, elevation, blocked, streams, gx, gy, dx, dy, mask, use_mask, arrays['e_start'], arrays['e_len'],
                                                     arrays['px'], arrays['py'], arrays['psin'], arrays['pcos'], arrays['pk'], limit_array, *scratch, lidar)
                    if ok:
                        out.append((r, col, h, e, nr, nc, int(arrays['e_nh'][e]), kernels._step_cost(*terms, weight_array)))
    return out, n_heading


@pytest.mark.parametrize('construction', [True, False])
def test_lattice_field_is_consistent_and_truncation_keeps_it_admissible(construction):
    """Per state, field(c, h) <= edge cost + field(c', h') for every edge (Bellman equality on the complete field);
    a field cut off at max_cost gives the unpopped states the heap top's value: still consistent, never above the complete field."""
    t, goal = relief(1), (9, 9)
    c = FREE if construction else replace(FREE, min_turn_radius_m=0)
    edges, n_heading = _edge_costs(t, c, Weights(), construction)
    full = search_module.lattice_field(t, goal, c, Weights(), construction=construction)
    cut = search_module.lattice_field(t, goal, c, Weights(), construction=construction, max_cost=.5*full.cell[1, 1])
    assert cut.status == 'bounded' and .5*full.cell[1, 1] < cut.bound < full.cell[1, 1] and cut.popped < full.popped
    assert np.all(cut.state <= full.state) and cut.cell[1, 1] == cut.bound
    for f in (full, cut):
        best = np.full(f.state.shape, np.inf)
        for r, col, h, e, nr, nc, nh, cost in edges:
            assert f.state[r, col, h] <= cost+f.state[nr, nc, nh]+1e-9*max(1., cost)
            best[r, col, h] = min(best[r, col, h], cost+f.state[nr, nc, nh])
        if f is full:
            best[goal] = 0.  # goal states (any heading: goal_heading free)
            finite = np.isfinite(f.state)
            assert np.allclose(f.state[finite], best[finite], rtol=1e-12) and np.array_equal(finite, np.isfinite(best))


def test_lattice_field_corridor_matches_the_corridor_search():
    t, start, goal = relief(2), (1, 1), (9, 9)
    corridor = corridor_mask([[5, 5], [45, 45]], t.elevation.shape, t.dx, t.dy, 12)
    f = search_module.lattice_field(t, goal, FREE, Weights(), corridor=corridor)
    whole = search_module.lattice_field(t, goal, FREE, Weights())
    exact = search(t, start, goal, FREE, Weights(), corridor=corridor, time_limit_s=30)
    assert exact.metrics is not None and f.cell[start] == pytest.approx(exact.metrics['objective_cost'], rel=1e-9)
    assert np.all(f.cell[corridor] >= whole.cell[corridor]-1e-9) and np.all(np.isinf(f.cell[~corridor]))


# --- Part E, E2: steep-state dominance (kernels.astar_chunk's front) -------------------------------

def _dominance_cases():
    cases = dict(_table_cases())
    for seed in range(4):
        cases[f'relief_steep_{seed}'] = (relief(seed), (1, 1), (9, 9), STEEP, Weights(), {})
    return cases


@pytest.mark.parametrize('case', list(_dominance_cases()))
def test_dominance_keeps_the_optimal_cost_and_expands_no_more(case):
    """A state dominated by another of its cell and heading (no more steep distance, at least as much recovery,
    no dearer) reaches the goal no cheaper: the exact cost is the same with and without pruning, never more expansions."""
    terrain, start, goal, c, w, kwargs = _dominance_cases()[case]
    plain = search(terrain, start, goal, c, w, time_limit_s=120, dominance=False, **kwargs)
    pruned = search(terrain, start, goal, c, w, time_limit_s=120, **kwargs)
    assert plain.status == pruned.status == 'valid' and plain.optimal == pruned.optimal
    assert pruned.metrics['objective_cost'] == pytest.approx(plain.metrics['objective_cost'], rel=1e-12)
    assert pruned.expanded <= plain.expanded and plain.pruned == 0
    if case in ('steep_hillside', 'tired_start', 'narrow_switchbacks'):
        assert pruned.pruned > 0 and pruned.expanded < plain.expanded/2


def test_dominance_front_prunes_a_steep_state_dominated_by_another_steep_state():
    from aco_router import kernels
    keys, sr, g = search_module._Store._front(8)
    n_rec, group = 7, 12345
    assert kernels._front_insert(keys, sr, g, group, 5, 3, 10., n_rec) == 1
    dominates = lambda steep, rec, cost, own=-1: kernels._front_dominates(keys, sr, g, group, steep, rec, cost, n_rec, own)
    assert dominates(7, 2, 10.) and dominates(5, 3, 10.5)         # more steep distance, less recovery, not cheaper
    assert not dominates(4, 3, 10.) and not dominates(7, 4, 10.)  # less steep distance, or more recovery
    assert not dominates(7, 2, 9.99)                               # cheaper
    assert not dominates(5, 3, 10., own=5*n_rec+3)                 # never by its own entry
    # A no-dearer state with no more steep distance and at least as much recovery replaces the entries it dominates.
    assert kernels._front_insert(keys, sr, g, group, 4, 3, 9., n_rec) == 0
    assert sorted(v for v in sr[kernels.find(keys, group)] if v >= 0) == [4*n_rec+3]
    # g is kept as float32 rounded up: a recorded cost never prunes a cheaper state.
    kernels._front_insert(keys, sr, g, 7, 2, 0, 0.1+1e-12, n_rec)
    assert not kernels._front_dominates(keys, sr, g, 7, 3, 0, 0.1+1e-12, n_rec, -1)
    assert kernels._front_dominates(keys, sr, g, 7, 3, 0, float(np.float32(0.1+1e-12))+1e-9, n_rec, -1)
    # Past FRONT_K entries a state is left out (exact either way).
    for steep in range(1, kernels.FRONT_K+2):
        kernels._front_insert(keys, sr, g, 99, steep, steep, 100.-steep, n_rec)
    assert (sr[kernels.find(keys, 99)] >= 0).sum() == kernels.FRONT_K


def test_dominance_front_grows_and_is_charged_to_the_store():
    """The front doubles like the hash table (rehashed, same entries) and its bytes count in _Store.nbytes."""
    from aco_router import kernels
    store = search_module._Store(capacity=1 << 10, front=1 << 4)
    for group in range(6):
        kernels._front_insert(store.fkeys, store.fsr, store.fg, group, 3, 1, float(group), 5)
    before = store.nbytes
    assert store.front_full(6, 4) and store.growth(6, 0, 4, 6) == 2*(store.fkeys.nbytes+store.fsr.nbytes+store.fg.nbytes)
    store.grow(6, 0, 4, 6)
    assert len(store.fkeys) == 32 and store.nbytes == before+16*(8+8*kernels.FRONT_K)
    assert all(kernels._front_dominates(store.fkeys, store.fsr, store.fg, group, 4, 0, float(group), 5, -1) for group in range(6))
    # A search whose front outgrows its first slots still finds the same cost.
    terrain, start, goal, c, w, _ = _table_cases()['steep_hillside']
    small = search_module.FRONT_SLOTS
    try:
        search_module.FRONT_SLOTS = 1 << 4
        found = search(terrain, start, goal, c, w, time_limit_s=120)
    finally:
        search_module.FRONT_SLOTS = small
    assert found.metrics['objective_cost'] == pytest.approx(search(terrain, start, goal, c, w, time_limit_s=120).metrics['objective_cost'], rel=1e-12)



def test_a_front_that_cannot_grow_is_frozen_not_a_memory_limit(monkeypatch):
    """When only the dominance front's doubling would not fit, the front stops recording (its entries keep pruning)
    and the search goes on to the same cost instead of raising the table load or stopping with memory_limit."""
    class FrontOnlyRefused:
        """A memory pool that grants every growth except the tiny ones of a 16-slot front alone."""
        share_mb = 1e9
        def report(self, token, own_mb): pass
        def release(self, token): pass
        def request(self, token, own_mb, extra_mb): return extra_mb >= .01
    stores = []
    class Remembered(search_module._Store):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            stores.append(self)
    monkeypatch.setattr(search_module, '_Store', Remembered)
    monkeypatch.setattr(search_module, 'FRONT_SLOTS', 1 << 4)
    terrain, start, goal, c, w, _ = _table_cases()['steep_hillside']
    frozen = search(terrain, start, goal, c, w, time_limit_s=120, memory_limit_mb=1e9, rss_limit_mb=1e9, memory_pool=FrontOnlyRefused())
    plain = search(terrain, start, goal, c, w, time_limit_s=120, dominance=False)
    assert frozen.status == 'valid' and frozen.metrics['objective_cost'] == pytest.approx(plain.metrics['objective_cost'], rel=1e-12)
    assert not stores[0].front_open and stores[0].load == search_module.TABLE_LOAD and frozen.pruned > 0


# --- E4a: reachability flood (search.reachable / kernels.reach_flood) ----------------------------

@pytest.mark.parametrize('seed', range(4))
def test_reachable_agrees_with_the_lattice_field(seed):
    """reachable(start, goal) is exactly whether the no-steep lattice field is finite at the start state: both follow
    the same edges (astar_chunk's ok), so a False verdict means no lattice route at all, steep rule or not."""
    rng = np.random.default_rng(seed)
    t, goal = relief(seed), (9, 9)
    t.blocked |= rng.random(t.blocked.shape) < .12
    t.blocked[goal] = False
    corridor = corridor_mask([[5, 5], [45, 45]], t.elevation.shape, t.dx, t.dy, 12)
    for corr in (None, corridor):
        for goal_heading in (None, 4):
            f = search_module.lattice_field(t, goal, STEEP, Weights(), corridor=corr, goal_heading=goal_heading)
            for start in ((1, 1), (1, 8), (6, 2), (3, 3), (8, 1)):
                if not t.valid_cell(*start):
                    continue
                for start_heading in (None, 2, 10):
                    r = search_module.reachable(t, start, goal, STEEP, Weights(), corridor=corr, start_heading=start_heading,
                                                goal_heading=goal_heading)
                    value = f.cell[start] if start_heading is None else f.state[start[0]-f.origin[0], start[1]-f.origin[1], start_heading] \
                        if corr is None or corr[start] else math.inf
                    assert r.reachable == bool(np.isfinite(value)) and r.status == ('reached' if r.reachable else 'unreachable')


def test_unreachable_corridor_is_what_the_search_exhausts():
    """Where the corridor cuts the way round an obstacle, the flood says unreachable and the corridor search ends
    corridor_exhausted; in a corridor that holds the way round, both find it."""
    obstacle = np.full((40, 40), 100.)
    obstacle[5:35, 15:22] = np.nan
    t, start, goal = Terrain(obstacle, 10, 10), (20, 5), (20, 35)
    c = limits(min_turn_radius_m=5)
    shape = t.elevation.shape
    straight_corridor = corridor_mask([[50, 200], [350, 200]], shape, t.dx, t.dy, 60)
    around = straight_corridor | corridor_mask([[50, 200], [50, 20], [350, 20], [350, 200]], shape, t.dx, t.dy, 30)
    for corr, expect in ((straight_corridor, False), (around, True)):
        r = search_module.reachable(t, start, goal, c, Weights(), corridor=corr, start_heading=0, goal_heading=0)
        found = search(t, start, goal, c, Weights(), corridor=corr, start_heading=0, goal_heading=0, time_limit_s=60)
        assert r.reachable is expect and (found.metrics is not None) is expect
        assert found.status == ('valid' if expect else 'corridor_exhausted')
    # The steep hillside fixture is reachable, and a time limit gives no verdict.
    terrain, s, g, cs, w, _ = _table_cases()['steep_hillside']
    assert search_module.reachable(terrain, s, g, cs, w).reachable is True
    assert search_module.reachable(terrain, s, g, cs, w, time_limit_s=0).reachable is None
    assert search_module.reachable(terrain, s, g, cs, w, time_up=lambda: True).status == 'time_limit'


# --- E4b: unreachable piece corridors fail fast (planner._search_piece, REFINE_REACH_CHECK) ----------

def _refined_pieces(result):
    return [p for a in result['search']['refinement'] for s in a['stretches'] for p in s.get('pieces', [])]


def test_the_reach_check_leaves_a_reachable_piece_search_unchanged(two_tier, monkeypatch):
    """A piece whose coarse line breaks a limit on the LiDAR (no incumbent) checks its corridor first; where a lattice
    route exists there, its searches, outcome and the reported route are the same as with the check off."""
    from aco_router import planner
    # Walls across the LiDAR patch, each with a 16 m gap 60 m beside the coarse line (y ≈ 5501010).
    wall = lambda x, y: plane(x, y)+np.where(((np.abs(x-450800) <= 3) | (np.abs(x-451300) <= 3)) & (np.abs(y-5501070) > 8), 4., 0.)
    settings = two_tier(lidar=wall, corridor_width_m=60, time_limit_s=60)
    on = find_routes(settings)
    monkeypatch.setattr(planner, 'REFINE_REACH_CHECK', False)
    off = find_routes(settings)
    checked = [p for p in _refined_pieces(on) if 'reach' in p]
    assert checked and all(p['reach'][0] == 'reached' and p['reach_s'] >= 0 for p in checked)
    assert not any('reach' in p for p in _refined_pieces(off))
    timing = ('reach', 'reach_s', 'runtime_s', 'field_s')
    strip = lambda pieces: [{k: v for k, v in p.items() if k not in timing} for p in pieces]
    assert all(p['status'] in ('refined', planner.KEPT_BREAKS) for p in _refined_pieces(on))
    assert strip(_refined_pieces(on)) == strip(_refined_pieces(off))
    assert on['routes'][0]['cost'] == off['routes'][0]['cost'] and on['routes'][0]['pieces'] == off['routes'][0]['pieces']


def test_an_unreachable_piece_corridor_is_exhausted_without_a_search(two_tier, monkeypatch):
    """Walls across the whole LiDAR patch leave no lattice route in a piece's corridors: the flood says so in each,
    the piece ends corridor_exhausted without a search, as its searches end with the check off."""
    import sys
    from aco_router import planner
    wall = lambda x, y: plane(x, y)+np.where((np.abs(x-450800) <= 3) | (np.abs(x-451300) <= 3), 4., 0.)
    settings = two_tier(lidar=wall, corridor_width_m=60, time_limit_s=60)
    real, searched = planner.search, []
    def spy(*args, **kwargs):
        frame = sys._getframe(1)
        if frame.f_code.co_name == '_search_piece':
            searched.append(round(float(frame.f_locals['along'][frame.f_locals['u']]), 6))
        return real(*args, **kwargs)
    monkeypatch.setattr(planner, 'search', spy)
    on = find_routes(settings)
    first = on['search']['refinement'][0]['stretches'][0]['pieces']
    unreachable = ['unreachable']*len(planner.REFINE_CORRIDOR_MULTIPLIERS)
    assert first and all(p['reach'] == unreachable and p['search_status'] == 'corridor_exhausted' and p['expanded'] == 0
                         and p['corridor_multiplier'] == max(planner.REFINE_CORRIDOR_MULTIPLIERS) for p in first)
    assert all(p['status'] == planner.KEPT_BREAKS and 'the finer data show no route' in p['reason'] for p in first)
    # No search ran for a piece the flood ruled out in every corridor.
    assert not {round(p['from_m'], 6) for p in _refined_pieces(on) if p.get('reach') == unreachable} & set(searched)
    assert on['search']['refinement'][0]['stretches'][0]['status'] == 'infeasible on finer data'
    monkeypatch.setattr(planner, 'REFINE_REACH_CHECK', False)
    off = find_routes(settings)
    first_off = off['search']['refinement'][0]['stretches'][0]['pieces']
    assert [(p['from_m'], p['search_status']) for p in first_off] == [(p['from_m'], p['search_status']) for p in first]
    assert all(p['expanded'] > 0 for p in first_off)


def test_reachable_edge_cases_heap_growth_and_memory(monkeypatch):
    """start == goal is reached (as search returns it); a heap grown from one entry gives the same verdicts; arrays
    that would pass a quarter of the memory limit give no verdict instead of being allocated."""
    t, goal = relief(3), (9, 9)
    assert search_module.reachable(t, goal, goal, STEEP, Weights()).reachable is True
    pairs = [((1, 1), None), ((1, 8), 2), ((6, 2), 10)]
    want = [search_module.reachable(t, s, goal, STEEP, Weights(), start_heading=h, goal_heading=4).reachable for s, h in pairs]
    monkeypatch.setattr(search_module, 'REACH_HEAP', 1)
    assert [search_module.reachable(t, s, goal, STEEP, Weights(), start_heading=h, goal_heading=4).reachable for s, h in pairs] == want
    tiny = search_module.reachable(t, (1, 1), goal, STEEP, Weights(), memory_limit_mb=1e-4)
    assert tiny.reachable is None and tiny.status == 'memory_limit'
    pool = MemoryPool(1e9, 1e-4)
    assert search_module.reachable(t, (1, 1), goal, STEEP, Weights(), memory_limit_mb=1e9, memory_pool=pool).status == 'memory_limit'


def test_a_reach_check_without_a_verdict_leaves_the_searches_as_before(two_tier, monkeypatch):
    """The check gets REFINE_REACH_SHARE of the piece's time left and the run's memory limit; when it gives no verdict
    (here forced: out of time) the piece searches exactly as with the check off."""
    import sys
    from aco_router import planner
    from aco_router.search import Reach
    wall = lambda x, y: plane(x, y)+np.where(((np.abs(x-450800) <= 3) | (np.abs(x-451300) <= 3)) & (np.abs(y-5501070) > 8), 4., 0.)
    settings = two_tier(lidar=wall, corridor_width_m=60, time_limit_s=60)
    asked = []
    def no_verdict(*args, **kwargs):
        remaining = sys._getframe(1).f_locals['remaining']
        asked.append((kwargs['time_limit_s'], remaining, kwargs['memory_limit_mb']))
        return Reach(None, 'time_limit')
    monkeypatch.setattr(planner, 'reachable', no_verdict)
    unsure = find_routes(settings)
    assert asked and all(limit == pytest.approx(planner.REFINE_REACH_SHARE*remaining) and memory > 0 for limit, remaining, memory in asked)
    checked = [p for p in _refined_pieces(unsure) if 'reach' in p]
    assert checked and all(set(p['reach']) == {'time_limit'} for p in checked)
    monkeypatch.setattr(planner, 'REFINE_REACH_CHECK', False)
    off = find_routes(settings)
    strip = lambda pieces: [{k: v for k, v in p.items() if k not in ('reach', 'reach_s', 'runtime_s', 'field_s')} for p in pieces]
    assert strip(_refined_pieces(unsure)) == strip(_refined_pieces(off)) and unsure['routes'][0]['cost'] == off['routes'][0]['cost']


def _reroute_check():
    import sys
    path = str(Path(__file__).resolve().parents[1]/'benchmarks')
    if path not in sys.path:
        sys.path.insert(0, path)
    import reroute_check
    return reroute_check


def test_reroute_check_judges_attempts_as_refine_with_retries_does(monkeypatch):
    """E5 review: a cascade attempt competes only with a validated, uncrossed refined route; a go needs a validated
    winner; a replay without a coarse attempt (the refined cascade route had nothing rejected) skips the band runs;
    today's line block takes the line strictly inside the piece's ends."""
    rc = _reroute_check()
    monkeypatch.setattr(rc, 'proj_lines', lambda *a: [])
    monkeypatch.setattr(rc, 'newly_rejected', lambda *a: [])
    route = lambda validated, cost, crossings=0: {'validated': validated, 'cost': cost, 'metrics': {'self_crossings': crossings}}
    rejected = [{'status': 'infeasible on finer data', 'pieces': [{'status': 'infeasible'}]}]
    unmeasured = [{'status': 'kept', 'unmeasured': True}]
    frame = {'geo': None, 'coarse': {'metadata': None}}
    attempts = [{'attempt': 'cascade', 'records': [], 'route': route(False, 1.)} | frame,
                {'attempt': '0', 'records': rejected, 'route': route(True, 2.)} | frame]
    assert rc.go_numbers(attempts, {}, {}, Settings(), Settings())['today_winner'] == '0'
    crossed = [{'attempt': 'cascade', 'records': [], 'route': route(True, 1., crossings=1)} | frame, attempts[1]]
    assert rc.go_numbers(crossed, {}, {}, Settings(), Settings())['today_winner'] == '0'
    band = lambda validated: {'attempt': 1, 'score': [0, 0, not validated, 3.], '_route': (route(validated, 3.), [], []), '_geo': None, '_meta': None}
    assert not rc.go_numbers(attempts, {'proven': [band(False)]}, {}, Settings(), Settings())['E6b_proven']['go']
    assert rc.go_numbers(attempts, {'proven': [band(True)]}, {}, Settings(), Settings())['E6b_proven']['go']
    assert rc.go_numbers([attempts[1] | {'records': unmeasured}], {}, {}, Settings(), Settings())['today_score'][0] == 1
    assert rc.band_attempts(None, [{'attempt': 'cascade'}], None, None, 'proven') == [{'skipped': 'no coarse attempt'}]
    geo = {'line': np.arange(8.).reshape(4, 2), 'line_along': np.array([0., 1., 2., 3.])}
    assert len(rc.sub_line(geo, 1., 2.)) == 2 and len(rc.sub_line(geo, 1., 2., strict=True)) == 0


# --- E8b: a rejected piece re-searched merged with its neighbours (planner.merge_rejected) ------------------------

def _merge_attempts(result):
    """Every stretch's merge_attempts in every refinement attempt, removed from the result."""
    return [m for a in result['search']['refinement'] for s in a['stretches'] for m in s.pop('merge_attempts', [])]


def _reject_piece_at(monkeypatch, at_m=600., also_merged=False):
    """planner._search_piece, but a piece (not a merged span, unless also_merged) whose ends straddle at_m m along the
    route is rejected without a search, as an exhausted corridor whose coarse line breaks a limit."""
    from aco_router import planner
    real = planner._search_piece
    def spy(u, v, points, headings, states, line, line_along, along, *rest):
        lo, hi = float(along[u]), float(along[v])
        if lo < at_m < hi and (also_merged or hi-lo < 1.5*planner.REFINE_PIECE_M):
            return {'from_m': lo, 'to_m': hi, 'status': 'corridor_exhausted', 'coarse_line_on_fine_data': 'max grade (forced)',
                    'reason': 'forced', 'expanded': 0, 'runtime_s': 0.}
        return real(u, v, points, headings, states, line, line_along, along, *rest)
    monkeypatch.setattr(planner, '_search_piece', spy)


@pytest.mark.parametrize('workers', [1, 4])
def test_a_rejected_piece_is_re_searched_merged_with_its_neighbours(two_tier, numba_threads, monkeypatch, workers):
    from aco_router import planner
    if workers > 1:
        _parallel_layer()
    monkeypatch.setattr(planner, 'REFINE_PIECE_M', 250)
    settings = two_tier(workers=workers, time_limit_s=60)
    _reject_piece_at(monkeypatch)
    monkeypatch.setattr(planner, 'REFINE_MERGE_NEIGHBOURS', 0)
    off = find_routes(settings)
    stretch = _stretch(off)
    statuses = [p['status'] for p in stretch['pieces']]
    i = statuses.index(planner.KEPT_BREAKS)
    assert 0 < i < len(statuses)-1 and statuses.count('refined') == len(statuses)-1 and 'merge_attempts' not in stretch
    monkeypatch.setattr(planner, 'REFINE_MERGE_NEIGHBOURS', 1)
    on = find_routes(settings)
    merged = _stretch(on)
    # The rejected piece and one neighbour on each side became one refined piece between their outer cut vertices.
    assert merged['status'] == 'refined' and len(merged['pieces']) == len(statuses)-2
    piece = merged['pieces'][i-1]
    assert piece['status'] == 'refined' and [p['status'] for p in piece['merged']] == ['refined', planner.KEPT_BREAKS, 'refined']
    assert (piece['from_m'], piece['to_m']) == (stretch['pieces'][i-1]['from_m'], stretch['pieces'][i+1]['to_m'])
    assert [(a['kept'], a['status']) for a in merged['merge_attempts']] == [(True, 'refined')] and merged['merge_attempts'][0]['budget_s'] > 0
    route = on['routes'][0]
    assert route['validated'] and route['fine_check']['passed'] and [p['grid'] for p in route['pieces']].count('fine') == len(statuses)-2
    assert len(on['search']['refinement']) == 1 and piece['cost'] == pytest.approx(route['cost'])
    assert sum(route['cost_terms'].values()) == pytest.approx(route['cost'])
    # Two neighbours (the default) on each side, as far as the stretch reaches.
    monkeypatch.setattr(planner, 'REFINE_MERGE_NEIGHBOURS', 2)
    wide = _stretch(find_routes(settings))
    lo, hi = max(i-2, 0), min(i+2, len(statuses)-1)
    assert wide['status'] == 'refined' and len(wide['pieces']) == len(statuses)-(hi-lo)
    assert [p['status'] for p in wide['pieces'][lo]['merged']] == statuses[lo:hi+1]


def test_a_merged_re_search_that_fails_leaves_the_pieces_as_they_were(two_tier, numba_threads, monkeypatch):
    from aco_router import planner
    monkeypatch.setattr(planner, 'REFINE_PIECE_M', 250)
    settings = two_tier(workers=1, time_limit_s=60)
    original = planner._search_piece
    _reject_piece_at(monkeypatch, also_merged=True)
    monkeypatch.setattr(planner, 'REFINE_MERGE_NEIGHBOURS', 0)
    off = find_routes(settings)
    monkeypatch.setattr(planner, 'REFINE_MERGE_NEIGHBOURS', 1)
    failed = find_routes(settings)
    attempts = _merge_attempts(failed)
    # One try per rejected piece in each refinement attempt (the forced rejection makes pass 1 re-solve around it).
    assert len(attempts) == len(failed['search']['refinement']) and len({a['from_m'] for a in attempts}) >= 1
    assert all((a['kept'], a['status']) == (False, 'corridor_exhausted') and len(a['replaces']) == 3 for a in attempts)
    assert _refinement_view(failed) == _refinement_view(off)
    # A merged piece whose composite fails describe_route is not kept either.
    monkeypatch.setattr(planner, '_search_piece', original)
    monkeypatch.setattr(planner, 'REFINE_MERGE_NEIGHBOURS', 2)
    _reject_piece_at(monkeypatch)
    real = planner.describe_route
    def describe_route(pieces, settings_, frame=None):
        route = real(pieces, settings_, frame)
        if not isinstance(pieces, planner.Piece) and any(p.grid == 'fine' and len(p.segments) and
                                                         np.linalg.norm(p.segments[-1].points[-1]-p.segments[0].points[0])*p.metadata['grid_scale_factor'] > 400
                                                         for p in pieces):
            route = route | {'validated': False, 'validation_errors': ['a long fine piece']}
        return route
    monkeypatch.setattr(planner, 'describe_route', describe_route)
    rejected = find_routes(settings)
    attempts = _merge_attempts(rejected)
    assert attempts and all((a['kept'], a['status'], a['reason']) == (False, 'validation_failed', 'a long fine piece') for a in attempts)
    monkeypatch.setattr(planner, 'REFINE_MERGE_NEIGHBOURS', 0)
    assert _refinement_view(rejected) == _refinement_view(find_routes(settings))
