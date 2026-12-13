"""End-to-end browser check of the local map: an isolated server and synthetic DEM.

Skipped when Playwright or its Chromium build is not installed. Set
PLAYWRIGHT_CHROMIUM_EXECUTABLE to use an already-installed Chromium/headless-shell binary.
No production data or external map services are used (basemap tiles are stubbed).
"""
import base64
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.request
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from pyproj import Transformer
from aco_router.settings import Settings

playwright_api = pytest.importorskip("playwright.sync_api")
BLANK = base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVQIHWP4z8DwHwAFgAI/ScLbtAAAAABJRU5ErkJggg==')


@pytest.fixture
def server(tmp_path):
    data = tmp_path/'dem'; data.mkdir()
    with rasterio.open(data/'flat.tif', 'w', driver='GTiff', width=80, height=80, count=1, dtype='float32', crs='EPSG:32611',
                       transform=from_origin(450000, 5500000, 10, 10)) as out:
        out.write(np.full((80, 80), 100, np.float32), 1)
    convert = Transformer.from_crs(32611, 4326, always_xy=True)
    start_lon, start_lat = convert.transform(450105, 5499605)
    end_lon, end_lat = convert.transform(450605, 5499605)
    settings = Settings.from_dict(dict(start_lon=start_lon, start_lat=start_lat, end_lon=end_lon, end_lat=end_lat, data_dir=str(data),
                                       work_dir=str(tmp_path/'work'), resolution_m=10, buffer_m=80, time_limit_s=10))
    config = tmp_path/'settings.json'; config.write_text(json.dumps(settings.to_dict()))
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0)); port = sock.getsockname()[1]
    base = f'http://127.0.0.1:{port}'
    process = subprocess.Popen([sys.executable, '-m', 'aco_router', 'serve', '--config', str(config), '--port', str(port)],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(200):
            try:
                urllib.request.urlopen(base+'/api/settings', timeout=.2).close(); break
            except OSError:
                time.sleep(.1)
        yield base
    finally:
        process.terminate(); process.wait(timeout=10)


@pytest.fixture
def page():
    with playwright_api.sync_playwright() as playwright:
        try:
            browser = playwright.chromium.launch(headless=True, executable_path=os.environ.get('PLAYWRIGHT_CHROMIUM_EXECUTABLE'))
        except Exception as exc:
            pytest.skip(f'Chromium for Playwright is not installed: {exc}'.splitlines()[0])
        page = browser.new_page(viewport={'width': 1440, 'height': 1000})
        for host in ('tile.openstreetmap.org', '*.tile.opentopomap.org', 'server.arcgisonline.com'):
            page.route(f'**/{host}/**', lambda route: route.fulfill(body=BLANK, content_type='image/png'))
        yield page
        browser.close()


def test_map_workflow(server, page, tmp_path):
    expect = playwright_api.expect
    errors = []
    page.on('pageerror', lambda error: errors.append(str(error)))
    page.goto(server)
    expect(page.locator('#start_lat')).not_to_have_value('')
    page.select_option('#profile', 'reasonably_fit')
    expect(page.locator('#constraints_max_grade_pct')).to_have_value('25')
    assert page.locator('#profile option').count() == 4
    assert page.locator('#download, #mode, #online_layers').count() == 0 and page.is_checked('#alternatives')
    page.click('#coverage'); expect(page.locator('#coverageText')).to_contain_text('1 intersecting')
    # The measured availability map: one overlay and a legend row per dataset plus the no-data row.
    expect(page.locator('.leaflet-image-layer')).to_have_count(1)
    expect(page.locator('#legend .row')).to_have_count(2)
    expect(page.locator('#legend')).to_contain_text('local DEM · 10 m')
    page.click('#terrain'); expect(page.locator('#terrainText')).to_contain_text('Overlay sampling', timeout=30000)
    expect(page.locator('.leaflet-image-layer')).to_have_count(3)
    expect(page.locator('#terrain')).to_have_text('Hide terrain overlays')
    page.click('#terrain'); expect(page.locator('.leaflet-image-layer')).to_have_count(1)
    expect(page.locator('#terrain')).to_have_text('Show terrain overlays')
    page.click('#terrain'); expect(page.locator('.leaflet-image-layer')).to_have_count(3)
    # What data is here: the next map click lists the datasets with values at that point.
    page.click('#inspect')
    point = page.evaluate("(() => { const p = map.latLngToContainerPoint(markers[0].getLatLng()); return [p.x, p.y] })()")
    box = page.locator('#map').bounding_box()
    page.mouse.click(box['x']+point[0]+30, box['y']+point[1])
    expect(page.locator('.leaflet-popup-content')).to_contain_text('local DEM (10 m): 100.0 m')
    page.locator('.leaflet-popup-close-button').click()
    # Draw a rectangle around both endpoints, edit a corner, then a polygon; clear returns to the buffer.
    corners = page.evaluate("""(() => { const p = markers.map(m => map.latLngToContainerPoint(m.getLatLng()));
        return [[Math.min(...p.map(q => q.x))-60, Math.min(...p.map(q => q.y))-80], [Math.max(...p.map(q => q.x))+60, Math.max(...p.map(q => q.y))+80]] })()""")
    endpoints = [page.input_value(f'#{k}') for k in ('start_lat', 'start_lon', 'end_lat', 'end_lon')]
    page.click('#drawRectangle')
    page.mouse.move(box['x']+corners[0][0], box['y']+corners[0][1]); page.mouse.down()
    page.mouse.move(box['x']+corners[1][0], box['y']+corners[1][1], steps=5); page.mouse.up()
    assert page.evaluate('area.type') == 'rectangle'
    # Finishing the drag must not also count as a click that moves an endpoint.
    assert [page.input_value(f'#{k}') for k in ('start_lat', 'start_lon', 'end_lat', 'end_lon')] == endpoints
    expect(page.locator('.area-vertex')).to_have_count(4)
    expect(page.locator('#areaText')).to_contain_text('km²')
    before = page.evaluate('JSON.stringify(settings().bounds)')
    handle = page.locator('.area-vertex').nth(2).bounding_box()
    page.mouse.move(handle['x']+6, handle['y']+6); page.mouse.down()
    page.mouse.move(handle['x']+26, handle['y']+26, steps=4); page.mouse.up()
    assert page.evaluate('JSON.stringify(settings().bounds)') != before and page.evaluate('settings().search_polygon') is None
    page.click('#drawPolygon')
    (x0, y0), (x1, y1) = corners
    for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):
        page.mouse.click(box['x']+x, box['y']+y)
    page.mouse.click(box['x']+x0, box['y']+y0)  # the first corner closes the polygon
    assert page.evaluate('area.type') == 'polygon' and len(page.evaluate('settings().search_polygon')) == 4
    assert [page.input_value(f'#{k}') for k in ('start_lat', 'start_lon', 'end_lat', 'end_lon')] == endpoints
    expect(page.locator('.area-vertex')).to_have_count(4)
    page.evaluate('flushLog()')  # a pagehide beacon can be lost under load; flush the client log first
    page.reload()
    assert page.evaluate('area && area.type') == 'polygon'  # the drawn area survives a reload
    page.click('#clearArea')
    assert page.evaluate('settings().bounds') is None and page.locator('.area-vertex').count() == 0
    page.click('#coverage'); expect(page.locator('#legend .row')).to_have_count(2)
    page.click('#terrain'); expect(page.locator('.leaflet-image-layer')).to_have_count(3)
    # The layer control's stylesheet may still be applying; wait for its icon rather than sampling once.
    page.wait_for_function("(() => { const t = document.querySelector('.leaflet-control-layers-toggle');"
                           " return t && getComputedStyle(t).backgroundImage.split('layers').length === 2 })()")
    assert page.request.get(server + '/images/layers.png').ok and page.request.get(server + '/images/layers-2x.png').ok
    page.hover('.leaflet-control-layers'); page.get_by_label('Aerial imagery (Esri)').check()
    expect(page.locator('img.leaflet-tile[src*="World_Imagery"]').first).to_be_attached()
    expect(page.locator('img.leaflet-tile[src*="openstreetmap"]')).to_have_count(0)
    page.click('#search')
    expect(page.locator('#status')).to_have_text('valid', timeout=30000)
    expect(page.locator('.route')).to_have_count(1)
    expect(page.locator('.route')).to_contain_text('Optimal within searched graph')
    expect(page.locator('.route table.costs tr')).to_have_count(8)  # seven cost terms and the total
    expect(page.locator('#summary .chip.ok')).to_have_count(1)
    expect(page.locator('#provenance')).to_contain_text('grid scale factor')
    expect(page.locator('#chart')).to_be_visible()
    # A route whose coarse stretch breaks a limit on finer data carries a visible badge and its status.
    expect(page.locator('.route .coarse-only')).to_have_count(0)
    page.evaluate("""render({...lastResult, routes: [{...lastResult.routes[0], status: 'valid_coarse_only',
        fine_check: {passed: false, violations: [{from_m: 10, to_m: 30, max_grade_pct: 40, limit: 25}]}}]})""")
    expect(page.locator('.route .coarse-only')).to_contain_text('Coarse only')
    expect(page.locator('.route .coarse-only .chip.warn')).to_have_count(1)
    expect(page.locator('.route .proof')).to_contain_text('(valid_coarse_only)')
    # The badge follows the failed fine check, not the status: a time-limited route keeps its own status.
    page.evaluate("""render({...lastResult, routes: [{...lastResult.routes[0], status: 'time_limit', optimal: false,
        fine_check: {passed: false, violations: [{from_m: 10, to_m: 30, max_grade_pct: 40, limit: 25}]}}]})""")
    expect(page.locator('.route .coarse-only .chip.warn')).to_have_count(1)
    expect(page.locator('.route .proof')).to_contain_text('(time_limit)')
    page.evaluate('render(lastResult)')
    expect(page.locator('.route .coarse-only')).to_have_count(0)
    # The phase log keeps the search's stages; the live layers are cleared once the result arrives.
    assert page.locator('#phaseLog li').count() >= 2
    assert page.evaluate('liveStages.getLayers().length') == 0
    page.evaluate("""updateLive({live: {visits: {url: 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVQIHWP4z8DwHwAFgAI/ScLbtAAAAABJRU5ErkJggg==',
        bounds: [-117.1, 49.6, -117.0, 49.7]}, frontier: [[-117.05, 49.65], [-117.04, 49.66]]}, stages: [{label: 'candidate · cost 1', coordinates: [[-117.05, 49.65], [-117.03, 49.67]]}], stage_count: 1})""")
    assert page.evaluate('liveStages.getLayers().length') == 1 and page.evaluate('liveLayer.getLayers().length') == 3
    page.evaluate('clearLive()')
    assert page.evaluate('liveLayer.getLayers().length') == 1 and page.evaluate('liveStages.getLayers().length') == 0
    with page.expect_download() as download:
        page.get_by_role('link', name='GPX', exact=True).click()
    assert b'trkpt' in Path(download.value.path()).read_bytes()
    assert page.evaluate('document.documentElement.scrollWidth') == 1440
    page.set_viewport_size({'width': 390, 'height': 844})
    assert page.evaluate('document.documentElement.scrollWidth') == 390
    page.set_viewport_size({'width': 1440, 'height': 1000})
    page.click('#preview')
    expect(page.locator('#status')).to_have_text('Preview · valid', timeout=30000)
    expect(page.locator('#warnings')).to_contain_text('Preview: coarse resolution (40 m)')
    expect(page.get_by_role('link', name='Preview GPX', exact=True)).to_have_attribute('href', __import__('re').compile('label=preview'))
    # Calibrate: variants appear, and adopting one fills the weight inputs.
    page.click('summary:has-text("Calibration")')
    page.fill('#calibration_runs', '2'); page.fill('#calibration_time_s', '5')
    weight_ids = ['#weights_' + k for k in ('grade', 'ascent', 'descent', 'side_slope', 'curvature', 'stream_crossing')]
    resource_ids = ['#corridor_width_m', '#max_overlap_pct', '#alternative_separation_m']
    before = [page.input_value(i) for i in weight_ids+resource_ids]
    page.click('#calibrateWeights')
    expect(page.locator('#status')).to_have_text('valid', timeout=60000)
    expect(page.locator('#calibration .variant')).to_have_count(2)
    page.locator('#calibration .variant').nth(1).click()
    # Every variant is on the map: the selected one in routesLayer, the others in calibrationLayer.
    assert page.evaluate('calibrationLayer.getLayers().length') == 1
    page.locator('#calibration .variant').nth(0).locator('.on-map input').uncheck()
    assert page.evaluate('calibrationLayer.getLayers().length') == 0
    page.click('text=Hide all')
    assert page.evaluate('routesLayer.getLayers().length') == 0
    page.click('text=Show all on map')
    assert page.evaluate('calibrationLayer.getLayers().length') == 1
    page.locator('#calibration .variant').nth(1).locator('.use-variant').click()
    expect(page.locator('#status')).to_contain_text('Variant 2 settings applied')
    weights = [page.input_value(i) for i in weight_ids]
    assert weights != before[:6] and [page.input_value(i) for i in resource_ids] == before[6:]
    assert page.locator('#calibrateCorridors').count() == 0  # retired with corridor mode in 4.0
    # Endpoints survive a reload instead of resetting to the configured defaults.
    page.fill('#start_lat', '49.5'); page.dispatch_event('#start_lat', 'change')
    page.evaluate('flushLog()')  # a pagehide beacon can be lost under load; flush the client log first
    page.reload()
    expect(page.locator('#start_lat')).to_have_value('49.5')
    page.fill('#start_lat', str(json.loads(page.evaluate("JSON.stringify(defaults)"))['start_lat'])); page.dispatch_event('#start_lat', 'change')
    # Cancellation reaches the worker, rather than just changing a label.
    page.click('#search'); page.click('#cancel')
    expect(page.locator('#status')).to_have_text('cancelled', timeout=30000)
    assert not errors, errors
    page.evaluate('flushLog()')
    log = tmp_path/'work'/'logs'/'diagnostics.jsonl'
    expected = {'page_load', 'click', 'change', 'baselayerchange', 'overlayremove', 'calibration_applied'}
    # Earlier automatic flushes may still be in flight under load, so wait for all of them.
    for _ in range(100):
        events = [json.loads(line) for line in log.read_text().splitlines()]
        client = [e['event'] for e in events if e['source'] == 'client']
        if expected <= set(client) and any(e['source'] == 'client' and e['event'] == 'job_state' and e.get('outcome') == 'cancelled' for e in events): break
        time.sleep(.1)
    else:
        raise AssertionError((sorted(expected - set(client)), events[-5:]))


def test_road_options(server, page):
    page.goto(server)
    playwright_api.expect(page.locator('#start_lat')).not_to_have_value('')
    page.click('#roadOptions summary >> nth=0')
    for key in ('use_roads','prefer_road_walking','walk_skid_tracks','walk_mapped_trails'):
        assert not page.is_checked('#'+key)
    page.check('#prefer_road_walking')
    page.check('#walk_skid_tracks')
    page.fill('#road_blocked_ids','193, 284')
    values = page.evaluate('settings()')
    assert values['walk_skid_tracks'] and not values['walk_mapped_trails'] and not values['use_roads']
    assert values['walk_skid_factor']==.95 and values['walk_trail_factor']==.5
    assert values['walk_paved_factor']==.5 and values['walk_road_elevation_factor']==0
    assert values['road_blocked_ids']==['193','284']
    page.evaluate('applySettings(settings())')
    assert page.is_checked('#walk_skid_tracks')
