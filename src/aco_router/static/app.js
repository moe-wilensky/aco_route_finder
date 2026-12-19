/* Buildless local client; numerical settings and routing live in Python. */
const $ = id => document.getElementById(id);
/* Diagnostics: user actions and errors go to the local server log (.trail-planner/logs/diagnostics.jsonl). */
const logSession = Math.random().toString(36).slice(2, 10);
let logQueue = [];

function logEvent(event, data = {}) {
  logQueue.push({
    event,
    session: logSession,
    client_time: new Date().toISOString(),
    ...data
  });
  if (logQueue.length >= 50) flushLog()
}

function flushLog() {
  if (!logQueue.length) return;
  const body = JSON.stringify({
    events: logQueue
  });
  logQueue = [];
  try {
    if (!navigator.sendBeacon('/api/log', new Blob([body], {
        type: 'application/json'
      }))) throw Error('beacon refused')
  } catch {
    fetch('/api/log', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json'
      },
      body,
      keepalive: true
    }).catch(() => {})
  }
}
setInterval(flushLog, 2000);
addEventListener('pagehide', flushLog);
addEventListener('error', e => logEvent('js_error', {
  message: e.message,
  source: e.filename,
  line: e.lineno,
  column: e.colno,
  stack: e.error?.stack
}));
addEventListener('unhandledrejection', e => logEvent('js_error', {
  message: String(e.reason?.message || e.reason),
  stack: e.reason?.stack
}));
document.addEventListener('click', e => {
  const target = e.target.closest('button, a, .route, .chip');
  if (target) logEvent('click', {
    target: target.id || target.className || target.tagName,
    text: target.textContent.trim().slice(0, 80)
  })
}, true);
document.addEventListener('change', e => {
  const target = e.target;
  logEvent('change', {
    target: target.id || target.name || target.type,
    value: target.type === 'file' ? [...target.files].map(f => f.name) : target.type === 'checkbox' || target.type ===
      'radio' ? target.checked : target.value
  })
}, true);
logEvent('page_load', {
  user_agent: navigator.userAgent,
  viewport: [innerWidth, innerHeight]
});
let defaults, profiles, activeJob, resultJob, pollTimer, selected = 'start', // resultJob: the job lastResult came from
  markers = [],
  lastResult, lastJobState, coverageLayer, isPreview = false, selectedSections = [],
  selectedVariant = 0,
  hiddenVariants = new Set(); // calibration variants toggled off the map
const colors = ['#196c52', '#bd6a2e', '#576ab1', '#a8457a', '#2f8a9e', '#8a7a1f', '#6b4fa3', '#b3483f', '#4d7a2e'];
const profileName = p => p.replaceAll('_', ' ');
const routeName = r => 'Trail alignment' + (r.escalated_from ? ' · ' + profileName(r.profile) +
  ' (escalated from ' + profileName(r.escalated_from) + ')' : '');
// Route cost components, in equivalent metres; keys follow route.cost_terms.
const termNames = {
  driving: 'Driving', transfer: 'Transfer', distance: 'Length',
  grade: 'Grade',
  ascent: 'Ascent',
  descent: 'Descent',
  side_slope: 'Side slope',
  curvature: 'Curvature',
  stream_crossing: 'Stream crossings'
};
const calibrationButtons = {
  calibrate_weights: 'calibrateWeights'
};
const resourceKeys = ['corridor_width_m', 'max_cost_increase_pct', 'max_overlap_pct', 'alternative_separation_m'];
// "auto" or a number: resolution and buffer can follow the finest available data.
const autoNumber = value => !String(value).trim() || String(value).trim().toLowerCase() === 'auto' ? 'auto' : Number(value);
const map = L.map('map').setView([49.75, -117.63], 12);
const esri = 'https://server.arcgisonline.com/ArcGIS/rest/services/';
const basemaps = {
  'Street (OpenStreetMap)': L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
    maxZoom: 19,
    attribution: '© OpenStreetMap contributors'
  }),
  'Topographic (OpenTopoMap)': L.tileLayer('https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png', {
    maxZoom: 17,
    attribution: '© OpenStreetMap contributors, SRTM · style © OpenTopoMap (CC-BY-SA)'
  }),
  'Topographic (Esri)': L.tileLayer(esri + 'World_Topo_Map/MapServer/tile/{z}/{y}/{x}', {
    maxZoom: 19,
    attribution: 'Tiles © Esri and contributors'
  }),
  'Aerial imagery (Esri)': L.tileLayer(esri + 'World_Imagery/MapServer/tile/{z}/{y}/{x}', {
    maxZoom: 19,
    attribution: 'Imagery © Esri, Maxar, Earthstar Geographics and the GIS user community'
  })
};
let basemapName = 'Street (OpenStreetMap)';
try {
  if (localStorage.getItem('basemap') in basemaps) basemapName = localStorage.getItem('basemap')
} catch {}
basemaps[basemapName].addTo(map);
for (const [name, layer] of Object.entries(basemaps)) layer.once('tileerror', event => {
  logEvent('tile_error', {
    basemap: name,
    url: event.tile?.src
  });
  $('terrainText').textContent = 'Basemap tiles could not load (they need internet). Terrain overlays work offline.'
});
map.on('baselayerchange overlayadd overlayremove', event => logEvent(event.type, {
  layer: event.name
}));
map.on('baselayerchange', event => {
  try {
    localStorage.setItem('basemap', event.name)
  } catch {}
});
const terrainLayers = {
  hillshade: L.layerGroup(),
  slope: L.layerGroup()
};
let terrainKey;
const terrainShown = () => Object.values(terrainLayers).some(layer => map.hasLayer(layer));
const syncTerrainButton = () => {
  $('terrain').textContent = terrainShown() ? 'Hide terrain overlays' : 'Show terrain overlays'
};
map.on('overlayadd overlayremove', syncTerrainButton);
const roadOverlays = Object.fromEntries(['Driving roads','Walking roads','Mapped trails','Skid tracks','Blocked segments','Candidate stops'].map(k=>[k,L.layerGroup()]));
const availabilityLayer = L.layerGroup();
L.control.layers(basemaps, {
  'Hillshade (local DEM)': terrainLayers.hillshade,
  'Slope above limits': terrainLayers.slope,
  'Data availability (measured)': availabilityLayer,
  ...roadOverlays
}, {
  collapsed: true
}).addTo(map);
const routesLayer = L.layerGroup().addTo(map),
  contextLayer = L.layerGroup().addTo(map),
  calibrationLayer = L.layerGroup().addTo(map), // the other visible calibration variants
  areaLayer = L.layerGroup().addTo(map), // the drawn search area and its vertex handles
  liveLayer = L.layerGroup().addTo(map), // live view: explored area, leading partial route, stage routes
  liveStages = L.layerGroup().addTo(liveLayer);
let liveHeat = null,
  liveFrontier = null,
  stageCount = 0,
  inspecting = false;
async function api(path, body) {
  const response = await fetch(path, body === undefined ? {} : {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json'
    },
    body: JSON.stringify(body)
  });
  if (!response.ok) {
    let error;
    try {
      error = await response.json()
    } catch {
      error = {
        detail: response.statusText
      }
    }
    const message = typeof error.detail === 'string' ? error.detail : JSON.stringify(error.detail);
    logEvent('api_error', {
      path,
      status: response.status,
      message
    });
    throw Error(message)
  }
  return response.json()
}

function error(e) {
  logEvent('ui_error', {
    message: e.message,
    stack: e.stack
  });
  $('status').textContent = 'Unable to complete';
  $('progress').textContent = e.message
}

function labelFor(key) {
  return key.replaceAll('_', ' ').replace(' pct', ' (%)').replace(' m', ' (m)')
}

function buildFields(group, values) {
  $(group).replaceChildren();
  for (const [key, value] of Object.entries(values)) {
    const label = document.createElement('label');
    label.textContent = labelFor(key);
    const input = document.createElement('input');
    input.type = 'number';
    input.min = '0';
    input.step = 'any';
    input.id = group + '_' + key;
    input.value = value;
    label.append(input);
    $(group).append(label)
  }
}

function applySettings(settings) {
  defaults = structuredClone(settings);
  $('roadNumbers').replaceChildren();
  for (const [key,value] of Object.entries(settings)) {
    if (!/^(road_|walk_|allow_.*roads|use_roads|prefer_road_walking)/.test(key)) continue;
    if (typeof value === 'number') {
      const label = text('label',key.replaceAll('_',' '));
      const input = document.createElement('input');
      input.type = 'number';
      input.step = 'any';
      input.id = key;
      label.append(input);
      $('roadNumbers').append(label);
    }
    const input = $(key);
    if (!input) continue;
    if (typeof value === 'boolean') input.checked = value;
    else input.value = Array.isArray(value) ? value.join(', ') : value;
  }
  for (const key of ['start_lat', 'start_lon', 'end_lat', 'end_lon', 'profile', 'resolution_m', 'buffer_m',
      ...resourceKeys, 'calibration_runs', 'calibration_time_s', 'calibration_resolution_m'
    ]) $(key).value = settings[key];
  $('alternatives').checked = settings.alternatives !== false;
  $('minutes').value = settings.time_limit_s / 60;
  $('memory_limit_mb').value = settings.memory_limit_mb ?? '';
  $('liveView').checked = settings.live_view !== false;
  area = settings.search_polygon ? {
    type: 'polygon',
    points: settings.search_polygon.map(([lon, lat]) => [lat, lon])
  } : settings.bounds ? {
    type: 'rectangle',
    points: [[settings.bounds[1], settings.bounds[0]], [settings.bounds[3], settings.bounds[2]]]
  } : null;
  drawArea();
  buildFields('constraints', settings.constraints);
  buildFields('weights', settings.weights);
  updateMarkers()
}

function settings() {
  const value = structuredClone(defaults);
  for (const key of ['start_lat', 'start_lon', 'end_lat', 'end_lon', ...resourceKeys, 'calibration_runs',
      'calibration_time_s', 'calibration_resolution_m'
    ]) value[key] = Number($(key).value);
  for (const key of ['resolution_m', 'buffer_m']) value[key] = autoNumber($(key).value);
  value.profile = $('profile').value;
  for (const el of $('roadOptions').querySelectorAll('input')) {
    if (el.id === 'road_stop') {
      value.road_stop = el.value.trim() ? el.value.split(',').map(Number) : null;
      continue;
    }
    value[el.id] = el.type === 'checkbox' ? el.checked : el.type === 'number' ? Number(el.value) :
      el.id.endsWith('_ids') ? el.value.split(',').map(x=>x.trim()).filter(Boolean) : el.value.trim();
  }
  value.alternatives = $('alternatives').checked;
  value.time_limit_s = Number($('minutes').value) * 60;
  value.memory_limit_mb = $('memory_limit_mb').value ? Number($('memory_limit_mb').value) : null;
  for (const group of ['constraints', 'weights'])
    for (const key of Object.keys(value[group])) value[group][key] = Number($(group + '_' + key).value);
  value.live_view = $('liveView').checked;
  Object.assign(value, areaSettings());
  return value
}

const endpointKeys = ['start_lat', 'start_lon', 'end_lat', 'end_lon'];

function saveEndpoints() {
  // Endpoints survive page reloads and server restarts; config.ini only supplies the first ones.
  try {
    localStorage.setItem('trail-endpoints', JSON.stringify(Object.fromEntries(endpointKeys.map(k => [k, Number($(k).value)]))))
  } catch {}
}

function savedEndpoints() {
  try {
    const saved = JSON.parse(localStorage.getItem('trail-endpoints') || 'null');
    return saved && endpointKeys.every(k => Number.isFinite(saved[k])) ? saved : null
  } catch {
    return null
  }
}

function updateMarkers() {
  saveEndpoints();
  markers.forEach(m => map.removeLayer(m));
  markers = ['start', 'end'].map((key, i) => L.circleMarker([Number($(key + '_lat').value), Number($(key +
    '_lon').value)], {
    radius: 8,
    color: i ? '#ad4b32' : '#195f48',
    fillOpacity: 1,
    fillColor: 'white',
    weight: 3
  }).addTo(map).bindTooltip(i ? 'Destination' : 'Start'));
}
map.on('click', event => {
  if (!defaults) return;
  if (drawing) return drawClick(event);
  if (inspecting) return inspectPoint(event.latlng);
  logEvent('map_click', {
    sets: selected,
    lat: event.latlng.lat,
    lon: event.latlng.lng,
    zoom: map.getZoom()
  });
  $(selected + '_lat').value = event.latlng.lat.toFixed(6);
  $(selected + '_lon').value = event.latlng.lng.toFixed(6);
  selected = selected === 'start' ? 'end' : 'start';
  updateMarkers();
  areaChanged();
  $('status').textContent = 'Next map click sets ' + selected
});
$('pickStart').onclick = () => {
  selected = 'start';
  $('status').textContent = 'Click the map to set the start'
};
$('pickEnd').onclick = () => {
  selected = 'end';
  $('status').textContent = 'Click the map to set the destination'
};
for (const key of endpointKeys) $(key).onchange = () => (updateMarkers(), areaChanged());
$('buffer_m').addEventListener('change', () => areaChanged());
$('resolution_m').addEventListener('change', () => areaChanged());
$('liveView').onchange = () => $('liveView').checked ? liveLayer.addTo(map) : map.removeLayer(liveLayer);
$('profile').onchange = () => buildFields('constraints', profiles[$('profile').value]);
async function coverage() {
  const info = await api('/api/coverage', settings());
  if (coverageLayer) map.removeLayer(coverageLayer);
  coverageLayer = L.layerGroup().addTo(map);
  const [w, s, e, n] = info.bounds;
  L.rectangle([
    [s, w],
    [n, e]
  ], {
    color: '#195f48',
    fill: false,
    dashArray: '6 5',
    interactive: false
  }).addTo(coverageLayer);
  const a = info.availability;
  availabilityLayer.clearLayers();
  if (a) {
    const [aw, as, ae, an] = a.overlay.bounds;
    L.imageOverlay(a.overlay.url, [
      [as, aw],
      [an, ae]
    ], {
      opacity: 1
    }).addTo(availabilityLayer);
    availabilityLayer.addTo(map);
    renderLegend(a)
  }
  const resolutions = info.local_sources.flatMap(source => source.pixel_size_m || []);
  const resolutionText = resolutions.length ? ' Native pixel dimensions: ' +
    Math.min(...resolutions).toFixed(1) + '–' + Math.max(...resolutions).toFixed(1) + ' m.' : '';
  const skipped = (info.skipped_sources || []).map(s => s.path.split('/').pop() + ' (' + s.reason + ')');
  const missing = Object.entries(info.layers || {}).filter(([,status]) => status !== 'available').map(([name]) => name);
  const autoText = info.auto?.dataset ? (info.auto.dataset === 'manual' ? '' : ' Auto (local data so far): ' + info.auto.dataset +
    ', ' + info.auto.resolution_m + ' m, buffer ' + info.auto.buffer_m + ' m' + (info.auto.refine?.length ? '; finer data along the route is re-searched at ' +
      info.auto.refine.map(r => r.native_m + ' m').join(', ') : '') + '; a search may download finer data.') : '';
  $('coverageText').textContent = info.local_sources.length + ' intersecting local elevation tiles.' +
    resolutionText + autoText + (missing.length ? ' Not cached (downloaded at search): ' + missing.join(', ') + '.' :
      ' Geographic layers cached.') +
    (skipped.length ? ' Skipped: ' + skipped.join('; ') + '.' : '');
  return info
}

function renderLegend(a) {
  const rows = a.tiers.slice().sort((x, y) => (y.lidar - x.lidar) || (x.native_m - y.native_m)).map(t =>
    [t.colour, '', t.label + ' · ' + fmt(t.native_m, t.native_m < 10 ? 1 : 0) + ' m', fmt(t.km2, 2) + ' km² · ' + fmt(t.percent, 0) + '%']);
  rows.push(['#be2828', '', 'No data (impassable unless the national 30 m DEM is downloaded at search time)', fmt(a.gaps_km2, 2) + ' km² · ' +
    fmt(a.gaps_percent, 0) + '%']);
  if (a.unverified_tiles) rows.push(['', 'hatched', 'LiDAR listed, not verified (' + a.unverified_tiles + ' tile(s) not downloaded)', fmt(a.unverified_km2, 2) + ' km²']);
  $('legend').replaceChildren(...rows.map(([colour, cls, label, figure]) => {
    const row = text('div', '', 'row');
    const swatch = text('span', '', 'swatch ' + cls);
    if (colour) swatch.style.background = colour;
    row.append(swatch, text('span', label), text('span', figure, 'figure'));
    return row
  }), text('p', a.note + ' Measured at ' + fmt(a.cell_m, 0) + ' m cells.', 'hint'))
}

let availabilityTimer;

function areaChanged() {
  // Debounced: refresh the area estimate, and the availability map when it is shown.
  clearTimeout(availabilityTimer);
  availabilityTimer = setTimeout(() => {
    estimateArea();
    if (map.hasLayer(availabilityLayer)) coverage().catch(e => logEvent('coverage_error', {message: e.message}))
  }, 500)
}

async function inspectPoint(latlng) {
  inspecting = false;
  $('status').textContent = 'Checking datasets at this point…';
  try {
    const info = await api('/api/coverage/point', {settings: settings(), lon: latlng.lng, lat: latlng.lat});
    const list = info.datasets.length ? info.datasets.map(d => d.label + ' (' + fmt(d.native_m, d.native_m < 10 ? 1 : 0) + ' m): ' +
      (d.status === 'value' ? fmt(d.elevation_m, 1) + ' m' : d.status)).join('<br>') : 'No elevation dataset covers this point.';
    L.popup().setLatLng(latlng).setContent('<strong>Datasets here, finest first</strong><br>' + list).openOn(map);
    $('status').textContent = 'Dataset check done'
  } catch (e) {
    error(e)
  }
}
$('inspect').onclick = () => {
  inspecting = true;
  $('status').textContent = 'Click the map to list the datasets with values there'
};
$('verifyCoverage').onclick = () => launch('verify_coverage');

// --- Drawn search area -------------------------------------------------------------
let area = null,
  drawing = null,
  areaFits = true;

function areaSettings() {
  if (!area) return {bounds: null, search_polygon: null};
  const lats = area.points.map(p => p[0]),
    lons = area.points.map(p => p[1]);
  const bounds = [Math.min(...lons), Math.min(...lats), Math.max(...lons), Math.max(...lats)];
  return area.type === 'polygon' ? {bounds, search_polygon: area.points.map(([lat, lon]) => [lon, lat])} : {bounds, search_polygon: null}
}

function saveArea() {
  try {
    localStorage.setItem('trail-search-area', JSON.stringify(area))
  } catch {}
}

function savedArea() {
  try {
    const raw = localStorage.getItem('trail-search-area');
    if (raw === null) return undefined;
    const saved = JSON.parse(raw);
    return saved && ['rectangle', 'polygon'].includes(saved.type) && Array.isArray(saved.points) &&
      saved.points.length >= (saved.type === 'rectangle' ? 2 : 3) ? saved : null
  } catch {
    return undefined
  }
}

function corners() {
  const [[a, b], [c, d]] = area.points;
  const s = Math.min(a, c), n = Math.max(a, c), w = Math.min(b, d), e = Math.max(b, d);
  return [[s, w], [s, e], [n, e], [n, w]]
}

function drawArea() {
  areaLayer.clearLayers();
  $('clearArea').disabled = !area;
  if (!area) {
    $('areaText').textContent = 'No area drawn: the search buffer applies.';
    return
  }
  const style = {color: '#195f48', weight: 2, fillOpacity: .04, dashArray: '4 4', interactive: false};
  const shape = (area.type === 'rectangle' ? L.polygon(corners(), style) : L.polygon(area.points, style)).addTo(areaLayer);
  const handles = area.type === 'rectangle' ? corners() : area.points;
  handles.forEach((point, i) => {
    const marker = L.marker(point, {
      draggable: true,
      icon: L.divIcon({className: 'area-vertex', iconSize: [12, 12]}),
      title: 'Drag to move this corner'
    }).addTo(areaLayer);
    marker.on('drag', event => {
      const p = [event.latlng.lat, event.latlng.lng];
      if (area.type === 'rectangle') {
        const opposite = corners()[(i + 2) % 4];
        area.points = [p, opposite];
        shape.setLatLngs(corners())
      } else {
        area.points[i] = p;
        shape.setLatLngs(area.points)
      }
    });
    marker.on('dragend', () => {
      logEvent('area_edited', {type: area.type, vertex: i});
      saveArea();
      drawArea();
      areaChanged()
    })
  })
}

function startDrawing(type) {
  if (drawing) stopDrawing();
  areaLayer.clearLayers(); // the previous area's handles would catch the clicks
  drawing = {type, points: [], shape: null};
  document.body.classList.add('drawing');
  map.doubleClickZoom.disable();
  if (type === 'rectangle') map.dragging.disable();
  $('status').textContent = type === 'rectangle' ? 'Drag on the map to draw the search area (Esc cancels)' :
    'Click the corners of the search area; double-click or click the first corner to finish (Esc cancels)'
}

function stopDrawing() {
  if (drawing?.shape) areaLayer.removeLayer(drawing.shape);
  drawing = null;
  drawArea(); // restores the previous area when drawing was cancelled
  document.body.classList.remove('drawing');
  map.dragging.enable();
  setTimeout(() => map.doubleClickZoom.enable(), 300)
}

function finishDrawing(type, points) {
  stopDrawing();
  area = {type, points};
  logEvent('area_drawn', {type, vertices: points.length});
  saveArea();
  drawArea();
  areaChanged();
  $('status').textContent = 'Search area set; routes stay inside it'
}

function drawClick(event) {
  if (drawing.type !== 'polygon') return;
  const p = event.latlng,
    pixel = map.latLngToContainerPoint(p);
  const points = drawing.points;
  if (points.length >= 3 && pixel.distanceTo(map.latLngToContainerPoint(points[0])) < 10) return finishDrawing('polygon', points.map(q => [q.lat, q.lng]));
  if (points.length && pixel.distanceTo(map.latLngToContainerPoint(points.at(-1))) < 5) return;
  points.push(p);
  if (!drawing.shape) drawing.shape = L.polyline(points, {color: '#195f48', weight: 2, dashArray: '4 4'}).addTo(areaLayer);
  drawing.shape.setLatLngs(points)
}
map.on('mousedown', event => {
  if (drawing?.type !== 'rectangle') return;
  drawing.points = [event.latlng];
  drawing.shape = L.rectangle(L.latLngBounds(event.latlng, event.latlng), {color: '#195f48', weight: 2, fillOpacity: .05}).addTo(areaLayer)
});
map.on('mousemove', event => {
  if (!drawing?.points.length) return;
  if (drawing.type === 'rectangle') drawing.shape.setBounds(L.latLngBounds(drawing.points[0], event.latlng));
  else drawing.shape?.setLatLngs([...drawing.points, event.latlng])
});
map.on('mouseup', event => {
  if (drawing?.type !== 'rectangle' || !drawing.points.length) return;
  const a = drawing.points[0],
    b = event.latlng;
  if (map.latLngToContainerPoint(a).distanceTo(map.latLngToContainerPoint(b)) < 8) return stopDrawing();
  finishDrawing('rectangle', [[a.lat, a.lng], [b.lat, b.lng]])
});
map.on('dblclick', () => {
  if (drawing?.type === 'polygon' && drawing.points.length >= 3) finishDrawing('polygon', drawing.points.map(q => [q.lat, q.lng]))
});
addEventListener('keydown', event => {
  if (event.key === 'Escape' && drawing) {
    stopDrawing();
    $('status').textContent = 'Drawing cancelled'
  }
});
$('drawRectangle').onclick = () => startDrawing('rectangle');
$('drawPolygon').onclick = () => startDrawing('polygon');
$('clearArea').onclick = () => {
  area = null;
  saveArea();
  drawArea();
  areaChanged();
  $('status').textContent = 'Search area cleared; the search buffer applies'
};

async function estimateArea() {
  if (!defaults) return;
  try {
    const e = await api('/api/area', settings());
    areaFits = e.fits;
    $('areaText').textContent = (area ? 'Drawn area ' : 'Search box ') + fmt(e.area_km2, 2) + ' km² · grid ' + e.width.toLocaleString() + ' × ' +
      e.height.toLocaleString() + ' cells at ' + e.resolution_m + ' m · about ' + fmt(e.memory_mb, 0) + ' of ' + fmt(e.budget_mb, 0) + ' MB' +
      (e.fits ? '' : ' — too large for the memory budget: coarsen the resolution or shrink the area.') +
      (e.auto?.refine?.length ? ' Finer data inside are re-searched at ' + e.auto.refine.map(r => r.native_m + ' m').join(', ') + '.' : '')
  } catch (err) {
    areaFits = true;
    $('areaText').textContent = err.message
  }
}

$('coverage').onclick = () => coverage().catch(error);
$('terrain').onclick = async () => {
  if (terrainShown()) {
    for (const layer of Object.values(terrainLayers)) map.removeLayer(layer);
    return syncTerrainButton()
  }
  const body = settings(),
    key = JSON.stringify(body);
  if (key === terrainKey) {
    for (const layer of Object.values(terrainLayers)) layer.addTo(map);
    return syncTerrainButton()
  }
  try {
    $('terrainText').textContent = 'Preparing terrain overlays from local elevation…';
    const info = await api('/api/terrain', body);
    for (const name of ['hillshade', 'slope']) {
      const [w, s, e, n] = info[name].bounds;
      terrainLayers[name].clearLayers();
      L.imageOverlay(info[name].url, [
        [s, w],
        [n, e]
      ], {
        opacity: 1
      }).addTo(terrainLayers[name]);
      terrainLayers[name].addTo(map)
    }
    terrainKey = key;
    syncTerrainButton();
    $('terrainText').textContent = 'Overlay sampling ' + info.resolution_m.toFixed(0) + ' m. Orange: slope above the ' +
      info.max_grade_pct + '% maximum grade; red: above the ' + info.max_side_slope_pct + '% side-slope limit. ' + info.note
  } catch (e) {
    logEvent('terrain_error', {
      message: e.message
    });
    $('terrainText').textContent = e.message
  }
};
$('discover').onclick = async () => {
  try {
    $('coverageText').textContent = 'Querying LidarBC…';
    const info = await api('/api/discover', settings());
    $('coverageText').textContent = info.tiles.length +
      ' LiDAR DEM tiles found. A search downloads them automatically (up to max_download_gb).'
  } catch (e) {
    error(e)
  }
};

function busy(value) {
  for (const id of ['search', 'preview', 'verifyCoverage', 'leSearch', ...Object.values(calibrationButtons)]) $(id).disabled = value;
  $('cancel').disabled = !value
}
async function launch(kind = 'search', preview = false) {
  try {
    const config = settings();
    if (kind === 'search' && !preview && !areaFits && !confirm('The search area looks too large for the memory budget. Search anyway?')) return;
    const info = kind === 'verify_coverage' ? null : await coverage();
    if (preview) {
      // Coarse, fast look: 4x the resolution, cheapest corridor only, 30 s at most.
      const resolution = config.resolution_m === 'auto' ? info.auto?.resolution_m || 25 : config.resolution_m;
      config.resolution_m = resolution * 4;
      config.time_limit_s = Math.min(config.time_limit_s, 30);
      config.alternatives = false
    }
    const job = await api('/api/jobs', {
      kind,
      settings: config
    });
    activeJob = job.id;
    isPreview = preview;
    selectedVariant = 0;
    hiddenVariants = new Set();
    try {
      localStorage.setItem('trail-job', activeJob);
      localStorage.setItem('trail-preview', preview ? '1' : '')
    } catch {}
    busy(true);
    $('status').textContent = preview ? 'Preview search (coarse resolution)' : kind === 'calibrate_weights' ? 'Calibrating weights' :
      kind === 'verify_coverage' ? 'Verifying coverage' : 'Working';
    lastResult = null;
    clearLive();
    $('phaseLog').replaceChildren();
    await poll()
  } catch (e) {
    busy(false);
    error(e)
  }
}
$('search').onclick = () => launch();
$('preview').onclick = () => launch('search', true);
for (const [kind, id] of Object.entries(calibrationButtons)) $(id).onclick = () => launch(kind);
$('cancel').onclick = async () => {
  try {
    await api('/api/jobs/' + activeJob + '/cancel', {});
    $('status').textContent = 'Cancellation requested; retaining completed candidates'
  } catch (e) {
    error(e)
  }
};
async function poll() {
  clearTimeout(pollTimer);
  try {
    const info = await api('/api/jobs/' + activeJob + '?stages_since=' + stageCount);
    const p = info.progress || {};
    const state = [info.state, info.outcome, info.error].join('|');
    if (state !== lastJobState) {
      lastJobState = state;
      logEvent('job_state', {
        job: activeJob,
        kind: info.kind,
        state: info.state,
        outcome: info.outcome,
        error: info.error,
        phase: p.phase,
        warnings: info.result?.warnings
      })
    }
    $('status').textContent = (isPreview ? 'Preview · ' : '') + (info.state === 'running' ? (p.phase || 'Searching') : (info.outcome || info
      .state));
    $('progress').textContent = info.error || [p.variant ? 'variant ' + p.variant + '/' + p.variants : '',
      p.profile ? profileName(p.profile) : '', p.expanded !== undefined ? p.expanded
      .toLocaleString() + ' states' : '', p.elapsed_s !== undefined ? p.elapsed_s.toFixed(1) + ' s' : '',
      p.memory_mb !== undefined ? p.memory_mb.toFixed(0) + ' MB' : '', p.candidate_cost !== undefined && p
      .candidate_cost !== null ? 'Candidate cost ' + p.candidate_cost.toFixed(1) : ''
    ].filter(Boolean).join(' · ');
    renderPhases(info.phases || []);
    if (info.state === 'running') updateLive(info);
    else clearLive();
    if (info.kind === 'least_effort') leJob(info); // least_effort.js
    if (info.kind === 'verify_coverage') {
      if (info.state !== 'running' && lastJobState !== 'verified-shown') {
        lastJobState = 'verified-shown';
        await coverage();
        $('status').textContent = 'Coverage ' + (info.outcome || info.state).replace('_', ' ')
      }
    } else if ((info.result?.routes || info.result?.variants) && JSON.stringify(info.result) !== JSON.stringify(lastResult)) {
      const fresh = activeJob !== resultJob; // a job whose result this page has not shown yet
      lastResult = info.result;
      resultJob = activeJob;
      if (info.result.routes?.length) leTrailJob(activeJob); // least_effort.js: Compare can score it
      if (LE.mode === 'trail') showTrailResult(info.result);
      else if (fresh) leSetMode('trail') // least_effort.js: shows lastResult; the same job again leaves the mode alone
    }
    if (info.state === 'running') {
      busy(true);
      pollTimer = setTimeout(poll, 1000)
    } else {
      busy(false)
    }
  } catch (e) {
    busy(false);
    error(e)
  }
}

function showTrailResult(result) {
  result.variants ? renderCalibration(result) : ($('calibration').replaceChildren(), calibrationLayer.clearLayers(), render(result))
}

function renderPhases(phases) {
  $('phaseLog').replaceChildren(...phases.map(p => text('li', p.elapsed_s.toFixed(0) + ' s · ' + p.phase)));
  $('phaseLog').scrollTop = $('phaseLog').scrollHeight
}

function updateLive(info) {
  // Heat map of explored states, the partial route A* rates best, and finished stage routes.
  if (info.live?.visits) {
    const [w, s, e, n] = info.live.visits.bounds,
      bounds = [[s, w], [n, e]];
    if (liveHeat) liveHeat.setUrl(info.live.visits.url).setBounds(L.latLngBounds(bounds));
    else liveHeat = L.imageOverlay(info.live.visits.url, bounds, {opacity: .8, interactive: false}).addTo(liveLayer)
  }
  if (info.live?.frontier?.length) {
    const points = info.live.frontier.map(([lon, lat]) => [lat, lon]);
    if (liveFrontier) liveFrontier.setLatLngs(points);
    else liveFrontier = L.polyline(points, {color: '#a8457a', weight: 3, dashArray: '6 6', interactive: false}).addTo(liveLayer)
  }
  for (const stage of info.stages || []) L.polyline(stage.coordinates.map(([lon, lat]) => [lat, lon]), {
    color: '#5f6f69',
    weight: 2,
    opacity: .55
  }).bindTooltip(stage.label).addTo(liveStages);
  if (info.stage_count !== undefined) stageCount = info.stage_count
}

function clearLive() {
  liveStages.clearLayers();
  if (liveHeat) liveLayer.removeLayer(liveHeat);
  if (liveFrontier) liveLayer.removeLayer(liveFrontier);
  liveHeat = liveFrontier = null;
  stageCount = 0
}

function text(tag, value, cls) {
  const node = document.createElement(tag);
  node.textContent = value;
  if (cls) node.className = cls;
  return node
}

function fmt(value, digits = 1) {
  return value === null || value === undefined ? '–' : Number(value).toFixed(digits)
}

function applyValues(values) {
  // Fill form inputs from a recommendation or calibration variant; the user then runs a full search.
  for (const [key, value] of Object.entries(values)) {
    if (key === 'weights') {
      for (const [name, weight] of Object.entries(value)) $('weights_' + name).value = weight
    } else $(key).value = value
  }
}

const variantColor = index => colors[index % colors.length];

function drawVariants(variants) {
  // Every visible variant except the selected one, which render() draws with its markers.
  calibrationLayer.clearLayers();
  for (const variant of variants) {
    if (variant.index === selectedVariant || hiddenVariants.has(variant.index)) continue;
    for (const route of variant.result.routes || []) L.polyline(route.coordinates.map(([lon, lat]) => [lat, lon]), {
      color: variantColor(variant.index),
      weight: 3,
      opacity: .75
    }).addTo(calibrationLayer).bindTooltip('Variant ' + (variant.index + 1)).on('click', () => selectVariant(variant.index))
  }
}

let selectVariant = () => {};

function renderCalibration(result) {
  const panel = $('calibration');
  const variants = result.variants.filter(v => v.result);
  const toggles = text('div', '', 'buttons variant-toggles');
  const setAll = hidden => {
    hiddenVariants = new Set(hidden ? variants.map(v => v.index) : []);
    logEvent('variants_toggled', {hidden: [...hiddenVariants]});
    renderCalibration(result)
  };
  for (const [label, hidden] of [['Show all on map', false], ['Hide all', true]]) {
    const button = text('button', label, 'secondary');
    button.onclick = () => setAll(hidden);
    toggles.append(button)
  }
  panel.replaceChildren(text('p', result.note, 'hint'), toggles);
  selectVariant = index => {
    selectedVariant = index;
    panel.querySelectorAll('.variant').forEach(el => el.classList.toggle('active', Number(el.dataset.index) === index));
    const variant = variants.find(v => v.index === index);
    drawVariants(variants); // first, so the selected route draws on top
    render(variant.result, {exportable: false, color: variantColor(index), onMap: !hiddenVariants.has(index)})
  };
  for (const variant of variants) {
    const card = text('article', '', 'route variant' + (variant.index === selectedVariant ? ' active' : ''));
    card.dataset.index = variant.index;
    card.style.setProperty('--route', variantColor(variant.index));
    card.append(text('h3', 'Variant ' + (variant.index + 1) + ': ' + variant.label));
    const visible = text('label', '', 'check on-map');
    const box = document.createElement('input');
    box.type = 'checkbox';
    box.checked = !hiddenVariants.has(variant.index);
    box.onclick = event => event.stopPropagation();
    box.onchange = () => {
      box.checked ? hiddenVariants.delete(variant.index) : hiddenVariants.add(variant.index);
      selectVariant(selectedVariant)
    };
    visible.onclick = event => event.stopPropagation();
    visible.append(box, 'Show on map');
    card.append(visible);
    const search = variant.result.search;
    card.append(text('p', variant.result.status + (search ? ' · ' + (search.optimal ? 'optimal' : 'unproven') + ' · ' +
      fmt(search.runtime_s) + ' s · ' + search.expanded.toLocaleString() + ' states' : ''), 'hint'));
    for (const route of (variant.result.routes || []).filter(r => r.validated)) card.append(text('p',
      (route.metrics.distance_m / 1000).toFixed(2) + ' km · ascent ' + route.metrics.ascent_m.toFixed(0) + ' m · max grade ' +
      route.metrics.max_grade_pct.toFixed(1) + '% · ' + route.metrics.stream_crossings + ' crossings · cost ' + route.cost.toFixed(0), 'proof'));
    const use = text('button', 'Use these settings', 'secondary use-variant');
    use.onclick = event => {
      event.stopPropagation();
      applyValues(variant.values);
      logEvent('calibration_applied', {variant: variant.index, label: variant.label, calibrates: result.calibrates});
      $('status').textContent = 'Variant ' + (variant.index + 1) + ' settings applied; run Find route'
    };
    card.append(use);
    card.tabIndex = 0;
    card.onclick = () => selectVariant(variant.index);
    card.onkeydown = e => {
      if (e.key === 'Enter') selectVariant(variant.index)
    };
    panel.append(card)
  }
  const shown = variants.find(v => v.index === selectedVariant) || variants.at(-1);
  if (shown) selectVariant(shown.index)
}

function render(result, {exportable = true, color: routeColor, onMap = true} = {}) {
  routesLayer.clearLayers();
  contextLayer.clearLayers();
  Object.values(roadOverlays).forEach(layer=>layer.clearLayers());
  $('routes').replaceChildren();
  $('warnings').replaceChildren();
  $('summary').replaceChildren();
  if (isPreview) $('warnings').append(text('p', 'Preview: coarse resolution (' + fmt(result.metadata?.resolution_m ?? result.settings?.resolution_m, 0) +
    ' m). Run a full search before relying on an alignment.', 'notice'));
  if (result.search) {
    const escalated = result.search.profile !== result.settings?.profile ? ' (' + profileName(result.search.profile) + ')' : '';
    $('summary').append(text('span', 'Route: ' + result.status + escalated, 'chip ' + (result.status === 'valid' ? 'ok' : 'warn')))
  }
  if (result.road_search) {
    const info = result.road_search;
    $('summary').append(text('span',info.tested+' of '+info.sampled+' stops checked · '+info.coverage+' coverage · '+info.termination,'chip warn'));
    if (info.origin_offset_m != null) $('summary').append(text('span','Road origin offset '+info.origin_offset_m.toFixed(1)+' m','chip'));
    const baseline = result.walking_baseline;
    if (baseline) $('summary').append(text('span','Without driving '+(baseline.metrics.distance_m/1000).toFixed(2)+' km · cost '+Math.round(baseline.cost),'chip'));
  }
  for (const warning of result.warnings || []) $('warnings').append(text('p', warning, 'notice'));
  if (result.recommendation) {
    const r = result.recommendation;
    const notice = text('p', 'Estimated to finish within budget: resolution ' + r.resolution_m + ' m, buffer ' + r.buffer_m +
      ' m (' + r.reason + '). ', 'notice recommendation');
    const apply = text('button', 'Apply recommended values', 'secondary');
    apply.id = 'applyRecommendation';
    apply.onclick = () => {
      applyValues({resolution_m: r.resolution_m, buffer_m: r.buffer_m});
      logEvent('recommendation_applied', r)
    };
    notice.append(apply);
    $('warnings').append(notice)
  }
  // The viable region: every cell a route within the cost threshold of the best could pass.
  const viable = result.screen?.overlay;
  if (viable) L.imageOverlay(viable.url, [[viable.bounds[1], viable.bounds[0]], [viable.bounds[3], viable.bounds[2]]], {
    className: 'viable-region'
  }).addTo(contextLayer);
  for (const [name, layer] of Object.entries(result.layers || {})) {
    if (name === 'osm_trails') {
      if (layer.status === 'available' && layer.features.length) L.geoJSON(layer, {
        attribution: '<a href="https://www.openstreetmap.org/copyright">© OpenStreetMap contributors</a>',
        filter: feature => !['no','private','closed','restricted','customers','permit','destination','use_sidepath'].includes(
          feature.properties.tags.foot ?? feature.properties.tags.access),
        style: {color:'#8547ba',weight:3,opacity:.8}
      }).addTo(roadOverlays['Mapped trails']);
      continue;
    }
    if (['available','stale'].includes(layer.status)) L.geoJSON(layer, {
      onEachFeature: (feature, shape) => {
        const props = feature.properties || {};
        const id = String(props.DIGITAL_ROAD_ATLAS_LINE_ID ?? '');
        if (!id || name !== 'roads') return;
        const policy = props.walk_policy;
        const overlay = (group,color) => L.geoJSON(feature,{interactive:false,style:{color,weight:3,opacity:.8}}).addTo(roadOverlays[group]);
        if (props.drivable) overlay('Driving roads','#2265b4');
        if (props.blocked_drive || policy?.[0]==='blocked') overlay('Blocked segments','#bb3737');
        if (policy?.[0]==='trail') overlay('Mapped trails','#8547ba');
        else if (policy?.[0]==='skid') overlay('Skid tracks','#865432');
        else if (policy?.[1]) overlay('Walking roads','#18834c');
        shape.bindPopup(() => {
          const panel = document.createElement('div');
          panel.append(text('strong',props.ROAD_NAME_FULL || 'Atlas feature '+id),
            text('p',[id,props.FEATURE_TYPE, props.ROAD_CLASS, props.ROAD_SURFACE].join(' · ')));
          if (props.drivable != null) panel.append(text('p', (props.drivable?'Vehicle eligible':'Driving excluded')+
            (props.stop_candidate?' · candidate stop':'')+(policy?' · '+policy[0]+' · distance ×'+policy[1]+' · elevation ×'+policy[2]:' · no walking preference')));
          for (const [field,label] of [['road_blocked_ids','Block driving'],
              ['road_walk_no_discount_ids','Remove walking discount'],['road_walk_blocked_ids','Block pedestrian access']]) {
            const ids = new Set(settings()[field]);
            const button = text('button',ids.has(id)? 'Undo · '+label:label,'secondary');
            button.onclick = () => {
              if (ids.has(id)) ids.delete(id); else ids.add(id);
              $(field).value = [...ids].join(', ');
              shape.closePopup();
            };
            panel.append(button);
          }
          const select = text('button','Select as starting road','secondary');
          select.onclick = () => { $('road_origin_id').value = id; shape.closePopup(); };
          const stop = text('button','Try stop here','secondary');
          stop.onclick = () => {
            const at = map.layerPointToLatLng(shape.closestLayerPoint(map.latLngToLayerPoint(shape.getPopup().getLatLng())));
            $('road_stop').value = at.lng.toFixed(7)+', '+at.lat.toFixed(7);
            shape.closePopup();
          };
          panel.append(select,stop);
          return panel;
        });
      },
      style: {
        color: name === 'streams' || name === 'rivers' || name === 'lakes' ? '#4f8ead' : '#9b9787',
        weight: 1,
        fillOpacity: .12
      }
    }).addTo(contextLayer)
  }
  for (const [lon,lat] of result.road_search?.candidate_points || []) {
    L.circleMarker([lat,lon],{radius:3,color:'#3f7186'}).addTo(roadOverlays['Candidate stops']).bindTooltip('Sampled stop · unverified');
  }
  for (const [i, route] of result.routes.entries()) {
    const color = routeColor || colors[i % colors.length];
    // Hidden (toggled-off) routes keep their card and profile but draw nothing on the map.
    const target = onMap ? routesLayer : L.layerGroup();
    const line = L.polyline(route.coordinates.map(([lon, lat]) => [lat, lon]), {
      color,
      weight: 5
    }).addTo(target);
    const runs = route.metrics.surface_segments || [];
    const walkSections = route.walk_sections || [];
    const sourceLabels = {dra_road:'Digital Road Atlas road',osm_trail:'OpenStreetMap trail',terrain:'Terrain connector'};
    const travel = [];
    if (route.transfer) {
      const drive = route.legs[0];
      travel.push(L.polyline(drive.coordinates.map(([x,y])=>[y,x]), {color:'#2265b4',weight:5})
        .addTo(target).bindTooltip('Drive · access and direction unverified'));
      L.marker([...route.transfer.coordinates].reverse()).addTo(target).bindTooltip('Candidate stop · parking unverified');
    }
    if (walkSections.length) {
      line.setStyle({opacity:0});
      const palette = {dra_road:'#18834c',osm_trail:'#8547ba',terrain:'#e37622'};
      let first = 0;
      for (const section of walkSections) {
        let last = first+1;
        while (last < route.coordinates.length-1 && route.metrics.profile[last][0] < section.to_m-1e-7) last++;
        const points = route.coordinates.slice(first,last+1).map(([lon,lat]) => [lat,lon]);
        const attribution = section.source === 'osm_trail' ?
          '<a href="https://www.openstreetmap.org/copyright">© OpenStreetMap contributors</a>' : null;
        travel.push(L.polyline(points,{color:palette[section.source],weight:5,attribution,
          dashArray:section.source==='terrain'?'6 5':null}).addTo(target).bindTooltip(sourceLabels[section.source]));
        first = last;
      }
    } else if (runs.length) {
      line.setStyle({opacity:0});
      const profile = route.metrics.profile;
      let j = 0;
      const interpolate = d => {
        while (j+1 < profile.length-1 && profile[j+1][0] < d) j++;
        const t = (d-profile[j][0])/(profile[j+1][0]-profile[j][0]);
        return route.coordinates[j].map((v,k)=>v+t*(route.coordinates[j+1][k]-v)).reverse();
      };
      for (const run of runs) {
        const points = [interpolate(run.start_m)];
        while (j+1 < profile.length-1 && profile[j+1][0] < run.end_m) points.push([...route.coordinates[++j]].reverse());
        points.push(interpolate(run.end_m));
        const colors = {road:'#18834c',trail:'#8547ba',skid:'#865432',bush:'#e37622'};
        travel.push(L.polyline(points, {color:colors[run.mode],weight:5,dashArray:run.mode==='skid'?'6 5':null})
          .addTo(target).bindTooltip(text('span',run.surface+' · '+(run.id || 'off network')+' · distance ×'+run.factor+' · elevation ×'+run.elevation_factor)));
      }
    }
    for (const [lon, lat] of route.crossings) L.circleMarker([lat, lon], {
      radius: 5,
      color: '#b85427',
      fillOpacity: 1
    }).addTo(target).bindTooltip('Proposed stream crossing · field review required');
    for (const [lon, lat] of route.self_crossings || []) L.circleMarker([lat, lon], {
      radius: 7,
      color: '#a3262a',
      fillColor: '#fff',
      fillOpacity: 1,
      weight: 3
    }).addTo(target).bindTooltip('Route crosses its own track · not exportable');
    const card = text('article', '', 'route');
    card.style.setProperty('--route', color);
    card.append(text('h3', routeName(route)));
    if (result.routes.length > 1 && route.rank) card.append(text('p', route.rank === 1 ? 'Best of ' + result.routes.length + ' viable corridors' :
      'Alternative ' + (route.rank - 1) + ' · cost +' + route.gap_pct.toFixed(1) + '% over the best', 'hint rank'));
    const pieces = route.pieces || [];
    if (new Set(pieces.map(p => p.resolution_m)).size > 1) {
      const totals = {};
      for (const p of pieces) {
        const key = fmt(p.resolution_m, p.resolution_m < 10 ? 1 : 0) + ' m (' + p.dataset + ')';
        totals[key] = (totals[key] || 0) + p.to_m - p.from_m
      }
      card.append(text('p', 'Elevation sampling varies along the route: ' + Object.entries(totals).map(([k, v]) => (v / 1000).toFixed(1) + ' km at ' + k).join(', ') + '.', 'hint sampling'))
    }
    if (route.fine_check?.passed === false) {
      const badge = text('p', '', 'coarse-only'), violations = route.fine_check.violations || [];
      badge.append(text('span', 'Coarse only', 'chip warn'), ' Breaks a limit on finer data (' + violations.length + ' violation(s)); ' +
        (violations.some(v => v.refined) ? 'a refined piece breaks it on the finer data.' :
          'kept at the coarse spacing and not verified on the finest data.'));
      card.append(badge)
    }
    if (!route.validated) card.append(text('p', 'Failed the independent export check; not exportable: ' +
      (route.validation_errors || []).join('; '), 'notice'));
    const dl = document.createElement('dl'),
      m = route.metrics;
    const elevationIncomplete = m.elevation_unknown_m > 0;
    if (walkSections.length) {
      const totals = {};
      for (const section of walkSections) totals[section.source] =
        (totals[section.source] || 0)+section.to_m-section.from_m;
      card.append(text('p', Object.entries(totals).map(([key,meters]) =>
        sourceLabels[key]+' · '+Math.round(meters)+' m').join(' / '), 'hint'));
      const warnings = [...new Set(walkSections.flatMap(section => section.warnings))];
      if (m.elevation_unknown_m > 0) warnings.push(Math.round(m.elevation_unknown_m)+' m without trail elevation measurements.');
      if (warnings.length) card.append(text('p',warnings.join('. '),'notice'));
    }
    for (const [label, value] of [
        ...(route.transfer ? [['Drive',(route.legs[0].distance_m/1000).toFixed(2)+' km'],
          ...Object.entries(route.legs[0].surfaces_m).map(([k,v])=>['Drive · '+k,Math.round(v)+' m'])] : []),
        ...(route.walking_saved_m != null ? [['Walking saved',Math.round(route.walking_saved_m)+' m']] : []),
        ...(runs.length ? ['road','trail','skid','bush'].map(k=>['Walk · '+k,Math.round(m[k+'_walk_m'])+' m'])
          .concat([['Charged ascent',Math.round(m.charged_ascent_m)+' m'],['Elevation cost saved',Math.round(m.elevation_cost_saved_m)+' eq m'],
          ['Distance discount',Math.round(m.distance_m-m.weighted_distance_m)+' eq m']]) : []),
        ['Walking distance', (m.distance_m / 1000).toFixed(2) + ' km'],
        ['Ascent / descent', m.ascent_m.toFixed(0) + ' / ' + m.descent_m.toFixed(0) + ' m' + (elevationIncomplete ? ' measured' : '')],
        ['Maximum grade', m.elevation_unknown_m >= m.distance_m && elevationIncomplete ? 'Unavailable' :
          m.max_grade_pct.toFixed(1) + '%' + (elevationIncomplete ? ' measured' : '')],
        ['Longest steep section', m.max_steep_m.toFixed(0) + ' m'],
        ['Steep sections', (m.steep_sections || []).length],
        ['Minimum turn radius', m.min_turn_radius_m === null ? 'Straight' : m.min_turn_radius_m.toFixed(1) +
          ' m'
        ],
        ['Maximum side slope', m.max_side_slope_pct.toFixed(1) + '%'],
        ['Side-slope exposure', m.side_exposure_m.toFixed(0) + ' m-weighted'],
        ['Stream crossings', m.stream_crossings],
        ['Self-crossings', m.self_crossings ?? '–']
      ]) {
      dl.append(text('dt', label), text('dd', String(value)))
    }
    card.append(dl);
    if (m.steep_sections?.length) {
      const list = text('ul', '', 'sections');
      for (const section of m.steep_sections.slice(0, 8)) list.append(text('li', (section.start_m / 1000).toFixed(2) + '–' +
        (section.end_m / 1000).toFixed(2) + ' km · ' + section.length_m.toFixed(0) + ' m steep, max ' + section.max_grade_pct
        .toFixed(1) + '%'));
      if (m.steep_sections.length > 8) list.append(text('li', '… ' + (m.steep_sections.length - 8) + ' more (see full result)'));
      card.append(list)
    }
    if (route.cost_terms) {
      const table = document.createElement('table');
      table.className = 'costs';
      table.append(text('caption', 'Route cost by component (equivalent metres; lower is better)'));
      for (const [term, value] of [...Object.entries(route.cost_terms), ['total', route.cost]]) {
        const row = document.createElement('tr');
        row.append(text('th', termNames[term] || 'Total'), text('td', value.toFixed(0)));
        table.append(row)
      }
      card.append(table)
    }
    card.append(text('p', 'Cost ' + route.cost.toFixed(1) + ' · ' + (route.optimal ? (route.area_sufficient ?
        'Optimal within searched graph; no route outside the search area can be cheaper' :
        'Optimal within searched graph and area') : 'Best validated candidate; optimality unproven') +
      ' (' + route.status + ')', 'proof'));
    card.tabIndex = 0;
    const select = () => {
      $('routes').querySelectorAll('.route').forEach(el => el.classList.remove('active'));
      card.classList.add('active');
      selectedSections = m.steep_sections || [];
      drawProfile(m.profile, color);
      if (onMap) { line.bringToFront(); travel.forEach(p=>p.bringToFront()); }
    };
    card.onclick = select;
    card.onkeydown = e => {
      if (e.key === 'Enter') select()
    };
    line.on('click', select);
    travel.forEach(p=>p.on('click',select));
    $('routes').append(card);
    if (i === 0) select()
  }
  if (!result.routes.length) {
    $('routes').append(text('p', 'No validated alignment available yet. Search status: ' + result.status,
      'empty'));
    $('chart').style.display = 'none';
    $('chartLabel').textContent = ''
  }
  $('exports').replaceChildren();
  if (exportable) for (const [format, label] of [
      ['gpx', 'GPX'],
      ['geojson', 'GeoJSON'],
      ['json', 'Full result'],
      ['settings', 'Run settings']
    ]) {
    if (!result.routes.some(r => r.validated) && ['gpx', 'geojson'].includes(format)) continue;
    const link = text('a', (isPreview ? 'Preview ' : '') + label, 'download');
    link.href = '/api/jobs/' + resultJob + '/export/' + format + (isPreview ? '?label=preview' : '');
    link.download = '';
    $('exports').append(link)
  }
  if (result.metadata) {
    const meta = result.metadata;
    const lidar = meta.sources.filter(s => s.lidar).length;
    $('provenance').textContent = 'Endpoint snaps: ' + meta.endpoint_snap_m.map(v => v.toFixed(1) + ' m').join(' / ') +
      ' · Valid elevation: ' + (meta.valid_fraction * 100).toFixed(1) + '% · ' + meta.sources.length + ' elevation source(s)' +
      (lidar ? ', ' + lidar + ' LiDAR' : '') + ' · ' + meta.crs + ', grid scale factor ' + fmt(meta.grid_scale_factor, 5) +
      ((meta.skipped_sources || []).length ? ' · skipped ' + meta.skipped_sources.length + ' source(s)' : '') +
      ' · validator ' + (result.model?.validator || 'n/a')
  }
}

function drawProfile(profile, color) {
  const canvas = $('chart');
  canvas.style.display = 'block';
  const ratio = devicePixelRatio || 1;
  canvas.width = canvas.clientWidth * ratio;
  canvas.height = 150 * ratio;
  const ctx = canvas.getContext('2d');
  ctx.scale(ratio, ratio);
  const w = canvas.clientWidth,
    h = 150;
  ctx.clearRect(0, 0, w, h);
  const total = profile.at(-1)[0] || 1;
  ctx.fillStyle = 'rgba(191, 120, 61, .14)';
  for (const section of selectedSections) {
    const x0 = 10 + (w - 20) * section.start_m / total,
      x1 = 10 + (w - 20) * section.end_m / total;
    ctx.fillRect(x0, 20, Math.max(1, x1 - x0), 110)
  }
  const lo = profile.reduce((v,p) => p[1] === null ? v : Math.min(v,p[1]), Infinity),
    hi = profile.reduce((v,p) => p[1] === null ? v : Math.max(v,p[1]), -Infinity),
    distance = profile.at(-1)[0] || 1;
  ctx.strokeStyle = color;
  ctx.lineWidth = 2;
  ctx.beginPath();
  profile.forEach(([d, z], i) => {
    const x = 10 + (w - 20) * d / distance,
      y = 125 - 100 * (z - lo) / (hi - lo || 1);
    if (z !== null) i && profile[i-1][1] !== null ? ctx.lineTo(x, y) : ctx.moveTo(x, y)
  });
  ctx.stroke();
  ctx.strokeStyle = '#bf783d';
  ctx.lineWidth = 1;
  ctx.beginPath();
  const maxGrade = profile.reduce((v,p) => Math.max(v,p[2]), 1);
  profile.forEach(([d, z, g], i) => {
    const x = 10 + (w - 20) * d / distance,
      y = 125 - 100 * g / maxGrade;
    if (g !== null) i && profile[i-1][2] !== null ? ctx.lineTo(x, y) : ctx.moveTo(x, y)
  });
  ctx.stroke();
  $('chartLabel').textContent = (Number.isFinite(lo) ? 'Elevation ' + lo.toFixed(0) + '–' + hi.toFixed(0) +
    ' m (route color) · absolute grade 0–' + maxGrade.toFixed(1) + '% (orange) · shaded: sustained steep sections · ' :
    'Elevation unavailable · ') +
    (distance / 1000).toFixed(2) + ' km';
}
$('save').onclick = () => {
  const url = URL.createObjectURL(new Blob([JSON.stringify(settings(), null, 2)], {
    type: 'application/json'
  }));
  const a = document.createElement('a');
  a.href = url;
  a.download = 'trail-settings.json';
  a.click();
  URL.revokeObjectURL(url)
};
$('load').onchange = async event => {
  try {
    const value = JSON.parse(await event.target.files[0].text());
    await api('/api/coverage', value);
    applySettings(value)
  } catch (e) {
    error(e)
  }
};
api('/api/settings').then(info => {
  profiles = info.profiles;
  const saved = savedEndpoints(); // read before applySettings stores the config defaults
  applySettings(info.defaults);
  if (saved) {
    for (const k of endpointKeys) $(k).value = saved[k];
    updateMarkers();
    $('status').textContent = 'Endpoints restored from your last session'
  }
  const savedShape = savedArea(); // undefined: nothing saved, so the config's area (if any) stays
  if (savedShape !== undefined) {
    area = savedShape;
    drawArea()
  }
  estimateArea();
  map.fitBounds(markers.map(m => m.getLatLng()), {
    padding: [40, 40]
  });
  try {
    activeJob = localStorage.getItem('trail-job');
    isPreview = localStorage.getItem('trail-preview') === '1'
  } catch {}
  leSetup(info.least_effort);
  if (activeJob) poll()
}).catch(error);
