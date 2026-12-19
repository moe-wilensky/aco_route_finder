'use strict';
// Least-effort journey mode (completion plan C2): a second mode beside trail alignment. It uses app.js's globals
// (map, api, $, text, fmt, settings, area, activeJob, poll, busy, clearLive, logEvent) and runs jobs of kind
// `least_effort` (least_effort.service). Hidden when the server has no least-effort engine.
const LE = {
  info: null, // /api/settings' least_effort
  mode: 'trail',
  last: null, // the last least-effort result shown
  exclusions: [], // [[lon, lat], ...] rings
  layer: L.layerGroup(),
  live: L.layerGroup(),
  shading: null,
  shown: new Set(['primary']),
  names: {primary: 'Best journey', walk_only: 'Walk only', conservative: 'Conservative (confirmed roads and parking)',
    shorter_drive: 'Shorter drive'},
  colors: {primary: '#196c52', walk_only: '#576ab1', conservative: '#bd6a2e', shorter_drive: '#a8457a'},
  statusText: {optimal: 'proven least effort', incomplete_coverage: 'proven on the data loaded; coverage incomplete',
    limit: 'best found before a limit', infeasible: 'no journey', not_applicable: 'not applicable'}
};
const leMin = v => v === null || v === undefined ? '–' : v < 90 ? v.toFixed(1) + ' min' :
  Math.floor(v / 60) + ' h ' + Math.round(v % 60) + ' min';
const leTip = value => { // a tooltip as text: Leaflet renders a string as HTML, and names come from files and servers
  const node = document.createElement('span');
  node.textContent = value;
  return node
};
const leKm = m => m === null || m === undefined ? '–' : (m / 1000).toFixed(2) + ' km';

function leSetMode(mode) {
  if (mode === 'least_effort' && !LE.info?.available) mode = 'trail';
  const changed = mode !== LE.mode;
  LE.mode = mode;
  document.body.classList.toggle('le-mode', mode === 'least_effort');
  for (const input of document.querySelectorAll('input[name=mode]')) input.checked = input.value === mode;
  try {
    localStorage.setItem('trail-mode', mode)
  } catch {}
  for (const layer of [routesLayer, contextLayer, calibrationLayer]) mode === 'trail' ? layer.addTo(map) : map.removeLayer(layer);
  for (const layer of [LE.layer, LE.live]) mode === 'least_effort' ? layer.addTo(map) : map.removeLayer(layer);
  $('resultTitle').textContent = mode === 'trail' ? 'Alignment' : 'Journey';
  if (!changed) return; // the panel keeps what it shows (at startup: trail mode's placeholder)
  for (const id of ['summary', 'warnings', 'routes', 'exports', 'calibration']) $(id).replaceChildren();
  $('provenance').textContent = '';
  $('chart').style.display = 'none';
  $('chartLabel').textContent = '';
  if (mode === 'least_effort' && LE.last) leRender(LE.last);
  else if (mode === 'trail' && (lastResult?.routes || lastResult?.variants)) showTrailResult(lastResult)
}

function leDefaults() {
  const d = LE.info.defaults;
  $('le_profile').value = d.effort.profile || '';
  $('le_vehicle').value = d.drive.vehicle || '';
  $('le_drive').checked = d.drive.enabled;
  $('le_minutes').value = d.search.time_limit_s ? d.search.time_limit_s / 60 : '';
  try {
    const saved = JSON.parse(localStorage.getItem('trail-exclusions') || '[]');
    LE.exclusions = Array.isArray(saved) ? saved.filter(r => Array.isArray(r) && r.length >= 3) : []
  } catch {
    LE.exclusions = []
  }
  leDrawExclusions()
}

function lePayload() {
  // The app's settings (endpoints, area, directories) and the least-effort overrides by section.
  const overrides = {
    effort: {profile: $('le_profile').value},
    drive: {enabled: $('le_drive').checked, vehicle: $('le_vehicle').value},
    // blank: the settings file's limit (the engine has no time-unlimited search)
    search: $('le_minutes').value ? {time_limit_s: Number($('le_minutes').value) * 60} : {},
    area: {exclusions: LE.exclusions}
  };
  return {kind: 'least_effort', settings: settings(), least_effort: overrides,
    options: {accessibility: $('le_accessibility').checked}}
}

async function leLaunch() {
  try {
    const job = await api('/api/jobs', lePayload());
    activeJob = job.id;
    isPreview = false;
    try {
      localStorage.setItem('trail-job', activeJob);
      localStorage.setItem('trail-preview', '')
    } catch {}
    LE.last = LE.job = null;
    LE.live.clearLayers();
    for (const id of ['summary', 'warnings', 'routes', 'exports']) $(id).replaceChildren();
    busy(true);
    $('status').textContent = 'Finding the least-effort journey';
    clearLive();
    $('phaseLog').replaceChildren();
    logEvent('least_effort_launch', {job: activeJob});
    await poll()
  } catch (e) {
    busy(false);
    error(e)
  }
}

function leExcludeArea() {
  if (!area) return;
  const ring = area.type === 'polygon' ? area.points : corners();
  LE.exclusions.push(ring.map(([lat, lon]) => [lon, lat]));
  area = null;
  drawArea();
  saveArea();
  areaChanged();
  leSaveExclusions()
}

function leSaveExclusions() {
  try {
    localStorage.setItem('trail-exclusions', JSON.stringify(LE.exclusions))
  } catch {}
  leDrawExclusions()
}

function leDrawExclusions() {
  LE.exclusionLayer = LE.exclusionLayer || L.layerGroup().addTo(LE.layer);
  LE.exclusionLayer.clearLayers();
  for (const ring of LE.exclusions) L.polygon(ring.map(([lon, lat]) => [lat, lon]), {
    color: '#bb3737', weight: 2, fillOpacity: .15, dashArray: '4 4', className: 'le-exclusion'
  }).bindTooltip(leTip('Excluded area')).addTo(LE.exclusionLayer);
  $('le_exclusions').textContent = LE.exclusions.length ? LE.exclusions.length + ' excluded area(s): journeys stay out of them.' :
    'No excluded areas. Draw an area, then exclude it.';
  $('le_clear_exclusions').disabled = !LE.exclusions.length
}

// Called by app.js's poll for a least-effort job.
function leJob(info) {
  if (info.state === 'running') leLive(info.live);
  else LE.live.clearLayers();
  if (info.result?.kind === 'least_effort' && info.result !== LE.last && JSON.stringify(info.result) !== JSON.stringify(LE.last)) {
    LE.last = info.result;
    LE.job = activeJob; // exports and Compare use the job this result came from
    if (LE.mode !== 'least_effort') leSetMode('least_effort');
    else leRender(info.result)
  }
  if (info.state === 'running') {
    const live = info.live;
    $('progress').textContent = live ? 'Round ' + (live.round + 1) + ' · ' + live.elapsed_s.toFixed(1) + ' s · ' +
      Object.entries(live.journeys).map(([name, j]) => LE.names[name] + ' ' + leMin(j.effort_min) +
        (j.lower_bound_min !== null && j.status !== 'optimal' ? ' (≥ ' + leMin(j.lower_bound_min) + ')' : '')).join(' · ') : ''
  }
}

function leLive(live) {
  LE.live.clearLayers();
  if (!live?.journeys) return;
  for (const [name, journey] of Object.entries(live.journeys))
    for (const f of journey.features) L.polyline(f.geometry.coordinates.map(([lon, lat]) => [lat, lon]), {
      color: LE.colors[name] || '#5f6f69', weight: name === 'primary' ? 4 : 2, opacity: .8, dashArray: '6 6',
      className: 'le-live', interactive: false
    }).addTo(LE.live)
}

function leJourneys(result) {
  // [name, journey JSON] of the primary, its comparisons and its shorter-drive alternative.
  const out = [['primary', result], ...Object.entries(result.comparisons || {})];
  const alternative = result.alternatives?.shorter_drive;
  if (alternative?.journey) out.push(['shorter_drive', alternative.journey]);
  return out
}

function leRender(result) {
  LE.layer.clearLayers();
  LE.exclusionLayer = null;
  leDrawExclusions();
  LE.shading = null;
  LE.lines = LE.compareLayer = null;
  for (const id of ['summary', 'warnings', 'routes', 'exports']) $(id).replaceChildren();
  const totals = result.totals || {};
  $('summary').append(text('span', 'Uncalibrated effort model', 'chip warn le-uncalibrated'),
    text('span', 'Journey: ' + (LE.statusText[result.status] || result.status), 'chip ' + (result.status === 'optimal' ? 'ok' : 'warn')));
  if (result.effort_min !== null) $('summary').append(text('span', 'Effort ' + leMin(result.effort_min) +
    (result.status === 'limit' && result.stats?.lower_bound_min != null ? ' (optimum ≥ ' + leMin(result.stats.lower_bound_min) + ')' : ''), 'chip'));
  if (totals.walk_time_min != null) $('summary').append(text('span', 'Walking time ' + leMin(totals.walk_time_min), 'chip'));
  if (totals.driving_min) $('summary').append(text('span', 'Driving ' + leMin(totals.driving_min) + ' · ' + totals.driving_km.toFixed(1) + ' km', 'chip'));
  if (result.kept_reused) $('summary').append(text('span', 'Reused the last search', 'chip ok'));
  $('warnings').append(text('p', 'Effort factors and walking speeds are hypotheses until calibrated against recorded tracks; ' +
    'check access, parking and crossings on the ground.', 'notice le-uncalibrated'));
  const warnings = new Set(result.warnings || []);
  for (const [, one] of leJourneys(result)) for (const w of one.warnings || []) warnings.add(w);
  for (const w of warnings) $('warnings').append(text('p', w, 'notice'));
  if (result.accessibility_image) leShading(result.accessibility_image);
  for (const [name, one] of leJourneys(result)) $('routes').append(leCard(name, one, result));
  leParking(result);
  leFeatures(result);
  leSelect('primary', result);
  leComparePanel();
  for (const [format, label] of [['gpx', 'GPX'], ['geojson', 'GeoJSON'], ['json', 'Full result']]) {
    if (format !== 'json' && !result.legs?.length) continue;
    const link = text('a', label, 'download');
    link.href = '/api/jobs/' + LE.job + '/export/' + format;
    link.download = '';
    $('exports').append(link)
  }
  const grid = result.grid || {};
  $('provenance').textContent = 'Least-effort grid ' + fmt(grid.cell_m, 0) + ' m · ' + (grid.shape || []).join(' × ') +
    ' cells · ' + (result.growth || []).length + ' round(s)' + (result.stopped ? ' · growth stopped: ' + result.stopped : '')
}

function leCard(name, one, result) {
  const card = text('article', '', 'route le-journey');
  card.dataset.journey = name;
  const head = text('h3', LE.names[name] || name);
  const toggle = document.createElement('input');
  toggle.type = 'checkbox';
  toggle.checked = LE.shown.has(name);
  toggle.title = 'Show on the map';
  toggle.onclick = e => {
    e.stopPropagation();
    toggle.checked ? LE.shown.add(name) : LE.shown.delete(name);
    leFeatures(result)
  };
  head.prepend(toggle);
  card.append(head, text('p', (LE.statusText[one.status] || one.status) + ' · effort ' + leMin(one.effort_min) +
    (one.status === 'limit' && one.stats?.lower_bound_min != null ? ' · optimum ≥ ' + leMin(one.stats.lower_bound_min) : ''),
    'le-status ' + (one.status === 'optimal' ? 'ok' : 'warn')));
  const t = one.totals || {};
  const dl = document.createElement('dl');
  for (const [label, value] of [
      ['Walking', leKm(t.walk_m) + (t.walk_time_min != null ? ' · ' + leMin(t.walk_time_min) : '')],
      ['Climb', t.ascent_m != null ? Math.round(t.ascent_m) + ' m up · ' + Math.round(t.descent_m) + ' m down' : '–'],
      ['Driving', t.driving_min ? leMin(t.driving_min) + ' · ' + t.driving_km.toFixed(1) + ' km' : 'none'],
      ['Parking', one.parking ? one.parking.parking + ' (' + (one.parking.evidence || '').replaceAll('_', ' ') + ')' : 'none'],
      ['Effort', t.effort ? 'walk ' + leMin(t.effort.walking) + ' · drive ' + leMin(t.effort.driving) + ' · parking ' + leMin(t.effort.parking) : '–']
    ]) dl.append(text('dt', label), text('dd', value));
  card.append(dl);
  const bridges = (one.legs || []).reduce((n, leg) => n + (leg.assumed_bridges || []).length, 0);
  if (bridges) card.append(text('p', bridges + ' assumed bridge(s): crossings without a mapped bridge.', 'notice le-bridges'));
  const uncertain = (one.legs || []).filter(leg => leg.kind === 'drive' && (leg.uncertain || []).length).length;
  if (uncertain) card.append(text('p', 'Drives on roads of uncertain access or surface.', 'notice'));
  if (name === 'shorter_drive') {
    const a = result.alternatives.shorter_drive;
    card.append(text('p', 'Saves ' + leMin(a.minutes_saved) + ' of driving for ' + leMin(a.extra_effort_min) + ' more effort · ' +
      (a.shared_km ?? 0).toFixed(1) + ' km driven in common' + (a.same_parking ? ' · same parking' : ''), 'le-alternative'));
  }
  card.tabIndex = 0;
  card.onclick = () => leSelect(name, result);
  card.onkeydown = e => {
    if (e.key === 'Enter') leSelect(name, result)
  };
  return card
}

function leParking(result) {
  const ranked = result.parking_options;
  if (!ranked || ranked.status !== 'ok' && ranked.status !== 'partial' || !ranked.options?.length) return;
  const table = document.createElement('table');
  table.className = 'costs le-parking';
  table.append(text('caption', 'Ranked parking (effort to the destination)' + (ranked.status === 'partial' ?
    ' · partial: other stops may still rank' : '')));
  const head = document.createElement('tr');
  for (const h of ['#', 'Total', 'Drive', 'Walk', 'Parking']) head.append(text('th', h));
  table.append(head);
  for (const option of ranked.options) {
    const row = document.createElement('tr');
    row.append(text('th', String(option.rank)), text('td', leMin(option.effort_min)), text('td', leMin(option.driving_min)),
      text('td', leMin(option.walking_min)), text('td', option.parking + ' · ' + (option.evidence || '').replaceAll('_', ' ')));
    table.append(row)
  }
  $('routes').append(table)
}

function leFeatures(result) {
  LE.lines = LE.lines || L.layerGroup().addTo(LE.layer);
  LE.lines.clearLayers();
  for (const f of result.geojson?.features || []) {
    const name = f.properties.journey || 'primary';
    if (!LE.shown.has(name)) continue;
    const color = LE.colors[name] || '#5f6f69';
    const p = f.properties;
    if (f.geometry.type === 'LineString') {
      const line = L.polyline(f.geometry.coordinates.map(([lon, lat]) => [lat, lon]), {
        color, weight: name === 'primary' ? 5 : 3, opacity: .9, dashArray: p.kind === 'drive' ? '10 6' : null,
        className: 'le-leg le-' + p.kind
      }).bindTooltip(leTip(LE.names[name] + ' · ' + (p.kind === 'drive' ? 'drive' : 'walk on ' + p.on) + ' · ' + leMin(p.effort_min)));
      line.on('click', () => leSelect(name, result));
      line.addTo(LE.lines);
      for (const [lon, lat] of p.assumed_bridges || []) L.circleMarker([lat, lon], {radius: 6, color: '#bb3737', className: 'le-bridge'})
        .bindTooltip(leTip('Assumed bridge: no mapped bridge here')).addTo(LE.lines)
    } else if (p.kind === 'parking') {
      const [lon, lat] = f.geometry.coordinates;
      L.circleMarker([lat, lon], {radius: 8, color, fillOpacity: .9, className: 'le-parking-point'})
        .bindTooltip(leTip('Parking · ' + p.parking + ' · ' + (p.evidence || '').replaceAll('_', ' '))).addTo(LE.lines)
    } else if (p.kind === 'parking_option' && name === 'primary') {
      const [lon, lat] = f.geometry.coordinates;
      L.circleMarker([lat, lon], {radius: 5, color: '#4a625c', fillOpacity: .4, className: 'le-parking-option'})
        .bindTooltip(leTip('Parking option ' + p.rank + ' · ' + leMin(p.effort_min))).addTo(LE.lines)
    }
  }
}

function leShading(image) {
  const [w, s, e, n] = image.bounds;
  LE.shading = L.imageOverlay(image.url, [[s, w], [n, e]], {opacity: .7, interactive: false, className: 'le-shading'}).addTo(LE.layer);
  const legend = text('p', 'Shading: ' + image.legend.settled + ', up to ' + leMin(image.max_effort_min) + '; grey: ' +
    image.legend.unreachable + '; clear: ' + image.legend.unsettled + '.', 'hint le-shading-legend');
  const toggle = text('button', 'Hide shading', 'secondary');
  toggle.onclick = () => {
    const shown = map.hasLayer(LE.shading);
    shown ? LE.layer.removeLayer(LE.shading) : LE.shading.addTo(LE.layer);
    toggle.textContent = shown ? 'Show shading' : 'Hide shading'
  };
  legend.append(' ', toggle);
  $('warnings').append(legend)
}

function leSelect(name, result) {
  const journey = Object.fromEntries(leJourneys(result))[name];
  $('routes').querySelectorAll('.route').forEach(el => el.classList.toggle('active', el.dataset.journey === name));
  if (!journey?.legs?.length) {
    $('chart').style.display = 'none';
    $('chartLabel').textContent = '';
    return
  }
  // Walking profile: elevation and cumulative effort along the walk legs (driving left out).
  const points = [];
  let d0 = 0,
    e0 = 0;
  for (const leg of journey.legs) {
    if (leg.kind !== 'walk' || !leg.profile?.length) continue;
    for (const [d, z, e] of leg.profile) points.push([d0 + d, z, e0 + e]);
    d0 += leg.profile.at(-1)[0];
    e0 += leg.profile.at(-1)[2]
  }
  if (points.length < 2) {
    $('chart').style.display = 'none';
    $('chartLabel').textContent = '';
    return
  }
  leProfile(points, LE.colors[name] || '#196c52');
  $('chartLabel').textContent = LE.names[name] + ': walking ' + leKm(d0) + ' · elevation (line) and effort so far (orange, ' +
    leMin(e0) + ' in all)'
}

function leProfile(points, color) {
  const canvas = $('chart');
  canvas.style.display = 'block';
  const ratio = devicePixelRatio || 1;
  canvas.width = canvas.clientWidth * ratio;
  canvas.height = 150 * ratio;
  const ctx = canvas.getContext('2d');
  ctx.scale(ratio, ratio);
  const w = canvas.clientWidth,
    h = 150,
    total = points.at(-1)[0] || 1;
  ctx.clearRect(0, 0, w, h);
  const zs = points.map(p => p[1]).filter(z => z !== null),
    lo = Math.min(...zs),
    hi = Math.max(...zs),
    top = points.at(-1)[2] || 1;
  for (const [index, stroke, width] of [[1, color, 2], [2, '#bf783d', 1]]) {
    ctx.strokeStyle = stroke;
    ctx.lineWidth = width;
    ctx.beginPath();
    points.forEach((p, i) => {
      const x = 10 + (w - 20) * p[0] / total,
        y = index === 1 ? 125 - 100 * (p[1] - lo) / (hi - lo || 1) : 125 - 100 * p[2] / top;
      if (p[index] === null) return;
      i && points[i - 1][index] !== null ? ctx.lineTo(x, y) : ctx.moveTo(x, y)
    });
    ctx.stroke()
  }
}

function leTrailJob(id) {
  LE.trailJob = id;
  try {
    localStorage.setItem('trail-last-alignment', id)
  } catch {}
}

// Compare (C3): the journeys, the last trail alignment and uploaded GPX tracks, scored on this journey's grid by one
// evaluator (least_effort.compare). Effort minutes and the trail engine's equivalent metres stay in their own columns.
function leComparePanel() {
  const panel = text('div', '', 'le-compare');
  panel.id = 'leCompare';
  panel.append(text('h3', 'Compare on this grid'));
  const trail = document.createElement('label');
  trail.className = 'check';
  const include = document.createElement('input');
  include.type = 'checkbox';
  include.id = 'le_compare_trail';
  include.disabled = !LE.trailJob;
  include.checked = !!LE.trailJob;
  trail.append(include, LE.trailJob ? ' Include the last trail alignment' : ' No trail alignment run yet');
  const upload = text('label', 'GPX tracks ', 'file');
  const file = document.createElement('input');
  file.type = 'file';
  file.id = 'le_compare_gpx';
  file.accept = '.gpx';
  upload.append(file);
  const go = text('button', 'Score them', 'secondary');
  go.id = 'leCompareRun';
  go.onclick = leCompare;
  panel.append(trail, upload, go, text('div', '', 'le-compare-out'));
  $('routes').append(panel)
}

async function leCompare() {
  const out = document.querySelector('.le-compare-out');
  try {
    const file = $('le_compare_gpx').files[0];
    const body = {job: LE.job, gpx: file ? await file.text() : null,
      trail_job: $('le_compare_trail').checked ? LE.trailJob : null};
    out.replaceChildren(text('p', 'Scoring…', 'hint'));
    const scored = await api('/api/least_effort/compare', body);
    LE.compareLayer = LE.compareLayer || L.layerGroup().addTo(LE.layer);
    LE.compareLayer.clearLayers();
    const table = document.createElement('table');
    table.className = 'costs le-compare-table';
    table.append(text('caption', 'Scored as lines on this grid (effort minutes, this engine\'s model); the trail ' +
      'engine\'s own cost is in equivalent metres and is not comparable with minutes'));
    const head = document.createElement('tr');
    for (const h of ['Line', 'Effort', 'Walk', 'Climb', 'Problems', 'Trail cost (eq. m)']) head.append(text('th', h));
    table.append(head);
    for (const line of scored.lines) {
      const w = line.walk || {};
      const problems = [w.infeasible_pieces ? w.infeasible_pieces + ' over a limit' : '',
        w.barrier_samples ? w.barrier_samples + ' on closed cells' : '', w.outside_m ? leKm(w.outside_m) + ' off the grid' : '',
        line.faster_than_walking ? 'faster than ' + scored.walk_kmh + ' km/h in places' : ''].filter(Boolean).join(' · ') || 'none';
      const row = document.createElement('tr');
      row.dataset.source = line.source;
      row.append(text('th', LE.names[line.name] || (line.name === 'trail_alignment' ? 'Trail alignment' : line.name)),
        // a line over a limit is scored on its feasible pieces only: its effort is at least this
        text('td', (w.feasible === false ? '≥ ' : '') + leMin(line.effort_min)), text('td', leKm(w.length_m)), text('td', w.ascent_m != null ? Math.round(w.ascent_m) + ' m' : '–'),
        text('td', problems), text('td', line.trail_cost_m != null ? line.trail_cost_m.toFixed(0) : ''));
      table.append(row);
      if (line.source !== 'least_effort') for (const coordinates of line.geometry) L.polyline(coordinates.map(([lon, lat]) => [lat, lon]), {
        color: line.source === 'trail' ? '#5f6f69' : '#222', weight: 3, dashArray: line.source === 'trail' ? '2 6' : null,
        className: 'le-compare-' + line.source
      }).bindTooltip(leTip((line.source === 'trail' ? 'Trail alignment' : line.name) + ' · ' + leMin(line.effort_min))).addTo(LE.compareLayer)
    }
    out.replaceChildren(table);
    logEvent('least_effort_compare', {lines: scored.lines.length})
  } catch (e) {
    out.replaceChildren(text('p', e.message, 'notice'))
  }
}

function leSetup(info) {
  try {
    LE.trailJob = localStorage.getItem('trail-last-alignment')
  } catch {}
  LE.info = info;
  const unavailable = !info?.available;
  $('modeSwitch').hidden = unavailable;
  if (unavailable) {
    $('modeSwitch').title = info?.reason || '';
    leSetMode('trail');
    return
  }
  for (const p of info.profiles) $('le_profile').append(new Option(p, p));
  for (const v of info.vehicles) $('le_vehicle').append(new Option(v.replaceAll('_', ' '), v));
  leDefaults();
  let mode = 'trail';
  try {
    mode = localStorage.getItem('trail-mode') || 'trail'
  } catch {}
  leSetMode(mode)
}

for (const input of document.querySelectorAll('input[name=mode]')) input.onchange = () => leSetMode(input.value);
$('leSearch').onclick = leLaunch;
$('le_exclude').onclick = leExcludeArea;
$('le_clear_exclusions').onclick = () => {
  LE.exclusions = [];
  leSaveExclusions()
};
