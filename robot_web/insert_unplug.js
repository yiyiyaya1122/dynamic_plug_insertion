'use strict';

const $ = id => document.getElementById(id);
const names = {
  planned_complete: '计划完成', insert_window_missed: '插入窗口不足',
  unplug_window_missed: '拔出或归线窗口不足',
  connected_transport_infeasible: '插接输送不可行',
  previous_cycle_incomplete: '上一圈未归线',
  unplug_follow: '跟随夹持', unplug: '拔出', stow: '归线', unplug_retreat: '退离',
  station_busy: '工位排队', stage_window: '阶段窗口不足',
  emergency_stop: '急停', prediction_horizon: '超出预测范围',
};
const profiles = {
  normal: {},
  bottleneck: {unplug_reset_s: 55},
  stop_restart: {lower: 'stop_restart', upper: 'stop_restart'},
  relative_limit: {upper: 'stop_restart'},
};
const seconds = t => t == null ? '—' : Number(t).toFixed(2) + ' s';
let result, clock = 0, selected = 0, lastFrame = 0, playing = false;
let playbackFrame = null;
let workIntervals = [];

function payload() {
  const preset = profiles[$('preset').value];
  const mount = id => {
    const values = $(id).value.split(',').map(value => value.trim());
    if (values.length !== 3 || values.some(value => !value || !Number.isFinite(Number(value))))
      throw Error('基座 XYZ 需要三个以逗号分隔的数值。');
    return values.map(Number);
  };
  const motion = (mode, id) => ({
    mode: mode || 'constant_velocity', speed_m_s: $(id).valueAsNumber,
    event_s: 15, ramp_s: .5, dwell_s: 8,
  });
  return {
    lower_motion: motion(preset.lower, 'lowerSpeed'), upper_motion: motion(preset.upper, 'upperSpeed'),
    ...(preset.unplug_reset_s ? {unplug_reset_s: preset.unplug_reset_s} : {}),
    distance_m: $('distance').valueAsNumber, laps: $('laps').valueAsNumber,
    phase_m: $('phase').valueAsNumber, relative_limit_m: $('relative').valueAsNumber,
    stow_s: $('stow').valueAsNumber,
    washer_top_m: $('washerHeight').valueAsNumber, socket_center_m: $('socketHeight').valueAsNumber,
    robot: $('insertRobot').value, unplug_robot: $('unplugRobot').value,
    mount_xyz_m: mount('upMount'), unplug_mount_xyz_m: mount('downMount'),
  };
}

function sample() {
  const track = result.track;
  const i = Math.min(Math.floor(clock * 10), track.length - 1);
  const a = track[i], b = track[Math.min(i + 1, track.length - 1)];
  const u = b[0] === a[0] ? 0 : (clock - a[0]) / (b[0] - a[0]);
  return {lowerY: a[1] + (b[1] - a[1]) * u, upperY: a[2] + (b[2] - a[2]) * u};
}

function latestRecord(index) {
  return result.records.findLast(r => r.washer === index + 1 && r.trigger_s <= clock);
}

function phaseDone(job, name) {
  return job?.plan.some(p => p.name === name && p.end_s <= clock);
}

window.dynamicLinePhase = () => result && sample();
window.dynamicUsingCycle = () => !!result;
window.dynamicActiveWasher = () => -1;
window.dynamicWasherSelected = index => result?.records[selected]?.washer === index + 1;
window.dynamicPlugWhere = index => {
  const record = latestRecord(index);
  if (!record) return 'washer';
  if (record.status === 'previous_cycle_incomplete') return 'socket';
  if (phaseDone(record.unplug, 'stow')) return 'washer';
  if (phaseDone(record.unplug, 'unplug')) return 'in_transit';
  if (phaseDone(record.insert, 'release')) return 'socket';
  if (phaseDone(record.insert, 'grasp')) return 'in_transit';
  return 'washer';
};

const colors = {
  insert: [[.15,.98,.46],[1,.55,.13]],
  unplug: [[.20,.69,1],[.81,.36,1]],
};

function drawZone(ctx, station, level, height, lateral, color) {
  const part = (at, x, z, width, length, thickness, rgb) =>
    ctx.localPart(ctx.pathAt(ctx.line.half + at), x, 0, z, width, length, thickness, rgb);
  const tint = color.map(v => v * .32);
  for (const [lo, hi] of station[level]) {
    const start = station.offset_m + lo, end = station.offset_m + hi;
    const length = end - start, center = (start + end) / 2;
    part(center, lateral, height, .22, length, .027, tint);
    for (const edge of [-.09,.09]) {
      part(center, lateral + edge, height + .014, .016, length, .015, color);
    }
    const count = Math.max(1, Math.floor(length / .14));
    for (let i=0; i<count; i++) {
      const along = start + length * (i + .5) / count;
      const gain = .42 + .58 * Math.pow(.5 + .5 * Math.cos(i * .85 - clock * 5), 3);
      part(along, lateral, height + .018, .12, .030, .010, color.map(v => v * gain));
    }
    for (const edge of [start, end]) {
      part(edge, lateral, height + .022, .23, .052, .025, color);
      part(edge, lateral + .106, height + .085, .035, .045, .15, color);
    }
  }
}

function drawPhotoeye(ctx, station, id) {
  const upper = station.photo_level === 'upper';
  const base = upper ? ctx.railZ - .26 : ctx.deckZ + .02;
  const lateral = upper ? setup.face_x + .095 - LINE.left : window.dynamicWasherShift();
  const half = upper ? .23 : .46;
  const frame = ctx.pathAt(ctx.line.half + station.photo_m);
  const recentlyTriggered = result.records.some(record => {
    const trigger = id === 'insert' ? record.trigger_s : record.unplug_trigger_s;
    return trigger != null && clock >= trigger && clock - trigger < .6;
  });
  const mounting = [.32,.43,.50], steel = [.54,.63,.66], dark = [.12,.17,.22];
  const amber = [.96,.58,.14], indicator = recentlyTriggered ? [.40,1,.61] : [.55,.25,.07];
  const beamZ = base + (upper ? .21 : .41);
  const part = (x,y,z,w,d,h,color) => ctx.localPart(frame,x,y,z,w,d,h,color);
  for (const side of [-1,1]) {
    const x = lateral + side * half;
    const inward = x - side * .054;
    const halfHeight = (beamZ-base)/2;
    part(x,0,base,.20,.16,.026,mounting);
    part(x,0,base+halfHeight,.046,.054,2*halfHeight,steel);
    part(x,0,base+halfHeight,.025,.060,2*halfHeight,dark);
    part(x-side*.03,0,beamZ-.055,.126,.086,.016,steel);
    part(x,0,beamZ-.015,.083,.086,.08,mounting);
    part(x-side*.028,0,beamZ,.083,.067,.067,dark);
    part(x-side*.07,0,beamZ,.025,.055,.048,amber);
    part(x-side*.083,0,beamZ,.009,.032,.030,side===-1 ? [1,.23,.17] : [.33,.07,.07]);
    part(inward,.017,beamZ+.038,.021,.014,.006,indicator);
    for (const y of [-.055,.055]) {
      for (const dx of [-.065,.065]) part(x+dx,y,base+.017,.016,.016,.009,steel);
    }
    bind(cylinder);
    tube(localPoint(frame,x,.04,beamZ-.014), localPoint(frame,x,.06,base+.025), .009, dark);
    bind(cube);
  }
  ctx.localPart(frame,lateral,0,beamZ,2*half-.165,.008,.009,
    recentlyTriggered ? [1,.40,.19] : [.65,.12,.10]);
  if (recentlyTriggered) part(lateral,0,beamZ,2*half-.165,.018,.018,[1,.27,.12]);
}

function drawPedestal(station, floor, accent) {
  const [x,y,z] = station.mount;
  const at = y + station.offset_m;
  const part = (dx,dy,height,w,d,h,color) => box(matrix(x+dx,at+dy,height,w,d,h),color);
  const bottom = floor + .035;
  const top = z - .05;
  if (top > bottom) {
    part(0,0,floor+.022,.55,.57,.044,[.20,.27,.31]);
    part(0,0,(top+bottom)/2,.32,.34,top-bottom,[.32,.42,.49]);
    part(.161,0,(top+bottom)/2,.013,.26,Math.max(.01,top-bottom-.055),[.25,.33,.41]);
    for (const dx of [-.21,.21]) {
      for (const dy of [-.22,.22]) part(dx,dy,bottom+.014,.049,.049,.028,[.62,.68,.67]);
    }
  }
  part(0,0,z-.028,.45,.46,.056,[.21,.29,.34]);
  part(0,0,z-.051,.46,.47,.013,accent);
}

window.dynamicOnFrame = ctx => {
  if (!result) return;
  for (const [id, station] of Object.entries(result.stations)) {
    ctx.bind(ctx.cube);
    drawPedestal(station, ctx.deckZ-.25, colors[id][1]);
    drawStationRobot(id, station);
    ctx.bind(ctx.cube);
    if ($('showZones').checked) {
      drawZone(ctx, station, 'lower', ctx.deckZ + .075, window.dynamicWasherShift() - .28, colors[id][0]);
      drawZone(ctx, station, 'upper', ctx.railZ + .065, setup.face_x + .06 - LINE.left, colors[id][1]);
    }
    drawTaskSamples(ctx,id,station);
    drawStationCloud(id,station);
    ctx.bind(ctx.cube);
    drawPhotoeye(ctx, station, id);
  }
};

function displayState() {
  $('clock').textContent = seconds(clock) + ' / ' + seconds(result.duration_s);
  $('cursor').value = clock;
  const stationStates = ['insert', 'unplug'].map(key => {
    const title = key === 'insert' ? '插入工位' : '拔出工位';
    const active = activeStage(key);
    return active ? title + '：洗衣机 ' + active.record.washer + ' · ' + active.phase.label : title + '：空闲';
  });
  const upcoming = workIntervals.find(([start]) => start > clock);
  const idle = stationStates.every(state => state.endsWith('空闲'));
  if (idle && upcoming) stationStates.push('距下一动作 ' + seconds(upcoming[0] - clock));
  $('active').textContent = (playing ? '播放中 · ' : '暂停 · ') + stationStates.join('　');
  $('active').classList.toggle('is-playing', playing);
  updateStationPoses();
  draw();
}

function selectWasher(index) {
  selected = index;
  $('washer').value = index;
  const r = result.records[index];
  $('jumpGrasp').disabled = !r.insert?.plan.some(p => p.name === 'grasp');
  $('jumpInsert').disabled = !r.insert?.plan.some(p => p.name === 'insert');
  $('jumpUnplug').disabled = !r.unplug?.plan.some(p => p.name === 'unplug');
  const rows = [];
  const start = r.trigger_s;
  const plotEnd = Math.max(start + .1, r.transit?.end_s || start,
    ...['insert', 'unplug'].flatMap(key => {
      const job = r[key];
      return [...(job?.plan || []).map(p => p.end_s),
        ...(job ? Object.values(job.windows).flat().map(w => w.leave_s) : [])];
    }));
  const plot = (label, a, b) => {
    const row = document.createElement('div');
    row.textContent = label + '　' + seconds(a) + ' – ' + seconds(b);
    const bar = document.createElement('div');
    const fill = document.createElement('span');
    bar.className = 'timeline';
    fill.style.left = 100 * (Math.max(a, start) - start) / (plotEnd - start) + '%';
    fill.style.width = 100 * Math.max(0, b - Math.max(start, a)) / (plotEnd - start) + '%';
    bar.append(fill);
    row.append(bar);
    rows.push(row);
  };
  const heading = document.createElement('h2');
  heading.textContent = names[r.status] + (r.transit?.first_excess_s != null ?
    ' · 首次超限 ' + seconds(r.transit.first_excess_s) : '');
  rows.push(heading);
  const geometry = document.createElement('p');
  const g = result.geometry;
  geometry.textContent = '洗衣机顶面 Z ' + g.washer_top_m.toFixed(3) + ' m · 插座中心 Z ' +
    g.socket_center_m.toFixed(3) + ' m · 高差 ' + (g.socket_center_m-g.washer_top_m).toFixed(3) + ' m';
  rows.push(geometry);
  for (const [key, title, windowKeys] of [
    ['insert', '插入工位', {grasp:'抓线窗口', insert:'插入窗口'}],
    ['unplug', '拔出工位', {unplug:'拔出窗口', stow:'归线窗口'}],
  ]) {
    const job = r[key];
    const checks = result.stations[key].checks;
    const info = document.createElement('p');
    info.textContent = title + ' · 光电 ' + seconds(key === 'insert' ? r.trigger_s : r.unplug_trigger_s) +
      ' · 最早可调度 ' + seconds(job?.ready_s) + ' · 最晚启动 ' + seconds(job?.latest_start_s) +
      ' · 启动裕量 ' + seconds(job?.margin_s) +
      (job?.reason ? ' · ' + names[job.reason] + ' / ' + (names[job.limiting_phase] || job.limiting_phase) : '');
    const sensor = result.stations[key];
    const length = ranges => ranges.reduce((sum, [a,b]) => sum + b - a, 0).toFixed(2);
    info.textContent += ' · 光电 Y ' + sensor.photo_m.toFixed(2) + ' m · ' +
      (key === 'insert' ? '抓线区 ' + length(sensor.lower) + ' m / 插入区 ' + length(sensor.upper) :
        '拔出区 ' + length(sensor.upper) + ' m / 归线区 ' + length(sensor.lower) + ' m');
    rows.push(info);
    const evidence = document.createElement('small');
    evidence.textContent = '几何 IK：' + checks.ik + ' · 时间窗：' +
      (job?.plan.length ? '可行' : job?.reason ? '不足' : '未排程') +
      ' · 速度：' + (checks.speed === 'unavailable' ? '未验证' : '瞬时速限初筛') +
      ' · 碰撞：' + checks.collision + ' · 线缆：' + checks.cable;
    rows.push(evidence);
    for (const [stage, label] of Object.entries(windowKeys)) {
      for (const window of job?.windows[stage] || []) plot(label, window.enter_s, window.leave_s);
    }
    for (const phase of job?.plan || []) {
      const source = {config_estimate:'配置估算', mujoco_run:'已有仿真记录', mujoco_policy:'策略时长'};
      plot(phase.label + ' · ' + (source[phase.source] || phase.source), phase.start_s, phase.end_s);
    }
  }
  $('detail').replaceChildren(...rows);
}

function show(data) {
  result = data;
  workIntervals = data.records.flatMap(record => ['insert','unplug'].flatMap(key => {
    const plan = record[key]?.plan;
    return plan?.length ? [[plan[0].start_s,plan.at(-1).end_s]] : [];
  })).sort(([a],[b]) => a-b);
  clock = 0;
  $('cursor').max = data.duration_s;
  $('run').disabled = data.duration_s <= 0;
  $('run').textContent = '播放插拔循环';
  $('skipIdle').disabled = !workIntervals.length;
  $('washer').replaceChildren(...data.records.map((r, i) => new Option('第 ' + r.lap + ' 圈 · 洗衣机 ' + r.washer, i)));
  $('results').replaceChildren(...data.records.map((r, i) => {
    const row = document.createElement('tr');
    for (const value of [r.lap, r.washer, r.socket, seconds(r.trigger_s), seconds(r.unplug_trigger_s), names[r.status]]) {
      row.insertCell().textContent = value;
    }
    row.onclick = () => { pause(); selectWasher(i); clock = r.trigger_s; displayState(); };
    return row;
  }));
  selectWasher(0);
  displayState();
  refreshClouds();
  $('status').textContent = data.records.filter(r => r.status === 'planned_complete').length +
    ' / ' + data.records.length + ' 台次计划完成。动作按采样逆解和排程插值演示。';
}

function pause() {
  playing = false;
  if (playbackFrame != null) cancelAnimationFrame(playbackFrame);
  playbackFrame = null;
  $('run').textContent = result ? '播放插拔循环' : '等待分析结果';
}

function skipIdleTime() {
  if (!$('skipIdle').checked || !workIntervals.length) return;
  if (workIntervals.some(([start,end]) => start <= clock && clock < end)) return;
  const next = workIntervals.find(([start]) => start > clock);
  clock = next ? next[0] : result.duration_s;
}

function tickCycle(now) {
  playbackFrame = null;
  if (!playing) return;
  clock = Math.min(result.duration_s, clock + Math.max(0, now - lastFrame) / 1000 * Number($('rate').value));
  lastFrame = now;
  skipIdleTime();
  if (clock >= result.duration_s) pause();
  displayState();
  if (playing) playbackFrame = requestAnimationFrame(tickCycle);
}
$('run').onclick = () => {
  if (!result) return;
  if (playing) {
    pause();
    displayState();
    return;
  }
  if (clock >= result.duration_s) clock = 0;
  skipIdleTime();
  playing = true;
  lastFrame = performance.now();
  $('run').textContent = '暂停';
  displayState();
  playbackFrame = requestAnimationFrame(tickCycle);
};
$('cursor').oninput = () => {
  pause();
  clock = $('cursor').valueAsNumber;
  displayState();
};
$('washer').onchange = () => {
  pause();
  selectWasher(Number($('washer').value));
  clock = result.records[selected].trigger_s;
  displayState();
};
$('settings').onsubmit = async event => {
  event.preventDefault();
  pause();
  const selectors = [$('insertRobot'), $('unplugRobot')];
  for (const selector of selectors) selector.disabled = true;
  $('calculate').disabled = true;
  $('run').disabled = true;
  $('run').textContent = '等待分析结果';
  $('status').textContent = '正在重新计算…';
  try {
    const response = await fetch('/api/dynamic/insert-unplug', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload()),
    });
    if (response.status === 404 || response.status === 501) throw Error('请通过 rwa dynamic serve 启动网页分析服务。');
    const data = await response.json();
    if (!response.ok) throw Error(data.error);
    await Promise.all([...new Set(Object.values(data.stations).map(station => station.robot))].map(loadStationModel));
    show(data);
  } catch (error) {
    $('status').textContent = error.message + (result ? '。当前仍显示上一次结果。' : '');
  } finally {
    $('calculate').disabled = false;
    $('run').disabled = !result?.duration_s;
    $('run').textContent = result ? '播放插拔循环' : '等待分析结果';
    for (const selector of selectors) selector.disabled = false;
  }
};
$('showZones').onchange = () => draw();
$('showTaskPoints').onchange = () => draw();
$('cloudScope').onchange = refreshClouds;
$('preset').onchange = () => $('settings').requestSubmit();
$('settings').addEventListener('input', () => {
  if (result) $('status').textContent = '参数已修改，当前显示上一次结果。';
});
let stationFocus = null;
window.dynamicViewCenter = () => stationFocus;
function jumpToAction(key, name = key) {
  const phase = result.records[selected][key]?.plan.find(p => p.name === name);
  if (!phase) return;
  pause();
  const z = name === 'grasp' ? result.geometry.washer_top_m : result.geometry.socket_center_m;
  stationFocus = [.58, result.stations[key].offset_m, z];
  clock = phase.start_s;
  $('rate').value = '1';
  displayState();
}
$('jumpGrasp').onclick = () => jumpToAction('insert', 'grasp');
$('jumpInsert').onclick = () => jumpToAction('insert');
$('jumpUnplug').onclick = () => jumpToAction('unplug');
$('overview').onclick = () => { stationFocus = null; draw(); };

async function initializeModels() {
  try {
    const response = await fetch('models/catalog.json');
    if (!response.ok) throw Error('无法读取机械臂目录');
    modelCatalog = await response.json();
    for (const id of ['insertRobot', 'unplugRobot']) {
      const field = $(id);
      for (const [key, spec] of Object.entries(modelCatalog)) field.add(new Option(spec.label, key));
      field.value = 'flexiv_rizon4';
      field.onchange = () => $('settings').requestSubmit();
    }
    $('settings').requestSubmit();
  } catch (error) {
    $('status').textContent = error.message;
  }
}
initializeModels();
