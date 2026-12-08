'use strict';

const stationModels = new Map();
let modelCatalog;

async function loadStationModel(id) {
  if (stationModels.has(id)) return;
  const spec = modelCatalog[id];
  const url = new URL(spec.mesh, new URL('models/catalog.json', location.href));
  const response = await fetch(url);
  if (!response.ok) throw Error('无法加载模型：' + spec.label);
  stationModels.set(id, {
    mesh: bindGeometry(new Float32Array(await response.arrayBuffer())),
    parts: spec.parts,
    joints: spec.joints.map(joint => ({axis: joint.axis, origin: new DOMMatrix(joint.matrix)})),
  });
}

function stationFrames(station, model, q) {
  const [x, y, z] = station.mount;
  const frames = [new DOMMatrix().translate(x, y + station.offset_m, z)];
  let index = 0;
  for (const joint of model.joints) {
    const next = frames.at(-1).multiply(joint.origin);
    if (joint.axis.length) next.rotateAxisAngleSelf(...joint.axis, q[index++] * 180 / Math.PI);
    frames.push(next);
  }
  return frames.map(m => [[m.m11,m.m21,m.m31,m.m41], [m.m12,m.m22,m.m32,m.m42],
    [m.m13,m.m23,m.m33,m.m43], [0,0,0,1]]);
}

function blendQ(a, b, u) {
  if (!a) return b;
  if (!b) return a;
  const ratio = Math.max(0, Math.min(1, u));
  return a.map((q, i) => q + (b[i] - q) * ratio);
}

function sampleQ(samples, y) {
  for (let i = 1; i < samples.length; i++) {
    const [a, q1] = samples[i - 1], [b, q2] = samples[i];
    if (y >= a && y <= b && q1 && q2) return blendQ(q1, q2, (y - a) / (b - a));
  }
  let best = null, distance = Infinity;
  for (const [at, q] of samples) {
    if (q && Math.abs(at - y) < distance) {
      best = q;
      distance = Math.abs(at - y);
    }
  }
  return best;
}

function activeStage(key) {
  for (const record of result.records) {
    const plan = record[key]?.plan;
    if (!plan?.length || clock < plan[0].start_s || clock >= plan.at(-1).end_s) continue;
    const phase = plan.find(p => p.start_s <= clock && clock < p.end_s);
    if (phase) return {record, phase};
  }
  return null;
}

function motionQ(key, station, active, carriage) {
  if (!active) return station.home_q;
  const {record, phase} = active;
  const pitch = ((record.lap - 1) * result.count + record.washer - 1) * result.pitch_m;
  const lower = carriage.lowerY - pitch - station.offset_m;
  const upper = carriage.upperY - pitch - station.offset_m;
  const washer = sampleQ(station.animation_q.washer, lower) || station.home_q;
  const at = name => sampleQ(station.animation_q[name], upper) || station.home_q;
  const u = (clock - phase.start_s) / (phase.end_s - phase.start_s);
  const fraction = end => Math.min(u / end, 1);
  switch (phase.name) {
    case 'grasp': return blendQ(station.home_q, washer, fraction(.85));
    case 'transfer': return blendQ(washer, at('preinsert'), u);
    case 'sync_align': return at('preinsert');
    case 'insert': return blendQ(at('preinsert'), at('insert'), fraction(.72));
    case 'release': return at('insert');
    case 'retreat': return blendQ(at('insert'), at('retreat'), u);
    case 'unplug_follow': return blendQ(station.home_q, at('seated'), fraction(.85));
    case 'unplug': return blendQ(at('seated'), at('extracted'), u);
    case 'stow': return blendQ(at('extracted'), washer, u);
    case 'unplug_retreat': return blendQ(washer, station.home_q, u);
    case 'reset': return key === 'insert' ? blendQ(at('retreat'), station.home_q, u) : station.home_q;
    default: return station.home_q;
  }
}

let stationPoses = {};
function updateStationPoses() {
  const carriage = sample();
  stationPoses = {};
  for (const [key, station] of Object.entries(result.stations)) {
    const model = stationModels.get(station.robot);
    if (!model) continue;
    const active = activeStage(key);
    const frames = stationFrames(station, model, motionQ(key, station, active, carriage));
    stationPoses[key] = {active, frames, tool: frames.at(-1)};
  }
}

function attachedTool(index) {
  for (const [key, pose] of Object.entries(stationPoses)) {
    if (pose.active?.record.washer !== index + 1) continue;
    const name = pose.active.phase.name;
    const held = key === 'insert' ? ['transfer','sync_align','insert','release'] :
      ['unplug','stow'];
    if (held.includes(name)) return pose.tool;
  }
  return null;
}

// The clip on the visible washer top and the scheduled grasp share a datum.
window.dynamicWasherShift = () => result ? result.stations.insert.washer_xyz_m[0] - LINE.left + .26 : 0;
window.dynamicWasherTop = () => result?.geometry.washer_top_m;
window.dynamicSocketHeight = () => result?.geometry.socket_center_m;
window.dynamicDeckZ = () => result?.geometry.deck_z_m;

function drawCable(start, end, stowed) {
  const d = Math.hypot(...end.map((value, i) => value - start[i]));
  if (d < .001) return;
  const sag = stowed ? 0 : Math.min(.13, Math.max(.035, .19-.20*d));
  const bow = stowed ? .008 : .055;
  const control = [
    start, [start[0]-bow, start[1], start[2]-sag],
    [end[0]-bow, end[1]-.018, end[2]-sag], end,
  ];
  let last = start;
  const segments = stowed ? 6 : 16;
  for (let i=1;i<=segments;i++) {
    const t=i/segments, v=1-t;
    const point=start.map((_,j)=>v**3*control[0][j]+3*v*v*t*control[1][j]+
      3*v*t*t*control[2][j]+t**3*control[3][j]);
    tube(last,point,.0055,[.075,.095,.115]);
    last=point;
  }
}

window.dynamicDrawPlug = (index, washerFrame, panelFrame, cordExit) => {
  if (!result) return;
  const tool = attachedTool(index);
  const where = window.dynamicPlugWhere(index);
  const stowed = !tool && where !== 'socket';
  const upstream = result.stations.insert;
  const xyz = stowed ? upstream.washer_xyz_m : upstream.socket_xyz_m;
  const path = stowed ? washerFrame : panelFrame;
  const x = xyz[0] - LINE.left, y = xyz[1], z = xyz[2];
  const body = [.92,.66,.20], rubber = [.13,.17,.19], metal = [.74,.66,.42];
  let cordEnd;
  bind(cube);
  if (tool) {
    toolBox(tool,[0,0,.097],[.037,.034,.031],0,body);
    toolBox(tool,[0,0,.078],[.018,.018,.016],0,rubber);
    for (const [u,v,angle] of connectors.cn3.pins)
      toolBox(tool,[u,v,.115],[.0024,.006,.014],angle,metal);
    cordEnd = toolPoint(tool,[0,0,.072]);
  } else {
    const bodyX = stowed ? x : x-.017;
    const backX = bodyX-.025;
    localPart(path,bodyX,y,z,.041,.039,.025,body);
    localPart(path,backX,y,z,.017,.017,.017,rubber);
    if (stowed) for (const [u,v] of connectors.cn3.pins)
      localPart(path,bodyX+.024,y+u,z+v*.45,.012,.003,.004,metal);
    cordEnd = localPoint(path,backX-.009,y,z);
  }
  bind(cylinder);
  drawCable(cordExit,cordEnd,stowed);
  bind(cube);
};

function drawStationRobot(id, station) {
  const model = stationModels.get(station.robot);
  const pose = stationPoses[id];
  if (!model || !pose) return;
  bind(model.mesh);
  for (const [link, first, count, material] of model.parts) {
    const color = Array.isArray(material) ? material : material ? [.94,.96,.98] : [.46,.50,.55];
    if (pose.frames[link]) paint(pose.frames[link], color, first, count);
  }
  bind(cube);
  toolBox(pose.tool, [0,0,.049], [.048,.043,.039], 0, [.34,.40,.44]);
  const washer = pose.active?.record.washer;
  const closed = washer && attachedTool(washer - 1) === pose.tool;
  for (const side of [-1,1])
    toolBox(pose.tool, [side * (closed ? .015 : .025),0,.085], [.010,.023,.041], 0, [.76,.53,.28]);
}

const stationClouds = new Map();
const cloudColors = {insert: [.30,.70,1], unplug: [.85,.48,1]};
async function prepareCloud(id) {
  if (stationClouds.has(id)) return stationClouds.get(id);
  const loading = (async () => {
    const response = await fetch('analysis/' + encodeURIComponent(id) + '.json');
    if (!response.ok) throw Error('未找到 ' + id + ' 的点云');
    const data = await response.json();
    if (data.robot !== id || !Array.isArray(data.points_m)) throw Error('点云数据与机型不匹配');
    const vertices = new Float32Array(data.points_m.length * 6);
    data.points_m.forEach((point,index) => vertices.set([...point,0,0,1],index * 6));
    return {buffer: bindGeometry(vertices), count: data.points_m.length};
  })();
  stationClouds.set(id, loading);
  try {
    const cloud = await loading;
    stationClouds.set(id, cloud);
    return cloud;
  } catch (error) {
    stationClouds.delete(id);
    throw error;
  }
}

function cloudStations() {
  const scope = $('cloudScope').value;
  return scope === 'both' ? ['insert','unplug'] : scope ? [scope] : [];
}

function drawStationCloud(key, station) {
  if (!cloudStations().includes(key)) return;
  const cloud = stationClouds.get(station.robot);
  if (!cloud?.buffer) return;
  const [x,y,z] = station.mount;
  gl.depthMask(false);
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);
  const closeUp = !!window.dynamicViewCenter?.();
  gl.uniform1f(loc('opacity'),closeUp ? .22 : .07);
  gl.uniform1f(loc('pointSize'),closeUp ? 2 : 1);
  bind(cloud.buffer);
  paint(matrix(x,y+station.offset_m,z,1,1,1),cloudColors[key],0,cloud.count,gl.POINTS);
  gl.uniform1f(loc('opacity'),1);
  gl.uniform1f(loc('pointSize'),2);
  gl.disable(gl.BLEND);
  gl.depthMask(true);
}

function drawTaskSamples(ctx, key, station) {
  if (!$('showTaskPoints').checked) return;
  ctx.bind(ctx.cube);
  for (const [phase, points] of Object.entries(station.reach_samples || {})) {
    const color = colors[key][phase === 'washer' ? 0 : 1];
    for (const [x,y,z,ok] of points) {
      const size = ok ? .022 : .014;
      box(matrix(x,y+station.offset_m,z,size,size,size),ok ? color : [.58,.17,.18]);
    }
  }
}

let cloudRequest = 0;
async function refreshClouds() {
  const request = ++cloudRequest;
  const info = $('cloudInfo');
  const keys = cloudStations();
  if (!keys.length || !result) {
    info.textContent = '';
    draw();
    return;
  }
  info.textContent = '正在加载工作空间点云…';
  try {
    const clouds = await Promise.all(keys.map(key => prepareCloud(result.stations[key].robot)));
    if (cloudRequest !== request) return;
    info.textContent = keys.map((key,i) => (key === 'insert' ? '插入工位（蓝）' : '拔出工位（紫）') +
      ' ' + clouds[i].count.toLocaleString() + ' 点').join(' · ') + '。点云为机型离线采样。';
  } catch (error) {
    if (cloudRequest === request) info.textContent = error.message;
  }
  draw();
}
