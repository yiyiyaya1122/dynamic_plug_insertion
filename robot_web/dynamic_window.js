'use strict';
// Dynamic work window on the existing line preview. Positions come from the
// Python report's track; this file does not integrate a second conveyor model.
const dynStyle=document.createElement('style');
dynStyle.textContent=`
details.dyn{margin:8px 0 4px;border:1px solid #3d5a6e;border-radius:12px;background:#122433;padding:0 14px 12px}
details.dyn summary{cursor:pointer;padding:12px 0;font-size:18px}
.dyn-grid{display:flex;flex-wrap:wrap;gap:10px 14px;align-items:end}
.dyn-grid label{display:flex;flex-direction:column;gap:4px;color:#a7bacd;font-size:14px}
.dyn-grid input,.dyn-grid select{min-width:0;width:7.2em}
.dyn-card{display:flex;flex-wrap:wrap;gap:12px 22px;align-items:baseline;margin:12px 0}
.dyn-card strong{font-size:28px}
.dyn-card .can_start{color:#7df0c2}.dyn-card .wait_to_enter{color:#e4ba70}
.dyn-card .window_missed{color:#f0a0a0}.dyn-card .insufficient_data{color:#f0a0a0}
.dyn-card .stale{color:#f0c27a}
.dyn-times{display:flex;gap:18px;flex-wrap:wrap}
.dyn-times b{display:block;color:#e8eef4;font-size:20px;font-variant-numeric:tabular-nums}
.dyn-time{margin-top:8px}
.dyn-row{position:relative;height:22px;margin:4px 0 4px 88px;background:#1b3144;border-radius:4px}
.dyn-row span{position:absolute;left:-88px;width:82px;text-align:right;color:#a7bacd;font-size:13px;line-height:22px}
.dyn-row i{position:absolute;top:3px;height:16px;border-radius:3px;min-width:2px}
.dyn-note{color:#a7bacd;font-size:13px;line-height:1.45}
.dyn h2{font-size:18px;margin:12px 0}
`;
document.head.append(dynStyle);

const panel=document.createElement('section');
panel.className='dyn';
panel.id='dynamicWindow';
panel.innerHTML=`<h2>作业窗口与安装布局</h2>
<div class="dyn-grid">
  <label>基座 X m <input id="dynMountX" type="number" step="0.01" value="0"></label>
  <label>基座 Y m <input id="dynMountY" type="number" step="0.01" value="0"></label>
  <label>基座 Z m <input id="dynMountZ" type="number" step="0.01" value="0"></label>
  <label>洗衣机编号 <input id="dynId" value="washer-3"></label>
  <label>下层编码器 m <input id="dynEncoder" type="number" step="0.01" value="0"></label>
  <label>光电偏移 m <input id="dynOffset" type="number" step="0.01" value="-0.20"></label>
  <label>上层相位差 m <input id="dynPhase" type="number" step="0.01" value="0"></label>
  <label>下层曲线 <select id="dynLowerMode"><option value="constant_velocity">匀速</option><option value="variable">变速</option><option value="stop_restart">停线再启动</option><option value="emergency_stop">急停</option><option value="static">静止</option></select></label>
  <label>下层速度 m/s <input id="dynLowerSpeed" type="number" step="0.01" value="0.05"></label>
  <label>上层曲线 <select id="dynUpperMode"><option value="constant_velocity">匀速</option><option value="variable">变速</option><option value="stop_restart">停线再启动</option><option value="emergency_stop">急停</option><option value="static">静止</option></select></label>
  <label>上层速度 m/s <input id="dynUpperSpeed" type="number" step="0.01" value="0.05"></label>
  <label><input id="dynShare" type="checkbox" checked style="width:auto"> 上下层共用曲线</label>
  <button id="dynPlay" type="button">播放十二台插完</button>
  <input id="dynSeek" type="range" min="0" max="1000" value="0" aria-label="全过程时间" style="width:14em">
  <button id="dynSubmit" type="button">按安装和线速重算</button>
  <button id="dynSchematic" type="button">加载 950 mm 示意图</button>
  <label>记录 <select id="dynRecord"></select></label>
</div>
<p class="dyn-note" id="dynSource"></p>
<div class="dyn-card" id="dynCard"></div>
<div class="dyn-times" id="dynLayout"></div>
<div class="dyn-times" id="dynTimes"></div>
<div class="dyn-time" id="dynTimeline"></div>
<p class="dyn-note" id="dynEvidence"></p>`;
document.getElementById('lead').after(panel);
const dynById=id=>document.getElementById(id);
const dynResults=document.createElement('div');
dynResults.className='dyn';
for(const id of ['dynSource','dynCard','dynLayout','dynTimes','dynTimeline','dynEvidence']) dynResults.append(dynById(id));
document.getElementById('scene').after(dynResults);

let dynRecords=[];
let dynIndex=0;
let apiUp=false;
let cycle=null;
let cycleTime=0;
let cyclePlaying=false;
let cycleStart=0;
const storeKey=()=>'dynamic-windows:'+dynById('arm').value;

function dynSave(){
 sessionStorage.setItem(storeKey(), JSON.stringify(dynRecords));
}
function dynLoad(){
 try{dynRecords=JSON.parse(sessionStorage.getItem(storeKey())||'[]');}catch(e){dynRecords=[];}
 if(!Array.isArray(dynRecords)) dynRecords=[];
}

function dynSample(track, time){
 if(!track || !track.length) return null;
 if(time<=track[0].t_s) return track[0];
 const last=track[track.length-1];
 if(time>=last.t_s) return last;
 let lo=0, hi=track.length-1;
 while(hi-lo>1){
  const mid=lo+((hi-lo)>>1);
  if(track[mid].t_s<=time) lo=mid; else hi=mid;
 }
 const a=track[lo], b=track[hi];
 const u=(time-a.t_s)/((b.t_s-a.t_s)||1);
 return {
  lower_y_m:a.lower_y_m+(b.lower_y_m-a.lower_y_m)*u,
  upper_y_m:a.upper_y_m+(b.upper_y_m-a.upper_y_m)*u,
 };
}
const pageClock=window.dynamicClock;
function dynClock(){return cycle?cycleTime:(pageClock?pageClock():0);}
window.dynamicClock=dynClock;
function cycleBeat(time){
 if(!cycle || !cycle.beats) return null;
 let chosen=cycle.beats[0]||null;
 for(const beat of cycle.beats) if(beat.t_s<=time+1e-9) chosen=beat;
 return chosen;
}
function cycleSample(time){
 if(!cycle || !cycle.track || !cycle.track.length) return null;
 const track=cycle.track.map(row=>({t_s:row.t_s, lower_y_m:row.line_y_m, upper_y_m:row.line_upper_y_m}));
 return dynSample(track, time);
}
function dynCurrent(){return dynRecords[dynIndex]||null;}

window.dynamicLinePhase=function(){
 if(dynById('mode').value==='mujoco') return null;
 if(dynById('taskPose') && dynById('taskPose').value!=='') return null;
 if(cycle){
  const row=cycleSample(cycleTime);
  if(!row) return null;
  return {lowerY:row.lower_y_m, upperY:row.upper_y_m};
 }
 const rec=dynCurrent();
 if(!rec || rec.stale || rec.report.verdict==='insufficient_data') return null;
 const row=dynSample(rec.report.track, dynClock());
 if(!row) return null;
 return {lowerY:row.lower_y_m, upperY:row.upper_y_m};
};
function washerBeats(index){
 const carrier=cycle&&cycle.carriers&&cycle.carriers[index];
 if(!carrier) return [];
 return (cycle.beats||[]).filter(beat=>beat.carrier_id===carrier.carrier_id);
}
window.dynamicUsingCycle=function(){
 return !!cycle && dynById('mode').value!=='mujoco' && !(dynById('taskPose')&&dynById('taskPose').value!=='');
};
window.dynamicActiveWasher=function(){
 const beat=cycleBeat(cycleTime);
 if(!beat||!cycle) return 0;
 const index=cycle.carriers.findIndex(item=>item.carrier_id===beat.carrier_id);
 return index<0?0:index;
};
window.dynamicPlugWhere=function(index){
 if(!cycle) return 'washer';
 const mine=washerBeats(index);
 const grasp=mine.find(beat=>beat.phase==='grasp');
 const release=mine.find(beat=>beat.phase==='release');
 if(!grasp || cycleTime<(grasp.until_s||grasp.t_s)) return 'washer';
 if(!release || cycleTime<(release.until_s||release.t_s)) return 'gripper';
 return 'socket';
};
window.dynamicArmPose=function(){
 if(!cycle || !cycle.arm || !cycle.arm.length) return null;
 let chosen=null;
 for(const frame of cycle.arm) if(frame.t_s<=cycleTime+1e-9) chosen=frame;
 return chosen;
};

function dynMount(){
 return ['dynMountX','dynMountY','dynMountZ'].map(id=>dynById(id).valueAsNumber||0);
}
window.dynamicMount=dynMount;
function dynLayoutText(report){
 const layout=report.layout;
 const zones=report.zones||{};
 const grasp=(layout&&layout.grasp_length_m!=null)?layout.grasp_length_m:((zones.grasp_m||[]).reduce((sum,item)=>sum+(item[1]-item[0]),0)||null);
 const insert=(layout&&layout.insert_length_m!=null)?layout.insert_length_m:((zones.insert_m||[]).reduce((sum,item)=>sum+(item[1]-item[0]),0)||null);
 const speed=layout?layout.speed_m_s:null;
 const graspTime=layout?layout.grasp_time_s:null;
 const margin=layout?layout.time_margin_s:null;
 const mount=(layout&&layout.mount_xyz_m)||dynMount();
 const mm=value=>value==null?'—':(value*1000).toFixed(0)+' mm';
 return `<label>基座安装<b>${mount.map(v=>(v*1000).toFixed(0)).join(', ')} mm</b></label>
  <label>抓取可达<b>${mm(grasp)}</b></label>
  <label>插入可达<b>${mm(insert)}</b></label>
  <label>线速可分配<b>${graspTime==null?'—':graspTime.toFixed(2)+' s'}${speed?` @ ${speed.toFixed(3)} m/s`:''}</b></label>
  <label>扣除任务后<b>${margin==null?'—':margin.toFixed(2)+' s'}</b></label>`;
}
function dynSeconds(value){
 return value==null || Number.isNaN(value)?'—':Number(value).toFixed(2)+' s';
}
function dynView(report, time){
 const intervals=report.start_intervals_s||[];
 const open=intervals.find(item=>item[0]<=time && time<=item[1]);
 const next=intervals.find(item=>item[0]>time);
 let verdict=report.verdict, label=report.verdict_label, latest=null, margin=null;
 if(report.verdict==='insufficient_data') return {verdict, label, latest, margin};
 if(open){verdict='can_start'; label='可启动'; latest=open[1]; margin=open[1]-time;}
 else if(next){verdict='wait_to_enter'; label='等待进入'; latest=next[1]; margin=next[1]-next[0];}
 else {verdict='window_missed'; label='窗口已错过'; latest=null;}
 return {verdict, label, latest, margin};
}
function dynRemaining(line, time){
 const windows=(line&&line.windows)||[];
 const inside=windows.find(window=>window.geometric_enter_s<=time && time<=window.leave_s);
 if(!inside) return {remaining:null, transit:line?line.zone_transit_s:null, bounded:false};
 return {remaining:inside.leave_s-time, transit:inside.zone_transit_s, bounded:inside.bounded_by_horizon};
}

let dynDirty=true;
function dynPaintStructure(){
 const select=dynById('dynRecord');
 const chosen=String(dynIndex);
 select.innerHTML='';
 dynRecords.forEach((rec,index)=>{
  select.add(new Option((rec.report.carrier_id||rec.report.event_id)+(rec.stale?' · 已过期':''), index));
 });
 if(dynRecords.length) select.value=chosen;
 const rec=dynCurrent();
 const timeline=dynById('dynTimeline');
 if(cycle && cycle.carriers){
  const end=Math.max(cycle.duration_s, 1);
  timeline.innerHTML=cycle.carriers.map((carrier,index)=>{
   const mine=(cycle.beats||[]).filter(beat=>beat.carrier_id===carrier.carrier_id);
   const grasp=mine.find(beat=>beat.phase==='grasp');
   const done=mine.find(beat=>beat.phase==='retreat')||mine.find(beat=>beat.phase==='reset');
   const start=grasp?grasp.t_s:carrier.trigger_s;
   const stop=done?(done.until_s||done.t_s):start+0.2;
   const color=carrier.verdict==='can_start'?'#3dbe8a':'#f0a0a0';
   return `<div class="dyn-row"><span>${index+1} ${carrier.carrier_id.replace('washer-','')}</span><i style="left:${start/end*100}%;width:${Math.max((stop-start)/end*100,0.4)}%;background:${color}"></i></div>`;
  }).join('')+`<p class="dyn-note">每条是一台从抓线到退出。光电在每台基准点经过同一光束时触发。</p>`;
  dynById('dynEvidence').textContent='';
  return;
 }
 if(!rec){
  timeline.innerHTML='';
  dynById('dynEvidence').textContent='';
  return;
 }
 const report=rec.report;
 const end=Math.max(8, report.predicted_retreat_s||0, report.arm_free_after_reset_s||0,
  ...((report.lower.windows||[]).map(window=>window.leave_s)),
  ...((report.upper.windows||[]).map(window=>window.leave_s)));
 const colors={grasp:'#3dbe8a', transfer:'#7eb6ff', sync_align:'#e4ba70', insert:'#f0a05a', release:'#d7d2c8', retreat:'#e07a7a', reset:'#8aa0b5'};
 const rows=[];
 function add(name, start, stop, color){
  if(start==null || stop==null || stop<start) return;
  rows.push(`<div class="dyn-row"><span>${name}</span><i style="left:${start/end*100}%;width:${Math.max((stop-start)/end*100,0.4)}%;background:${color}"></i></div>`);
 }
 (report.lower.windows||[]).forEach(window=>add('抓取窗', Math.max(0, window.enter_s), window.leave_s, '#1f6b4a'));
 (report.upper.windows||[]).forEach(window=>add('插入窗', Math.max(0, window.enter_s), window.leave_s, '#8a5a12'));
 (report.start_intervals_s||[]).forEach(interval=>add('可启动', interval[0], interval[1], '#d7fff1'));
 (report.plan||[]).forEach(phase=>add(phase.label, phase.start_s, phase.end_s, colors[phase.name]||'#9eb'));
 timeline.innerHTML=rows.join('')+`<p class="dyn-note">时间轴 0 s 是 ${report.carrier_id||'这条记录'} 的光电触发。播放或拖动时，倒计时用这条记录的播放时间。${report.resolution_note||''}</p>`;
 const evidence=report.evidence||{};
 dynById('dynEvidence').textContent=(rec.staleReason?rec.staleReason+'。':'')
  +`估算阶段：${(evidence.config_estimate||[]).join('、')||'无'}。`
  +`MuJoCo 记录：${(evidence.mujoco_run||[]).join('、')||'无'}。`
  +`MuJoCo 策略时长、记录里没有对应采样：${(evidence.mujoco_policy||[]).join('、')||'无'}。`
  +`连续逆解 ${report.checks?report.checks.continuous_ik:'—'}，速度限值 ${report.checks?report.checks.velocity_limits:'—'}，碰撞 ${report.checks?report.checks.collision:'—'}。`
  +(report.later_window?'预测范围内还有下一段可用窗口。':'');
}
function dynRender(){
 if(dynDirty){dynPaintStructure(); dynDirty=false;}
 const rec=dynCurrent();
 const card=dynById('dynCard'), times=dynById('dynTimes');
 if(!rec){
  dynById('dynSource').textContent=apiUp?'本地分析接口已连接。提交后刷新这一页的结果。':'未连接分析接口。可查看已生成的预计算结果；交互重算需要本机分析服务。';
  card.innerHTML=''; times.innerHTML=''; dynById('dynLayout').innerHTML='';
  return;
 }
 const report=rec.report;
 const time=dynClock();
 if(cycle){
  const beat=cycleBeat(time);
  const photo=beat && cycle.beats.find(item=>item.phase==='photo' && item.carrier_id===beat.carrier_id && time-item.t_s<0.4);
  const phaseLabel=photo && beat.phase!=='photo' && time<beat.t_s+0.4?'光电到位 · '+beat.label:(beat?beat.label:'光电到位');
  const index=Math.max(0, cycle.carriers.findIndex(item=>beat && item.carrier_id===beat.carrier_id));
  card.innerHTML=`<strong class="can_start">${phaseLabel}</strong>
   <span>第 ${index+1} / ${cycle.count||cycle.carriers.length} 台 ${beat?beat.carrier_id:''}</span>
   <span>${time.toFixed(2)} / ${cycle.duration_s.toFixed(2)} s</span>
   <span>${cycle.note||''}</span>`;
  dynById('dynLayout').innerHTML=dynLayoutText(cycle.carriers[0]);
  const eye=cycle.photoeye;
  times.innerHTML=`<label>光电光束 Y<b>${eye?eye.beam_y_m.toFixed(3)+' m':'—'}</b></label>
   <label>节距<b>${cycle.pitch_m.toFixed(2)} m</b></label>
   <label>下一台光电<b>${dynSeconds(cycle.second_photo_s)}</b></label>`;
  dynById('dynSource').textContent=(cycle.arm_note||'')+' 播放倍速用页面上的速度选择。';
  if(document.activeElement!==dynById('dynSeek')) dynById('dynSeek').value=Math.round(time/cycle.duration_s*1000);
  return;
 }
 const view=dynView(report, time);
 const stale=rec.stale;
 const lower=dynRemaining(report.lower, time);
 const margin=view.margin!=null?view.margin:(view.verdict==='window_missed' && lower.remaining!=null?lower.remaining-report.work_duration_s:null);
 const countdown=view.latest==null?'—':dynSeconds(view.latest-time);
 card.innerHTML=`<strong class="${stale?'stale':view.verdict}">${stale?'结果已过期':view.label}</strong>
  <span>数据来源 ${report.source_label||''}${report.geometry==='schematic'?' · 示意图区间':' · 任务姿态逆解区间'}</span>
  <span>最晚启动倒计时 <b>${stale?'—':countdown}</b></span>
  <span>预计安全退离 <b>${dynSeconds(report.predicted_retreat_s)}</b></span>
  <span>${report.limiting_label||''}</span>`;
 dynById('dynLayout').innerHTML=dynLayoutText(report);
 times.innerHTML=`<label>穿过作业区<b>${dynSeconds(lower.transit)}</b></label>
  <label>剩余穿越<b>${dynSeconds(lower.remaining)}${lower.bounded?' · 受预测范围限制':''}</b></label>
  <label>启动余量<b>${dynSeconds(margin)}</b></label>`;
 dynById('dynSource').textContent=`${report.carrier_id||''} · ${report.upper_carrier_id||'未配对'} · ${report.socket_type||''} · ${apiUp?'分析接口可用':'静态结果'}`;
}

function dynSelect(index){
 dynIndex=index;
 dynDirty=true;
 dynRender();
 if(typeof draw==='function') draw();
}
dynById('dynRecord').onchange=event=>dynSelect(Number(event.target.value));
for(const id of ['dynMountX','dynMountY','dynMountZ']){
 dynById(id).oninput=()=>{
  const rec=dynCurrent();
  if(rec && !rec.stale){rec.stale=true; rec.staleReason='安装位置已改，可达区间和姿态还是上一次的'; dynDirty=true;}
  cycle=null; cyclePlaying=false;
  dynById('dynPlay').textContent='播放十二台插完';
  if(typeof draw==='function') draw();
  dynRender();
 };
}

function dynRemember(report, request){
 const existing=dynRecords.findIndex(rec=>rec.report.event_id===report.event_id);
 const row={report, request, stale:false, staleReason:''};
 if(existing>=0){
  dynSelect(existing);
  dynById('dynSource').textContent='重复事件已忽略，保留第一次的结果';
  return;
 }
 dynRecords.push(row);
 dynSave();
 dynSelect(dynRecords.length-1);
}

async function dynPost(raw){
 const response=await fetch('/api/dynamic/analyze', {
  method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(raw),
 });
 const body=await response.json();
 if(!response.ok) throw Error(body.error||'分析失败');
 return body;
}

function dynFormRequest(){
 const share=dynById('dynShare').checked;
 const lower={mode:dynById('dynLowerMode').value, speed_m_s:dynById('dynLowerSpeed').valueAsNumber};
 const upper=share?{...lower}:{mode:dynById('dynUpperMode').value, speed_m_s:dynById('dynUpperSpeed').valueAsNumber};
 const id=dynById('dynId').value.trim();
 if(!id) throw Error('需要洗衣机编号');
 return {
  source:'simulated',
  event:{event_id:id, trigger_time_s:0, carrier_id:id},
  lower:{encoder_m:dynById('dynEncoder').valueAsNumber, photo_to_reference_m:dynById('dynOffset').valueAsNumber, motion:lower},
  upper:{carrier_id:'socket-'+id.replace(/^washer-/, ''), socket_type:'cn3', motion:upper},
  pairing:{mode:'phase_offset', phase_offset_m:dynById('dynPhase').valueAsNumber},
  robot:{model:dynById('arm').value, mount_xyz_m:dynMount(), free_at_s:0},
  now_s:0, horizon_s:30,
 };
}

dynById('dynSubmit').onclick=async()=>{
 try{
  const raw=dynFormRequest();
  if(!apiUp) throw Error('分析接口未连接');
  dynById('dynSubmit').disabled=true;
  dynRemember(await dynPost(raw), raw);
 }catch(error){dynById('dynSource').textContent=error.message;}
 finally{dynById('dynSubmit').disabled=false;}
};

dynById('dynSchematic').onclick=async()=>{
 try{
  const response=await fetch('dynamic/schematic.json', {cache:'no-store'});
  if(!response.ok) throw Error('没有示意图结果');
  const report=await response.json();
  dynRemember(report, null);
 }catch(error){dynById('dynSource').textContent=error.message;}
};

function dynRequestFrom(report, motion){
 const echo=report.echo||{};
 const raw={
  source:report.source||'simulated',
  event:{event_id:report.event_id, trigger_time_s:0, carrier_id:report.carrier_id},
  lower:{encoder_m:echo.encoder_m, photo_to_reference_m:echo.photo_to_reference_m, motion},
  upper:{carrier_id:report.upper_carrier_id, socket_type:report.socket_type, motion},
  pairing:{mode:echo.pairing_mode||'phase_offset', phase_offset_m:echo.phase_offset_m||0},
  robot:{model:dynById('arm').value, free_at_s:echo.free_at_s||0},
  now_s:0, horizon_s:echo.horizon_s||30,
 };
 if(echo.duration_only){raw.duration_only=true; raw.intervals_m=echo.intervals_m; raw.phases=echo.phases;}
 return raw;
}

window.dynamicMarkStale=async reason=>{
 const rec=dynCurrent();
 if(!rec) return;
 rec.stale=true;
 rec.staleReason=reason;
 dynDirty=true;
 dynRender();
 if(!apiUp || !rec.report.echo) return;
 const rate=Number(dynById('lineSpeed').value);
 const moving=dynById('transport').textContent.startsWith('停止');
 const motion=moving?{mode:'constant_velocity', speed_m_s:rate/60}:{mode:'static', speed_m_s:0};
 try{
  const report=await dynPost(dynRequestFrom(rec.report, motion));
  rec.report=report;
  rec.stale=false;
  rec.staleReason='';
  dynDirty=true;
  dynSave();
 }catch(error){rec.staleReason=reason+'。重算失败：'+error.message; dynDirty=true;}
 dynRender();
 if(typeof draw==='function') draw();
};

function dynDrawSpan(ctx, y0, y1, z, color, lateral){
 const span=y1-y0;
 const count=Math.max(1, Math.ceil(Math.abs(span)/0.08));
 ctx.bind(ctx.cube);
 for(let index=0; index<count; index++){
  const start=y0+span*index/count, stop=y0+span*(index+1)/count;
  const frame=ctx.pathAt(ctx.line.half+(start+stop)/2);
  ctx.localPart(frame, lateral, 0, z, 0.07, Math.abs(stop-start), 0.03, color);
 }
 const edge=ctx.pathAt(ctx.line.half+y1);
 ctx.localPart(edge, lateral, 0, z+0.08, 0.02, 0.02, 0.16, [0.92, 0.28, 0.24]);
}

function cycleFrame(now){
 if(!cyclePlaying || !cycle) return;
 const speed=Number(dynById('speed').value)||1;
 cycleTime=Math.min(cycle.duration_s, (now-cycleStart)/1000*speed);
 const beat=cycleBeat(cycleTime);
 const carrier=beat && cycle.carriers.find(item=>item.carrier_id===beat.carrier_id);
 const index=cycle.carriers.indexOf(carrier);
 if(index>=0 && index!==dynIndex){dynIndex=index; dynDirty=true;}
 if(typeof draw==='function') draw();
 if(cycleTime>=cycle.duration_s-1e-6){
  cyclePlaying=false;
  dynById('dynPlay').textContent='重播十二台';
  return;
 }
 requestAnimationFrame(cycleFrame);
}
function adoptCycle(data){
 cycle=data;
 cycleTime=0;
 cyclePlaying=false;
 dynRecords=(data.carriers||[]).map(report=>({report, request:null, stale:false, staleReason:''}));
 dynIndex=0;
 dynDirty=true;
 dynById('dynPlay').textContent='播放十二台插完';
 dynRender();
 if(typeof draw==='function') draw();
}
dynById('dynSeek').oninput=event=>{
 if(!cycle) return;
 cyclePlaying=false;
  dynById('dynPlay').textContent='播放十二台插完';
 cycleTime=Number(event.target.value)/1000*cycle.duration_s;
 dynDirty=true;
 if(typeof draw==='function') draw();
};
dynById('dynPlay').onclick=async()=>{
 if(cyclePlaying){cyclePlaying=false; dynById('dynPlay').textContent='继续全过程'; return;}
 const continuing=dynById('dynPlay').textContent==='继续全过程';
 try{
  if(apiUp && !continuing){
   dynById('dynPlay').disabled=true;
   adoptCycle(await dynPostCycle(dynFormRequest()));
  }else if(!cycle){
   const arm=dynById('arm').value;
   const file=arm==='flexiv_rizon4'?'dynamic/cycle_flexiv.json':'dynamic/cycle_schematic.json';
   const response=await fetch(file,{cache:'no-store'});
   if(!response.ok) throw Error('没有十二台插完的预计算结果');
   adoptCycle(await response.json());
  }
 }catch(error){dynById('dynSource').textContent=error.message; dynById('dynPlay').disabled=false; return;}
 finally{dynById('dynPlay').disabled=false;}
 if(!cycle || !cycle.duration_s) return;
 if(cycleTime>=cycle.duration_s-0.05) cycleTime=0;
 if(cycle.duration_s>60 && dynById('speed').value==='1') dynById('speed').value='30';
 else if(cycle.duration_s>20 && dynById('speed').value==='1') dynById('speed').value='12';
 cyclePlaying=true;
 cycleStart=performance.now()-cycleTime*1000/(Number(dynById('speed').value)||1);
 dynById('dynPlay').textContent='暂停全过程';
 requestAnimationFrame(cycleFrame);
};
async function dynPostCycle(raw){
 const response=await fetch('/api/dynamic/cycle', {
  method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(raw),
 });
 const body=await response.json();
 if(!response.ok) throw Error(body.error||'全过程计算失败');
 return body;
}
window.dynamicOnFrame=function(ctx){
 dynRender();
 const report=cycle?cycle.carriers[0]:(dynCurrent()&&dynCurrent().report);
 if(!report || ctx.poseLocked || report.verdict==='insufficient_data') return;
 if(!cycle && dynCurrent() && dynCurrent().stale) return;
 const zones=report.zones||{};
 (zones.grasp_m||[]).forEach(interval=>dynDrawSpan(ctx, interval[0], interval[1], ctx.deckZ+0.04, [0.25, 0.78, 0.48], 0));
 (zones.insert_m||[]).forEach(interval=>dynDrawSpan(ctx, interval[0], interval[1], ctx.railZ+0.05, [0.93, 0.62, 0.22], 0.02));
 if(dynById('mode').value==='mujoco') return;
 const row=cycle?cycleSample(cycleTime):dynSample(report.track, dynClock());
 if(!row) return;
 ctx.bind(ctx.cube);
 const beat=cycle?cycleBeat(cycleTime):null;
 const activeIndex=cycle&&beat?Math.max(0, cycle.carriers.findIndex(item=>item.carrier_id===beat.carrier_id)):0;
 const activeY=row.lower_y_m-activeIndex*(cycle?cycle.pitch_m:0);
 const activeUpper=row.upper_y_m-activeIndex*(cycle?cycle.pitch_m:0);
 ctx.localPart(ctx.pathAt(ctx.line.half+activeY), 0, 0, ctx.deckZ+0.2, 0.04, 0.04, 0.28, [0.45, 0.95, 1]);
 ctx.localPart(ctx.pathAt(ctx.line.half+activeUpper), 0.02, 0, ctx.railZ+0.16, 0.04, 0.04, 0.22, [0.98, 0.84, 0.35]);
 if(cycle && cycle.photoeye){
  const beam=cycle.photoeye.beam_y_m;
  const lit=(cycle.photoeye.triggers_s||[]).some(stamp=>Math.abs(cycleTime-stamp)<0.2);
  const frame=ctx.pathAt(ctx.line.half+beam);
  ctx.localPart(frame, -0.42, 0, ctx.deckZ+0.22, 0.03, 0.03, 0.4, lit?[1,.25,.2]:[.55,.12,.12]);
  ctx.localPart(frame, -0.2, 0, ctx.deckZ+0.35, 0.012, 0.012, 0.02, lit?[1,.45,.35]:[.7,.15,.15]);
 }
};

(async()=>{
 dynLoad();
 try{
  apiUp=(await (await fetch('/api/dynamic/health', {cache:'no-store'})).json()).ok===true;
 }catch(error){apiUp=false;}
 if(!dynRecords.length){
  const arm=dynById('arm').value;
  const file=arm==='flexiv_rizon4'?'dynamic/flexiv_rizon4.json':'dynamic/schematic.json';
  try{
   const response=await fetch(file, {cache:'no-store'});
   if(response.ok) dynRecords.push({report:await response.json(), request:null, stale:false, staleReason:''});
  }catch(error){/* 静态文件缺失时面板仍可提交 */}
 }
 if(dynRecords.length){dynIndex=0; dynDirty=true;}
 const cycleFile=dynById('arm').value==='flexiv_rizon4'?'dynamic/cycle_flexiv.json':'dynamic/cycle_schematic.json';
 try{
  const ready=await fetch(cycleFile,{cache:'no-store'});
  if(ready.ok) adoptCycle(await ready.json());
 }catch(error){/* 没有预计算的十二台过程时，播放按钮再向分析接口要 */}
 dynRender();
 if(typeof draw==='function') draw();
 const replayPlay=dynById('play');
 if(replayPlay) replayPlay.onclick=()=>dynById('dynPlay').click();
})();
