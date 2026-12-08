'use strict';
const el=id=>document.getElementById(id);
const armSelect=el('arm');
const armParam=new URL(location.href).searchParams.get('arm');
if([...armSelect.options].some(o=>o.value===armParam))armSelect.value=armParam;
const replayDir=armSelect.selectedOptions[0].dataset.replay;
armSelect.onchange=()=>{
 const url=new URL(location.href);url.searchParams.set('arm',armSelect.value);location.assign(url);
};
const canvas=el('scene'), gl=canvas.getContext('webgl',{antialias:true});
const program=gl && gl.createProgram();
function shader(type,source){
  const s=gl.createShader(type);gl.shaderSource(s,source);gl.compileShader(s);
  if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(s));
  gl.attachShader(program,s);
}
function bindGeometry(data){
  const buf=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,buf);
  gl.bufferData(gl.ARRAY_BUFFER,data,gl.STATIC_DRAW);return buf;
}
function bind(buf){
  gl.bindBuffer(gl.ARRAY_BUFFER,buf);
  ['pos','normal'].forEach((name,i)=>{
    const a=gl.getAttribLocation(program,name);gl.enableVertexAttribArray(a);
    gl.vertexAttribPointer(a,3,gl.FLOAT,false,24,i*12);
  });
}
let yaw=2.27,pitch=.36,zoom=1,drag,robot,cube,records,parts,idx=0,start=null;
const loc=name=>gl.getUniformLocation(program,name);
const matrix=(x,y,z,sx,sy,sz,a=0)=>[
 [sx,0,0,x],[0,sy*Math.cos(a),-sz*Math.sin(a),y],
 [0,sy*Math.sin(a),sz*Math.cos(a),z],[0,0,0,1]];
function paint(m,rgb,first,count,primitive=gl.TRIANGLES){
  gl.uniformMatrix4fv(loc('model'),false,new Float32Array(m[0].flatMap((_,i)=>m.map(row=>row[i]))));
  gl.uniform3fv(loc('color'),rgb);gl.drawArrays(primitive,first,count);
}
function box(m,color){paint(m,color,0,36);}
function unitCube(){
  const data=[];
  for(let axis=0;axis<3;axis++)for(const sign of [-1,1]){
    const n=[0,0,0];n[axis]=sign;
    for(const [a,b] of [[-1,-1],[1,-1],[1,1],[-1,-1],[1,1],[-1,1]]){
      const p=n.map(v=>v*.5);p[(axis+1)%3]=a*.5;p[(axis+2)%3]=b*.5;data.push(...p,...n);
    }
  }return new Float32Array(data);
}
// Local Z follows the insertion axis. Local X/Y are the face coordinates.
function toolBox(link,offset,size,twist,color){
 const c=Math.cos(twist),s=Math.sin(twist);
 const m=link.map(row=>row.slice());
 for(let i=0;i<3;i++){
   const [x,y,z,t]=link[i];
   m[i]=[(x*c+y*s)*size[0],(-x*s+y*c)*size[1],z*size[2],
         t+x*offset[0]+y*offset[1]+z*offset[2]];
 }
 box(m,color);
}
// A unit cylinder is aligned between its two endpoints for rollers, hubs and cord segments.
let cylinder;
function unitCylinder(){
 const out=[],segments=20;
 for(let i=0;i<segments;i++){
   const a=2*Math.PI*i/segments,b=2*Math.PI*(i+1)/segments;
   const ca=Math.cos(a),sa=Math.sin(a),cb=Math.cos(b),sb=Math.sin(b);
   for(const [x,y,z] of [[ca,sa,0],[cb,sb,0],[cb,sb,1],[ca,sa,0],[cb,sb,1],[ca,sa,1]])
     out.push(x,y,z,x,y,0);
   for(const end of [0,1]) for(const [x,y] of [[0,0],[ca,sa],[cb,sb]])out.push(x,y,end,0,0,end*2-1);
 }
 return new Float32Array(out);
}
function tube(a,b,r,color){
 const v=b.map((value,i)=>value-a[i]),len=Math.hypot(...v);
 if(len<1e-8)return;
 const n=v.map(x=>x/len);
 const ref=Math.abs(n[2])<.9?[0,0,1]:[0,1,0];
 const cross=(x,y)=>[x[1]*y[2]-x[2]*y[1],x[2]*y[0]-x[0]*y[2],x[0]*y[1]-x[1]*y[0]];
 const h=cross(ref,n),hl=Math.hypot(...h),u=h.map(x=>x/hl),w=cross(n,u);
 const m=v.map((x,i)=>[r*u[i],r*w[i],x,a[i]]);
 paint([...m,[0,0,0,1]],color,0,240);
}
function toolPoint(link,xyz){return link.slice(0,3).map(row=>
 row[3]+row[0]*xyz[0]+row[1]*xyz[1]+row[2]*xyz[2]);}
function hangingCord(exit,plug){
 let previous=exit;
 for(let i=1;i<=20;i++){
   const t=i/20;
   const point=exit.map((v,j)=>v+(plug[j]-v)*t);
   point[0]-=.085*Math.sin(Math.PI*t);
   point[2]-=.18*4*t*(1-t);
   tube(previous,point,.005,[.17,.19,.21]);
   previous=point;
 }
}
const LINE={left:1.04,radius:2.30,half:3.50,count:12,speed:.018};
const perimeter=4*LINE.half+2*Math.PI*LINE.radius;
const baseRate=LINE.speed*60;
let transportHistory=[{time:0,metres:0,rate:baseRate,running:true}];
function transportAt(time){
 const segment=transportHistory.findLast(s=>s.time<=time) || transportHistory[0];
 const metres=segment.metres+(segment.running?(time-segment.time)*segment.rate/60:0);
 return {...segment,metres};
}
function simulationTime(){return overview?lineTime:idx*.04;}
window.dynamicClock=()=>isMujoco()?playbackTime:simulationTime();
function changeTransport(rate,running){
 const time=simulationTime(),current=transportAt(time);
 transportHistory=transportHistory.filter(s=>s.time<time);
 transportHistory.push({time,metres:current.metres,rate,running});
 draw();
 if(window.dynamicMarkStale && !window.dynamicSuppressStale) window.dynamicMarkStale(running?'产线速度已改变':'输送已停止');
}
el('lineSpeed').onchange=e=>{
 const input=e.target,time=simulationTime(),current=transportAt(time);
 if(!input.value || !input.validity.valid){input.reportValidity();input.value=current.rate;return;}
 changeTransport(input.valueAsNumber,current.running);
};
el('transport').onclick=()=>{
 const state=transportAt(simulationTime());changeTransport(state.rate,!state.running);
};
const reachabilityScene = !!document.getElementById("settings");
let overview=reachabilityScene,lineTime=0;
if (reachabilityScene) pitch=.93;
// A stadium-shaped closed path, parametrized by arc length. The local y axis
// is tangent and the machine rear panel faces the outside of the loop.
function pathAt(s){
 const {left,radius:R,half:H}=LINE,straight=2*H,arc=Math.PI*R;
 s=((s%perimeter)+perimeter)%perimeter;
 if(s<straight)return [left,s-H,0];
 s-=straight;
 if(s<arc){const a=s/R;return [left+R*(1-Math.cos(a)),H+R*Math.sin(a),-a];}
 s-=arc;
 if(s<straight)return [left+2*R,H-s,-Math.PI];
 const a=(s-straight)/R;
 return [left+R*(1+Math.cos(a)),-H-R*Math.sin(a),-Math.PI-a];
}
function localPart(frame,x,y,z,w,d,h,color){
 const [cx,cy,a]=frame,c=Math.cos(a),s=Math.sin(a);
 box([[c*w,-s*d,0,cx+c*x-s*y],[s*w,c*d,0,cy+s*x+c*y],
      [0,0,h,z],[0,0,0,1]],color);
}
function localPoint([cx,cy,a],x,y,z){
 return [cx+Math.cos(a)*x-Math.sin(a)*y,cy+Math.sin(a)*x+Math.cos(a)*y,z];
}
function smoothCord(points, radius, color) {
 let last=points[0];
 for(let i=0;i<points.length-1;i++){
   const [a,b,c,d]=[points[Math.max(0,i-1)],points[i],points[i+1],
                    points[Math.min(points.length-1,i+2)]];
   for(let j=1;j<=4;j++){
     const t=j/4;
     const p=b.map((value,k)=>.5*(2*value+(-a[k]+c[k])*t+
       (2*a[k]-5*value+4*c[k]-d[k])*t*t+(-a[k]+3*value-3*c[k]+d[k])*t*t*t));
     tube(last,p,radius,color);
     last=p;
   }
 }
}
function drawWasher(frame,top,atStation,variant){
 const z = reachabilityScene ? (window.dynamicDeckZ?.() ?? top-.885) + .035 : top-.85;
 const heightScale = reachabilityScene ? (top-z)/.85 : 1;
 const enamel=variant%3===0?[.80,.83,.83]:variant%3===1?[.70,.76,.80]:[.83,.80,.76];
 const steel=[.44,.50,.53],dark=[.14,.18,.20],rubber=[.10,.12,.13];
 const part=(x,y,h,w,d,l,color)=>localPart(frame,x,y,z+h*heightScale,w,d,l*heightScale,color);
 const point=(x,y,h)=>localPoint(frame,x,y,z+h*heightScale);
 part(0,0,-.015,.64,.65,.03,steel);
 part(0,0,.425,.59,.60,.83,enamel);
 part(0,0,.843,.60,.606,.014,[.90,.92,.91]);
 // Service cover, stamped ribs, grommet, transport fasteners and hose clips.
 part(-.298,0,.405,.010,.54,.67,steel);
 for(const side of [-.21,.21])part(-.307,side,.405,.014,.014,.53,enamel);
 part(-.307,0,.425,.018,.27,.39,[.32,.37,.40]);
 for(const h of [.20,.60])for(const side of [-.19,.19])
   part(-.32,side,h,.02,.025,.025,dark);
 part(-.314,.16,.70,.024,.10,.060,dark);
 // Operator side with control fascia, drawer, display, door bezel and tinted glass.
 part(.299,0,.754,.015,.565,.12,[.73,.78,.79]);
 part(.310,-.18,.755,.012,.16,.071,enamel);
 part(.310,.14,.758,.013,.15,.051,dark);
 bind(cylinder);
 const disk=(x,y,h,length,r,color)=>tube(point(x,y,h),point(x+length,y,h),r,color);
 disk(.300,0,.405,.023,.217,dark);
 disk(.324,0,.405,.013,.202,[.65,.71,.72]);
 disk(.338,0,.405,.006,.173,[.12,.21,.25]);
 disk(.313,-.018,.755,.018,.029,steel);
 const cord=reachabilityScene
   ? [[.311,-.253,.62],[.324,-.24,.74],[.322,-.20,.85],[.285,-.13,.862],[.26,-.03,.862]]
   : [[-.324,.16,.70],[-.324,.19,.54],[-.324,.18,.35],
      [-.324,.12,.295],[-.324,.05,.33],[-.324,.025,.48],[-.324,.03,.64]];
 if (reachabilityScene) smoothCord(cord.map(p=>point(...p)),.0055,rubber);
 else for(let k=1;k<cord.length;k++)tube(point(...cord[k-1]),point(...cord[k]),.006,rubber);
 bind(cube);
 if (reachabilityScene) {
   const trayZ = top + .006;
   localPart(frame,.26,-.03,trayZ,.070,.106,.014,[.19,.28,.33]);
   for (const side of [-.045,.045])
     localPart(frame,.26,-.03+side,trayZ+.013,.071,.012,.026,[.48,.65,.71]);
 } else {
   for(const side of [.19,.03])part(-.328,side,.53,.013,.030,.013,[.79,.79,.72]);
   if(!atStation)part(-.329,.03,.655,.023,.03,.048,[.83,.74,.38]);
 }
 return point(...cord.at(-1));
}
 function mountedBox(m,offset,size,tilt,color){
   const base=m.map((row,i)=>[row[0],row[1],row[2],row[3]+row[0]*offset[0]+row[1]*offset[1]+row[2]*offset[2]]);
   const c=Math.cos(tilt),s=Math.sin(tilt);
   for(let i=0;i<3;i++){const [x,y,z]=base[i];base[i][0]=x*size[0];base[i][1]=(y*c+z*s)*size[1];base[i][2]=(-y*s+z*c)*size[2];}
   box(base,color);
 }
function socketHeight() {
 return reachabilityScene ? window.dynamicSocketHeight?.() ?? setup.height : setup.height;
}
function panelMount(frame,angle){
 const [x,y,z]=localPoint(frame,setup.face_x-LINE.left,0,socketHeight()+setup.length);
 const ca=Math.cos(frame[2]),sa=Math.sin(frame[2]),c=Math.cos(angle),s=Math.sin(angle);
 // Yaw around the loop, then swing about the carriage's local hinge.
 if(currentAxis==='x')return [[ca*c,-sa,-ca*s,x],[sa*c,ca,-sa*s,y],[s,0,c,z],[0,0,0,1]];
 return [[ca,-sa*c,sa*s,x],[sa,ca*c,-ca*s,y],[0,s,c,z],[0,0,0,1]];
}
// Face coordinates are lateral and vertical, in metres.
const connectors = {
 flat2:{plug:'两扁脚',socket:'双扁孔',offset:-.090,pins:[[-.007,0,0],[.007,0,0]]},
 cn3:{plug:'国标三扁脚',socket:'国标三孔',offset:0,pins:[[0,.013,0],[-.010,-.006,-.48],[.010,-.006,.48]]},
 eu2:{plug:'欧式双圆脚',socket:'欧式双圆孔',offset:.090,pins:[[-.0095,0,0],[.0095,0,0]]}
};
let currentSocket='cn3';
for(const [id,type] of Object.entries(connectors)){
 el('plugType').add(new Option(type.plug,id));
 el('socketType').add(new Option(type.socket,id));
}
el('plugType').value=el('socketType').value=currentSocket;
function drawPanel(frame,angle,visible,selected,socket=currentSocket,hingeOverride=null,plugSeated=false){
 const L=setup.length,hinge=hingeOverride||panelMount(frame,angle);
 const dark=[.055,.068,.071],ivory=[.91,.89,.83],metal=[.42,.51,.55];
 const piece=(offset,size,color,tilt=0)=>mountedBox(hinge,offset,size,tilt,color);
 const at=(x,y,z)=>toolPoint(hinge,[x,y,z]);
 const rail=setup.face_x+.095-LINE.left,railZ=socketHeight()+.22;
 localPart(frame,rail,0,railZ-.035,.095,.16,.048,metal);
 localPart(frame,rail-.044,0,railZ-.065,.126,.046,.026,metal);
 // Single swing axis carries a rigid crossbar and two mounting straps.
 piece([.012,0,0],[.029,.23,.023],[.83,.64,.34]);
 for(const side of [-.096,.096])piece([.018,side,-.064],[.014,.016,.119],metal);
 if (reachabilityScene) {
   piece([.030,0,-L],[.045,.326,.124],[.23,.32,.37]);
   piece([.003,0,-L],[.010,.311,.109],[.53,.62,.65]);
 } else {
 piece([.025,0,-L],[.037,.283,.097],visible?[.69,.75,.73]:[.48,.53,.53]);
 }

 for(const [id,type] of Object.entries(connectors)){
    if (reachabilityScene)
     piece([.001,type.offset,-L],[.008,.089,.093],selected && id===socket ? [.22,.92,.78] : [.21,.27,.30]);
    else if(selected && id===socket)
     piece([.005,type.offset,-L],[.009,.087,.085],[.06,.90,.70]);
   piece([reachabilityScene ? -.005 : .005,type.offset,-L],[.010,.081,.078],ivory);
   if(plugSeated && id===socket) piece([.03,type.offset,-L*.72],[.028,.034,.04],[.92,.76,.24]);
 }
 for(const [u,v,twist] of connectors.cn3.pins)
   piece([reachabilityScene ? -.011 : -.001,u,v-L],[.0024,.0035,.009],dark,twist);
 for(const [u] of connectors.flat2.pins)piece([reachabilityScene ? -.011 : -.001,connectors.flat2.offset+u,-L],[.0024,.003,.012],dark);
 bind(cylinder);
 const inset=reachabilityScene ? -.012 : 0;
 tube(at(inset,.090,-L),at(inset-.0015,.090,-L),.030,[.34,.38,.38]);
 tube(at(inset-.0017,.090,-L),at(inset-.0025,.090,-L),.026,ivory);
 for(const [u] of connectors.eu2.pins)tube(at(inset-.0026,.090+u,-L),at(inset-.0038,.090+u,-L),.0035,dark);
 bind(cube);
 for(const v of [-.024,.024])piece([-.003,.090,v-L],[.003,.008,.003],metal);
}
function drawLoop(row,tool,taskPoint){
 const top=row.washer_top_z,deck=reachabilityScene ? window.dynamicDeckZ?.() ?? top-.885 : top-.885;
 const washerShift=reachabilityScene ? window.dynamicWasherShift?.() || 0 : 0;
 const dyn=!taskPoint && window.dynamicLinePhase && window.dynamicLinePhase();
 const phase=taskPoint?taskPoint[1]:dyn?dyn.lowerY:transportAt(simulationTime()).metres-.10;
 const sections=200,step=perimeter/sections;
 const rail=setup.face_x+.095-LINE.left,railZ=socketHeight()+.22;
 for(let i=0;i<sections;i++){
   const f=pathAt((i+.5)*step);
   // Rail lengths scale with bend radius on the offset overhead loop.
   const onBend=Math.abs(Math.sin(f[2]))>1e-8;
   const railStep=step*(onBend?1-rail/LINE.radius:1);
   localPart(f,rail,0,railZ,.064,railStep*1.03,.055,[.89,.50,.16]);
   if(i%14===0){
     localPart(f,.60,0,(railZ+deck)/2,.043,.05,railZ-deck,[.42,.48,.50]);
     localPart(f,(rail+.60)/2,0,railZ,.60-rail,.05,.04,[.42,.48,.50]);
   }
   localPart(f,washerShift,0,deck-.026,.67,step*1.03,.05,[.16,.22,.25]);
   for(const side of [-.35,.35])
     localPart(f,washerShift+side,0,deck-.014,.025,step*1.35,.054,[.43,.49,.50]);
   if(i%8===0)localPart(f,washerShift,0,deck-.135,.40,.044,.23,[.32,.38,.42]);
 }
 for(let i=0;i<LINE.count;i++){
   const f=pathAt(LINE.half+phase+i*perimeter/LINE.count);
   const panelTravel=dyn?dyn.upperY:phase;
   const panel=pathAt(LINE.half+panelTravel+i*perimeter/LINE.count);
   const t=overview?lineTime:row.t;
    const mujocoHole=row.backend==='mujoco' && i===0 && row.hole;
    const angle=mujocoHole?0:taskPoint?0:Math.asin(amplitude*.001/setup.length)*Math.sin(2*Math.PI*setup.frequency*t+i*.53);
    const hingeOverride=mujocoHole?MujocoPlayback.panelHingeFromHole(row.hole,row.insertion_axis||[1,0,0],setup.length):null;
    const seq=(LINE.count-i)%LINE.count;
    const where=window.dynamicPlugWhere&&window.dynamicUsingCycle&&window.dynamicUsingCycle()
      ?window.dynamicPlugWhere(seq)
      :(!taskPoint && !overview && i===0?'gripper':'washer');
    const highlighted = reachabilityScene ? window.dynamicWasherSelected?.(seq) : i === 0;
    drawPanel(panel,angle,taskPoint || overview || i!==0 || row.visible,highlighted,taskPoint?'cn3':currentSocket,hingeOverride,!reachabilityScene && where==='socket');
    if (reachabilityScene && highlighted)
      localPart(f,-.33,0,top+.15,.05,.08,.28,[.25,.84,1]);
   const washerFrame = [...localPoint(f,washerShift,0,0).slice(0,2),f[2]+(reachabilityScene ? Math.PI : 0)];
   const exit=drawWasher(washerFrame,top,reachabilityScene || where!=='washer',i);
   if (reachabilityScene) window.dynamicDrawPlug?.(seq, f, panel, exit);
   if(where==='gripper' && tool){bind(cylinder);hangingCord(exit,toolPoint(tool,[0,-.013,.079]));bind(cube);}
 }
}

function productionLine(socketX,row,taskPoint){
 const cx=socketX+.33, deck=reachabilityScene ? window.dynamicDeckZ?.() ?? row.washer_top_z-.885 : row.washer_top_z-.885;
 const steel=[.38,.46,.49],back=[.28,.34,.37];
  drawLoop(row,row.links?.[7],taskPoint);
 const railX=socketX+.095,railZ=socketHeight()+.22;
 // Floor bays, anti-slip edging, signal tower and overhead task lights.
 box(matrix(3.15,0,deck-.26,8.35,13.55,.023),[.095,.15,.19]);
 for(const xEdge of [cx-.38,cx+.38]) box(matrix(xEdge,0,deck-.247,.009,1.8,.002),[.86,.68,.22]);
 for(let k=0;k<12;k++) box(matrix(cx-.35,-.73+k*.13,deck+.023,.025,.048,.009),[.92,.62,.18]);
 for(const side of [-.51,.51])box(matrix(railX+.01,side,railZ-.032,.019,.32,.007),[.66,.94,1]);
 box(matrix(cx+.58,.70,railZ+.044,.022,.022,.10),steel);
 for(let k=0;k<3;k++)box(matrix(cx+.58,.70,railZ+.08+k*.024,.033,.033,.020),
   [[.13,.91,.66],[.92,.59,.19],[.71,.23,.22]][k]);


}
let analysis;
const analysisBar=document.createElement('div');
analysisBar.className='toolbar';
analysisBar.hidden=true;
analysisBar.innerHTML=`<label><input type="checkbox" checked style="min-width:0"> 工作空间体素</label>
<label>任务姿态 <select id="taskPose" aria-label="任务姿态"><option value="">原有回放</option></select></label>
<output aria-live="polite"></output><small>蓝：已采样体素 · 绿：找到逆解 · 橙：本次未找到逆解。仅逐点筛查，不代表可连续插入。</small>`;
canvas.before(analysisBar);
const cloudToggle=analysisBar.querySelector('input'), poseSelect=analysisBar.querySelector('select');
const poseStatus=analysisBar.querySelector('output');
const replayControls=['layout','mode','play','seek','speed','axis','amplitude','lineSpeed','transport','plugType','socketType'];
cloudToggle.onchange=()=>draw();
poseSelect.onchange=()=>{
 const active=poseSelect.value!=='';
 if(active){start=null;el('play').textContent='播放';}
 for(const id of replayControls){const node=el(id); if(node) node.disabled=active;}
 el('stationStats').hidden=active || overview;
 draw();
};
function drawAnalysis(selected){
 if(!analysis)return;
 if(cloudToggle.checked){
    gl.depthMask(false);
    bind(analysis.cloud);
    paint(matrix(0,0,0,1,1,1),[.31,.58,.83],0,analysis.points_m.length,gl.POINTS);
    gl.depthMask(true);
 }
 bind(cube);
 for(const pose of analysis.poses){
    const size=pose===selected?.022:.012;
    box(matrix(...pose.point_m,size,size,size),pose.links?[.18,1,.51]:[1,.48,.16]);
 }
 poseStatus.textContent=selected
   ? `Y ${(selected.point_m[1]*1000).toFixed(0)} mm · ${selected.links
       ? `找到逆解 · ${ (selected.position_error_m*1000).toFixed(2) } mm / ${ (selected.orientation_error_rad*180/Math.PI).toFixed(2) }°`
       : '本次未找到逆解 · 不显示机械臂姿态'}`
   : `${analysis.poses_found}/${analysis.pose_count} 个任务点找到逆解 · 显示 ${analysis.points_m.length.toLocaleString()} / ${analysis.occupied_voxels.toLocaleString()} 个体素`;
}
function dynamicFrame(poseLocked){
 if(!window.dynamicOnFrame || !records || !setup) return;
 const row=records[el('mode').value][idx];
 const top=reachabilityScene ? window.dynamicWasherTop?.() ?? row.washer_top_z : row.washer_top_z;
 window.dynamicOnFrame({
  poseLocked, pathAt, localPart, bind, cube, gl, line:LINE,
  deckZ: reachabilityScene ? window.dynamicDeckZ?.() ?? top-.885 : top-.885, railZ: socketHeight()+.22,
 });
}
function draw(){
 if(!records)return;
 const rows=records[el('mode').value],selected=poseSelect.value===''?null:analysis.poses[Number(poseSelect.value)];
 const armPose=!selected && window.dynamicArmPose && window.dynamicArmPose();
 let r=selected?{...rows[idx],links:selected.links}:armPose&&armPose.links?{...rows[idx],links:armPose.links}:rows[idx],w=canvas.clientWidth,h=canvas.clientHeight;
 if (reachabilityScene && window.dynamicWasherTop?.() != null)
    r={...r,washer_top_z:window.dynamicWasherTop()};
 const mount=window.dynamicMount && window.dynamicMount();
 if(mount && r.links) r={...r,links:r.links.map(m=>m.map((row,i)=>i<3?[row[0],row[1],row[2],row[3]+mount[i]]:row.slice()))};
 const wide=overview && !selected;
 const d=Math.min(devicePixelRatio,2);
 if(canvas.width!==Math.round(w*d)||canvas.height!==Math.round(h*d)){canvas.width=Math.round(w*d);canvas.height=Math.round(h*d);}
 gl.viewport(0,0,canvas.width,canvas.height);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
 const focus=reachabilityScene && window.dynamicViewCenter?.();
 gl.uniform4f(loc('camera'),yaw,focus?.length ? .36 : pitch,zoom*(focus?.length ? .50 : wide ? .115 : .73),h/w);
 gl.uniform3fv(loc('focus'),focus || (wide?[3.1,0,-.14]:[.53,0,.10]));
 bind(robot);for(const [link,first,count,cover] of parts)
    if(r.links && !reachabilityScene)paint(r.links[link],Array.isArray(cover)?cover:(cover?[.94,.96,.98]:[.46,.50,.55]),first,count);
 bind(cube);
 if (!reachabilityScene) {
   box(matrix(0,0,-.024,.46,.48,.048),[.21,.29,.33]);
   const floorZ=r.washer_top_z-.885-.25;
   box(matrix(0,0,(floorZ-.048)/2,.32,.35,-.048-floorZ),[.32,.40,.43]);
 }
 const axis=currentAxis,L=setup.length;
 const limit=Math.asin(amplitude*.001/L);
 const mujocoFrame=r.backend==='mujoco';
 const angle=mujocoFrame?0:limit*Math.sin(2*Math.PI*setup.frequency*r.t);
 const drawnHole=mujocoFrame?MujocoPlayback.drawnHoleCenter(r.hole,r.insertion_axis||[1,0,0],L):null;
 if(mujocoFrame)transportHistory=[{time:0,metres:r.hole[1]+.10,rate:0,running:false}];
 const transport=transportAt(simulationTime());
 const hinge=panelMount([LINE.left,transport.metres-.10,0],angle);
 const actualRate=transport.running?transport.rate:0;
 el('transport').textContent=transport.running?'停止输送':'启动输送';
 if(document.activeElement!==el('lineSpeed'))el('lineSpeed').value=transport.rate;
 el('transportState').textContent='输送 '+actualRate.toFixed(2)+' m/min · '+(transport.metres).toFixed(2)+' m';
 const [x,y,z]=toolPoint(hinge,[0,connectors[currentSocket].offset,-L]);
  productionLine(setup.face_x,r,selected?.point_m);
  const tool=r.links?.[7];
 // RGI-inspired fixed grasp geometry fitted to this replay's 120 mm tool length.
  if(tool && !reachabilityScene){
  bind(cylinder);
 tube(toolPoint(tool,[0,0,0]),toolPoint(tool,[0,0,.035]),.030,[.29,.31,.34]);
 bind(cube);
 toolBox(tool,[0,0,.048],[.048,.042,.032],0,[.35,.38,.40]);
 for(const side of [-1,1])toolBox(tool,[side*.016,0,.076],[.008,.021,.037],0,[.66,.47,.29]);
  const plug=selected?'cn3':el('plugType').value;
  const usingCycle=window.dynamicUsingCycle&&window.dynamicUsingCycle();
  const holdPlug=usingCycle
    ?window.dynamicPlugWhere(window.dynamicActiveWasher?window.dynamicActiveWasher():0)==='gripper'
    :true;
  if(!wide && holdPlug){
   toolBox(tool,[0,0,.087],[.030,.034,.039],0,[.92,.76,.24]);
   if(plug==='eu2')bind(cylinder);
   for(const [u,v,twist] of connectors[plug].pins){
     if(plug==='eu2')tube(toolPoint(tool,[u,v,.106]),toolPoint(tool,[u,v,.120]),.0024,[.94,.76,.44]);
     else toolBox(tool,[u,v,.113],[.002,.007,.014],twist,[.94,.76,.44]);
   }
    bind(cube);
  }
  }
  drawAnalysis(selected);
  if(selected){
    el('pairing').textContent='名义国标三孔 · 固定姿态';
    el('offset').textContent='无摆动';
    el('transportState').textContent='任务点静态预览';
    el('time').textContent='非时间轨迹';
    dynamicFrame(true);
    return;
  }
  const plug=el('plugType').value;
 el('pairing').textContent=plug===currentSocket?'插头与孔型对应':'插头与孔型不同 · 仅跟随';
 el('offset').textContent=mujocoFrame?'面板倾摆仅作展示，本运行未驱动摆动':'摆动位移 '+(L*Math.sin(angle)*1000).toFixed(1)+' mm';
 el('separation').textContent='孔心高于机顶 '+((z-r.washer_top_z)*1000).toFixed(0)+' mm';
 el('gap').textContent='针尖至面板 '+((x-r.tcp[0])*1000).toFixed(0)+' mm';
 el('roll').textContent='摆长 '+(L*1000).toFixed(0)+' mm';
 el('time').textContent=(overview?lineTime:r.t).toFixed(2)+' s';
 if(mujocoFrame){
  el('error').textContent='插座 '+drawnHole.map(v=>(v*1000).toFixed(1)).join(', ')+' mm';
  el('gap').textContent='有效深度 '+(r.effective_depth_m*1000).toFixed(2)+' mm · 轴向力 '+r.force_n.toFixed(2)+' N';
  el('tilt').textContent='插入方向固定，未补面板倾摆';
  el('state').textContent=`MuJoCo 回放 · ${r.task_state} · ${overview?'整线总览':'局部视图'}`;
  el('time').textContent=playbackTime.toFixed(3)+' s';
 }else{
 el('error').textContent='横向误差 '+((y-r.tcp[1])*1000).toFixed(1)+' mm';
 el('tilt').textContent='插座倾角 '+(angle*180/Math.PI).toFixed(1)+'°';
 el('state').textContent=(Math.abs(transport.metres-(r.carrier_y+.10))>.0001?'机械臂按原速回放 · ':'')+(r.visible?'可见':'遮挡')+' · '+(r.active?'跟随中':'等待观测');
 }
 if(mujocoFrame){
  const span=rows[rows.length-1].t-rows[0].t;
  el('seek').max=1000000;
  el('seek').value=span?Math.round((playbackTime-rows[0].t)/span*1000000):0;
 }else el('seek').value=overview?Math.round((transport.metres%perimeter)/perimeter*10000):idx;
 dynamicFrame(false);
}
let playbackTime=0;
function isMujoco(){return el('mode').value==='mujoco' && records && records.mujoco;}
function syncMujoco(time){
 const frames=records.mujoco;
 playbackTime=Math.min(Math.max(time,frames[0].t),frames[frames.length-1].t);
 idx=MujocoPlayback.shownFrame(frames,playbackTime);
}
function tick(t){
 if(start!==null){
   const rows=records[el('mode').value];
   const speed=Number(el('speed').value);
   const clock=MujocoPlayback.clockAt(t,start,speed);
   if(isMujoco()){
    syncMujoco(clock);
    draw();
    if(playbackTime>=rows[rows.length-1].t-1e-9){start=null;el('play').textContent='重播';}
   }else{
   if(overview){lineTime=clock;idx=0;}else{idx=Math.min(rows.length-1,Math.floor(clock/.04));}
   draw();
   if(!overview && idx===rows.length-1){start=null;el('play').textContent='重播';}
   }
 }
 requestAnimationFrame(tick);
}
el('play').onclick=()=>{
 if(isMujoco()){
  const frames=records.mujoco;
  if(start===null){
   if(playbackTime>=frames[frames.length-1].t-1e-9)playbackTime=frames[0].t;
   start=MujocoPlayback.resumeStart(performance.now(),playbackTime,Number(el('speed').value));
   el('play').textContent='暂停';
  }else{start=null;el('play').textContent='播放';}
  return;
 }
 if(start===null){if(idx>=records.p.length-1)idx=0;start=performance.now()-(overview?lineTime:idx*.04)*1000/Number(el('speed').value);el('play').textContent='暂停';}else{start=null;el('play').textContent='播放';}
};
el('seek').oninput=e=>{
 if(isMujoco()){
  const frames=records.mujoco;
  syncMujoco(MujocoPlayback.timeFromSeek(e.target.value,1000000,frames[0].t,frames[frames.length-1].t));
  if(start!==null)start=MujocoPlayback.resumeStart(performance.now(),playbackTime,Number(el('speed').value));
  draw();
  return;
 }
 if(overview){
 const time=simulationTime(),current=transportAt(time);
 const metres=Number(e.target.value)/10000*perimeter;
 transportHistory=transportHistory.filter(s=>s.time<time);
 transportHistory.push({...current,time,metres});
 }else idx=Number(e.target.value);if(start!==null)start=performance.now()-(overview?lineTime:idx*.04)*1000/Number(el('speed').value);draw();};
el('layout').onchange=()=>{
 const prev=transportAt(simulationTime());
 const saved=playbackTime;
 transportHistory=[{time:0,metres:0,rate:prev.rate,running:prev.running}];
 overview=el('layout').value==='line';
 if(isMujoco()){
  syncMujoco(saved);
  if(start!==null)start=MujocoPlayback.resumeStart(performance.now(),playbackTime,Number(el('speed').value));
 }else{idx=0;lineTime=0;start=null;el('play').textContent='播放';}
 zoom=1;
 pitch=overview?.93:.36;el('speed').value=overview?'12':'1';
 if(!isMujoco())el('seek').max=overview?10000:records.p.length-1;
 el('stationStats').hidden=overview && !isMujoco();
 draw();
};
el('speed').onchange=()=>{if(start!==null)start=isMujoco()?MujocoPlayback.resumeStart(performance.now(),playbackTime,Number(el('speed').value)):performance.now()-(overview?lineTime:idx*.04)*1000/Number(el('speed').value);};
el('mode').onchange=draw;window.addEventListener('resize',draw);
canvas.onpointerdown=e=>{drag=[e.clientX,e.clientY];canvas.setPointerCapture(e.pointerId);};
canvas.onpointermove=e=>{if(!drag)return;yaw+=(e.clientX-drag[0])*.009;pitch=Math.max(.02,Math.min(1.48,pitch+(e.clientY-drag[1])*.008));drag=[e.clientX,e.clientY];draw();};
canvas.onlostpointercapture=()=>drag=null;
canvas.addEventListener('wheel',e=>{e.preventDefault();zoom=Math.max(.55,Math.min(3,zoom*Math.exp(-e.deltaY*.001)));draw();},{passive:false});
let setup,baseline,currentAxis='x',amplitude=0,requestId=0;
const lateralProfiles=new Map();
async function setSway(){
 if(!baseline)return;
 const id=++requestId, axis='x', value=0;
 let next=baseline;
 try{
   const socket=el('socketType').value;
   const prefix=socket==='cn3'?'':'target-'+socket;
   const suffix=axis==='y' && value>0?'lateral-'+value:'';
   const name=[prefix,suffix].filter(Boolean).join('-');
   if(name){
     if(!lateralProfiles.has(name)){
       el('loading').textContent='加载轨迹…';
       const response=await fetch(replayDir+name+'.json');
       if(!response.ok)throw Error('无法加载目标孔组轨迹');
       lateralProfiles.set(name,(await response.json()).frames);
     }
     next=lateralProfiles.get(name);
   }
   if(id!==requestId)return;
   currentSocket=socket;currentAxis=axis;amplitude=value;records=next;el('loading').textContent='';draw();
 }catch(e){if(id===requestId){el('loading').textContent=e.message;el('socketType').value=currentSocket;}}
}
el('plugType').onchange=draw;el('socketType').onchange=setSway;
(async()=>{
 if(!gl)throw Error('浏览器未启用 WebGL');
 shader(gl.VERTEX_SHADER,`attribute vec3 pos,normal;uniform mat4 model;uniform vec4 camera;uniform vec3 focus;uniform float pointSize;varying float light;
 void main(){vec3 v=(model*vec4(pos,1.)).xyz-focus;
 float a=camera.x,b=camera.y;float depth=v.x*cos(a)+v.y*sin(a);float side=v.y*cos(a)-v.x*sin(a);
 float up=v.z*cos(b)-depth*sin(b);float near=depth*cos(b)+v.z*sin(b);
  gl_Position=vec4(side*camera.z*1.40*camera.w,up*camera.z*1.40,-near*.065,1.);
  gl_PointSize=pointSize;
 light=.55+.45*max(0.,dot(normalize(mat3(model)*normal),normalize(vec3(.4,-.6,1.))));}`);
 shader(gl.FRAGMENT_SHADER,'precision mediump float;uniform vec3 color;uniform float opacity;varying float light;void main(){gl_FragColor=vec4(color*light,opacity);}');
 gl.linkProgram(program);if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program));
 gl.useProgram(program);gl.uniform1f(loc("opacity"),1);gl.uniform1f(loc("pointSize"),2);gl.enable(gl.DEPTH_TEST);gl.clearColor(.060,.105,.15,1);
 const [data,mesh]=await Promise.all([fetch(replayDir+'replay.json',{cache:'no-store'}).then(r=>r.json()),fetch(replayDir+'mesh.bin').then(r=>r.arrayBuffer())]);
 robot=bindGeometry(new Float32Array(mesh));cube=bindGeometry(unitCube());cylinder=bindGeometry(unitCylinder());parts=data.parts;setup=data;records=baseline=data.frames;
  el('seek').max=records.p.length-1;el('play').disabled=false;await setSway();
 if (reachabilityScene) return;
 try{
  const catalog=await (await fetch('runs/catalog.json',{cache:'no-store'})).json();
  for(const run of catalog.runs||[]){
   const option=new Option(run.label || `${run.scene} · ${run.task} · ${run.outcome}`,run.file);
   option.dataset.backend='mujoco';
   el('taskRun').add(option);
  }
 }catch(error){/* 没有导出的 MuJoCo 运行时保留运动学回放 */}
 el('taskRun').onchange=async()=>{
  const file=el('taskRun').value;
  if(!file){records=baseline;el('mode').value='p_ff';el('seek').max=records.p.length-1;idx=0;draw();return;}
  const run=await (await fetch('runs/'+file,{cache:'no-store'})).json();
  records={...baseline,mujoco:run.frames};
  if(![...el('mode').options].some(option=>option.value==='mujoco'))el('mode').add(new Option('MuJoCo 任务回放','mujoco'));
  el('mode').value='mujoco';idx=0;el('seek').max=run.frames.length-1;draw();
 };
 requestAnimationFrame(tick);
  try{
    const response=await fetch(`analysis/${armSelect.value}.json`,{cache:'no-store'});
    if(response.status===404)return;
    if(!response.ok)throw Error('工作空间请求失败');
    const result=await response.json();
    if(result.schema!==1 || result.robot!==armSelect.value)throw Error('工作空间与机械臂不匹配');
    const vertices=new Float32Array(result.points_m.length*6);
    result.points_m.forEach((p,i)=>vertices.set([...p,0,0,1],i*6));
    analysis={...result,cloud:bindGeometry(vertices)};
    result.poses.forEach((p,i)=>poseSelect.add(new Option(
      `${i+1} · Y ${(p.point_m[1]*1000).toFixed(0)} mm · ${p.links?'有解':'未找到解'}`,i)));
    analysisBar.hidden=false;
    if(result.poses.length && new URL(location.href).searchParams.get('analysis')==='1'){
      poseSelect.value='0';poseSelect.onchange();
    }else draw();
  }catch(error){el('loading').textContent=error.message;}
})().catch(e=>{el('state').textContent=e.message;});
