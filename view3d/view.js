'use strict';
const byId=id=>document.getElementById(id);
const canvas=byId('scene'),ctx=canvas.getContext('2d');
const series={p:[],p_ff:[]};
let yaw=-0.26,pitch=0.46,zoom=1,playing=false,elapsed=0,last=null,drag=null;
const rows=()=>series[byId('mode').value];
function camera([x,y,z]){
  const side=Math.cos(yaw)*x+Math.sin(yaw)*z;
  const depth=-Math.sin(yaw)*x+Math.cos(yaw)*z;
  return [side,Math.cos(pitch)*y-Math.sin(pitch)*depth,Math.sin(pitch)*y+Math.cos(pitch)*depth];
}
function draw(row){
  const w=canvas.clientWidth,h=canvas.clientHeight,dpr=window.devicePixelRatio||1;
  if(canvas.width!==Math.round(w*dpr)||canvas.height!==Math.round(h*dpr)){
    canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);
  }
  ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);
  const faces=[];
  function box(x,y,z,a,b,c,colors){
    const verts=[];
    for(const dy of [-1,1]) for(const dz of [-1,1]) for(const dx of [-1,1])
      verts.push(camera([x+dx*a/2-20,y+dy*b/2-12,z+dz*c/2]));
    [[0,1,3,2],[4,5,7,6],[0,2,6,4],[1,3,7,5],[0,1,5,4],[2,3,7,6]].forEach((indices,i)=>{
      const points=indices.map(k=>verts[k]);
      faces.push({points,depth:points.reduce((s,p)=>s+p[2],0)/4,color:colors[[0,1,0,2,0,2][i]]});
    });
  }
  const steel=['#273e51','#506c80','#385568'],teal=['#2d847e','#8be3d3','#45afa3'];
  const gold=row.visible?['#a5783e','#f3d09a','#ddae65']:['#556170','#a3acb7','#788390'];
  const dark=['#162330','#233648','#192937'];
  const x=row.target_m*1000,t=row.tcp_m*1000;
  box(20,-3,0,155,4,65,steel);
  for(const z of [-18,18]) box(20,1,z,144,3,3,steel);
  for(let i=-45;i<=85;i+=5) box(i,-0.8,29,0.55,0.4,i%10===0?5:2,['#7d92a1','#7d92a1','#7d92a1']);
  box(x,10,-16,16,17,9,gold);
  for(const dx of [-3,3]) box(x+dx,11,-11.3,1.4,4,0.6,dark);
  box(t,7,18,18,10,9,teal);
  for(const dx of [-5,5]) box(t+dx,10,11,3,8,11,teal);
  box(t,10,6,8,8,8,steel);
  for(const dx of [-2,2]) box(t+dx,10,0.5,1.1,3,4,gold);
  for(const f of faces.sort((a,b)=>a.depth-b.depth)){
    ctx.beginPath();f.points.forEach(([x,y,z],i)=>{
      const k=zoom*Math.min(w/181,h/110)*250/(250-z);
      const u=w/2+x*k,v=h/2-y*k;
      if(i)ctx.lineTo(u,v);else ctx.moveTo(u,v);
    });ctx.closePath();ctx.fillStyle=f.color;ctx.fill();ctx.strokeStyle='#162632';ctx.lineWidth=.6;ctx.stroke();
  }
}
function refresh(){
  const data=rows();if(!data.length)return;
  let lo=0,hi=data.length-1;
  while(lo<hi){const mid=Math.ceil((lo+hi)/2);if(data[mid].time_s<=elapsed)lo=mid;else hi=mid-1;}
  const r=data[lo];draw(r);byId('seek').value=lo;
  byId('time').textContent=r.time_s.toFixed(2)+' s';
  byId('target').textContent=(1000*r.target_m).toFixed(1);
  byId('tcp').textContent=(1000*r.tcp_m).toFixed(1);
  byId('err').textContent=r.error_mm.toFixed(1);
  byId('state').textContent=(r.visible?'目标可见':'目标遮挡')+' · '+(r.active?'跟随中':'等待观测');
}
function playback(on){playing=on;last=null;byId('play').textContent=on?'暂停':'播放';}
function tick(ts){
  if(playing){if(last!==null)elapsed+=(ts-last)/1000*Number(byId('rate').value);
    const end=rows().at(-1).time_s;if(elapsed>=end){elapsed=end;playback(false);}
    last=ts;refresh();}
  requestAnimationFrame(tick);
}
byId('play').onclick=()=>{if(elapsed>=rows().at(-1).time_s)elapsed=0;playback(!playing);};
byId('seek').oninput=e=>{elapsed=rows()[+e.target.value].time_s;refresh();};
byId('mode').onchange=refresh;
canvas.onpointerdown=e=>{drag=[e.clientX,e.clientY];canvas.setPointerCapture(e.pointerId);};
canvas.onpointermove=e=>{if(!drag)return;yaw+=(e.clientX-drag[0])*.009;pitch=Math.min(1.35,Math.max(.05,pitch+(e.clientY-drag[1])*.009));drag=[e.clientX,e.clientY];refresh();};
canvas.onlostpointercapture=()=>{drag=null;};
canvas.addEventListener('wheel',e=>{e.preventDefault();zoom=Math.max(.6,Math.min(2,zoom*Math.exp(-e.deltaY*.001)));refresh();},{passive:false});
window.addEventListener('resize',refresh);
(async()=>{
 const resp=await fetch('simulation.csv',{cache:'no-store'});if(!resp.ok)throw Error('无法读取 simulation.csv');
 const [header,...lines]=(await resp.text()).trim().split(/\r?\n/);const keys=header.split(',');
 for(const line of lines){const cells=line.split(',');const mode=cells[keys.indexOf('mode')];
 const row=Object.fromEntries(keys.map((k,i)=>[k,Number(cells[i])]));series[mode].push(row);}
 if(!series.p.length||!series.p_ff.length)throw Error('缺少控制器轨迹');
 byId('seek').max=rows().length-1;byId('play').disabled=false;refresh();requestAnimationFrame(tick);
})().catch(e=>{byId('state').textContent=e.message;});
