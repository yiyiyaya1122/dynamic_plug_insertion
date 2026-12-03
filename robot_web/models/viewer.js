const canvas = document.querySelector('canvas');
const status = document.querySelector('#position');
const gl = canvas.getContext('webgl', {antialias:true});
async function get(path) {
  const response=await fetch(path);
  if (!response.ok) throw Error('无法载入 '+path);
  return response;
}
function shader(type, source) {
  const shader=gl.createShader(type);
  gl.shaderSource(shader,source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader,gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader));
  return shader;
}
async function load(){
  if(!gl)throw Error('浏览器需要启用 WebGL');
  const program=gl.createProgram();
  gl.attachShader(program,shader(gl.VERTEX_SHADER,`
    attribute vec3 pos,normal;
    uniform mat4 model,view;
    varying float light;
    void main(){
      gl_Position=view*model*vec4(pos,1.);
      vec3 n=normalize(mat3(model)*normal);
      light=.55+.37*max(dot(n,normalize(vec3(.4,-.6,.8))),0.)+.12*max(-n.y,0.);
    }`));
  gl.attachShader(program,shader(gl.FRAGMENT_SHADER,`
    precision mediump float;uniform vec3 color;varying float light;
    void main(){gl_FragColor=vec4(color*light,1.);}`));
  gl.linkProgram(program);
  if(!gl.getProgramParameter(program,gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
  gl.useProgram(program);gl.enable(gl.DEPTH_TEST);
  const pos=gl.getAttribLocation(program,'pos'),normal=gl.getAttribLocation(program,'normal');
  const uniform=name=>gl.getUniformLocation(program,name);
  const viewLoc=uniform('view'),modelLoc=uniform('model'),colorLoc=uniform('color');
  gl.enableVertexAttribArray(pos);gl.enableVertexAttribArray(normal);
  const catalog=await (await get('catalog.json')).json();
  const select=document.querySelector('#model');
  for(const [id,model] of Object.entries(catalog))select.add(new Option(model.label,id));
  const requested=new URL(location.href).searchParams.get('arm');
  if(Object.hasOwn(catalog,requested))select.value=requested;
  select.onchange=()=>{
    const url=new URL(location.href);url.searchParams.set('arm',select.value);location.assign(url);
  };
  const model=catalog[select.value];
  document.querySelector('#download').hidden=select.value!=='dobot_pulsa7';
  const geometry=new Float32Array(await (await get(model.mesh)).arrayBuffer());
  const buffer=gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER,buffer);gl.bufferData(gl.ARRAY_BUFFER,geometry,gl.STATIC_DRAW);
  gl.vertexAttribPointer(pos,3,gl.FLOAT,false,24,0);gl.vertexAttribPointer(normal,3,gl.FLOAT,false,24,12);
  const joints=model.joints.map((spec,index)=>{
    const joint={...spec,origin:new DOMMatrix(spec.matrix),value:0};
    if(!joint.axis.length)return joint;
    const label=document.createElement('label');
    label.textContent='J'+(index+1);label.title=joint.name;
    const slider=document.createElement('input'),out=document.createElement('output');
    slider.type='range';slider.min=Math.ceil(spec.limits[0]*180/Math.PI-1e-6);
    slider.max=Math.floor(spec.limits[1]*180/Math.PI+1e-6);
    slider.value=0;out.value='0°';
    slider.oninput=()=>{joint.value=Number(slider.value);out.value=joint.value+'°';draw();};
    joint.reset=()=>{slider.value=0;joint.value=0;out.value='0°';};
    label.append(slider,out);document.querySelector('#joints').append(label);
    return joint;
  });
  let yaw=-35,elevation=12,zoom=1;
  function draw(){
    const w=canvas.clientWidth,h=canvas.clientHeight,dpr=Math.min(devicePixelRatio,2);
    if(canvas.width!==Math.round(w*dpr)||canvas.height!==Math.round(h*dpr)){
      canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);
    }
    gl.viewport(0,0,canvas.width,canvas.height);gl.clearColor(.09,.15,.19,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
    const scale=zoom*Math.min(1.20,1.20*w/h);
    const view=new DOMMatrix().scale(scale*h/w,scale,-.25).rotate(-90+elevation,0,0).rotate(0,0,yaw).translate(0,0,-.66);
    gl.uniformMatrix4fv(viewLoc,false,view.toFloat32Array());
    const frames=[new DOMMatrix()];
    for(const j of joints){
      const m=frames.at(-1).multiply(j.origin);
      if(j.axis.length)m.rotateAxisAngleSelf(...j.axis,j.value);
      frames.push(m);
    }
    for(const [link,first,count,material] of model.parts){
      const rgb=Array.isArray(material)?material:(material?[.94,.96,.98]:[.46,.50,.55]);
      gl.uniform3fv(colorLoc,rgb);gl.uniformMatrix4fv(modelLoc,false,frames[link].toFloat32Array());
      gl.drawArrays(gl.TRIANGLES,first,count);
    }
    const p=frames.at(-1);
    status.textContent='法兰原点（base，mm）  '+[p.m41,p.m42,p.m43].map(v=>Math.round(v*1000)).join(' / ');
  }
  document.querySelector('#reset').onclick=()=>{joints.forEach(j=>j.reset?.());draw();};
  canvas.onpointerdown=e=>canvas.setPointerCapture(e.pointerId);
  canvas.onpointermove=e=>{if(canvas.hasPointerCapture(e.pointerId)){yaw+=e.movementX*.5;elevation=Math.max(-85,Math.min(85,elevation+e.movementY*.5));draw();}};
  canvas.addEventListener('wheel',e=>{e.preventDefault();zoom=Math.max(.6,Math.min(3,zoom*Math.exp(-e.deltaY*.001)));draw();},{passive:false});
  window.addEventListener('resize',draw);draw();
}
load().catch(error=>{status.textContent=error.message;});
