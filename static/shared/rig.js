import * as T from '../vendor/three.js';
const view=document.getElementById('view'), scene=new T.Scene();
const cam=new T.OrthographicCamera(-1,1,1,-1,.01,12);
const renderer=new T.WebGLRenderer({alpha:true,antialias:true});
renderer.shadowMap.enabled=true;
renderer.shadowMap.type=T.PCFSoftShadowMap;
renderer.setPixelRatio(Math.min(devicePixelRatio,2));
view.prepend(renderer.domElement);
const root=new T.Group();scene.add(root);root.rotation.x=-Math.PI/2;
const ivory=0xe0e4e1, graphite=0x29373e, steel=0xa0b1bb,amber=0xff7133;
const key=new T.DirectionalLight(0xfff3dd,2.4);
key.position.set(-1.1,2,1.15); key.castShadow=true;
Object.assign(key.shadow.camera,{left:-.82,right:.82,top:.82,bottom:-.82,near:.1,far:5});
key.shadow.mapSize.set(2048,2048);key.shadow.bias=-.00015;key.shadow.normalBias=.0005;
const rim=new T.DirectionalLight(0xadcfff,2.7);
rim.position.set(1,.7,-1.5);
scene.add(key,rim,new T.HemisphereLight(0xe6f0ff,0xb7b5a8,1.6));
function add(p,o,x=0,y=0,z=0){p.add(o);o.position.set(x,y,z);return o}
function part(p,x,y,z){return add(p,new T.Group(),x,y,z)}
function solid(p,g,c,x,y,z,metalness=.18){
  const mesh=new T.Mesh(g,new T.MeshStandardMaterial({color:c,roughness:.47,metalness}));
  mesh.castShadow=mesh.receiveShadow=true;
  return add(p,mesh,x,y,z);
}
function cyl(p,r,h,c,x=0,y=0,z=0){
  return solid(p,new T.CylinderGeometry(r,r,h,64).rotateX(Math.PI/2),c,x,y,z,c===steel?.55:.18);
}
function box(p,w,d,h,c,x=0,y=0,z=0){return solid(p,new T.BoxGeometry(w,d,h),c,x,y,z)}
function ring(p,x,y,z,r,w,color){
  return add(p,new T.Mesh(new T.RingGeometry(r-w,r,96),new T.MeshBasicMaterial({color})),x,y,z);
}
function cable(p,path,r,c){
  const curve=new T.CatmullRomCurve3(path.map(v=>new T.Vector3(...v)));
  solid(p,new T.TubeGeometry(curve,48,r,12,false),c);
}
function label(p,text,x,y,z,w,h,fill='#dfebed'){
  const cv=document.createElement('canvas');cv.width=512;cv.height=128;
  const ctx=cv.getContext('2d');ctx.textAlign='center';ctx.fillStyle=fill;
  ctx.font='bold 93px Consolas, monospace';ctx.fillText(text,256,96);
  const map=new T.CanvasTexture(cv);map.colorSpace=T.SRGBColorSpace;map.anisotropy=8;
  return add(p,new T.Mesh(new T.PlaneGeometry(w,h),new T.MeshBasicMaterial({map,transparent:true,depthWrite:false})),x,y,z);
}
const bench=part(root,0,0,0);
box(bench,.87,.67,.044,0x152027,0,0,-.038);
box(bench,.854,.654,.015,0x566772,0,0,-.0085);
box(bench,.85,.65,.002,0x40515c,0,0,-.001);
for(const i of [-1,1]){
  box(bench,.008,.65,.003,steel,i*.418);
  box(bench,.82,.006,.003,steel,0,i*.319);
  for(let j=-20;j<=20;j++){
    box(bench,.0009,j%5===0?.014:.006,.0003,0xb2bcbf,j*.019,i*.298,.0003).castShadow=false;
  }
}
const holes=new T.InstancedMesh(new T.CircleGeometry(.0021,12),new T.MeshBasicMaterial({color:0x2a3842}),21*15);
bench.add(holes);let h=0;
for(let i=-10;i<=10;i++)for(let j=-7;j<=7;j++)holes.setMatrixAt(h++,new T.Matrix4().makeTranslation(.038*i,.038*j,.00025));
const targets=[],pads=[],markers=[];
for(let i=0;i<3;i++){
  const x=0;
  const station=part(root,.215*(i-1),0,0);pads.push(station);
  cyl(station,.071,.001,0x354853,x,.006,.0003);
  ring(station,x,.006,.001,.071,.0011,0xa5b7bc);
  targets.push(ring(root,x,.006,.0012,.063,.002,amber));
  const tag=document.createElement('span');
  tag.className='senseTag';tag.textContent='ABC'[i];tag.dataset.track=i;
  view.appendChild(tag);markers.push(tag);
  for(let j=0;j<4;j++){
    const a=part(station,x,.006,0);a.rotation.z=j*Math.PI/2;
    box(a,.012,.0016,.0006,ivory,.071,0,.001);
  }
}
const outputRing=ring(root,0,-.205,.001,.065,.002,amber);
const outputText=label(root,'OUT',0,-.206,.002,.14,.041,'#ffac77');
label(bench,'Z / 01',-.306,.244,.001,.118,.024);
const base=part(root,0,.4,0);
box(base,.22,.21,.08,graphite,0,0,-.04);
cyl(base,.085,.03,steel,0,0,.01);
cyl(base,.074,.047,graphite,0,0,.045);
cyl(base,.059,.174,ivory,0,0,.15);
for(let i=0;i<7;i++)cyl(base,.062,.005,graphite,0,0,.18+.008*i);
cyl(base,.065,.009,amber,0,0,.235);
cyl(base,.055,.048,graphite,0,0,.26);
const upper=part(base,0,0,.32), lower=part(upper,.39,0,.06);
for(const [link,width,height] of [[upper,.109,.069],[lower,.082,.051]]){
  box(link,.39,width,height,ivory,.195);
  for(const x of [0,.39])cyl(link,width/2,height,ivory,x);
  for(const sign of [-1,1]){
    box(link,.20,.001,.012,graphite,.19,sign*width/2,.003);
    box(link,.031,.002,.012,amber,.11,sign*width/2,.003);
  }
  cyl(link,width*.39,.012,steel,0,0,height/2+.005);
  cyl(link,width*.33,.015,graphite,0,0,height/2+.007);
  for(let i=0;i<8;i++)cyl(link,.0025,.004,steel,width*.26*Math.cos(i*.785),width*.26*Math.sin(i*.785),height/2+.015);
  for(let i=0;i<7;i++)box(link,.003,.028,.001,graphite,.255+i*.008,0,height/2);
  label(link,'AXIS',.151,0,height/2+.0004,.089,.022,'#334450');
}
cable(upper,[[.04,.017,.032],[.08,.017,.075],[.2,.017,.084],[.29,.017,.075],[.35,.017,.04]],.008,graphite);
cyl(lower,.045,.015,graphite,0,0,-.031);
cyl(lower,.038,.085,graphite,.39);
cyl(lower,.039,.006,amber,.39,0,.032);
const hand=part(lower,.39,0,0);
cyl(hand,.012,.389,steel,0,0,.25);
cyl(hand,.019,.025,graphite,0,0,.45);
cyl(hand,.031,.031,steel,0,0,.084);
cyl(hand,.032,.008,amber,0,0,.078);
box(hand,.131,.054,.036,graphite,0,0,.053);
box(hand,.084,.001,.02,steel,0,-.027,.052);
const fingers=[-1,1].map(s=>{
  const p=part(hand,0,0,0);
  box(p,.012,.044,.06,ivory,0,0,.007);
  box(p,.002,.04,.041,graphite,-s*.006,0,0);
  return p;
});
const samples=[0,1,2].map(()=>{
  const p=part(root),cup=part(p),pack=part(p);
  cyl(cup,.025,.049,ivory);
  cyl(cup,.0253,.005,0x798b93,0,0,-.018);
  cyl(cup,.0255,.005,graphite,0,0,.022);
  cyl(cup,.023,.002,steel,0,0,.025);
  ring(cup,0,0,.0262,.019,.001,0x465463);
  box(pack,.05,.056,.047,ivory);
  box(pack,.051,.057,.006,graphite,0,0,.021);
  box(pack,.048,.054,.002,steel,0,0,.025);
  return {p,cup,pack};
});
// Rigid-body shapes and dimensions correspond to clutter.PROPS, in metres.
const sand=0xe3c696, rust=0xcc6a37, blue=0x387a89, pale=0xe7dfce;
const props=Array.from({length:8},()=>part(root));
{
  const [book,tape,tin,pen,pad,jar,eraser,pot]=props;
  box(book,.122,.084,.014,pale,0,0,0);
  for(const z of [-.0075,.0075])box(book,.123,.085,.002,blue,0,0,z);
  box(book,.008,.085,.017,graphite,-.058,0,0);
  box(book,.005,.085,.0013,0x203d51,.044,0,.009);
  label(book,'FIELD',-.01,.012,.009,.064,.016);
  for(let j=0;j<3;j++)box(book,.042,.001,.0003,pale,-.012,-.004-j*.005,.009);
  cyl(tape,.0335,.031,sand);ring(tape,0,0,.0158,.029,.009,pale);
  cyl(tape,.019,.001,graphite,0,0,.0156);
  box(tin,.086,.057,.041,0x748e96,0,0,-.001);
  box(tin,.087,.058,.008,0xb5c3c4,0,0,.018);
  box(tin,.027,.059,.002,blue,.014,0,.022);
  label(tin,'S-04',-.016,0,.023,.041,.012,'#162e36');
  box(pen,.12,.018,.017,ivory,0,0,0);
  box(pen,.035,.019,.018,rust,-.044,0,0);
  box(pen,.009,.019,.018,graphite,.057,0,0);
  box(pen,.042,.005,.002,steel,-.032,0,.01);
  box(pad,.068,.068,.021,0xe2b877,0,0,0);
  box(pad,.068,.068,.001,0xf3dd99,0,0,.0105);
  for(let i=0;i<4;i++)box(pad,.049,.0007,.0002,0xc5aa76,0,.014-i*.009,.0112);
  for(const [p,r,h,col] of [[jar,.0285,.081,0xad653c],[pot,.0245,.04,0x6b909e]]){
    cyl(p,r,h-.006,col,0,0,-.003);cyl(p,r+.0004,.012,graphite,0,0,h/2-.006);
    cyl(p,r+.0002,h*.45,pale,0,0,-.003);
    ring(p,0,0,h/2+.0002,r*.74,.001,steel);
  }
  box(eraser,.048,.028,.018,pale,0,0,0);
  box(eraser,.029,.0285,.0186,rust,.005,0,0);
}
const objects=[...samples.map(v=>v.p),...props];
objects.forEach((p,i)=>p.traverse(n=>n.userData.item=i));
const pick=new T.Raycaster();
const cue=ring(root,0,0,.002,.045,.002,0x87e0d4);cue.visible=false;
const arrow=new T.ArrowHelper(new T.Vector3(1,0,0),new T.Vector3(),.1,0xffac57,.017,.015);
root.add(arrow);arrow.visible=false;
export function preview(move){
  arrow.visible=!!move;
  if(move){
    arrow.position.set(...move.start,.105);
    arrow.setDirection(new T.Vector3(...move.direction,0));
    arrow.setLength(move.length+.012,.021,.019);
  }
  drawScene();
}
function drawScene(){
  renderer.render(scene,cam);
  for(const [i,el] of markers.entries()){
    const v=samples[i].p.getWorldPosition(new T.Vector3()).project(cam);
    el.style.left=(v.x+1)*50+'%';
    el.style.top=(1-v.y)*50+'%';
  }
}
let overhead=false,twin=null;
function resize(){
  if(twin?.custom)return;
  const w=view.clientWidth,h=view.clientHeight;
  if(!w||!h)return;
  const s=twin?Math.max(overhead?.381:.50,(overhead?.55:.72)*h/w):Math.max(overhead?.407:.503,(overhead?.5:.59)*h/w);
  Object.assign(cam,{left:-s*w/h,right:s*w/h,top:s,bottom:-s});
  cam.position.set(overhead||twin?0:-.45,overhead?2:1.96,overhead?.001:2);
  cam.lookAt(0,overhead?0:.16,overhead?0:-.03);cam.updateProjectionMatrix();
  renderer.setSize(w,h,false);drawScene();
}
for(const id of ['above','side'])document.getElementById(id).onclick=()=>{
  overhead=id==='above';
  for(const assembly of twin?[base,twin.base]:[base])assembly.traverse(node=>{
    if(!node.isMesh)return;
    const ink=!!node.material.map;
    node.material.transparent=overhead||ink;
    node.material.opacity=overhead?(twin&&node.userData.tool?.85:.23):1;
    node.material.depthWrite=!overhead&&!ink;
    node.castShadow=!overhead&&!ink;
    node.material.needsUpdate=true;
  });
  for(const b of document.querySelectorAll('.switch button'))b.classList.toggle('on',b.id===id);
  resize();
};
new ResizeObserver(resize).observe(view);
export function render(s){
  const q=s.frame;
  upper.rotation.z=q[0];lower.rotation.z=q[1];hand.rotation.z=q[2];hand.position.z=q[3];
  fingers[0].position.x=-q[4];fingers[1].position.x=q[5];
  const free=s.config.items>=0;
  objects.forEach((p,i)=>{
    p.visible=i<3+s.config.items||i<3;
    if(!p.visible)return;
    const j=6+7*i;p.position.set(...q.slice(j,j+3));p.quaternion.set(q[j+4],q[j+5],q[j+6],q[j+3]);
    if(i>=3)return;
    const {cup,pack}=samples[i];
    cup.visible=s.config.shape==='cup';pack.visible=!cup.visible;
    const {x,y}=p.position;
    pads[i].visible=!free;
    markers[i].classList.toggle('obstacle',!!s.blocked[i]);
    markers[i].classList.toggle('tracking',s.focus===i);
    targets[i].position.set(free?x:.215*(i-1),free?y:.006,.0012);
    targets[i].scale.setScalar(free?.66:1);
    targets[i].material.color.set(s.blocked[i]?0xfa7552:amber);
    targets[i].visible=s.focus===i||!!s.blocked[i];
  });
  drawScene();
}

// In the dual fixture both joint vectors and all object poses come from a
// single MuJoCo state. The trail buffers store measured wrist positions.
export function dualView(custom=false){
  base.position.x=-.26;
  const drops=[-.115,.115].map(x=>ring(root,x,-.205,.001,.049,.0015,0x93c2bf));
  const selected=ring(root,0,0,.002,.075,.003,amber);
  [upper,lower,hand,...fingers].forEach((node,k)=>node.name='joint'+k);
  hand.traverse(n=>n.userData.tool=true);
  const right=base.clone();
  right.position.x=.26;
  right.traverse(n=>{
    if(n.isMesh&&n.material.color.getHex()===amber){
      n.material=n.material.clone();n.material.color.setHex(0x46c9de);
    }
  });
  root.add(right);
  const [u,l,p,a,b]=[0,1,2,3,4].map(k=>right.getObjectByName('joint'+k));
  twin={base:right,custom};
  if(custom){
    [...objects,...pads,...targets,...drops,outputRing,outputText,selected].forEach(o=>o.visible=false);
    markers.forEach(el=>el.remove());
    return {T,cam,scene,view,root,renderer,box,cyl,part,pick,base,right,
    fixture(size,bases){
      bench.scale.set(size[0]/.425,size[1]/.325,1);
      [base,right].forEach((assembly,i)=>assembly.position.set(...bases[i],0));
      Object.assign(key.shadow.camera,{left:-1.28,right:1.28,top:1.28,bottom:-1.28});
      key.shadow.camera.updateProjectionMatrix();
    },draw(q){
      upper.rotation.z=q[0];lower.rotation.z=q[1];hand.rotation.z=q[2];hand.position.z=q[3];
      fingers[0].position.x=-q[4];fingers[1].position.x=q[5];
      u.rotation.z=q[6];l.rotation.z=q[7];p.rotation.z=q[8];p.position.z=q[9];
      a.position.x=-q[10];b.position.x=q[11];
      renderer.render(scene,cam);
    }};
  }
  const tools=[0xff934f,0x5bd6ea].map(color=>{
    const footprint=ring(root,0,0,.002,.022,.003,color);
    const zone=ring(root,0,0,.0015,.128,.002,color);
    const trail=new T.BufferGeometry();
    trail.setAttribute('position',new T.BufferAttribute(new Float32Array(3*3100),3));
    trail.setDrawRange(0,0);
    const line=new T.Line(trail,new T.LineBasicMaterial({color}));
    line.frustumCulled=false;root.add(line);
    return {footprint,zone,trail};
  });
  const surface=new T.Plane(new T.Vector3(0,1,0),0);
  document.getElementById('above').click();
  return {
    point(e){
      const r=view.getBoundingClientRect();
      pick.setFromCamera(new T.Vector2(2*(e.clientX-r.left)/r.width-1,1-2*(e.clientY-r.top)/r.height),cam);
      const v=pick.ray.intersectPlane(surface,new T.Vector3());
      return [v.x,-v.z];
    },
    gripUnder(e){
      const r=view.getBoundingClientRect();
      const distances=[hand,p].map(node=>{
        const v=node.getWorldPosition(new T.Vector3()).project(cam);
        return Math.hypot(e.clientX-r.left-(1+v.x)*r.width/2,e.clientY-r.top-(1-v.y)*r.height/2);
      });
      const nearest=distances[0]<distances[1]?0:1;
      return distances[nearest]<30?nearest:null;
    },
    draw(sample,zones,paths,task){
      outputRing.visible=outputText.visible=!!task?.config.shape;
      drops.forEach(o=>o.visible=outputRing.visible);
      const q=sample.frame;
      selected.visible=!!task?.config.item;
      if(selected.visible){
        const j=12+7*task.config.index;
        selected.position.set(q[j],q[j+1],.002);
      }
      u.rotation.z=q[6];l.rotation.z=q[7];p.rotation.z=q[8];p.position.z=q[9];
      a.position.x=-q[10];b.position.x=q[11];
      tools.forEach(({footprint,zone,trail},i)=>{
        footprint.position.set(...sample.hands[i].slice(0,2),.002);
        zone.position.set(...zones[i],.0015);
        const pos=trail.attributes.position;
        const n=Math.min(paths.length,pos.count);
        for(let k=0;k<n;k++)pos.setXYZ(k,...paths[k].hands[i].slice(0,3));
        pos.needsUpdate=true;trail.setDrawRange(0,n);
      });
      render({frame:q.slice(0,6).concat(q.slice(12)),config:{items:8,shape:task?.config.shape||'cup'},blocked:{},focus:task?.focus[0]});
    }
  };
}

// Ray cast only visible physical objects. The offset keeps the clicked point under the cursor.
export function enableDrag(canMove,send,canPick=()=>true){
  const names=['样本 A','样本 B','样本 C','笔记本','胶带','收纳盒','记号笔','便签','密封罐','橡皮','样品罐'];
  const surface=new T.Plane(new T.Vector3(0,1,0),0);
  let held=null;
  function point(e){
    const r=view.getBoundingClientRect();
    pick.setFromCamera(new T.Vector2(2*(e.clientX-r.left)/r.width-1,1-2*(e.clientY-r.top)/r.height),cam);
    const v=pick.ray.intersectPlane(surface,new T.Vector3());
    return [v.x,-v.z];
  }
  function hit(e){
    if(!canMove()||e.target.closest('button'))return;
    if(e.target.dataset.track!=null)return Number(e.target.dataset.track);
    point(e);
    for(const obj of objects.filter(p=>p.visible))obj.updateMatrixWorld();
    return pick.intersectObjects(objects.filter(p=>p.visible),true).find(h=>h.object.parent.visible)?.object.userData.item;
  }
  function update(e){
    const p=point(e);
    const pos=p.map((v,i)=>v-held.offset[i]);
    if(!held.moved&&Math.hypot(pos[0]-held.start[0],pos[1]-held.start[1])<.003)return;
    held.moved=true;
    held.xy=pos;
    cue.visible=true;
    cue.position.set(...pos,.002);
    document.getElementById('cam').textContent=names[held.index]+'　'+pos.map(v=>Math.round(v*1000)).join(', ')+' mm';
    renderer.render(scene,cam);
    send(held.index,pos,false);
  }
  view.addEventListener('pointerdown',e=>{
    if(held||e.button!==0)return;
    const i=hit(e);
    if(i==null||!canPick(i))return;
    e.preventDefault();
    const {x,y}=objects[i].position;
    const [a,b]=point(e);
    held={index:i,pointer:e.pointerId,offset:[a-x,b-y],start:[x,y]};
    view.setPointerCapture(e.pointerId);
    view.style.cursor='grabbing';
  });
  view.addEventListener('pointermove',e=>{
    if(!held)view.style.cursor=hit(e)!=null?'grab':'';
    else if(e.pointerId===held.pointer)update(e);
  });
  function end(e){
    if(!held||e.pointerId!==held.pointer)return;
    if(e.type==='pointerup')update(e);
    if(held.moved)send(held.index,held.xy,true);
    held=null;cue.visible=false;view.style.cursor='';
    document.getElementById('cam').textContent=twin?'双臂 · 自主操作':'SCARA　/　04 AXES';
    renderer.render(scene,cam);
  }
  for(const event of ['pointerup','pointercancel','lostpointercapture'])view.addEventListener(event,end);
}
