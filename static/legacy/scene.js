import * as T from '../vendor/three.js';

const pane=document.querySelector('#viewport');
const service=pane.dataset.scene==='service';
const scene=new T.Scene(), camera=new T.OrthographicCamera(-1,1,1,-1,.01,8);
const renderer=new T.WebGLRenderer({antialias:true,alpha:true});
renderer.setPixelRatio(Math.min(2,devicePixelRatio));
renderer.shadowMap.enabled=true;
renderer.shadowMap.type=T.PCFSoftShadowMap;
pane.prepend(renderer.domElement);
const world=new T.Group();
world.rotation.x=-Math.PI/2;
scene.add(world);
const chalk=0xf5faf7, ink=0x243d41, gray=0x72908a, jade=0x109879;
function solid(parent,geom,color,x,y,z,metalness=.05){
  const mesh=new T.Mesh(geom,new T.MeshStandardMaterial({color,roughness:.58,metalness}));
  mesh.position.set(x,y,z); mesh.castShadow=true; mesh.receiveShadow=true;
  parent.add(mesh);return mesh;
}
function box(p,w,d,h,c,x,y,z){return solid(p,new T.BoxGeometry(w,d,h),c,x,y,z)}
function cyl(p,r,h,c,x,y,z){
  const geom=new T.CylinderGeometry(r,r,h,64);geom.rotateX(Math.PI/2);
  return solid(p,geom,c,x,y,z,.16);
}
function group(p,x=0,y=0,z=0){
  const obj=new T.Group();obj.position.set(x,y,z);p.add(obj);return obj;
}
function ring(p,r,w,color,z){
  const o=new T.Mesh(new T.RingGeometry(r-w,r,80),new T.MeshBasicMaterial({color,side:T.DoubleSide}));
  o.position.z=z;p.add(o);return o;
}
function line(p,points,color){
  const g=new T.BufferGeometry().setFromPoints(points.map(a=>new T.Vector3(...a)));
  const l=new T.Line(g,new T.LineBasicMaterial({color}));p.add(l);return l;
}
const light=new T.DirectionalLight(0xfff7e6,2.15);
light.position.set(-1,2,1.4);light.castShadow=true;
Object.assign(light.shadow.camera,{left:-.9,right:.9,top:.9,bottom:-.9,near:.2,far:5});
light.shadow.mapSize.set(2048,2048);light.shadow.bias=-.00018;light.shadow.normalBias=.0007;
scene.add(light,new T.HemisphereLight(0xffffff,0xc1d3d1,1.95));
box(world,9,9,.03,0xd6e3df,0,0,-.092);
box(world,.85,.65,.04,ink,0,0,-.056);
box(world,.85,.65,.036,0xeef4f2,0,0,-.018);
if(!service){
  for(let i=-7;i<=7;i++)line(world,[[i*.05,-.25,.0001],[i*.05,.25,.0001]],0xd3e0dc);
  for(let i=-5;i<=5;i++)line(world,[[-.35,i*.05,.0001],[.35,i*.05,.0001]],0xd3e0dc);
}
for(const s of [-1,1])for(const t of [-1,1]){
  cyl(world,.007,.002,gray,.396*s,.296*t,.001);
  line(world,[[.31*s,.26*t,.001],[.36*s,.26*t,.001],[.36*s,.21*t,.001]],gray);
}
const goal=group(world),cube=box(world,.05,.05,.05,0xff681c,0,0,0);
box(cube,.028,.006,.001,0xffc088,0,0,.025);
box(cube,.006,.028,.001,0xffc088,0,0,.025);
cyl(goal,.067,.001,0x86e6bd,0,0,.001);
ring(goal,.068,.004,0x04846a,.002);
ring(goal,.038,.0018,0x04846a,.002);
cyl(goal,.005,.001,jade,0,0,.002);
const base=group(world,0,.4);
cyl(base,.104,.045,ink,0,0,-.052);
cyl(base,.083,.02,gray,0,0,-.021);
cyl(base,.063,.26,chalk,0,0,.117);
cyl(base,.064,.021,jade,0,0,.224);
cyl(base,.058,.04,ink,0,0,.26);
const shoulder=group(base,0,0,.32), elbow=group(shoulder,.39,0,.06);
function beam(part,w,h){
  box(part,.39,w,h,chalk,.195,0,0);
  for(const x of [0,.39])cyl(part,w/2,h,chalk,x,0,0);
  box(part,.22,.002,.012,gray,.19,-w/2,0);
  cyl(part,w*.37,.012,ink,0,0,h/2);
  ring(part,w*.3,.003,0x60e2b5,h/2+.0065);
  for(let i=0;i<4;i++)box(part,.005,.035,.001,gray,.07+i*.012,0,h/2);
}
beam(shoulder,.105,.072);beam(elbow,.081,.053);
cyl(elbow,.044,.016,ink,0,0,-.03);
cyl(elbow,.037,.08,ink,.39,0,0);
const wrist=group(elbow,.39);
cyl(wrist,.014,.392,gray,0,0,.253);
cyl(wrist,.021,.026,ink,0,0,.449);
cyl(wrist,.032,.032,jade,0,0,.084);
box(wrist,.135,.053,.041,ink,0,0,.052);
box(wrist,.055,.003,.009,0x62e3bd,0,-.027,.052);
const fingers=[-1,1].map(s=>{
  const part=group(wrist);
  box(part,.012,.044,.061,chalk,0,0,.0075);
  box(part,.001,.04,.043,ink,-.006*s,0,0);
  return part;
});
const cursor=group(world);
ring(cursor,.033,.0024,0x0a5048,0);
for(let i=0;i<4;i++){
  const tick=group(cursor);tick.rotation.z=i*Math.PI/2;
  box(tick,.022,.003,.001,ink,.034,0,0).castShadow=false;
}
const laser=line(world,[[0,0,0],[0,0,1]],0x27ac93);
let top=false, last;
function resize(){
  const w=pane.clientWidth,h=pane.clientHeight;
  if(!w||!h)return;
  const s=Math.max(top ? .41 : service ? .528 : .53,(top ? .5 : .62)*h/w);
  Object.assign(camera,{left:-s*w/h,right:s*w/h,top:s,bottom:-s});
  camera.position.set(top ? 0 : service ? -.43 : -.68,top ? 2 : service ? 2.35 : 1.76,top ? .0001 : 1.85);
  camera.lookAt(0,top ? 0 : service ? .18 : .145,top ? 0 : -.025);
  camera.updateProjectionMatrix();renderer.setSize(w,h,false);
  renderer.render(scene,camera);
}
new ResizeObserver(resize).observe(pane);
for(const id of ['top','perspective'])document.getElementById(id).onclick=()=>{
  top=id==='top';
  for(const el of document.querySelectorAll('#view button'))el.classList.toggle('active',el.id===id);
  resize();
};
export function draw(q,dest,aim){
  last=q;
  shoulder.rotation.z=q[0];elbow.rotation.z=q[1];
  wrist.rotation.z=q[2];wrist.position.z=q[3];
  fingers[0].position.x=-q[4];fingers[1].position.x=q[5];
  cube.position.set(...q.slice(6,9));cube.quaternion.set(q[10],q[11],q[12],q[9]);
  goal.position.set(...dest,0);cursor.visible=!!aim;
  if(aim)cursor.position.set(...aim,Math.hypot(aim[0]-q[6],aim[1]-q[7])<.048 && q[8]<.055?.054:.004);
  const a=q[0],b=q[0]+q[1];
  laser.position.set(.39*(Math.cos(a)+Math.cos(b)),.4+.39*(Math.sin(a)+Math.sin(b)),0);
  laser.scale.z=Math.max(0,.38+q[3]);
  renderer.render(scene,camera);
}
export function pick(fn){
  const ray=new T.Raycaster();
  function choose(e){
    if(!last)return;
    const r=pane.getBoundingClientRect();
    ray.setFromCamera({x:2*(e.clientX-r.left)/r.width-1,y:1-2*(e.clientY-r.top)/r.height},camera);
    if(last[8]<.06 && ray.intersectObject(cube).length) return fn(last.slice(6,8));
    const v=ray.ray.intersectPlane(new T.Plane(new T.Vector3(0,1,0),0),new T.Vector3());
    if(v && Math.abs(v.x)<.42 && Math.abs(v.z)<.32){
      const p=[v.x,-v.z];
      fn(Math.hypot(p[0]-goal.position.x,p[1]-goal.position.y)<.027?goal.position.toArray().slice(0,2):p);
    }
  }
  renderer.domElement.onpointerdown=choose;
  renderer.domElement.onpointermove=e=>{if(e.buttons===1)choose(e)};
}
resize();
export {T,world,pane,renderer,camera,box,cyl,group,ring,solid,cube,goal};
