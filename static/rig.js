import * as T from './vendor/three.js';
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
box(root,.87,.67,.044,0x152027,0,0,-.038);
box(root,.854,.654,.016,0x566772,0,0,-.008);
box(root,.85,.65,.002,0x40515c,0,0,-.001);
for(const i of [-1,1]){
  box(root,.008,.65,.003,steel,i*.418);
  box(root,.82,.006,.003,steel,0,i*.319);
  for(let j=-20;j<=20;j++){
    box(root,.0009,j%5===0?.014:.006,.0003,0xb2bcbf,j*.019,i*.298,.0003).castShadow=false;
  }
}
const holes=new T.InstancedMesh(new T.CircleGeometry(.0021,12),new T.MeshBasicMaterial({color:0x2a3842}),21*15);
root.add(holes);let h=0;
for(let i=-10;i<=10;i++)for(let j=-7;j<=7;j++)holes.setMatrixAt(h++,new T.Matrix4().makeTranslation(.038*i,.038*j,.00025));
const targets=[];
for(let i=0;i<3;i++){
  const x=.215*(i-1);
  cyl(root,.071,.001,0x354853,x,.006,.0003);
  ring(root,x,.006,.001,.071,.0011,0xa5b7bc);
  targets.push(ring(root,x,.006,.0012,.063,.002,amber));
  label(root,'ABC'[i],x,-.095,.001,.123,.032);
  for(let j=0;j<4;j++){
    const a=part(root,x,.006,0);a.rotation.z=j*Math.PI/2;
    box(a,.012,.0016,.0006,ivory,.071,0,.001);
  }
}
ring(root,0,-.205,.001,.065,.002,amber);
label(root,'OUT',0,-.206,.001,.081,.023,'#ffac77');
label(root,'Z / 01',-.306,.244,.001,.118,.024);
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
let overhead=false;
function resize(){
  const w=view.clientWidth,h=view.clientHeight;
  if(!w||!h)return;
  const s=Math.max(overhead?.407:.503,(overhead?.5:.59)*h/w);
  Object.assign(cam,{left:-s*w/h,right:s*w/h,top:s,bottom:-s});
  cam.position.set(overhead?0:-.45,overhead?2:1.96,overhead?.001:2);
  cam.lookAt(0,overhead?0:.16,overhead?0:-.03);cam.updateProjectionMatrix();
  renderer.setSize(w,h,false);renderer.render(scene,cam);
}
for(const id of ['above','side'])document.getElementById(id).onclick=()=>{
  overhead=id==='above';
  for(const b of document.querySelectorAll('.switch button'))b.classList.toggle('on',b.id===id);
  resize();
};
new ResizeObserver(resize).observe(view);
export function render(s){
  const q=s.frame;
  upper.rotation.z=q[0];lower.rotation.z=q[1];hand.rotation.z=q[2];hand.position.z=q[3];
  fingers[0].position.x=-q[4];fingers[1].position.x=q[5];
  samples.forEach(({p,cup,pack},i)=>{
    const j=6+7*i;p.position.set(...q.slice(j,j+3));p.quaternion.set(q[j+4],q[j+5],q[j+6],q[j+3]);
    cup.visible=s.config.shape==='cup';pack.visible=!cup.visible;
    targets[i].visible=s.focus===i;
  });
  renderer.render(scene,cam);
}
