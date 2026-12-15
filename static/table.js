import {T,world,pane,renderer,camera,box,cyl,group,ring,solid,cube,goal,draw} from './scene.js';
cube.visible=false;
const white=0xfffdfa;
const items=Array.from({length:6},()=>group(world));
const [cup,milk,bread,cookie,paper,book]=items;

function mat(text,x,y,w,h,fill,stroke,ink){
  const cv=document.createElement('canvas');
  cv.width=640;cv.height=Math.round(h/w*640);
  const ctx=cv.getContext('2d');
  ctx.scale(640/w,640/w);
  ctx.beginPath();ctx.roundRect(.003,.003,w-.006,h-.006,.023);
  ctx.fillStyle=fill;ctx.fill();ctx.lineWidth=.002;ctx.strokeStyle=stroke;ctx.stroke();
  ctx.resetTransform();
  ctx.fillStyle=ink;ctx.textAlign='center';ctx.font='bold '+Math.round(.023*640/w)+'px Microsoft YaHei, sans-serif';
  ctx.fillText(text,320,cv.height-.015*640/w);
  const map=new T.CanvasTexture(cv);map.colorSpace=T.SRGBColorSpace;
  const plane=new T.Mesh(new T.PlaneGeometry(w,h),new T.MeshBasicMaterial({map,transparent:true}));
  plane.position.set(x,y,.0003);world.add(plane);
}
mat('饮 品',-.265,.084,.226,.333,'#daecf1','#a2cbd6','#3b636c');
mat('食 品',0,.084,.226,.333,'#fff0d4','#e4c893','#88602b');
mat('日 用',.265,.084,.226,.333,'#ece5fa','#c7b7de','#6f588e');
mat('取 物 区',0,-.193,.332,.183,'#b9e9d7','#229b83','#156454');
for(const x of [-.273,.273])mat('暂 存',x,-.193,.164,.183,'#e3eae6','#c3d0cc','#6c8780');

cyl(cup,.025,.051,0x1877dc,0,0,0);
cyl(cup,.023,.001,white,0,0,.026);
cyl(cup,.019,.001,0x68ccff,0,0,.0266);
cyl(cup,.0253,.004,0x97dafa,0,0,-.014);
const handle=solid(cup,new T.TorusGeometry(.014,.0038,12,32),0x1679c7,0,.026,.002);
handle.rotation.y=Math.PI/2;

box(milk,.05,.056,.048,white,0,0,-.001);
box(milk,.051,.057,.026,0x11b9b4,0,0,-.006);
box(milk,.05,.056,.01,0x159997,0,0,.022);
cyl(milk,.009,.006,white,.008,0,.03);
box(milk,.014,.002,.014,white,0,-.029,-.005);

box(bread,.049,.055,.041,0xc26927,0,0,-.004);
for(let i=-1;i<=1;i++){
  const loaf=solid(bread,new T.SphereGeometry(.02,32,16),0xf5a238,0,i*.016,.013);
  loaf.scale.set(1.24,.64,.71);
}
box(bread,.013,.056,.002,0xffe5ae,0,0,.027);
box(bread,.013,.001,.05,0xffe5ae,0,-.028,0);

box(cookie,.05,.056,.05,0xee5156,0,0,0);
box(cookie,.051,.057,.005,0x9b243e,0,0,.02);
cyl(cookie,.019,.002,0xffc574,0,0,.026);
for(const [x,y] of [[.01,0],[-.005,.009],[-.006,-.008],[.005,-.01]])
  cyl(cookie,.003,.001,0x743a26,x,y,.027);
box(paper,.05,.056,.044,0x49bc7f,0,0,-.003);
box(paper,.05,.056,.006,0xb9efd5,0,0,.02);
box(paper,.035,.009,.002,0x157657,0,0,.024);
box(paper,.023,.005,.017,white,0,0,.031).rotation.x=.4;
for(const z of [-.013,.012]){
  box(book,.05,.056,.023,0x6647b7,0,0,z);
  box(book,.048,.055,.015,0xfff8e9,.002,0,z);
}
box(book,.008,.057,.05,0x432d88,-.022,0,0);
box(book,.027,.012,.001,0xe8ccff,.004,0,.0245);

const marker=group(world);
ring(marker,.049,.0035,0x0c8065,.001);
const focus=group(world);
ring(focus,.051,.0035,0xe69c1f,.001);
export function renderTable(data){
  const q=data.q;
  items.forEach((o,i)=>{
    const j=6+7*i;
    o.position.set(...q.slice(j,j+3));
    o.quaternion.set(q[j+4],q[j+5],q[j+6],q[j+3]);
  });
  marker.visible=focus.visible=data.plan.length>0;
  if(marker.visible){
    const [i,dest]=data.plan[0];
    marker.position.set(...data.coords[dest],.002);
    const {x,y}=items[i].position;focus.position.set(x,y,.002);
  }
  draw(q,[10,10],null);
}
export function onItem(fn){
  const ray=new T.Raycaster();
  renderer.domElement.onclick=e=>{
    const r=pane.getBoundingClientRect();
    ray.setFromCamera({x:2*(e.clientX-r.left)/r.width-1,y:1-2*(e.clientY-r.top)/r.height},camera);
    const hit=ray.intersectObjects(items)[0];
    if(hit)fn(items.indexOf(hit.object.parent));
  };
}
