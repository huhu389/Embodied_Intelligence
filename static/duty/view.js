import {dualView} from '../shared/rig.js';
const {T,cam,scene,view,root,renderer,box,cyl,part,pick,draw,base,right}=dualView(true);
const group=part(root,0,0,0);
const nodes=[],tags=[];
let az=-.23,el=.83,zoom=1,drag=null,state,signature;
const button=id=>document.getElementById(id);

function project(x,y,z,tag){
  const p=new T.Vector3(x,z,-y).project(cam);
  tag.style.left=(p.x+1)*50+'%';
  tag.style.top='calc('+(1-p.y)*50+'% - '+(tag.className==='tag'?Math.sin(el)*14:0)+'px)';
}
function label(text,cls){
  const tag=document.createElement('div');
  tag.className=cls;tag.textContent=text;
  view.append(tag);
  tags.push(tag);
  return tag;
}
function rebuild(s){
  group.traverse(n=>{if(n.isMesh){n.geometry.dispose();n.material.dispose()}});
  group.clear();nodes.length=0;
  tags.splice(0).forEach(tag=>tag.remove());
  for(const [id,o] of Object.entries(s.places)){
    const x=o.x/1000,y=o.y/1000,h=o.z/1000;
    const p=part(group,x,y,h);
    if(h)box(p,.246,.152,h,0x253844,0,0,-h/2);
    box(p,.246,.152,.001,0x54758a,0,0,.0002);
    box(p,.246,.005,.003,0x80d1d5,0,-.074,.001);
    for(const side of [-1,1]){
      box(p,.109,.126,.001,0x334b5a,side*.061,0,.001);
      box(p,.025,.002,.001,0x7ca0b5,side*.061,0,.002);
      box(p,.002,.025,.001,0x7ca0b5,side*.061,0,.002);
    }
    label(o.name+' · '+o.z,'place');
  }
  s.items.forEach((o,i)=>{
    const g=part(group,0,0,0),color=s.colors[o.color];
    if(o.shape==='cylinder')cyl(g,o.w/2000,o.h/1000,color);
    else for(const dimensions of o.parts){
      const [x,y,z,w,d,h]=dimensions.map(v=>v/1000);
      box(g,w,d,h,color,x,y,z);
    }
    // Printed bands and seal on the existing surface, with no extra contact bodies.
    const w=o.w/1000,d=o.d/1000,h=o.h/1000;
    if(o.shape==='cylinder'){
      cyl(g,w*.502,h*.12,0x243c50,0,0,h*.405);
      cyl(g,w*.39,.0004,0x243c50,0,0,h/2+.0002);
      cyl(g,w*.27,.0004,0xeaf2f6,0,0,h/2+.00045);
    }else if(o.shape==='box'){
      box(g,w*1.005,d*1.005,h*.06,0x263849,0,0,h*.29);
      box(g,w*.74,d*.36,.0003,0xe9eff2,0,d*.12,h/2+.0002);
      for(let k=0;k<9;k++)box(g,w*(k%3===0?.042:.023),d*.23,.0003,0x172836,w*(k-4)*.069,d*.12,h/2+.0004);
      box(g,w*.3,d*.04,.0004,0x223644,0,-d*.32,h/2+.0002);
    }
    g.traverse(node=>node.userData.item=i);
    nodes.push(g);
    label(o.name,'tag').style.borderColor=color;
  });
}
function render(){
  if(!state)return;
  const q=state.frame,stations=Object.values(state.places);
  nodes.forEach((g,i)=>{
    const j=12+7*i;
    if(drag?.i!==i)g.position.fromArray(q,j);
    g.quaternion.set(q[j+4],q[j+5],q[j+6],q[j+3]);
  });
  draw(q);
  stations.forEach((o,i)=>project(o.x/1000,(o.y-80)/1000,o.z/1000,tags[i]));
  nodes.forEach((g,i)=>{
    const {x,y,z}=g.position;
    project(x,y,z+state.items[i].h/2000+.006,tags[stations.length+i]);
  });
}
function resize(){
  const w=view.clientWidth,h=view.clientHeight;
  if(!h||!w)return;
  const s=Math.max(el>1.45?.42:.507,.685*h/w)/zoom;
  Object.assign(cam,{left:-s*w/h,right:s*w/h,top:s,bottom:-s});
  const centre=el>1.45?.12:.183;
  cam.position.set(2*Math.sin(az)*Math.cos(el),centre+2*Math.sin(el),2*Math.cos(az)*Math.cos(el));
  cam.lookAt(0,centre,0);
  cam.updateProjectionMatrix();
  renderer.setSize(w,h,false);
  render();
}
function camera(angle,elevation){
  az=angle;el=elevation;zoom=1;
  const above=el>1.45;
  for(const arm of [base,right])arm.traverse(n=>{
    if(!n.isMesh||n.material.map)return;
    n.material.transparent=above;n.material.opacity=above?.28:1;
    n.material.depthWrite=!above;n.material.needsUpdate=true;
  });
  button('above').classList.toggle('on',above);
  button('side').classList.toggle('on',!above);
  resize();
}
button('above').onclick=()=>camera(0,1.57);
button('side').onclick=()=>camera(-.23,.83);
button('tags').onclick=()=>button('tags').classList.toggle('on',!view.classList.toggle('off'));
button('tags').classList.add('on');
new ResizeObserver(resize).observe(view);
camera(az,el);
function ray(e){
  const r=view.getBoundingClientRect();
  pick.setFromCamera(new T.Vector2(2*(e.clientX-r.left)/r.width-1,1-2*(e.clientY-r.top)/r.height),cam);
  return pick.ray;
}
function hit(e,z){
  return ray(e).intersectPlane(new T.Plane(new T.Vector3(0,1,0),-z),new T.Vector3());
}
export function controls(edit,move){
  view.onwheel=e=>{
    e.preventDefault();zoom=T.MathUtils.clamp(zoom*Math.exp(-e.deltaY*.001),.6,3);resize();
  };
  view.onpointerdown=e=>{
    if(!state||drag||e.button!==0)return;
    ray(e);
    const i=(state.running||state.thinking||state.failed)?undefined:pick.intersectObjects(nodes,true)[0]?.object.userData.item;
    drag={i,x:e.clientX,y:e.clientY,az,el};
    if(i!==undefined){
      drag.p=nodes[i].position.clone();
      drag.anchor=hit(e,drag.p.z);
    }
    view.setPointerCapture(e.pointerId);
  };
  view.onpointermove=e=>{
    if(!drag)return;
    const dx=e.clientX-drag.x,dy=e.clientY-drag.y;
    if(!drag.moved&&Math.hypot(dx,dy)<4)return;
    drag.moved=true;
    if(drag.i===undefined){
      const elevation=T.MathUtils.clamp(drag.el+dy*.008,.14,1.57);
      if((elevation>1.45)!==(el>1.45))camera(az,elevation);
      az=drag.az-dx*.008;el=elevation;resize();
    }else{
      const v=hit(e,drag.p.z).sub(drag.anchor);
      nodes[drag.i].position.set(drag.p.x+v.x,drag.p.y-v.z,drag.p.z);render();
    }
  };
  view.onpointerup=e=>{
    if(!drag)return;
    const {i,moved}=drag;drag=null;
    if(i!==undefined){
      const {x,y}=nodes[i].position;
      if(moved)move(i,Math.round(x*1000),Math.round(y*1000));
      else edit(i);
      render();
    }
  };
  view.onpointercancel=()=>{drag=null;render()};
}
export function update(s){
  state=s;
  const key=JSON.stringify([s.scene,s.items]);
  if(signature!==key){rebuild(s);signature=key}
  render();
}
