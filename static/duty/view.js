import {equipmentMesh} from './gear-models.js';
import {dualView} from '../shared/rig.js';
const {T,cam,scene,view,root,renderer,box,cyl,part,pick,draw,base,right,fixture}=dualView(true);
const group=part(root,0,0,0);
const nodes=[],tags=[];
const intake=!!document.getElementById('manifest');
const gear=!!document.getElementById('gear');
const initial= gear ? [-.18,.8] : intake ? [-.08,1.03] : [-.23,.83];
let [az,el]=initial;
let zoom=1,drag=null,state,signature;
let focus=null,rackFocus=false;
const button=id=>document.getElementById(id);

function project(x,y,z,tag){
  const p=new T.Vector3(x,z,-y).project(cam);
  tag.style.left=(p.x+1)*50+'%';
  tag.style.top='calc('+(1-p.y)*50+'% - '+(!gear&&tag.className==='tag'?Math.sin(el)*14:0)+'px)';
  return [(p.x+1)*view.clientWidth/2,(1-p.y)*view.clientHeight/2];
}
function label(text,cls){
  const tag=document.createElement('div');
  tag.className=cls;tag.textContent=text;
  view.append(tag);
  tags.push(tag);
  return tag;
}
function rebuild(s){
  group.traverse(n=>{if(n.isMesh){n.geometry.dispose();n.material.map?.dispose();n.material.dispose()}});
  group.clear();nodes.length=0;
  tags.splice(0).forEach(tag=>tag.remove());
  if(gear){
    fixture(s.table,s.bases);
    s.covers.forEach((o,i)=>{
      const block=box(group,o.w/1000,o.d/1000,o.h/1000,0xefa535,0,0,0);
      block.name='cover'+i;
    });
    for(const [i,[x,y]] of s.bases.entries()){
      const tint=i===0?0xe5a675:0x6cdacf;
      const zone=part(group,x,y,.0005);
      for(const r of [.16,.282]){
        const annulus=new T.Mesh(new T.RingGeometry(r-.001,r+.001,120),
          new T.MeshBasicMaterial({color:tint,opacity:.57,transparent:true}));
        zone.add(annulus);
      }
      for(let a=0;a<Math.PI*2;a+=Math.PI/4){
        const mark=box(zone,.027,.004,.0006,tint,.282*Math.cos(a),.282*Math.sin(a),.0005);
        mark.rotation.z=a;
      }
    }
  }
  for(const [id,o] of Object.entries(s.places)){
    const x=o.x/1000,y=o.y/1000,h=o.z/1000;
    const p=part(group,x,y,h);
    if(h&&!gear)box(p,.246,.152,h,0x253844,0,0,-h/2);
    if(s.stage&&id==='H'){
      box(p,.246,.152,.002,0xc0ccd3,0,0,.0002);
      box(p,.153,.114,.002,0x8aa4b7,0,0,.001);
      box(p,.145,.106,.001,0xc1d1da,0,0,.002);
      box(p,.171,.005,.045,0x12252c,0,-.077,-.044);
      box(p,.08,.002,.02,0x4cc8bf,-.024,-.08,-.044);
      for(let j=0;j<3;j++)box(p,.009,.002,.011,0xcddbe0,.038+j*.014,-.08,-.044);
      label(o.name+' · '+o.z,'place');
      continue;
    }
    if(gear){
      const tone={A:0xa8c0ce,B:0xe78a65,C:0x67bdee,D:0xc1abf2,OUT:0x60dbbd}[id==="OUT"?id:id[0]];
      if(id==='OUT'){
        box(p,.308,.121,.001,0x203748,0,0,.0005);
        for(const x of [-.09,.09])box(p,.116,.004,.001,tone,x,-.055,.001);
      }else{
        const tray=part(p,0,0,o.upper/1000-h);
        tray.name='tray'+id;
        box(p,.112,.128,h,0x192d39,0,0,-h/2);
        box(p,.112,.004,.006,tone,0,-.063,-.005);
        // Keep slide guides on the outer edge of the table, clear of the aisle.
        const edge=Math.sign(y)*.069;
        for(const x of [-.051,.051])box(p,.008,.009,.11,0x859bab,x,edge,.042);
        box(p,.282,.009,.011,0x526d7b,o.shift/2000,edge,.092);
        const plate=box(tray,.112,.128,.006,0x92b2c8,0,0,-.003);
        Object.assign(plate.material,{transparent:true,opacity:.54,depthWrite:false});
        plate.castShadow=false;
        for(const y of [-.062,.062])box(tray,.112,.005,.006,tone,0,y,-.003);
        for(const x of [-.054,.054])box(tray,.004,.12,.006,0x486576,x,0,-.003);
      }
      label(o.name,'place');
      continue;
    }
    box(p,.246,.152,.001,0x54758a,0,0,.0002);
    box(p,.246,.005,.003,s.stage&&id==='R'?0xffa14f:0x80d1d5,0,-.074,.001);
    for(const side of [-1,1]){
      box(p,.109,.126,.001,0x334b5a,side*.061,0,.001);
      box(p,.025,.002,.001,0x7ca0b5,side*.061,0,.002);
      box(p,.002,.025,.001,0x7ca0b5,side*.061,0,.002);
    }
    label(o.name+' · '+o.z,'place');
  }
  s.items.forEach((o,i)=>{
    const g=part(group,0,0,0),color=s.colors[o.color];
    if(gear){
      equipmentMesh({T,box,cyl},g,o);
      g.traverse(node=>node.userData.item=i);
      nodes.push(g);
      const row=s.assets.find(a=>a.code===o.name);
      label(o.family+'0'+(row.cell+1),'tag').style.borderColor=color;
      return;
    }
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
    if(s.stage){
      const seal=0xc44337;
      box(g,w*.975,d*.14,.0006,seal,0,-d*.27,h/2+.0006);
      for(const side of [-1,1])box(g,.0007,d*.14,h*.8,seal,w*.5*side,-d*.27,h*.1);
      if(o.broken){
        const tear=box(g,w*.21,d*.2,.0004,0x253a48,0,-d*.27,h/2+.0011);
        tear.rotation.z=.32;
      }
    }
    g.traverse(node=>node.userData.item=i);
    nodes.push(g);
    label(s.stage?o.name.replace(/^WP-/,''):o.name,'tag').style.borderColor=o.broken?'#ff7b54':color;
  });
}
function render(){
  if(!state)return;
  const q=state.frame,stations=Object.values(state.places);
  nodes.forEach((g,i)=>{
    const j=12+7*i;
    if(drag?.i!==i)g.position.fromArray(q,j);
    if(gear){
      const code=state.items[i].name;
      g.getObjectByName('beam').visible=state.lanes.some(a=>a.code===code&&a.phase==='扫描条码')||
        (state.target===code&&state.phase==='扫描条码');
    }
    g.quaternion.set(q[j+4],q[j+5],q[j+6],q[j+3]);
  });
  if(gear)state.covers.forEach((o,i)=>{
    const block=group.getObjectByName('cover'+i),j=12+7*(nodes.length+i);
    block.position.fromArray(q,j);
    block.quaternion.set(q[j+4],q[j+5],q[j+6],q[j+3]);
  });
  if(gear)for(const [id,dx] of Object.entries(state.trays)){
    group.getObjectByName('tray'+id).position.x=dx/1000;
  }
  draw(q);
  stations.forEach((o,i)=>{
    if(gear)tags[i].hidden=!!focus;
    project(o.x/1000,(o.y-(state.stage&&o.y>0?59:80))/1000,o.z/1000,tags[i]);
  });
  const labels=[];
  nodes.forEach((g,i)=>{
    const {x,y,z}=g.position;
    const tag=tags[stations.length+i];
    if(gear){
      const active=state.lanes.length?state.lanes.some(a=>a.code===state.items[i].name):state.target===state.items[i].name;
      tag.classList.toggle('focus',active);
      const asset=state.assets.find(a=>a.code===state.items[i].name);
      const loose=asset.status==='待扫码'||asset.status==='已归还待入库';
      tag.textContent=drag?.i===i?'Z '+height(i)+' mm':asset.family+'0'+(asset.cell+1);
      const [px,py]=project(x,y,z+state.items[i].h/2000,tag);
      let dx=loose?0:asset.cell%2?22:-22;
      if(rackFocus)dx=asset.cell%2?55:-58;
      if(!focus&&!loose&&!active&&el<1.45)tag.hidden=true;
      else tag.hidden=false;
      let dy=loose?Math.min(55,Math.max(18,state.items[i].d*zoom*.22)):0;
      const overlaps=()=>labels.some(([a,b])=>Math.abs(px+dx-a)<36&&Math.abs(py+dy-b)<21);
      if(overlaps())dx+=21;
      for(let n=0;n<6&&overlaps();n++)dy+=22;
      if(focus&&loose)dy=Math.max(dy,(state.items[i].d*.53+state.items[i].h*.42)*zoom*view.clientHeight/1496+6);
      labels.push([px+dx,py+dy]);
      tag.style.transform='translate(calc(-50% + '+dx+'px),'+dy+'px)';
      return;
    }
    const onDesk=state.stage&&Math.abs(y)<.1&&z<.05;
    tag.style.transform=onDesk?'translate(-50%,4px)':'';
    project(x,y,onDesk?-.025:z+state.items[i].h/2000+.006,tag);
  });
}
function resize(){
  const w=view.clientWidth,h=view.clientHeight;
  if(!h||!w)return;
  const s=(gear?Math.max(el>1.45?.64:el<.35?.61:.748,(el>1.45?1.055:1.185)*h/w):Math.max(el>1.45?.42:.507,.685*h/w))/zoom;
  Object.assign(cam,{left:-s*w/h,right:s*w/h,top:s,bottom:-s});
  const [x,y,centre]=focus||[0,0,el>1.45?.12:gear?(el<.35?.205:.107):.183];
  cam.position.set(x+2*Math.sin(az)*Math.cos(el),centre+2*Math.sin(el),-y+2*Math.cos(az)*Math.cos(el));
  cam.lookAt(x,centre,-y);
  cam.updateProjectionMatrix();
  renderer.setSize(w,h,false);
  render();
}
export function inspectRack(asset){
  const p=state.places[asset.family+(asset.cell<2?'':'2')];
  camera(p.y>0?Math.PI:.06,.51,[(p.x+p.shift*.37)/1000,p.y/1000,.10]);
  rackFocus=true;zoom=4;resize();
}
export function inspect(i){
  const j=12+7*i;
  camera(-.28,1.06,state.frame.slice(j,j+3));
}
function camera(angle,elevation,point=null){
  focus=point;rackFocus=false;
  az=angle;el=elevation;zoom=focus?7.5:1;
  const above=el>1.45;
  for(const arm of [base,right])arm.traverse(n=>{
    if(!n.isMesh||n.material.map)return;
    n.material.transparent=above;n.material.opacity=above?.28:1;
    n.material.depthWrite=!above;n.material.needsUpdate=true;
  });
  button('above').classList.toggle('on',above);
  button('side').classList.toggle('on',!focus&&!above&&(!gear||el>.35));
  if(gear){
    button('rackView').classList.toggle('on',el<=.35&&!focus);
    button('overview').hidden=!focus;
  }
  resize();
}
if(gear)button('overview').onclick=()=>camera(...initial);
if(gear)button('rackView').onclick=()=>camera(.32,.28);
button('above').onclick=()=>camera(0,1.57);
button('side').onclick=()=>camera(...initial);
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
function height(i){
  return Math.max(0,Math.round(nodes[i].position.z*1000-state.items[i].h/2));
}
export function controls(edit,move){
  view.onwheel=e=>{
    e.preventDefault();
    if(gear&&drag?.i!==undefined&&!drag.live){
      const i=drag.i,p=nodes[i].position;
      p.z=(state.items[i].h/2+T.MathUtils.clamp(height(i)-Math.sign(e.deltaY)*5,0,220))/1000;
      drag.p=p.clone();drag.anchor=hit(e,p.z);drag.moved=true;render();return;
    }
    zoom=T.MathUtils.clamp(zoom*Math.exp(-e.deltaY*.001),.6,gear?12:3);resize();
  };
  view.onpointerdown=e=>{
    if(!state||drag||e.button!==0)return;
    ray(e);
    const i=(state.stage||(!gear&&state.running)||state.thinking||state.failed)?undefined:pick.intersectObjects(nodes,true)[0]?.object.userData.item;
    if(gear&&i!==undefined){
      const status=state.assets.find(a=>a.code===state.items[i].name).status;
      if(status!=='待扫码'&&!(state.running&&status==='已归还待入库'))return;
    }
    drag={i,live:gear&&state.running,code:state.items[i]?.name,x:e.clientX,y:e.clientY,az,el};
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
    const {i,moved,live,code}=drag;drag=null;
    if(i!==undefined){
      const {x,y}=nodes[i].position;
      if(moved)move(i,Math.round(x*1000),Math.round(y*1000),height(i),live,code);
      else if(!live)edit(i);
      render();
    }
  };
  view.onpointercancel=()=>{drag=null;render()};
}
export function update(s){
  if(focus&&!rackFocus&&s.running&&!state?.running)camera(...initial);
  if(drag?.i!==undefined&&(s.items[drag.i]?.name!==drag.code||(drag.live&&!s.running)))drag=null;
  state=s;
  const key=JSON.stringify([s.scene,s.items,s.covers]);
  if(signature!==key){rebuild(s);signature=key}
  render();
}
