import {controls,update} from './view.js';
const $=id=>document.getElementById(id);
const editor=$('editor').elements;
const examples={
  trace:['把存有监控录像的那件送检，再把拭子筒交给我','把右暂存台上的读卡器转移到左封存台'],
  gear:['我要出警拍摄，把记录设备和备用电源送到领取区','有人需要包扎，帮我拿对应的东西'],
  lost:['把耳机盒拿过来','李女士来领东西了，把她的物品送到归还区'],
  empty:['把我刚添加的物品送到高台']
};
let state,busy=false,example=0,editing,grid,timer;
function options(id,entries){
  id.replaceChildren(...Object.entries(entries).map(([value,label])=>new Option(label,value)));
}
function sample(){
  const list=examples[state.scene];
  $('text').value=list[example++%list.length];
}
function paint(s){
  const changed=state?.scene!==s.scene;
  state=s;
  update(s);
  const locked=s.running||s.thinking;
  for(const element of document.querySelectorAll('.idle'))element.disabled=locked;
  $('pause').disabled=!s.running;
  $('reset').disabled=s.thinking;
  $('pause').textContent=s.paused?'继续':'暂停';
  $('restore').disabled=locked||!s.saved;
  if(s.failed)for(const id of ['new','save','send'])$(id).disabled=true;
  $('phase').textContent=s.thinking?'语义解析':(s.paused?'已暂停':(s.arm===null?'':(s.arm?'右臂 · ':'左臂 · '))+s.phase);
  $('axes').textContent='Z   L '+Math.round((s.frame[3]+.38)*1000)+'   R '+Math.round((s.frame[9]+.38)*1000)+' mm';
  $('message').textContent=s.failed?s.message+'，请复位':s.message;
  $('message').classList.toggle('error',s.failed);
  $('model').textContent=s.model?'本机模型 · 已连接':'本机 Ollama';
  $('model').title=s.model;
  $('plan').replaceChildren(...s.plan.map(({label},i)=>{
    const row=document.createElement('div');
    row.textContent=(i<s.current?'✓  ':i+1+'  ·  ')+label;
    if(i===s.current)row.className='active';
    return row;
  }));
  if(changed){
    options($('preset'),s.scenes);
    options(editor.color,Object.fromEntries(Object.keys(s.colors).map(c=>[c,c])));
    options($('where'),Object.fromEntries(Object.entries(s.places).map(([id,o])=>[id,o.name])));
    options($('placement'),{T:'自定坐标',...Object.fromEntries(Object.entries(s.places).map(([id,o])=>[id,o.name]))});
    example=0;sample();
  }
  $('preset').value=s.scene;
  if(!locked){
    const last=$('which').value;
    options($('which'),Object.fromEntries(s.items.map((o,i)=>['E'+(i+1),o.name])));
    if([...$('which').options].some(o=>o.value===last))$('which').value=last;
  }
  $('count').textContent=s.items.length+' / 14';
  $('list').replaceChildren(...s.items.map((o,i)=>{
    const row=document.createElement('button'),dot=document.createElement('i'),name=document.createElement('span'),note=document.createElement('small'),height=document.createElement('b');
    row.disabled=locked||s.failed;
    dot.style.background=s.colors[o.color];
    name.textContent=o.name;
    note.textContent=o.desc||o.color+' · '+o.mass+' g';
    name.append(note);row.title=note.textContent;
    height.textContent=Math.round(s.frame[14+i*7]*1000)+'  ›';
    row.append(dot,name,height);row.onclick=()=>edit(i);
    return row;
  }));
  $('history').hidden=!s.log.length;
  $('history').textContent='转运记录　'+s.log.slice(0,5).join('　 /　');
  clearTimeout(timer);
  if(locked&&!s.paused)timer=setTimeout(()=>run('tick'),s.thinking?320:32);
}
async function run(op,params={}){
  if(busy){
    if(op==='pause'||op==='reset')setTimeout(()=>run(op),50);
    return;
  }
  busy=true;
  try{
    const response=await fetch('/duty',{method:'POST',headers:{'X-Lab':'1','Content-Type':'application/json'},body:JSON.stringify({op,...params})});
    const data=await response.json();
    if(!response.ok)throw Error(data.error||'请求失败');
    paint(data);
    return true;
  }catch(e){
    const message=$('dialog').open?$('warning'):$('message');
    message.textContent=e.message;message.classList.add('error');
    if(state)$('preset').value=state.scene;
    if(op==='tick')timer=setTimeout(()=>run('state'),1200);
  }finally{busy=false}
}
$('preset').onchange=e=>run('preset',{scene:e.target.value});
for(const op of ['shuffle','save','restore','pause','reset'])$(op).onclick=()=>run(op);
$('ask').onsubmit=e=>{e.preventDefault();run('ask',{text:$('text').value})};
$('text').onkeydown=e=>{
  if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing&&!$('send').disabled){
    e.preventDefault();$('ask').requestSubmit();
  }
};
$('manual').onsubmit=e=>{e.preventDefault();run('manual',{item:$('which').value,to:$('where').value})};
$('example').onclick=sample;
function shape(){
  $('drawing').hidden=editor.shape.value!=='grid';
  editor.d.disabled=editor.shape.value==='cylinder';
}
function showGrid(){
  [...$('grid').children].forEach((b,i)=>{
    b.style.background=['white','#bcdddd','#63b5b4','#187778'][grid[i]];
    b.textContent=grid[i]==='0'?'':grid[i];
    b.style.color=grid[i]==='3'?'white':'inherit';
  });
}
for(let i=0;i<49;i++){
  const b=document.createElement('button');
  b.type='button';b.setAttribute('aria-label','格 '+(i+1));
  b.onpointerdown=b.onpointerenter=e=>{
    if(e.buttons===1){grid[i]=$('brush').value;showGrid()}
  };
  b.onclick=()=>{grid[i]=$('brush').value;showGrid()};
  $('grid').append(b);
}
$('clear').onclick=()=>{grid.fill('0');showGrid()};
function zone(){
  const x=+editor.x.value,y=+editor.y.value;
  const id=Object.keys(state.places).find(k=>{
    const p=state.places[k];return Math.abs(x-p.x)<=123&&Math.abs(y-p.y)<=76;
  });
  $('placement').value=id||'T';
  $('support').value=state.places[id]?.z||'0';
}
function free(x,y){
  return state.items.every((_,i)=>i===editing||Math.hypot(state.frame[12+7*i]*1000-x,state.frame[13+7*i]*1000-y)>118);
}
$('placement').onchange=e=>{
  const p=state.places[e.target.value];
  if(!p)return;
  editor.x.value=p.x+(free(p.x-61,p.y)?-61:61);editor.y.value=p.y;zone();
};
editor.x.oninput=editor.y.oninput=zone;
editor.shape.onchange=shape;
function edit(i){
  if(!state||state.running||state.thinking)return;
  editing=i;
  let o;
  if(i!==undefined){
    const j=12+7*i,q=state.frame;
    o={...state.items[i],x:Math.round(q[j]*1000),y:Math.round(q[j+1]*1000),yaw:Math.round((360*Math.atan2(q[j+6],q[j+3])/Math.PI+540)%360-180)};
  }else{
    o={name:'',desc:'',w:54,d:46,h:40,yaw:0,x:-310,y:-163,mass:120,mu:.85,color:'朱红',shape:'box',grid:'3333300333330033333333333333333333333333003333300'};
    outer:for(const y of [-163,50,-60])for(let x=-310;x<=310;x+=124)if(free(x,y)){o.x=x;o.y=y;break outer}
  }
  for(const k of Object.keys(o))if(editor.namedItem(k))editor.namedItem(k).value=o[k];
  grid=[...o.grid];shape();showGrid();zone();
  $('title').textContent=i===undefined?'添加物体':'编辑物体';
  $('remove').hidden=i===undefined;
  $('warning').textContent='';
  $('dialog').showModal();
}
$('new').onclick=()=>edit();
$('cancel').onclick=()=>$('dialog').close();
$('remove').onclick=async()=>{if(await run('remove',{i:editing}))$('dialog').close()};
$('editor').onsubmit=async e=>{
  e.preventDefault();
  const value=Object.fromEntries(new FormData(e.target));
  for(const k of ['x','y','yaw','w','d','h','mu','mass'])value[k]=+editor[k].value;
  value.grid=grid.join('');
  if(await run(editing===undefined?'add':'edit',{value,i:editing}))$('dialog').close();
};
controls(edit,(i,x,y)=>run('move',{i,x,y}));
run('state');
