import {dualView} from './rig.js';
const $=id=>document.getElementById(id);
const text=(id,x)=>$(id).textContent=x;
const view=dualView(),surface=$('view');
const help='左键按住拖动 XY　·　滚轮或右键上下拖动 Z　·　空格切换夹爪';
const clone=x=>structuredClone(x),mm=x=>Math.round(x*1000);
let s,target,arm=0,linked=true,paths=[],history=[],model=null;
let busy=true,moving=false,playing=false,pointer=null,serial=0,toast;
function message(v){
  text('toast',v);$('toast').hidden=false;clearTimeout(toast);toast=setTimeout(()=>$('toast').hidden=true,3800);
}
async function request(op,more={}){
  const r=await fetch('/dual',{method:'POST',headers:{'X-Lab':'1','Content-Type':'application/json'},body:JSON.stringify({op,token:s?.token,...more})});
  const data=await r.json();
  if(!r.ok)throw Error(data.error||'仿真请求失败');
  return data;
}
function available(){return !busy&&!playing&&['ready','recording'].includes(s?.mode)}
function controls(){
  const idle=!busy&&!moving&&!playing&&!pointer;
  for(const id of ['reset','next','seed','mu','export'])$(id).disabled=!idle;
  for(const id of ['z','gap','up','down','grip','link','left','right'])$(id).disabled=!available();
  $('save').disabled=!idle||s?.mode!=='recording';
  $('train').disabled=!idle||s?.mode==='recording'||!history.some(r=>r.result.success);
  $('run').disabled=!idle||!model||s?.mode==='recording';
  $('evaluate').disabled=$('run').disabled;
  $('cancel').hidden=!playing;
  for(const b of $('records').querySelectorAll('button'))b.disabled=!idle||s?.mode==='recording';
}
function sliders(){
  for(const [i,id] of ['left','right'].entries())$(id).setAttribute('aria-pressed',String(i===arm));
  $('link').setAttribute('aria-pressed',String(linked));
  const z=mm(target[arm][2]),gap=mm(2*target[arm][3]-.012);
  $('z').value=z;$('gap').value=gap;
  text('height',z+' mm');text('width',gap+' mm');text('grip',gap<48?'张开夹爪':'闭合夹爪');
  text('cam',(arm?'右臂 R':'左臂 L')+(linked?'　/　镜像联动':'　/　独立控制'));
}
function draw(row,trace,zones,stage){
  view.draw(row,zones,trace);
  for(const [i,p] of ['l','r'].entries()){
    ['x','y','z'].forEach((k,j)=>text(p+k,mm(row.hands[i][j])));
    text(p+'c',row.contact[i]?'接触':'—');
  }
  text('clock',row.t.toFixed(2)+' s');text('stage',stage);
}
function display(){
  draw(s,paths,s.zones,{ready:'等待示范',recording:'录制中',saved:'已保存',autonomous:'自主运行结束'}[s.mode]);
  text('trial','布局 '+s.seed+'　μ '+s.mu);
  text('samples',s.steps+' 帧');
  const r=s.result;
  text('mission',r.damage?'发生误推、倾倒或越界':r.success?'双区已清空':r.distances_mm.map((d,i)=>'AB'[i]+' '+Math.round(d)+' / 128 mm').join('　'));
  $('mission').classList.toggle('ok',r.success);
  text('hint',s.limited?'已限制移动，请远离另一只手或回到臂展内':s.mode==='saved'?'已归档。复位可继续采集，成功轨迹可用于训练。':s.mode==='autonomous'?'自主仿真完成。复位后可以开始新的示范。':help);
  text('guide',s.mode==='ready'?'首次操作自动录制。先降下夹爪，再向外推开胶带和小罐，留意其他物体。':
    r.damage?'本轮发生误推或倾倒，可保存失败记录供复盘。':r.success?'两个区域均已通畅。'+(s.mode==='recording'?'可抬升并保存示范。':''):
    !r.settled?'等待物体放稳。':'让两个障碍物的中心离开圆圈，保护其余物品。');
}
function summary(data){
  history=data.history;model=data.model;
  report(data.report);
  const count=history.filter(r=>r.result.success).length;
  text('version',model?'模型 '+model.version.slice(0,8):'尚未训练');
  text('training','有效示范 '+count+' / '+history.length+' 条。'+(model?
    '模型已拟合 '+model.ids.length+' 条、'+model.frames+' 帧，控制量拟合误差 '+model.rmse+' mm。'+(count>model.ids.length?'有新示范待训练。':''):
    '用成功示范学习双臂同步的 XYZ 与夹爪开度。失败示范只供复盘。'));
  $('records').replaceChildren();
  if(!history.length)text('records','还没有记录。点击右上角「操作说明」查看首次示范方法。');
  for(const r of [...history].reverse()){
    const line=document.createElement('div'),info=document.createElement('span'),btn=document.createElement('button');
    line.className='section';
    info.textContent=r.member+'　布局 '+r.seed+'　'+(r.result.success?'成功':'未通过')+'　'+r.steps+' 帧';
    info.title='左右臂行程 '+r.length_mm.join(' / ')+' mm · 接触 '+r.contacts.join(' / ')+' 帧';
    btn.textContent='回放';btn.onclick=()=>run(async()=>{
      const data=await request('replay',{id:r.id});
      const q=data.samples[0].frame;
      play(data.samples,[q.slice(12,14),q.slice(19,21)],'示范回放',r.seed);
    });
    line.append(info,btn);$('records').append(line);
  }
}
function report(data){
  $('report').hidden=!data||data.version!==model?.version;
  if($('report').hidden)return;
  const count=k=>data.rows.filter(r=>r[k].success).length;
  text('report','相同新布局 · 原指令重放 '+count('raw')+' / 6　学习后迁移 '+count('learned')+' / 6');
}
function install(data){
  paths=data.samples||[data];
  s=data;target=clone(s.command);
  $('seed').value=s.seed;$('mu').value=s.mu;
  if(data.history)summary(data);
  sliders();display();
}
async function run(fn){
  if(busy||moving||playing)return;
  busy=true;controls();
  try{await fn()}catch(e){message(e.message)}
  finally{busy=false;controls()}
}
function finish(){
  ++serial;playing=false;display();controls();
}
function play(samples,zones,label,seed){
  playing=true;controls();
  const id=++serial,step=Math.max(20,Math.min(40,12000/samples.length));
  let start;
  text('trial','布局 '+seed);text('mission',label+' · '+samples.length+' 帧');
  function frame(t){
    if(id!==serial)return;
    start??=t;
    const i=Math.min(samples.length-1,Math.floor((t-start)/step));
    draw(samples[i],samples.slice(0,i+1),zones,label);
    if(i<samples.length-1)requestAnimationFrame(frame);
    else setTimeout(()=>{if(id===serial)finish()},550);
  }
  requestAnimationFrame(frame);
}
async function pump(){
  if(moving||!available())return;
  moving=true;controls();
  let settle=0;
  try{
    while(settle<9){
      const t=performance.now();
      s=await request('step',{target});
      paths.push(s);display();
      const arrived=target.every((p,i)=>p.every((v,j)=>Math.abs(v-s.command[i][j])<.00001));
      settle=arrived||s.limited?settle+1:0;
      if(s.steps>=3000){message('达到 120 秒上限，请保存或复位');break}
      await new Promise(r=>setTimeout(r,Math.max(0,40-performance.now()+t)));
    }
  }catch(e){message(e.message)}
  finally{moving=false;target=clone(s.command);sliders();controls()}
}
function command(axis,value){
  if(!available())return;
  const lo=[-.375,-.265,.026,.007],hi=[.375,.265,.18,.053];
  const v=Math.max(lo[axis],Math.min(hi[axis],value));
  target[arm][axis]=v;
  if(linked)target[1-arm][axis]=axis===0?-v:v;
}
function z(v){command(2,v);sliders();pump()}
function grip(){command(3,target[arm][3]<.03?.053:.007);sliders();pump()}
$('left').onclick=()=>{arm=0;sliders()};
$('right').onclick=()=>{arm=1;sliders()};
$('link').onclick=()=>{linked=!linked;sliders()};
$('z').oninput=e=>z(+e.target.value/1000);
$('gap').oninput=e=>{command(3,.006+e.target.value/2000);sliders();pump()};
$('down').onclick=()=>z(.028);$('up').onclick=()=>z(.14);$('grip').onclick=grip;
surface.oncontextmenu=e=>e.preventDefault();
surface.addEventListener('wheel',e=>{
  if(!available())return;
  e.preventDefault();z(target[arm][2]-Math.sign(e.deltaY)*(e.shiftKey?.001:.005));
},{passive:false});
function drag(e){
  if(!pointer||pointer.id!==e.pointerId||!available())return;
  if(pointer.vertical)z(pointer.z+(pointer.y-e.clientY)*.0006);
  else{
    const [x,y]=view.point(e);
    command(0,x+pointer.dx);command(1,y+pointer.dy);pump();
  }
}
surface.onpointerdown=e=>{
  if(pointer||!available()||e.target.closest('button')||![0,2].includes(e.button))return;
  e.preventDefault();
  const [x,y]=view.point(e),hit=view.gripUnder(e);
  if(hit!==null)arm=hit;
  else if(e.button===0&&linked)arm=Number(x>0);
  sliders();surface.focus({preventScroll:true});
  pointer={id:e.pointerId,vertical:e.button===2,z:target[arm][2],y:e.clientY,
    dx:hit===null?0:target[arm][0]-x,dy:hit===null?0:target[arm][1]-y};
  surface.setPointerCapture(e.pointerId);drag(e);
};
surface.onpointermove=drag;
for(const name of ['pointerup','pointercancel','lostpointercapture'])surface.addEventListener(name,e=>{
  if(pointer?.id===e.pointerId){if(name==='pointerup')drag(e);pointer=null;controls()}
});
window.addEventListener('keydown',e=>{
  if(e.code==='Space'&&!e.repeat&&available()&&!e.target.closest('input,dialog,button')){
    e.preventDefault();grip();
  }
});
function settings(){return {seed:$('seed').valueAsNumber,mu:$('mu').valueAsNumber}}
function reset(next){
  if(s.mode==='recording'&&!confirm('复位会放弃未保存的示范，继续吗？'))return;
  run(async()=>{
    const c=settings();if(next)c.seed=(s.seed+1)%1000000;
    install(await request('reset',c));text('outcome','可直接示范，或用训练好的模型自主清障。');
  });
}
$('reset').onclick=()=>reset(false);$('next').onclick=()=>reset(true);
$('cancel').onclick=finish;
$('save').onclick=()=>run(async()=>{
  const member=$('member').value.trim();
  const result=await request('save',{member});
  s=result;summary(result);display();localStorage.setItem('dualMember',member);
  message(s.result.success?'已保存为训练示范':'已保存失败记录，未加入训练');
});
$('train').onclick=()=>run(async()=>{
  const data=await request('train');summary(data);message('模型训练完成');
  text('outcome','可先复测，再更换布局与摩擦系数检验迁移。');
});
$('evaluate').onclick=()=>run(async()=>{
  text('outcome','正在运行 12 次独立物理仿真，请稍候…');
  const result=await request('evaluate');
  report(result);
  text('outcome','每组先重放最相近示范的原始指令，再从相同初态运行模型。摩擦系数为 0.45、0.8 和 1.2。导出可查每组结果。');
});
$('run').onclick=()=>run(async()=>{
  const c=settings();text('outcome','模型正在驱动双臂进行物理仿真…');
  const data=await request('run',c);
  install(data);
  const seen=history.some(r=>model.ids.includes(r.id)&&r.seed===s.seed);
  text('outcome',(seen?'示范布局复测':'新布局测试')+' · '+s.seed+'　'+(s.result.success?'清障成功':'未通过')+'　最近障碍距离 '+s.result.distances_mm.join(' / ')+' mm');
  $('outcome').classList.toggle('ok',s.result.success);
  play(data.samples,s.zones,'模型自主清障',s.seed);
});
$('export').onclick=()=>run(async()=>{
  const data=await request('export'),a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([JSON.stringify(data)],{type:'application/json'}));
  a.download='dual-demonstrations.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),500);
});
$('help').onclick=()=>$('manual').showModal();$('close').onclick=()=>$('manual').close();
$('member').value=localStorage.getItem('dualMember')||'';
busy=false;run(async()=>{install(await request('state'));text('connection','双臂仿真已连接')});
