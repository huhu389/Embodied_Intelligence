import {parseTask} from './intent.js';
import {sendCommand} from './api.js';
import {dualView,enableDrag} from '../shared/rig.js?v=9';
const $=id=>document.getElementById(id);
const text=(id,x)=>$(id).textContent=x;
const view=dualView(),surface=$('view');
const help='左键按住拖动 XY　·　滚轮或右键上下拖动 Z　·　空格切换夹爪';
const clone=x=>structuredClone(x),mm=x=>Math.round(x*1000);
let s,target,arm=0,linked=true,paths=[],history=[],model=null,items=[];
let busy=true,moving=false,playing=false,pointer=null,serial=0,toast;
function message(v){
  text('toast',v);$('toast').hidden=false;clearTimeout(toast);toast=setTimeout(()=>$('toast').hidden=true,3800);
}
function request(op,more){
  return sendCommand(op,s?.token,more);
}
function available(){return !busy&&!playing&&['ready','recording'].includes(s?.mode)}
function controls(){
  const live=s?.mode==='running';
  const idle=!busy&&!moving&&!playing&&!pointer&&!live;
  $('start').hidden=live;$('stop').hidden=!live;
  $('start').disabled=!idle||s?.mode==='recording';
  $('settings').disabled=!idle;
  $('manualControls').hidden=$('manualBody').hidden=!!s?.live;
  $('live').hidden=!s?.live;
  for(const id of ['reset','next','seed','mu','export'])$(id).disabled=!idle;
  for(const id of ['z','gap','yaw','zero','up','down','grip','link','left','right'])$(id).disabled=!available();
  $('save').disabled=!idle||s?.mode!=='recording';
  $('train').disabled=!idle||s?.mode==='recording'||!history.some(r=>r.result.success);
  $('run').disabled=!idle||s?.mode==='recording';
  $('evaluate').disabled=$('run').disabled||!model;
  $('cancel').hidden=!playing;
  for(const b of $('records').querySelectorAll('button'))b.disabled=!idle||s?.mode==='recording';
}
function sliders(){
  for(const [i,id] of ['left','right'].entries())$(id).setAttribute('aria-pressed',String(i===arm));
  $('link').setAttribute('aria-pressed',String(linked));
  const z=mm(target[arm][2]),gap=mm(2*target[arm][3]-.012);
  $('z').value=z;$('gap').value=gap;
  $('yaw').value=Math.round((target[arm][4]||0)*180/Math.PI);
  text('angle',$('yaw').value+'°');
  text('height',z+' mm');text('width',gap+' mm');text('grip',gap<48?'张开夹爪':'闭合夹爪');
  text('cam',(arm?'右臂 R':'左臂 L')+(linked?'　/　镜像联动':'　/　独立控制'));
}
function draw(row,trace,zones,stage){
  view.draw(row,zones,trace,playing?null:s.live);
  for(const [i,p] of ['l','r'].entries()){
    ['x','y','z'].forEach((k,j)=>text(p+k,mm(row.hands[i][j])));
    text(p+'c',row.contact[i]?'接触':'—');
    text(p+'a',Math.round(row.angles?.[i]||0)+'°');
  }
  text('clock',row.t.toFixed(2)+' s');text('stage',stage);
}
function display(){
  draw(s,paths,s.zones,s.live?.stage||{ready:'等待示范',recording:'录制中',saved:'已保存',autonomous:'自主运行结束'}[s.mode]);
  text('trial','布局 '+s.seed+'　μ '+s.mu);
  text('samples',s.steps+' 帧');
  if(s.live)return liveDisplay();
  text('goal','清空 A、B 两个区域');
  const r=s.result;
  text('mission',r.damage?'发生误推、倾倒或越界':r.success?'双区已清空':r.distances_mm.map((d,i)=>'AB'[i]+' '+Math.round(d)+' / 128 mm').join('　'));
  $('mission').classList.toggle('ok',r.success);
  text('hint',s.limited?'已限制移动，请远离另一只手或回到臂展内':s.mode==='saved'?'已归档。复位可继续采集，成功轨迹可用于训练。':s.mode==='autonomous'?'自主仿真完成。复位后可以开始新的示范。':help);
  text('guide',s.mode==='ready'?'首次操作自动录制。先降下夹爪，再向外推开胶带和小罐，留意其他物体。':
    r.damage?'本轮发生误推或倾倒，可保存失败记录供复盘。':r.success?'两个区域均已通畅。'+(s.mode==='recording'?'可抬升并保存示范。':''):
    !r.settled?'等待物体放稳。':'让两个障碍物的中心离开圆圈，保护其余物品。');
}
function summary(data){
  items=data.items||[];
  history=data.history;model=data.model;
  report(data.report);
  const count=history.filter(r=>r.result.success).length;
  text('version',model?'模型 '+model.version.slice(0,8):'尚未训练');
  text('training','有效示范 '+count+' / '+history.length+' 条。'+(model?
    '模型已拟合 '+model.ids.length+' 条、'+model.frames+' 帧，位置及开度拟合误差 '+model.rmse+' mm。'+(count>model.ids.length?'有新示范待训练。':''):
    '用成功示范学习双臂同步的 XYZ、夹爪开度和旋转。失败示范只供复盘。'));
  source();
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
  const lo=[-.375,-.265,.026,.007,-Math.PI],hi=[.375,.265,.18,.053,Math.PI];
  const v=Math.max(lo[axis],Math.min(hi[axis],value));
  target[arm][axis]=v;
  if(linked)target[1-arm][axis]=axis===0||axis===4?-v:v;
}
function z(v){command(2,v);sliders();pump()}
function grip(){command(3,target[arm][3]<.03?.053:.007);sliders();pump()}
$('left').onclick=()=>{arm=0;sliders()};
$('right').onclick=()=>{arm=1;sliders()};
$('link').onclick=()=>{linked=!linked;sliders()};
$('z').oninput=e=>z(+e.target.value/1000);
function rotate(v){command(4,v*Math.PI/180);sliders();pump()}
$('yaw').oninput=e=>rotate(+e.target.value);
$('zero').onclick=()=>rotate(0);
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
  if(['KeyQ','KeyE'].includes(e.code)&&available()&&!e.target.closest('input,dialog')){
    e.preventDefault();rotate(+$('yaw').value+(e.code==='KeyQ'?-5:5));
  }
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
function source(){
  let cfg;
  try{cfg=taskConfig()}catch(e){text('source',e.message);return}
  if(cfg.item){
    text('source','已识别 · '+cfg.item+'　→　OUT 交付区　/　按回车或点击「开始完整任务」');
    return;
  }
  const local=model&&$('policy').value==='auto';
  text('source','清障 · '+(local?'本机轨迹模型 '+model.version.slice(0,8):'内置测试轨迹模型')+'　/　估重 · '+$('contact').selectedOptions[0].text+'　/　执行中可拖动物品');
}
function liveDisplay(){
  const {config,events,edits,replans,signal,result,memory}=s.live;
  const full=!!config.shape;
  text('goal',config.item?'取物 · '+config.item:full?(config.shape==='cup'?'水杯':'食品盒')+(config.objective==='max'?' · 净重最大':' · 至少 '+config.target+' g'):'双臂清障');
  text('mission',result?(result.success?(result.abstained?'正确拒交':'任务通过'):'未通过'):s.live.stage);
  $('mission').classList.toggle('ok',!!result?.success);
  text('cam',config.item?'直接抓取 · '+config.item:s.live.version==='example'?'清障 · 内置测试轨迹':'清障 · 本机示范');
  text('liveTitle',config.item?'取物跟踪':'载荷辨识');
  $('mass').closest('table').hidden=!!config.item;
  $('position').hidden=!config.item;
  if(config.item){
    const k=12+config.index*7;
    text('position',config.item+'　XYZ / mm　'+s.frame.slice(k,k+3).map(mm).join('　'));
  }
  text('hint',result?'已结束，可导出记录或复位示范':s.live.dragging?'正在避让 · 松开后复扫':'左键拖动桌面物品施加干扰 · 已夹持的物品暂时锁定');
  text('replans','干预 '+edits+' 次　重规划 '+replans+' 次');
  const {strategy,budget,probes,decision}=s.live;
  $('probeBudget').hidden=!budget;
  if(budget){
    const mode=[...$('contact').options].find(o=>o.value===strategy)?.text||strategy;
    text('probeBudget',mode+'　·　试提 '+probes+' / '+budget);
  }
  const values=decision?.values;
  $('qview').hidden=!values;
  if(values){
    text('chosen',decision.action+(decision.index==null?'':' '+('ABC'[decision.index])));
    const names=['交付','停止','探索新样本','复核首选','复核次选'];
    $('qvalues').replaceChildren();
    values.forEach((v,i)=>{
      if(v==null)return;
      const el=document.createElement('span');
      el.textContent=names[i]+' '+v.toFixed(3);
      if(names[i]===decision.action)el.className='chosenQ';
      $('qvalues').append(el);
    });
  }
  $('mass').innerHTML=memory.map((b,i)=>'<tr><td>'+('ABC'[i])+'</td><td>'+(signal[i]?.[0]??'—')+'</td><td>'+(signal[i]?.[1]??'—')+'</td><td>'+(b.fresh?b.mean.toFixed(1)+(b.sd!=null?' ± '+b.sd.toFixed(1):''):b.failures?'未确认':'—')+'</td><td>'+(result?.loads?.[i]??'—')+'</td></tr>').join('');
  text('verdict',result?result.reason+(result.placed&&!result.success?'，净重不符合任务':''):events.at(-1).message);
  text('logbook',events.slice().reverse().map(e=>e.t.toFixed(2)+' s　'+e.message).join('\n'));
  text('outcome',result?result.reason:'双臂正在实时仿真，可在视图内拖动物品');
  $('outcome').classList.toggle('ok',!!result?.success);
}
function taskConfig(){
  const goal=parseTask($('task').value,items);
  if(goal.item)return goal;
  return {
    ...goal,
    random:$('random').checked,
    loads:[0,1,2].map(i=>+$('m'+i).value),
    friction:[0,1,2].map(i=>+$('u'+i).value),
    local_contact:$('contact').value==='local',
    strategy:['bundled','local'].includes($('contact').value)?'legacy':$('contact').value,
  };
}
let queued=null,ticking=false,stop=false,timer;
async function advance(){
  clearTimeout(timer);
  if(ticking||s?.mode!=='running')return;
  ticking=true;
  const next=queued;queued=null;
  try{
    s=await request(stop?'stop':next?'drag':'tick',next||{});
    paths.push(s);display();
    if(s.mode!=='running')controls();
  }catch(e){
    message(e.message);
    if(!next){stop=false;return}
  }finally{ticking=false}
  if(s.mode==='running'&&(queued||stop||!s.live.dragging))timer=setTimeout(advance,queued||stop?0:55);
}
function start(op){
  run(async()=>{
    queued=null;stop=false;
    const args={...settings(),example:!model||$('policy').value==='example',...(op==='start'?taskConfig():{})};
    install(await request(op,args));
    timer=setTimeout(advance,40);
  });
}
enableDrag(()=>s?.mode==='running'&&!stop,(index,xy,release)=>{
  queued={index,xy,release};advance();
},i=>!s.live.locked.includes(i));
$('task').oninput=()=>{if(s?.mode==='running')text('source','本轮继续原任务。修改的指令将在下轮开始时使用。');else source()};
$('task').onkeydown=e=>{
  if(e.key!=='Enter'||e.isComposing||e.repeat)return;
  e.preventDefault();
  if(s?.mode==='running')return message('任务执行中，请等待结束或点击停止任务。');
  if(s?.mode==='recording')return message('请先保存当前示范或复位，再启动取物。');
  if(!$('start').disabled)start('start');
};
$('run').onclick=()=>start('run');
$('start').onclick=()=>start('start');
$('stop').onclick=()=>{stop=true;advance()};
$('settings').onclick=()=>$('setup').showModal();
$('setup').onclose=source;
$('nearCase').onclick=()=>{
  $('random').checked=false;
  $('custom').hidden=false;
  $('task').value='我渴了，至少 200 克水';
  [140,201,55].forEach((v,i)=>$('m'+i).value=v);
  [.72,.62,.76].forEach((v,i)=>$('u'+i).value=v);
  $('seed').value=0;$('mu').value=.8;
  $('policy').value='example';
  source();
};
$('random').onchange=()=>{$('custom').hidden=$('random').checked};
$('export').onclick=()=>run(async()=>{
  const data=await request('export'),a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([JSON.stringify(data)],{type:'application/json'}));
  a.download='dual-demonstrations.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),500);
});
$('help').onclick=()=>$('manual').showModal();$('close').onclick=()=>$('manual').close();
$('member').value=localStorage.getItem('dualMember')||'';
busy=false;run(async()=>{
  const data=await request('state');
  if(!data.angles)throw Error('旧服务未加载双臂交付模块，请重新双击启动实验室');
  install(data);text('connection','双臂仿真已连接');
  if(s.live?.dragging)queued={...s.live.resume,release:true};
  if(s.mode==='running')timer=setTimeout(advance,40);
});
