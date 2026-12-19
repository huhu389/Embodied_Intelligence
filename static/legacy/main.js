import {draw,pick} from './scene.js';
const $=id=>document.getElementById(id);
const show=(id,yes)=>$(id).hidden=!yes;
const text=(id,value)=>$(id).textContent=value;
let s,db,manual=true,point,busy=false,paused=false,timer,toastTimer,replaying=false;
const idle=()=>['ready','won','lost'].includes(s.status);
const mode=()=>manual?'A':$('method').value;
function notify(msg){
  text('toast',msg);show('toast',true);clearTimeout(toastTimer);
  toastTimer=setTimeout(()=>show('toast',false),3200);
}
async function post(op,extra={}){
  const res=await fetch('/api',{method:'POST',headers:{'Content-Type':'application/json','X-Lab':'1'},
     body:JSON.stringify({op,...extra})});
  const result=await res.json();
  if(!res.ok)throw Error(result.error||'请求失败');
  return result;
}
async function act(op,extra={}){
  if(busy||replaying)return;
  clearTimeout(timer);busy=true;
  if(op==='eval'||op==='train'){
    notify(op==='eval'?'正在独立测试 40 个场景…':'正在训练 5 个策略网络…');
    $('eval').disabled=$('train').disabled=true;
  }
  try{
    s=await post(op,extra);
    if(s.history)db=s;
    if(op==='state')manual=s.mode==='demo';
    if(!manual&&!idle())$('method').value=s.mode;
    if(op==='switch')manual=true;
    if(s.status==='manual')point=s.aim.slice();
    if(op==='eval')notify('独立测试完成，可在实验记录查看');
    if(op==='train')notify('已保存模型版本 V'+db.training.at(-1).version);
  }catch(e){notify(e.message)}
  finally{busy=false;if(s)render()}
}
function render(){
  const st=s.status,m=mode(),ready=idle(),p=s.phase,ask=st==='ask',move=st==='approach';
  const model=db.training.findLast(t=>t.mode===m)||db.training.findLast(t=>t.mode==='A');
  const score=db.metrics.findLast(t=>t.version===model?.version);
  const n=db.latest[m.charCodeAt(0)-65];
  if(document.activeElement!==$('seed'))$('seed').value=s.seed;
  text('switch',s.example?'示例数据 ⇄':'人工数据 ⇄');
  $('switch').classList.toggle('example',s.example);
  text('ver',model?'模型 V'+model.version:'模型未训练');
  for(const id of ['demo','auto','method','base','switch','records'])$(id).disabled=!ready;
  $('demo').classList.toggle('active',manual);
  $('auto').classList.toggle('active',!manual);
  show('settings',!manual);show('threshold','CD'.includes(m));
  text('mm',$('base').value+' mm');
  text('counts',s.asks+' / '+s.takes);
  text('step',st==='won'?'✓ 已放置':p?'✓ 已抓起　→　02 放置':'01 抓取　→　02 放置');
  const descriptions={
    ready:manual?['准备示范','先抓取，再放置','点击下方开始示范。你来选择落点，机械臂负责移动、升降和夹爪开合。','开始示范']:
      ['准备运行',model?'交给策略执行':'还没有可用模型',model?
       ({A:'本轮不接受接管，可检验基础模型的独立表现。',B:'观察机械臂的移动。发现落点有误，按 T 接管并修正。',C:'动作分歧超过固定阈值时，机械臂会暂停并请求帮助。',D:'系统依据最近 8 次 D 组结果调整求助阈值。分歧过大时会暂停。'})[m]:
       '请先录制完整示范并训练，或切换到示例数据体验。','开始运行'],
    manual:['人工控制',p?'选择放置点':'选择抓取点',p?'点击绿色放置区的圆心，确认后机械臂将放下方块。':'点击橙色方块，或用 WASD 调整准星。确认后机械臂将尝试抓取。',p?'确认放置':'确认抓取'],
    ask:['等待帮助','机械臂请求帮助','预测落点分歧超过阈值。你可以接管并重新指定位置，也可以让它继续。','人工接管'],
    approach:['正在移动',p?'前往放置点':'前往抓取点',s.human?'已确认你的落点，等待机械臂到位。':m==='A'?'正在独立执行。':'观察准星位置，按 T 可在接触前接管。',s.human||m==='A'?'移动中…':'人工接管'],
    contact:['执行动作',p?'正在释放方块':'正在闭合并抬升','物理仿真计算夹持与接触。动作完成后自动检查结果。','执行中…'],
    won:['搬运成功','方块已稳定放置','本轮轨迹已保存。换个场景继续，或使用已有标签训练模型。','换场景继续'],
    lost:['本轮未完成',p?'方块偏离放置区':'方块未被抬起','已记录本轮结果，仅保留成功阶段的人工标签。可在同一场景重试。','同场景重试']
  };
  const d=descriptions[st];
  text('badge','●　'+d[0]);text('title',d[1]);text('note',d[2]);text('action',d[3]);
  for(const id of ['badge','instructions'])$(id).classList.toggle('warn',ask||st==='lost');
  $('action').disabled=st==='contact'||(move&&(s.human||m==='A'))||(ready&&!manual&&!model&&st!=='won');
  show('skip',ask);
  text('uncertainty',s.spread==null?'—':s.spread+' mm'+('CD'.includes(s.mode)?' / 阈值 '+s.limit:''));
  $('bar').style.width=Math.min(100,(s.spread||0)/(s.limit||12)*100)+'%';
  $('bar').style.background=ask?'#e88741':'';
  const target=st==='manual'?point:!ready?s.aim:null;
  text('position',target?'X '+Math.round(target[0]*1000)+'　Y '+Math.round(target[1]*1000)+' mm':'# '+s.seed);
  draw(s.q,s.goal,target);
  text('labels',n);text('corrections',n-db.count);
  text('learning',!model?(n?'可训练基础模型':'等待示范数据'):'V'+model.version+' · 已训练 '+model.count+' 条标签');
  text('score',score?score.successes+'/40':'—');
  text('train',m==='A'?'训练基础模型':'训练 '+m+' 组');
  $('train').disabled=!ready||!n;
  $('eval').disabled=!ready||!model;
  clearTimeout(timer);
  if((move||st==='contact')&&!paused)timer=setTimeout(()=>act('tick'),76);
}
function reset(random){
  if(!idle()&&!confirm('放弃当前未完成的回合？'))return;
  act('reset',{seed:random?4+Math.floor(Math.random()*9996):Number($('seed').value)});
}
function action(){
  if(!s||$('action').disabled||replaying||busy)return;
  if(s.status==='won')return reset(true);
  if(idle())return act('start',{mode:manual?'demo':mode(),base:Number($('base').value)});
  if(s.status==='manual')return act('confirm',{point});
  act('take');
}
function select(pt){
  if(s?.status!=='manual'||busy||replaying)return;
  point=pt.map((v,i)=>Math.max(i?-.21:-.31,Math.min(i?.21:.31,v)));
  render();
}
pick(select);
$('action').onclick=action;
$('skip').onclick=()=>act('skip');
$('demo').onclick=()=>{manual=true;render()};
$('auto').onclick=()=>{manual=false;render()};
$('method').onchange=render;$('base').oninput=render;
$('reset').onclick=()=>reset(false);$('random').onclick=()=>reset(true);
$('train').onclick=()=>act('train',{mode:mode()});
$('eval').onclick=()=>act('eval',{mode:mode()});
$('switch').onclick=()=>act('switch');
$('guide').onclick=()=>{paused=true;clearTimeout(timer);$('help').showModal()};
$('help').onclose=()=>{paused=false;if(!replaying&&s)render()};
document.addEventListener('keydown',e=>{
  if(!s||paused||replaying||$('work').hidden||['INPUT','SELECT'].includes(e.target.tagName))return;
  const k=e.key.toLowerCase();
  if(k===' '||k==='t'){
    e.preventDefault();
    if(!e.repeat&&(k===' '||['approach','ask'].includes(s.status)))action();
  }else if('wasd'.split('').includes(k)&&s.status==='manual'){
    const size=e.shiftKey?.012:.003;
    select([point[0]+size*((k==='d')-(k==='a')),point[1]+size*((k==='w')-(k==='s'))]);
  }
});
function page(log){
  show('work',!log);show('log',log);
  $('records').classList.toggle('selected',log);$('desk').classList.toggle('selected',!log);
}
$('desk').onclick=()=>page(false);
$('records').onclick=()=>{
  if(!db||!idle()||replaying||busy)return;
  page(true);
  text('summary',(db.example?'示例区 · 含 4 条脚本示范，勿计入人工组':'人工区')+'　共 '+db.history.length+' 回合，人工操作时间仅统计选点用时。');
  $('rows').replaceChildren();
  $('groups').replaceChildren();
  for(const m of 'ABCD'){
    const episodes=db.history.filter(r=>r.mode===m);
    if(!episodes.length)continue;
    const plans=episodes.flatMap(r=>r.events).filter(e=>e.kind==='plan');
    const requests=plans.filter(e=>e.ask);
    const row=$('groups').insertRow();
    for(const value of [m,episodes.filter(r=>r.success).length+' / '+episodes.length,
      episodes.reduce((n,r)=>n+r.takes,0),requests.length,
      requests.length?requests.filter(e=>e.would_fail).length+' / '+requests.length:'—',
      'CD'.includes(m)?plans.filter(e=>e.would_fail&&!e.ask).length:'—'])
      row.insertCell().textContent=value;
  }
  for(const r of [...db.history].reverse()){
    const row=$('rows').insertRow();
    for(const value of [r.seed,r.mode==='demo'?'示范':r.mode,r.version?'V'+r.version:'—',
         r.success?'成功':r.lifted?'放置失败':'抓取失败',r.asks,r.takes,r.human_s+' s',r.elapsed_s+' s',r.samples.length])
      row.insertCell().textContent=value;
    const button=document.createElement('button');button.textContent='▷ 回放';
    button.onclick=()=>replay(r.id);row.insertCell().append(button);
  }
  $('chart').replaceChildren();
  if(!db.metrics.length)text('chart','暂无测试。训练后点击「独立测试」开始评估。');
  for(const r of db.metrics){
    const card=document.createElement('div');
    card.textContent=r.mode+' · V'+r.version;
    for(const [i,name] of ['常规','边界'].entries()){
      const pct=r.rows.slice(i*20,(i+1)*20).filter(x=>x.success).length*5;
      const span=document.createElement('span'),bar=document.createElement('i');
      span.textContent=name+' '+pct+'%';bar.style.width=pct+'%';
      span.append(bar);card.append(span);
    }
    $('chart').append(card);
  }
};
$('export').onclick=()=>{
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([JSON.stringify(db,null,2)],{type:'application/json'}));
  a.download=(db.example?'example':'human')+'-results.json';a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),5000);
};
function endReplay(){
  clearTimeout(timer);replaying=false;
  show('stopReplay',false);show('action',true);
  for(const id of ['random','reset','seed'])$(id).disabled=false;
  render();
}
$('stopReplay').onclick=endReplay;
async function replay(id){
  if(replaying)return;
  replaying=true;
  try{
    const {frames,goal,row}=await post('replay',{id});
    page(false);show('action',false);show('stopReplay',true);
    for(const id of ['demo','auto','reset','random','seed','switch','records','train','eval','method','base'])$(id).disabled=true;
    text('badge','▷　轨迹回放');text('title','场景 #'+row.seed+' · '+(row.success?'成功':'失败'));
    text('note','按仿真帧播放，不计人工思考时间。回放不会写入数据。');
    text('counts',row.asks+' / '+row.takes);
    text('uncertainty','—');$('bar').style.width='0%';$('seed').value=row.seed;
    let i=0;
    function frame(){
      if(!replaying)return;
      const evt=row.events.findLast(e=>e.frame<=i && e.point);
      draw(frames[i],goal,evt?.point);
      text('step',evt?.phase?'02 放置':'01 抓取');
      text('position',(++i)+' / '+frames.length);
      if(i<frames.length)timer=setTimeout(frame,40);
    }
    frame();
  }catch(e){replaying=false;notify(e.message)}
}
act('state');
