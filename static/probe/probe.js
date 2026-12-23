import {render,enableDrag} from '../shared/rig.js';
const $=id=>document.getElementById(id);
const txt=(id,v)=>$(id).textContent=v;
const ids='ABC';
const fixedModels=['slip','retry_force'];
const methods={slip:'滑移估重网络',retry_force:'复测力公式',learned:'预训练网络',local:'本机最新训练',active:'规则 · 自主选点',fixed:'固定顺序 + 复测',force_only:'仅测力'};
const initial={items:8,layout_seed:4,shape:'cup',loads:[0,140,360],friction:[1.25,1.15,1.1],target:200,objective:'threshold',strategy:'learned',errors:1,noise:.1,budget:6,seed:42};
initial.push_policy='network';
let config=structuredClone(initial),random=false,forget=false,s,timer,notifyTimer,locked=false;
let dirty=false,queued=false,switching=false;
let pending=null,pumping=false,dragging=false,ending=false;
function schedule(){
  clearTimeout(timer);
  if(!dragging&&s?.status==='running')timer=setTimeout(()=>act('tick'),65);
}
enableDrag(()=>s&&s.config.items>=0&&s.status!=='finished'&&!s.carrying&&!s.clearing&&!ending&&!switching,async(index,xy,release)=>{
  if(ending)return;
  dragging=true;ending=release;
  clearTimeout(timer);
  pending={index,xy,release};
  if(pumping)return;
  pumping=true;
  while(pending){
    if(locked){await new Promise(resolve=>setTimeout(resolve,12));continue}
    const next=pending;pending=null;
    await act('drag',next);
  }
  pumping=false;
  if(ending){
    dragging=false;ending=false;schedule();
  }
});
function toast(message){
  clearTimeout(notifyTimer);$('toast').hidden=false;txt('toast',message);
  notifyTimer=setTimeout(()=>$('toast').hidden=true,3500);
}
async function post(op,extra={}){
  const response=await fetch('/probe',{method:'POST',headers:{'Content-Type':'application/json','X-Lab':'1'},body:JSON.stringify({op,...extra})});
  const json=await response.json();
  if(!response.ok)throw Error(json.error||'请求失败');
  return json;
}
// Flask can serve freshly edited JS from a Python process started before
// movable layouts existed. Map its 27-value frame to the fixed tabletop.
function readProbeState(raw){
  if(!raw?.config||!Array.isArray(raw.frame)||raw.frame.length<27||
     !Array.isArray(raw.memory)||raw.memory.length!==3||!raw.events?.length){
    throw Error('实验状态不完整，请重新启动实验室。');
  }
  const legacy=!Number.isInteger(raw.config.items);
  const items=legacy?-1:raw.config.items;
  if(raw.frame.length!==27+7*Math.max(items,0)){
    throw Error('桌面布局与仿真数据不匹配，请重新启动实验室。');
  }
  return {...raw,legacy,
    config:{...raw.config,items,layout_seed:raw.config.layout_seed??initial.layout_seed},
    blocked:raw.blocked??{},risks:raw.risks??[null,null,null],
    interventions:raw.interventions??0,sim_time:raw.sim_time??raw.reading?.[0]??0,
    prior:raw.prior??[{}, {}, {}]
  };
}
async function act(op,extra={}){
  if(dragging&&op!=='drag')return;
  if(locked&&op==='tick')return;
  while(locked)await new Promise(resolve=>setTimeout(resolve,20));
  locked=true;clearTimeout(timer);
  try{
    s=readProbeState(await post(op,extra));
    if(op==='start')queued=false;
    if(op==='state'&&s.status==='ready'){
      for(const k of ['items','layout_seed','shape'])config[k]=s.config[k];
      setTask();
    }
    if(op==='state'&&s.status!=='ready'){Object.assign(config,s.config);setTask()}
    if(op==='state'&&['ready','finished'].includes(s.status)){
      const model=new URL(location.href).searchParams.get('model');
      const push=new URL(location.href).searchParams.get('push');
      if(['network','local','rule'].includes(push)){
        config.push_policy=push;history.replaceState(null,'','/');
        toast('下轮推障 · '+{local:'本机最新训练',network:'预训练网络',rule:'几何规则'}[push]);
      }
      if(fixedModels.includes(model)||model==='active'){
        Object.assign(config,initial,{items:-1,strategy:model,loads:[40,360,140],friction:[.71,.62,.78]});
        forget=true;
        setTask();
        history.replaceState(null,'','/probe');
        if(s.config.items!==-1||s.config.shape!==config.shape||s.status!=='ready'){
          s=readProbeState(await post('scene',{items:-1,shape:config.shape,layout_seed:config.layout_seed}));
        }
        toast('低摩擦对照 · '+methods[model]+' · 已忽略历史');
      }
      if(['local','learned'].includes(model)){
        config.strategy=model;
        history.replaceState(null,'','/probe');
        toast('下轮使用'+methods[model]);
      }
    }
    display();
    return true;
  }catch(e){toast(e.message);return false}
  finally{
    locked=false;
    schedule();
  }
}
function scope(el=$('trace'),values=s?.trace){
  const w=el.clientWidth,h=el.clientHeight;
  if(!w||!s)return;
  const ctx=el.getContext('2d'),d=devicePixelRatio;
  el.width=w*d;el.height=h*d;ctx.scale(d,d);
  const x=i=>28+(w-58)*i/51,y=v=>h-18-(h-29)*(v+1)/8;
  ctx.font='11px Consolas,monospace';ctx.fillStyle='#687981';
  ctx.textBaseline='middle';
  for(let v=0;v<=6;v+=2){
    ctx.strokeStyle='#dfe6e9';ctx.beginPath();ctx.moveTo(28,y(v));ctx.lineTo(w-30,y(v));ctx.stroke();
    ctx.fillText(v,5,y(v));ctx.fillText(v*4,w-23,y(v));
  }
  for(let i=0;i<=50;i+=10){
    ctx.fillText((i*.04).toFixed(1)+'s',x(i)-12,h-6);
    ctx.fillRect(x(i),y(0),.7,4);
  }
  if(!values?.length){
    ctx.textAlign='center';ctx.fillText('等待首个试提周期',w/2,y(3));return;
  }
  ctx.fillStyle='#14737910';ctx.fillRect(x(46),5,x(51)-x(46),h-24);
  for(const [j,color,scale] of [[2,'#187687',4],[1,'#c64c1a',1]]){
    ctx.beginPath();ctx.strokeStyle=color;ctx.lineWidth=1.85;
    values.forEach((row,i)=>ctx.lineTo(x(i),y(row[j]/scale)));ctx.stroke();
  }
}
new ResizeObserver(()=>scope()).observe($('scope'));
function summary(){
  const c=s.status==='ready'?config:s.config;
  txt('goal',taskLabel(c));
  txt('budget','试探 '+s.count+' / '+c.budget);
  txt('method',methods[c.strategy]);
  $('beliefs').innerHTML=s.memory.map((b,i)=>{
    const n=b.mean,prior=s.prior[i]?.mean;
    const pos=v=>Math.min(100,v/5)+'%';
    const meta=n==null?(b.failures?'读数无效':'待测'):b.fresh?'± '+(1.96*b.sd).toFixed(1)+' g':'历史 · 待复核';
    const line=c.objective==='max'?'':'<i style="left:'+pos(c.target)+'"></i>';
    return '<div class="belief '+(i===s.focus?'active':'')+'"><div class="section"><div class="flex"><b>'+ids[i]+'</b><span class="meta">'+meta+'</span>'+
      (s.blocked[i]?'<small class="obstruct">'+s.blocked[i]+'</small>':'')+
      (b.change!=null?'<small class="change">修正 '+(b.change>0?'+':'')+b.change+' g</small>':'')+
      '</div><div class="flex">'+(s.reveal?'<small>真值 '+s.reveal.loads[i]+' g</small>':'')+
      '<strong>'+(n==null?'—':n.toFixed(1))+'</strong></div></div><div class="track">'+
      (n!=null?'<span class="'+(b.fresh?'now':'')+'" style="width:'+pos(n)+'"></span>':'')+
      (prior!=null?'<em title="上轮 '+prior+' g" style="left:'+pos(prior)+'"></em>':'')+line+'</div></div>';
  }).join('');
}
function display(){
  render(s);summary();scope();
  const running=s.status==='running',finished=s.status==='finished',wait=s.status==='budget',idle=finished||s.status==='ready';
  const fixed=s.config.items<0;
  for(const option of $('strategy').options){
    if(fixedModels.includes(option.value))option.disabled=!fixed;
  }
  $('items').value=s.config.items;
  $('items').disabled=$('resetLayout').disabled=!idle||s.legacy;
  $('layoutSeed').disabled=s.legacy;
  $('shuffle').disabled=!idle||fixed;
  txt('layoutInfo',(fixed?'固定工位':'布局 '+s.config.layout_seed)+'　干预 '+s.interventions+' 次'+(s.push_count?'　自主清障 '+s.push_count+' 次':''));
  const blocked=s.status==='blocked';
  $('hint').classList.toggle('warn',s.legacy||blocked||s.tray_busy||!!Object.keys(s.blocked).length);
  txt('dragHint',fixed?'固定工位用于复现原实验，切换随机布局可拖动。':finished?'本轮已结束 · 点击复原重新布置':blocked?'旧版服务不支持自主清障，请打开新版实验室':s.clearing?'自主清障中 · 推移后自动复扫':s.carrying?'交付中 · 已锁定桌面':s.tray_busy?'交付区被占用 · 将自动规划清障':'拖动物体施加干扰 · 松开后自动复扫');
  if(s.legacy)txt('dragHint','旧版服务仅支持固定工位。重新双击「启动实验室」即可打开新版，当前记录仍保留在本页。');
  txt('riskInfo',fixed?'':'碰撞风险　'+Array.from(ids,(v,i)=>v+' '+(s.risks[i]==null?'—':Math.round(s.risks[i]*100)+'%')).join('　'));
  txt('trial','RUN '+String(s.run).padStart(3,'0'));
  txt('stage',s.status==='paused'?'已暂停':s.stage);
  txt('conn','本地仿真已连接');
  txt('clock',s.sim_time.toFixed(2)+' s');
  txt('force',s.trace.length?s.trace.at(-1)[1].toFixed(2)+' N':'— N');
  txt('lift',s.trace.length?s.trace.at(-1)[2].toFixed(1)+' mm':'— mm');
  txt('decision',s.reveal?(s.reveal.success?'盲测通过':!s.reveal.has_target?'无达标样本':'未完成交付'):finished?'本轮结论':'当前判断');
  const last=s.events.at(-1);
  txt('reason',last.message);
  txt('start',blocked?'复扫继续':running?'暂停':wait?'追加一次':s.status==='paused'?'继续':finished?'下一轮盲测':'开始盲测');
  $('start').disabled=wait&&s.config.budget>=12;
  $('settings').disabled=!idle;
  taskFeedback();
  $('stop').hidden=idle;
  $('review').hidden=!finished;
  $('truth').disabled=!!s.reveal;
  $('export').disabled=!s.reveal;
  txt('truth',s.reveal?'已揭示真值':'揭示真值');
  const log=$('events');
  if(log.dataset.key!==s.run+'-'+s.events.length+'-'+last.message){
    log.dataset.key=s.run+'-'+s.events.length+'-'+last.message;
    log.replaceChildren();
    for(const e of [...s.events].reverse()){
      const row=document.createElement('div');row.className='entry'+(['拒收','请求','修正','干预','清障'].includes(e.tag)?' warn':'');
      for(const [tag,value] of [['time',e.t.toFixed(2)+'s'],['b',e.tag],['span',e.message]]){
        const node=document.createElement(tag);node.textContent=value;row.append(node);
      }
      log.append(row);
    }
    log.scrollTop=0;
  }
}
function taskLabel(c){
  return (c.shape==='cup'?'水杯':'食品盒')+(c.objective==='max'?' · 最大净重':' · ≥ '+c.target+' g');
}
function taskFeedback(){
  if(!s)return;
  const active=!['ready','finished'].includes(s.status);
  txt('apply',active?'设为下轮 ↵':'应用指令 ↵');
  $('taskNote').hidden=!active&&!dirty&&!queued;
  $('switchTask').hidden=!active||(!queued&&!dirty);
  $('switchTask').disabled=switching;
  txt('taskText',dirty?(active?'可设为下轮，或结束本轮后立即切换。':'点击开始会直接采用输入的新任务。'):
    queued?'下一轮　'+taskLabel(config):'执行中可编辑下一轮任务，本轮数据仍按原目标评估。');
}
$('task').oninput=()=>{dirty=true;taskFeedback()};
function setTask(){
  dirty=false;
  $('task').value=(config.shape==='cup'?'我渴了，':'我饿了，')+(config.objective==='max'?'找最重的样本':'找净重至少 '+config.target+' 克的样本');
}
function scene(){
  const {items,shape,layout_seed}=config;
  return act('scene',{items,shape,layout_seed});
}
$('items').onchange=()=>{
  config.items=+$('items').value;
  if(config.items!==-1&&fixedModels.includes(config.strategy)){
    config.strategy='learned';
    toast('自由布局使用原预训练网络');
  }
  scene();
};
$('shuffle').onclick=()=>{config.layout_seed=Math.floor(Math.random()*1000000);scene()};
$('resetLayout').onclick=scene;
function update(){
  queued=s.status!=='ready';
  if(!s.legacy&&s.status==='ready'&&(config.shape!==s.config.shape||config.layout_seed!==s.config.layout_seed))scene();
  else if(s.status==='ready')summary();
  taskFeedback();
  toast((queued?'已设为下一轮 · ':'任务已设置 · ')+taskLabel(config));
}
function readTask(){
  const t=$('task').value.trim().normalize('NFKC');
  if(/最轻|最少|不超过|至多|小于|低于|少于|最多\s*\d|最小/.test(t))return toast('当前支持最低净重或最重样本，请调整任务。');
  if(/渴|杯|水|喝/.test(t)&&/饿|食|盒|吃/.test(t))return toast('每轮只选一种容器，请单独指定水杯或食品盒。');
  if(/[.负-]\s*\d|\d+\s*(kg|公斤|千克)/i.test(t))return toast('请用整数克表示净重，例如 250 克。');
  const m=t.match(/(\d+)\s*(克|g|毫升|ml)/i);
  if(!m&&!/渴|饿|杯|水|吃|喝|食|盒|重|最多/.test(t))return toast('试试“我渴了”或“找最重的食品盒”');
  if(m&&(+m[1]<10||+m[1]>470))return toast('净重范围为 10–470 克');
  if(/不渴|不饿|不要|不想|取消/.test(t))return toast('未更改任务。请直接描述要找的样本和重量。');
  if(/渴|杯|水|喝/.test(t))config.shape='cup';
  else if(/饿|食|盒|吃/.test(t))config.shape='box';
  config.objective=/最重|最多/.test(t)?'max':'threshold';
  if(m)config.target=+m[1];
  dirty=false;
  return true;
}
$('instruction').onsubmit=e=>{
  e.preventDefault();
  if(s&&readTask())update();
};
$('switchTask').onclick=async()=>{
  if(switching||dragging||(dirty&&!readTask()))return;
  switching=true;queued=true;taskFeedback();
  try{
    if(s.status!=='finished'&&!await act('stop'))return;
    await act('start',{config,random,forget});
  }finally{switching=false;taskFeedback()}
};
$('start').onclick=()=>{
  if(!s||switching)return;
  if(s.status==='blocked')return act('rescan');
  if(s.status==='budget')return act('extend');
  if(['running','paused'].includes(s.status))return act('pause');
  if(dirty&&!readTask())return;
  act('start',{config,random,forget});
};
$('stop').onclick=()=>act('stop');
$('truth').onclick=()=>act('reveal');
$('export').onclick=async()=>{
  const obj=await post('export'),a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([JSON.stringify(obj,null,2)],{type:'application/json'}));
  a.download='probe-runs-'+s.run+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),500);
};
function fill(c,rand,clear){
  for(const k of ['noise','errors','seed','shape','strategy','push_policy','target','objective'])$(k).value=c[k];
  $('layoutSeed').value=c.layout_seed;
  $('budgetBox').value=c.budget;
  $('random').checked=rand;$('forget').checked=clear;
  for(let i=0;i<3;i++){$('m'+i).value=c.loads[i];$('u'+i).value=c.friction[i]}
  $('random').onchange();
}
$('random').onchange=()=>{
  $('hiddenParams').hidden=$('random').checked;
  for(const field of document.querySelectorAll('#hiddenParams input'))field.disabled=$('random').checked;
};
$('settings').onclick=()=>{fill(config,random,forget);$('setup').showModal()};
$('defaultCase').onclick=()=>fill(initial,false,false);
$('swap').onclick=()=>{const a=$('m0'),c=$('m2');[a.value,c.value]=[c.value,a.value]};
$('parameters').onsubmit=e=>{
  e.preventDefault();
  random=$('random').checked;forget=$('forget').checked;
  for(const k of ['shape','strategy','push_policy','objective'])config[k]=$(k).value;
  for(const k of ['noise','errors','seed','target'])config[k]=+$(k).value;
  config.layout_seed=+$('layoutSeed').value;
  config.budget=+$('budgetBox').value;
  if(!random)for(let i=0;i<3;i++){config.loads[i]=+$('m'+i).value;config.friction[i]=+$('u'+i).value}
  $('setup').close();setTask();update();
};
$('guide').onclick=()=>$('manual').showModal();
$('detail').onclick=()=>{
  if(!s)return;
  $('rows').innerHTML='<table><thead><tr><th>工位</th><th>夹持</th><th>净力 N</th><th>抬升 mm</th><th>净重 g</th><th>判定</th></tr></thead><tbody>'+
    s.samples.map(r=>'<tr><td><button>'+ids[r.i]+' ↗</button></td><td>'+['一档','四档','二档','三档'][r.grip]+'</td><td>'+r.force.toFixed(3)+'</td><td>'+r.lift.toFixed(2)+'</td><td>'+(r.estimate??'—')+'</td><td>'+r.reason+'</td></tr>').join('')+
    '</tbody></table>';
  const samples=s.samples;
  const extra=document.createElement('div');
  extra.innerHTML=samples.length?'<p>选择上表中的工位，复查试提信号。橙色为净力（N），青色为离桌高度（mm）。</p><div style="position:relative;height:170px;margin-top:10px"><canvas id="past"></canvas></div><p id="basis"></p><p id="calculation"></p>':'<p>还没有完成一次试提。此处显示打开时的观测快照。</p>';
  $('rows').after(extra);
  $('log').onclose=()=>extra.remove();
  $('log').showModal();
  const buttons=$('rows').querySelectorAll('button');
  buttons.forEach((button,j)=>button.onclick=()=>{
    const r=samples[j];
    buttons.forEach((b,k)=>b.classList.toggle('accent',k===j));
    scope($('past'),r.trace);
    const scores=Object.entries(r.scores).map(([i,v])=>ids[i]+' '+v.toFixed(3)).join('　');
    txt('basis','第 '+(j+1)+' 次 · '+(scores?'候选收益评分　'+scores:
      (['active','local','learned',...fixedModels].includes(s.config.strategy)?'上次试提未通过，直接复测。':'固定顺序，不计算选点收益。')));
    if(r.prediction){
      const p=r.prediction;
      if(p.estimator==='slip'){
        txt('calculation','滑移网络根据试提和保持阶段的 30 帧力与深度预测净重 '+p.mass.toFixed(1)+' g，验证集均方根误差 '+p.sd.toFixed(1)+' g。');
        return;
      }
      const actions=p.actions?'　各档得分（1–4） '+p.actions.map(v=>(v*100).toFixed(1)+'%').join(' / '):'';
      txt('calculation','网络稳定性 '+(p.stable*100).toFixed(1)+'%　'+(r.accepted?'净重预测 '+p.mass.toFixed(1)+' g，融合后 '+r.estimate+' g':'未采纳净重')+actions+(p.force_gap!=null?'　测力偏差 '+p.force_gap.toFixed(2)+' N / 上限 '+p.force_limit.toFixed(2)+' N':''));
      return;
    }
    txt('calculation',r.accepted?'按净力换算的本次净重为 '+(r.force*1000/9.81-90).toFixed(1)+' g。结合先验并限制非负后为 '+r.estimate+' g。':
      r.reason+'，此读数不参与载荷估计。');
  });
  if(buttons.length)buttons[buttons.length-1].click();
};
document.querySelectorAll('[data-close]').forEach(b=>b.onclick=()=>b.closest('dialog').close());
act('state');
