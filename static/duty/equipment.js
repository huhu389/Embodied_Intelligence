import {update,controls,inspect,inspectRack} from './view.js';
const $=id=>document.getElementById(id);
const make=(tag,text,cls='')=>{const el=document.createElement(tag);el.textContent=text;el.className=cls;return el};
const slot=a=>a.family+'0'+(a.cell+1);
const cell=a=>slot(a)+(a.cell%2?' · 上层':' · 下层');
const index=code=>s.items.findIndex(o=>o.name===code);
function bottom(i){
  return Math.max(0,Math.round(1000*s.frame[14+7*i]-s.items[i].h/2));
}
const activeTask=code=>s.lanes.find(t=>t.code===code)||(s.target===code&&!s.lanes.length?{phase:s.phase}:null);
const pending=a=>a.status==='待扫码'||a.status==='已归还待入库';
const time=t=>t?t.slice(5,19).replace('T',' '):'—';
const seed=()=>Math.floor(Math.random()*1000000);
let s,mode='stock',timer,busy=false,previous='',lastScanner='',lastCounts='';

function table(){
  if(!s)return;
  const stock=mode==='stock',loans=mode==='loans';
  const heads=stock?['设备条码','装备名称','专属库位','登记状态','当前位置','领用民警','警号','领用时间']:
    loans?['设备条码','装备名称','民警','警号','单位','状态','领用时间','归还时间']:['设备条码','时间','操作','详情'];
  const tr=make('tr','');
  tr.append(...heads.map(v=>make('th',v)));
  $('head').replaceChildren(tr);
  const records=stock?s.assets:loans?s.history:s.events;
  const query=$('search').value.toLowerCase().trim();
  const lines=[];
  for(const r of records){
    const a=s.assets.find(x=>x.code===r.code),name=a?s.types[a.family]:'—';
    const active=s.running&&activeTask(r.code);
    let values;
    if(stock){
      let location={'待扫码':'归还台','已归还待入库':'待归位','在库':cell(a),'已领用':'随警在外'}[a.status];
      if(active)location=active.phase;
      if(s.failed&&r.code===s.target)location='待恢复';
      values=[r.code,name,cell(a),r.badge?'已领用':s.reserved.includes(r.code)?'出库中':r.status==='在库'?'在库':'已归还',location,r.officer,r.badge,time(r.issued)];
    }else if(loans){
      values=[r.code,name,r.officer,r.badge,r.unit,r.returned?'已归还':'已领用',time(r.issued),time(r.returned)];
    }else values=[r.code,time(r.at),r.action,r.detail];
    if(!values.join(' ').toLowerCase().includes(query))continue;
    const line=make('tr','',active?'current':'');
    for(const v of values){
      const td=make('td',v||'—');
      if(['在库','已归还','已领用'].includes(v))td.replaceChildren(make('span',v,v==='已领用'?'':'free'));
      if(stock&&line.childElementCount===2){
        const link=make('button',v,'link');
        link.onclick=()=>{inspectRack(a);$('view').scrollIntoView({block:'center'})};
        td.replaceChildren(link);
      }
      line.append(td);
    }
    lines.push(line);
  }
  $('rows').replaceChildren(...lines);
  $('caption').textContent='显示 '+lines.length+' 条　·　'+(stock?'扫码前仍属已领用，核验入位后才计入可领库存。':loans?'最近 32 笔，导出包含全部借还记录。':'最近 30 条，按时间倒序。');
}
function scanner(){
  const r=s.reader;
  const key=JSON.stringify(r);
  if(lastScanner===key)return;
  lastScanner=key;
  const ctx=$('barcode').getContext('2d');
  ctx.fillStyle='white';ctx.fillRect(0,0,324,120);
  const row=s.assets.find(x=>x.code===r?.code);
  const bars=s.items.find(x=>x.name===r?.label)?.bars;
  if(r?.ok&&row){
    if(bars){
      ctx.fillStyle='#142633';
      [...bars].forEach((c,i)=>{if(c==='1')ctx.fillRect(28+i*4,8,4,72)});
    }
    ctx.fillStyle='#142633';ctx.font='bold 33px monospace';ctx.textAlign='center';ctx.fillText(r.code,162,111);
    $('readout').replaceChildren(make('b',r.kind+' · '+s.types[row.family]),document.createTextNode('专属库位 '+cell(row)+'　校验通过'));
  }else{
    ctx.fillStyle='#e3eaec';
    for(let i=0;i<22;i++)ctx.fillRect(20+i*13,18,i%3===0?7:3,82);
    $('readout').replaceChildren(make('b',r?'识读失败':'等待扫描'),document.createTextNode(r?'原领用记录保持不变':'腕部对准后自动读取'));
  }
}
function inventory(){
  const waiting=s.assets.filter(pending);
  $('total').textContent=s.assets.length;
  $('ready').textContent=s.assets.filter(a=>a.status==='在库').length-s.reserved.length;
  $('reservedBox').hidden=!s.reserved.length;
  $('reserved').textContent=s.reserved.length;
  $('loaned').textContent=s.assets.filter(a=>a.badge).length;
  $('stored').textContent=s.assets.filter(a=>a.status==='已归还待入库').length;
  $('waiting').textContent=waiting.length+' 件';
  $('queue').replaceChildren(...waiting.map(a=>{
    const row=make('div','','bar'+(activeTask(a.code)?' current':''));
    const code=make('button',a.code,a.covered?'covered':'');
    code.disabled=s.running||s.failed||a.status!=='待扫码';
    code.title=a.covered?'移除遮挡':'模拟遮挡此条码';
    code.onclick=()=>run('cover',{code:a.code});
    const name=make('button',s.types[a.family],'inspect');
    name.title='近看 '+slot(a);
    name.onclick=()=>inspect(index(a.code));
    row.append(code,name,make('small',a.covered?'条码遮挡':a.officer||'已归还'));
    const pos=make('button','Z '+bottom(index(a.code))+' mm','moveGear');
    pos.title='设置 '+slot(a)+' 的位置、角度与堆叠';
    pos.dataset.code=a.code;pos.disabled=code.disabled;
    pos.onclick=()=>edit(index(a.code));
    row.append(pos);
    return row;
  }));
  if(!waiting.length)$('queue').append(make('p','台面已清空。点击「放回装备」选择本次实际交回的物品。','hint'));
  $('drop').disabled=s.running||s.failed||!s.assets.some(a=>a.status==='已领用')||waiting.some(a=>a.status!=='待扫码');
  $('shuffle').disabled=s.running||s.failed||!waiting.length||waiting.some(a=>a.status!=='待扫码');
  $('orbit').disabled=$('shuffle').disabled;
  $('receive').disabled=s.running||s.failed||!waiting.length;
  const numbers=Object.keys(s.types).map(f=>s.assets.filter(a=>a.family===f&&a.status==='在库'&&!s.reserved.includes(a.code)).length);
  if(lastCounts!==numbers.join()){
    lastCounts=numbers.join();
    $('counts').replaceChildren(...Object.entries(s.types).map(([key,name],i)=>{
      const label=make('label',name,'bar'),n=numbers[i];
      const select=make('select','');select.name=key;
      for(let k=0;k<=n;k++)select.add(new Option(k+' 件',k));
      label.append(make('small','可领 '+n),select);return label;
    }));
  }
  for(const el of $('issue').elements)el.disabled=s.running||s.failed;
  table();
}
function render(data){
  s=data;update(s);
  $('phase').textContent=s.paused?'已暂停':(s.arm===null?'':s.arm?'右臂 · ':'左臂 · ')+s.phase;
  $('strategy').value=s.strategy;
  $('challenge').disabled=s.running||s.failed||(s.stress===null&&!s.assets.some(a=>a.status==='待扫码'));
  $('challenge').textContent=s.stress===null?'开启压力场景':'退出压力场景';
  $('impact').hidden=s.stress!==null;
  $('impact').disabled=$('challenge').disabled;
  $('scenario').textContent=s.stress===null?'遮挡 · 随机外力':(s.impact?'低摩擦撞击 ':'压力场景 ')+s.stress;
  const r=s.recovery;
  $('feedback').textContent='移障 '+(r.cleared||0)+'　干扰 '+(r.impulses||0)+'　复扫 '+(r.rescans||0)+'　重抓 '+(r.regrip||0)+'　调速 '+(r.adapted||0);
  $('strategy').disabled=s.running||s.failed;
  for(const [arm,id] of ['leftArm','rightArm'].entries()){
    const job=s.lanes.find(t=>t.arm===arm)||(arm===s.arm&&s.running?{phase:s.phase,code:s.target}:null);
    const el=$(id);
    el.classList.toggle('working',!!job);
    el.textContent=(arm?'右臂':'左臂')+'　'+(job?(job.code||'')+' · '+job.phase:'待机');
  }
  $('simTime').textContent=s.timing.sim.toFixed(1)+' s';
  $('overlapTime').textContent=s.timing.parallel.toFixed(1)+' s';
  $('cpuTime').textContent=s.timing.compute.toFixed(2)+' s';
  $('wristGap').textContent=s.timing.min_distance===null?'—':s.timing.min_distance+' mm';
  const a=s.arm;
  if(a!==null){
    const dx=s.wrists[a][0]-s.bases[a][0],dy=s.wrists[a][1]-s.bases[a][1];
    const deg=(Math.round(Math.atan2(dy,dx)*180/Math.PI)+360)%360;
    $('axes').textContent=deg+'°　R '+Math.round(Math.hypot(dx,dy)*1000)+' mm　Z '+Math.round(s.wrists[a][2]*1000)+' mm';
  }else $('axes').textContent='360° 双臂　/　1960 × 1120 mm';
  $('message').textContent=s.message;
  const p=s.pushes.at(-1);
  $('policy').textContent=s.policy+'　'+(p?
    '已推离 '+s.pushes.length+' 次　最近一次 '+p.count+' 个候选动作　间距 '+p.before+' → '+p.after+' mm':
    '表面间距小于 22 mm 时评估推离动作，堆叠时先取上层');
  const slides=Object.keys(s.trays).filter(k=>Math.abs(s.trays[k])>1);
  if(slides.length)$('policy').textContent=slides.map(k=>k+' 架侧移 '+Math.round(Math.abs(s.trays[k]))+' mm · '+(s.clearances[k]>=5?'通道余量 '+s.clearances[k]+' mm':'暂缓下探')).join('　　 ');
  for(const el of document.querySelectorAll('#queue .moveGear')){
    const i=index(el.dataset.code);
    if(i>=0)el.textContent='Z '+bottom(i)+' mm';
  }
  $('message').classList.toggle('error',s.failed||s.message.includes('未处理'));
  $('pause').disabled=!s.running;
  $('pause').textContent=s.paused?'继续':'暂停';
  $('recover').hidden=!s.failed;
  $('export').disabled=s.running||s.failed;
  const key=JSON.stringify([s.assets,s.reserved,s.target,s.phase,s.lanes,s.running,s.failed,s.events[0]?.id]);
  if(previous!==key){previous=key;inventory()}
  scanner();
  clearTimeout(timer);
  if(s.running&&!s.paused)timer=setTimeout(()=>run('tick'),28);
  else timer=setTimeout(()=>run('state'),1800);
}
async function run(op,args={}){
  if(busy){
    if(['tick','state'].includes(op))timer=setTimeout(()=>run('state'),500);
    else setTimeout(()=>run(op,args),55);
    return false;
  }
  busy=true;
  if(!['tick','state'].includes(op))$('error').hidden=true;
  try{
    const response=await fetch('/equipment',{method:'POST',headers:{'X-Lab':'1','Content-Type':'application/json'},body:JSON.stringify({op,...args})});
    const data=await response.json();
    if(!response.ok)throw Error(data.error||'请求失败');
    if(op==='benchmarks')report(data);
    else if(op==='export'){
      const link=document.createElement('a');
      link.href=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));
      link.download='equipment-'+new Date().toISOString().slice(0,10)+'.json';
      link.click();setTimeout(()=>URL.revokeObjectURL(link.href),2000);
    }else render(data);
    return true;
  }catch(e){
    $('error').hidden=false;$('error').textContent=e.message;
    clearTimeout(timer);timer=setTimeout(()=>run('state'),1000);
    return false;
  }finally{busy=false}
}
for(const id of ['receive','pause','recover','export'])$(id).onclick=()=>run(id);
for(const id of ['stock','loans','events'])$(id).onclick=()=>{
  mode=id;
  for(const tab of document.querySelectorAll('.inventory button'))tab.classList.toggle('chosen',tab.id===mode);
  table();
};
$('search').oninput=table;
for(const id of ['issueTab','returnTab'])$(id).onclick=()=>{
  $('returns').hidden=id==='issueTab';$('issue').hidden=id!=='issueTab';
  $('issueTab').classList.toggle('chosen',id==='issueTab');
  $('returnTab').classList.toggle('chosen',id==='returnTab');
};
function report(data){
  function grid(id,columns,rows){
    const table=make('table','');
    for(const [i,row] of [columns,...rows].entries()){
      const tr=make('tr','',i===rows.length?'current':'');
      tr.append(...row.map(v=>make(i?'td':'th',v)));
      table.append(tr);
    }
    $(id).replaceChildren(table);
  }
  const pct=n=>(100*n/data.n).toFixed(1)+'%';
  grid('pushTable',['策略','首选有效','最终成功','平均规划耗时'],
    [['rule','几何强规则'],['legacy','旧推障模型'],['learned','装备推障网络']].map(([key,title])=>{
      const r=data.push[key];
      return [title,pct(r.first),r.ok+' / '+data.n+'　'+pct(r.ok),r.mean_plan_ms+' ms'];
    }));
  $('testnote').textContent='共 '+data.n+' 组，最多试推 6 次。首选有效指第一个候选通过试推且实际执行成功。规划耗时受机器负载影响。';
  const all=Array.from($('strategy').options).reverse();
  const modes=all.filter(o=>data.batches.some(r=>r.mode===o.value));
  for(const key of ['stress','impact']){
    $(key+'Report').hidden=!data[key];
    if(data[key])grid(key+'Table',['策略','全部归位','完整借还','共同完成批次','平均用时'],all.filter(o=>data[key][o.value]).map(o=>{
      const r=data[key][o.value];
      return [o.text,r.returned+' / '+r.n,r.ok+' / '+r.n,r.common,r.seconds==null?'—':r.seconds+' s'];
    }));
  }
  grid('batchTable',['调度策略','完成批次','归还 (s)','领用 (s)','总计 (s)','双臂重叠 (s)'],modes.map(o=>{
    const runs=data.batches.filter(r=>r.mode===o.value);
    const ok=runs.filter(r=>r.receive.ok&&r.issue?.ok);
    const mean=f=>ok.length?(ok.reduce((a,r)=>a+f(r),0)/ok.length).toFixed(2):'—';
    return [o.value==='learned'?'装备模型 · 历史版':o.text,ok.length+' / '+runs.length,mean(r=>r.receive.sim),mean(r=>r.issue.sim),
      mean(r=>r.receive.sim+r.issue.sim),mean(r=>r.receive.parallel+r.issue.parallel)];
  }));
  $('benchmark').showModal();
}
$('compare').onclick=()=>run('benchmarks');
$('closeReport').onclick=()=>$('benchmark').close();
$('strategy').onchange=e=>run('strategy',{strategy:e.target.value});
$('orbit').onclick=()=>run('drop',{codes:[],seed:seed(),orbit:true});
$('shuffle').onclick=()=>run('drop',{codes:[],seed:seed()});
$('drop').onclick=()=>{
  const list=s.assets.filter(a=>a.status==='已领用');
  $('outside').replaceChildren(...list.map(a=>{
    const l=make('label',''),b=make('input','');b.type='checkbox';b.value=a.code;
    l.append(b,document.createTextNode([a.badge,a.officer,s.types[a.family],a.code].join('　')));
    return l;
  }));
  $('place').disabled=true;
  $('bring').showModal();
};
$('outside').onchange=()=>$('place').disabled=!$('outside').querySelector(':checked');
$('close').onclick=()=>$('bring').close();
$('selection').onsubmit=e=>{
  e.preventDefault();
  const codes=[...$('outside').querySelectorAll(':checked')].map(v=>v.value);
  $('bring').close();run('drop',{codes,seed:seed()});
};
$('issue').onsubmit=e=>{
  e.preventDefault();
  const {badge,officer,unit,...counts}=Object.fromEntries(new FormData(e.target));
  for(const k of Object.keys(counts))counts[k]=Number(counts[k]);
  run('issue',{badge,officer,unit,counts});
};
function edit(i){
  const form=$('placement'),o=s.items[i];
  form.dataset.code=o.name;
  $('itemTitle').textContent=s.types[o.family]+' · '+o.name;
  const support=$('support');
  support.replaceChildren(new Option('自由摆放',''));
  for(const a of s.assets){
    if(a.status==='待扫码'&&a.code!==o.name)support.add(new Option('叠放到 '+slot(a)+' · '+s.types[a.family]+' 上方',a.code));
  }
  function align(){
    const code=support.value||o.name,k=index(code);
    const a=s.assets.find(r=>r.code===code);
    const z=bottom(k)+(support.value?s.items[k].h+2:0);
    for(const [key,v] of Object.entries({x:a.x,y:a.y,z,yaw:a.yaw}))form.elements[key].value=v;
  }
  support.onchange=align;align();
  $('pose').showModal();
}
$('placement').onsubmit=e=>{
  e.preventDefault();
  const args={code:e.target.dataset.code};
  for(const [key,v] of new FormData(e.target))args[key]=Number(v);
  $('pose').close();run('move',args);
};
$('dismiss').onclick=()=>$('pose').close();
$('impact').onclick=()=>run('challenge',{seed:seed(),impact:true});
$('challenge').onclick=()=>run('challenge',{seed:s.stress===null?seed():null});
controls(edit,(i,x,y,z,live,code)=>run(live?'nudge':'move',{code,x,y,z}));
run('state');
