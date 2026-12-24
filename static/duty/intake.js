import {controls,update} from './view.js';
const $=id=>document.getElementById(id);
const labels={draft:'移交登记',processing:'逐件核验',review:'人工复核',sign:'清点签收',closed:'交接完成',aborted:'交接中止'};
const node=(tag,content)=>{const el=document.createElement(tag);el.textContent=content;return el};
let current,timer,record,inFlight=Promise.resolve();
function summary(s){
  const n=status=>s.rows.filter(r=>r.status===status).length;
  return '入位 '+s.received+'　暂存 '+n('已暂存')+'　退回 '+n('已退回')+'　拒收 '+n('拒收')+'　缺件 '+n('缺件');
}
function info(s){
  const h=s.header;
  return [node('p',h.case+'　'+h.cause),node('p',h.source+'　'+h.sender+' → '+h.receiver),node('p',summary(s))];
}
function paint(s){
  clearTimeout(timer);
  const changed=current?.stage!==s.stage;
  current=s;
  update(s);
  const draft=s.stage==='draft',done=['closed','aborted'].includes(s.stage);
  const row=s.rows[s.focus];
  $('title').textContent=labels[s.stage];
  $('phase').textContent=s.paused?'已暂停':(s.arm===null?'':s.arm?'右臂 · ':'左臂 · ')+s.phase;
  $('axes').textContent='Z   L '+Math.round((s.frame[3]+.38)*1000)+'   R '+Math.round((s.frame[9]+.38)*1000)+' mm';
  $('message').textContent=s.message;
  if(draft&&s.model&&!s.thinking)$('message').textContent+=' 当前核验顺序为'+s.order.map(i=>s.rows[i].desc).join(' → ')+'。';
  $('message').classList.toggle('error',['review','aborted'].includes(s.stage));
  $('seed').textContent='场景 '+String(s.seed).padStart(3,'0');
  $('pause').disabled=!s.running;
  $('pause').textContent=s.paused?'继续':'暂停';
  $('fresh').hidden=!(draft||done);
  $('fresh').disabled=s.thinking;
  $('abort').hidden=draft||done;
  $('archive').disabled=s.running||s.thinking;
  $('export').disabled=!s.batch||s.running;
  $('begin').hidden=!draft;
  for(const el of $('begin').elements)el.disabled=s.thinking;
  $('review').hidden=s.stage!=='review';
  $('sign').hidden=s.stage!=='sign';
  $('info').replaceChildren(...draft?[]:info(s));
  if(s.stage==='review'){
    const scale=row.location==='复核秤';
    $('issue').textContent=row.code+'　'+row.desc+'　'+(row.observed?
      '实物 '+row.observed.code+' / '+row.observed.seal+(row.observed.broken?' · 封签破损':''):'未找到对应封装件');
    for(const btn of $('review').querySelectorAll('button'))btn.hidden=(btn.value==='exclude')===scale;
  }
  $('count').textContent='应收 '+s.expected+' 件　现场 '+s.items.length+' 件';
  $('manifest').replaceChildren(...s.order.map(i=>{
    const r=s.rows[i],tr=document.createElement('tr');
    tr.className=r.reason?'exception':i===s.focus?'current':'';
    for(const text of [r.code,r.kind+' · '+r.desc,r.seal,(r.declared??'—')+' / '+(r.weight??'—'),r.status,r.location])tr.append(node('td',text));
    return tr;
  }));
  const values=s.readings,weight=values.length?values[values.length-1]:null;
  $('mass').textContent=weight===null?'—':(row?.weight!==null&&row?.weight!==undefined&&values.length===18?row.weight:weight).toFixed(1);
  $('difference').textContent=row?row.code+'　登记 '+(row.declared??'—')+' g　'+(row.delta===undefined?'采样 '+values.length+' / 18':'差值 '+(row.delta>0?'+':'')+row.delta+' g'):'接触力采样 · 空秤待机';
  $('line').setAttribute('points',values.map((v,i)=>(i*9)+','+Math.max(1,Math.min(45,23-(v-values[0])*5))).join(' '));
  if(changed||s.events.length!==$('events').childElementCount){
    $('events').replaceChildren(...s.events.slice().reverse().map(e=>{
      const box=node('div',''),text=node('span','');
      text.append(node('b',e.action+' · '+e.actor),document.createTextNode(e.detail));
      box.append(node('small',e.at.slice(11,19)),text);return box;
    }));
    if(!s.events.length)$('events').textContent='登记后自动记录每次核验、落点与人工处理。';
  }
  if((s.running&&!s.paused)||s.thinking)timer=setTimeout(()=>run('tick'),s.thinking?320:28);
}

async function post(op,params={}){
  const response=await fetch('/intake',{method:'POST',headers:{'X-Lab':'1','Content-Type':'application/json'},body:JSON.stringify({op,...params})});
  const data=await response.json();
  if(!response.ok)throw Error(data.error||'请求失败');
  return data;
}
function run(op,params={}){
  inFlight=inFlight.then(async()=>{
    try{
      if(op!=='tick')$('error').hidden=true;
      paint(await post(op,params));
      return true;
    }catch(err){
      $('error').hidden=false;$('error').textContent=err.message;
      if(op==='tick')timer=setTimeout(()=>run('state'),1200);
      return false;
    }
  });
  return inFlight;
}
function submit(id,op,extra=()=>({})){
  $(id).onsubmit=async e=>{
    e.preventDefault();
    const data={...Object.fromEntries(new FormData(e.target)),...extra(e)};
    if(await run(op,data)){
      e.target.closest('dialog')?.close();
      if(id!=='begin')e.target.reset();
    }
  };
}
submit('begin','begin');
submit('review','decide',e=>({choice:e.submitter.value,code:current.rows[current.focus].code}));
submit('sign','sign');
const scenario=$('new').elements.scenario;
scenario.onchange=()=>$('import').hidden=scenario.value!=='custom';
$('new').onsubmit=async e=>{
  e.preventDefault();
  const params={seed:Number($('new').elements.seed.value),scenario:scenario.value};
  $('invalid').textContent='';
  if(scenario.value==='custom'){
    try{
      params.data=JSON.parse(await $('upload').files[0].text());
      if(new Blob([JSON.stringify(params)]).size>4000)throw Error();
    }catch{
      $('invalid').textContent='请选择有效的 JSON 模板，精简后请控制在 4 KB 内';return;
    }
  }
  if(await run('new',params)){
    $('choose').close();$('begin').reset();$('text').value='';
  }else $('invalid').textContent=$('error').textContent;
};
submit('abortForm','abort');
$('order').onclick=()=>run('order',{text:$('text').value});
$('pause').onclick=()=>run('pause');
$('abort').onclick=()=>$('stop').showModal();
$('fresh').onclick=()=>{
  $('new').elements.seed.value=(current.seed+1)%1000000;
  $('choose').showModal();
};
for(const el of document.querySelectorAll('[data-close]'))el.onclick=()=>el.closest('dialog').close();

function download(data){
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));
  a.download=data.batch+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000);
}
async function read(batch){
  try{return await post('report',{batch})}
  catch(e){$('error').hidden=false;$('error').textContent=e.message;$('ledger').close()}
}
async function showReport(){
  const batch=$('files').value;
  $('download').disabled=true;
  if(!batch){$('report').textContent='本机尚无交接记录。';return}
  const data=await read(batch);
  if(!data||batch!==$('files').value)return;
  record=data;
  $('report').replaceChildren(node('h3',labels[record.stage]+(record.stage==='closed'?'':' · 未签收')),...info(record),
    ...record.rows.map(r=>node('p',[r.code,r.desc,r.status,r.location,r.reason,r.note].filter(Boolean).join(' · '))),
    node('h3','操作记录'),...record.events.map(e=>node('p',[e.at.slice(11,19),e.actor,e.action,e.detail].join('　'))));
  $('download').disabled=false;
}
$('archive').onclick=()=>{
  $('files').replaceChildren(...current.archive.map(k=>new Option(k,k)));
  $('ledger').showModal();showReport();
};
$('files').onchange=showReport;
$('download').onclick=()=>download(record);
$('export').onclick=async()=>{const data=await read(current.batch);if(data)download(data)};
controls();
run('state');
