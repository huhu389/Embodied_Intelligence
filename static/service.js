import {renderTable,onItem} from './table.js';
const $=id=>document.getElementById(id);
const put=(id,value)=>$(id).textContent=value;
const phases={approach:'靠近',grip:'夹取',carry:'搬运',place:'放置',release:'松开并重试'};
const icons=[
  '<path d="M27 13c12-2 10 13 0 12" fill="none" stroke="#287fca" stroke-width="3"/><path d="M6 10h22v17q0 5-5 5H11q-5 0-5-5Z" fill="#318be2"/><ellipse cx="17" cy="10" rx="11" ry="4" fill="#1661b2"/><ellipse cx="17" cy="10" rx="8" ry="2.5" fill="#a9e4fc"/>',
  '<path d="M9 13l6-9h10l6 9v21H9Z" fill="#9ae3d6"/><path d="M9 13h22v17H9zM14 3h12v4H14" fill="#149487"/><path d="M20 16q-10 12 0 11 10 0 0-11" fill="white"/>',
  '<path d="M8 32V18C-5 0 45 0 32 18V32Z" fill="#da802d"/><path d="M12 28V16C0 6 40 6 28 16V28Z" fill="#ffda8e"/>',
  '<circle cx="20" cy="20" r="16" fill="#ec7260"/><circle cx="20" cy="20" r="13" fill="#ffc38a"/><g fill="#853e25"><circle cx="15" cy="14" r="3"/><circle cx="25" cy="18" r="2.8"/><circle cx="17" cy="25" r="3"/></g>',
  '<path d="M4 14h32v18H4Z" fill="#44ad7c"/><path d="M4 14h32v7H4Z" fill="#8fd6a9"/><path d="M14 17l-3-9 7-4 10 6-3 7Z" fill="#edf9f2" stroke="#87b39e"/>',
  '<rect x="8" y="4" width="25" height="32" rx="4" fill="#7150c6"/><path d="M14 4v24" stroke="#b59df7" stroke-width="2"/><path d="M32 29H14q-7 2 0 5h18" fill="#fff1ce"/><path d="M18 11h10" stroke="#fff" stroke-width="2"/>'
];
let data, timer, chain=Promise.resolve(), messageCount=0, errorTimer;
function request(op,params={}){
  clearTimeout(timer);
  chain=chain.then(async()=>{
    clearTimeout(timer);
    const response=await fetch('/service',{method:'POST',headers:{'Content-Type':'application/json','X-Lab':'1'},body:JSON.stringify({op,...params})});
    if(!response.ok)throw Error((await response.json()).error||'请检查本地服务');
    data=await response.json();
    display();
  }).catch(error=>{
    put('toast',error.message);$('toast').hidden=false;
    clearTimeout(errorTimer);errorTimer=setTimeout(()=>$('toast').hidden=true,4500);
  }).finally(()=>{
    if(data?.job&&!data.paused)timer=setTimeout(()=>request('tick'),68);
  });
}
function send(text){
  if(text.trim())request('send',{text:text.trim()});
}
function buildItems(){
  for(let i=0;i<6;i++){
    const btn=document.createElement('button');
    btn.innerHTML='<svg viewBox="0 0 40 40">'+icons[i]+'</svg><span>'+data.names[i]+'<small></small></span>';
    btn.onclick=()=>select(i);
    $('items').append(btn);
  }
}
function select(i){
  send(([6,7].includes(data.slots[i])?'放回':'递给我')+data.names[i]);
}
onItem(select);
function display(){
  renderTable(data);
  $('viewport').classList.add('ready');
  const {job,stage,plan,paused,messages,history,defaults}=data;
  put('seed',data.seed?'布局 #'+data.seed:'标准布局');
  put('scans','RGB-D　'+data.scans+' 次观测');
  put('badge','●　'+(paused?'已暂停':job?'执行中':data.error?'需要复位':'就绪'));
  put('pref','当前偏好　口渴 → '+data.names[defaults['喝']]+'　·　饥饿 → '+data.names[defaults['吃']]);
  for(const id of ['shuffle','reset'])$(id).disabled=!!job;
  $('pause').disabled=$('cancel').disabled=!job;
  $('disturb').disabled=stage!=='approach';
  put('pause',paused?'继续':'暂停');
  const last=history.at(-1);
  put('phase',job?(phases[stage]+' · '+data.names[plan[0][0]]+' → '+data.zones[plan[0][1]]):
    data.error?'请复位':data.fresh?'等待指令':last?.result==='done'?'任务完成 · 已搬运 '+last.steps.length+' 次':'等待指令');
  $('path').replaceChildren();
  if(job){
    for(const [i,slot] of plan){
      const chip=document.createElement('span');
      chip.textContent=data.names[i]+' → '+data.zones[slot];$('path').append(chip);
    }
  }else put('path','点击物品或输入需求。靠近时可挪走目标，观察机械臂能否重新定位。');
  if(!$('items').children.length)buildItems();
  [...$('items').children].forEach((btn,i)=>{
    const current=i===plan[0]?.[0];
    btn.classList.toggle('current',current);
    btn.querySelector('small').textContent=current?phases[stage]:data.zones[data.slots[i]]||'待确认';
  });
  if(messageCount!==messages.length){
    $('chat').replaceChildren();
    messages.forEach(({text,choices,user},i)=>{
      const bubble=document.createElement('p');
      bubble.textContent=text;bubble.className=user?'user':'bot';$('chat').append(bubble);
      if(i===messages.length-1)for(const item of choices){
        const b=document.createElement('button');b.textContent=item;b.onclick=()=>send(item);$('chat').append(b);
      }
    });
    $('chat').scrollTop=$('chat').scrollHeight;messageCount=messages.length;
  }
  if($('logbook').open)log();
}
function log(){
  const rows=data.history;
  put('metrics','已完成 '+rows.filter(r=>r.result==='done').length+' 项，累计搬运 '+rows.reduce((v,r)=>v+r.steps.length,0)+' 次。');
  $('rows').replaceChildren();
  for(const r of [...rows].reverse()){
    const row=$('rows').insertRow();
    for(const v of [r.scene,r.text,r.steps.length,r.disturbances,r.replans,({changed:'已中断',done:'完成',failed:'失败'})[r.result]])
      row.insertCell().textContent=v;
  }
}
$('logOpen').onclick=()=>{if(data){log();$('logbook').showModal()}};
$('guide').onclick=()=>$('help').showModal();
$('say').onsubmit=e=>{e.preventDefault();send($('prompt').value);$('prompt').value=''};
document.querySelectorAll('.quick button').forEach(b=>b.onclick=()=>send(b.textContent));
$('reset').onclick=()=>request('layout',{seed:0});
$('shuffle').onclick=()=>request('layout',{seed:1+Math.floor(Math.random()*9999)});
$('cancel').onclick=()=>send('取消');
for(const id of ['disturb','pause'])$(id).onclick=()=>request(id);
$('export').onclick=()=>{
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));
  a.download='tabletop-session.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);
};
request('state');
