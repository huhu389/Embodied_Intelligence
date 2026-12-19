import {render,preview} from '../shared/rig.js';
const $=id=>document.getElementById(id);
const text=(id,v)=>$(id).textContent=v;
let state,trial,busy=false,replay=0,toast;
const note=v=>text('hint',v);
function inform(message){
  clearTimeout(toast);text('toast',message);$('toast').hidden=false;
  toast=setTimeout(()=>$('toast').hidden=true,4000);
}
async function request(op,params={}){
  const r=await fetch('/push',{method:'POST',headers:{'Content-Type':'application/json','X-Lab':'1'},body:JSON.stringify({op,...params})});
  const data=await r.json();
  if(!r.ok)throw Error(data.error||'操作失败');
  return data;
}
async function run(fn){
  if(busy)return;
  busy=true;
  const controls=[...document.querySelectorAll('button,input,select')].filter(b=>!b.disabled);
  controls.forEach(b=>b.disabled=true);
  try{await fn()}catch(e){inform(e.message);note(e.message)}
  finally{
    busy=false;controls.forEach(b=>b.disabled=false);
    $('save').disabled=!trial;$('human').disabled=!Number($('human').dataset.n);
  }
}
function stats(s){
  const r=s.local||s.published,p=s.published;
  text('counts',s.scenes+' 个场景　'+s.labels+' 条人工偏好');
  text('members',s.members.length?s.members.map(m=>m.member+' · '+m.count+' 条 / 采纳自选 '+m.corrections+' 条').join('　'):'暂无成员记录');
  text('dataset',p.groups.join(' / ')+'　训练 · 验证 · 测试');
  $('human').dataset.n=s.labels;
  $('deploy').hidden=$('retest').hidden=!s.local;
  text('retested','');
  text('epochs',(s.local?'本机':'预训练')+' · 共 '+r.epochs+' 轮，采用第 '+r.selected+' 轮');
  const max=Math.max(...r.history.flatMap(h=>[h.train,h.validation]));
  const points=k=>r.history.map((h,i)=>[36+562*i/(r.epochs-1),91-84*h[k]/max].join(',')).join(' ');
  $('chart').innerHTML='<path d="M36 7H598 M36 49H598 M36 91H598" stroke="#e3e8e9"/>'+
    '<g font-size="11" fill="#536b75"><text y="12">'+max.toFixed(2)+'</text><text y="93">0</text><text y="105" x="36">1</text><text y="105" x="580">'+r.epochs+'</text></g>'+
    '<polyline fill="none" stroke="#197280" stroke-width="2" points="'+points('train')+'"/><polyline fill="none" stroke="#bc4617" stroke-width="2" points="'+points('validation')+'"/>';
  const rows=[['几何规则',p.test.rule],['预训练',p.test.network]];
  if(s.local)rows.push(['本机最新',s.local.test.network]);
  $('tests').innerHTML=rows.map(([k,t])=>'<tr><td>'+k+'</td><td>'+t.success+' / '+t.n+'</td><td>'+t.mean_return.toFixed(3)+'</td></tr>').join('');
  text('score',(r.feedback?'训练偏好符合 '+r.agreed+' / '+r.feedback+'，仅反映拟合情况。':'')+'安全清开要求复扫通畅，无倾倒或越界，其他物体位移小于 8 mm。');
  text('runs',s.runs.slice().reverse().map(r=>new Date(r.time).toLocaleString()+'　'+r.id.slice(0,8)+'　'+(r.feedback?'人工偏好 '+r.feedback+' 条':'仅仿真')+'　安全清开 '+r.test.network.success+' / '+r.test.network.n+'　回报 '+r.test.network.mean_return.toFixed(3)).join('\n')||'尚未在本机训练。可先训练仿真组，再加入人工偏好做同条件对照。');
}
function action(m){
  const [x,y]=m.direction;
  return '向'+(x===1?'右':x===-1?'左':y===1?'上':'下')+' '+Math.round(m.length*1000)+' mm　偏移 '+Math.round(m.offset*1000)+' mm';
}
function show(k){
  ++replay;render(state);preview(state.moves[k]);
  text('stage',k===state.best?'预训练路径':'我的路径');text('frame',action(state.moves[k]));
}
function reset(){
  ++replay;trial=null;$('results').hidden=true;$('save').disabled=true;
  $('reason').value='';$('pick').value='';
}
async function load(num){
  const s=await request('case',{case:num,mu:+$('mu').value});
  reset();state=s;$('case').value=num;text('retested','');
  text('trial','场景 '+num+'　/　'+s.zone);text('model',action(s.moves[s.best]));
  text('choices',s.moves.length+' 种可行推法');
  $('move').replaceChildren();
  s.moves.forEach((m,k)=>{if(k!==s.best)$('move').add(new Option(action(m),k))});
  show(+$('move').value);
  note('目标 · 推开'+s.prop+'，恢复'+s.zone+'通行。摩擦系数 '+s.mu+'。偏移沿垂直于推向的坐标轴计算。');
}
function play(i,chain=false,frames=trial.frames[i]){
  const id=++replay;
  let start;
  preview(null);text('stage',['预训练','我的方案','本机复测'][i]);
  function step(now){
    if(id!==replay)return;
    start??=now;
    const n=Math.min(frames.length-1,Math.floor((now-start)/20));
    render({...state,frame:frames[n]});text('frame','2×　'+(n+1)+' / '+frames.length);
    if(n<frames.length-1)requestAnimationFrame(step);
    else if(chain)play(1);
  }
  requestAnimationFrame(step);
}
$('load').onclick=()=>run(()=>load(+$('case').value));
$('next').onclick=()=>run(()=>load(state.case+1));
$('retest').onclick=()=>run(async()=>{
  if(+$('case').value!==state.case||+$('mu').value!==state.mu)throw Error('请先载入修改后的场景。');
  const t=await request('retest',{token:state.token});
  const msg='教学场景 '+state.case+' · '+action(state.moves[t.index])+'，'+(t.result.success?'安全清开':'未通过')+'，回报 '+t.result.reward.toFixed(3)+'。';
  text('retested',msg+'此项只检查当前场景，不计入留出评测。');
  note(msg);$('view').scrollIntoView({block:'center'});play(2,false,t.frames);
});
$('see').onclick=()=>show(state.best);
$('move').onchange=()=>{reset();show(+$('move').value);note('动作已改变，请重新试推。')};
$('compare').onclick=()=>run(async()=>{
  if(+$('case').value!==state.case||+$('mu').value!==state.mu)throw Error('场景参数有改动，请先载入。');
  reset();note('正在从相同初始状态执行两次 MuJoCo 试推…');
  trial=await request('compare',{token:state.token,index:+$('move').value});
  $('results').hidden=false;
  $('out').innerHTML=trial.results.map((r,i)=>'<tr><td><button>'+(i?'我的':'预训练')+' ▷</button></td><td>'+(r.unsafe?'倾倒/越界':r.success?'通过':r.cleared?'误推/丢失':'受阻')+'</td><td>'+(r.displacement_mm??'—')+'</td><td>'+r.collateral_mm+'</td><td>'+r.reward.toFixed(3)+'</td></tr>').join('');
  $('out').querySelectorAll('button').forEach((b,i)=>b.onclick=()=>play(i));
  note('依次回放预训练和你的方案。位移和误推单位均为 mm。难以区分时可换动作或跳过。');play(0,true);
});
$('save').onclick=()=>run(async()=>{
  if(!$('pick').value)throw Error('请选择更优方案');
  const member=$('member').value.trim();
  stats(await request('label',{token:state.token,member,pick:+$('pick').value,reason:$('reason').value}));
  localStorage.setItem('pushMember',member);trial=null;++replay;
  $('results').hidden=true;show(+$('move').value);
  note('偏好已保存。可以继续采集下一组，或加入人工偏好训练。');inform('已保存本组实验');
});
for(const [id,mode] of [['sim','simulation'],['human','human']])$(id).onclick=()=>run(async()=>{
  note('正在从随机权重训练 65 轮，并在留出布局上评估…');
  const s=await request('train',{mode});stats(s);
  const message='训练完成 · 使用 '+s.local.feedback+' 条偏好，安全清开 '+s.local.test.network.success+' / '+s.local.test.network.n;
  note(message);inform(message);
});
$('export').onclick=()=>run(async()=>{
  const data=await request('export');
  const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));
  a.download='push-study.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),500);
});
$('member').value=localStorage.getItem('pushMember')||'';
$('above').click();
run(async()=>{stats(await request('state'));await load(+$('case').value)});
