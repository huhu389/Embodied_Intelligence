const $=id=>document.getElementById(id);
const txt=(id,v)=>$(id).textContent=v;
let data,rows=[],timer,follow=false;
function plot(){
  const el=$('chart'), w=el.clientWidth,h=el.clientHeight,d=devicePixelRatio;
  el.width=w*d;el.height=h*d;
  if(!rows.length||!w)return;
  const ctx=el.getContext('2d');ctx.scale(d,d);
  const logs=rows.flatMap(r=>[Math.log(r.train),Math.log(r.val)]);
  const lo=Math.min(...logs)-.12,hi=Math.max(...logs)+.12;
  const end=Math.max(rows.at(-1).epoch,1);
  const x=i=>46+(w-61)*i/end,y=v=>10+(h-35)*(hi-Math.log(v))/(hi-lo);
  ctx.font='11px Consolas, monospace';ctx.fillStyle='#66737b';
  for(let i=0;i<=4;i++){
    const v=Math.exp(hi-(hi-lo)*i/4);
    ctx.fillStyle='#dfe6e9';ctx.fillRect(44,y(v),w-59,1);
    ctx.fillStyle='#66737b';ctx.fillText(v.toFixed(2),0,y(v)+3);
  }
  ctx.textAlign='center';
  const ticks=Math.min(w<500?4:10,end);
  for(let i=0;i<=ticks;i++){
    const t=Math.round(end*i/ticks);ctx.fillText(t,x(t),h-4);
  }
  const best=rows.reduce((a,b)=>a.val<b.val?a:b);
  ctx.setLineDash([4,4]);ctx.strokeStyle='#9caaae';ctx.beginPath();
  ctx.moveTo(x(best.epoch),9);ctx.lineTo(x(best.epoch),h-25);ctx.stroke();ctx.setLineDash([]);
  for(const [key,color] of [['train','#197280'],['val','#c44917']]){
    ctx.strokeStyle=color;ctx.lineWidth=2;ctx.beginPath();
    rows.forEach(r=>ctx.lineTo(x(r.epoch),y(r[key])));ctx.stroke();
  }
  ctx.fillStyle='#c44917';ctx.beginPath();ctx.arc(x(best.epoch),y(best.val),4,0,2*Math.PI);ctx.fill();
}
new ResizeObserver(plot).observe($('plot'));
function draw(){
  const {running,progress,local,error}=data;
  const current=$('which').value;
  $('which').options[1].disabled=!local;
  $('which').disabled=$('options').disabled=running;
  const m=running?(progress[0]||{}):data[current];
  const link=$('deploy');
  if(running)link.removeAttribute('href');
  else link.href='/probe?model='+(current==='local'?'local':'learned');
  link.setAttribute('aria-disabled',String(running));
  txt('fit',running?'正在训练…':'开始训练');
  txt('state',running?'本机训练中':error?'训练失败':'模型可用');
  txt('message',error||(running?'正在本机运行 PyTorch，首次加载可能需要约一分钟。':'从随机权重开始训练，按验证集损失保存最佳模型。'));
  rows=running?progress.filter(r=>r.epoch!=null):m.history;
  const r=rows.at(-1);
  txt('device',m.device?m.device+' · PyTorch '+m.torch:'正在初始化训练环境');
  txt('epoch',r?r.epoch+' / '+m.epochs:'—');
  txt('loss',r?r.train.toFixed(4):'—');txt('val',r?r.val.toFixed(4):'—');
  txt('best',r?rows.reduce((a,b)=>a.val<=b.val?a:b).epoch:'—');
  txt('protocol',m.device?[(m.domain==='mixed'?'混合摩擦':'常规摩擦'),m.risk?'含滑落惩罚':'仅模仿动作',m.train_groups+' 组训练',m.validation_groups+' 组验证','种子 '+m.seed].join(' · '):'等待训练进程…');
  plot();
  $('scores').replaceChildren();
  $('archive').replaceChildren();
  $('dualResults').replaceChildren();
  if(data.dual_reports){
    const main=data.dual_reports.eval.results;
    const stress=data.dual_reports.stress.results.all;
    const fraction=r=>r?r.correct+' / '+r.n:'—';
    for(const [k,label] of [['explore','不确定性估重 + 强化学习'],['adaptive','不确定性估重 + 固定规则'],['tuned','双臂优化窗口'],['window','原测力窗口'],['vote','双臂窗口 + 末轮均值决策']]){
      const row=$('dualResults').insertRow(),r=main.all[k],s=stress[k];
      for(const cell of [label,fraction(r),r?(r.probes/r.n).toFixed(2):'—',fraction(main.near[k]),fraction(s),s?.wrong??'—']){
        row.insertCell().textContent=cell;
      }
    }
  }
  $('slipResults').replaceChildren();
  if(data.slip_eval){
    for(const [key,title] of [['slip','滑移估重网络'],['retry_force','复测力公式'],['active','原规则'],['learned','原混合训练网络']]){
      const row=$('slipResults').insertRow();
      row.insertCell().textContent=title;
      for(const group of ['original','fresh']){
        for(const regime of ['normal','slippery']){
          const r=data.slip_eval[group][regime][key];
          row.insertCell().textContent=r.success+' / '+r.n;
        }
      }
    }
  }
  for(const [key,title] of [['imitation','常规训练 · 模仿'],['risk','常规训练 · 加滑落惩罚'],['learned','混合训练 · 加滑落惩罚'],['active','规则 · 轻夹失败后用最强档']]){
    const row=$('archive').insertRow();
    row.insertCell().textContent=title;
    for(const regime of ['normal','slippery']){
      const [success,total,probes]=data.benchmark[key][regime];
      row.insertCell().textContent=success+' / '+total;
      row.insertCell().textContent=(probes/total).toFixed(2);
    }
  }
  if(running){txt('scores','训练结束后计算测试误差');return}
  for(const [name,v] of [['常规　μ 0.85–1.50',m.test],['低摩擦　μ 0.52–0.84',m.low_friction]]){
    const row=$('scores').insertRow();
    for(const value of [name,v.learned.stable+' / '+v.groups,v.learned.false_accept,v.mass_mae_g.toFixed(2)+' g',v.formula_mae_g.toFixed(2)+' g'])row.insertCell().textContent=value;
  }
}
async function refresh(op='state'){
  clearTimeout(timer);
  const payload={op};
  if(op==='start'){
    $('options').disabled=true;
    for(const key of ['epochs','groups','risk','seed'])payload[key]=Number($(key).value);
    payload.domain=$('domain').value;
  }
  try{
    const res=await fetch('/train',{method:'POST',headers:{'Content-Type':'application/json','X-Lab':'1'},body:JSON.stringify(payload)});
    const body=await res.json();
    if(!res.ok)throw Error(body.error);
    data=body;
    if(data.running)follow=true;
    if((follow||op==='start')&&!data.running&&data.local&&!data.error){
      $('which').value='local';follow=false;
    }
    draw();
    if(data.running)timer=setTimeout(()=>refresh(),650);
  }catch(e){
    $('options').disabled=false;txt('message',e.message);
    if(data?.running)timer=setTimeout(()=>refresh(),2500);
  }
}
$('which').onchange=draw;
$('train').onsubmit=e=>{e.preventDefault();refresh('start')};
refresh();
