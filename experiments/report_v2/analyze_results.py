"""Aggregate run-level logs, compute paired inference, and export exact summaries."""
from pathlib import Path
from collections import Counter
from itertools import combinations
import json
import math
import gzip
import hashlib
import csv
import statistics as st
import numpy as np

ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[1]/'Embodied_Intelligence'
SEEDS=[17,23,42,73,101]


def load_stage(stage):
    path=ROOT/'logs'/f'{stage}.jsonl'
    rows={}
    if not path.exists():return []
    for line in path.read_text(encoding='utf8').splitlines():
        try:r=json.loads(line)
        except json.JSONDecodeError:continue
        if 'result' in r:rows[json.dumps(r['job'],sort_keys=True,ensure_ascii=False)]=r
    return list(rows.values())


def matches(rows,**kwargs):
    return [r for r in rows if all(r['job'].get(k)==v for k,v in kwargs.items())]


def metrics(rows):
    s=[r['result'] for r in rows]
    n=len(s);succ=sum(r['success'] for r in s)
    strong=sum(r['actions'].count(3) for r in s)
    return dict(n=n,success=succ,rate=succ/n if n else None,probes=sum(r['probes'] for r in s),
        strong=strong,strong_success=sum(r['actions'].count(3) for r in s if r['success']),
        cost=strong/succ if succ else None,pushes=sum(len(r['pushes']) for r in s),
        cleared=sum(p['cleared'] for r in s for p in r['pushes']),
        outcomes=dict(Counter(r['result']['outcome'] for r in s)),
        reasons=dict(Counter(r['result']['reason'] for r in s)))


def avgstd(vals):
    return dict(n=len(vals),mean=st.mean(vals),sd=st.stdev(vals) if len(vals)>1 else None,values=vals)


def wilson(k,n):
    z=1.959963984540054;p=k/n
    center=(p+z*z/(2*n))/(1+z*z/n)
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [max(0,center-half),min(1,center+half)]


def comparisons(groups):
    pairs=[]
    for a,b in combinations(groups,2):
        x={r['job']['k']:r['result']['success'] for r in groups[a]}
        y={r['job']['k']:r['result']['success'] for r in groups[b]}
        if set(x)!=set(y) or not x:continue
        n10=sum(x[k] and not y[k] for k in x);n01=sum(y[k] and not x[k] for k in x)
        n=n10+n01
        p=min(1.,2*sum(math.comb(n,k) for k in range(min(n10,n01)+1))/2**n) if n else 1.
        pairs.append(dict(a=a,b=b,n=len(x),a_only=n10,b_only=n01,delta=(sum(y.values())-sum(x.values()))/len(x),p=p))
    prev=0
    for k,r in enumerate(sorted(pairs,key=lambda x:x['p'])):
        prev=max(prev,min(1,(len(pairs)-k)*r['p']));r['p_holm']=prev
    return pairs


def summarize_failures(frows):
    records=[]
    for row in frows:
        result=row['result'];old=row['job']['original']
        fp=ROOT/result['frames_path']
        with gzip.open(fp,'rt',encoding='utf8') as f:d=json.load(f)
        target=int(np.argmax(old['loads']))
        frames=[r for r in d['frames'] if r['target']==target]
        if not frames:continue
        last=max(r['probe'] for r in frames);fs=[r for r in frames if r['probe']==last]
        tail=[r for r in fs if r['stage']=='稳态测量'][-6:]
        # Diagnostic flags are non-exclusive and never used by the policy.
        partial=sum(min(r['contacts'])==0 for r in tail)>=3
        slip=sum(any(v is not None and v>3 for v in r['tangential_speed_mm_s']) for r in tail)>=3
        q0=np.asarray(fs[0]['object_quat']);
        tilt=max(math.degrees(2*math.acos(min(1,abs(float(np.dot(q0,np.asarray(r['object_quat']))))))) for r in fs)
        pose=tilt>=5
        records.append(dict(k=row['job']['k'],regime=old['regime'],strategy=old['strategy'],seed=old['seed'],
            matched=all(result[k] for k in ('exact_success','exact_actions','exact_outcome')),
            tail_frames=len(tail),partial=partial,slip=slip,pose_change=pose,rotation_deg=tilt,
            max_normal_force_n=max(sum(r['normal_force_n']) for r in fs),
            max_tangential_speed_mm_s=max((v for r in fs for v in r['tangential_speed_mm_s'] if v is not None),default=None)))
    group={}
    for regime in ('normal','slippery'):
        g=[r for r in records if r['regime']==regime and r['matched'] and r['tail_frames']==6]
        group[regime]=dict(n=len(g),partial=sum(r['partial'] for r in g),slip=sum(r['slip'] for r in g),
                           pose_change=sum(r['pose_change'] for r in g),unclassified=sum(not(r['partial'] or r['slip'] or r['pose_change']) for r in g))
    return dict(n=len(records),matched=sum(r['matched'] for r in records),groups=group,records=records)


def main():
    a=load_stage('A');bc=load_stage('BC');d=load_stage('D');f=load_stage('F')
    out=dict(counts=dict(A=len(a),BC=len(bc),D=len(d),F=len(f)),contact={},fixed={},push={},probe={},drag={},sensitivity={})
    for name in ('imitation','risk','mixed'):
        reports=[json.loads((ROOT/'models'/name/str(s)/'metrics.json').read_text()) for s in SEEDS if (ROOT/'models'/name/str(s)/'metrics.json').exists()]
        if reports:
            out['contact'][name]={reg:{metric:avgstd([r[reg][metric] for r in reports]) for metric in ('reliability_accuracy','mass_mae_g')} for reg in ('test','low_friction')}
        per=[]
        for seed in SEEDS:
            rows=matches(a,kind='fixed',model=name,train_seed=seed)
            if len(rows)==120:
                per.append(dict(seed=seed,normal=metrics(matches(rows,regime='normal')),slippery=metrics(matches(rows,regime='slippery')),total=metrics(rows)))
        if per:
            out['fixed'][name]=dict(per_seed=per,normal_rate=avgstd([r['normal']['rate'] for r in per]),slippery_rate=avgstd([r['slippery']['rate'] for r in per]),
               strong=avgstd([r['total']['strong'] for r in per]),success=avgstd([r['total']['success'] for r in per]),
               aggregate=metrics(matches(a,kind='fixed',model=name)))
    for v in ('active','strongest','random_grip'):
        rows=matches(bc,kind='fixed',variant=v)
        out['fixed'][v]=dict(normal=metrics(matches(rows,regime='normal')),slippery=metrics(matches(rows,regime='slippery')),aggregate=metrics(rows))
    for v in ('no_height','no_prior','no_retry'):
        rr=matches(bc,kind='probe',variant=v)
        flat=[dict(result=r) for row in rr for r in row['result']]
        out['probe'][v]={case:metrics([r for r in flat if r['result']['case']==case]) for case in ('cold','repeat','changed')}
    push_reports=[json.loads((ROOT/'models/push'/str(s)/'push.json').read_text()) for s in SEEDS if (ROOT/'models/push'/str(s)/'push.json').exists()]
    if push_reports:
        out['push']['heldout']={key:avgstd([r['test']['network'][key] for r in push_reports]) for key in ('success','mean_return','unsafe')}
        out['push']['heldout']['n']=240
    with np.load(REPO/'datasets/push.npz') as arr:
        y=arr['y'][960:]; seeds=arr['meta'][960:,0].astype(int)
        choice=[int(np.random.default_rng(int(s)+230000000).integers(5)) for s in seeds]
        selected=y[np.arange(len(y)),choice]
        out['push']['random_heldout']=dict(n=len(y),success=int(selected[:,1].sum()),unsafe=int(selected[:,3].sum()),mean_return=float(selected[:,0].mean()),choices=choice,seeds=seeds.tolist(),collateral_ge8=int((selected[:,4]>=8).sum()))
    r=matches(bc,kind='single')
    if r:
        out['push']['random_full']={key:dict(n=len(r),success=sum(v['result'][key]['success'] for v in r),unsafe=sum(v['result'][key]['unsafe'] for v in r),mean_return=st.mean(v['result'][key]['reward'] for v in r),collateral_ge8=sum(v['result'][key]['collateral_mm']>=8 for v in r)) for key in ('random','rule')}
    group={}
    for v in ('no_push','rule','network','random_push'):
        rows=matches(bc,kind='drag',variant=v);fresh=[r for r in rows if r['job']['k']>=100];old=[r for r in rows if r['job']['k']<40 and r['job'].get('condition','drag')=='drag']
        group[v]=fresh;m=metrics(fresh)
        if m['n']:m['wilson']=wilson(m['success'],m['n'])
        out['drag'][v]=dict(fresh=m,original_replay=metrics(old))
        if v=='random_push':out['drag'][v]['original_other']={c:metrics([r for r in rows if r['job']['k']<40 and r['job'].get('condition')==c]) for c in ('scatter','clutter')}
    out['drag']['test']=comparisons({k:group[k] for k in ('no_push','rule','network')})
    out['drag']['all_pairs']=comparisons(group)
    per=[]
    for seed in SEEDS:
        rr=matches(a,kind='drag',variant='seeded_push',train_seed=seed)
        if len(rr)==120:per.append(dict(seed=seed,**metrics(rr)))
    if per:out['push']['drag_seeded']=dict(per_seed=per,rate=avgstd([r['rate'] for r in per]))
    # Baseline for parameter study comes from the same frozen layouts in BC.
    for v,vals,base in [('weight',[.1,.4],.24),('lift',[18,26],22),('height',[7,13],10),('force',[.25,.45],.35),('risk_threshold',[.1,.25],.175)]:
        rb=matches(bc,kind='fixed',variant='active') if v!='risk_threshold' else group['rule']
        kind='drag' if v=='risk_threshold' else 'fixed'
        result=[dict(value=base,**metrics(rb))]+[dict(value=x,**metrics(matches(d,kind=kind,variant=v,value=x))) for x in vals]
        out['sensitivity'][v]=sorted(result,key=lambda r:r['value'])
    weight=[]
    for value in (.10,.24,.40):
        rr=matches(d,kind='probe',variant='weight',value=value)
        flat=[dict(result=r) for row in rr for r in row['result']]
        if flat:weight.append(dict(value=value,**metrics(flat),cases={case:metrics([r for r in flat if r['result']['case']==case]) for case in ('cold','repeat','changed')}))
    if weight:out['sensitivity']['weight_repeated']=weight
    if f:out['failure']=summarize_failures(f)
    path=ROOT/'logs/dual_transfer.json'
    if path.exists():
        e=json.loads(path.read_text(encoding='utf8'))
        out['dual']=dict(demo_seeds=e['demo_seeds'],rmse_mm=e['rmse_mm'],n=len(e['rows']),success={k:sum(r[k]['success'] for r in e['rows']) for k in ('raw','basis_only','relative_only','combined')})
        aligned=ROOT/'logs/dual_raw_aligned.json'
        if aligned.exists():out['dual']['success']['raw_aligned']=sum(r['raw_aligned']['success'] for r in json.loads(aligned.read_text(encoding='utf8')))
    (ROOT/'results.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8')
    # Compact individual-episode table complements the full logs.
    with (ROOT/'episode_results.csv').open('w',encoding='utf-8-sig',newline='') as h:
        w=csv.writer(h);w.writerow(['stage','kind','variant','model','training_seed','layout_index','regime','condition','case','value','simulation_seed','success','probes','strongest','pushes','outcome','seconds'])
        for stage,rows in [('A',a),('BC',bc),('D',d),('F',f)]:
            for r in rows:
                if r['job']['kind']=='single':continue
                for res in r['result'] if isinstance(r['result'],list) else [r['result']]:
                    j=r['job'];w.writerow([stage,j['kind'],j.get('variant'),j.get('model'),j.get('train_seed'),j['k'],j.get('regime'),j.get('condition','drag' if j['kind']=='drag' else ''),res.get('case'),j.get('value'),res['config']['seed'],int(res['success']),res['probes'],res['actions'].count(3),len(res['pushes']),res['result']['outcome'],r['seconds']])
    print(out['counts']);print('contact config count',len(out['contact']),'fixed seed counts',[(k,len(v.get('per_seed',[]))) for k,v in out['fixed'].items()]);print('drag',[(k,v['fresh']['success'],v['fresh']['n']) for k,v in out['drag'].items() if isinstance(v,dict)]);print('paired',out['drag']['test']);print('dual',out.get('dual'));print('F',out.get('failure',{}).get('groups'))


if __name__=='__main__':main()
