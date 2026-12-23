from pathlib import Path
import os, sys, json
from concurrent.futures import ProcessPoolExecutor, as_completed
OUT=Path(__file__).resolve().parent; ROOT=OUT.parent.parent/'Embodied_Intelligence'; sys.path.insert(0,str(ROOT)); os.environ['OPENBLAS_NUM_THREADS']='1'
def rerun(job):
    typ,row=job
    if typ=='push':
        from clutter_benchmark import trial
        k,condition=row
        return dict(type=typ, result=trial((k,condition),'network'))
    from experiment import Experiment
    from probe_world import LEVELS
    c={k:row[k] for k in ('strategy','seed','loads','friction','noise','errors','shape')}
    e=Experiment()
    if c['strategy'] in ('imitation','risk'):
        e.local_weights=ROOT/'models'/f"{c['strategy']}.npz"
        e.command('start',dict(config=dict(c,strategy='local'),forget=True))
    else: e.command('start',dict(config=c,forget=True))
    e.tick(5000)
    if e.status=='budget': e.command('stop',{})
    if not e.runs: raise RuntimeError(f'No final run {row["seed"]}, {e.status}')
    r=e.runs[-1]
    samples=[{k:v for k,v in s.items() if k not in ('trace','beliefs','scores')} for s in r['samples']]
    return dict(type=typ, original=row, result=dict(result=r['result'],evaluation=r['evaluation'],samples=samples,events=r['events'],probes=e.count,actions=[LEVELS.index(s['grip']) for s in r['samples']],weights_sha256=r['weights_sha256']))
if __name__=='__main__':
    original=json.loads((ROOT/'models/closed-loop.json').read_text(encoding='utf-8'))
    jobs=[('push',(k,c)) for c in ('scatter','clutter') for k in range(40)]+[('contact',row) for row in original if not row['success']]
    dest=OUT/'supplementary_20261221.jsonl'
    with dest.open('w',encoding='utf-8') as f, ProcessPoolExecutor(max_workers=8) as pool:
        pending={pool.submit(rerun,j):j for j in jobs}
        for i,future in enumerate(as_completed(pending),1):
            try: result=future.result()
            except Exception as exc: result=dict(type='error',job=pending[future],error=repr(exc))
            f.write(json.dumps(result,ensure_ascii=False)+'\n'); f.flush()
            if i%10==0 or i==len(jobs): print(f'{i}/{len(jobs)}',flush=True)
