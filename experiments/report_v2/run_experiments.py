"""Paired v2 simulation runs. Each successful job is appended to a resumable JSONL.

Run with the existing MuJoCo environment. Source repository remains read-only.
"""
from pathlib import Path
import argparse
import os
import sys
import json
import math
import time
import traceback
from itertools import permutations
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1] / 'Embodied_Intelligence'
sys.path.insert(0, str(REPO))
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np
import experiment
import workspace_scene
import clearance
import push_planner
from experiment import Experiment
from inference import Explorer, LETTERS
from probe_world import LEVELS, GRIPS

SEEDS = [17, 23, 42, 73, 101]


class RuleVariant(Explorer):
    def __init__(self, old, variant, seed, value=None):
        self.__dict__.update(old.__dict__)
        self.variant, self.value = variant, value
        self.rng = np.random.default_rng(seed + 190000000)

    def decide(self, distances):
        action, i, grip, why = super().decide(distances)
        if action == 'probe' and self.variant == 'weight' and self.retry != i:
            for j in self.scores:
                p = self.memory[j].probability(self.target)
                h = -sum(v*math.log2(v) for v in (p, 1-p) if v > 0)
                self.scores[j] = round((self.value*h+(1-self.value)*p)/(1+distances[j]),5)
            i = max(self.scores, key=self.scores.get)
            grip = self.memory[i].grip
        if action == 'probe' and self.variant in ('strongest', 'random_grip'):
            grip = LEVELS[-1] if self.variant == 'strongest' else int(self.rng.choice(LEVELS))
        return action, i, grip, why

    def update(self, i, grip, force, lift, variation, error):
        if self.variant in ('no_height', 'height', 'force', 'strongest', 'random_grip'):
            height_min = -math.inf if self.variant == 'no_height' else self.value if self.variant == 'height' else 10
            force_min = self.value if self.variant == 'force' else 0.35
            valid = lift >= height_min and variation < max(0.18,3*error) and force > force_min
            if self.variant in ('strongest','random_grip'):
                self.retry = None
                b = self.memory[i]
                if not valid:
                    b.failures += 1
                    if b.failures < 2:
                        self.retry = i
                    return False, '离桌高度不足' if lift < height_min else '负载信号异常'
                return self.fuse(i,grip,force*1000/9.81-90,max(3.0,error*1000/9.81*math.sqrt(2/6)))
            # Reuse the original fusion and rejection transitions with only one gate changed.
            # Pass a surrogate gate input on the modified dimension; measured force remains in fusion.
            if self.variant == 'force':
                self.retry = None
                b = self.memory[i]
                if not valid:
                    b.failures += 1
                    b.grip = 1
                    if not grip:
                        self.retry = i
                    else:
                        b.failures = 2
                    return False, '离桌高度不足' if lift < 10 else '负载信号异常'
                return self.fuse(i,grip,force*1000/9.81-90,max(3.0,error*1000/9.81*math.sqrt(2/6)))
            lift = 10 if lift >= height_min else 0
        ok, reason = super().update(i,grip,force,lift,variation,error)
        if self.variant == 'no_retry' and not ok:
            self.retry = None
            self.memory[i].failures = 2
        return ok, reason


class VariantExperiment(Experiment):
    def __init__(self, variant, value=None):
        self.variant, self.value = variant, value
        super().__init__()

    def prepare(self, config, forget, staged=None):
        super().prepare(config,forget,staged)
        if self.variant:
            self.policy=RuleVariant(self.policy,self.variant,self.c['seed'],self.value)


class DragExperiment(Experiment):
    def __init__(self, variant, seed):
        self.variant = variant
        self.random_push = np.random.default_rng(seed+230000000)
        super().__init__()

    def clearance_plan(self, action):
        if self.variant == 'no_push':
            return None
        if self.variant != 'random_push':
            return super().clearance_plan(action)
        if self.c['items'] < 0 or not (self.blocked or self.tray_busy):
            return None
        targets = [-1] if self.tray_busy else []
        if action != 'deliver':
            targets += [i for i in self.blocked if self.risks[i] is not None and self.memory[i].failures < 2]
        if not targets:
            return None
        moves = push_planner.candidates(self.points,self.ids,self.depth,targets,self.pushes)
        if not moves:
            return None
        safe = [m for m in moves if m['body'] >= 3] or moves
        chosen = dict(safe[int(self.random_push.integers(len(safe)))])
        for key in ('risk','first','offset','length'):
            chosen.pop(key, None)
        return chosen


def serialize(x):
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(type(x).__name__)


def finish(e):
    e.tick(5000)
    if e.status == 'budget':
        e.command('stop',{})
    if not e.runs:
        raise RuntimeError(f'Incomplete episode: {e.status} {e.c}')
    r = e.runs[-1]
    return dict(config=r['config'], weights_sha256=r['weights_sha256'], push_sha256=r['push_sha256'],
                success=bool(r['evaluation']['success']), result=r['result'], evaluation=r['evaluation'],
                probes=e.count, actions=[LEVELS.index(s['grip']) for s in r['samples']],
                samples=[{k:v for k,v in s.items() if k not in ('trace','beliefs','scores')} for s in r['samples']],
                interventions=r['interventions'], pushes=r['pushes'], initial_pose=r['initial_pose'],
                prior=r['prior'], posterior=r['posterior'])


def fixed_config(k, regime):
    seed=9800000+k
    rng=np.random.default_rng(seed)
    loads=list(map(int,rng.permutation([rng.integers(0,90),rng.integers(100,175),rng.integers(245,481)])))
    mu=rng.uniform(0.52,0.84,3) if regime=='slippery' else rng.uniform(0.85,1.5,3)
    return dict(seed=seed, loads=loads,friction=mu.tolist(),noise=rng.uniform(0.03,0.20),
                errors=rng.uniform(0.45,1.35),shape=['cup','box'][k%2],strategy='active')


def run_fixed(j):
    c=fixed_config(j['k'],j['regime'])
    e=VariantExperiment(j.get('variant'),j.get('value'))
    if j.get('model'):
        e.local_weights=ROOT/'models'/j['model']/str(j['train_seed'])/'contact.npz'
        # Training writes the metric file after the final weight archive is complete.
        deadline=time.monotonic()+1200
        while not (e.local_weights.parent/'metrics.json').exists():
            if time.monotonic()>deadline:
                raise TimeoutError(f'Training not complete: {e.local_weights}')
            time.sleep(2)
        c['strategy']='local'
    e.command('start',dict(config=c,forget=True))
    return finish(e)


def run_probe(j):
    loads=list(permutations([0,140,360]))[j['k']]
    e=VariantExperiment(j['variant'],j.get('value'))
    rows=[]
    for k, case in enumerate(('cold','repeat','changed')):
        c=dict(loads=list(loads if k<2 else loads[1:]+loads[:1]),strategy='active',
               seed=317+j['k']*3+k,budget=6,friction=[1.15]*3,noise=0.05)
        e.command('start',dict(config=c,forget=j['variant']=='no_prior'))
        rows.append(dict(case=case, **finish(e)))
    return rows


def run_drag(j):
    k=j['k']; seed=15000000+k
    rng=np.random.default_rng(seed)
    variant=j['variant']
    condition=j.get('condition','drag')
    e=DragExperiment(variant,seed)
    push='rule' if variant in ('rule','no_push','random_push','risk_threshold') else 'network'
    if variant=='seeded_push':
        push='local';e.local_push=ROOT/'models/push'/str(j['train_seed'])/'push.npz'
    c=dict(strategy='learned',items=0 if condition=='scatter' else 8,layout_seed=seed,seed=seed,shape=['cup','box'][k%2],
           loads=rng.permutation([40,140,360]).tolist(),friction=rng.uniform(0.85,1.5,3).tolist(),
           noise=0.1,errors=1,push_policy=push)
    e.command('start',dict(config=c,forget=True))
    first=e.focus
    if condition=='drag' and first is not None:
        e.tick(8)
        x,y=e.centers[first]
        e.command('drag',dict(index=first,xy=[x+(0.08 if x<0 else -0.08),y],release=True))
    return dict(first=first,**finish(e))


def run_random_single(j):
    from collect_push import scene, rollout
    seed=26000000+j['k']; e,moves,mu=scene(seed)
    rng=np.random.default_rng(seed+230000000)
    index=int(rng.integers(len(moves)))
    rule=push_planner.baseline(moves)
    return dict(seed=seed,mu=mu,count=len(moves),index=index,move=moves[index],
                random=rollout(e,moves[index]),rule=rollout(e,rule))


def run_failure(j):
    from instrument_failure import record
    return record(j, ROOT, REPO, finish)


def run(j):
    start=time.monotonic()
    old=experiment.LIFT
    old_predict=workspace_scene.predict
    try:
        if j.get('variant')=='lift':
            experiment.LIFT=j['value']/1000
        if j.get('variant')=='risk_threshold':
            def predict(xy, points):
                prob,_=clearance.predict(xy,points)
                return prob,prob>=j['value']
            workspace_scene.predict=predict
        result={'fixed':run_fixed,'probe':run_probe,'drag':run_drag,'single':run_random_single,'failure':run_failure}[j['kind']](j)
        return dict(job=j, result=result, seconds=time.monotonic()-start)
    except Exception:
        return dict(job=j,error=traceback.format_exc(),seconds=time.monotonic()-start)
    finally:
        experiment.LIFT=old; workspace_scene.predict=old_predict


def jobs(stage):
    if stage=='BC':
        for v in ('no_height','no_prior','no_retry'):
            for k in range(6): yield dict(kind='probe',variant=v,k=k)
        for v in ('active','strongest','random_grip'):
            for r in ('normal','slippery'):
                for k in range(60): yield dict(kind='fixed',variant=v,regime=r,k=k)
        for k in range(160): yield dict(kind='single',k=k)
        for k in range(100,220):
            for v in ('no_push','rule','network','random_push'): yield dict(kind='drag',variant=v,k=k)
        # Validation of original 40-layout protocol, all arms.
        for k in range(40):
            for v in ('no_push','rule','network'): yield dict(kind='drag',variant=v,k=k)
        # Complete the original three-condition comparison with random pushing.
        for k in range(40):
            for condition in ('scatter','clutter','drag'):
                yield dict(kind='drag',variant='random_push',k=k,condition=condition)
    elif stage=='A':
        for seed in SEEDS:
            for name in ('imitation','risk','mixed'):
                for r in ('normal','slippery'):
                    for k in range(60): yield dict(kind='fixed',model=name,train_seed=seed,regime=r,k=k)
            for k in range(100,220): yield dict(kind='drag',variant='seeded_push',train_seed=seed,k=k)
    elif stage=='D':
        # Common default fixed-station baseline comes from BC (active, 60 x 2).
        for v,values in [('weight',[0.10,0.40]),('lift',[18,26]),('height',[7,13]),('force',[0.25,0.45])]:
            for value in values:
                for r in ('normal','slippery'):
                    for k in range(60): yield dict(kind='fixed',variant=v,regime=r,k=k,value=value)
        for value in (0.10,0.25):
            for k in range(100,220): yield dict(kind='drag',variant='risk_threshold',k=k,value=value)
        # The cold fixed-station protocol has equal initial priors; weight effects
        # are also tested on persistent/rearranged layouts from section 5.2.
        for value in (0.10,0.24,0.40):
            for k in range(6): yield dict(kind='probe',variant='weight',k=k,value=value)
    elif stage=='F':
        original=json.loads((REPO/'models/closed-loop.json').read_text(encoding='utf8'))
        for k,r in enumerate(original):
            if not r['success']: yield dict(kind='failure',k=k,original=r)


def key(j):
    return json.dumps(j,sort_keys=True,ensure_ascii=False)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['A','BC','D','F'])
    p.add_argument('--workers',type=int,default=10)
    p.add_argument('--limit',type=int)
    a=p.parse_args()
    dest=ROOT/'logs'/f'{a.stage}.jsonl'
    all_jobs=list(jobs(a.stage))
    done=set()
    if dest.exists():
        for line in dest.read_text(encoding='utf8').splitlines():
            row=json.loads(line)
            if 'result' in row: done.add(key(row['job']))
    pending=[j for j in all_jobs if key(j) not in done]
    if a.limit: pending=pending[:a.limit]
    print(f'{a.stage}: {len(done)}/{len(all_jobs)} done, {len(pending)} pending',flush=True)
    # Round robin across parameter settings/strategies where practical; each result committed independently.
    errors=0
    with dest.open('a',encoding='utf8') as f, ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures={pool.submit(run,j):j for j in pending}
        for i,future in enumerate(as_completed(futures),1):
            row=future.result()
            f.write(json.dumps(row,ensure_ascii=False,default=serialize)+'\n'); f.flush()
            errors += 'error' in row
            if 'error' in row: print(row['job'],row['error'],flush=True)
            if i%20==0 or i==len(pending): print(a.stage,i,'/',len(pending),'errors',errors,flush=True)
    if errors: sys.exit(1)


if __name__=='__main__':
    main()
