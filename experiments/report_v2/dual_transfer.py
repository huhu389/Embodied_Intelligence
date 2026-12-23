"""Five scripted demonstrations and 24 paired unseen-layout trajectory experiments."""
from pathlib import Path
import json
import sys
import os
import numpy as np

ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[1]/'Embodied_Intelligence'
sys.path.insert(0,str(REPO))
os.environ['OPENBLAS_NUM_THREADS']='1'
from dual_world import DualWorld
from dual_policy import basis, compact, fit, predict


def run(world, commands, align=False):
    if align:
        start=world.pose.copy();start[:,:2]=commands[0,:,:2]
        for _ in range(15):
            if np.max(abs(world.pose[:,:2]-start[:,:2]))<0.001: break
            world.step(start)
    for target in commands: world.step(target)
    for _ in range(10): world.step(world.pose)
    return world.result()


def project(path):
    path=path.copy()
    overlap=np.maximum(0,0.141-(path[:,1,0]-path[:,0,0]))
    path[:,:,0]+=overlap[:,None]*np.array([-0.5,0.5])
    return path


def absolute_fit(records,k):
    weights=[]
    for r in records:
        path=compact(r['samples']); phi=basis(len(path),k)
        weights.append(np.linalg.solve(phi.T@phi+np.eye(k)*1e-4,phi.T@path.reshape(len(path),10)))
    return np.asarray(weights)


def main():
    fixture=json.loads((REPO/'datasets/dual-smoke.json').read_text(encoding='utf8'))
    original=DualWorld(fixture['seed'],fixture['mu']); anchors=original.anchors.copy()
    commands=np.asarray(fixture['commands'],dtype=float)
    if commands.shape[-1]==4: commands=np.pad(commands,((0,0),(0,0),(0,1)))
    records=[]; attempts=[]
    # Fixed candidate training layouts, with all attempts preserved. No test layout enters fitting.
    for seed in range(0,20):
        world=DualWorld(seed,fixture['mu'])
        path=commands.copy();path[:,:,:2]+=world.anchors-anchors
        result=run(world,project(path),align=False)
        r=dict(seed=seed,mu=fixture['mu'],source='scripted object-relative transform of dual-smoke commands',
               anchors=world.anchors.tolist(),result=result,samples=world.samples,commands=path.tolist())
        attempts.append(r)
        if result['success']: records.append(r)
        if len(records)==5:break
    (ROOT/'logs/dual_demonstrations.json').write_text(json.dumps(attempts,ensure_ascii=False),encoding='utf8')
    if len(records)<3:raise RuntimeError(f'Only {len(records)} successful scripted demonstrations')
    model,error=fit(records);k=model['w'].shape[1]; absolute=absolute_fit(records,k)
    np.savez_compressed(ROOT/'models/dual_transfer.npz',**model,absolute=absolute)
    rows=[]
    for i in range(24):
        seed=620000+i; mu=(0.45,0.8,1.2)[i%3]
        world=DualWorld(seed,mu); context=world.anchors
        nearest=min(records,key=lambda d:np.linalg.norm(context-np.asarray(d['anchors'])))
        path=np.array([s['command'] for s in nearest['samples'][1:]],dtype=float)
        if path.shape[-1]==4: path=np.pad(path,((0,0),(0,0),(0,1)))
        delta=model['context']-context
        logits=-np.sum(delta**2,axis=(1,2))/(2*0.028**2)
        alpha=np.exp(logits-logits.max());alpha/=alpha.sum()
        coeff=np.einsum('i,ijk->jk',alpha,absolute)
        n=round(float(alpha@model['duration']))
        raw=run(world,path,align=False)
        basis_only=run(DualWorld(seed,mu),project((basis(n,k)@coeff).reshape(n,2,5)),align=True)
        relative=path.copy();relative[:,:,:2]+=context-np.asarray(nearest['anchors'])
        relative_only=run(DualWorld(seed,mu),project(relative),align=True)
        combined=run(DualWorld(seed,mu),predict(model,context),align=True)
        rows.append(dict(seed=seed,mu=mu,nearest=nearest['seed'],raw=raw,basis_only=basis_only,relative_only=relative_only,combined=combined))
        print(seed,[rows[-1][x]['success'] for x in ('raw','basis_only','relative_only','combined')],flush=True)
    (ROOT/'logs/dual_transfer.json').write_text(json.dumps(dict(demo_seeds=[r['seed'] for r in records],rmse_mm=error,rows=rows),indent=2,ensure_ascii=False),encoding='utf8')


if __name__=='__main__': main()
