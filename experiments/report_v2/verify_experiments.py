"""Check all expected jobs, repeated original outcomes, model and dataset provenance."""
from pathlib import Path
import json
import hashlib
import sys
import subprocess
import platform
import importlib.metadata as md
from collections import Counter
from run_experiments import ROOT,REPO,jobs,key,SEEDS


def read(path):return json.loads(path.read_text(encoding='utf8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


verify={};logs={}
for stage in ('A','BC','D','F'):
    path=ROOT/'logs'/f'{stage}.jsonl'
    rows=[json.loads(l) for l in path.read_text(encoding='utf8').splitlines()]
    actual={key(r['job']):r for r in rows if 'result' in r};expected={key(j) for j in jobs(stage)}
    assert set(actual)==expected,(stage,len(actual),len(expected))
    assert len(rows)==len(actual),(stage,'duplicate/error rows')
    verify[stage]={'jobs':len(actual),'errors':0,'sha256':sha(path)};logs[stage]=rows

old=read(REPO/'models/closed-loop.json');a={ (r['seed'],r['regime']):r for r in old if r['strategy']=='active'}
rule=[r for r in logs['BC'] if r['job']['kind']=='fixed' and r['job']['variant']=='active']; assert len(rule)==120
for r in rule:
    x=r['result'];o=a[(x['config']['seed'],r['job']['regime'])]
    assert (x['success'],x['actions'],x['probes'],x['result']['outcome'])==(o['success'],o['actions'],o['probes'],o['outcome'])
verify['historic_fixed_exact_replay']=120
refs={'no_push':{r['config']['seed']:r for r in read(REPO/'models/clutter.json') if r['condition']=='drag'},
      'rule':{r['config']['seed']:r for r in read(REPO/'models/autonomous.json') if r['condition']=='drag'},
      'network':{r['seed']:r for r in read(REPO/'models/push-eval.json')['drag']}}
for r in logs['BC']:
    j=r['job'];v=j.get('variant')
    if j['kind']=='drag' and j['k']<40 and v in refs:
        x=r['result'];o=refs[v][x['config']['seed']];assert x['success']==o['success']
verify['historic_drag_success_exact_replay']=120
assert all(r['result']['exact_success'] and r['result']['exact_actions'] and r['result']['exact_outcome'] for r in logs['F'])
verify['historic_failure_exact_replay']=144
for name in ('imitation','risk','mixed'):
    for seed in SEEDS:
        folder=ROOT/'models'/name/str(seed);r=read(folder/'metrics.json')
        assert r['seed']==seed and r['sha256']==sha(REPO/'datasets/contact.npz')
        if name=='mixed':assert r['extra_sha256']==sha(REPO/'datasets/slippery.npz')
        digest=sha(folder/'contact.npz');g=[v for v in logs['A'] if v['job'].get('model')==name and v['job'].get('train_seed')==seed]
        assert len(g)==120 and all(v['result']['weights_sha256']==digest for v in g)
for seed in SEEDS:
    folder=ROOT/'models/push'/str(seed);r=read(folder/'push.json');assert r['seed']==seed and r['feedback']==0
    digest=sha(folder/'push.npz');g=[v for v in logs['A'] if v['job'].get('variant')=='seeded_push' and v['job'].get('train_seed')==seed]
    assert len(g)==120 and all(v['result']['push_sha256']==digest for v in g)
verify['weights_and_dataset_hashes']='20 models verified'
verify['seeds']=SEEDS
verify['git_head']=subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip()
verify['git_status']=subprocess.check_output(['git','-C',str(REPO),'status','--short'],text=True).strip()
assert verify['git_head']=='bf7e3071630a5542c03a901fdfe70d767ebbda69' and not verify['git_status']
sim_env={k:md.version(k) for k in ('numpy','mujoco')};sim_env.update(python=sys.version,executable=sys.executable)
verify['simulation_environment']=sim_env
verify['train_environment']=[{k:r[k] for k in ('device','torch','seed','seconds','domain','risk')} for r in [read(ROOT/'models'/n/str(s)/'metrics.json') for n in ('imitation','risk','mixed') for s in SEEDS]]
verify['source_sha256']={str(path.relative_to(REPO)):sha(path) for path in list((REPO/'datasets').glob('*'))+list((REPO/'models').glob('*')) if path.is_file()}
verify['script_sha256']={p.name:sha(p) for p in ROOT.glob('*.py')}
verify['script_sha256'].update({p.name:sha(p) for p in ROOT.glob('*.ps1')})
verify['generated_sha256']={p.name:sha(p) for p in (ROOT/'results.json',ROOT/'episode_results.csv',ROOT/'manuscript_v2.md')}
(ROOT/'manifest.json').write_text(json.dumps(verify,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps({k:v for k,v in verify.items() if k not in ('train_environment','source_sha256','script_sha256','generated_sha256')},ensure_ascii=False,indent=2))
