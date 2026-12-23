"""Check raw replay under the same pre-alignment protocol used by the three alternatives."""
from dual_transfer import ROOT, DualWorld, run
import json
import numpy as np

records=[r for r in json.loads((ROOT/'logs/dual_demonstrations.json').read_text(encoding='utf8')) if r['result']['success']]
original=json.loads((ROOT/'logs/dual_transfer.json').read_text(encoding='utf8'))
out=[]
for row in original['rows']:
    world=DualWorld(row['seed'],row['mu'])
    nearest=next(d for d in records if d['seed']==row['nearest'])
    path=np.array([s['command'] for s in nearest['samples'][1:]],dtype=float)
    if path.shape[-1]==4:path=np.pad(path,((0,0),(0,0),(0,1)))
    result=run(world,path,align=True)
    out.append(dict(seed=row['seed'],mu=row['mu'],nearest=row['nearest'],raw_aligned=result))
(ROOT/'logs/dual_raw_aligned.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8')
print('raw aligned success',sum(r['raw_aligned']['success'] for r in out),len(out))
