"""Export human-readable, unrounded result tables alongside the native JSONL logs."""
from pathlib import Path
import json
import csv

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'result_tables';OUT.mkdir(exist_ok=True)
r=json.loads((ROOT/'results.json').read_text(encoding='utf8'))


def write(name,rows):
    rows=list(rows)
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (OUT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


write('contact_seed_metrics',(
    dict(config=name,seed=seed,split=split,groups=log[split]['groups'],valid_holds=log[split]['valid_holds'],
         reliability_accuracy=log[split]['reliability_accuracy'],mass_mae_g=log[split]['mass_mae_g'])
    for name in ('imitation','risk','mixed') for seed in (17,23,42,73,101)
    for log in [json.loads((ROOT/'models'/name/str(seed)/'metrics.json').read_text())] for split in ('test','low_friction')))
write('contact_multi_seed_summary',(
    dict(config=k,split=split,metric=metric,n=v['n'],mean=v['mean'],sample_sd=v['sd'])
    for k,reg in r['contact'].items() for split,metrics in reg.items() for metric,v in metrics.items()))
write('fixed_seed_metrics',(
    dict(config=k,training_seed=x['seed'],regime=g,**{m:x[g][m] for m in ('n','success','rate','probes','strong','strong_success','cost')})
    for k,v in r['fixed'].items() for x in v.get('per_seed',[]) for g in ('normal','slippery','total')))
write('fixed_strategy_cost',(
    dict(config=k,**{m:v['aggregate'][m] for m in ('n','success','rate','probes','strong','strong_success','cost')})
    for k,v in r['fixed'].items()))
write('probe_ablation',(
    dict(variant=k,case=c,**{m:v[m] for m in ('n','success','rate','probes')})
    for k,vals in r['probe'].items() for c,v in vals.items()))
write('push_seed_metrics',(
    dict(seed=seed,heldout_success=log['test']['network']['success'],heldout_n=log['test']['network']['n'],
         mean_return=log['test']['network']['mean_return'],unsafe=log['test']['network']['unsafe'],
         drag_success=g['success'],drag_n=g['n'],drag_rate=g['rate'])
    for seed in (17,23,42,73,101) for log in [json.loads((ROOT/'models/push'/str(seed)/'push.json').read_text())]
    for g in r['push']['drag_seeded']['per_seed'] if g['seed']==seed))
write('push_single_random_full',(
    dict(layout_seed=rec['result']['seed'],candidate_count=rec['result']['count'],chosen_index=rec['result']['index'],
         **{f'{k}_{m}':rec['result'][k][m] for k in ('random','rule') for m in ('success','reward','unsafe','cleared','collateral_mm')})
    for rec in [json.loads(l) for l in (ROOT/'logs/BC.jsonl').read_text(encoding='utf8').splitlines()] if rec['job']['kind']=='single'))
write('drag_wilson',(
    dict(strategy=k,success=v['fresh']['success'],n=v['fresh']['n'],rate=v['fresh']['rate'],
         lower=v['fresh']['wilson'][0],upper=v['fresh']['wilson'][1],pushes=v['fresh']['pushes'])
    for k,v in r['drag'].items() if isinstance(v,dict)))
write('drag_mcnemar',(
    dict(family=family,**v) for family in ('test','all_pairs') for v in r['drag'][family]))
write('sensitivity',(
    dict(parameter=k,value=x['value'],n=x['n'],success=x['success'],rate=x['rate'],
         probes=x['probes'],mean_probes=x['probes']/x['n']) for k,group in r['sensitivity'].items() for x in group))
write('failure_diagnostics',r['failure']['records'])
write('dual_transfer',(
    dict(method=k,success=v,n=r['dual']['n']) for k,v in r['dual']['success'].items()))
print('result tables',len(list(OUT.glob('*.csv'))))
