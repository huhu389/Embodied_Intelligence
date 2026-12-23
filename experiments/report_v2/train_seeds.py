"""Retrain the three contact configurations and push-value net without touching originals."""
from pathlib import Path
import argparse
import json
import os
import sys
import hashlib
import time

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1] / 'Embodied_Intelligence'
sys.path.insert(0, str(REPO))
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '2')
SEEDS = [17, 23, 42, 73, 101]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', default='auto')
    p.add_argument('--kind', choices=['contact', 'push', 'all'], default='all')
    args = p.parse_args()
    os.chdir(REPO)
    for seed in SEEDS:
        if args.kind in ('contact', 'all'):
            from train_contact import train
            for name, domain, risk in [('imitation','normal',0),('risk','normal',8),('mixed','mixed',8)]:
                out = ROOT / 'models' / name / str(seed)
                if (out / 'metrics.json').exists() and (out / 'contact.npz').exists():
                    continue
                print('START', name, seed, flush=True)
                train(REPO/'datasets/contact.npz', out, epochs=100, seed=seed, groups=2048,
                      device=args.device, risk=risk, domain=domain, extra=REPO/'datasets/slippery.npz')
                print('DONE',name,seed,flush=True)
        if args.kind in ('push', 'all'):
            from train_push import train as train_push
            out = ROOT / 'models' / 'push' / str(seed)
            if not (out / 'push.json').exists() or not (out / 'push.npz').exists():
                print('START push', seed, flush=True)
                start = time.monotonic()
                result = train_push(out, epochs=65, seed=seed, progress=lambda row: print(json.dumps(row), flush=True))
                print('DONE push', seed, 'seconds', time.monotonic()-start, result['test'], flush=True)


if __name__ == '__main__':
    main()
