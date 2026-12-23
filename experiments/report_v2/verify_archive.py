"""Verify preserved experiment files and run/weight provenance with the standard library."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


release = read(ROOT / 'release_sha256.json')
for name, expected in release['files'].items():
    path = ROOT / name
    assert path.is_file(), f'Missing: {name}'
    assert sha(path) == expected, f'Hash mismatch: {name}'

original = read(ROOT / 'manifest.json')
assert original['git_head'] == 'bf7e3071630a5542c03a901fdfe70d767ebbda69'
logs = {}
for stage, count in [('A', 2400), ('BC', 1258), ('D', 1218), ('F', 144)]:
    path = ROOT / 'logs' / f'{stage}.jsonl'
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    assert len(rows) == count == original[stage]['jobs']
    assert all('result' in row and 'error' not in row for row in rows)
    assert len({json.dumps(row['job'], sort_keys=True, ensure_ascii=False) for row in rows}) == count
    assert sha(path) == original[stage]['sha256']
    logs[stage] = rows

for name in ('imitation', 'risk', 'mixed'):
    for seed in original['seeds']:
        model = ROOT / 'models' / name / str(seed)
        info = read(model / 'metrics.json')
        assert info['seed'] == seed
        digest = sha(model / 'contact.npz')
        rows = [r for r in logs['A'] if r['job'].get('model') == name and r['job'].get('train_seed') == seed]
        assert len(rows) == 120 and all(r['result']['weights_sha256'] == digest for r in rows)

for seed in original['seeds']:
    model = ROOT / 'models' / 'push' / str(seed)
    info = read(model / 'push.json')
    assert info['seed'] == seed
    digest = sha(model / 'push.npz')
    rows = [r for r in logs['A'] if r['job'].get('variant') == 'seeded_push' and r['job'].get('train_seed') == seed]
    assert len(rows) == 120 and all(r['result']['push_sha256'] == digest for r in rows)

assert all(r['result']['exact_success'] and r['result']['exact_actions'] and r['result']['exact_outcome'] for r in logs['F'])
assert len(list((ROOT / 'logs' / 'failure_frames').glob('*.json.gz'))) == 144
results = read(ROOT / 'results.json')
assert results['counts'] == {k: len(v) for k, v in logs.items()}
assert [results['drag'][key]['fresh']['success'] for key in ('no_push', 'rule', 'network', 'random_push')] == [100, 111, 109, 109]
assert all(results['drag'][key]['fresh']['n'] == 120 for key in ('no_push', 'rule', 'network', 'random_push'))
print(f'Archive verified: {len(release["files"])} files, 20 trained models, 5020 unique experiment jobs, 144 failure replays.')
