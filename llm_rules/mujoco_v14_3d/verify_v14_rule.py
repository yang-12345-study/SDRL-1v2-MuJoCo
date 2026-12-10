"""Offline check of the deployed MuJoCo V14 3D rule.

Replays the archived Medium development states through the rule runtime, reports the
agreement with the V14 SDRL-NN teacher labels recorded in the same pack, and compares
every number against golden_check.json. Needs numpy only: no MuJoCo, no teacher
checkpoint, no network.

    PYTHONPATH=.:oldroot LLM_RULE_OLD_ROOT=oldroot python verify_v14_rule.py
"""
from __future__ import annotations
import hashlib, json, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault('LLM_RULE_OLD_ROOT', str(HERE / 'oldroot'))
for p in (HERE, HERE / 'oldroot'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np
import v4lib as L


def main():
    rule = json.loads((HERE / 'rule_3d_opus55.json').read_text(encoding='utf-8'))
    pack = np.load(HERE / 'llm_runs/M5_claude_v14/packs/3d_dev_teacher.npz', allow_pickle=False)
    x, y = pack['x'], pack['y']
    choices = L.predict(rule['policy'], x, '3d')
    got = {
        'tag': rule['tag'],
        'kind': rule['policy']['kind'],
        'complexity': L.complexity(rule['policy']),
        'feature_columns': len(x[0]),
        'decisions': int(len(choices)),
        'teacher_agreement': round(float((choices == y).mean()), 4),
        'decision_sha256': hashlib.sha256(choices.astype('int64').tobytes()).hexdigest(),
        'pack_sha256': hashlib.sha256((HERE / 'llm_runs/M5_claude_v14/packs/3d_dev_teacher.npz').read_bytes()).hexdigest(),
        'rule_sha256': hashlib.sha256((HERE / 'rule_3d_opus55.json').read_bytes()).hexdigest(),
    }
    want = json.loads((HERE / 'golden_check.json').read_text(encoding='utf-8'))
    bad = {k: (want.get(k), v) for k, v in got.items() if want.get(k) != v}
    print(json.dumps(got, indent=1, sort_keys=True))
    if bad:
        print('MISMATCH', json.dumps(bad, indent=1, sort_keys=True))
        raise SystemExit(1)
    print('PASS: rule, fixtures and decisions match the published values')


if __name__ == '__main__':
    main()
