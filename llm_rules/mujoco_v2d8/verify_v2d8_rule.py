"""Offline check of the deployed MuJoCo planar 1v2 D8 rule.

Replays the archived Medium development states through the rule runtime, reports the
agreement with the CPS-NN teacher labels recorded in the same pack, and compares every
number against golden_check.json. Needs numpy only: no MuJoCo, no teacher checkpoint.

    PYTHONPATH=.:old LLM_RULE_OLD_ROOT=old python verify_v2d8_rule.py

For the closed-loop paired test on the 400 held-out seeds, see final_test_v2d8.py and the
note on its environment dependency in README.md.
"""
from __future__ import annotations
import hashlib, json, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault('LLM_RULE_OLD_ROOT', str(HERE / 'old'))
for p in (HERE, HERE / 'old'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np
import v4lib as L

PACK = HERE / 'llm_runs/V2D8_claude/packs/v2d8_dev_teacher.npz'
RULE = HERE / 'V2D8_claude_frozen.json'


def main():
    frozen = json.loads(RULE.read_text(encoding='utf-8'))
    final = frozen['final']['v2d8']
    pack = np.load(PACK, allow_pickle=False)
    x, y = pack['x'], pack['y']
    choices = L.predict(final['policy'], x, 'v2d8')
    got = {
        'tag': final['tag'],
        'kind': final['policy']['kind'],
        'complexity': L.complexity(final['policy']),
        'dev_medium_success': final['dev_medium_success'],
        'confirm_medium_success': final['confirm']['medium'],
        'observation_width': int(x.shape[1]),
        'decisions': int(len(choices)),
        'teacher_agreement': round(float((choices == y).mean()), 4),
        'decision_sha256': hashlib.sha256(choices.astype('int64').tobytes()).hexdigest(),
        'pack_sha256': hashlib.sha256(PACK.read_bytes()).hexdigest(),
        'rule_sha256': hashlib.sha256(RULE.read_bytes()).hexdigest(),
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
