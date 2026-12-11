"""Evaluate a trained planar 1v2 policy (scene D8) on the test set."""
from pathlib import Path
import argparse
import json
import os
import sys

for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[key] = '1'
ROOT = Path(__file__).resolve().parent
DIFFICULTY = 0.405  # scene D8


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method', choices=['pure', 'residual', 'sdrl'], required=True)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--pure', type=Path, help='frozen Pure RL model (sdrl only)')
    p.add_argument('--residual', type=Path, help='frozen Residual RL model (sdrl only)')
    p.add_argument('--episodes', type=int, default=400)
    p.add_argument('--seed', type=int, default=73114000, help='first test seed')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.episodes <= 0:
        p.error('--episodes must be positive')
    if a.method == 'sdrl' and (a.pure is None or a.residual is None):
        p.error('--pure and --residual are required for --method sdrl')
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)

    import torch
    torch.set_num_threads(1)
    sys.path.insert(0, str(ROOT / 'tools'))
    sys.path.insert(0, str(ROOT))
    from evalcore_20261118 import evaluate

    params = json.loads((ROOT / 'configs' / 'protocol_1v2_tiers_20261119.json')
                        .read_text(encoding='utf-8'))['task_params']
    arch = {'pure': 'm1', 'residual': 'm2', 'sdrl': 'switch'}[a.method]
    kwargs = dict(start_expert='m1', pursuers=2)
    if a.method == 'sdrl':
        kwargs.update(m1=str(a.pure.resolve()), m2=str(a.residual.resolve()))
    result = evaluate(arch, str(a.weights.resolve()), params, DIFFICULTY, a.seed, a.episodes,
                      str(out / 'result.json'), scenario='test', **kwargs)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
