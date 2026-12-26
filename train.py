"""Train Pure RL, Residual RL or the SDRL-NN selector on the planar 1v2 task (scene D8)."""
from pathlib import Path
import argparse
from runtime_inputs import budget_for, collect
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / 'configs' / 'protocol_1v2_tiers_20261119.json'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method', choices=['pure', 'residual', 'sdrl'], required=True)
    p.add_argument('--limit', type=int, help='environment interactions')
    p.add_argument('--standalone', action='store_true',
                   help='train a Pure or Residual baseline with the full paper budget')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--pure', type=Path, help='frozen Pure RL model (sdrl only)')
    p.add_argument('--residual', type=Path, help='frozen Residual RL model (sdrl only)')
    a = p.parse_args()
    budget = budget_for('mujoco_2d')
    targets = dict(pure=budget['pure_rl'], residual=budget['residual_rl'], sdrl=budget['sdrl_nn'])
    if a.standalone and a.method == 'sdrl':
        p.error('--standalone requires --method pure or residual')
    target = budget['standalone_each'] if a.standalone else targets[a.method]
    a.limit, = collect(p, [a.method], None if a.limit is None else [a.limit],
                       defaults=[target], expected_total=target if a.standalone else None)
    if not a.standalone and a.limit > budget['sdrl_total'] - 2:
        p.error('A component budget must leave positive budgets for the other two stages.')
    out = a.out.resolve()
    if out.exists():
        p.error(f'output directory must be new: {out}')
    common = ['--tier', '8', '--pursuers', '2', '--config', str(CONFIG),
              '--seed', str(a.seed), '--limit', str(a.limit), '--out', str(out)]
    if a.method == 'sdrl':
        if a.pure is None or a.residual is None:
            p.error('--pure and --residual are required for --method sdrl')
        cmd = [sys.executable, str(ROOT / 'tools' / 'train_cps_1v2.py'), *common,
               '--m1', str(a.pure.resolve()), '--m2', str(a.residual.resolve()),
               '--start-expert', 'm1', '--scenario', 'train']
    else:
        arch = 'm1' if a.method == 'pure' else 'm2'
        cmd = [sys.executable, str(ROOT / 'tools' / 'train_1v2.py'), *common,
               '--arch', arch, '--scenario', 'train']
    raise SystemExit(subprocess.call(cmd, cwd=ROOT))


if __name__ == '__main__':
    main()
