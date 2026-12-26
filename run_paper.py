"""Run the D8 training stages and paired evaluation in a fresh directory."""
import argparse
from runtime_inputs import budget_for, collect
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
METHODS = ('pure', 'residual', 'sdrl')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limits', type=int, nargs=3,
                        metavar=('PURE', 'RESIDUAL', 'SELECTOR'))
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--test-seed', type=int, default=73114000)
    parser.add_argument('--episodes', type=int, default=400)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    budget = budget_for('mujoco_2d')
    args.limits = collect(parser, METHODS, args.limits,
                          defaults=[budget['pure_rl'], budget['residual_rl'], budget['sdrl_nn']],
                          expected_total=budget['sdrl_total'])
    if min(*args.limits, args.episodes) <= 0 or min(args.seed, args.test_seed) < 0:
        parser.error('Use positive limits and episode counts, and nonnegative seeds')
    if args.limits[2] <= 1024 * 50:
        parser.error('Increase the selector duration to allow a complete PPO rollout')
    out = args.out.resolve()
    if not args.dry_run:
        out.mkdir(parents=True, exist_ok=False)
        (out / 'plan.json').write_text(json.dumps(vars(args), default=str, indent=2))

    def run(script, method, *extra):
        cmd = [sys.executable, ROOT / script, '--method', method, *extra]
        if method == 'sdrl':
            for expert in METHODS[:2]:
                cmd.extend(['--' + expert, out / expert / 'final.zip'])
        print(subprocess.list2cmdline(list(map(str, cmd))), flush=True)
        if not args.dry_run:
            subprocess.run(list(map(str, cmd)), check=True, cwd=ROOT)

    for method, steps in zip(METHODS, args.limits):
        run('train.py', method, '--limit', steps, '--seed', args.seed, '--out', out / method)
    summary = {}
    for method in METHODS:
        dest = out / ('eval_' + method)
        run('evaluate.py', method, '--weights', out / method / 'final.zip',
            '--seed', args.test_seed, '--episodes', args.episodes, '--out', dest)
        if args.dry_run:
            continue
        result = json.loads((dest / 'result.json').read_text())
        cases = [{key: row[key] for key in ('seed', 'heading_offset_deg',
                  'interceptor_distances_m', 'interceptor_bearings_deg')}
                 for row in result['episodes_detail']]
        if method == 'pure':
            reference = cases
        if len(cases) != args.episodes or cases != reference or result['scenario'] != 'test':
            raise RuntimeError('Test cases differ between methods')
        summary[method] = dict(success_rate=result['success_rate'],
            bottom_steps=json.loads((out / method / 'complete.json').read_text())['bottom_steps'])
    if not args.dry_run:
        (out / 'summary.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
