"""Validate the planar selector input, window accounting and initial dwell."""
import argparse
from pathlib import Path
import json
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'tools'))
from evalcore_20261118 import build_env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pure', required=True)
    parser.add_argument('--residual', required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    params = json.loads((ROOT/'configs/protocol_1v2_tiers_20261119.json').read_text())['task_params']
    env = build_env('switch', params, .405, 'train', args.pure, args.residual)
    try:
        obs, _ = env.reset(seed=29)
        assert obs.shape == (201,)
        previous = 0
        switches = 0
        for step in range(100):
            np.testing.assert_allclose(obs[-3:], obs[-6:-3]-obs[-9:-6], atol=1.e-6)
            obs, reward, term, trunc, info = env.step(1-previous)
            current = info['active']
            assert step or current == 0
            cost = 0.01 * int(current != previous)
            assert info['switch_penalty'] == cost
            assert abs(reward - (sum(info['expert_rewards'])-cost)) < 1.e-8
            assert len(info['expert_rewards']) == info['high_steps_this_meta']
            assert 0 < info['bottom_steps_this_meta'] <= 50
            switches += int(current != previous)
            previous = current
            if term or trunc:
                assert info['switches'] == switches <= 2
                print('PASS', step+1, 'windows,', switches, 'switches')
                return
            assert info['bottom_steps_this_meta'] == 50
        raise AssertionError('Episode limit exceeded')
    finally:
        env.close()


if __name__ == '__main__':
    main()
