"""Build the Pure RL and Residual RL environments of scene D8 and step them with random actions."""
from pathlib import Path
import json
import os
import sys

for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[key] = '1'
ROOT = Path(__file__).resolve().parent


def main():
    import numpy as np
    sys.path.insert(0, str(ROOT / 'tools'))
    sys.path.insert(0, str(ROOT))
    from evalcore_20261118 import build_env

    params = json.loads((ROOT / 'configs' / 'protocol_1v2_tiers_20261119.json')
                        .read_text(encoding='utf-8'))['task_params']
    from mujoco_env.policies import tier_scene_ranges
    report = []
    for split, expected in [('train', [52.5, 1.25, 39.375, 1.1, 3.0]),
                            ('test', [57.5, 0, 44.375, 0.9, 3.2])]:
        ranges = tier_scene_ranges(params['port_scene_tiers'], params['port_scene_widen'], 0.405, split)
        np.testing.assert_allclose([ranges['heading_deg'], *ranges['bearing_deg'], *ranges['distance_m']], expected)
        for name, arch in [('pure', 'm1'), ('residual', 'm2')]:
            env = build_env(arch, params, 0.405, scenario=split, pursuers=2)
            try:
                env.action_space.seed(0)
                obs, _ = env.reset(seed=73114000)
                steps = 0
                for _ in range(8):
                    obs, reward, terminated, truncated, _ = env.step(env.action_space.sample())
                    assert np.isfinite(obs).all() and np.isfinite(reward)
                    steps += 1
                    if terminated or truncated:
                        break
                report.append(dict(split=split, method=name, observation_shape=list(env.observation_space.shape),
                                   action_space=str(env.action_space), steps=steps))
            finally:
                env.close()
    print(json.dumps(dict(status='PASS', environments=report), indent=2))


if __name__ == '__main__':
    main()
