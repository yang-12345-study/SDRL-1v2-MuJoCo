"""Shared deterministic evaluation for M1/M2 (RecurrentPPO) and CPS/Switch (PPO)."""
import csv, json, os, sys, time
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

VALIDATION_SEED = 73514000   # model selection only
TEST_SEED = 73114000         # held-out reporting, same seeds as earlier batches


def build_env(arch, params, difficulty, scenario='test', m1=None, m2=None, start_expert='m1', pursuers=2):
    from mujoco_env.policies import make_policy_env
    env = make_policy_env(arch, pursuers, difficulty, goal_r=params['goal_r'], capture_r=params['capture_r'],
                          scenario=scenario, config=params, m1_path=m1, m2_path=m2,
                          start_expert=start_expert, max_switches=2)
    if arch == 'switch':
        env.switch_cost = 0.01   # value used by the original Switch trainer
    return env


def evaluate(arch, weights, params, difficulty, seed, episodes, out=None, m1=None, m2=None, start_expert='m1',
             scenario='test', pursuers=2):
    import numpy as np, torch
    torch.set_num_threads(1)
    env = build_env(arch, params, difficulty, scenario=scenario, m1=m1, m2=m2, start_expert=start_expert,
                    pursuers=pursuers)
    if arch == 'switch':
        from stable_baselines3 import PPO
        model = PPO.load(weights, device='cpu')
    else:
        from sb3_contrib import RecurrentPPO
        model = RecurrentPPO.load(weights, device='cpu')
    assert model.observation_space.shape == env.observation_space.shape
    counts = Counter(); rows = []; start = time.time()
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep); state = None; first = True; done = False
        scene = dict(getattr(env.env, '_port_scene_record', {}) or {})
        while not done:
            if arch == 'switch':
                act, _ = model.predict(obs, deterministic=True)
            else:
                act, state = model.predict(obs, state=state, episode_start=np.array([first]), deterministic=True)
            obs, _, t, tr, info = env.step(act); first = False; done = t or tr
        oc = info.get('outcome') or ('goal' if info.get('done_goal') else 'caught' if info.get('done_caught')
                                     else 'oob' if info.get('done_oob') else 'timeout')
        counts[oc] += 1
        rows.append(dict(episode=ep, seed=seed + ep, outcome=oc, m2_share=info.get('m2_share'),
                         switches=info.get('switches'), **scene))
    env.close()
    result = dict(arch=arch, weights=str(weights), difficulty=difficulty, first_seed=seed, episodes=episodes, scenario=scenario,
                  pursuers=pursuers,
                  outcomes=dict(counts), success_rate=counts['goal'] / episodes, seconds=time.time() - start,
                  start_expert=start_expert if arch == 'switch' else None, m1=m1, m2=m2)
    if arch == 'switch':
        result['mean_m2_share'] = float(np.mean([r['m2_share'] or 0 for r in rows]))
        result['mean_switches'] = float(np.mean([r['switches'] or 0 for r in rows]))
    if out:
        out = Path(out); out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(dict(result, episodes_detail=rows), indent=2))
    return result


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--arch', required=True); p.add_argument('--weights', required=True)
    p.add_argument('--config', required=True); p.add_argument('--difficulty', type=float, required=True)
    p.add_argument('--seed', type=int, default=VALIDATION_SEED); p.add_argument('--episodes', type=int, default=50)
    p.add_argument('--out', required=True); p.add_argument('--m1'); p.add_argument('--m2')
    p.add_argument('--start-expert', default='m1'); p.add_argument('--scenario', default='test')
    a = p.parse_args()
    params = json.loads(Path(a.config).read_text())['task_params']
    r = evaluate(a.arch, a.weights, params, a.difficulty, a.seed, a.episodes, a.out, a.m1, a.m2, a.start_expert,
                 a.scenario)
    print(json.dumps(r), flush=True)
