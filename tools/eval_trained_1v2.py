"""Held-out, paired-seed evaluation of the protocol-specific M1/M2 runs."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from sb3_contrib import RecurrentPPO
from mujoco_env.policies import make_policy_env


def atomic_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False))
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--episodes', type=int, default=100)
    parser.add_argument('--seed', type=int, default=73114000)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--weights', type=Path, help='Evaluate a frozen intermediate checkpoint')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / 'episodes.csv').exists():
        raise RuntimeError('Evaluation output exists; use a new output directory')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    config = json.loads((args.run / 'config.json').read_text())
    protocol = config['protocol']
    env = make_policy_env(config['arch'], pursuers=2,
                          difficulty=config['difficulty'], scenario='test',
                          goal_r=protocol['task_params'].get('goal_r', .3),
                          capture_r=protocol['task_params'].get('capture_r', .6),
                          config=protocol['task_params'])
    weights = args.weights or args.run/'final.zip'
    model = RecurrentPPO.load(weights, device='cpu')
    assert model.observation_space == env.observation_space
    assert model.action_space == env.action_space
    base = dict(arch=config['arch'], tier=config['tier'], difficulty=config['difficulty'],
                requested_episodes=args.episodes, first_scene_seed=args.seed,
                scene_distribution='formation_v6_test', profile='sensor_noisy',
                deterministic_policy=True, oracle_policy_input=False,
                protocol_sha256=config['protocol_sha256'],
                weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                weights_path=str(weights),capture_r=float(env.env.params.capture_r),
                goal_r=float(env.env.params.goal_r),
                pid=os.getpid())
    atomic_json(args.out / 'config.json', base)
    counts = dict(goal=0, caught=0, oob=0, timeout=0)
    rewards = []
    start = time.time()
    fields = ['episode','seed','outcome','success','return','high_steps','bottom_steps','seconds']
    with (args.out/'episodes.csv').open('w', newline='') as stream, (args.out/'steps.jsonl').open('w') as trace:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for episode in range(args.episodes):
            obs, reset_info = env.reset(seed=args.seed + episode)
            assert not reset_info.get('oracle_track_initialization', False)
            state, first, done = None, True, False
            reward_sum, high_steps = 0., 0
            bottom_start = env.total_bottom_steps
            episode_start = time.time()
            while not done:
                assert np.isfinite(obs).all()
                action, state = model.predict(obs, state=state,
                    episode_start=np.array([first]), deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                first = False
                done = bool(terminated or truncated)
                reward_sum += float(reward)
                high_steps += 1
                trace.write(json.dumps(dict(episode=episode, seed=args.seed+episode,
                    high_step=high_steps, action=np.asarray(action).tolist(), reward=float(reward),
                    terminated=bool(terminated), truncated=bool(truncated)), allow_nan=False)+'\n')
            outcome = info.get('outcome')
            if outcome not in counts:
                outcome = 'goal' if info.get('done_goal') else 'caught' if info.get('done_caught') else 'oob' if info.get('done_oob') else 'timeout'
            counts[outcome] += 1
            rewards.append(reward_sum)
            writer.writerow({
                'episode':episode, 'seed':args.seed+episode,'outcome':outcome,
                'success':int(outcome=='goal'),'return':reward_sum,'high_steps':high_steps,
                'bottom_steps':env.total_bottom_steps-bottom_start,'seconds':time.time()-episode_start})
            stream.flush()
            trace.flush()
            n = episode + 1
            rate = counts['goal']/n
            # Wilson interval describes episode sampling uncertainty, not training-seed variation.
            z = 1.959963984540054
            center = (rate+z*z/(2*n))/(1+z*z/n)
            half = z*np.sqrt(rate*(1-rate)/n+z*z/(4*n*n))/(1+z*z/n)
            summary = dict(base, episodes_completed=n, outcomes=counts.copy(), success_rate=rate,
                success_rate_wilson95=[max(0.,center-half),min(1.,center+half)],
                mean_return=float(np.mean(rewards)),elapsed_seconds=time.time()-start,
                complete=n==args.episodes)
            atomic_json(args.out/'summary.json', summary)
            if n % 10 == 0 or n == 1:
                print(json.dumps(summary), flush=True)
    atomic_json(args.out/'complete.json', summary)
    env.close()


if __name__ == '__main__':
    main()
