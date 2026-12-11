"""CPS / Switch training over frozen M1 and M2 experts (original Switch PPO settings)."""
import argparse, hashlib, json, os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from evalcore_20261118 import build_env


def atomic_json(path, data):
    tmp = path.with_suffix('.tmp'); tmp.write_text(json.dumps(data, indent=2)); tmp.replace(path)


class Limit(BaseCallback):
    def __init__(self, raw, out, limit, every):
        super().__init__(); self.raw = raw; self.out = out; self.limit = limit; self.every = every
        self.next = every; self.start = time.time()

    def _on_step(self):
        steps = self.raw.total_bottom_steps
        if steps >= self.next:
            self.model.save(self.out / f'checkpoint_{steps:09d}')
            self.next = (steps // self.every + 1) * self.every
            atomic_json(self.out / 'progress.json', dict(bottom_steps=steps, target=self.limit,
                        elapsed_seconds=time.time() - self.start, bottom_steps_per_second=steps / (time.time() - self.start)))
        return steps < self.limit


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tier', type=int, choices=[8], required=True); p.add_argument('--config', type=Path, required=True)
    p.add_argument('--m1', required=True); p.add_argument('--m2', required=True)
    p.add_argument('--start-expert', choices=['m1', 'm2'], required=True)
    p.add_argument('--seed', type=int, required=True); p.add_argument('--limit', type=int, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--scenario', choices=['train'], default='train')  # never 'test'
    p.add_argument('--pursuers', type=int, choices=[2], default=2)
    p.add_argument('--ent-coef', type=float, default=.01)
    a = p.parse_args()
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    if (a.out / 'config.json').exists(): raise RuntimeError('Output exists')
    a.out.mkdir(parents=True, exist_ok=True)
    protocol = json.loads(a.config.read_text()); params = protocol['task_params']
    difficulty = protocol['training_difficulties'][f'D{a.tier}']
    raw = build_env('switch', params, difficulty, scenario=a.scenario, m1=a.m1, m2=a.m2, start_expert=a.start_expert,
                    pursuers=a.pursuers)
    raw._ep_seed = a.seed + 1
    env = Monitor(raw, str(a.out / 'monitor.csv'), info_keywords=('outcome', 'm2_share', 'switches'))
    model = PPO('MlpPolicy', env, seed=a.seed, n_steps=1024, batch_size=256, n_epochs=5, gamma=.995,
                gae_lambda=.95, clip_range=.15, ent_coef=a.ent_coef, learning_rate=1e-4, device='cpu', verbose=0,
                policy_kwargs={'net_arch': {'pi': [256, 256], 'vf': [256, 256]}, 'activation_fn': torch.nn.SiLU})
    model.set_logger(configure(str(a.out / 'ppo'), ['csv']))
    cfg = dict(vars(a), out=str(a.out), config=str(a.config), protocol=protocol, difficulty=difficulty,
               arch='switch', hold=raw.hold_high_steps, max_switches=raw.max_switches, switch_cost=raw.switch_cost,
               frame_stack=raw.frame_stack, lure_max=raw.lure_max, pid=os.getpid(),
               trainer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    atomic_json(a.out / 'config.json', cfg)
    cb = Limit(raw, a.out, a.limit, 500000)
    while raw.total_bottom_steps < a.limit:
        model.learn(total_timesteps=model.n_steps, callback=cb, reset_num_timesteps=False)
    model.save(a.out / 'final')
    atomic_json(a.out / 'complete.json', dict(bottom_steps=raw.total_bottom_steps, elapsed_seconds=time.time() - cb.start))
    env.close()


if __name__ == '__main__':
    main()
