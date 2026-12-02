#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import time
from pathlib import Path
from typing import Optional, List, Tuple, Dict

import numpy as np
import torch as th

from stable_baselines3 import SAC, TD3, PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor, VecNormalize
from stable_baselines3.common.utils import set_random_seed

from model1_pursuit_evasion_gym_3d_pure_rl_aero_h2500_aligned import PursuitEvasionEnv

FAIR_POLICY_KWARGS = dict(net_arch=[256, 256])


def pick_latest_ckpt(ckpt_dir: str) -> Optional[str]:
    p = Path(ckpt_dir)
    if not p.exists():
        return None
    zips = sorted(p.glob('*.zip'), key=lambda x: x.stat().st_mtime, reverse=True)
    return str(zips[0]) if zips else None


def make_env(rank: int, base_seed: int, difficulty: float):
    def _init():
        env = PursuitEvasionEnv(difficulty=difficulty)
        env.reset(seed=base_seed + rank)
        return env
    return _init


class OutcomeEvalCallback(BaseCallback):
    def __init__(
        self,
        eval_env,
        eval_freq: int,
        n_eval_episodes: int,
        run_dir: Path,
        deterministic: bool = True,
        verbose: int = 1,
        goal_window: int = 5,
        diff_min: float = 0.55,
        diff_max: float = 1.0,
        goal_r_min: float = 20.0,
        goal_r_step: float = 20.0,
        goal_r_threshold: float = 0.60,
        diff_threshold: float = 0.75,
        min_goal_r_for_diff_ramp: float = 160.0,
        alpha_high: float = 0.05,
        alpha_mid: float = 0.02,
        alpha_low: float = 0.01,
        alpha_mid_goal_r: float = 250.0,
        alpha_low_goal_r: float = 120.0,
    ):
        super().__init__(verbose)
        self.eval_env = eval_env
        self.eval_freq = int(eval_freq)
        self.n_eval_episodes = int(n_eval_episodes)
        self.run_dir = Path(run_dir)
        self.deterministic = deterministic

        self.best_mean_reward = -np.inf

        self.goal_window = int(goal_window)
        self._recent_goal_rates: List[float] = []
        self.diff_min = float(diff_min)
        self.diff_max = float(diff_max)
        self._curr_diff: Optional[float] = None

        self.goal_r_min = float(goal_r_min)
        self.goal_r_step = float(goal_r_step)
        self.goal_r_threshold = float(goal_r_threshold)
        self.diff_threshold = float(diff_threshold)
        self.min_goal_r_for_diff_ramp = float(min_goal_r_for_diff_ramp)
        self._curr_goal_r: Optional[float] = None

        self.alpha_high = float(alpha_high)
        self.alpha_mid = float(alpha_mid)
        self.alpha_low = float(alpha_low)
        self.alpha_mid_goal_r = float(alpha_mid_goal_r)
        self.alpha_low_goal_r = float(alpha_low_goal_r)
        self._last_alpha: Optional[float] = None

    def _sync_vecnormalize_stats(self):
        train_env = self.model.get_env()
        if isinstance(train_env, VecNormalize) and isinstance(self.eval_env, VecNormalize):
            self.eval_env.obs_rms = train_env.obs_rms

    def _get_current_goal_r(self) -> Optional[float]:
        train_env = self.model.get_env()
        if train_env is None:
            return None
        try:
            vals = train_env.env_method('get_goal_r')
            if vals:
                return float(vals[0])
        except Exception:
            return None
        return None

    def _set_sac_alpha(self, alpha_value: float):
        if not isinstance(self.model, SAC):
            return
        self.model.ent_coef = float(alpha_value)
        self.model.ent_coef_tensor = th.tensor(float(alpha_value), device=self.model.device)
        self.model.log_ent_coef = None
        self.model.ent_coef_optimizer = None

    def _maybe_adjust_alpha(self):
        goal_r = self._get_current_goal_r()
        if goal_r is None or not isinstance(self.model, SAC):
            return

        if goal_r > self.alpha_mid_goal_r:
            alpha = self.alpha_high
        elif goal_r > self.alpha_low_goal_r:
            alpha = self.alpha_mid
        else:
            alpha = self.alpha_low

        if self._last_alpha is None or abs(alpha - self._last_alpha) > 1e-12:
            self._set_sac_alpha(alpha)
            self._last_alpha = alpha
            if self.verbose:
                print(f'[AdaptiveAlpha] goal_r={goal_r:.1f} -> ent_coef={alpha:.4f}')

    def _maybe_adjust_difficulty(self, goal_rate: float):
        train_env = self.model.get_env()
        if train_env is None:
            return

        if self._curr_diff is None:
            try:
                self._curr_diff = float(train_env.get_attr('difficulty')[0])
            except Exception:
                self._curr_diff = self.diff_min

        curr_goal_r = self._get_current_goal_r()
        if curr_goal_r is None:
            return

        self._recent_goal_rates.append(goal_rate)
        if len(self._recent_goal_rates) > self.goal_window:
            self._recent_goal_rates.pop(0)
        avg_goal = float(np.mean(self._recent_goal_rates))

        if curr_goal_r > self.min_goal_r_for_diff_ramp:
            if avg_goal < 0.10:
                new_diff = max(self.diff_min, self._curr_diff - 0.01)
            elif avg_goal < 0.30:
                new_diff = max(self.diff_min, self._curr_diff - 0.005)
            else:
                new_diff = self._curr_diff
        else:
            if avg_goal < 0.10:
                new_diff = max(self.diff_min, self._curr_diff - 0.01)
            elif avg_goal < 0.30:
                new_diff = max(self.diff_min, self._curr_diff - 0.005)
            elif avg_goal >= self.diff_threshold:
                new_diff = min(self.diff_max, self._curr_diff + 0.01)
            else:
                new_diff = self._curr_diff

        if abs(new_diff - self._curr_diff) < 1e-12:
            return

        self._curr_diff = float(new_diff)
        try:
            train_env.env_method('set_difficulty', self._curr_diff)
            self.eval_env.env_method('set_difficulty', self._curr_diff)
            if self.verbose:
                print(
                    f'[AdaptiveCurriculum] avg_goal={avg_goal:.3f}, goal_r={curr_goal_r:.1f} '
                    f'-> difficulty={self._curr_diff:.3f}'
                )
        except Exception as e:
            if self.verbose:
                print(f'[AdaptiveCurriculum] set_difficulty failed: {e}')

    def _maybe_adjust_goal_r(self, goal_rate: float) -> bool:
        train_env = self.model.get_env()
        if train_env is None:
            return False

        if self._curr_goal_r is None:
            self._curr_goal_r = self._get_current_goal_r()
            if self._curr_goal_r is None:
                return False

        if goal_rate > self.goal_r_threshold and self._curr_goal_r > self.goal_r_min:
            new_goal_r = max(self.goal_r_min, self._curr_goal_r - self.goal_r_step)
            if new_goal_r < self._curr_goal_r:
                try:
                    train_env.env_method('set_goal_r', new_goal_r)
                    self.eval_env.env_method('set_goal_r', new_goal_r)
                    if self.verbose:
                        print(
                            f'[AdaptiveGoalR] goal_rate={goal_rate:.3f} > {self.goal_r_threshold}, '
                            f'reducing goal_r from {self._curr_goal_r:.1f} to {new_goal_r:.1f}'
                        )
                    self._curr_goal_r = new_goal_r
                    if new_goal_r == self.goal_r_min and self.verbose:
                        print(f'[GoalR] Reached minimum goal radius ({self.goal_r_min})')
                    self._maybe_adjust_alpha()
                    return True
                except Exception as e:
                    if self.verbose:
                        print(f'[AdaptiveGoalR] Failed to set goal_r: {e}')

        self._maybe_adjust_alpha()
        return False

    def _evaluate_once(self) -> Tuple[float, float, Dict[str, float]]:
        goal = caught = oob = timeout = crash = 0
        ep_rewards: List[float] = []
        ep_lens: List[int] = []

        for _ in range(self.n_eval_episodes):
            reset_out = self.eval_env.reset()
            obs = reset_out[0] if isinstance(reset_out, tuple) else reset_out
            done = False
            ep_rew = 0.0
            ep_len = 0

            while not done:
                action, _ = self.model.predict(obs, deterministic=self.deterministic)
                step_out = self.eval_env.step(action)

                if isinstance(step_out, tuple) and len(step_out) == 5:
                    obs, rew, terminated, truncated, infos = step_out
                    done = bool(terminated[0] or truncated[0]) if hasattr(terminated, '__len__') else bool(terminated or truncated)
                else:
                    obs, rew, dones, infos = step_out  # type: ignore
                    done = bool(dones[0]) if hasattr(dones, '__len__') else bool(dones)

                info = infos[0] if isinstance(infos, (list, tuple)) else infos
                ep_rew += float(rew[0]) if hasattr(rew, '__len__') else float(rew)
                ep_len += 1

                if done:
                    if info.get('done_goal', False):
                        goal += 1
                    elif info.get('done_caught', False):
                        caught += 1
                    elif info.get('done_crash', False):
                        crash += 1
                    elif info.get('done_oob', False):
                        oob += 1
                    elif info.get('done_timeout', False):
                        timeout += 1
                    break

            ep_rewards.append(ep_rew)
            ep_lens.append(ep_len)

        mean_reward = float(np.mean(ep_rewards)) if ep_rewards else -np.inf
        mean_len = float(np.mean(ep_lens)) if ep_lens else 0.0
        detail = {
            'goal': goal / max(1, self.n_eval_episodes),
            'caught': caught / max(1, self.n_eval_episodes),
            'crash': crash / max(1, self.n_eval_episodes),
            'oob': oob / max(1, self.n_eval_episodes),
            'timeout': timeout / max(1, self.n_eval_episodes),
            'mean_len': mean_len,
        }
        return mean_reward, mean_len, detail

    def _on_step(self) -> bool:
        if self.eval_freq <= 0:
            return True
        if (self.num_timesteps % self.eval_freq) != 0:
            return True

        self._sync_vecnormalize_stats()
        self._maybe_adjust_alpha()

        mean_reward, mean_len, detail = self._evaluate_once()
        goal_rate = float(detail['goal'])

        if self.verbose:
            print(f'Eval num_timesteps={self.num_timesteps}, mean_reward={mean_reward:.2f}, mean_len={mean_len:.2f}')
            alpha_now = self._last_alpha if self._last_alpha is not None else -1.0
            goal_r_now = self._get_current_goal_r()
            print(
                f"[Eval detail] goal={detail['goal']:.3f}, caught={detail['caught']:.3f}, "
                f"crash={detail['crash']:.3f}, oob={detail['oob']:.3f}, timeout={detail['timeout']:.3f}, "
                f"goal_r={goal_r_now if goal_r_now is not None else -1:.1f}, alpha={alpha_now:.4f}"
            )

        if mean_reward > self.best_mean_reward:
            self.best_mean_reward = mean_reward
            path = self.run_dir / 'best_reward_model.zip'
            self.model.save(str(path))
            train_env = self.model.get_env()
            if isinstance(train_env, VecNormalize):
                train_env.save(str(self.run_dir / 'best_reward_vecnormalize.pkl'))
            if self.verbose:
                print(f'[BestReward] New best mean_reward={mean_reward:.2f} -> {path}')

        goal_r_changed = self._maybe_adjust_goal_r(goal_rate)
        if not goal_r_changed:
            self._maybe_adjust_difficulty(goal_rate)

        train_env = self.model.get_env()
        if isinstance(train_env, VecNormalize):
            train_env.save(str(self.run_dir / 'vecnormalize.pkl'))
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--algo', type=str, default='ppo', choices=['sac', 'td3', 'ppo'])
    ap.add_argument('--steps', type=int, default=5_000_000)
    ap.add_argument('--device', type=str, default='cpu')
    ap.add_argument('--n_envs', type=int, default=16)
    ap.add_argument('--seed', type=int, default=0)

    ap.add_argument('--eval_freq', type=int, default=20_000)
    ap.add_argument('--n_eval_episodes', type=int, default=50)
    ap.add_argument('--normalize', action='store_true')

    ap.add_argument('--auto_resume', action='store_true')
    ap.add_argument('--resume_path', type=str, default=None)
    ap.add_argument('--difficulty', type=float, default=0.55)

    ap.add_argument('--goal_r_min', type=float, default=20.0)
    ap.add_argument('--goal_r_step', type=float, default=10.0)
    ap.add_argument('--goal_r_threshold', type=float, default=0.60)
    ap.add_argument('--diff_threshold', type=float, default=0.75)
    ap.add_argument('--min_goal_r_for_diff_ramp', type=float, default=160.0)
    ap.add_argument('--ckpt_freq', type=int, default=50_000, help='每隔多少总环境步保存一次 checkpoint')

    ap.add_argument('--alpha_high', type=float, default=0.05)
    ap.add_argument('--alpha_mid', type=float, default=0.02)
    ap.add_argument('--alpha_low', type=float, default=0.01)
    ap.add_argument('--alpha_mid_goal_r', type=float, default=250.0)
    ap.add_argument('--alpha_low_goal_r', type=float, default=120.0)

    args = ap.parse_args()
    set_random_seed(args.seed)

    run_dir = Path('runs_pe_1v2_model1_pure_rl_aero_h2500_aligned') / f'{args.algo.upper()}_{int(time.time())}'
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = run_dir / 'ckpt'
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print('\n===== NEW training (Model1 3D Pure RL Aero H2500 aligned) =====')
    print(f'Using {args.device} device')
    print(f'Logging to {run_dir}')

    if args.n_envs > 1:
        env_fns = [make_env(i, base_seed=args.seed, difficulty=args.difficulty) for i in range(args.n_envs)]
        env = SubprocVecEnv(env_fns)
    else:
        env = DummyVecEnv([make_env(0, base_seed=args.seed, difficulty=args.difficulty)])

    env = VecMonitor(env, filename=str(run_dir / 'monitor.csv'))

    vecnorm_path = run_dir / 'vecnormalize.pkl'
    if args.normalize:
        env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.0)
        print('[VecNormalize] enabled')

    eval_env = DummyVecEnv([make_env(0, base_seed=args.seed + 123456, difficulty=args.difficulty)])
    eval_env = VecMonitor(eval_env)
    if args.normalize:
        eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, clip_obs=10.0)
        eval_env.training = False

    if args.algo == 'sac':
        model_cls = SAC
        model_kwargs = dict(
            learning_rate=3e-4,
            buffer_size=1_000_000,
            learning_starts=10_000,
            batch_size=1024,
            tau=0.005,
            gamma=0.999,
            train_freq=1,
            gradient_steps=1,
            ent_coef=args.alpha_high,
            target_update_interval=1,
            policy_kwargs=FAIR_POLICY_KWARGS,
            verbose=1,
            device=args.device,
        )
    elif args.algo == 'td3':
        model_cls = TD3
        model_kwargs = dict(
            learning_rate=1e-3,
            buffer_size=1_000_000,
            learning_starts=10_000,
            batch_size=256,
            tau=0.02,
            gamma=0.99,
            train_freq=1,
            gradient_steps=1,
            policy_kwargs=FAIR_POLICY_KWARGS,
            verbose=1,
            device=args.device,
        )
    else:
        model_cls = PPO
        model_kwargs = dict(
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=256,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.0,
            policy_kwargs=FAIR_POLICY_KWARGS,
            verbose=1,
            device=args.device,
        )

    model_path = None
    if args.resume_path is not None:
        model_path = args.resume_path
        print(f'[Resume] specified path: {model_path}')
    elif args.auto_resume:
        model_path = pick_latest_ckpt(str(ckpt_dir))
        if model_path:
            print(f'[Resume] found ckpt: {model_path}')

    if model_path:
        loaded = False
        for algo_cls in [PPO, SAC, TD3]:
            try:
                model = algo_cls.load(model_path, device=args.device)
                print(f'[Resume] Model loaded as {algo_cls.__name__}.')
                loaded = True
                break
            except Exception as e:
                print(f'[Resume] Failed to load as {algo_cls.__name__}: {e}')
                continue
        if not loaded:
            raise RuntimeError(f'Could not load model from {model_path} with any known algorithm.')
        model.set_env(env)

        if isinstance(model, SAC):
            model.ent_coef = float(args.alpha_high)
            model.ent_coef_tensor = th.tensor(float(args.alpha_high), device=model.device)
            model.log_ent_coef = None
            model.ent_coef_optimizer = None

        if args.normalize:
            vecnorm_path_model = Path(model_path).parent / 'vecnormalize.pkl'
            if vecnorm_path_model.exists():
                saved_stats = VecNormalize.load(str(vecnorm_path_model))
                env.obs_rms = saved_stats.obs_rms
                if hasattr(env, 'ret_rms'):
                    env.ret_rms = saved_stats.ret_rms
                print(f'[Resume] Loaded VecNormalize stats from {vecnorm_path_model}')
    else:
        model = model_cls('MlpPolicy', env, **model_kwargs)

    effective_ckpt_freq = max(1, args.ckpt_freq // max(1, args.n_envs))
    print(f'[Checkpoint] ckpt_freq(total_env_steps)={args.ckpt_freq}, effective_save_freq(calls)={effective_ckpt_freq}')

    ckpt_cb = CheckpointCallback(
        save_freq=effective_ckpt_freq,
        save_path=str(ckpt_dir),
        name_prefix='model',
        save_vecnormalize=args.normalize,
    )
    eval_cb = OutcomeEvalCallback(
        eval_env=eval_env,
        eval_freq=args.eval_freq,
        n_eval_episodes=args.n_eval_episodes,
        run_dir=run_dir,
        deterministic=True,
        verbose=1,
        goal_r_min=args.goal_r_min,
        goal_r_step=args.goal_r_step,
        goal_r_threshold=args.goal_r_threshold,
        diff_threshold=args.diff_threshold,
        min_goal_r_for_diff_ramp=args.min_goal_r_for_diff_ramp,
        alpha_high=args.alpha_high,
        alpha_mid=args.alpha_mid,
        alpha_low=args.alpha_low,
        alpha_mid_goal_r=args.alpha_mid_goal_r,
        alpha_low_goal_r=args.alpha_low_goal_r,
    )
    model.learn(total_timesteps=args.steps, callback=[ckpt_cb, eval_cb])
    print(f'[Done] training finished. checkpoints and best_reward are in {run_dir}')


if __name__ == '__main__':
    main()
