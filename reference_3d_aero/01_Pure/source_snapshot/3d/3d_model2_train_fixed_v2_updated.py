#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import time
from pathlib import Path
from typing import Optional, List, Tuple, Dict

import numpy as np

from stable_baselines3 import SAC, TD3, PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor, VecNormalize
from stable_baselines3.common.utils import set_random_seed

from model2_pursuit_evasion_gym_3d_fixed_updated import PursuitEvasionEnv

FAIR_POLICY_KWARGS = dict(net_arch=[256, 256])


# ------------------------- utils 工具类 -------------------------

def pick_latest_ckpt(ckpt_dir: str) -> Optional[str]:
    p = Path(ckpt_dir)
    if not p.exists():
        return None
    zips = sorted(p.glob("*.zip"), key=lambda x: x.stat().st_mtime, reverse=True)
    return str(zips[0]) if zips else None


def make_env(rank: int, base_seed: int, difficulty: float, reward_scale: float):
    def _init():
        env = PursuitEvasionEnv(difficulty=difficulty)
        env.reward_scale = float(reward_scale)
        env.reset(seed=base_seed + rank)
        return env
    return _init


# ------------------------- callbacks 回调体系 -------------------------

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
        diff_min: float = 0.60,
        diff_max: float = 1.0,
        goal_r_min: float = 20.0,
        goal_r_step: float = 10.0,
        goal_r_threshold: float = 0.80,
        diff_threshold: float = 0.85,
        min_goal_r_for_diff_ramp: float = 120.0,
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

    def _sync_vecnormalize_stats(self):
        """同步 VecNormalize 统计量到评估环境。"""
        train_env = self.model.get_env()
        if isinstance(train_env, VecNormalize) and isinstance(self.eval_env, VecNormalize):
            self.eval_env.obs_rms = train_env.obs_rms

    def _get_curr_diff(self) -> float:
        """获取当前 difficulty。"""
        train_env = self.model.get_env()
        if train_env is None:
            return self.diff_min
        if self._curr_diff is None:
            try:
                self._curr_diff = float(train_env.get_attr("difficulty")[0])  # type: ignore
            except Exception:
                self._curr_diff = self.diff_min
        return float(self._curr_diff)

    def _get_curr_goal_r(self) -> Optional[float]:
        """获取当前 goal_r。"""
        train_env = self.model.get_env()
        if train_env is None:
            return None
        if self._curr_goal_r is None:
            try:
                vals = train_env.env_method("get_goal_r")
                if vals:
                    self._curr_goal_r = float(vals[0])
                else:
                    return None
            except Exception as e:
                if self.verbose:
                    print(f"[GoalR] Failed to get current goal_r: {e}")
                return None
        return float(self._curr_goal_r)

    def _maybe_adjust_goal_r(self, avg_goal: float) -> bool:
        """
        课程逻辑：优先缩小 goal_r。
        返回是否发生了调整。
        """
        train_env = self.model.get_env()
        if train_env is None:
            return False

        curr_goal_r = self._get_curr_goal_r()
        if curr_goal_r is None:
            return False

        if avg_goal >= self.goal_r_threshold and curr_goal_r > self.goal_r_min:
            new_goal_r = max(self.goal_r_min, curr_goal_r - self.goal_r_step)
            if new_goal_r < curr_goal_r:
                try:
                    train_env.env_method("set_goal_r", new_goal_r)
                    self.eval_env.env_method("set_goal_r", new_goal_r)
                    self._curr_goal_r = new_goal_r
                    if self.verbose:
                        print(
                            f"[AdaptiveGoalR] avg_goal={avg_goal:.3f} >= {self.goal_r_threshold:.3f}, "
                            f"reducing goal_r from {curr_goal_r:.1f} to {new_goal_r:.1f}"
                        )
                    if new_goal_r == self.goal_r_min and self.verbose:
                        print(f"[GoalR] Reached minimum goal radius ({self.goal_r_min})")
                    return True
                except Exception as e:
                    if self.verbose:
                        print(f"[AdaptiveGoalR] Failed to set goal_r: {e}")
        return False

    def _maybe_adjust_difficulty(self, avg_goal: float) -> bool:
        """
        课程逻辑：在 goal_r 足够小之后，再逐步提升 difficulty。
        同时保留低胜率时的回退机制。
        """
        train_env = self.model.get_env()
        if train_env is None:
            return False

        curr_goal_r = self._get_curr_goal_r()
        curr_diff = self._get_curr_diff()

        if curr_goal_r is None:
            return False

        if curr_goal_r > self.min_goal_r_for_diff_ramp:
            if avg_goal < 0.30:
                new_diff = max(self.diff_min, curr_diff - 0.01)
            else:
                new_diff = curr_diff
        else:
            if avg_goal < 0.30:
                new_diff = max(self.diff_min, curr_diff - 0.01)
            elif avg_goal >= self.diff_threshold:
                new_diff = min(self.diff_max, curr_diff + 0.01)
            else:
                new_diff = curr_diff

        if abs(new_diff - curr_diff) > 1e-12:
            try:
                train_env.env_method("set_difficulty", new_diff)
                self.eval_env.env_method("set_difficulty", new_diff)
                self._curr_diff = new_diff
                if self.verbose:
                    print(f"[AdaptiveCurriculum] avg_goal={avg_goal:.3f} -> difficulty={new_diff:.3f}")
                return True
            except Exception as e:
                if self.verbose:
                    print(f"[AdaptiveCurriculum] set_difficulty failed: {e}")
        return False

    def _evaluate_once(self) -> Tuple[float, float, Dict[str, float]]:
        """
        运行评估回合，汇总 mean_reward / mean_len / 各类终止率。
        """
        goal = caught = oob = timeout = 0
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
                    done = bool(terminated[0] or truncated[0]) if hasattr(terminated, "__len__") else bool(terminated or truncated)
                else:
                    obs, rew, dones, infos = step_out  # type: ignore
                    done = bool(dones[0]) if hasattr(dones, "__len__") else bool(dones)

                info = infos[0] if isinstance(infos, (list, tuple)) else infos
                ep_rew += float(rew[0]) if hasattr(rew, "__len__") else float(rew)
                ep_len += 1

                if done:
                    if info.get("done_goal", False):
                        goal += 1
                    if info.get("done_caught", False):
                        caught += 1
                    if info.get("done_oob", False):
                        oob += 1
                    if info.get("done_timeout", False):
                        timeout += 1
                    break

            ep_rewards.append(ep_rew)
            ep_lens.append(ep_len)

        mean_reward = float(np.mean(ep_rewards)) if ep_rewards else -np.inf
        mean_len = float(np.mean(ep_lens)) if ep_lens else 0.0

        detail = {
            "goal": goal / max(1, self.n_eval_episodes),
            "caught": caught / max(1, self.n_eval_episodes),
            "oob": oob / max(1, self.n_eval_episodes),
            "timeout": timeout / max(1, self.n_eval_episodes),
            "mean_len": mean_len,
        }
        return mean_reward, mean_len, detail

    def _on_step(self) -> bool:
        """按 eval_freq 触发评估与保存。"""
        if self.eval_freq <= 0:
            return True
        if (self.num_timesteps % self.eval_freq) != 0:
            return True

        self._sync_vecnormalize_stats()

        mean_reward, mean_len, detail = self._evaluate_once()
        goal_rate = float(detail["goal"])

        self._recent_goal_rates.append(goal_rate)
        if len(self._recent_goal_rates) > self.goal_window:
            self._recent_goal_rates.pop(0)
        avg_goal = float(np.mean(self._recent_goal_rates))

        if self.verbose:
            print(f"Eval num_timesteps={self.num_timesteps}, mean_reward={mean_reward:.2f}, mean_len={mean_len:.2f}")
            print(
                f"[Eval detail] goal={detail['goal']:.3f}, "
                f"caught={detail['caught']:.3f}, "
                f"oob={detail['oob']:.3f}, "
                f"timeout={detail['timeout']:.3f}, "
                f"avg_goal={avg_goal:.3f}"
            )

        # 只保留 best reward 保存
        if mean_reward > self.best_mean_reward:
            self.best_mean_reward = mean_reward
            path = self.run_dir / "best_reward_model.zip"
            self.model.save(str(path))
            train_env = self.model.get_env()
            if isinstance(train_env, VecNormalize):
                train_env.save(str(self.run_dir / "best_reward_vecnormalize.pkl"))
            if self.verbose:
                print(f"[BestReward] New best mean_reward={mean_reward:.2f} -> {path}")

        # 保留课程学习逻辑，但不再按 goal_rate 保存模型
        changed = self._maybe_adjust_goal_r(avg_goal)
        if not changed:
            self._maybe_adjust_difficulty(avg_goal)

        train_env = self.model.get_env()
        if isinstance(train_env, VecNormalize):
            train_env.save(str(self.run_dir / "vecnormalize.pkl"))

        return True


# ------------------------- main -------------------------

def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--algo", type=str, default="ppo", choices=["sac", "td3", "ppo"])
    ap.add_argument("--steps", type=int, default=3_000_000)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--n_envs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)

    ap.add_argument("--eval_freq", type=int, default=20_000)
    ap.add_argument("--n_eval_episodes", type=int, default=30)
    ap.add_argument("--normalize", action="store_true")
    ap.add_argument("--reward_scale", type=float, default=0.01, help="环境奖励静态缩放系数，默认等价于 /100")

    ap.add_argument("--auto_resume", action="store_true")
    ap.add_argument("--resume_path", type=str, default=None, help="直接指定要恢复的模型文件路径，优先级高于 --auto_resume")
    ap.add_argument("--difficulty", type=float, default=0.70, help="初始 difficulty（追踪者强度）")

    ap.add_argument("--goal_r_min", type=float, default=20.0, help="最小目标半径")
    ap.add_argument("--goal_r_step", type=float, default=10.0, help="每次减少的步长")
    ap.add_argument("--goal_r_threshold", type=float, default=0.80, help="触发减小的 avg_goal 阈值")
    ap.add_argument("--diff_threshold", type=float, default=0.85, help="触发增加 difficulty 的 avg_goal 阈值")
    ap.add_argument("--min_goal_r_for_diff_ramp", type=float, default=120.0, help="goal_r 小于该值后才允许 difficulty 提升")

    # 新增：checkpoint 间隔可配置
    ap.add_argument("--ckpt_freq", type=int, default=50_000, help="每隔多少步保存一次 checkpoint")

    args = ap.parse_args()
    set_random_seed(args.seed)

    run_dir = Path("runs_pe_1v2_v2") / f"{args.algo.upper()}_{int(time.time())}"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = run_dir / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print("\n===== NEW training (3D model2 stable v2, save-policy modified) =====")
    print(f"Using {args.device} device")
    print(f"Logging to {run_dir}")

    if args.n_envs > 1:
        env_fns = [
            make_env(i, base_seed=args.seed, difficulty=args.difficulty, reward_scale=args.reward_scale)
            for i in range(args.n_envs)
        ]
        env = SubprocVecEnv(env_fns)
    else:
        env = DummyVecEnv([
            make_env(0, base_seed=args.seed, difficulty=args.difficulty, reward_scale=args.reward_scale)
        ])

    env = VecMonitor(env, filename=str(run_dir / "monitor.csv"))

    vecnorm_path = run_dir / "vecnormalize.pkl"
    if args.normalize:
        env = VecNormalize(env, norm_obs=True, norm_reward=False, clip_obs=10.0)
        print("[VecNormalize] norm_obs=True, norm_reward=False")

    eval_env = DummyVecEnv([
        make_env(0, base_seed=args.seed + 123456, difficulty=args.difficulty, reward_scale=args.reward_scale)
    ])
    eval_env = VecMonitor(eval_env)
    if args.normalize:
        eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, clip_obs=10.0)
        eval_env.training = False

    if args.algo == "sac":
        model_cls = SAC
        model_kwargs = dict(
            learning_rate=3e-4,
            buffer_size=1_000_000,
            learning_starts=10_000,
            batch_size=512,
            tau=0.005,
            gamma=0.99,
            train_freq=1,
            gradient_steps=2,
            ent_coef="auto_0.05",
            target_update_interval=1,
            policy_kwargs=FAIR_POLICY_KWARGS,
            verbose=1,
            device=args.device,
        )
    elif args.algo == "td3":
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
        print(f"[Resume] specified path: {model_path}")
    elif args.auto_resume:
        model_path = pick_latest_ckpt(str(ckpt_dir))
        if model_path:
            print(f"[Resume] found ckpt: {model_path}")

    if model_path:
        loaded = False
        for algo_cls in [PPO, SAC, TD3]:
            try:
                model = algo_cls.load(model_path, device=args.device)
                print(f"[Resume] Model loaded as {algo_cls.__name__}.")
                loaded = True
                break
            except Exception as e:
                print(f"[Resume] Failed to load as {algo_cls.__name__}: {e}")
                continue
        if not loaded:
            raise RuntimeError(f"Could not load model from {model_path} with any known algorithm.")

        model.set_env(env)

        if args.normalize:
            vecnorm_path_model = Path(model_path).parent / "vecnormalize.pkl"
            if not vecnorm_path_model.exists():
                alt_path = Path(model_path).parent / f"{Path(model_path).stem}_vecnormalize.pkl"
                if alt_path.exists():
                    vecnorm_path_model = alt_path

            if vecnorm_path_model.exists():
                saved_stats = VecNormalize.load(str(vecnorm_path_model))
                env.obs_rms = saved_stats.obs_rms
                if hasattr(env, "ret_rms") and hasattr(saved_stats, "ret_rms"):
                    env.ret_rms = saved_stats.ret_rms
                print(f"[Resume] Loaded VecNormalize stats from {vecnorm_path_model}")
            else:
                print("[Resume] VecNormalize stats not found, continuing without loading them.")
    else:
        model = model_cls("MlpPolicy", env, **model_kwargs)

    ckpt_save_freq = max(1, args.ckpt_freq // max(1, args.n_envs))
    print(f"[Checkpoint] requested every {args.ckpt_freq} env-steps, actual callback save_freq={ckpt_save_freq} (n_envs={args.n_envs})")

    ckpt_cb = CheckpointCallback(
        save_freq=ckpt_save_freq,
        save_path=str(ckpt_dir),
        name_prefix="model",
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
    )

    model.learn(total_timesteps=args.steps, callback=[ckpt_cb, eval_cb])

    # 训练结束：保存最后版本
    model.save(str(run_dir / "last_model.zip"))
    if isinstance(env, VecNormalize):
        env.save(str(run_dir / "last_vecnormalize.pkl"))
    print(f"[Done] saved to {run_dir}")


if __name__ == "__main__":
    main()
