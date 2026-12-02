#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_ppo_alpha_switch_minimal.py

PPO Alpha-Switch for Aero H2500.

核心思想：
1. 不再训练“model1 / model2 大切换”的旧 switch。
2. 训练 M1-anchor 微扰策略：
   action 0: 纯 M1
   action 1: M1 + 0.05*M2，两通道混合
   action 2: M1 + 0.10*M2，两通道混合
   action 3: M1 + 0.20*M2，两通道混合
   action 4: M1 + 0.05*M2，只混 z 通道
   action 5: M1 + 0.10*M2，只混 z 通道
   action 6: 纯 M2
3. 直接复用你已经验证过的 test_minimal_whitebox01.py 里的 WhiteBoxPolicyRunner，
   避免再次写错 model2 PN 残差到 model1 动作空间的映射。
4. 训练用随机环境，不用 fixed test cases，避免测试集泄漏。
"""

from __future__ import annotations

import os

# 单线程确定性设置，必须尽量放在 torch / numpy / SB3 前面
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["PYTHONUNBUFFERED"] = "1"

import argparse
import math
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Tuple

import numpy as np
import torch

try:
    import gymnasium as gym
    from gymnasium import spaces
except Exception:
    import gym  # type: ignore
    from gym import spaces  # type: ignore

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from test_minimal_whitebox01 import WhiteBoxPolicyRunner


torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except Exception:
    pass


def _wrap_pi(x: float) -> float:
    return (x + math.pi) % (2.0 * math.pi) - math.pi


def _los_angles(vec: np.ndarray) -> tuple[float, float]:
    x, y, z = float(vec[0]), float(vec[1]), float(vec[2])
    r_xy = math.hypot(x, y)
    theta = math.atan2(z, max(1e-9, r_xy))
    psi = math.atan2(y, x)
    return theta, psi


def _dir_from_angles(theta: float, psi: float) -> np.ndarray:
    cth = math.cos(theta)
    return np.array([cth * math.cos(psi), cth * math.sin(psi), math.sin(theta)], dtype=np.float32)


def _safe_env_reset(env, seed=None):
    try:
        out = env.reset(seed=seed)
    except TypeError:
        out = env.reset()
    if isinstance(out, tuple) and len(out) == 2:
        return out
    return out, {}


def _safe_env_step(env, action: np.ndarray):
    out = env.step(action)
    if isinstance(out, tuple) and len(out) == 5:
        obs, rew, terminated, truncated, info = out
        return obs, float(rew), bool(terminated or truncated), info
    obs, rew, done, info = out
    return obs, float(rew), bool(done), info


def make_wb_args(args) -> SimpleNamespace:
    """
    WhiteBoxPolicyRunner 需要一组参数。这里保留它可能访问到的字段。
    注意：训练时我们只用它的 base_env 和 get_actions，不用它原来的 choose 策略。
    """
    return SimpleNamespace(
        cases_csv=getattr(args, "cases_csv", "final_test_cases_current3d_fixed.csv"),
        goal_r=float(args.goal_r),
        m1_path=args.m1_path,
        m1_vec=args.m1_vec,
        m2_path=args.m2_path,
        m2_vec=args.m2_vec,
        subpolicy_device=getattr(args, "subpolicy_device", "cpu"),
        force_expert="none",

        blend_rate=1.0,
        starter_window_steps=220,
        enter_confirm_steps=2,
        enter_goal_err_deg=24.0,
        exit_goal_err_deg=28.0,
        enter_dmin_min=1800.0,
        exit_dmin_th=1500.0,
        enter_speed_ratio=0.88,
        exit_speed_ratio=0.82,
        enter_rho_ratio=0.50,
        exit_rho_ratio=0.45,
        enter_amax_ratio=0.50,
        exit_amax_ratio=0.42,
        enter_danger_max=0.26,
        exit_danger_th=0.30,
        action_gap_enter=0.30,
        action_gap_exit=0.42,
        enter_relh_abs_max=1.40,
        forward_ratio_enter=0.84,
        ddanger_exit=0.03,
        ddmin_exit=-120.0,
        min_m2_hold_steps=8,
        angle_force_m1_deg=55.0,
        danger_dmin=1500.0,
        danger_los_rate=0.08,
        danger_heading_deg=35.0,
        inner_steps_m1=1,
        inner_steps_m2=1,
    )


class PPOAlphaSwitchEnv(gym.Env):
    """
    PPO 的高层环境。
    一个 PPO step 内部执行 skip_frames 个底层仿真步。
    """
    metadata = {"render_modes": []}

    def __init__(self, args, rank: int = 0):
        super().__init__()
        self.args = args
        self.rank = int(rank)

        self.wb = WhiteBoxPolicyRunner(make_wb_args(args))
        self.low_env = self.wb.base_env

        if hasattr(self.low_env, "set_goal_r"):
            self.low_env.set_goal_r(float(args.goal_r))
        if hasattr(self.low_env, "set_difficulty"):
            self.low_env.set_difficulty(float(args.difficulty))

        self.params = self.low_env.params

        # reset 一次拿原始 obs 维度
        raw_obs, _ = _safe_env_reset(self.low_env, seed=int(args.seed) + self.rank)
        self.raw_obs_dim = int(np.asarray(raw_obs, dtype=np.float32).reshape(-1).shape[0])

        # 额外特征：
        # d_goal, dmin, goal_err, los_rate, forward, danger, rho, amax, rel_h,
        # action_gap, progress trend, dmin trend, danger trend, previous action
        self.extra_dim = 15
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.raw_obs_dim + self.extra_dim,),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(7)

        self.last_meta_action = 0
        self.episode_low_steps = 0
        self.prev_d_goal = None
        self.prev_dmin = None
        self.prev_danger = None

    def _core(self):
        return self.low_env.unwrapped.core

    def _metrics(self) -> Dict[str, float]:
        core = self._core()
        goal = np.array(self.params.goal_pos, dtype=np.float32)

        d_goal_vec = goal - core.e_pos
        d_goal = float(np.linalg.norm(d_goal_vec))

        d1 = float(np.linalg.norm(core.e_pos - core.p_pos[0]))
        d2 = float(np.linalg.norm(core.e_pos - core.p_pos[1]))
        dmin = min(d1, d2)

        th_goal, ps_goal = _los_angles(d_goal_vec)
        goal_err = max(
            abs(_wrap_pi(th_goal - float(core.theta_e))),
            abs(_wrap_pi(ps_goal - float(core.psi_e))),
        )

        los_rate_1 = float(np.linalg.norm(getattr(core, "los_rate_1", np.zeros(3))))
        los_rate_2 = float(np.linalg.norm(getattr(core, "los_rate_2", np.zeros(3))))
        los_rate_max = max(los_rate_1, los_rate_2)

        v_e = float(getattr(core, "v_e", getattr(self.params, "v_e0", 150.0)))
        dist = max(d_goal, 1e-6)
        ev_dir = _dir_from_angles(float(core.theta_e), float(core.psi_e))
        forward_ratio = float(np.dot(v_e * ev_dir, d_goal_vec / dist) / max(v_e, 1e-6))

        rho_e = float(core._rho(float(core.e_pos[2])))
        amax_ey, amax_ez = core._aero_a_max_e(rho_e, v_e)
        rho0 = float(getattr(self.params, "rho0", rho_e))
        aey0 = float(getattr(self.params, "a_struct_ey", amax_ey))
        aez0 = float(getattr(self.params, "a_struct_ez", amax_ez))
        rho_ratio = rho_e / max(1e-6, rho0)
        amax_ratio = min(amax_ey / max(1e-6, aey0), amax_ez / max(1e-6, aez0))

        danger_dist = float(np.clip((1500.0 - dmin) / 1500.0, 0.0, 1.0))
        danger_los = float(np.clip(los_rate_max / 0.08, 0.0, 2.0) / 2.0)
        danger_goal = float(np.clip(goal_err / math.radians(35.0), 0.0, 2.0) / 2.0)
        danger = float(np.clip(0.55 * danger_dist + 0.25 * danger_los + 0.20 * danger_goal, 0.0, 1.0))

        cruise_h = float(getattr(self.params, "cruise_h", 2500.0))
        scale = float(getattr(self.params, "scale", 1000.0))
        rel_h = float((float(core.e_pos[2]) - cruise_h) / max(1e-6, scale))

        return {
            "d_goal": d_goal,
            "dmin": dmin,
            "goal_err": goal_err,
            "goal_err_deg": math.degrees(goal_err),
            "los_rate_max": los_rate_max,
            "forward_ratio": forward_ratio,
            "danger": danger,
            "rho_ratio": rho_ratio,
            "amax_ratio": amax_ratio,
            "rel_h": rel_h,
        }

    def _augment_obs(self, raw_obs: np.ndarray) -> np.ndarray:
        raw = np.asarray(raw_obs, dtype=np.float32).reshape(-1)
        m = self._metrics()

        dd_goal = 0.0 if self.prev_d_goal is None else (self.prev_d_goal - m["d_goal"]) / 1000.0
        ddmin = 0.0 if self.prev_dmin is None else (m["dmin"] - self.prev_dmin) / 1000.0
        ddanger = 0.0 if self.prev_danger is None else (self.prev_danger - m["danger"])

        try:
            a1, a2, gap = self.wb.get_actions(raw.copy(), self._core())
            gap = float(gap)
        except Exception:
            gap = 0.0

        extra = np.array(
            [
                m["d_goal"] / 10000.0,
                m["dmin"] / 5000.0,
                m["goal_err"] / math.pi,
                m["goal_err_deg"] / 180.0,
                m["los_rate_max"] / 0.1,
                m["forward_ratio"],
                m["danger"],
                m["rho_ratio"],
                m["amax_ratio"],
                m["rel_h"],
                gap / 2.0,
                dd_goal,
                ddmin,
                ddanger,
                float(self.last_meta_action) / 6.0,
            ],
            dtype=np.float32,
        )
        return np.concatenate([raw, extra], axis=0).astype(np.float32)

    @staticmethod
    def _mix_action(meta_action: int, a1: np.ndarray, a2: np.ndarray) -> tuple[np.ndarray, float, str]:
        a1 = np.asarray(a1, dtype=np.float32).reshape(2)
        a2 = np.asarray(a2, dtype=np.float32).reshape(2)

        if meta_action == 0:
            return a1, 0.0, "m1"
        if meta_action == 1:
            alpha = 0.05
            return ((1.0 - alpha) * a1 + alpha * a2).astype(np.float32), alpha, "both005"
        if meta_action == 2:
            alpha = 0.10
            return ((1.0 - alpha) * a1 + alpha * a2).astype(np.float32), alpha, "both010"
        if meta_action == 3:
            alpha = 0.20
            return ((1.0 - alpha) * a1 + alpha * a2).astype(np.float32), alpha, "both020"
        if meta_action == 4:
            alpha = 0.05
            out = a1.copy()
            out[1] = (1.0 - alpha) * a1[1] + alpha * a2[1]
            return out.astype(np.float32), alpha, "z005"
        if meta_action == 5:
            alpha = 0.10
            out = a1.copy()
            out[1] = (1.0 - alpha) * a1[1] + alpha * a2[1]
            return out.astype(np.float32), alpha, "z010"
        if meta_action == 6:
            return a2, 1.0, "m2"

        return a1, 0.0, "m1"

    def reset(self, *, seed=None, options=None):
        if seed is None:
            seed = int(self.args.seed) + self.rank + int(time.time() * 1000) % 100000
        raw_obs, info = _safe_env_reset(self.low_env, seed=int(seed))

        if hasattr(self.low_env, "set_goal_r"):
            self.low_env.set_goal_r(float(self.args.goal_r))
        if hasattr(self.low_env, "set_difficulty"):
            self.low_env.set_difficulty(float(self.args.difficulty))

        self.last_meta_action = 0
        self.episode_low_steps = 0

        m = self._metrics()
        self.prev_d_goal = m["d_goal"]
        self.prev_dmin = m["dmin"]
        self.prev_danger = m["danger"]

        return self._augment_obs(raw_obs), info

    def step(self, action):
        meta_action = int(action)
        total_reward = 0.0
        done = False
        info: Dict[str, Any] = {}
        raw_obs = self._core().obs.copy()

        switch_pen = float(self.args.switch_penalty) if meta_action != self.last_meta_action else 0.0

        for _ in range(int(self.args.skip_frames)):
            core = self._core()
            raw_obs = core.obs.copy()

            a1, a2, gap = self.wb.get_actions(raw_obs.copy(), core)
            low_action, alpha, src = self._mix_action(meta_action, a1, a2)

            before = self._metrics()
            raw_obs, _, done, info = _safe_env_step(self.low_env, low_action)
            after = self._metrics()

            progress = (before["d_goal"] - after["d_goal"]) / 100.0
            dmin_gain = (after["dmin"] - before["dmin"]) / 200.0
            danger_relief = before["danger"] - after["danger"]

            # M1-anchor reward
            alpha_pen = float(self.args.alpha_penalty) * alpha
            if meta_action == 6:
                alpha_pen += float(self.args.m2_extra_penalty)

            step_reward = (
                0.08 * np.clip(progress, -5.0, 5.0)
                + 0.025 * np.clip(dmin_gain, -5.0, 5.0)
                + 0.12 * np.clip(danger_relief, -2.0, 2.0)
                - alpha_pen
                - 0.001
            )

            if after["danger"] > 0.65 and meta_action != 0:
                step_reward -= float(self.args.danger_alpha_penalty)

            total_reward += float(step_reward)

            self.episode_low_steps += 1
            self.prev_d_goal = after["d_goal"]
            self.prev_dmin = after["dmin"]
            self.prev_danger = after["danger"]

            if done:
                if info.get("done_goal", False):
                    total_reward += float(self.args.r_goal)
                elif info.get("done_caught", False):
                    total_reward -= float(self.args.r_caught)
                elif info.get("done_crash", False):
                    total_reward -= float(self.args.r_crash)
                elif info.get("done_oob", False):
                    total_reward -= float(self.args.r_oob)
                elif info.get("done_timeout", False):
                    total_reward -= float(self.args.r_timeout)
                break

        total_reward -= switch_pen
        self.last_meta_action = meta_action

        obs = self._augment_obs(raw_obs)
        terminated = bool(done)
        truncated = False
        return obs, float(total_reward), terminated, truncated, info


def make_env_fn(args, rank: int):
    def _init():
        return PPOAlphaSwitchEnv(args, rank=rank)
    return _init


def main():
    parser = argparse.ArgumentParser(description="Train PPO Alpha-Switch for Aero H2500.")

    parser.add_argument("--m1-path", required=True)
    parser.add_argument("--m1-vec", required=True)
    parser.add_argument("--m2-path", required=True)
    parser.add_argument("--m2-vec", required=True)

    parser.add_argument("--goal-r", type=float, default=20.0)
    parser.add_argument("--difficulty", type=float, default=1.0)
    parser.add_argument("--steps", type=int, default=10_000_000)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--subpolicy-device", default="cpu")
    parser.add_argument("--run-dir", default="runs_ppo_alpha_switch_h2500")

    parser.add_argument("--skip-frames", type=int, default=5)
    parser.add_argument("--switch-penalty", type=float, default=0.01)
    parser.add_argument("--alpha-penalty", type=float, default=0.015)
    parser.add_argument("--m2-extra-penalty", type=float, default=0.035)
    parser.add_argument("--danger-alpha-penalty", type=float, default=0.02)

    parser.add_argument("--r-goal", type=float, default=120.0)
    parser.add_argument("--r-caught", type=float, default=120.0)
    parser.add_argument("--r-crash", type=float, default=100.0)
    parser.add_argument("--r-oob", type=float, default=100.0)
    parser.add_argument("--r-timeout", type=float, default=30.0)

    parser.add_argument("--learning-rate", type=float, default=2.5e-4)
    parser.add_argument("--n-steps", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--n-epochs", type=int, default=8)
    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-range", type=float, default=0.15)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--ckpt-freq", type=int, default=500_000)

    parser.add_argument("--resume-model", default="")
    parser.add_argument("--resume-vec", default="")
    args = parser.parse_args()

    run_root = Path(args.run_dir)
    run_root.mkdir(parents=True, exist_ok=True)
    run_dir = run_root / f"PPO_{int(time.time())}"
    run_dir.mkdir(parents=True, exist_ok=True)

    ckpt_dir = run_dir / "ckpt"
    tb_dir = run_dir / "tb"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tb_dir.mkdir(parents=True, exist_ok=True)

    print("[Init] PPO Alpha-Switch training", flush=True)
    print(f"-> run_dir: {run_dir}", flush=True)
    print(f"-> steps: {args.steps}", flush=True)
    print(f"-> n_envs: {args.n_envs}", flush=True)
    print(f"-> goal_r: {args.goal_r}", flush=True)
    print(f"-> difficulty: {args.difficulty}", flush=True)
    print("-> action space: 0=M1, 1=both0.05, 2=both0.10, 3=both0.20, 4=z0.05, 5=z0.10, 6=M2", flush=True)

    if args.n_envs > 1:
        env = SubprocVecEnv([make_env_fn(args, i) for i in range(args.n_envs)], start_method="fork")
    else:
        env = DummyVecEnv([make_env_fn(args, 0)])

    if args.resume_vec:
        env = VecNormalize.load(args.resume_vec, env)
        env.training = True
        env.norm_reward = True
    else:
        env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=args.gamma)

    if args.resume_model:
        model = PPO.load(args.resume_model, env=env, device=args.device)
    else:
        model = PPO(
            "MlpPolicy",
            env,
            learning_rate=args.learning_rate,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            clip_range=args.clip_range,
            ent_coef=args.ent_coef,
            vf_coef=args.vf_coef,
            max_grad_norm=0.5,
            verbose=1,
            tensorboard_log=str(tb_dir),
            seed=args.seed,
            device=args.device,
            policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
        )

    ckpt_cb = CheckpointCallback(
        save_freq=max(1, int(args.ckpt_freq) // max(1, int(args.n_envs))),
        save_path=str(ckpt_dir),
        name_prefix="ppo_alpha_switch",
        save_vecnormalize=True,
    )

    model.learn(total_timesteps=int(args.steps), callback=ckpt_cb, progress_bar=False)

    model.save(run_dir / "final_ppo_alpha_switch_model.zip")
    env.save(run_dir / "final_ppo_alpha_switch_vecnormalize.pkl")
    print(f"[Done] saved to: {run_dir}", flush=True)


if __name__ == "__main__":
    main()
