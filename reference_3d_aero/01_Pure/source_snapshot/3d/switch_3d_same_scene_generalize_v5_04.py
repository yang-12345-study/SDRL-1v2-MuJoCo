#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
3D Switch Meta-Controller v5
same-scene fair training + trend-aware high-yaw gating + goal-selected best checkpoint

核心改动：
1. 训练场景保持与底层专家完全一致，不扩分布。
2. 高层不使用 raw Q / uncertainty，只使用几何量、action gap 和趋势量：
   - Δdanger_score / Δdmin / Δd_goal / Δgoal_err
3. reset 时不再固定默认 model2，而是按初始局面选择更合理的初始专家。
4. 强化“第二次回切”的价值：
   - 危险解除后回到 model2 有奖励
   - 已经安全却继续留在 model1 有轻罚
5. best checkpoint 按 eval goal rate 保存，而不是只按 reward。
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
try:
    import gymnasium as gym
    from gymnasium import spaces
except Exception:
    import gym  # type: ignore
    from gym import spaces  # type: ignore

import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.vec_env import (
    DummyVecEnv,
    SubprocVecEnv,
    VecFrameStack,
    VecMonitor,
    VecNormalize,
    unwrap_vec_normalize,
)
from stable_baselines3.common.utils import set_random_seed

from model1_pursuit_evasion_gym_3d_pure_rl_v2_updated import (
    PursuitEvasionEnv as BaseEnv,
    PursuitEvasion3DNoPNParams as Model01Params,
)
from model2_pursuit_evasion_gym_3d_fixed_updated import (
    PursuitEvasion3DNoPNParams as Model02Params,
)

torch.set_num_threads(1)


def load_expert_policy(path: str, device: str):
    try:
        return PPO.load(path, device=device)
    except Exception:
        try:
            return SAC.load(path, device=device)
        except Exception as sac_exc:
            raise RuntimeError(
                f"Failed to load expert policy as PPO or SAC: {path}"
            ) from sac_exc


def _wrap_pi(x: float) -> float:
    return (x + math.pi) % (2.0 * math.pi) - math.pi


def _clip(x: float, lo: float, hi: float) -> float:
    return float(min(max(x, lo), hi))


def _safe_norm(vec: np.ndarray, eps: float = 1e-6) -> float:
    return float(max(np.linalg.norm(vec), eps))


def _dir_from_angles(theta: float, psi: float) -> np.ndarray:
    cth = math.cos(theta)
    return np.array([
        cth * math.cos(psi),
        math.sin(theta),
        -cth * math.sin(psi),
    ], dtype=np.float32)


def _los_angles(vec: np.ndarray) -> Tuple[float, float]:
    x, y, z = float(vec[0]), float(vec[1]), float(vec[2])
    r_h = math.hypot(x, z)
    theta = math.atan2(y, max(1e-9, r_h))
    psi = math.atan2(-z, x)
    return theta, psi


class SwitchControllerEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        base_env: gym.Env,
        model1_path: str,
        vecnorm1_path: Optional[str],
        model2_path: str,
        vecnorm2_path: Optional[str],
        *,
        subpolicy_device: str = "cpu",
        deterministic_subpolicy: bool = True,
        skip_frames_safe: int = 5,
        skip_frames_danger: int = 2,
        hold_steps_safe: int = 1,
        hold_steps_danger: int = 0,
        danger_dmin: float = 1500.0,
        danger_los_rate: float = 0.08,
        danger_heading_deg: float = 35.0,
        safe_back: float = 0.28,
        hard_danger: float = 0.58,
        hard_safe: float = 0.12,
        switch_penalty: float = 0.003,
        model1_danger_bonus: float = 0.38,
        model2_safe_bonus: float = 0.10,
        wrong_expert_penalty: float = 0.26,
        danger_relief_bonus: float = 1.90,
        return_to_m2_bonus: float = 0.45,
        lingering_m1_penalty: float = 0.04,
        action_gap_gate: float = 0.22,
        ambiguity_penalty: float = 0.02,
        angle_force_m1_deg: float = 55.0,
        safe_confirm_steps: int = 2,
        min_m1_rescue_steps: int = 2,
    ):
        super().__init__()
        self.base_env = base_env
        self.subpolicy_device = str(subpolicy_device)
        self.deterministic_subpolicy = bool(deterministic_subpolicy)

        self.skip_frames_safe = int(max(1, skip_frames_safe))
        self.skip_frames_danger = int(max(1, skip_frames_danger))
        self.hold_steps_safe = int(max(0, hold_steps_safe))
        self.hold_steps_danger = int(max(0, hold_steps_danger))

        self.danger_dmin = float(danger_dmin)
        self.danger_los_rate = float(danger_los_rate)
        self.danger_heading_rad = math.radians(float(danger_heading_deg))
        self.safe_heading_rad = math.radians(max(10.0, float(danger_heading_deg) * 0.60))
        self.safe_back = float(safe_back)
        self.hard_danger = float(hard_danger)
        self.hard_safe = float(hard_safe)

        self.switch_penalty = float(switch_penalty)
        self.model1_danger_bonus = float(model1_danger_bonus)
        self.model2_safe_bonus = float(model2_safe_bonus)
        self.wrong_expert_penalty = float(wrong_expert_penalty)
        self.danger_relief_bonus = float(danger_relief_bonus)
        self.return_to_m2_bonus = float(return_to_m2_bonus)
        self.lingering_m1_penalty = float(lingering_m1_penalty)
        self.action_gap_gate = float(action_gap_gate)
        self.ambiguity_penalty = float(ambiguity_penalty)
        self.angle_force_m1_rad = math.radians(float(angle_force_m1_deg))
        self.safe_confirm_steps = int(max(1, safe_confirm_steps))
        self.min_m1_rescue_steps = int(max(0, min_m1_rescue_steps))

        self.action_space = spaces.Discrete(2)
        # 原 v4 的 21 维 + 4 个趋势量
        self.meta_obs_dim = 25
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.meta_obs_dim,), dtype=np.float32
        )

        self.m1_params = Model01Params()
        self.m2_params = Model02Params()

        self.vn1 = None
        self.vn2 = None
        if vecnorm1_path:
            dummy_env1 = DummyVecEnv([lambda: BaseEnv()])
            self.vn1 = VecNormalize.load(vecnorm1_path, dummy_env1)
            self.vn1.training = False
            self.vn1.norm_reward = False
        if vecnorm2_path:
            dummy_env2 = DummyVecEnv([lambda: BaseEnv()])
            self.vn2 = VecNormalize.load(vecnorm2_path, dummy_env2)
            self.vn2.training = False
            self.vn2.norm_reward = False

        self.model1 = load_expert_policy(model1_path, device=self.subpolicy_device)
        self.model2 = load_expert_policy(model2_path, device=self.subpolicy_device)

        self.current_expert = 1
        self.last_requested_expert = 1
        self.hold_counter = 0
        self.current_cooldown = 0
        self.current_meta_obs: Optional[np.ndarray] = None

        self.prev_snapshot: Optional[Dict[str, float]] = None
        self.safe_confirm_counter = 0
        self.m1_rescue_counter = 0

        self.ep_usage_m1 = 0
        self.ep_usage_m2 = 0
        self.ep_switches = 0
        self.ep_steps = 0
        self.ep_forced_holds = 0

    def _core(self):
        return self.base_env.unwrapped.core

    def _common_obs(self) -> np.ndarray:
        return self._core().obs.copy()

    @staticmethod
    def _normalize_obs(obs: np.ndarray, vecnorm: Optional[VecNormalize]) -> np.ndarray:
        if vecnorm is None:
            return obs
        return vecnorm.normalize_obs(np.asarray([obs], dtype=np.float32))[0]

    def _predict_model1_final_action(self) -> np.ndarray:
        obs = self._common_obs()
        obs_in = self._normalize_obs(obs, self.vn1)
        action, _ = self.model1.predict(obs_in, deterministic=self.deterministic_subpolicy)
        act = np.asarray(action, dtype=np.float32).reshape(-1)
        uy = float(np.clip(act[0], -1.0, 1.0)) if act.size > 0 else 0.0
        uz = float(np.clip(act[1], -1.0, 1.0)) if act.size > 1 else 0.0
        return np.array([uy, uz], dtype=np.float32)

    def _predict_model2_final_action(self) -> np.ndarray:
        obs = self._common_obs()
        obs_in = self._normalize_obs(obs, self.vn2)
        action, _ = self.model2.predict(obs_in, deterministic=self.deterministic_subpolicy)
        act = np.asarray(action, dtype=np.float32).reshape(-1)
        uy_res = float(np.clip(act[0], -1.0, 1.0)) if act.size > 0 else 0.0
        uz_res = float(np.clip(act[1], -1.0, 1.0)) if act.size > 1 else 0.0

        core = self._core()
        p = self.m2_params
        goal = np.array(p.goal_pos, dtype=np.float32)

        ve_vec = p.v_e * _dir_from_angles(float(core.theta_e), float(core.psi_e))
        dx = float(goal[0] - core.e_pos[0])
        dy = float(goal[1] - core.e_pos[1])
        dz = float(goal[2] - core.e_pos[2])
        dvx, dvy, dvz = -float(ve_vec[0]), -float(ve_vec[1]), -float(ve_vec[2])

        r_sq = max(dx ** 2 + dy ** 2 + dz ** 2, 1.0)
        r_xz_sq = max(dx ** 2 + dz ** 2, 1.0)
        r_xz = math.sqrt(r_xz_sq)

        ps_los_rate_g = (dz * dvx - dx * dvz) / r_xz_sq
        r_xz_dot_g = (dx * dvx + dz * dvz) / max(r_xz, 1e-6)
        th_los_rate_g = (r_xz * dvy - dy * r_xz_dot_g) / r_sq

        n_evader = 3.0
        th_rate_cmd_pn = n_evader * th_los_rate_g
        ps_rate_cmd_pn = n_evader * ps_los_rate_g

        cth = max(1e-6, math.cos(float(core.theta_e)))
        ay_pn = th_rate_cmd_pn * p.v_e
        az_pn = -ps_rate_cmd_pn * p.v_e * cth
        ay_pn = float(np.clip(ay_pn, -p.a_max_ey, p.a_max_ey))
        az_pn = float(np.clip(az_pn, -p.a_max_ez, p.a_max_ez))

        ay_cmd = ay_pn + uy_res * p.a_max_ey * p.res_scale
        az_cmd = az_pn + uz_res * p.a_max_ez * p.res_scale
        ay_cmd = float(np.clip(ay_cmd, -p.a_max_ey, p.a_max_ey))
        az_cmd = float(np.clip(az_cmd, -p.a_max_ez, p.a_max_ez))

        uy_final = float(np.clip(ay_cmd / max(1e-6, p.a_max_ey), -1.0, 1.0))
        uz_final = float(np.clip(az_cmd / max(1e-6, p.a_max_ez), -1.0, 1.0))
        return np.array([uy_final, uz_final], dtype=np.float32)

    def _expert_preview(self) -> Dict[str, float | np.ndarray]:
        a1 = self._predict_model1_final_action()
        a2 = self._predict_model2_final_action()
        return {
            "a1": a1,
            "a2": a2,
            "action_gap": float(np.linalg.norm(a1 - a2)),
        }

    def _danger_score(self) -> Tuple[float, Dict[str, float]]:
        core = self._core()
        goal = np.array(self.m1_params.goal_pos, dtype=np.float32)

        d1 = float(np.linalg.norm(core.e_pos - core.p_pos[0]))
        d2 = float(np.linalg.norm(core.e_pos - core.p_pos[1]))
        dmin = min(d1, d2)
        idx_min = 0 if d1 <= d2 else 1

        d_goal_vec = goal - core.e_pos
        dmin_vec = core.p_pos[idx_min] - core.e_pos

        th_goal, ps_goal = _los_angles(d_goal_vec)
        th_min, ps_min = _los_angles(dmin_vec)
        th_err_goal = abs(_wrap_pi(th_goal - float(core.theta_e)))
        ps_err_goal = abs(_wrap_pi(ps_goal - float(core.psi_e)))
        th_err_min = abs(_wrap_pi(th_min - float(core.theta_e)))
        ps_err_min = abs(_wrap_pi(ps_min - float(core.psi_e)))

        los_rate_1_mag = float(np.linalg.norm(core.los_rate_1))
        los_rate_2_mag = float(np.linalg.norm(core.los_rate_2))
        los_rate_max = max(los_rate_1_mag, los_rate_2_mag)

        danger_dist = float(np.clip((self.danger_dmin - dmin) / max(1e-6, self.danger_dmin), 0.0, 1.0))
        danger_los = float(np.clip(los_rate_max / max(1e-6, self.danger_los_rate), 0.0, 2.0) / 2.0)
        danger_heading = float(np.clip(max(th_err_goal, ps_err_goal) / max(1e-6, self.danger_heading_rad), 0.0, 2.0) / 2.0)
        danger_threat = float(np.clip(max(th_err_min, ps_err_min) / math.pi, 0.0, 1.0))

        score = 0.48 * danger_dist + 0.27 * danger_los + 0.15 * danger_heading + 0.10 * danger_threat
        score = float(np.clip(score, 0.0, 1.0))
        detail = {
            "d1": d1,
            "d2": d2,
            "dmin": dmin,
            "los_rate_1_mag": los_rate_1_mag,
            "los_rate_2_mag": los_rate_2_mag,
            "los_rate_max": los_rate_max,
            "th_err_goal": th_err_goal,
            "ps_err_goal": ps_err_goal,
            "th_err_min": th_err_min,
            "ps_err_min": ps_err_min,
            "goal_err_max": max(th_err_goal, ps_err_goal),
        }
        return score, detail

    def _collect_snapshot(self) -> Dict[str, float]:
        core = self._core()
        goal = np.array(self.m1_params.goal_pos, dtype=np.float32)
        d_goal = float(np.linalg.norm(goal - core.e_pos))
        danger_score, detail = self._danger_score()
        return {
            "danger": float(danger_score),
            "dmin": float(detail["dmin"]),
            "dgoal": float(d_goal),
            "goal_err": float(detail["goal_err_max"]),
        }

    def _preferred_expert(self, danger_score: float, detail: Dict[str, float], action_gap: float) -> int:
        if detail["goal_err_max"] >= self.angle_force_m1_rad and danger_score >= 0.35:
            return 0
        if danger_score >= self.hard_danger:
            return 0
        if danger_score <= self.hard_safe and detail["goal_err_max"] <= self.safe_heading_rad:
            return 1
        if danger_score >= 0.45:
            return 0
        if danger_score <= self.safe_back and detail["goal_err_max"] <= self.safe_heading_rad and action_gap <= self.action_gap_gate * 1.15:
            return 1
        if (
            detail["dmin"] < 0.90 * self.danger_dmin
            and detail["los_rate_max"] > 0.55 * self.danger_los_rate
            and action_gap > self.action_gap_gate
        ):
            return 0
        return 1 if (danger_score < 0.45 and detail["goal_err_max"] <= self.angle_force_m1_rad * 0.85) else 0

    def _build_meta_obs(self) -> np.ndarray:
        core = self._core()
        p = self.m1_params
        goal = np.array(p.goal_pos, dtype=np.float32)

        d_goal_vec = goal - core.e_pos
        d1_vec = core.p_pos[0] - core.e_pos
        d2_vec = core.p_pos[1] - core.e_pos
        d_goal = _safe_norm(d_goal_vec)
        d1 = _safe_norm(d1_vec)
        d2 = _safe_norm(d2_vec)
        dmin = min(d1, d2)
        idx_min = 0 if d1 <= d2 else 1
        dmin_vec = d1_vec if idx_min == 0 else d2_vec

        v_e_vec = float(p.v_e) * _dir_from_angles(float(core.theta_e), float(core.psi_e))
        diff = float(self.base_env.unwrapped.difficulty)
        v_p = float(p.v_p_base * diff)
        v_p_min_vec = v_p * _dir_from_angles(float(core.theta_p[idx_min]), float(core.psi_p[idx_min]))

        rel_vel_goal = -v_e_vec
        rel_vel_min = v_p_min_vec - v_e_vec
        cr_goal = float(np.dot(d_goal_vec, rel_vel_goal) / max(d_goal, 1e-6))
        cr_min = float(np.dot(dmin_vec, rel_vel_min) / max(dmin, 1e-6))

        th_goal, ps_goal = _los_angles(d_goal_vec)
        th_min, ps_min = _los_angles(dmin_vec)
        th_err_goal = _wrap_pi(th_goal - float(core.theta_e))
        ps_err_goal = _wrap_pi(ps_goal - float(core.psi_e))
        th_err_min = _wrap_pi(th_min - float(core.theta_e))
        ps_err_min = _wrap_pi(ps_min - float(core.psi_e))

        danger_score, detail = self._danger_score()
        preview = self._expert_preview()
        action_gap = float(preview["action_gap"])

        a_norm = math.sqrt(
            (float(core.a_ey) / max(1e-6, p.a_max_ey)) ** 2
            + (float(core.a_ez) / max(1e-6, p.a_max_ez)) ** 2
        )

        snap = {
            "danger": float(danger_score),
            "dmin": float(dmin),
            "dgoal": float(d_goal),
            "goal_err": float(detail["goal_err_max"]),
        }
        if self.prev_snapshot is None:
            ddanger = 0.0
            ddmin = 0.0
            ddgoal = 0.0
            dgoalerr = 0.0
        else:
            ddanger = float(np.clip(snap["danger"] - self.prev_snapshot["danger"], -1.0, 1.0))
            ddmin = float(np.clip((snap["dmin"] - self.prev_snapshot["dmin"]) / 1000.0, -1.0, 1.0))
            ddgoal = float(np.clip((snap["dgoal"] - self.prev_snapshot["dgoal"]) / 1000.0, -1.0, 1.0))
            dgoalerr = float(np.clip((snap["goal_err"] - self.prev_snapshot["goal_err"]) / math.pi, -1.0, 1.0))

        obs = np.array([
            d_goal / p.scale,
            d1 / p.scale,
            d2 / p.scale,
            dmin / p.scale,
            cr_goal / 400.0,
            cr_min / 400.0,
            th_err_goal / math.pi,
            ps_err_goal / math.pi,
            th_err_min / math.pi,
            ps_err_min / math.pi,
            float(core.theta_e / math.pi),
            float(core.psi_e / math.pi),
            float(np.clip(a_norm, 0.0, 2.0)),
            float(np.clip(detail["los_rate_1_mag"], 0.0, 0.2) / 0.2),
            float(np.clip(detail["los_rate_2_mag"], 0.0, 0.2) / 0.2),
            float(danger_score),
            float(np.clip(action_gap / 1.5, 0.0, 2.0) / 2.0),
            float(self.current_expert),
            float(self.last_requested_expert),
            float(min(self.hold_counter, 6) / 6.0),
            float(diff),
            ddanger,
            ddmin,
            ddgoal,
            dgoalerr,
        ], dtype=np.float32)
        return obs

    def reset(self, seed=None, options=None):
        self.hold_counter = 0
        self.current_cooldown = 0
        self.safe_confirm_counter = 0
        self.m1_rescue_counter = 0
        self.ep_usage_m1 = 0
        self.ep_usage_m2 = 0
        self.ep_switches = 0
        self.ep_steps = 0
        self.ep_forced_holds = 0

        _, info = self.base_env.reset(seed=seed, options=options)
        self.prev_snapshot = self._collect_snapshot()
        preview = self._expert_preview()
        danger_score, detail = self._danger_score()
        action_gap = float(preview["action_gap"])
        initial_expert = self._preferred_expert(danger_score, detail, action_gap)

        self.current_expert = int(initial_expert)
        self.last_requested_expert = int(initial_expert)

        self.current_meta_obs = self._build_meta_obs()
        info.update({
            "meta_action": int(initial_expert),
            "effective_expert": int(initial_expert),
            "ep_usage_m1": 0,
            "ep_usage_m2": 0,
            "ep_switches": 0,
            "ep_forced_holds": 0,
        })
        return self.current_meta_obs.copy(), info

    def step(self, meta_action: int):
        requested = int(meta_action)
        prev_expert = int(self.current_expert)
        self.last_requested_expert = requested

        start_goal = float(np.linalg.norm(np.array(self.m1_params.goal_pos, dtype=np.float32) - self._core().e_pos))
        start_danger, start_detail = self._danger_score()
        preview = self._expert_preview()
        action_gap = float(preview["action_gap"])
        preferred = self._preferred_expert(start_danger, start_detail, action_gap)

        safe_condition = (
            start_danger <= self.safe_back
            and start_detail["goal_err_max"] <= self.safe_heading_rad
            and action_gap <= self.action_gap_gate * 1.25
        )
        if safe_condition:
            self.safe_confirm_counter += 1
        else:
            self.safe_confirm_counter = 0

        forced_hold = False
        switched = False

        if start_detail["goal_err_max"] >= self.angle_force_m1_rad and start_danger >= 0.35:
            effective_expert = 0
        elif start_danger >= self.hard_danger:
            effective_expert = 0
        elif start_danger <= self.hard_safe and start_detail["goal_err_max"] <= self.safe_heading_rad and self.safe_confirm_counter >= self.safe_confirm_steps:
            effective_expert = 1
        elif self.current_expert == 0 and self.m1_rescue_counter > 0 and requested == 1:
            effective_expert = 0
            self.m1_rescue_counter -= 1
            forced_hold = True
            self.ep_forced_holds += 1
        elif self.current_expert == 0 and requested == 1 and self.safe_confirm_counter < self.safe_confirm_steps:
            effective_expert = 0
            forced_hold = True
            self.ep_forced_holds += 1
        elif self.hold_counter > 0 and requested != self.current_expert:
            effective_expert = self.current_expert
            self.hold_counter -= 1
            forced_hold = True
            self.ep_forced_holds += 1
        elif requested == self.current_expert:
            effective_expert = self.current_expert
            if self.hold_counter > 0:
                self.hold_counter -= 1
        elif requested == preferred:
            effective_expert = requested
        else:
            effective_expert = self.current_expert

        if effective_expert != self.current_expert:
            switched = True
            self.ep_switches += 1
            self.current_expert = effective_expert
            self.hold_counter = self.hold_steps_danger if start_danger >= 0.45 else self.hold_steps_safe
            if effective_expert == 0:
                self.m1_rescue_counter = self.min_m1_rescue_steps
            else:
                self.m1_rescue_counter = 0
        self.current_cooldown = self.hold_counter

        total_reward = 0.0
        terminated = False
        truncated = False
        info: Dict[str, float | int | bool] = {}
        inner_steps = self.skip_frames_danger if start_danger >= 0.45 else self.skip_frames_safe

        if switched:
            dynamic_penalty = self.switch_penalty * (0.35 + 0.65 * max(0.0, 1.0 - start_danger))
            total_reward -= dynamic_penalty

        accumulated_action_norm = 0.0

        for _ in range(inner_steps):
            if effective_expert == 0:
                final_action = self._predict_model1_final_action()
                self.ep_usage_m1 += 1
            else:
                final_action = self._predict_model2_final_action()
                self.ep_usage_m2 += 1

            accumulated_action_norm += (final_action[0] ** 2 + final_action[1] ** 2)
            _, _, terminated, truncated, info = self.base_env.step(final_action)
            self.ep_steps += 1
            if terminated or truncated:
                break

        end_goal = float(np.linalg.norm(np.array(self.m1_params.goal_pos, dtype=np.float32) - self._core().e_pos))
        end_danger, end_detail = self._danger_score()

        if info.get("done_goal", False):
            total_reward += 1000.0
        elif info.get("done_caught", False) or info.get("done_oob", False):
            total_reward -= 220.0
        elif info.get("done_timeout", False):
            total_reward -= 350.0
        else:
            total_reward -= 0.10

            macro_progress = (start_goal - end_goal) / max(1e-6, self.m1_params.v_e * self.m1_params.dt * inner_steps)
            total_reward += 2.0 * macro_progress

            danger_relief = max(0.0, start_danger - end_danger)
            total_reward += self.danger_relief_bonus * danger_relief

            if effective_expert == 0:
                total_reward += self.model1_danger_bonus * start_danger
                total_reward -= self.wrong_expert_penalty * max(0.0, self.safe_back - start_danger)
            else:
                total_reward += self.model2_safe_bonus * max(0.0, 1.0 - start_danger)
                total_reward -= self.wrong_expert_penalty * max(0.0, start_danger - 0.45)

            # 强化“第二次回切”的价值
            if (
                prev_expert == 0 and effective_expert == 1
                and start_danger <= self.safe_back
                and start_detail["goal_err_max"] <= self.safe_heading_rad
                and action_gap <= self.action_gap_gate * 1.25
                and self.safe_confirm_counter >= self.safe_confirm_steps
            ):
                total_reward += self.return_to_m2_bonus

            # 已经安全却继续待在 model1，轻罚；但高偏角 hard case 里不过早惩罚
            if (
                effective_expert == 0
                and start_danger <= self.safe_back
                and start_detail["goal_err_max"] <= self.safe_heading_rad
                and start_detail["goal_err_max"] < self.angle_force_m1_rad * 0.85
            ):
                total_reward -= self.lingering_m1_penalty

            if 0.35 <= start_danger <= 0.55:
                gap_norm = float(np.clip(action_gap / max(1e-6, self.action_gap_gate), 0.0, 1.0))
                total_reward -= self.ambiguity_penalty * (1.0 - gap_norm)

            avg_action_magnitude = accumulated_action_norm / max(1, inner_steps)
            total_reward -= 0.03 * avg_action_magnitude

        self.current_meta_obs = self._build_meta_obs()
        self.prev_snapshot = self._collect_snapshot()

        info.update({
            "meta_action": requested,
            "effective_expert": effective_expert,
            "switched": switched,
            "forced_hold": forced_hold,
            "danger_score": float(start_danger),
            "preferred_expert": int(preferred),
            "action_gap": float(action_gap),
            "final_uy": float(final_action[0]),
            "final_uz": float(final_action[1]),
            "ep_usage_m1": int(self.ep_usage_m1),
            "ep_usage_m2": int(self.ep_usage_m2),
            "ep_switches": int(self.ep_switches),
            "ep_steps": int(self.ep_steps),
            "ep_forced_holds": int(self.ep_forced_holds),
            "current_cooldown": int(self.current_cooldown),
            "safe_confirm_counter": int(self.safe_confirm_counter),
            "m1_rescue_counter": int(self.m1_rescue_counter),
        })
        info.update({f"danger_{k}": float(v) for k, v in start_detail.items()})
        return self.current_meta_obs.copy(), float(total_reward), bool(terminated), bool(truncated), info

    def set_difficulty(self, diff: float):
        self.base_env.unwrapped.set_difficulty(diff)

    def get_goal_r(self) -> float:
        return self.base_env.unwrapped.get_goal_r()

    def set_goal_r(self, r: float):
        self.base_env.unwrapped.set_goal_r(r)

    def set_switch_penalty(self, penalty: float):
        self.switch_penalty = float(penalty)


class SwitchEvalCallback(BaseCallback):
    def __init__(
        self,
        eval_env,
        eval_freq: int,
        n_eval_episodes: int,
        run_dir: Path,
        deterministic: bool = True,
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self.eval_env = eval_env
        self.eval_freq = int(eval_freq)
        self.n_eval_episodes = int(n_eval_episodes)
        self.run_dir = Path(run_dir)
        self.deterministic = deterministic
        self.best_goal = -1.0
        self.best_mean_reward = -np.inf

    def _sync_stats(self):
        train_env = unwrap_vec_normalize(self.model.get_env())
        eval_env = unwrap_vec_normalize(self.eval_env)
        if train_env is not None and eval_env is not None:
            eval_env.obs_rms = train_env.obs_rms

    def _evaluate_once(self):
        goal = caught = oob = timeout = 0
        ep_rewards: List[float] = []
        ep_lens: List[int] = []
        ep_switches: List[float] = []
        ep_m1: List[float] = []
        ep_m2: List[float] = []
        ep_hold: List[float] = []

        for _ in range(self.n_eval_episodes):
            obs = self.eval_env.reset()
            done = False
            ep_rew = 0.0
            ep_len = 0
            info = {}

            while not done:
                action, _ = self.model.predict(obs, deterministic=self.deterministic)
                obs, rew, dones, infos = self.eval_env.step(action)
                ep_rew += float(rew[0]) if hasattr(rew, "__len__") else float(rew)
                ep_len += 1
                done = bool(dones[0]) if hasattr(dones, "__len__") else bool(dones)
                info = infos[0] if isinstance(infos, (list, tuple)) else infos

            if info.get("done_goal", False):
                goal += 1
            elif info.get("done_caught", False):
                caught += 1
            elif info.get("done_oob", False):
                oob += 1
            elif info.get("done_timeout", False):
                timeout += 1

            ep_rewards.append(ep_rew)
            ep_lens.append(ep_len)
            ep_switches.append(float(info.get("ep_switches", 0)))
            ep_m1.append(float(info.get("ep_usage_m1", 0)))
            ep_m2.append(float(info.get("ep_usage_m2", 0)))
            ep_hold.append(float(info.get("ep_forced_holds", 0)))

        mean_reward = float(np.mean(ep_rewards)) if ep_rewards else -np.inf
        detail = {
            "goal": goal / max(1, self.n_eval_episodes),
            "caught": caught / max(1, self.n_eval_episodes),
            "oob": oob / max(1, self.n_eval_episodes),
            "timeout": timeout / max(1, self.n_eval_episodes),
            "mean_len": float(np.mean(ep_lens)) if ep_lens else 0.0,
            "mean_switches": float(np.mean(ep_switches)) if ep_switches else 0.0,
            "mean_m1": float(np.mean(ep_m1)) if ep_m1 else 0.0,
            "mean_m2": float(np.mean(ep_m2)) if ep_m2 else 0.0,
            "mean_hold": float(np.mean(ep_hold)) if ep_hold else 0.0,
        }
        return mean_reward, detail

    def _save_best_goal(self):
        self.model.save(str(self.run_dir / "best_goal_meta_model.zip"))
        train_env = unwrap_vec_normalize(self.model.get_env())
        if train_env is not None:
            train_env.save(str(self.run_dir / "best_goal_meta_vecnormalize.pkl"))

    def _save_best_reward(self):
        self.model.save(str(self.run_dir / "best_reward_meta_model.zip"))
        train_env = unwrap_vec_normalize(self.model.get_env())
        if train_env is not None:
            train_env.save(str(self.run_dir / "best_reward_meta_vecnormalize.pkl"))

    def _on_step(self) -> bool:
        if self.eval_freq <= 0 or (self.num_timesteps % self.eval_freq) != 0:
            return True

        self._sync_stats()
        mean_reward, detail = self._evaluate_once()

        if self.verbose:
            print(
                f"[SwitchEval] step={self.num_timesteps} | reward={mean_reward:.2f} | "
                f"goal={detail['goal']:.3f} | caught={detail['caught']:.3f} | "
                f"oob={detail['oob']:.3f} | timeout={detail['timeout']:.3f} | "
                f"len={detail['mean_len']:.1f} | sw={detail['mean_switches']:.2f} | "
                f"m1={detail['mean_m1']:.1f} | m2={detail['mean_m2']:.1f} | hold={detail['mean_hold']:.1f}"
            )

        if (detail["goal"] > self.best_goal) or (detail["goal"] == self.best_goal and mean_reward > self.best_mean_reward):
            self.best_goal = float(detail["goal"])
            self._save_best_goal()
            if self.verbose:
                print(f"[BestGoal] new best goal={detail['goal']:.3f} at step={self.num_timesteps}")

        if mean_reward > self.best_mean_reward:
            self.best_mean_reward = float(mean_reward)
            self._save_best_reward()
            if self.verbose:
                print(f"[BestReward] new best reward={mean_reward:.2f}")

        return True


def make_switch_env(
    rank: int,
    seed: int,
    *,
    model1_path: str,
    model1_vec: Optional[str],
    model2_path: str,
    model2_vec: Optional[str],
    difficulty: float,
    goal_r: float,
    subpolicy_device: str,
    deterministic_subpolicy: bool,
    skip_frames_safe: int,
    skip_frames_danger: int,
    hold_steps_safe: int,
    hold_steps_danger: int,
    danger_dmin: float,
    danger_los_rate: float,
    danger_heading_deg: float,
    safe_back: float,
    hard_danger: float,
    hard_safe: float,
    switch_penalty: float,
    model1_danger_bonus: float,
    model2_safe_bonus: float,
    wrong_expert_penalty: float,
    danger_relief_bonus: float,
    return_to_m2_bonus: float,
    lingering_m1_penalty: float,
    action_gap_gate: float,
    ambiguity_penalty: float,
    angle_force_m1_deg: float,
    safe_confirm_steps: int,
    min_m1_rescue_steps: int,
):
    def _init():
        env_seed = seed + rank
        base = BaseEnv(difficulty=difficulty)
        base.set_goal_r(goal_r)
        base.reset(seed=env_seed)
        env = SwitchControllerEnv(
            base_env=base,
            model1_path=model1_path,
            vecnorm1_path=model1_vec,
            model2_path=model2_path,
            vecnorm2_path=model2_vec,
            subpolicy_device=subpolicy_device,
            deterministic_subpolicy=deterministic_subpolicy,
            skip_frames_safe=skip_frames_safe,
            skip_frames_danger=skip_frames_danger,
            hold_steps_safe=hold_steps_safe,
            hold_steps_danger=hold_steps_danger,
            danger_dmin=danger_dmin,
            danger_los_rate=danger_los_rate,
            danger_heading_deg=danger_heading_deg,
            safe_back=safe_back,
            hard_danger=hard_danger,
            hard_safe=hard_safe,
            switch_penalty=switch_penalty,
            model1_danger_bonus=model1_danger_bonus,
            model2_safe_bonus=model2_safe_bonus,
            wrong_expert_penalty=wrong_expert_penalty,
            danger_relief_bonus=danger_relief_bonus,
            return_to_m2_bonus=return_to_m2_bonus,
            lingering_m1_penalty=lingering_m1_penalty,
            action_gap_gate=action_gap_gate,
            ambiguity_penalty=ambiguity_penalty,
            angle_force_m1_deg=angle_force_m1_deg,
            safe_confirm_steps=safe_confirm_steps,
            min_m1_rescue_steps=min_m1_rescue_steps,
        )
        env.reset(seed=env_seed)
        return env

    return _init


def main():
    parser = argparse.ArgumentParser(description="Same-scene switch training v5_04")
    parser.add_argument("--m1-path", type=str, required=True)
    parser.add_argument("--m1-vec", type=str, default=None)
    parser.add_argument("--m2-path", type=str, required=True)
    parser.add_argument("--m2-vec", type=str, default=None)

    parser.add_argument("--steps", type=int, default=6_000_000)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--subpolicy-device", type=str, default="cpu")
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--difficulty", type=float, default=1.0)
    parser.add_argument("--goal-r", type=float, default=20.0)

    parser.add_argument("--normalize", action="store_true")
    parser.add_argument("--stack-frames", type=int, default=2)
    parser.add_argument("--eval-freq", type=int, default=50_000)
    parser.add_argument("--n-eval-episodes", type=int, default=50)
    parser.add_argument("--ckpt-freq", type=int, default=500_000)

    parser.add_argument("--skip-frames-safe", type=int, default=5)
    parser.add_argument("--skip-frames-danger", type=int, default=2)
    parser.add_argument("--hold-steps-safe", type=int, default=1)
    parser.add_argument("--hold-steps-danger", type=int, default=0)

    parser.add_argument("--danger-dmin", type=float, default=1500.0)
    parser.add_argument("--danger-los-rate", type=float, default=0.08)
    parser.add_argument("--danger-heading-deg", type=float, default=35.0)
    parser.add_argument("--safe-back", type=float, default=0.28)
    parser.add_argument("--hard-danger", type=float, default=0.58)
    parser.add_argument("--hard-safe", type=float, default=0.12)

    parser.add_argument("--switch-penalty", type=float, default=0.003)
    parser.add_argument("--model1-danger-bonus", type=float, default=0.38)
    parser.add_argument("--model2-safe-bonus", type=float, default=0.10)
    parser.add_argument("--wrong-expert-penalty", type=float, default=0.26)
    parser.add_argument("--danger-relief-bonus", type=float, default=1.90)
    parser.add_argument("--return-to-m2-bonus", type=float, default=0.45)
    parser.add_argument("--lingering-m1-penalty", type=float, default=0.04)
    parser.add_argument("--action-gap-gate", type=float, default=0.22)
    parser.add_argument("--ambiguity-penalty", type=float, default=0.02)
    parser.add_argument("--angle-force-m1-deg", type=float, default=55.0)
    parser.add_argument("--safe-confirm-steps", type=int, default=2)
    parser.add_argument("--min-m1-rescue-steps", type=int, default=2)

    parser.add_argument("--ppo-lr", type=float, default=3e-4)
    parser.add_argument("--ppo-n-steps", type=int, default=1024)
    parser.add_argument("--ppo-batch-size", type=int, default=256)
    parser.add_argument("--ppo-gamma", type=float, default=0.995)
    parser.add_argument("--ppo-ent-coef", type=float, default=0.006)
    args = parser.parse_args()

    set_random_seed(args.seed)
    np.random.seed(args.seed)

    run_dir = Path("runs_meta_same_scene_generalize_v5_04") / f"PPO_{int(time.time())}"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = run_dir / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print("\n===== Switch training v5_04: same scene + high-yaw conservative return =====")
    print("[Config] scene distribution unchanged from base experts")
    print(f"[Config] difficulty={args.difficulty:.3f}, goal_r={args.goal_r:.1f}")
    print(f"[Config] n_envs={args.n_envs}, normalize={args.normalize}, stack_frames={args.stack_frames}")
    print(f"[Config] run_dir={run_dir}")

    env_fns = [
        make_switch_env(
            i,
            args.seed,
            model1_path=args.m1_path,
            model1_vec=args.m1_vec,
            model2_path=args.m2_path,
            model2_vec=args.m2_vec,
            difficulty=args.difficulty,
            goal_r=args.goal_r,
            subpolicy_device=args.subpolicy_device,
            deterministic_subpolicy=True,
            skip_frames_safe=args.skip_frames_safe,
            skip_frames_danger=args.skip_frames_danger,
            hold_steps_safe=args.hold_steps_safe,
            hold_steps_danger=args.hold_steps_danger,
            danger_dmin=args.danger_dmin,
            danger_los_rate=args.danger_los_rate,
            danger_heading_deg=args.danger_heading_deg,
            safe_back=args.safe_back,
            hard_danger=args.hard_danger,
            hard_safe=args.hard_safe,
            switch_penalty=args.switch_penalty,
            model1_danger_bonus=args.model1_danger_bonus,
            model2_safe_bonus=args.model2_safe_bonus,
            wrong_expert_penalty=args.wrong_expert_penalty,
            danger_relief_bonus=args.danger_relief_bonus,
            return_to_m2_bonus=args.return_to_m2_bonus,
            lingering_m1_penalty=args.lingering_m1_penalty,
            action_gap_gate=args.action_gap_gate,
            ambiguity_penalty=args.ambiguity_penalty,
            angle_force_m1_deg=args.angle_force_m1_deg,
            safe_confirm_steps=args.safe_confirm_steps,
            min_m1_rescue_steps=args.min_m1_rescue_steps,
        )
        for i in range(args.n_envs)
    ]

    env = SubprocVecEnv(env_fns) if args.n_envs > 1 else DummyVecEnv([env_fns[0]])
    env = VecMonitor(env, filename=str(run_dir / "monitor.csv"))
    if args.normalize:
        env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.0)
    if args.stack_frames > 1:
        env = VecFrameStack(env, n_stack=args.stack_frames)

    eval_env = DummyVecEnv([
        make_switch_env(
            0,
            args.seed + 123456,
            model1_path=args.m1_path,
            model1_vec=args.m1_vec,
            model2_path=args.m2_path,
            model2_vec=args.m2_vec,
            difficulty=args.difficulty,
            goal_r=args.goal_r,
            subpolicy_device=args.subpolicy_device,
            deterministic_subpolicy=True,
            skip_frames_safe=args.skip_frames_safe,
            skip_frames_danger=args.skip_frames_danger,
            hold_steps_safe=args.hold_steps_safe,
            hold_steps_danger=args.hold_steps_danger,
            danger_dmin=args.danger_dmin,
            danger_los_rate=args.danger_los_rate,
            danger_heading_deg=args.danger_heading_deg,
            safe_back=args.safe_back,
            hard_danger=args.hard_danger,
            hard_safe=args.hard_safe,
            switch_penalty=args.switch_penalty,
            model1_danger_bonus=args.model1_danger_bonus,
            model2_safe_bonus=args.model2_safe_bonus,
            wrong_expert_penalty=args.wrong_expert_penalty,
            danger_relief_bonus=args.danger_relief_bonus,
            return_to_m2_bonus=args.return_to_m2_bonus,
            lingering_m1_penalty=args.lingering_m1_penalty,
            action_gap_gate=args.action_gap_gate,
            ambiguity_penalty=args.ambiguity_penalty,
            angle_force_m1_deg=args.angle_force_m1_deg,
            safe_confirm_steps=args.safe_confirm_steps,
            min_m1_rescue_steps=args.min_m1_rescue_steps,
        )
    ])
    eval_env = VecMonitor(eval_env)
    if args.normalize:
        eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, clip_obs=10.0)
        eval_env.training = False
    if args.stack_frames > 1:
        eval_env = VecFrameStack(eval_env, n_stack=args.stack_frames)

    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=args.ppo_lr,
        n_steps=args.ppo_n_steps,
        batch_size=args.ppo_batch_size,
        gamma=args.ppo_gamma,
        ent_coef=args.ppo_ent_coef,
        policy_kwargs=dict(net_arch=[256, 256]),
        verbose=1,
        device=args.device,
        seed=args.seed,
    )

    ckpt_save_freq = max(1, args.ckpt_freq // max(1, args.n_envs))
    ckpt_cb = CheckpointCallback(
        save_freq=ckpt_save_freq,
        save_path=str(ckpt_dir),
        name_prefix="meta_model",
        save_vecnormalize=args.normalize,
    )

    eval_cb = SwitchEvalCallback(
        eval_env=eval_env,
        eval_freq=args.eval_freq,
        n_eval_episodes=args.n_eval_episodes,
        run_dir=run_dir,
        deterministic=True,
        verbose=1,
    )

    model.learn(total_timesteps=args.steps, callback=[ckpt_cb, eval_cb])

    model.save(str(run_dir / "final_meta_model.zip"))
    vec_norm = unwrap_vec_normalize(env)
    if vec_norm is not None:
        vec_norm.save(str(run_dir / "final_meta_vecnormalize.pkl"))
    print(f"[Done] saved to {run_dir}")


if __name__ == "__main__":
    main()
