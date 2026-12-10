# -*- coding: utf-8 -*-
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Optional

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except Exception:
    import gym
    from gym import spaces


def _wrap_pi(x: float) -> float:
    return (x + math.pi) % (2 * math.pi) - math.pi


def _clip(x: float, lo: float, hi: float) -> float:
    return float(min(max(x, lo), hi))


def _dir_from_angles(theta: float, psi: float) -> np.ndarray:
    cth = math.cos(theta)
    return np.array([
        cth * math.cos(psi),
        math.sin(theta),
        -cth * math.sin(psi),
    ], dtype=np.float32)


def _los_angles(vec: np.ndarray) -> tuple[float, float]:
    x, y, z = float(vec[0]), float(vec[1]), float(vec[2])
    r_h = math.hypot(x, z)
    theta = math.atan2(y, max(1e-9, r_h))
    psi = math.atan2(-z, x)
    return theta, psi


@dataclass
class PursuitEvasion3DNoPNParams:
    dt: float = 0.05
    v_e: float = 200.0
    tau_ey: float = 0.2
    tau_ez: float = 0.2
    a_max_ey: float = 100.0
    a_max_ez: float = 100.0
    theta_e_limit: float = math.radians(80.0)


    v_p_base: float = 150.0
    a_max_py: float = 80.0
    a_max_pz: float = 80.0
    theta_p_limit: float = math.radians(80.0)

    bound_r: float = 12000.0
    capture_r: float = 80.0
    goal_pos: tuple[float, float, float] = (9000.0, 0.0, 0.0)
    goal_r: float = 300.0
    scale: float = 10000.0

    R_GOAL: float = 1000.0
    R_CAUGHT: float = 200.0
    R_OOB: float = 500.0
    R_TIMEOUT: float = 500.0
    goal_time_w: float = 1000.0
    timeout_dist_w: float = 1000.0
    ctrl_cost: float = 0.1

    # model2: PN residual 缩成 learned-bias 接口
    res_scale: float = 0.35
    bias_coef: float = -0.02


class _Core3DNoPN:
    def __init__(self, p: PursuitEvasion3DNoPNParams):
        self.p = p
        self.steps = 0
        self.e_pos = np.zeros(3, dtype=np.float32)
        self.theta_e = 0.0
        self.psi_e = 0.0
        self.a_ey = 0.0
        self.a_ez = 0.0
        self.p_pos = np.zeros((2, 3), dtype=np.float32)
        self.theta_p = np.zeros(2, dtype=np.float32)
        self.psi_p = np.zeros(2, dtype=np.float32)

        self.cr_g = 0.0
        self.los_g = np.zeros(3, dtype=np.float32)
        self.los_rate_g = np.zeros(3, dtype=np.float32)
        self.cr_1 = 0.0
        self.cr_2 = 0.0
        self.los_rate_1 = np.zeros(3, dtype=np.float32)
        self.los_rate_2 = np.zeros(3, dtype=np.float32)

        self.prev_a_cmd = np.zeros(2, dtype=np.float32)
        self.obs = np.zeros(28, dtype=np.float32)
        self.prev_d_goal = 0.0

    def reset(self, rng: np.random.Generator, difficulty: float = 1.0) -> np.ndarray:
        self.steps = 0
        self.a_ey = 0.0
        self.a_ez = 0.0
        self.prev_a_cmd = np.zeros(2, dtype=np.float32)

        goal = np.array(self.p.goal_pos, dtype=np.float32)

        # 逃逸者固定在 x=0 平面上，y/z 随机分布；
        # 两个拦截者固定在 x=3000 平面上，并围绕随机编队中心中心对称展开。
        y_e = float(rng.uniform(-1500.0, 1500.0))
        z_e = float(rng.uniform(-1500.0, 1500.0))
        self.e_pos = np.array([0.0, y_e, z_e], dtype=np.float32)

        x_p = 3000.0
        y_center = float(rng.uniform(-400.0, 400.0))
        z_center = float(rng.uniform(-400.0, 400.0))
        y_sep = float(rng.uniform(800.0, 1700.0))
        z_sep = float(rng.uniform(800.0, 1700.0))

        self.p_pos[0] = np.array([x_p, y_center + y_sep, z_center + z_sep], dtype=np.float32)
        self.p_pos[1] = np.array([x_p, y_center - y_sep, z_center - z_sep], dtype=np.float32)

        # 逃逸者初始机头：朝向目标 + 有限偏航扰动
        _, ps = _los_angles(goal - self.e_pos)
        self.theta_e = 0.0
        self.psi_e = _wrap_pi(ps + float(rng.uniform(-math.radians(50.0), math.radians(50.0))))

        # 两个拦截者初始机头：严格指向逃逸者，不再附加角度噪声
        for k in range(2):
            thp, psp = _los_angles(self.e_pos - self.p_pos[k])
            self.theta_p[k] = _clip(thp, -self.p.theta_p_limit, self.p.theta_p_limit)
            self.psi_p[k] = _wrap_pi(psp)

        d_goal = float(np.linalg.norm(self.e_pos - goal))
        d1 = float(np.linalg.norm(self.e_pos - self.p_pos[0]))
        d2 = float(np.linalg.norm(self.e_pos - self.p_pos[1]))

        self.prev_d_goal = d_goal
        self._update_obs(d_goal, d1, d2, difficulty)
        return self.obs.copy()

    def _update_obs(self, d_goal: float, d1: float, d2: float, difficulty: float = 1.0) -> None:
        p = self.p
        goal = np.array(p.goal_pos, dtype=np.float32)

        v_e_vec = p.v_e * _dir_from_angles(float(self.theta_e), float(self.psi_e))
        v_p = float(p.v_p_base * difficulty)
        v_p1_vec = v_p * _dir_from_angles(float(self.theta_p[0]), float(self.psi_p[0]))
        v_p2_vec = v_p * _dir_from_angles(float(self.theta_p[1]), float(self.psi_p[1]))

        def get_kinematics(pos_target, vel_target, d_target):
            rel_pos = pos_target - self.e_pos
            rel_vel = vel_target - v_e_vec
            dist = max(d_target, 1e-4)
            los_unit = rel_pos / dist
            closing_rate = float(np.dot(rel_pos, rel_vel) / dist)
            safe_dist = max(d_target, 20.0)
            los_rate_vec = (rel_vel - closing_rate * los_unit) / safe_dist
            return closing_rate, los_unit, los_rate_vec

        self.cr_g, self.los_g, self.los_rate_g = get_kinematics(goal, np.zeros(3), d_goal)
        self.cr_1, los_1, self.los_rate_1 = get_kinematics(self.p_pos[0], v_p1_vec, d1)
        self.cr_2, los_2, self.los_rate_2 = get_kinematics(self.p_pos[1], v_p2_vec, d2)

        self.obs = np.concatenate([
            [d_goal / p.scale, self.cr_g / 400.0], self.los_g, self.los_rate_g / 0.1,
            [d1 / p.scale, self.cr_1 / 400.0], los_1, self.los_rate_1 / 0.1,
            [d2 / p.scale, self.cr_2 / 400.0], los_2, self.los_rate_2 / 0.1,
            [float(self.theta_e / math.pi), float(self.psi_e / math.pi)],
            [float(self.a_ey / p.a_max_ey), float(self.a_ez / p.a_max_ez)]
        ]).astype(np.float32)

    def step(self, uy: float, uz: float, difficulty: float = 1.0):
        self.steps += 1
        p = self.p
        goal = np.array(p.goal_pos, dtype=np.float32)

        uy = float(np.clip(uy, -1.0, 1.0))
        uz = float(np.clip(uz, -1.0, 1.0))

        ve_vec = p.v_e * _dir_from_angles(float(self.theta_e), float(self.psi_e))
        dx, dy, dz = float(goal[0] - self.e_pos[0]), float(goal[1] - self.e_pos[1]), float(goal[2] - self.e_pos[2])
        dvx, dvy, dvz = -float(ve_vec[0]), -float(ve_vec[1]), -float(ve_vec[2])

        r_sq = max(dx ** 2 + dy ** 2 + dz ** 2, 1.0)
        r_xz_sq = max(dx ** 2 + dz ** 2, 1.0)
        r_xz = math.sqrt(r_xz_sq)

        ps_los_rate_g = (dz * dvx - dx * dvz) / r_xz_sq
        r_xz_dot_g = (dx * dvx + dz * dvz) / r_xz
        th_los_rate_g = (r_xz * dvy - dy * r_xz_dot_g) / r_sq

        N_evader = 3.0
        th_rate_cmd_pn = N_evader * th_los_rate_g
        ps_rate_cmd_pn = N_evader * ps_los_rate_g

        cth = max(1e-6, math.cos(float(self.theta_e)))
        ay_pn = th_rate_cmd_pn * p.v_e
        az_pn = -ps_rate_cmd_pn * p.v_e * cth

        ay_pn = float(np.clip(ay_pn, -p.a_max_ey, p.a_max_ey))
        az_pn = float(np.clip(az_pn, -p.a_max_ez, p.a_max_ez))

        # model2 改成 PN + learned bias，小偏置而不是大残差
        ay_cmd = ay_pn + uy * p.a_max_ey * p.res_scale
        az_cmd = az_pn + uz * p.a_max_ez * p.res_scale

        ay_cmd = float(np.clip(ay_cmd, -p.a_max_ey, p.a_max_ey))
        az_cmd = float(np.clip(az_cmd, -p.a_max_ez, p.a_max_ez))

        jerk_cost = 0.5 * ((az_cmd - self.prev_a_cmd[0]) ** 2 + (ay_cmd - self.prev_a_cmd[1]) ** 2) / (p.a_max_ez ** 2)
        self.prev_a_cmd = np.array([az_cmd, ay_cmd], dtype=np.float32)

        self.a_ey += p.dt * (ay_cmd - self.a_ey) / p.tau_ey
        self.a_ez += p.dt * (az_cmd - self.a_ez) / p.tau_ez
        self.a_ey = float(np.clip(self.a_ey, -p.a_max_ey, p.a_max_ey))
        self.a_ez = float(np.clip(self.a_ez, -p.a_max_ez, p.a_max_ez))

        theta_dot = self.a_ey / max(1e-6, p.v_e)
        psi_dot = -self.a_ez / max(1e-6, p.v_e * cth)

        self.theta_e = _clip(float(self.theta_e) + p.dt * theta_dot, -p.theta_e_limit, p.theta_e_limit)
        self.psi_e = _wrap_pi(float(self.psi_e) + p.dt * psi_dot)
        self.e_pos = self.e_pos + p.dt * p.v_e * _dir_from_angles(float(self.theta_e), float(self.psi_e))

        v_p = float(p.v_p_base * difficulty)
        N_pursuer = 3.0
        ve_vec_current = p.v_e * _dir_from_angles(float(self.theta_e), float(self.psi_e))

        ve_vec_current = p.v_e * _dir_from_angles(float(self.theta_e), float(self.psi_e))

        for k in range(2):
            vp_vec = v_p * _dir_from_angles(float(self.theta_p[k]), float(self.psi_p[k]))
            dx = float(self.e_pos[0] - self.p_pos[k, 0])
            dy = float(self.e_pos[1] - self.p_pos[k, 1])
            dz = float(self.e_pos[2] - self.p_pos[k, 2])
            dvx = float(ve_vec_current[0] - vp_vec[0])
            dvy = float(ve_vec_current[1] - vp_vec[1])
            dvz = float(ve_vec_current[2] - vp_vec[2])

            r_sq = max(dx ** 2 + dy ** 2 + dz ** 2, 1e-6)
            r_xz_sq = max(dx ** 2 + dz ** 2, 1e-6)
            r_xz = math.sqrt(r_xz_sq)

            ps_los_rate = (dz * dvx - dx * dvz) / r_xz_sq
            r_xz_dot = (dx * dvx + dz * dvz) / max(r_xz, 1e-6)
            th_los_rate = (r_xz * dvy - dy * r_xz_dot) / r_sq

            th_rate_cmd = N_pursuer * th_los_rate
            ps_rate_cmd = N_pursuer * ps_los_rate

            cth_p = max(1e-6, math.cos(float(self.theta_p[k])))
            ay_cmd_p = float(np.clip(v_p * th_rate_cmd, -p.a_max_py, p.a_max_py))
            az_cmd_p = float(np.clip(-v_p * cth_p * ps_rate_cmd, -p.a_max_pz, p.a_max_pz))


            th_rate_p = ay_cmd_p / max(1e-6, v_p)
            ps_rate_p = -az_cmd_p / max(1e-6, v_p * cth_p)

            self.theta_p[k] = _clip(float(self.theta_p[k]) + p.dt * th_rate_p, -p.theta_p_limit, p.theta_p_limit)
            self.psi_p[k] = _wrap_pi(float(self.psi_p[k]) + p.dt * ps_rate_p)
            self.p_pos[k] = self.p_pos[k] + p.dt * v_p * _dir_from_angles(float(self.theta_p[k]), float(self.psi_p[k]))

        d_goal = float(np.linalg.norm(self.e_pos - goal))
        d1 = float(np.linalg.norm(self.e_pos - self.p_pos[0]))
        d2 = float(np.linalg.norm(self.e_pos - self.p_pos[1]))

        done_goal = bool(d_goal <= p.goal_r)
        done_caught = bool((d1 <= p.capture_r) or (d2 <= p.capture_r))
        done_oob = bool(float(np.linalg.norm(self.e_pos)) > p.bound_r)

        self._update_obs(d_goal, d1, d2, difficulty)

        reward = 0.0
        if done_oob:
            reward -= p.R_OOB
        elif done_goal:
            reward += p.R_GOAL
        elif done_caught:
            reward -= p.R_CAUGHT
        else:
            reward -= 0.05

            progress_w = 1.5
            reward += progress_w * ((self.prev_d_goal - d_goal) / max(1e-6, p.v_e * p.dt))

            v_e_unit = ve_vec_current / max(p.v_e, 1e-4)
            alignment = float(np.dot(v_e_unit, self.los_g))
            reward += (alignment - 1.0) * 1.0

            los_rate_mag = float(np.linalg.norm(self.los_rate_g))
            reward -= min(los_rate_mag, 2.0) * 0.5

            danger_r = 1500.0
            if self.cr_1 < 0 and d1 < danger_r:
                lam_rate_1_mag = float(np.linalg.norm(self.los_rate_1))
                urgency = math.exp(-d1 / 1000.0)
                reward += lam_rate_1_mag * urgency * 1.0
                reward -= 0.5 / (d1 / 100.0 + 1.0)

            if self.cr_2 < 0 and d2 < danger_r:
                lam_rate_2_mag = float(np.linalg.norm(self.los_rate_2))
                urgency = math.exp(-d2 / 1000.0)
                reward += lam_rate_2_mag * urgency * 1.0
                reward -= 0.5 / (d2 / 100.0 + 1.0)

            reward -= p.ctrl_cost * ((self.a_ey / p.a_max_ey) ** 2 + (self.a_ez / p.a_max_ez) ** 2)
            reward -= 0.1 * jerk_cost
            reward += p.bias_coef * (uy ** 2 + uz ** 2)

        self.prev_d_goal = d_goal

        extra = {
            'd_goal': d_goal, 'd1': d1, 'd2': d2, 'difficulty': float(difficulty),
            'uy': uy, 'uz': uz,
            'ay_cmd': float(ay_cmd), 'az_cmd': float(az_cmd),
            'theta_e': float(self.theta_e), 'psi_e': float(self.psi_e),
            'a_ey': float(self.a_ey), 'a_ez': float(self.a_ez),
        }
        return self.obs.copy(), float(reward), done_goal, done_caught, done_oob, extra


class PursuitEvasionEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self, max_episode_steps: int = 2000, difficulty: float = 1.0, eval_mode: bool = False, params=None):
        super().__init__()
        self.max_episode_steps = int(max_episode_steps)
        self.difficulty = float(difficulty)
        self.eval_mode = bool(eval_mode)
        self.params = params if params is not None else PursuitEvasion3DNoPNParams()
        self.core = _Core3DNoPN(self.params)

        # 修复：实际只需要两个 bias 动作
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(28,), dtype=np.float32)

        self._rng = np.random.default_rng()
        self._step_count = 0

    def set_difficulty(self, difficulty: float) -> None:
        self.difficulty = float(difficulty)

    def get_goal_r(self) -> float:
        return float(self.params.goal_r)

    def set_goal_r(self, new_r: float) -> None:
        self.params.goal_r = float(new_r)

    def reset(self, seed: Optional[int] = None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(int(seed))
            random.seed(int(seed))
            np.random.seed(int(seed))
        self._step_count = 0
        obs = self.core.reset(self._rng, self.difficulty)
        return obs, {'done_goal': False, 'done_caught': False, 'done_oob': False}

    def step(self, action):
        self._step_count += 1
        act = np.asarray(action, dtype=np.float32).reshape(-1)

        uy = float(act[0]) if act.shape[0] > 0 else 0.0
        uz = float(act[1]) if act.shape[0] > 1 else 0.0

        obs, r, done_goal, done_caught, done_oob, extra = self.core.step(uy=uy, uz=uz, difficulty=self.difficulty)

        terminated = bool(done_goal or done_caught)
        time_limit = bool(self._step_count >= self.max_episode_steps)
        truncated = bool(done_oob or (time_limit and not terminated))
        info = {'done_goal': done_goal, 'done_caught': done_caught, 'done_oob': done_oob, **extra}

        if done_goal and self.params.goal_time_w > 0:
            remaining = float(self.max_episode_steps - self._step_count)
            r += float(self.params.goal_time_w) * (remaining / float(self.max_episode_steps))

        if time_limit and (not terminated) and (not done_oob):
            info['TimeLimit.truncated'] = True
            info['done_timeout'] = True
            r -= float(self.params.R_TIMEOUT)
            if self.params.timeout_dist_w > 0:
                d_goal = float(extra.get('d_goal', 0.0))
                r -= float(self.params.timeout_dist_w) * (d_goal / float(self.params.scale))

        return obs, r, terminated, truncated, info

    def close(self):
        return None
