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



def _clip_vector_norm(ay: float, az: float, limit: float) -> tuple[float, float]:
    norm = math.hypot(ay, az)
    if norm > limit and norm > 1e-9:
        s = limit / norm
        ay *= s
        az *= s
    return float(ay), float(az)

def _dir_from_angles(theta: float, psi: float) -> np.ndarray:
    # 坐标系修改：XY 为水平面，Z 为高度
    cth = math.cos(theta)
    return np.array([
        cth * math.cos(psi),
        cth * math.sin(psi),
        math.sin(theta),
    ], dtype=np.float32)


def _los_angles(vec: np.ndarray) -> tuple[float, float]:
    x, y, z = float(vec[0]), float(vec[1]), float(vec[2])
    r_xy = math.hypot(x, y)
    theta = math.atan2(z, max(1e-9, r_xy))
    psi = math.atan2(y, x)
    return theta, psi


@dataclass
class PursuitEvasion3DAeroParams:
    dt: float = 0.05

    # ===== evader =====
    v_e0: float = 200.0
    v_e_min: float = 140.0
    v_e_max: float = 260.0
    tau_ey: float = 0.20
    tau_ez: float = 0.20
    a_struct_ey: float = 100.0
    a_struct_ez: float = 100.0
    theta_e_limit: float = math.radians(80.0)

    # ===== pursuers =====
    v_p0: float = 150.0
    v_p_min: float = 120.0
    v_p_max: float = 240.0
    a_struct_py: float = 80.0
    a_struct_pz: float = 80.0
    theta_p_limit: float = math.radians(80.0)

    # ===== atmosphere / simplified aero =====
    rho0: float = 1.225
    h_scale: float = 8500.0
    h_clip: float = 6000.0

    v_ref_e: float = 200.0
    v_ref_p: float = 150.0
    a_floor_ratio_e: float = 0.35
    a_floor_ratio_p: float = 0.45
    a_q_exp: float = 0.70

    tau_v_e: float = 2.5
    tau_v_p: float = 2.8
    drag_quad_e: float = 0.0012
    drag_quad_p: float = 0.0015
    induced_drag_e: float = 0.18
    induced_drag_p: float = 0.14

    # ===== PN/residual =====
    pn_N: float = 3.0
    pn_clip_ratio: float = 0.60
    residual_ratio_y: float = 0.60
    residual_ratio_z: float = 0.60

    # ===== scene =====
    bound_r: float = 12000.0
    capture_r: float = 80.0
    goal_pos: tuple[float, float, float] = (9000.0, 0.0, 2500.0)
    cruise_h: float = 2500.0
    min_init_h: float = 300.0
    goal_r: float = 300.0
    scale: float = 10000.0

    # ===== reward =====
    R_GOAL: float = 1000.0
    R_CAUGHT: float = 200.0
    R_OOB: float = 500.0
    R_CRASH: float = 500.0  # 新增：砸地重罚
    R_TIMEOUT: float = 500.0
    goal_time_w: float = 1000.0
    timeout_dist_w: float = 1000.0
    ctrl_cost: float = 0.08
    aero_sat_cost: float = 0.08
    energy_cost: float = 0.04

    progress_w: float = 1.5
    align_w: float = 1.0
    los_rate_goal_w: float = 0.5
    safety_w: float = 0.25
    evade_bonus_r: float = 1500.0
    evade_los_bonus_w: float = 1.0
    evade_close_bonus_w: float = 0.10


class _Core3DAero:
    def __init__(self, p: PursuitEvasion3DAeroParams):
        self.p = p
        self.steps = 0

        self.e_pos = np.zeros(3, dtype=np.float32)
        self.theta_e = 0.0
        self.psi_e = 0.0
        self.v_e = float(p.v_e0)
        self.a_ey = 0.0
        self.a_ez = 0.0

        self.p_pos = np.zeros((2, 3), dtype=np.float32)
        self.theta_p = np.zeros(2, dtype=np.float32)
        self.psi_p = np.zeros(2, dtype=np.float32)
        self.v_p = np.full(2, float(p.v_p0), dtype=np.float32)

        self.cr_g = 0.0
        self.los_g = np.zeros(3, dtype=np.float32)
        self.los_rate_g = np.zeros(3, dtype=np.float32)
        self.cr_1 = 0.0
        self.cr_2 = 0.0
        self.los_rate_1 = np.zeros(3, dtype=np.float32)
        self.los_rate_2 = np.zeros(3, dtype=np.float32)

        self.prev_a_cmd = np.zeros(2, dtype=np.float32)
        self.prev_d_goal = 0.0
        self.prev_dmin = 0.0
        self.obs = np.zeros(38, dtype=np.float32)

    def _rho(self, h: float) -> float:
        h_eff = min(max(h, 0.0), self.p.h_clip)
        return float(self.p.rho0 * math.exp(-h_eff / self.p.h_scale))

    def _aero_a_max_e(self, rho: float, v: float) -> tuple[float, float]:
        q_ratio = max(0.05, (rho / self.p.rho0) * (max(v, 1e-3) / self.p.v_ref_e) ** 2)
        gain = max(self.p.a_floor_ratio_e, min(1.0, q_ratio ** self.p.a_q_exp))
        return self.p.a_struct_ey * gain, self.p.a_struct_ez * gain

    def _aero_a_max_p(self, rho: float, v: float) -> tuple[float, float]:
        q_ratio = max(0.05, (rho / self.p.rho0) * (max(v, 1e-3) / self.p.v_ref_p) ** 2)
        gain = max(self.p.a_floor_ratio_p, min(1.0, q_ratio ** self.p.a_q_exp))
        return self.p.a_struct_py * gain, self.p.a_struct_pz * gain

    def _update_speed_e(self, rho: float, n_cmd: float, theta: float):
        g = 9.81
        p = self.p
        v_eq = p.v_e0 * math.sqrt(max(0.25, rho / p.rho0))
        v_dot = (v_eq - self.v_e) / p.tau_v_e
        v_dot -= p.drag_quad_e * max(self.v_e - p.v_e0, 0.0) ** 2
        v_dot -= p.induced_drag_e * (n_cmd ** 2)
        v_dot -= g * math.sin(theta)  # 重力分量
        self.v_e = float(np.clip(self.v_e + p.dt * v_dot, p.v_e_min, p.v_e_max))

    def _update_speed_p(self, idx: int, rho: float, n_cmd: float, difficulty: float, theta: float):
        g = 9.81
        p = self.p
        v_eq = p.v_p0 * difficulty * math.sqrt(max(0.25, rho / p.rho0))
        v_dot = (v_eq - float(self.v_p[idx])) / p.tau_v_p
        v_dot -= p.drag_quad_p * max(float(self.v_p[idx]) - p.v_p0 * difficulty, 0.0) ** 2
        v_dot -= p.induced_drag_p * (n_cmd ** 2)
        v_dot -= g * math.sin(theta)  # 重力分量
        self.v_p[idx] = float(np.clip(float(self.v_p[idx]) + p.dt * v_dot, p.v_p_min, p.v_p_max))

    def reset(self, rng: np.random.Generator, difficulty: float = 1.0) -> np.ndarray:
        self.steps = 0
        self.a_ey = 0.0
        self.a_ez = 0.0
        self.prev_a_cmd = np.zeros(2, dtype=np.float32)
        self.v_e = float(self.p.v_e0)
        self.v_p[:] = float(self.p.v_p0 * difficulty)

        goal = np.array(self.p.goal_pos, dtype=np.float32)
        H0 = float(self.p.cruise_h)

        # 与无空气动力学 3D 版保持同源的出生构型：
        # 只是把原来 z=0 的参考平面整体抬升到 z=H0。
        y_e = float(rng.uniform(-1500.0, 1500.0))
        z_e = H0 + float(rng.uniform(-1500.0, 1500.0))
        self.e_pos = np.array([0.0, y_e, max(z_e, self.p.min_init_h)], dtype=np.float32)

        x_p = 3000.0
        y_center = float(rng.uniform(-400.0, 400.0))
        z_center = H0 + float(rng.uniform(-400.0, 400.0))
        y_sep = float(rng.uniform(800.0, 1700.0))
        z_sep = float(rng.uniform(800.0, 1700.0))

        self.p_pos[0] = np.array([x_p, y_center + y_sep, max(z_center + z_sep, self.p.min_init_h)], dtype=np.float32)
        self.p_pos[1] = np.array([x_p, y_center - y_sep, max(z_center - z_sep, self.p.min_init_h)], dtype=np.float32)

        # 逃逸者初始机头：朝向目标 + 有限偏航扰动
        _, ps_goal = _los_angles(goal - self.e_pos)
        self.theta_e = 0.0
        self.psi_e = _wrap_pi(ps_goal + float(rng.uniform(-math.radians(50.0), math.radians(50.0))))

        # 两个拦截者初始机头：严格指向逃逸者
        for k in range(2):
            thp, psp = _los_angles(self.e_pos - self.p_pos[k])
            self.theta_p[k] = _clip(thp, -self.p.theta_p_limit, self.p.theta_p_limit)
            self.psi_p[k] = _wrap_pi(psp)

        d_goal = float(np.linalg.norm(self.e_pos - goal))
        d1 = float(np.linalg.norm(self.e_pos - self.p_pos[0]))
        d2 = float(np.linalg.norm(self.e_pos - self.p_pos[1]))
        self.prev_d_goal = d_goal
        self.prev_dmin = min(d1, d2)
        self._update_obs(d_goal, d1, d2, difficulty)
        return self.obs.copy()

    def _update_obs(self, d_goal: float, d1: float, d2: float, difficulty: float = 1.0) -> None:
        p = self.p
        goal = np.array(p.goal_pos, dtype=np.float32)

        v_e_vec = self.v_e * _dir_from_angles(float(self.theta_e), float(self.psi_e))
        v_p1_vec = float(self.v_p[0]) * _dir_from_angles(float(self.theta_p[0]), float(self.psi_p[0]))
        v_p2_vec = float(self.v_p[1]) * _dir_from_angles(float(self.theta_p[1]), float(self.psi_p[1]))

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

        # 高度索引改为 2
        rho_e = self._rho(float(self.e_pos[2]))
        amax_ey_avail, amax_ez_avail = self._aero_a_max_e(rho_e, self.v_e)
        rho_p1 = self._rho(float(self.p_pos[0, 2]))
        rho_p2 = self._rho(float(self.p_pos[1, 2]))
        amax_p1y, amax_p1z = self._aero_a_max_p(rho_p1, float(self.v_p[0]))
        amax_p2y, amax_p2z = self._aero_a_max_p(rho_p2, float(self.v_p[1]))

        self.obs = np.concatenate([
            [d_goal / p.scale, self.cr_g / 400.0], self.los_g, self.los_rate_g / 0.1,
            [d1 / p.scale, self.cr_1 / 400.0], los_1, self.los_rate_1 / 0.1,
            [d2 / p.scale, self.cr_2 / 400.0], los_2, self.los_rate_2 / 0.1,
            [float(self.theta_e / math.pi), float(self.psi_e / math.pi)],
            [float(self.a_ey / max(1e-6, p.a_struct_ey)), float(self.a_ez / max(1e-6, p.a_struct_ez))],
            [float(self.v_e / p.v_e0), float(rho_e / p.rho0)],
            [float(amax_ey_avail / p.a_struct_ey), float(amax_ez_avail / p.a_struct_ez)],
            [float(self.v_p[0] / (p.v_p0 * max(0.55, difficulty))),
             float(self.v_p[1] / (p.v_p0 * max(0.55, difficulty)))],
            [float(amax_p1y / p.a_struct_py), float(amax_p2y / p.a_struct_py)],
            [float(self.e_pos[1] / p.scale), float((self.e_pos[2] - p.cruise_h) / p.scale)],
        ]).astype(np.float32)

    def step(self, uy: float, uz: float, difficulty: float = 1.0):
        self.steps += 1
        g = 9.81
        p = self.p
        goal = np.array(p.goal_pos, dtype=np.float32)

        uy = float(np.clip(uy, -1.0, 1.0))
        uz = float(np.clip(uz, -1.0, 1.0))

        # ===== evader guidance + residual =====
        ve_vec = self.v_e * _dir_from_angles(float(self.theta_e), float(self.psi_e))
        dx, dy, dz = float(goal[0] - self.e_pos[0]), float(goal[1] - self.e_pos[1]), float(goal[2] - self.e_pos[2])
        dvx, dvy, dvz = -float(ve_vec[0]), -float(ve_vec[1]), -float(ve_vec[2])

        r_sq = max(dx ** 2 + dy ** 2 + dz ** 2, 1.0)
        r_xy_sq = max(dx ** 2 + dy ** 2, 1.0)  # 水平面
        r_xy = math.sqrt(r_xy_sq)

        # 视线角率，XY平面和Z垂直面
        ps_los_rate_g = (dx * dvy - dy * dvx) / r_xy_sq
        r_xy_dot_g = (dx * dvx + dy * dvy) / r_xy
        th_los_rate_g = (r_xy * dvz - dz * r_xy_dot_g) / r_sq

        cth = max(1e-6, math.cos(float(self.theta_e)))
        ay_pn_raw = p.pn_N * th_los_rate_g * self.v_e
        az_pn_raw = -p.pn_N * ps_los_rate_g * self.v_e * cth

        rho_e = self._rho(float(self.e_pos[2]))  # 高度索引2
        amax_ey_avail, amax_ez_avail = self._aero_a_max_e(rho_e, self.v_e)
        ay_pn = float(np.clip(ay_pn_raw, -p.pn_clip_ratio * amax_ey_avail, p.pn_clip_ratio * amax_ey_avail))
        az_pn = float(np.clip(az_pn_raw, -p.pn_clip_ratio * amax_ez_avail, p.pn_clip_ratio * amax_ez_avail))

        ay_res = uy * p.residual_ratio_y * amax_ey_avail
        az_res = uz * p.residual_ratio_z * amax_ez_avail

        ay_cmd_raw = ay_pn + ay_res
        az_cmd_raw = az_pn + az_res
        ay_cmd = float(np.clip(ay_cmd_raw, -amax_ey_avail, amax_ey_avail))
        az_cmd = float(np.clip(az_cmd_raw, -amax_ez_avail, amax_ez_avail))

        sat_y = abs(ay_cmd_raw - ay_cmd) / max(1e-6, p.a_struct_ey)
        sat_z = abs(az_cmd_raw - az_cmd) / max(1e-6, p.a_struct_ez)

        jerk_cost = 0.5 * ((az_cmd - self.prev_a_cmd[0]) ** 2 + (ay_cmd - self.prev_a_cmd[1]) ** 2) / max(1e-6,
                                                                                                          p.a_struct_ez ** 2)
        self.prev_a_cmd = np.array([az_cmd, ay_cmd], dtype=np.float32)

        self.a_ey += p.dt * (ay_cmd - self.a_ey) / p.tau_ey
        self.a_ez += p.dt * (az_cmd - self.a_ez) / p.tau_ez
        self.a_ey = float(np.clip(self.a_ey, -amax_ey_avail, amax_ey_avail))
        self.a_ez = float(np.clip(self.a_ez, -amax_ez_avail, amax_ez_avail))

        n_cmd_e = math.sqrt((self.a_ey / max(1e-6, p.a_struct_ey)) ** 2 + (self.a_ez / max(1e-6, p.a_struct_ez)) ** 2)
        self._update_speed_e(rho_e, n_cmd_e, float(self.theta_e))

        cth_new = max(1e-6, math.cos(float(self.theta_e)))
        # 俯仰受重力影响
        theta_dot = (self.a_ey - g * math.cos(float(self.theta_e))) / max(1e-6, self.v_e)
        psi_dot = -self.a_ez / max(1e-6, self.v_e * cth_new)

        self.theta_e = _clip(float(self.theta_e) + p.dt * theta_dot, -p.theta_e_limit, p.theta_e_limit)
        self.psi_e = _wrap_pi(float(self.psi_e) + p.dt * psi_dot)
        self.e_pos = self.e_pos + p.dt * self.v_e * _dir_from_angles(float(self.theta_e), float(self.psi_e))

        # ===== pursuers with aero-limited PN =====
        pursuer_los_rates = []
        pursuer_closing_rates = []
        ve_vec_current = self.v_e * _dir_from_angles(float(self.theta_e), float(self.psi_e))

        for k in range(2):
            vp = float(self.v_p[k])
            vp_vec = vp * _dir_from_angles(float(self.theta_p[k]), float(self.psi_p[k]))
            dx_p = float(self.e_pos[0] - self.p_pos[k, 0])
            dy_p = float(self.e_pos[1] - self.p_pos[k, 1])
            dz_p = float(self.e_pos[2] - self.p_pos[k, 2])
            dvx_p = float(ve_vec_current[0] - vp_vec[0])
            dvy_p = float(ve_vec_current[1] - vp_vec[1])
            dvz_p = float(ve_vec_current[2] - vp_vec[2])

            r_sq_p = max(dx_p ** 2 + dy_p ** 2 + dz_p ** 2, 1.0)
            r_xy_sq_p = max(dx_p ** 2 + dy_p ** 2, 1.0)
            r_xy_p = math.sqrt(r_xy_sq_p)

            # 水平面和垂直面视线角率
            ps_los_rate_p = (dx_p * dvy_p - dy_p * dvx_p) / r_xy_sq_p
            r_xy_dot_p = (dx_p * dvx_p + dy_p * dvy_p) / r_xy_p
            th_los_rate_p = (r_xy_p * dvz_p - dz_p * r_xy_dot_p) / r_sq_p
            pursuer_los_rates.append(float(math.sqrt(th_los_rate_p ** 2 + ps_los_rate_p ** 2)))

            rel_pos = np.array([dx_p, dy_p, dz_p], dtype=np.float32)
            rel_vel = ve_vec_current - vp_vec
            closing_rate = float(np.dot(rel_pos, rel_vel) / max(1e-6, np.linalg.norm(rel_pos)))
            pursuer_closing_rates.append(closing_rate)

            rho_pk = self._rho(float(self.p_pos[k, 2]))
            amax_py_avail, amax_pz_avail = self._aero_a_max_p(rho_pk, vp)
            ay_p_raw = p.pn_N * th_los_rate_p * vp
            az_p_raw = -p.pn_N * ps_los_rate_p * vp * max(1e-6, math.cos(float(self.theta_p[k])))
            ay_p = float(np.clip(ay_p_raw, -amax_py_avail, amax_py_avail))
            az_p = float(np.clip(az_p_raw, -amax_pz_avail, amax_pz_avail))
            ay_p, az_p = _clip_vector_norm(ay_p, az_p, min(p.a_struct_py, p.a_struct_pz))

            n_cmd_p = math.sqrt((ay_p / max(1e-6, p.a_struct_py)) ** 2 + (az_p / max(1e-6, p.a_struct_pz)) ** 2)
            self._update_speed_p(k, rho_pk, n_cmd_p, difficulty, float(self.theta_p[k]))
            vp_new = float(self.v_p[k])

            # 追踪者俯仰受重力影响
            theta_rate = (ay_p - g * math.cos(float(self.theta_p[k]))) / max(1e-6, vp_new)
            psi_rate = -az_p / max(1e-6, vp_new * max(1e-6, math.cos(float(self.theta_p[k]))))
            self.theta_p[k] = _clip(float(self.theta_p[k]) + p.dt * theta_rate, -p.theta_p_limit, p.theta_p_limit)
            self.psi_p[k] = _wrap_pi(float(self.psi_p[k]) + p.dt * psi_rate)
            self.p_pos[k] = self.p_pos[k] + p.dt * vp_new * _dir_from_angles(float(self.theta_p[k]),
                                                                             float(self.psi_p[k]))

        d_goal = float(np.linalg.norm(self.e_pos - goal))
        d1 = float(np.linalg.norm(self.e_pos - self.p_pos[0]))
        d2 = float(np.linalg.norm(self.e_pos - self.p_pos[1]))
        dmin = min(d1, d2)

        # 判断砸地
        done_crash = bool(self.e_pos[2] < 0.0)
        done_goal = bool(d_goal <= p.goal_r)
        done_caught = bool((d1 <= p.capture_r) or (d2 <= p.capture_r))
        shifted_radius = math.sqrt(float(self.e_pos[0]) ** 2 + float(self.e_pos[1]) ** 2 + float(self.e_pos[2] - p.cruise_h) ** 2)
        done_oob = bool(shifted_radius > p.bound_r)

        self._update_obs(d_goal, d1, d2, difficulty)

        reward = 0.0
        if done_oob:
            reward -= p.R_OOB
        elif done_crash:
            reward -= p.R_CRASH  # 砸地重罚
        elif done_goal:
            reward += p.R_GOAL
        elif done_caught:
            reward -= p.R_CAUGHT
        else:
            reward -= 0.05
            v_e_unit = ve_vec_current / max(self.v_e, 1e-4)
            alignment = float(np.dot(v_e_unit, self.los_g))
            reward += (alignment - 1.0) * p.align_w
            reward += p.progress_w * ((self.prev_d_goal - d_goal) / max(1e-6, self.v_e * p.dt))
            reward -= min(float(np.linalg.norm(self.los_rate_g)), 2.0) * p.los_rate_goal_w
            reward += p.safety_w * ((dmin - self.prev_dmin) / max(1e-6, p.scale))

            if d1 < p.evade_bonus_r:
                reward += p.evade_los_bonus_w * pursuer_los_rates[0]
                if pursuer_closing_rates[0] < 0.0:
                    reward += p.evade_close_bonus_w * (-pursuer_closing_rates[0] / max(1e-6, p.v_p0))
            if d2 < p.evade_bonus_r:
                reward += p.evade_los_bonus_w * pursuer_los_rates[1]
                if pursuer_closing_rates[1] < 0.0:
                    reward += p.evade_close_bonus_w * (-pursuer_closing_rates[1] / max(1e-6, p.v_p0))

            reward -= p.ctrl_cost * (
                        (self.a_ey / max(1e-6, p.a_struct_ey)) ** 2 + (self.a_ez / max(1e-6, p.a_struct_ez)) ** 2)
            reward -= 0.1 * jerk_cost
            reward -= p.aero_sat_cost * (sat_y + sat_z)
            reward -= p.energy_cost * max(0.0, (p.v_e0 - self.v_e) / max(1e-6, p.v_e0))

        self.prev_d_goal = d_goal
        self.prev_dmin = dmin

        extra = {
            'd_goal': d_goal, 'd1': d1, 'd2': d2, 'dmin': dmin,
            'difficulty': float(difficulty),
            'uy': uy, 'uz': uz,
            'ay_pn_raw': float(ay_pn_raw), 'az_pn_raw': float(az_pn_raw),
            'ay_pn': float(ay_pn), 'az_pn': float(az_pn),
            'ay_cmd': float(ay_cmd), 'az_cmd': float(az_cmd),
            'theta_e': float(self.theta_e), 'psi_e': float(self.psi_e),
            'a_ey': float(self.a_ey), 'a_ez': float(self.a_ez),
            'v_e': float(self.v_e),
            'rho_e': float(rho_e),
            'amax_ey_avail': float(amax_ey_avail), 'amax_ez_avail': float(amax_ez_avail),
            'sat_y': float(sat_y), 'sat_z': float(sat_z),
            'v_p1': float(self.v_p[0]), 'v_p2': float(self.v_p[1]),
            'pursuer_los_rate_1': float(pursuer_los_rates[0]), 'pursuer_los_rate_2': float(pursuer_los_rates[1]),
            'pursuer_closing_rate_1': float(pursuer_closing_rates[0]),
            'pursuer_closing_rate_2': float(pursuer_closing_rates[1]),
            'shifted_radius': float(shifted_radius),
            'rel_h': float(self.e_pos[2] - p.cruise_h),
        }
        # 增加 done_crash
        return self.obs.copy(), float(reward), done_goal, done_caught, done_oob, done_crash, extra


class PursuitEvasionEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self, max_episode_steps: int = 2000, difficulty: float = 1.0, eval_mode: bool = False, params=None):
        super().__init__()
        self.max_episode_steps = int(max_episode_steps)
        self.difficulty = float(difficulty)
        self.eval_mode = bool(eval_mode)
        self.params = params if params is not None else PursuitEvasion3DAeroParams()
        self.core = _Core3DAero(self.params)

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(38,), dtype=np.float32)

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
        return obs, {'done_goal': False, 'done_caught': False, 'done_oob': False, 'done_crash': False}

    def step(self, action):
        self._step_count += 1
        act = np.asarray(action, dtype=np.float32).reshape(-1)
        uy = float(act[0]) if act.shape[0] > 0 else 0.0
        uz = float(act[1]) if act.shape[0] > 1 else 0.0

        # 接收 done_crash
        obs, r, done_goal, done_caught, done_oob, done_crash, extra = self.core.step(uy=uy, uz=uz,
                                                                                     difficulty=self.difficulty)

        # 砸地触发 terminated
        terminated = bool(done_goal or done_caught or done_crash)
        time_limit = bool(self._step_count >= self.max_episode_steps)
        truncated = bool(done_oob or (time_limit and not terminated))
        info = {'done_goal': done_goal, 'done_caught': done_caught, 'done_oob': done_oob, 'done_crash': done_crash,
                **extra}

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
