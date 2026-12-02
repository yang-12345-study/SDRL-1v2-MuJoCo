#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
# 单线程确定性设置
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["PYTHONUNBUFFERED"] = "1"

import argparse
import math
from typing import Optional
import gymnasium as gym
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from model1_pursuit_evasion_gym_3d_pure_rl_aero_h2500_aligned import PursuitEvasionEnv as Model1Env
from model2_pursuit_evasion_gym_3d_aero_h2500_aligned import PursuitEvasion3DAeroParams as Model2Params
from model2_pursuit_evasion_gym_3d_aero_h2500_aligned import PursuitEvasionEnv as Model2Env

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except Exception:
    pass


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

def _los_angles_aero(vec: np.ndarray) -> tuple[float, float]:
    x, y, z = float(vec[0]), float(vec[1]), float(vec[2])
    r_xy = math.hypot(x, y)
    theta = math.atan2(z, max(1e-9, r_xy))
    psi = math.atan2(y, x)
    return theta, psi

def _dir_from_angles(theta: float, psi: float) -> np.ndarray:
    cth = math.cos(theta)
    return np.array([cth * math.cos(psi), cth * math.sin(psi), math.sin(theta)], dtype=np.float32)

class FixedCasesAeroWrapper(gym.Wrapper):
    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.current_case: Optional[dict] = None

    def set_case(self, case_row: dict):
        self.current_case = dict(case_row)

    def reset(self, **kwargs):
        case = self.current_case
        reset_seed = int(case["ResetSeed"])
        kwargs.pop("seed", None)
        obs, info = self.env.reset(seed=reset_seed, **kwargs)

        base_env = self.env.unwrapped
        core = base_env.core
        difficulty = float(case["Difficulty"])
        if hasattr(base_env, "set_difficulty"):
            base_env.set_difficulty(difficulty)

        goal = np.array(base_env.params.goal_pos, dtype=np.float32)
        cruise_h = float(getattr(base_env.params, "cruise_h", 2500.0))

        y_e, z_e = float(case["Evader_Y"]), float(case["Evader_Z"])
        y_center, z_center = float(case["Pursuer_YCenter"]), float(case["Pursuer_ZCenter"])
        y_sep, z_sep = float(case["Pursuer_YSep"]), float(case["Pursuer_ZSep"])
        x_p, yaw_offset_deg = float(case["Pursuer_X"]), float(case["YawOffsetDeg"])

        core.e_pos = np.array([0.0, y_e, z_e], dtype=np.float32)
        core.p_pos[0] = np.array([x_p, y_center + y_sep, z_center + z_sep], dtype=np.float32)
        core.p_pos[1] = np.array([x_p, y_center - y_sep, z_center - z_sep], dtype=np.float32)

        _, psi_goal = _los_angles_aero(goal - core.e_pos)
        core.theta_e = 0.0
        core.psi_e = _wrap_pi(psi_goal + math.radians(yaw_offset_deg))

        for k in range(2):
            thp, psp = _los_angles_aero(core.e_pos - core.p_pos[k])
            core.theta_p[k] = _clip(thp, -base_env.params.theta_p_limit, base_env.params.theta_p_limit)
            core.psi_p[k] = _wrap_pi(psp)

        d_goal = float(np.linalg.norm(core.e_pos - goal))
        d1 = float(np.linalg.norm(core.e_pos - core.p_pos[0]))
        d2 = float(np.linalg.norm(core.e_pos - core.p_pos[1]))

        if hasattr(core, "a_ey"): core.a_ey = 0.0
        if hasattr(core, "a_ez"): core.a_ez = 0.0
        if hasattr(core, "prev_a_cmd"): core.prev_a_cmd[:] = 0.0
        if hasattr(core, "prev_d_goal"): core.prev_d_goal = d_goal
        if hasattr(core, "prev_dmin"): core.prev_dmin = min(d1, d2)
        if hasattr(core, "prev_abs_y"): core.prev_abs_y = abs(float(core.e_pos[1]))
        if hasattr(core, "prev_abs_z"): core.prev_abs_z = abs(float(core.e_pos[2] - cruise_h))

        core._update_obs(d_goal, d1, d2, difficulty)
        return core.obs.copy(), info

class WhiteBoxStarterFallback:
    def __init__(self, params, args):
        self.p = params
        self.danger_dmin = float(args.danger_dmin)
        self.danger_los_rate = float(args.danger_los_rate)
        self.danger_heading_rad = math.radians(float(args.danger_heading_deg))
        self.angle_force_m1_rad = math.radians(float(args.angle_force_m1_deg))
        self.enter_goal_err_rad = math.radians(float(args.enter_goal_err_deg))
        self.exit_goal_err_rad = math.radians(float(args.exit_goal_err_deg))
        self.enter_dmin_min = float(args.enter_dmin_min)
        self.exit_dmin_th = float(args.exit_dmin_th)
        self.enter_speed_ratio = float(args.enter_speed_ratio)
        self.exit_speed_ratio = float(args.exit_speed_ratio)
        self.enter_rho_ratio = float(args.enter_rho_ratio)
        self.exit_rho_ratio = float(args.exit_rho_ratio)
        self.enter_amax_ratio = float(args.enter_amax_ratio)
        self.exit_amax_ratio = float(args.exit_amax_ratio)
        self.enter_danger_max = float(args.enter_danger_max)
        self.exit_danger_th = float(args.exit_danger_th)
        self.action_gap_enter = float(args.action_gap_enter)
        self.action_gap_exit = float(args.action_gap_exit)
        self.enter_relh_abs_max = float(args.enter_relh_abs_max)
        self.forward_ratio_enter = float(args.forward_ratio_enter)
        self.ddanger_exit = float(args.ddanger_exit)
        self.ddmin_exit = float(args.ddmin_exit)
        self.min_m2_hold_steps = int(args.min_m2_hold_steps)
        self.starter_window_steps = int(args.starter_window_steps)
        self.enter_confirm_steps = int(args.enter_confirm_steps)
        self.reset()

    def reset(self):
        self.current_expert = 0
        self.current_w_m1 = 1.0  
        self.locked_to_m1 = False
        self.enter_confirm_counter = 0
        self.m2_hold_counter = 0
        self.env_steps = 0
        self.prev_danger, self.prev_dmin = None, None

    def _danger_score(self, core):
        goal = np.array(self.p.goal_pos, dtype=np.float32)
        d1 = float(np.linalg.norm(core.e_pos - core.p_pos[0]))
        d2 = float(np.linalg.norm(core.e_pos - core.p_pos[1]))
        dmin = min(d1, d2)
        idx_min = 0 if d1 <= d2 else 1
        th_goal, ps_goal = _los_angles_aero(goal - core.e_pos)
        th_min, ps_min = _los_angles_aero(core.p_pos[idx_min] - core.e_pos)

        th_err_goal = abs(_wrap_pi(th_goal - float(core.theta_e)))
        ps_err_goal = abs(_wrap_pi(ps_goal - float(core.psi_e)))
        th_err_min = abs(_wrap_pi(th_min - float(core.theta_e)))
        ps_err_min = abs(_wrap_pi(ps_min - float(core.psi_e)))

        los_rate_max = max(float(np.linalg.norm(core.los_rate_1)), float(np.linalg.norm(core.los_rate_2)))

        danger_dist = float(np.clip((self.danger_dmin - dmin) / max(1e-6, self.danger_dmin), 0.0, 1.0))
        danger_los = float(np.clip(los_rate_max / max(1e-6, self.danger_los_rate), 0.0, 2.0) / 2.0)
        danger_heading = float(np.clip(max(th_err_goal, ps_err_goal) / max(1e-6, self.danger_heading_rad), 0.0, 2.0) / 2.0)
        danger_threat = float(np.clip(max(th_err_min, ps_err_min) / math.pi, 0.0, 1.0))
        score = float(np.clip(0.48 * danger_dist + 0.27 * danger_los + 0.15 * danger_heading + 0.10 * danger_threat, 0.0, 1.0))
        return score, {"dmin": dmin, "goal_err_max": max(th_err_goal, ps_err_goal)}

    def _aero_state(self, core):
        v_e = float(getattr(core, "v_e", self.p.v_e0))
        rho_e = float(core._rho(float(core.e_pos[2])))
        amax_ey_avail, amax_ez_avail = core._aero_a_max_e(rho_e, v_e)
        return {
            "speed_ratio": float(v_e / max(1e-6, self.p.v_e0)),
            "rho_ratio": float(rho_e / max(1e-6, self.p.rho0)),
            "amax_ey_ratio": float(amax_ey_avail / max(1e-6, self.p.a_struct_ey)),
            "amax_ez_ratio": float(amax_ez_avail / max(1e-6, self.p.a_struct_ez)),
            "rel_h": float((float(core.e_pos[2]) - self.p.cruise_h) / self.p.scale),
        }

    def choose(self, core, action_gap: float):
        danger, detail = self._danger_score(core)
        aero = self._aero_state(core)
        
        goal = np.array(self.p.goal_pos, dtype=np.float32)
        rel = goal - core.e_pos
        dist = float(np.linalg.norm(rel))
        forward_ratio = float(np.dot(float(getattr(core, "v_e", self.p.v_e0)) * _dir_from_angles(float(core.theta_e), float(core.psi_e)), rel / max(dist, 1e-6)) / max(1e-6, float(getattr(core, "v_e", self.p.v_e0))))

        ddanger = 0.0 if self.prev_danger is None else danger - self.prev_danger
        ddmin = 0.0 if self.prev_dmin is None else detail["dmin"] - self.prev_dmin
        self.prev_danger, self.prev_dmin = danger, detail["dmin"]

        hard_force_m1 = (
            (detail["goal_err_max"] >= self.angle_force_m1_rad and danger >= 0.30)
            or danger >= 0.52 or detail["dmin"] <= 0.82 * self.danger_dmin
        )

        starter_m2_ready = (
            self.env_steps <= self.starter_window_steps and danger <= self.enter_danger_max
            and detail["goal_err_max"] <= self.enter_goal_err_rad and detail["dmin"] >= self.enter_dmin_min
            and action_gap <= self.action_gap_enter and aero["speed_ratio"] >= self.enter_speed_ratio
            and aero["rho_ratio"] >= self.enter_rho_ratio and min(aero["amax_ey_ratio"], aero["amax_ez_ratio"]) >= self.enter_amax_ratio
            and abs(aero["rel_h"]) <= self.enter_relh_abs_max and forward_ratio >= self.forward_ratio_enter
        )

        m2_exit = (
            danger >= self.exit_danger_th or detail["goal_err_max"] >= self.exit_goal_err_rad
            or detail["dmin"] <= self.exit_dmin_th or action_gap >= self.action_gap_exit
            or aero["speed_ratio"] <= self.exit_speed_ratio or aero["rho_ratio"] <= self.exit_rho_ratio
            or min(aero["amax_ey_ratio"], aero["amax_ez_ratio"]) <= self.exit_amax_ratio
            or ddanger >= self.ddanger_exit or ddmin <= self.ddmin_exit
        )

        requested = self.current_expert
        if hard_force_m1: requested = 0
        elif self.locked_to_m1: requested = 0
        elif self.current_expert == 0:
            self.enter_confirm_counter = self.enter_confirm_counter + 1 if starter_m2_ready else 0
            if self.enter_confirm_counter >= self.enter_confirm_steps: requested = 1
        else:
            requested = 0 if m2_exit else 1

        effective = requested
        if self.current_expert == 1 and self.m2_hold_counter > 0 and requested == 0 and not hard_force_m1:
            effective = 1
            self.m2_hold_counter -= 1
        elif self.current_expert == 1 and self.m2_hold_counter > 0:
            self.m2_hold_counter -= 1

        if effective != self.current_expert:
            self.current_expert = int(effective)
            if effective == 1:
                self.m2_hold_counter = self.min_m2_hold_steps
                self.enter_confirm_counter = 0
            else:
                self.locked_to_m1 = True
                self.enter_confirm_counter = 0

        return {"effective_expert": int(self.current_expert)}

class WhiteBoxPolicyRunner:
    def __init__(self, args):
        self.args = args
        self.base_env = Model1Env(difficulty=1.0, eval_mode=True)
        if hasattr(self.base_env, "set_goal_r"):
            self.base_env.set_goal_r(args.goal_r)
        self.env = FixedCasesAeroWrapper(self.base_env)
        self.venv = DummyVecEnv([lambda: self.env])

        dummy1 = DummyVecEnv([lambda: Model1Env(difficulty=1.0, eval_mode=True)])
        self.vn1 = VecNormalize.load(args.m1_vec, dummy1)
        self.vn1.training, self.vn1.norm_reward = False, False
        subpolicy_device = getattr(args, "subpolicy_device", "cpu")
        self.model1 = load_expert_policy(args.m1_path, device=subpolicy_device)

        dummy2 = DummyVecEnv([lambda: Model2Env(difficulty=1.0, eval_mode=True)])
        self.vn2 = VecNormalize.load(args.m2_vec, dummy2)
        self.vn2.training, self.vn2.norm_reward = False, False
        self.model2 = load_expert_policy(args.m2_path, device=subpolicy_device)

        self.m1_params = self.base_env.params
        self.m2_params = Model2Params()
        self.controller = WhiteBoxStarterFallback(self.m1_params, args)

    def get_actions(self, obs_raw, core):
        obs_in1 = self.vn1.normalize_obs(np.asarray([obs_raw], dtype=np.float32))[0]
        a1_raw, _ = self.model1.predict(obs_in1, deterministic=True)
        a1 = np.clip(np.asarray(a1_raw, dtype=np.float32).reshape(-1), -1.0, 1.0)
        a1 = np.pad(a1, (0, max(0, 2 - len(a1))), 'constant')[:2]

        obs_in2 = self.vn2.normalize_obs(np.asarray([obs_raw], dtype=np.float32))[0]
        a2_raw, _ = self.model2.predict(obs_in2, deterministic=True)
        a2_raw = np.clip(np.asarray(a2_raw, dtype=np.float32).reshape(-1), -1.0, 1.0)
        uy_res, uz_res = (a2_raw[0] if len(a2_raw)>0 else 0.0), (a2_raw[1] if len(a2_raw)>1 else 0.0)

        v_e = float(getattr(core, "v_e", self.m2_params.v_e0))
        ve_vec = v_e * _dir_from_angles(float(core.theta_e), float(core.psi_e))
        dx, dy, dz = float(self.m2_params.goal_pos[0] - core.e_pos[0]), float(self.m2_params.goal_pos[1] - core.e_pos[1]), float(self.m2_params.goal_pos[2] - core.e_pos[2])
        dvx, dvy, dvz = -float(ve_vec[0]), -float(ve_vec[1]), -float(ve_vec[2])

        r_sq = max(dx**2 + dy**2 + dz**2, 1.0)
        r_xy_sq = max(dx**2 + dy**2, 1.0)
        ps_los_rate_g = (dx * dvy - dy * dvx) / r_xy_sq
        th_los_rate_g = (math.sqrt(r_xy_sq) * dvz - dz * ((dx * dvx + dy * dvy) / max(math.sqrt(r_xy_sq), 1e-6))) / r_sq

        cth = max(1e-6, math.cos(float(core.theta_e)))
        rho_e = core._rho(float(core.e_pos[2]))
        amax_ey_avail, amax_ez_avail = core._aero_a_max_e(rho_e, v_e)

        ay_pn = np.clip(self.m2_params.pn_N * th_los_rate_g * v_e, -self.m2_params.pn_clip_ratio * amax_ey_avail, self.m2_params.pn_clip_ratio * amax_ey_avail)
        az_pn = np.clip(-self.m2_params.pn_N * ps_los_rate_g * v_e * cth, -self.m2_params.pn_clip_ratio * amax_ez_avail, self.m2_params.pn_clip_ratio * amax_ez_avail)

        ay_cmd = np.clip(ay_pn + uy_res * self.m2_params.residual_ratio_y * amax_ey_avail, -amax_ey_avail, amax_ey_avail)
        az_cmd = np.clip(az_pn + uz_res * self.m2_params.residual_ratio_z * amax_ez_avail, -amax_ez_avail, amax_ez_avail)

        a2 = np.array([np.clip(ay_cmd / max(1e-6, self.m1_params.a_struct_ey), -1.0, 1.0), np.clip(az_cmd / max(1e-6, self.m1_params.a_struct_ez), -1.0, 1.0)], dtype=np.float32)
        return a1, a2, float(np.linalg.norm(a1 - a2))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases-csv", type=str, default="final_test_cases_current3d_fixed.csv")
    parser.add_argument("--goal-r", type=float, default=20.0)
    parser.add_argument("--m1-path", type=str, required=True)
    parser.add_argument("--m1-vec", type=str, required=True)
    parser.add_argument("--m2-path", type=str, required=True)
    parser.add_argument("--m2-vec", type=str, required=True)
    parser.add_argument("--tag", type=str, default="")
    
    # 白盒参数
    parser.add_argument("--blend-rate", type=float, default=0.25)
    parser.add_argument("--starter-window-steps", type=int, default=220)
    parser.add_argument("--enter-confirm-steps", type=int, default=2)
    parser.add_argument("--enter-goal-err-deg", type=float, default=24.0)
    parser.add_argument("--exit-goal-err-deg", type=float, default=28.0)
    parser.add_argument("--enter-dmin-min", type=float, default=1800.0)
    parser.add_argument("--exit-dmin-th", type=float, default=1500.0)
    parser.add_argument("--enter-speed-ratio", type=float, default=0.88)
    parser.add_argument("--exit-speed-ratio", type=float, default=0.82)
    parser.add_argument("--enter-rho-ratio", type=float, default=0.50)
    parser.add_argument("--exit-rho-ratio", type=float, default=0.45)
    parser.add_argument("--enter-amax-ratio", type=float, default=0.50)
    parser.add_argument("--exit-amax-ratio", type=float, default=0.42)
    parser.add_argument("--enter-danger-max", type=float, default=0.26)
    parser.add_argument("--exit-danger-th", type=float, default=0.30)
    parser.add_argument("--action-gap-enter", type=float, default=0.30)
    parser.add_argument("--action-gap-exit", type=float, default=0.42)
    parser.add_argument("--enter-relh-abs-max", type=float, default=1.40)
    parser.add_argument("--forward-ratio-enter", type=float, default=0.84)
    parser.add_argument("--ddanger-exit", type=float, default=0.03)
    parser.add_argument("--ddmin-exit", type=float, default=-120.0)
    parser.add_argument("--min-m2-hold-steps", type=int, default=8)
    parser.add_argument("--angle-force-m1-deg", type=float, default=55.0)
    parser.add_argument("--danger-dmin", type=float, default=1500.0)
    parser.add_argument("--danger-los-rate", type=float, default=0.08)
    parser.add_argument("--danger-heading-deg", type=float, default=35.0)
    parser.add_argument("--out-csv", type=str, default="", help="optional per-case diagnostics csv")
    args = parser.parse_args()

    cases_df = pd.read_csv(args.cases_csv)
    wb = WhiteBoxPolicyRunner(args)
    env, venv = wb.env, wb.venv

    yaw_values = sorted(int(x) for x in cases_df["YawOffsetDeg"].unique())
    goal_by_yaw = {yaw: 0 for yaw in yaw_values}
    total_by_yaw = {yaw: 0 for yaw in yaw_values}

    cases_df = cases_df.sort_values(["YawOffsetDeg", "Episode", "CaseID"])
    total_goal = 0
    diag_rows = []

    for _, row in cases_df.iterrows():
        yaw = int(row["YawOffsetDeg"])
        total_by_yaw[yaw] += 1

        env.set_case(row.to_dict())
        obs = venv.reset()
        wb.controller.reset()
        wb.controller.current_w_m1 = 1.0 if wb.controller.current_expert == 0 else 0.0 
        done = False
        steps = 0
        m1_hard_steps = 0
        m2_hard_steps = 0
        blend_steps = 0
        m2_weight_sum = 0.0
        switch_count = 0
        prev_expert = wb.controller.current_expert
        max_gap = 0.0
        min_gap = float("inf")
        final_info = {}
        
        while not done:
            core = env.unwrapped.core
            a1, a2, gap = wb.get_actions(core.obs.copy(), core)
            decision = wb.controller.choose(core, gap)
            if int(decision["effective_expert"]) != int(prev_expert):
                switch_count += 1
                prev_expert = int(decision["effective_expert"])
            
            target_w = 1.0 if decision["effective_expert"] == 0 else 0.0
            if wb.controller.current_w_m1 < target_w:
                wb.controller.current_w_m1 = min(target_w, wb.controller.current_w_m1 + args.blend_rate)
            elif wb.controller.current_w_m1 > target_w:
                wb.controller.current_w_m1 = max(target_w, wb.controller.current_w_m1 - args.blend_rate)
                
            chosen_action = wb.controller.current_w_m1 * a1 + (1.0 - wb.controller.current_w_m1) * a2
            m2_weight = 1.0 - float(wb.controller.current_w_m1)
            m2_weight_sum += m2_weight
            if m2_weight <= 1e-6:
                m1_hard_steps += 1
            elif m2_weight >= 1.0 - 1e-6:
                m2_hard_steps += 1
            else:
                blend_steps += 1
            max_gap = max(max_gap, float(gap))
            min_gap = min(min_gap, float(gap))
            obs, _, done_array, infos = venv.step(np.asarray([chosen_action], dtype=np.float32))
            
            wb.controller.env_steps += 1
            steps += 1
            if done_array[0]:
                info = infos[0]
                final_info = dict(info)
                if info.get("done_goal", False):
                    goal_by_yaw[yaw] += 1
                    total_goal += 1
                done = True

        if args.out_csv:
            core = env.unwrapped.core
            goal = np.asarray(env.unwrapped.params.goal_pos, dtype=np.float32)
            d_goal = float(np.linalg.norm(core.e_pos - goal))
            d1 = float(np.linalg.norm(core.e_pos - core.p_pos[0]))
            d2 = float(np.linalg.norm(core.e_pos - core.p_pos[1]))
            if final_info.get("done_goal", False):
                reason = "goal"
            elif final_info.get("done_caught", False):
                reason = "caught"
            elif final_info.get("done_crash", False):
                reason = "crash"
            elif final_info.get("done_oob", False):
                reason = "oob"
            elif final_info.get("done_timeout", False) or final_info.get("TimeLimit.truncated", False):
                reason = "timeout"
            else:
                reason = "other"
            diag_rows.append({
                "CaseID": int(row["CaseID"]),
                "YawOffsetDeg": yaw,
                "Episode": int(row["Episode"]),
                "ResetSeed": int(row["ResetSeed"]),
                "Difficulty": float(row["Difficulty"]),
                "success": int(reason == "goal"),
                "reason": reason,
                "steps": int(steps),
                "switch_count": int(switch_count),
                "m1_hard_steps": int(m1_hard_steps),
                "m2_hard_steps": int(m2_hard_steps),
                "blend_steps": int(blend_steps),
                "m2_weight_mean": float(m2_weight_sum / max(1, steps)),
                "gap_min": float(min_gap if np.isfinite(min_gap) else 0.0),
                "gap_max": float(max_gap),
                "d_goal_final": d_goal,
                "dmin_final": float(min(d1, d2)),
                "x_final": float(core.e_pos[0]),
                "y_final": float(core.e_pos[1]),
                "z_final": float(core.e_pos[2]),
            })

    parts = ["[RESULT] mode=whitebox"]
    if args.tag: parts.append(f"step={args.tag}")

    for yaw in yaw_values:
        rate = 100.0 * goal_by_yaw[yaw] / max(1, total_by_yaw[yaw])
        parts.append(f"yaw{yaw}={rate:.1f}%")

    mean_rate = 100.0 * total_goal / max(1, len(cases_df))
    parts.append(f"avg={mean_rate:.2f}%")
    parts.append(f"total_cases={len(cases_df)}")
    print(" ".join(parts))
    if args.out_csv:
        pd.DataFrame(diag_rows).to_csv(args.out_csv, index=False)
        print(f"[DIAG] wrote {args.out_csv}")

if __name__ == "__main__":
    main()
