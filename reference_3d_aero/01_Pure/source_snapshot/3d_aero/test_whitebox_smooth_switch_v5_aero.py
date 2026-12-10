#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_whitebox_smooth_switch_v5_aero.py

对应 Smooth-Switch V5 的白盒测试脚本。

核心：
1. 不用 PPO，直接用规则控制 alpha。
2. 不读 CSV 里的 YawOffsetDeg 做控制；YawOffsetDeg 只用于 fixed case 场景构造和分组统计。
3. 控制器每一步从当前状态在线估计 yaw_err = |psi_e - psi_goal_los|。
4. 执行动作形式与 Smooth-Switch V5 对齐：
   action = (1-alpha) * a1 + alpha * a2
   或 z-only 融合。
5. 复用 test_minimal_whitebox01.py 中已经验证过的 WhiteBoxPolicyRunner.get_actions，
   避免重复实现 model2 PN+residual 映射。

动作档位：
    0: M1
    1: both alpha=0.03
    2: both alpha=0.05
    3: both alpha=0.10
    4: z-only alpha=0.05
    5: z-only alpha=0.10
    6: M2 request

推荐：
python test_whitebox_smooth_switch_v5_aero.py \
  --cases-csv final_test_cases_current3d_fixed.csv \
  --m1-path model1.zip --m1-vec model1.pkl \
  --m2-path model2.zip --m2-vec model2.pkl \
  --goal-r 20 \
  --policy dynamic_table
"""

from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["PYTHONUNBUFFERED"] = "1"

import argparse
import math
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from test_minimal_whitebox01 import WhiteBoxPolicyRunner

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except Exception:
    pass


def _wrap_pi(x: float) -> float:
    return (x + math.pi) % (2.0 * math.pi) - math.pi


def _los_angles_aero(vec: np.ndarray) -> Tuple[float, float]:
    x, y, z = float(vec[0]), float(vec[1]), float(vec[2])
    r_xy = math.hypot(x, y)
    return math.atan2(z, max(1e-9, r_xy)), math.atan2(y, x)


def _dir_from_angles(theta: float, psi: float) -> np.ndarray:
    cth = math.cos(theta)
    return np.array([cth * math.cos(psi), cth * math.sin(psi), math.sin(theta)], dtype=np.float32)


def _mean(xs: List[float]) -> float:
    return float(np.mean(xs)) if xs else 0.0


def make_wb_args(args) -> SimpleNamespace:
    # 这些字段是为了兼容你已有 test_minimal_whitebox01.py 里的 WhiteBoxPolicyRunner。
    return SimpleNamespace(
        cases_csv=args.cases_csv,
        goal_r=float(args.goal_r),
        m1_path=args.m1_path,
        m1_vec=args.m1_vec,
        m2_path=args.m2_path,
        m2_vec=args.m2_vec,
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


class WhiteBoxSmoothSwitchV5:
    ACTION_TABLE = {
        0: ("m1", 0.00),
        1: ("both", 0.03),
        2: ("both", 0.05),
        3: ("both", 0.10),
        4: ("z_only", 0.05),
        5: ("z_only", 0.10),
        6: ("m2", 1.00),
    }

    def __init__(self, args):
        self.args = args
        self.wb = WhiteBoxPolicyRunner(make_wb_args(args))
        self.env = self.wb.env
        self.venv = self.wb.venv
        self.params = self.env.unwrapped.params

        self.current_alpha = 0.0
        self.current_mode = "m1"
        self.last_request = 0
        self.initial_yaw_est_deg = 0.0
        self.fixed_initial_request = 0

        self.ep_switches = 0
        self.ep_low_steps = 0
        self.ep_forced_m1 = 0
        self.ep_alpha_sum = 0.0
        self.ep_blend_steps = 0
        self.ep_m1_steps = 0
        self.ep_m2_steps = 0
        self.ep_action_counts = np.zeros(7, dtype=np.int64)

    def reset_episode(self):
        self.current_alpha = 0.0
        self.current_mode = "m1"
        self.last_request = 0

        self.ep_switches = 0
        self.ep_low_steps = 0
        self.ep_forced_m1 = 0
        self.ep_alpha_sum = 0.0
        self.ep_blend_steps = 0
        self.ep_m1_steps = 0
        self.ep_m2_steps = 0
        self.ep_action_counts[:] = 0

        core = self.env.unwrapped.core
        m = self.metrics(core, action_gap=0.0)
        self.initial_yaw_est_deg = float(m["yaw_err_deg"])
        self.fixed_initial_request = self.table_action_from_yaw(self.initial_yaw_est_deg)

    def _rho(self, core, z: float) -> float:
        if hasattr(core, "_rho"):
            return float(core._rho(float(z)))
        return 1.0

    def _amax_ratio(self, core, rho: float, v_e: float) -> float:
        if hasattr(core, "_aero_a_max_e"):
            try:
                aey, aez = core._aero_a_max_e(rho, v_e)
                aey0 = float(getattr(self.params, "a_struct_ey", max(1e-6, aey)))
                aez0 = float(getattr(self.params, "a_struct_ez", max(1e-6, aez)))
                return float(min(aey / max(1e-6, aey0), aez / max(1e-6, aez0)))
            except Exception:
                return 1.0
        return 1.0

    def get_actions(self, core):
        raw_obs = core.obs.copy()
        a1, a2, gap = self.wb.get_actions(raw_obs, core)
        a1 = np.clip(np.asarray(a1, dtype=np.float32).reshape(-1)[:2], -1.0, 1.0)
        a2 = np.clip(np.asarray(a2, dtype=np.float32).reshape(-1)[:2], -1.0, 1.0)
        return a1, a2, float(gap)

    def metrics(self, core, action_gap: Optional[float] = None) -> Dict[str, float]:
        goal = np.asarray(self.params.goal_pos, dtype=np.float32)
        e_pos = np.asarray(core.e_pos, dtype=np.float32)

        d_goal_vec = goal - e_pos
        d_goal = float(np.linalg.norm(d_goal_vec))

        p0 = np.asarray(core.p_pos[0], dtype=np.float32)
        p1 = np.asarray(core.p_pos[1], dtype=np.float32)
        d1 = float(np.linalg.norm(e_pos - p0))
        d2 = float(np.linalg.norm(e_pos - p1))
        dmin = min(d1, d2)
        pmin = p0 if d1 <= d2 else p1

        th_goal, ps_goal = _los_angles_aero(d_goal_vec)
        th_min, ps_min = _los_angles_aero(pmin - e_pos)

        theta_e = float(core.theta_e)
        psi_e = float(core.psi_e)

        goal_err = max(abs(_wrap_pi(th_goal - theta_e)), abs(_wrap_pi(ps_goal - psi_e)))
        yaw_err = abs(_wrap_pi(ps_goal - psi_e))
        threat_err = max(abs(_wrap_pi(th_min - theta_e)), abs(_wrap_pi(ps_min - psi_e)))

        los_rate_1 = float(np.linalg.norm(getattr(core, "los_rate_1", np.zeros(3))))
        los_rate_2 = float(np.linalg.norm(getattr(core, "los_rate_2", np.zeros(3))))
        los_rate_max = max(los_rate_1, los_rate_2)

        danger_dist = float(np.clip((float(self.args.danger_dmin) - dmin) / max(1e-6, float(self.args.danger_dmin)), 0.0, 1.0))
        danger_los = float(np.clip(los_rate_max / max(1e-6, float(self.args.danger_los_rate)), 0.0, 2.0) / 2.0)
        danger_goal = float(np.clip(goal_err / max(1e-6, math.radians(float(self.args.danger_heading_deg))), 0.0, 2.0) / 2.0)
        danger_threat = float(np.clip(threat_err / math.pi, 0.0, 1.0))
        danger = float(np.clip(0.48 * danger_dist + 0.27 * danger_los + 0.15 * danger_goal + 0.10 * danger_threat, 0.0, 1.0))

        v_e = float(getattr(core, "v_e", getattr(self.params, "v_e0", 150.0)))
        v_e0 = float(getattr(self.params, "v_e0", max(1.0, v_e)))
        speed_ratio = v_e / max(1e-6, v_e0)

        rho = self._rho(core, float(e_pos[2]))
        rho_ref = self._rho(core, float(getattr(self.params, "cruise_h", 2500.0)))
        rho_ratio = rho / max(1e-6, rho_ref)
        amax_ratio = self._amax_ratio(core, rho, v_e)

        ev_dir = _dir_from_angles(theta_e, psi_e)
        forward_ratio = float(np.dot(v_e * ev_dir, d_goal_vec / max(1e-6, d_goal)) / max(1e-6, v_e))

        cruise_h = float(getattr(self.params, "cruise_h", 2500.0))
        scale = float(getattr(self.params, "scale", 1000.0))
        rel_h = float((float(e_pos[2]) - cruise_h) / max(1e-6, scale))

        if action_gap is None:
            _, _, action_gap = self.get_actions(core)

        return {
            "d_goal": d_goal,
            "d1": d1,
            "d2": d2,
            "dmin": dmin,
            "goal_err": goal_err,
            "goal_err_deg": math.degrees(goal_err),
            "yaw_err": yaw_err,
            "yaw_err_deg": math.degrees(yaw_err),
            "los_rate_max": los_rate_max,
            "danger": danger,
            "speed_ratio": speed_ratio,
            "rho_ratio": rho_ratio,
            "amax_ratio": amax_ratio,
            "forward_ratio": forward_ratio,
            "rel_h": rel_h,
            "action_gap": float(action_gap),
        }

    @staticmethod
    def table_action_from_yaw(yaw_deg: float) -> int:
        # 原 85.5 静态表的“在线 yaw 估计版本”
        yaw = int(round(float(yaw_deg) / 10.0) * 10)

        if yaw == 0:
            return 2      # both 0.05
        if yaw == 10:
            return 3      # both 0.10
        if yaw == 20:
            return 0
        if yaw == 30:
            return 3
        if yaw == 40:
            return 0
        if yaw == 50:
            return 0
        if yaw == 60:
            return 3
        if yaw == 70:
            return 2
        if yaw == 80:
            return 0
        if yaw >= 90:
            return 3
        return 0

    def conservative_action(self, m: Dict[str, float]) -> int:
        # 更保守的动态规则：默认 M1，只有安全且误差较大时给小 alpha。
        if m["danger"] >= self.args.safe_back:
            return 0
        if m["action_gap"] >= self.args.action_gap_soft:
            return 0
        if m["dmin"] <= self.args.enter_dmin_min:
            return 0
        if m["rho_ratio"] <= self.args.rho_ratio_min or m["amax_ratio"] <= self.args.amax_ratio_min:
            return 0

        yaw = m["yaw_err_deg"]
        gerr = m["goal_err_deg"]

        if yaw >= 80.0:
            return 5 if gerr >= 18.0 else 4
        if yaw >= 60.0:
            return 4 if gerr >= 15.0 else 2
        if yaw >= 30.0:
            return 2 if gerr >= 18.0 else 1
        if gerr >= 22.0:
            return 1
        return 0

    def choose_request(self, m: Dict[str, float]) -> int:
        if self.args.policy == "initial_table":
            return int(self.fixed_initial_request)
        if self.args.policy == "dynamic_table":
            return int(self.table_action_from_yaw(m["yaw_err_deg"]))
        if self.args.policy == "conservative":
            return int(self.conservative_action(m))
        if self.args.policy == "m1":
            return 0
        raise ValueError(f"Unknown policy: {self.args.policy}")

    def safety_cap(self, m: Dict[str, float], request_idx: int) -> Tuple[float, bool]:
        cap = float(self.args.alpha_max)
        forced_m1 = False

        if request_idx == 6:
            cap = min(cap, float(self.args.pure_m2_cap))

        # hard gates
        if m["danger"] >= float(self.args.hard_danger):
            return 0.0, True
        if m["dmin"] <= float(self.args.hard_dmin):
            return 0.0, True
        if m["action_gap"] >= float(self.args.action_gap_hard):
            return 0.0, True
        if m["rho_ratio"] <= float(self.args.rho_ratio_min):
            return 0.0, True
        if m["amax_ratio"] <= float(self.args.amax_ratio_min):
            return 0.0, True

        # soft gates
        if m["danger"] >= float(self.args.safe_back):
            cap = min(cap, float(self.args.alpha_soft_cap))
        if m["action_gap"] >= float(self.args.action_gap_soft):
            cap = min(cap, float(self.args.alpha_soft_cap))
        if abs(m["rel_h"]) >= float(self.args.rel_h_soft):
            cap = min(cap, float(self.args.alpha_soft_cap))

        if m["goal_err_deg"] <= float(self.args.low_goal_err_deg) and m["yaw_err_deg"] <= float(self.args.low_yaw_err_deg):
            cap = min(cap, float(self.args.alpha_low_err_cap))

        return float(max(0.0, cap)), forced_m1

    def update_alpha(self, target_alpha: float):
        target_alpha = float(np.clip(target_alpha, 0.0, 1.0))
        if target_alpha > self.current_alpha:
            self.current_alpha += min(float(self.args.alpha_up_rate), target_alpha - self.current_alpha)
        else:
            self.current_alpha -= min(float(self.args.alpha_down_rate), self.current_alpha - target_alpha)
        self.current_alpha = float(np.clip(self.current_alpha, 0.0, 1.0))

    def fuse_action(self, mode: str, alpha: float, a1: np.ndarray, a2: np.ndarray) -> np.ndarray:
        a1 = np.asarray(a1, dtype=np.float32).reshape(2)
        a2 = np.asarray(a2, dtype=np.float32).reshape(2)
        alpha = float(np.clip(alpha, 0.0, 1.0))

        if alpha <= 1e-8 or mode == "m1":
            return np.clip(a1, -1.0, 1.0).astype(np.float32)

        if mode == "z_only":
            out = a1.copy()
            out[1] = (1.0 - alpha) * a1[1] + alpha * a2[1]
            return np.clip(out, -1.0, 1.0).astype(np.float32)

        out = (1.0 - alpha) * a1 + alpha * a2
        return np.clip(out, -1.0, 1.0).astype(np.float32)

    def act(self) -> np.ndarray:
        core = self.env.unwrapped.core
        a1, a2, gap = self.get_actions(core)
        m = self.metrics(core, action_gap=gap)

        request_idx = self.choose_request(m)
        request_mode, request_alpha = self.ACTION_TABLE[request_idx]

        if request_idx != self.last_request:
            self.ep_switches += 1
        self.last_request = request_idx

        cap, forced_m1 = self.safety_cap(m, request_idx)
        target_alpha = min(float(request_alpha), float(cap))

        if forced_m1 or request_idx == 0:
            target_alpha = 0.0
            if forced_m1:
                self.ep_forced_m1 += 1

        self.update_alpha(target_alpha)
        self.current_mode = request_mode if self.current_alpha > 1e-8 else "m1"

        action = self.fuse_action(self.current_mode, self.current_alpha, a1, a2)

        self.ep_low_steps += 1
        self.ep_alpha_sum += float(self.current_alpha)
        self.ep_action_counts[request_idx] += 1

        if self.current_alpha <= 1e-8:
            self.ep_m1_steps += 1
        elif self.current_alpha >= 0.999:
            self.ep_m2_steps += 1
        else:
            self.ep_blend_steps += 1

        return action


def load_cases(cases_csv: str, angles: str = "") -> pd.DataFrame:
    df = pd.read_csv(cases_csv)
    if angles.strip():
        keep = {int(x.strip()) for x in angles.split(",") if x.strip()}
        df = df[df["YawOffsetDeg"].astype(int).isin(keep)].copy()
    return df.sort_values(["YawOffsetDeg", "Episode", "CaseID"]).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description="WhiteBox Smooth-Switch V5 Aero benchmark.")

    parser.add_argument("--cases-csv", default="final_test_cases_current3d_fixed.csv")
    parser.add_argument("--angles", default="")
    parser.add_argument("--goal-r", type=float, default=20.0)
    parser.add_argument("--m1-path", required=True)
    parser.add_argument("--m1-vec", required=True)
    parser.add_argument("--m2-path", required=True)
    parser.add_argument("--m2-vec", required=True)

    parser.add_argument("--policy", choices=["initial_table", "dynamic_table", "conservative", "m1"], default="dynamic_table")

    parser.add_argument("--danger-dmin", type=float, default=1500.0)
    parser.add_argument("--danger-los-rate", type=float, default=0.08)
    parser.add_argument("--danger-heading-deg", type=float, default=35.0)
    parser.add_argument("--safe-back", type=float, default=0.28)
    parser.add_argument("--hard-danger", type=float, default=0.58)
    parser.add_argument("--hard-dmin", type=float, default=850.0)

    parser.add_argument("--alpha-max", type=float, default=0.12)
    parser.add_argument("--pure-m2-cap", type=float, default=0.20)
    parser.add_argument("--alpha-soft-cap", type=float, default=0.03)
    parser.add_argument("--alpha-low-err-cap", type=float, default=0.03)
    parser.add_argument("--alpha-up-rate", type=float, default=0.02)
    parser.add_argument("--alpha-down-rate", type=float, default=0.12)

    parser.add_argument("--action-gap-soft", type=float, default=0.45)
    parser.add_argument("--action-gap-hard", type=float, default=0.85)
    parser.add_argument("--rho-ratio-min", type=float, default=0.55)
    parser.add_argument("--amax-ratio-min", type=float, default=0.45)
    parser.add_argument("--rel-h-soft", type=float, default=1.60)
    parser.add_argument("--low-goal-err-deg", type=float, default=8.0)
    parser.add_argument("--low-yaw-err-deg", type=float, default=8.0)

    parser.add_argument("--enter-dmin-min", type=float, default=1800.0)

    parser.add_argument("--out-csv", default="")
    args = parser.parse_args()

    cases_df = load_cases(args.cases_csv, args.angles)

    runner = WhiteBoxSmoothSwitchV5(args)
    env = runner.env
    venv = runner.venv

    yaw_values = sorted(int(x) for x in cases_df["YawOffsetDeg"].unique())
    rows = []
    total_goal = 0

    print("\n" + "=" * 215, flush=True)
    print(f" Aero H2500 WhiteBox Smooth-Switch V5 Benchmark | policy={args.policy}", flush=True)
    print(
        f"{'Yaw':>5} | {'Goal':>7} | {'Caught':>7} | {'Crash':>7} | {'OOB':>7} | {'Timeout':>7} | "
        f"{'LowStep':>8} | {'MeanSw':>7} | {'MeanAlpha':>9} | {'Blend':>7} | {'Forced':>7} | {'YawEst':>7} | "
        f"{'a0M1':>7} | {'a1b03':>7} | {'a2b05':>7} | {'a3b10':>7} | {'a4z05':>7} | {'a5z10':>7} | {'a6M2':>7}",
        flush=True,
    )
    print("-" * 215, flush=True)

    for yaw in yaw_values:
        yaw_df = cases_df[cases_df["YawOffsetDeg"].astype(int) == int(yaw)].copy()

        goal = caught = crash = oob = timeout = 0
        low_steps: List[float] = []
        switches: List[float] = []
        mean_alpha: List[float] = []
        blend_steps: List[float] = []
        forced_steps: List[float] = []
        yaw_est: List[float] = []
        action_counts = np.zeros(7, dtype=np.float64)

        for _, case in yaw_df.iterrows():
            env.set_case(case.to_dict())
            _ = venv.reset()
            runner.reset_episode()
            yaw_est.append(float(runner.initial_yaw_est_deg))

            done = False
            ep_low = 0

            while not done:
                a = runner.act()
                _, _, done_array, infos = venv.step(np.asarray([a], dtype=np.float32))
                ep_low += 1

                if done_array[0]:
                    info = infos[0]
                    if info.get("done_goal", False):
                        goal += 1
                        total_goal += 1
                    elif info.get("done_caught", False):
                        caught += 1
                    elif info.get("done_crash", False):
                        crash += 1
                    elif info.get("done_oob", False):
                        oob += 1
                    elif info.get("done_timeout", False):
                        timeout += 1

                    low_steps.append(float(ep_low))
                    switches.append(float(runner.ep_switches))
                    mean_alpha.append(float(runner.ep_alpha_sum / max(1, runner.ep_low_steps)))
                    blend_steps.append(float(runner.ep_blend_steps))
                    forced_steps.append(float(runner.ep_forced_m1))
                    action_counts += runner.ep_action_counts.astype(np.float64)
                    done = True

        n = max(1, len(yaw_df))
        total_actions = max(1.0, float(action_counts.sum()))
        ap = 100.0 * action_counts / total_actions

        row = {
            "Yaw(deg)": int(yaw),
            "Goal_Rate(%)": 100.0 * goal / n,
            "Caught_Rate(%)": 100.0 * caught / n,
            "Crash_Rate(%)": 100.0 * crash / n,
            "OOB_Rate(%)": 100.0 * oob / n,
            "Timeout_Rate(%)": 100.0 * timeout / n,
            "Mean_Low_Steps": _mean(low_steps),
            "Mean_Switches": _mean(switches),
            "Mean_Alpha": _mean(mean_alpha),
            "Mean_Blend_Steps": _mean(blend_steps),
            "Mean_Forced_M1": _mean(forced_steps),
            "Mean_OnlineYawDeg": _mean(yaw_est),
            "Act0_M1(%)": ap[0],
            "Act1_Both003(%)": ap[1],
            "Act2_Both005(%)": ap[2],
            "Act3_Both010(%)": ap[3],
            "Act4_Z005(%)": ap[4],
            "Act5_Z010(%)": ap[5],
            "Act6_M2Req(%)": ap[6],
            "N_Cases": int(len(yaw_df)),
        }
        rows.append(row)

        print(
            f"{yaw:>5} | {row['Goal_Rate(%)']:>6.1f}% | {row['Caught_Rate(%)']:>6.1f}% | "
            f"{row['Crash_Rate(%)']:>6.1f}% | {row['OOB_Rate(%)']:>6.1f}% | {row['Timeout_Rate(%)']:>6.1f}% | "
            f"{row['Mean_Low_Steps']:>8.1f} | {row['Mean_Switches']:>7.2f} | {row['Mean_Alpha']:>9.4f} | "
            f"{row['Mean_Blend_Steps']:>7.1f} | {row['Mean_Forced_M1']:>7.1f} | {row['Mean_OnlineYawDeg']:>7.2f} | "
            f"{ap[0]:>6.1f}% | {ap[1]:>6.1f}% | {ap[2]:>6.1f}% | {ap[3]:>6.1f}% | "
            f"{ap[4]:>6.1f}% | {ap[5]:>6.1f}% | {ap[6]:>6.1f}%",
            flush=True,
        )

    print("=" * 215, flush=True)

    parts = [f"[RESULT] mode=whitebox_smooth_switch_v5 policy={args.policy}"]
    for row in rows:
        parts.append(f"yaw{int(row['Yaw(deg)'])}={float(row['Goal_Rate(%)']):.1f}%")
    avg = 100.0 * total_goal / max(1, len(cases_df))
    parts.append(f"avg={avg:.2f}%")
    parts.append(f"total_cases={len(cases_df)}")
    print(" ".join(parts), flush=True)

    if args.out_csv:
        pd.DataFrame(rows).to_csv(args.out_csv, index=False)
        print(f"[Done] saved summary csv to: {args.out_csv}", flush=True)


if __name__ == "__main__":
    main()
