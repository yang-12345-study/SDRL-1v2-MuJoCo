#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fair obs-only rule baselines for Aero H2500.

The controller uses only the same observation vector as model1/model2. It does
not read env.core inside predict(). The fixed-case helper still writes initial
states so cases match learned-model evaluation.
"""

from __future__ import annotations

import argparse
import math
import os
from typing import List, Optional

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["PYTHONUNBUFFERED"] = "1"

import numpy as np
import pandas as pd

from model1_pursuit_evasion_gym_3d_pure_rl_aero_h2500_aligned import (
    PursuitEvasionEnv,
    _wrap_pi,
    _los_angles,
)


def _norm(v: np.ndarray, eps: float = 1e-9) -> float:
    return float(max(np.linalg.norm(v), eps))


def _unit(v: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    return np.asarray(v, dtype=np.float32) / _norm(v, eps)


def _clip_action(a: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(a, dtype=np.float32).reshape(2), -1.0, 1.0).astype(np.float32)


def _get_params(core):
    return getattr(core, "p", getattr(core, "params", None))


def _get_goal(p) -> np.ndarray:
    return np.array(p.goal_pos, dtype=np.float32)


def _safe_set_goal_r(env, r: float):
    if hasattr(env, "set_goal_r"):
        env.set_goal_r(float(r))
    else:
        p = _get_params(env.core)
        if p is not None:
            p.goal_r = float(r)


def _safe_set_difficulty(env, difficulty: float):
    if hasattr(env, "set_difficulty"):
        env.set_difficulty(float(difficulty))
    elif hasattr(env, "difficulty"):
        env.difficulty = float(difficulty)


def apply_fixed_case_aero(env: PursuitEvasionEnv, case: dict):
    difficulty = float(case.get("Difficulty", 1.0))
    _safe_set_difficulty(env, difficulty)
    obs, info = env.reset(seed=int(case.get("ResetSeed", 0)))

    core = env.core
    p = _get_params(core)
    goal = _get_goal(p)

    y_e = float(case["Evader_Y"])
    z_e = float(case["Evader_Z"])
    x_p = float(case["Pursuer_X"])
    y_center = float(case["Pursuer_YCenter"])
    z_center = float(case["Pursuer_ZCenter"])
    y_sep = float(case["Pursuer_YSep"])
    z_sep = float(case["Pursuer_ZSep"])
    yaw_offset_deg = float(case["YawOffsetDeg"])

    core.e_pos = np.array([0.0, y_e, z_e], dtype=np.float32)
    core.p_pos[0] = np.array([x_p, y_center + y_sep, z_center + z_sep], dtype=np.float32)
    core.p_pos[1] = np.array([x_p, y_center - y_sep, z_center - z_sep], dtype=np.float32)

    _, psi_goal = _los_angles(goal - core.e_pos)
    core.theta_e = 0.0
    core.psi_e = _wrap_pi(psi_goal + math.radians(yaw_offset_deg))

    for k in range(2):
        thp, psp = _los_angles(core.e_pos - core.p_pos[k])
        core.theta_p[k] = float(np.clip(thp, -p.theta_p_limit, p.theta_p_limit))
        core.psi_p[k] = _wrap_pi(psp)

    if hasattr(core, "a_ey"):
        core.a_ey = 0.0
    if hasattr(core, "a_ez"):
        core.a_ez = 0.0
    if hasattr(core, "prev_a_cmd"):
        core.prev_a_cmd[:] = 0.0

    d_goal = float(np.linalg.norm(core.e_pos - goal))
    d1 = float(np.linalg.norm(core.e_pos - core.p_pos[0]))
    d2 = float(np.linalg.norm(core.e_pos - core.p_pos[1]))
    core.prev_d_goal = d_goal
    core.prev_d1 = d1
    core.prev_d2 = d2
    core.prev_dmin = min(d1, d2)
    core.prev_abs_y = abs(float(core.e_pos[1]))
    core.prev_abs_z = abs(float(core.e_pos[2] - float(getattr(p, "cruise_h", 2500.0))))
    core._update_obs(d_goal, d1, d2, difficulty)
    return core.obs.copy(), info


class ObsOnlyAeroRuleBase:
    """Pure PN and naive APF using only the model observation vector."""

    def __init__(
        self,
        method: str = "pn",
        n_nav: float = 1.1,
        kp_theta: float = 1.05,
        kp_psi: float = 1.10,
        repulse_gain: float = 0.10,
        repulse_radius: float = 0.28,
        gravity_bias: float = 0.18,
        height_gain: float = 0.90,
        smooth: float = 0.18,
        max_cmd: float = 1.0,
    ):
        self.method = method
        self.n_nav = float(n_nav)
        self.kp_theta = float(kp_theta)
        self.kp_psi = float(kp_psi)
        self.repulse_gain = float(repulse_gain)
        self.repulse_radius = float(repulse_radius)
        self.gravity_bias = float(gravity_bias)
        self.height_gain = float(height_gain)
        self.smooth = float(smooth)
        self.max_cmd = float(max_cmd)
        self.last_action = np.zeros(2, dtype=np.float32)

    def reset(self):
        self.last_action[:] = 0.0

    def _track_dir(self, obs: np.ndarray, desired_dir: np.ndarray, pn_gain: float) -> np.ndarray:
        theta = float(obs[24]) * math.pi
        psi = float(obs[25]) * math.pi
        th_des, ps_des = _los_angles(desired_dir)
        dtheta = _wrap_pi(th_des - theta)
        dpsi = _wrap_pi(ps_des - psi)
        los_rate_g = np.asarray(obs[5:8], dtype=np.float32) * 0.1
        rel_h = float(obs[37]) if obs.shape[0] > 37 else 0.0
        action = np.array(
            [
                self.gravity_bias + self.kp_theta * dtheta + pn_gain * float(los_rate_g[2]) - self.height_gain * rel_h,
                -self.kp_psi * dpsi - pn_gain * float(los_rate_g[1]),
            ],
            dtype=np.float32,
        )
        action = _clip_action(action)
        action = (1.0 - self.smooth) * self.last_action + self.smooth * action
        action = np.clip(action, -self.max_cmd, self.max_cmd).astype(np.float32)
        self.last_action = action.copy()
        return action

    def predict(self, obs) -> np.ndarray:
        obs = np.asarray(obs, dtype=np.float32).reshape(-1)
        goal_dir = _unit(obs[2:5])

        if self.method == "pn":
            return self._track_dir(obs, goal_dir, pn_gain=self.n_nav)

        if self.method in ("apt", "apf"):
            field = goal_dir.copy()
            for base in (8, 16):
                d_norm = max(float(obs[base]), 1e-3)
                if d_norm < self.repulse_radius:
                    los_to_pursuer = _unit(obs[base + 2:base + 5])
                    w = self.repulse_gain * (1.0 / d_norm - 1.0 / self.repulse_radius) / (d_norm * d_norm)
                    field -= float(np.clip(w, 0.0, 3.0)) * los_to_pursuer
            return self._track_dir(obs, _unit(field), pn_gain=0.0)

        raise ValueError(f"unknown method: {self.method}")


def load_cases(path: Optional[str]) -> pd.DataFrame:
    if path:
        return pd.read_csv(path).sort_values(["YawOffsetDeg", "Episode", "CaseID"]).reset_index(drop=True)
    rows = []
    case_id = 0
    for yaw in range(0, 91, 10):
        for ep in range(1, 101):
            rows.append({"CaseID": case_id, "YawOffsetDeg": yaw, "Episode": ep, "ResetSeed": 10000 + ep + yaw * 100, "Difficulty": 1.0})
            case_id += 1
    return pd.DataFrame(rows)


def evaluate(args, method: str):
    env = PursuitEvasionEnv(difficulty=args.difficulty, eval_mode=True)
    _safe_set_goal_r(env, args.goal_r)
    agent = ObsOnlyAeroRuleBase(
        method=method,
        n_nav=args.n_nav,
        kp_theta=args.kp_theta,
        kp_psi=args.kp_psi,
        repulse_gain=args.repulse_gain,
        repulse_radius=args.repulse_radius,
        gravity_bias=args.gravity_bias,
        height_gain=args.height_gain,
        smooth=args.smooth,
        max_cmd=args.max_cmd,
    )

    cases = load_cases(args.cases_csv)
    if args.angles:
        keep = {int(x.strip()) for x in args.angles.split(",") if x.strip()}
        cases = cases[cases["YawOffsetDeg"].astype(int).isin(keep)].copy()

    rows = []
    total_goal = 0
    print("\n" + "=" * 138)
    print(f" Obs-Only Fair Baseline Aero H2500 | method={method} | cases={len(cases)} | goal_r={args.goal_r}")
    print(f"{'Yaw':>5} | {'Goal':>7} | {'Caught':>7} | {'Crash':>7} | {'OOB':>7} | {'Timeout':>7} | {'MeanSteps':>9} | {'MeanDiff':>8}")
    print("-" * 138)

    for yaw in sorted(int(x) for x in cases["YawOffsetDeg"].unique()):
        sub = cases[cases["YawOffsetDeg"].astype(int) == yaw]
        goal = caught = crash = oob = timeout = 0
        steps_list: List[float] = []
        diff_list: List[float] = []

        for _, case in sub.iterrows():
            agent.reset()
            obs, _ = apply_fixed_case_aero(env, case.to_dict()) if args.cases_csv else env.reset(seed=int(case["ResetSeed"]))

            ep_steps = 0
            while True:
                action = agent.predict(obs)
                obs, _, terminated, truncated, info = env.step(action)
                ep_steps += 1
                if terminated or truncated:
                    if info.get("done_goal", False):
                        goal += 1
                        total_goal += 1
                    elif info.get("done_caught", False):
                        caught += 1
                    elif info.get("done_crash", False):
                        crash += 1
                    elif info.get("done_oob", False):
                        oob += 1
                    else:
                        timeout += 1
                    steps_list.append(float(ep_steps))
                    diff_list.append(float(info.get("difficulty", case.get("Difficulty", args.difficulty))))
                    break

        n = max(1, len(sub))
        row = {
            "Method": method,
            "Yaw(deg)": yaw,
            "Goal_Rate(%)": 100.0 * goal / n,
            "Caught_Rate(%)": 100.0 * caught / n,
            "Crash_Rate(%)": 100.0 * crash / n,
            "OOB_Rate(%)": 100.0 * oob / n,
            "Timeout_Rate(%)": 100.0 * timeout / n,
            "Mean_Steps": float(np.mean(steps_list)) if steps_list else 0.0,
            "Mean_Difficulty": float(np.mean(diff_list)) if diff_list else args.difficulty,
            "N_Cases": n,
        }
        rows.append(row)
        print(f"{yaw:>5} | {row['Goal_Rate(%)']:>6.1f}% | {row['Caught_Rate(%)']:>6.1f}% | {row['Crash_Rate(%)']:>6.1f}% | {row['OOB_Rate(%)']:>6.1f}% | {row['Timeout_Rate(%)']:>6.1f}% | {row['Mean_Steps']:>9.1f} | {row['Mean_Difficulty']:>8.3f}")

    avg = 100.0 * total_goal / max(1, len(cases))
    print("=" * 138)
    print("[RESULT] " + " ".join([f"method={method}"] + [f"yaw{int(r['Yaw(deg)'])}={float(r['Goal_Rate(%)']):.1f}%" for r in rows] + [f"avg={avg:.2f}%", f"total_cases={len(cases)}"]))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="all", choices=["pn", "apt", "apf", "all"])
    ap.add_argument("--cases-csv", default="final_test_cases_current3d_fixed.csv")
    ap.add_argument("--angles", default="")
    ap.add_argument("--goal-r", type=float, default=20.0)
    ap.add_argument("--difficulty", type=float, default=1.0)
    ap.add_argument("--out-csv", default="rule_baseline_aero_h2500_obs_only_summary.csv")
    ap.add_argument("--n-nav", type=float, default=1.1)
    ap.add_argument("--kp-theta", type=float, default=1.05)
    ap.add_argument("--kp-psi", type=float, default=1.10)
    ap.add_argument("--repulse-gain", type=float, default=0.10)
    ap.add_argument("--repulse-radius", type=float, default=0.28)
    ap.add_argument("--gravity-bias", type=float, default=0.18)
    ap.add_argument("--height-gain", type=float, default=0.90)
    ap.add_argument("--smooth", type=float, default=0.18)
    ap.add_argument("--max-cmd", type=float, default=1.0)
    args = ap.parse_args()

    methods = ["pn", "apt"] if args.method == "all" else [args.method]
    out = pd.concat([evaluate(args, "apf" if m == "apt" else m) for m in methods], ignore_index=True)
    if args.out_csv:
        out.to_csv(args.out_csv, index=False)
        print(f"[Done] saved summary to: {args.out_csv}")


if __name__ == "__main__":
    main()
