#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import datetime
import inspect
import math
from pathlib import Path
from typing import Optional

import gymnasium as gym
import numpy as np
import pandas as pd
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize, VecFrameStack

from model1_pursuit_evasion_gym_3d_pure_rl_v2_updated import PursuitEvasionEnv as Model1Env
from model2_pursuit_evasion_gym_3d_fixed_updated import PursuitEvasionEnv as Model2Env
from switch_3d_same_scene_generalize_v5_04 import SwitchControllerEnv


def _wrap_pi(x: float) -> float:
    return (x + math.pi) % (2.0 * math.pi) - math.pi


def _clip(x: float, lo: float, hi: float) -> float:
    return float(min(max(x, lo), hi))


def _los_angles_current_3d(vec: np.ndarray) -> tuple[float, float]:
    x, y, z = float(vec[0]), float(vec[1]), float(vec[2])
    r_h = math.hypot(x, z)
    theta = math.atan2(y, max(1e-9, r_h))
    psi = math.atan2(-z, x)
    return theta, psi


class FixedCasesCurrent3DWrapper(gym.Wrapper):
    def __init__(self, env: gym.Env, mode: str):
        super().__init__(env)
        self.mode = mode
        self.current_case: Optional[dict] = None
        self.current_init_info = {}

    def set_case(self, case_row: dict):
        self.current_case = dict(case_row)

    def _get_switch_env(self):
        return self.env.unwrapped

    def _get_base_env(self):
        if self.mode == "switch":
            return self._get_switch_env().base_env.unwrapped
        return self.env.unwrapped

    def reset(self, **kwargs):
        if self.current_case is None:
            raise RuntimeError("No case set. Call set_case(...) before reset().")

        case = self.current_case
        reset_seed = int(case["ResetSeed"])
        kwargs.pop("seed", None)
        obs, info = self.env.reset(seed=reset_seed, **kwargs)

        base_env = self._get_base_env()
        core = base_env.core

        difficulty = float(case["Difficulty"])
        if self.mode == "switch":
            switch_env = self._get_switch_env()
            if hasattr(switch_env, "set_difficulty"):
                switch_env.set_difficulty(difficulty)
            else:
                base_env.set_difficulty(difficulty)
        else:
            base_env.set_difficulty(difficulty)

        goal = np.array(core.p.goal_pos, dtype=np.float32)

        y_e = float(case["Evader_Y"])
        z_e = float(case["Evader_Z"])
        y_center = float(case["Pursuer_YCenter"])
        z_center = float(case["Pursuer_ZCenter"])
        y_sep = float(case["Pursuer_YSep"])
        z_sep = float(case["Pursuer_ZSep"])
        x_p = float(case["Pursuer_X"])
        yaw_offset_deg = float(case["YawOffsetDeg"])

        core.e_pos = np.array([0.0, y_e, z_e], dtype=np.float32)
        core.p_pos[0] = np.array([x_p, y_center + y_sep, z_center + z_sep], dtype=np.float32)
        core.p_pos[1] = np.array([x_p, y_center - y_sep, z_center - z_sep], dtype=np.float32)

        _, psi_goal = _los_angles_current_3d(goal - core.e_pos)
        core.theta_e = 0.0
        core.psi_e = _wrap_pi(psi_goal + math.radians(yaw_offset_deg))

        for k in range(2):
            thp, psp = _los_angles_current_3d(core.e_pos - core.p_pos[k])
            core.theta_p[k] = _clip(thp, -core.p.theta_p_limit, core.p.theta_p_limit)
            core.psi_p[k] = _wrap_pi(psp)

        d_goal = float(np.linalg.norm(core.e_pos - goal))
        d1 = float(np.linalg.norm(core.e_pos - core.p_pos[0]))
        d2 = float(np.linalg.norm(core.e_pos - core.p_pos[1]))

        core.a_ey = 0.0
        core.a_ez = 0.0
        core.prev_a_cmd[:] = 0.0

        if hasattr(core, "prev_d_goal"):
            core.prev_d_goal = d_goal
        if hasattr(core, "prev_d1"):
            core.prev_d1 = d1
        if hasattr(core, "prev_d2"):
            core.prev_d2 = d2
        if hasattr(core, "prev_dmin"):
            core.prev_dmin = min(d1, d2)
        if hasattr(core, "prev_abs_y"):
            core.prev_abs_y = abs(float(core.e_pos[1]))
        if hasattr(core, "prev_abs_z"):
            core.prev_abs_z = abs(float(core.e_pos[2]))

        core._update_obs(d_goal, d1, d2, difficulty)

        if self.mode == "switch":
            switch_env = self._get_switch_env()
            switch_env.current_meta_obs = switch_env._build_meta_obs()
            obs = switch_env.current_meta_obs.copy()
        else:
            obs = core.obs.copy()

        self.current_init_info = {
            "CaseID": int(case["CaseID"]),
            "Episode": int(case["Episode"]),
            "YawOffsetDeg": int(case["YawOffsetDeg"]),
            "ResetSeed": reset_seed,
            "Difficulty": difficulty,
            "Init_PursuerX": x_p,
            "Init_YCenter": y_center,
            "Init_ZCenter": z_center,
            "Init_YSep": y_sep,
            "Init_ZSep": z_sep,
            "Init_EvaderY": y_e,
            "Init_EvaderZ": z_e,
        }
        info.update(self.current_init_info)
        return obs, info


def build_switch_env(args):
    base = Model1Env(difficulty=1.0, eval_mode=True)
    if hasattr(base, "set_goal_r"):
        base.set_goal_r(args.goal_r)

    sig = inspect.signature(SwitchControllerEnv.__init__)
    params = set(sig.parameters.keys())

    kwargs = {
        "base_env": base,
        "model1_path": args.m1_path,
        "vecnorm1_path": getattr(args, 'm1_vec', None),
        "model2_path": args.m2_path,
        "vecnorm2_path": getattr(args, 'm2_vec', None),
    }

    # 老版接口
    if "switch_penalty" in params:
        kwargs["switch_penalty"] = args.switch_penalty
    if "device" in params:
        kwargs["device"] = "cpu"
    if "skip_frames" in params:
        kwargs["skip_frames"] = args.skip_frames
    if "cooldown_steps" in params:
        kwargs["cooldown_steps"] = args.cooldown_steps

    # 新版 fair / best 接口
    if "subpolicy_device" in params:
        kwargs["subpolicy_device"] = "cpu"
    if "deterministic_subpolicy" in params:
        kwargs["deterministic_subpolicy"] = True
    if "skip_frames_safe" in params:
        kwargs["skip_frames_safe"] = args.skip_frames
    if "skip_frames_danger" in params:
        kwargs["skip_frames_danger"] = max(1, min(args.skip_frames, 2))
    if "hold_steps_safe" in params:
        kwargs["hold_steps_safe"] = args.cooldown_steps
    if "hold_steps_danger" in params:
        kwargs["hold_steps_danger"] = 0
    if "danger_dmin" in params:
        kwargs["danger_dmin"] = 1500.0
    if "danger_los_rate" in params:
        kwargs["danger_los_rate"] = 0.08
    if "danger_heading_deg" in params:
        kwargs["danger_heading_deg"] = 35.0
    if "q_margin" in params:
        kwargs["q_margin"] = 0.01
    if "model1_danger_bonus" in params:
        kwargs["model1_danger_bonus"] = 0.30
    if "model2_safe_bonus" in params:
        kwargs["model2_safe_bonus"] = 0.08
    if "wrong_expert_penalty" in params:
        kwargs["wrong_expert_penalty"] = 0.20
    if "q_preference_bonus" in params:
        kwargs["q_preference_bonus"] = 0.0

    return SwitchControllerEnv(**kwargs)


def build_env_and_model(args):
    mode = args.mode

    if mode == "model1":
        base_env = Model1Env(difficulty=1.0, eval_mode=True)
        if hasattr(base_env, "set_goal_r"):
            base_env.set_goal_r(args.goal_r)
        env = FixedCasesCurrent3DWrapper(base_env, mode="model1")
        venv = DummyVecEnv([lambda: env])
        venv = VecNormalize.load(args.vec_path, venv)
        venv.training = False
        venv.norm_reward = False
        model = SAC.load(args.model_path, env=venv, device="cpu")
        return env, venv, model

    if mode == "model2":
        base_env = Model2Env(difficulty=1.0, eval_mode=True)
        if hasattr(base_env, "set_goal_r"):
            base_env.set_goal_r(args.goal_r)
        env = FixedCasesCurrent3DWrapper(base_env, mode="model2")
        venv = DummyVecEnv([lambda: env])
        venv = VecNormalize.load(args.vec_path, venv)
        venv.training = False
        venv.norm_reward = False
        model = SAC.load(args.model_path, env=venv, device="cpu")
        return env, venv, model

    if mode == "switch":
        switch_env = build_switch_env(args)
        env = FixedCasesCurrent3DWrapper(switch_env, mode="switch")
        venv = DummyVecEnv([lambda: env])

        if args.vec_path is not None:
            venv = VecNormalize.load(args.vec_path, venv)
            venv.training = False
            venv.norm_reward = False

        if args.stack_frames > 1:
            venv = VecFrameStack(venv, n_stack=args.stack_frames)
        model = PPO.load(args.model_path, env=venv, device="cpu")
        return env, venv, model

    raise ValueError(f"Unknown mode: {mode}")


def main():
    parser = argparse.ArgumentParser(description="Unified final benchmark test for model1/model2/switch using fixed cases CSV")
    parser.add_argument("--mode", type=str, required=True, choices=["model1", "model2", "switch"])
    parser.add_argument("--cases-csv", type=str, default="final_test_cases_current3d.csv")
    parser.add_argument("--goal-r", type=float, default=20.0)

    parser.add_argument("--model-path", type=str, default=None, help="For mode=model1/model2/switch: path to evaluated model")
    parser.add_argument("--vec-path", type=str, default=None, help="For mode=model1/model2/switch: VecNormalize pkl path")

    parser.add_argument("--m1-path", type=str, default="model1.zip", help="For switch mode only")
    parser.add_argument("--m1-vec", type=str, default=None, help="For switch mode only")
    parser.add_argument("--m2-path", type=str, default="model2.zip", help="For switch mode only")
    parser.add_argument("--m2-vec", type=str, default=None, help="For switch mode only")
    parser.add_argument("--skip-frames", type=int, default=5)
    parser.add_argument("--cooldown-steps", type=int, default=2)
    parser.add_argument("--switch-penalty", type=float, default=0.01)
    parser.add_argument("--stack-frames", type=int, default=1)
    args = parser.parse_args()

    if args.mode in ["model1", "model2"] and (args.model_path is None or args.vec_path is None):
        raise ValueError("model1/model2 mode requires --model-path and --vec-path")

    if args.mode == "switch":
        for name in ["model_path", "m1_path", "m2_path"]:
            if getattr(args, name) is None:
                raise ValueError(f"switch mode requires --{name.replace('_', '-')}")

    cases_df = pd.read_csv(args.cases_csv)
    required_cols = {
        "CaseID", "YawOffsetDeg", "Episode", "ResetSeed", "Difficulty",
        "Evader_Y", "Evader_Z", "Pursuer_X", "Pursuer_YCenter", "Pursuer_ZCenter",
        "Pursuer_YSep", "Pursuer_ZSep"
    }
    missing = required_cols - set(cases_df.columns)
    if missing:
        raise ValueError(f"Missing columns in cases CSV: {sorted(missing)}")

    model_label = {
        "model1": "Model1_Current3D_FinalBenchmark",
        "model2": "Model2_Current3D_FinalBenchmark",
        "switch": "Switch_Current3D_FinalBenchmark",
    }[args.mode]

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(f"benchmark_{args.mode}_current3d_{timestamp}")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_csv_path = out_dir / f"{args.mode}_final_benchmark_summary.csv"

    print(f"\n[Init] Unified final benchmark start")
    print(f"-> mode: {args.mode}")
    print(f"-> cases csv: {args.cases_csv}")
    print(f"-> total cases: {len(cases_df)}")
    print(f"-> goal_r: {args.goal_r}")
    if args.mode == "switch":
        print(f"-> cooldown_steps: {args.cooldown_steps}")
        print(f"-> frame_stack: {args.stack_frames}")
        print(f"-> switch vec: {args.vec_path if args.vec_path is not None else 'None (no normalize)'}")
    print(f"-> output dir: {out_dir}/")

    env, venv, model = build_env_and_model(args)

    summary_results = []
    print("\n" + "=" * 152)
    if args.mode == "switch":
        print(" Unified current 3D final benchmark (fixed cases CSV)")
        print(f"{'Yaw(deg)':>10} | {'Goal':>9} | {'Caught':>9} | {'OOB':>9} | {'Timeout':>9} | {'MeanSteps':>10} | {'MeanDiff':>9} | {'MeanSw':>8} | {'M1Use':>8} | {'M2Use':>8} | {'ForcedHold':>10}")
        print("-" * 152)
    else:
        print(" Unified current 3D final benchmark (fixed cases CSV)")
        print(f"{'Yaw(deg)':>10} | {'Goal':>9} | {'Caught':>9} | {'OOB':>9} | {'Timeout':>9} | {'MeanSteps':>10} | {'MeanDiff':>9}")
        print("-" * 122)

    for angle in sorted(cases_df["YawOffsetDeg"].unique()):
        angle_cases = cases_df[cases_df["YawOffsetDeg"] == angle].copy().sort_values(["Episode", "CaseID"])

        goal_cnt = caught_cnt = oob_cnt = timeout_cnt = 0
        ep_lens = []
        used_difficulties = []
        angle_traj_records = []
        ep_switches_list = []
        ep_usage_m1_list = []
        ep_usage_m2_list = []
        forced_hold_list = []

        for _, row in angle_cases.iterrows():
            env.set_case(row.to_dict())
            obs = venv.reset()
            done = False
            ep_len = 0
            forced_holds_this_ep = 0

            while not done:
                raw_action, _ = model.predict(obs, deterministic=True)

                if args.mode == "switch":
                    switch_env = env._get_switch_env()
                    base_env = switch_env.base_env.unwrapped
                    core = base_env.core
                    init_info = env.current_init_info
                    raw_meta_action = int(np.asarray(raw_action).reshape(-1)[0])
                    angle_traj_records.append({
                        "CaseID": int(init_info["CaseID"]),
                        "Episode": int(init_info["Episode"]),
                        "Step": ep_len,
                        "YawOffsetDeg": int(init_info["YawOffsetDeg"]),
                        "ResetSeed": int(init_info["ResetSeed"]),
                        "Difficulty": float(init_info["Difficulty"]),
                        "Init_PursuerX": float(init_info["Init_PursuerX"]),
                        "Init_YCenter": float(init_info["Init_YCenter"]),
                        "Init_ZCenter": float(init_info["Init_ZCenter"]),
                        "Init_YSep": float(init_info["Init_YSep"]),
                        "Init_ZSep": float(init_info["Init_ZSep"]),
                        "Init_EvaderY": float(init_info["Init_EvaderY"]),
                        "Init_EvaderZ": float(init_info["Init_EvaderZ"]),
                        "Evader_X": float(core.e_pos[0]),
                        "Evader_Y": float(core.e_pos[1]),
                        "Evader_Z": float(core.e_pos[2]),
                        "Evader_Theta": float(core.theta_e),
                        "Evader_Psi": float(core.psi_e),
                        "Pursuer1_X": float(core.p_pos[0][0]),
                        "Pursuer1_Y": float(core.p_pos[0][1]),
                        "Pursuer1_Z": float(core.p_pos[0][2]),
                        "Pursuer1_Theta": float(core.theta_p[0]),
                        "Pursuer1_Psi": float(core.psi_p[0]),
                        "Pursuer2_X": float(core.p_pos[1][0]),
                        "Pursuer2_Y": float(core.p_pos[1][1]),
                        "Pursuer2_Z": float(core.p_pos[1][2]),
                        "Pursuer2_Theta": float(core.theta_p[1]),
                        "Pursuer2_Psi": float(core.psi_p[1]),
                        "PredictedMetaAction": raw_meta_action,
                        "LastMetaAction": int(-1 if getattr(switch_env, "last_meta_action", None) is None else switch_env.last_meta_action),
                        "CurrentCooldown": int(getattr(switch_env, "current_cooldown", 0)),
                        "EpUsageM1": int(getattr(switch_env, "ep_usage_m1", 0)),
                        "EpUsageM2": int(getattr(switch_env, "ep_usage_m2", 0)),
                        "EpSwitches": int(getattr(switch_env, "ep_switches", 0)),
                    })
                else:
                    core = env.unwrapped.core
                    init_info = env.current_init_info
                    angle_traj_records.append({
                        "CaseID": int(init_info["CaseID"]),
                        "Episode": int(init_info["Episode"]),
                        "Step": ep_len,
                        "YawOffsetDeg": int(init_info["YawOffsetDeg"]),
                        "ResetSeed": int(init_info["ResetSeed"]),
                        "Difficulty": float(init_info["Difficulty"]),
                        "Init_PursuerX": float(init_info["Init_PursuerX"]),
                        "Init_YCenter": float(init_info["Init_YCenter"]),
                        "Init_ZCenter": float(init_info["Init_ZCenter"]),
                        "Init_YSep": float(init_info["Init_YSep"]),
                        "Init_ZSep": float(init_info["Init_ZSep"]),
                        "Init_EvaderY": float(init_info["Init_EvaderY"]),
                        "Init_EvaderZ": float(init_info["Init_EvaderZ"]),
                        "Evader_X": float(core.e_pos[0]),
                        "Evader_Y": float(core.e_pos[1]),
                        "Evader_Z": float(core.e_pos[2]),
                        "Evader_Theta": float(core.theta_e),
                        "Evader_Psi": float(core.psi_e),
                        "Pursuer1_X": float(core.p_pos[0][0]),
                        "Pursuer1_Y": float(core.p_pos[0][1]),
                        "Pursuer1_Z": float(core.p_pos[0][2]),
                        "Pursuer1_Theta": float(core.theta_p[0]),
                        "Pursuer1_Psi": float(core.psi_p[0]),
                        "Pursuer2_X": float(core.p_pos[1][0]),
                        "Pursuer2_Y": float(core.p_pos[1][1]),
                        "Pursuer2_Z": float(core.p_pos[1][2]),
                        "Pursuer2_Theta": float(core.theta_p[1]),
                        "Pursuer2_Psi": float(core.psi_p[1]),
                    })

                obs, reward, done_array, infos = venv.step(raw_action)
                ep_len += 1

                if done_array[0]:
                    info = infos[0]
                    used_difficulties.append(float(init_info["Difficulty"]))
                    if info.get("done_goal", False):
                        goal_cnt += 1
                    elif info.get("done_caught", False):
                        caught_cnt += 1
                    elif info.get("done_oob", False):
                        oob_cnt += 1
                    elif info.get("done_timeout", False):
                        timeout_cnt += 1
                    ep_lens.append(ep_len)

                    if args.mode == "switch":
                        executed_meta_action = int(info.get("meta_action", -999))
                        predicted_meta_action = int(np.asarray(raw_action).reshape(-1)[0])
                        if executed_meta_action != predicted_meta_action:
                            forced_holds_this_ep += 1
                        ep_switches_list.append(float(info.get("ep_switches", 0)))
                        ep_usage_m1_list.append(float(getattr(switch_env, "ep_usage_m1", 0)))
                        ep_usage_m2_list.append(float(getattr(switch_env, "ep_usage_m2", 0)))
                        forced_hold_list.append(float(forced_holds_this_ep))
                    done = True
                else:
                    if args.mode == "switch":
                        info = infos[0]
                        executed_meta_action = int(info.get("meta_action", -999))
                        predicted_meta_action = int(np.asarray(raw_action).reshape(-1)[0])
                        if executed_meta_action != predicted_meta_action:
                            forced_holds_this_ep += 1

        pd.DataFrame(angle_traj_records).to_csv(out_dir / f"trajectories_yaw{int(angle)}.csv", index=False)

        n_cases = len(angle_cases)
        goal_rate = 100.0 * goal_cnt / n_cases
        caught_rate = 100.0 * caught_cnt / n_cases
        oob_rate = 100.0 * oob_cnt / n_cases
        timeout_rate = 100.0 * timeout_cnt / n_cases
        mean_len = float(np.mean(ep_lens)) if ep_lens else 0.0
        mean_diff = float(np.mean(used_difficulties)) if used_difficulties else 0.0

        if args.mode == "switch":
            mean_switches = float(np.mean(ep_switches_list)) if ep_switches_list else 0.0
            mean_m1_use = float(np.mean(ep_usage_m1_list)) if ep_usage_m1_list else 0.0
            mean_m2_use = float(np.mean(ep_usage_m2_list)) if ep_usage_m2_list else 0.0
            mean_forced_holds = float(np.mean(forced_hold_list)) if forced_hold_list else 0.0
            print(
                f"{int(angle):>10}° | {goal_rate:>8.1f}% | {caught_rate:>8.1f}% | {oob_rate:>8.1f}% | {timeout_rate:>8.1f}% | "
                f"{mean_len:>9.1f} | {mean_diff:>8.3f} | {mean_switches:>7.2f} | {mean_m1_use:>7.1f} | {mean_m2_use:>7.1f} | {mean_forced_holds:>9.2f}"
            )
            summary_results.append({
                "Model": model_label,
                "Yaw(deg)": int(angle),
                "Goal_Rate(%)": goal_rate,
                "Caught_Rate(%)": caught_rate,
                "OOB_Rate(%)": oob_rate,
                "Timeout_Rate(%)": timeout_rate,
                "Mean_Steps": mean_len,
                "Mean_Difficulty": mean_diff,
                "Mean_Switches": mean_switches,
                "Mean_M1_Usage": mean_m1_use,
                "Mean_M2_Usage": mean_m2_use,
                "Mean_Forced_Holds": mean_forced_holds,
            })
        else:
            print(
                f"{int(angle):>10}° | {goal_rate:>8.1f}% | {caught_rate:>8.1f}% | {oob_rate:>8.1f}% | {timeout_rate:>8.1f}% | {mean_len:>9.1f} | {mean_diff:>8.3f}"
            )
            summary_results.append({
                "Model": model_label,
                "Yaw(deg)": int(angle),
                "Goal_Rate(%)": goal_rate,
                "Caught_Rate(%)": caught_rate,
                "OOB_Rate(%)": oob_rate,
                "Timeout_Rate(%)": timeout_rate,
                "Mean_Steps": mean_len,
                "Mean_Difficulty": mean_diff,
            })

    pd.DataFrame(summary_results).to_csv(summary_csv_path, index=False)
    print("=" * 152)
    print(f"[Done] saved trajectories and summary to: {out_dir}/\n")
    df = pd.DataFrame(summary_results)
    if args.mode == "switch":
        g_m = df["Goal_Rate(%)"].mean()
        ca_m = df["Caught_Rate(%)"].mean()
        o_m = df["OOB_Rate(%)"].mean()
        t_m = df["Timeout_Rate(%)"].mean()
        s_m = df["Mean_Steps"].mean()
        sw_m = df.get("Mean_Switches", df["Mean_Steps"]*0).mean()
        m1_m = df.get("Mean_M1_Usage", df["Mean_Steps"]*0).mean()
        m2_m = df.get("Mean_M2_Usage", df["Mean_Steps"]*0).mean()
        fh_m = df.get("Mean_Forced_Holds", df["Mean_Steps"]*0).mean()
        print(f"[Total] {g_m:.2f}% | {ca_m:.2f}% | {o_m:.2f}% | {t_m:.2f}% | {s_m:.2f} | {sw_m:.2f} | {m1_m:.2f} | {m2_m:.2f} | {fh_m:.2f}")


if __name__ == "__main__":
    main()
