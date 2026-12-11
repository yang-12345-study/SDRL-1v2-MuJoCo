# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import csv
import dataclasses
import math
import re
import sys
from collections import deque
from pathlib import Path

# Formal field-fusion runs keep only 100k milestone evaluations.  The training
# process is long-lived, so this gate is intentionally in the evaluator child
# rather than in the already-running PPO callback.  It avoids constructing an
# Isaac app for 25k/50k/75k regular checkpoints while leaving 100k multiples
# untouched.  Other runs retain their original evaluation behavior.
if "field_fusion_assoc_formal_20260815" in " ".join(sys.argv):
    _model_arg_index = sys.argv.index("--model_path") if "--model_path" in sys.argv else -1
    _model_arg = sys.argv[_model_arg_index + 1] if _model_arg_index >= 0 and _model_arg_index + 1 < len(sys.argv) else ""
    _step_match = re.search(r"model_(\d+)_steps\.zip", _model_arg)
    if _step_match and int(_step_match.group(1)) % 100000 != 0:
        print(f"[ExternalEval] skipped regular checkpoint {_step_match.group(1)}; milestones only")
        raise SystemExit(0)

import gymnasium as gym
import numpy as np
from stable_baselines3 import SAC, TD3, PPO

try:
    from isaac_car_1v2_radar_camera_env import IsaacCar1v2RadarCameraEnv, IsaacRadarCameraParams
except ModuleNotFoundError:
    IsaacCar1v2RadarCameraEnv = None
    IsaacRadarCameraParams = None
try:
    from isaac_car_1v2_hsv_camera_env import IsaacCar1v2HSVSimCameraEnv, IsaacHSVSimCameraParams
except ModuleNotFoundError:
    IsaacCar1v2HSVSimCameraEnv = None
    IsaacHSVSimCameraParams = None
try:
    from isaac_car_1v2_real_device_env import IsaacCar1v2RealDeviceEnv, IsaacRealDeviceParams
except ModuleNotFoundError:
    IsaacCar1v2RealDeviceEnv = None
    IsaacRealDeviceParams = None
from isaac_car_1v2_mecanum_heading_env_v4 import IsaacCar1v2MecanumEnv, IsaacMecanumParams
from mecanum_config import load_mecanum_param_overrides


def load_model(path, device):
    last = None
    for cls in [SAC, TD3, PPO]:
        try:
            return cls.load(path, device=device), cls.__name__
        except Exception as e:
            last = e
    raise RuntimeError(f"failed to load {path}: {last}")


def filter_param_kwargs(params_cls, kwargs):
    valid = {field.name for field in dataclasses.fields(params_cls)}
    return {key: value for key, value in kwargs.items() if key in valid}


class SensorFrameStack(gym.Wrapper):
    """Evaluation counterpart of the deployable policy frame stack."""

    def __init__(self, env, frame_count: int):
        super().__init__(env)
        self.frame_count = max(1, int(frame_count))
        self.frames = deque(maxlen=self.frame_count)
        if not isinstance(env.observation_space, gym.spaces.Box):
            raise TypeError("frame stacking requires a Box observation space")
        low = np.concatenate([env.observation_space.low] * self.frame_count).astype(np.float32)
        high = np.concatenate([env.observation_space.high] * self.frame_count).astype(np.float32)
        self.observation_space = gym.spaces.Box(low=low, high=high, dtype=np.float32)

    def _stack(self):
        return np.concatenate(tuple(self.frames)).astype(np.float32, copy=False)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        obs = np.asarray(obs, dtype=np.float32)
        self.frames.clear()
        for _ in range(self.frame_count):
            self.frames.append(obs.copy())
        return self._stack(), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.frames.append(np.asarray(obs, dtype=np.float32).copy())
        return self._stack(), reward, terminated, truncated, info


REWARD_KEYS = (
    "reward_step",
    "reward_align",
    "reward_progress",
    "reward_safety",
    "reward_near_goal",
    "reward_near_goal_time",
    "reward_danger",
    "reward_sensor_closing",
    "reward_sensor_escape",
    "reward_control",
    "reward_jerk",
    "reward_goal_terminal",
    "reward_caught_terminal",
    "reward_oob_terminal",
    "reward_timeout_terminal",
    "reward_timeout_dist",
    "reward_goal_potential",
    "reward_safety_potential",
    "reward_boundary_potential",
    "reward_boundary_occupancy",
    "reward_near_goal_crossing",
    "reward_action_delta",
    "reward_risk_gate",
    "reward_goal_gate",
    "reward_ttc_used",
    "reward_v5_goal_progress",
    "reward_v5_risk_potential",
    "reward_v5_boundary_potential",
    "reward_v5_near_goal_2m",
    "reward_v5_near_goal_1m",
    "reward_v5_step",
    "reward_v5_control",
    "reward_v5_action_delta",
    "reward_v5_risk_state",
    "reward_v5_boundary_state",
    "reward_v6_goal_progress",
    "reward_v6_direct_avoid",
    "reward_v6_boundary_potential",
    "reward_v6_near_goal_2m",
    "reward_v6_near_goal_1m",
    "reward_v6_step",
    "reward_v6_control",
    "reward_v6_action_delta",
    "reward_v6_d_goal",
    "reward_v6_delta_d_goal",
    "reward_v6_avoid_signal",
    "reward_v6_gate_sum",
    "reward_v6_prev_d1",
    "reward_v6_d1",
    "reward_v6_delta_d1",
    "reward_v6_gate_d1",
    "reward_v6_norm_delta_d1",
    "reward_v6_prev_d2",
    "reward_v6_d2",
    "reward_v6_delta_d2",
    "reward_v6_gate_d2",
    "reward_v6_norm_delta_d2",
    "reward_v6_boundary_state",
    "reward_total_raw",
    "reward_total_clipped",
)


def _vec_from_info(info, prefix):
    return np.array([
        float(info.get(f"{prefix}_x", 0.0)),
        float(info.get(f"{prefix}_y", 0.0)),
        float(info.get(f"{prefix}_w", 0.0)),
    ], dtype=np.float32)


def _base_env(env):
    current = env
    seen = set()
    while hasattr(current, "env") and id(current) not in seen:
        seen.add(id(current))
        current = current.env
    return current


def _initial_geometry(env, obs):
    keys = (
        "initial_m1_x", "initial_m1_y", "initial_m1_yaw_rad", "initial_m1_yaw_deg",
        "initial_m1_speed", "initial_m1_vx", "initial_m1_vy",
        "goal_x", "goal_y", "initial_goal_distance", "initial_goal_heading_error_deg",
        "initial_p1_x", "initial_p1_y", "initial_p1_yaw_rad", "initial_p1_yaw_deg",
        "initial_p1_speed", "initial_p1_vx", "initial_p1_vy", "initial_p1_distance",
        "initial_p2_x", "initial_p2_y", "initial_p2_yaw_rad", "initial_p2_yaw_deg",
        "initial_p2_speed", "initial_p2_vx", "initial_p2_vy", "initial_p2_distance",
        "initial_p1_confidence", "initial_p1_measurement_age", "initial_p1_visible",
        "initial_p2_confidence", "initial_p2_measurement_age", "initial_p2_visible",
        "initial_goal_confidence", "initial_goal_measurement_age", "initial_goal_visible",
        "initial_camera_health", "initial_lidar_health",
    )
    result = {key: float("nan") for key in keys}
    raw_env = _base_env(env)

    try:
        e_pos, psi_e, p_pos, psi_p = raw_env._get_states()
        e_pos = np.asarray(e_pos, dtype=np.float64).reshape(-1)
        p_pos = np.asarray(p_pos, dtype=np.float64).reshape(2, -1)
        psi_e = float(psi_e)
        psi_p = np.asarray(psi_p, dtype=np.float64).reshape(-1)
        goal = np.asarray(raw_env.params.goal_pos, dtype=np.float64).reshape(-1)

        evader_speed = float(raw_env._evader_speed_for_kinematics())
        pursuer_speeds = [float(raw_env._pursuer_speed_for_kinematics(k)) for k in range(2)]
        goal_heading = math.atan2(float(goal[1] - e_pos[1]), float(goal[0] - e_pos[0]))
        heading_error = math.atan2(math.sin(psi_e - goal_heading), math.cos(psi_e - goal_heading))

        result.update({
            "initial_m1_x": float(e_pos[0]),
            "initial_m1_y": float(e_pos[1]),
            "initial_m1_yaw_rad": psi_e,
            "initial_m1_yaw_deg": math.degrees(psi_e),
            "initial_m1_speed": evader_speed,
            "initial_m1_vx": evader_speed * math.cos(psi_e),
            "initial_m1_vy": evader_speed * math.sin(psi_e),
            "goal_x": float(goal[0]),
            "goal_y": float(goal[1]),
            "initial_goal_distance": float(np.linalg.norm(goal[:2] - e_pos[:2])),
            "initial_goal_heading_error_deg": math.degrees(heading_error),
        })
        for k in range(2):
            prefix = f"initial_p{k + 1}"
            speed = pursuer_speeds[k]
            result.update({
                f"{prefix}_x": float(p_pos[k, 0]),
                f"{prefix}_y": float(p_pos[k, 1]),
                f"{prefix}_yaw_rad": float(psi_p[k]),
                f"{prefix}_yaw_deg": math.degrees(float(psi_p[k])),
                f"{prefix}_speed": speed,
                f"{prefix}_vx": speed * math.cos(float(psi_p[k])),
                f"{prefix}_vy": speed * math.sin(float(psi_p[k])),
                f"{prefix}_distance": float(np.linalg.norm(p_pos[k, :2] - e_pos[:2])),
            })
    except (AttributeError, IndexError, TypeError, ValueError):
        pass

    obs_arr = np.asarray(obs, dtype=np.float32).reshape(-1)
    if obs_arr.size >= 29:
        obs_arr = obs_arr[-29:]
        for prefix, confidence_index, age_index in (
            ("initial_p1", 5, 6),
            ("initial_p2", 12, 13),
            ("initial_goal", 19, 20),
        ):
            confidence = float(obs_arr[confidence_index])
            result[f"{prefix}_confidence"] = confidence
            result[f"{prefix}_measurement_age"] = float(obs_arr[age_index])
            result[f"{prefix}_visible"] = float(confidence > 0.0)
        result["initial_camera_health"] = float(obs_arr[27])
        result["initial_lidar_health"] = float(obs_arr[28])
    return result


def run_episode(env, model=None, baseline="model", seed=None, episode_index=None,
                collect_steps=False, deterministic=True):
    obs, info = env.reset(seed=seed)
    episode_rng = np.random.default_rng(0 if seed is None else int(seed) ^ 0x5A17C3D9)
    initial_geometry = _initial_geometry(env, obs)
    for key in (
        "scene_distribution", "scene_formation", "scene_s1_m", "scene_l1_m",
        "scene_s2_m", "scene_l2_m", "scene_mirror",
    ):
        if key in info:
            initial_geometry[key] = info[key]
    total = 0.0
    steps = 0
    last_info = {}
    step_rows = []
    reward_sums = {key: 0.0 for key in REWARD_KEYS}
    traces = {
        "abs_final_action_x": [],
        "abs_final_action_y": [],
        "abs_final_action_w": [],
        "abs_residual_action_x": [],
        "abs_residual_action_y": [],
        "abs_residual_action_w": [],
        "abs_base_action_x": [],
        "abs_base_action_y": [],
        "abs_base_action_w": [],
        "abs_cmd_vx": [],
        "abs_cmd_vy": [],
        "abs_cmd_wz": [],
        "abs_real_vx": [],
        "abs_real_vy": [],
        "abs_real_wz": [],
        "cmd_real_vx_err": [],
        "cmd_real_vy_err": [],
        "cmd_real_wz_err": [],
        "d_goal": [],
        "dmin": [],
        "d1": [],
        "d2": [],
        "residual_base_ratio": [],
        "base_norm": [],
        "residual_norm": [],
        "final_norm": [],
        "base_residual_cosine": [],
        "base_residual_opposition": [],
        "residual_saturation": [],
        "final_action_saturation": [],
        "positive_progress": [],
        "near_goal": [],
        "obs_confidence": [],
        "obs_age": [],
        "obs_bearing_rate_valid": [],
        "camera_health": [],
        "lidar_health": [],
        "goal_confidence": [],
        "goal_measurement_age": [],
        "goal_camera_visible": [],
        "goal_depth_valid": [],
        "goal_lidar_valid": [],
        "goal_lidar_hits": [],
        "pursuer_sensor_valid": [],
        "pursuer_sensor_visible": [],
        "pursuer_sensor_stale": [],
        "pursuer_sensor_age": [],
        "pursuer_range_abs_error": [],
        "pursuer_range_sq_error": [],
        "pursuer_bearing_abs_error_deg": [],
        "pursuer_bearing_sq_error_deg": [],
        "pursuer_radial_rate_abs_error": [],
        "pursuer_radial_rate_sq_error": [],
        "pursuer_los_rate_abs_error": [],
        "pursuer_los_rate_sq_error": [],
    }

    previous_goal_distance = float(initial_geometry.get("initial_goal_distance", np.nan))
    while True:
        if baseline == "zero":
            act_dim = int(getattr(env.action_space, "shape", (1,))[0])
            action = np.zeros(act_dim, dtype=np.float32)
        elif baseline == "random":
            act_dim = int(getattr(env.action_space, "shape", (1,))[0])
            action = episode_rng.uniform(-1.0, 1.0, size=act_dim).astype(np.float32)
        else:
            action, _ = model.predict(obs, deterministic=bool(deterministic))

        obs, r, terminated, truncated, info = env.step(action)
        total += float(r)
        steps += 1
        last_info = info
        base_vec = _vec_from_info(info, "base_action")
        residual_vec = _vec_from_info(info, "residual_action")
        final_vec = _vec_from_info(info, "final_action")
        base_norm = float(np.linalg.norm(base_vec))
        residual_norm = float(np.linalg.norm(residual_vec))
        final_norm = float(np.linalg.norm(final_vec))
        traces["base_norm"].append(base_norm)
        traces["residual_norm"].append(residual_norm)
        traces["final_norm"].append(final_norm)
        if base_norm > 1e-6 and residual_norm > 1e-6:
            cosine = float(np.dot(base_vec, residual_vec) / (base_norm * residual_norm))
            traces["base_residual_cosine"].append(cosine)
            traces["base_residual_opposition"].append(float(cosine < -0.25))
        traces["residual_saturation"].append(float(np.max(np.abs(residual_vec)) >= 0.98))
        traces["final_action_saturation"].append(float(np.max(np.abs(final_vec)) >= 0.98))
        for key in REWARD_KEYS:
            if key in info:
                reward_sums[key] += float(info[key])
        for axis in ("x", "y", "w"):
            for prefix in ("final_action", "residual_action", "base_action"):
                key = f"{prefix}_{axis}"
                if key in info:
                    traces[f"abs_{key}"].append(abs(float(info[key])))
        if all(k in info for k in ("cmd_vx", "real_vx")):
            traces["cmd_real_vx_err"].append(abs(float(info["cmd_vx"]) - float(info["real_vx"])))
        if all(k in info for k in ("cmd_vy", "real_vy")):
            traces["cmd_real_vy_err"].append(abs(float(info["cmd_vy"]) - float(info["real_vy"])))
        if all(k in info for k in ("cmd_wz", "real_wz")):
            traces["cmd_real_wz_err"].append(abs(float(info["cmd_wz"]) - float(info["real_wz"])))
        for key in ("cmd_vx", "cmd_vy", "cmd_wz", "real_vx", "real_vy", "real_wz"):
            if key in info:
                traces[f"abs_{key}"].append(abs(float(info[key])))
        for key in ("d_goal", "dmin", "d1", "d2", "residual_base_ratio"):
            if key in info:
                traces[key].append(float(info[key]))
        current_goal_distance = float(info.get("d_goal", np.nan))
        if np.isfinite(previous_goal_distance) and np.isfinite(current_goal_distance):
            traces["positive_progress"].append(float(current_goal_distance < previous_goal_distance))
            traces["near_goal"].append(float(current_goal_distance < 2.0))
            previous_goal_distance = current_goal_distance
        for key in (
            "goal_confidence",
            "goal_measurement_age",
            "goal_camera_visible",
            "goal_depth_valid",
            "goal_lidar_valid",
            "goal_lidar_hits",
        ):
            if key in info:
                traces[key].append(float(info[key]))
        active_pursuer_count = int(info.get("num_pursuers", 2))
        for pursuer_index in range(1, active_pursuer_count + 1):
            prefix = f"pursuer{pursuer_index}_"
            traces["pursuer_sensor_valid"].append(float(info.get(prefix + "valid", False)))
            traces["pursuer_sensor_stale"].append(float(info.get(prefix + "stale", False)))
            age = float(info.get(prefix + "measurement_age", np.nan))
            if np.isfinite(age):
                traces["pursuer_sensor_age"].append(age)
            if bool(info.get(prefix + "sampled", False)):
                traces["pursuer_sensor_visible"].append(float(info.get(prefix + "visible", False)))
                if bool(info.get(prefix + "visible", False)):
                    error_specs = (
                        ("range_error", "pursuer_range_abs_error", "pursuer_range_sq_error", 1.0),
                        ("bearing_error", "pursuer_bearing_abs_error_deg", "pursuer_bearing_sq_error_deg", 180.0 / np.pi),
                        ("radial_rate_error", "pursuer_radial_rate_abs_error", "pursuer_radial_rate_sq_error", 1.0),
                        ("los_rate_error", "pursuer_los_rate_abs_error", "pursuer_los_rate_sq_error", 1.0),
                    )
                    for source, abs_key, sq_key, scale in error_specs:
                        value = float(info.get(prefix + source, np.nan)) * float(scale)
                        if np.isfinite(value):
                            traces[abs_key].append(abs(value))
                            traces[sq_key].append(value * value)
        obs_arr = np.asarray(obs, dtype=np.float32).reshape(-1)
        if obs_arr.size == 29:
            target_offsets = [0, 7] if active_pursuer_count == 1 else [0, 7, 14]
            traces["obs_confidence"].extend(float(obs_arr[offset + 5]) for offset in target_offsets)
            traces["obs_age"].extend(float(obs_arr[offset + 6]) for offset in target_offsets)
            traces["obs_bearing_rate_valid"].extend(
                float(abs(float(obs_arr[offset + 4])) > 1e-4) for offset in target_offsets
            )
            traces["camera_health"].append(float(obs_arr[27]))
            traces["lidar_health"].append(float(obs_arr[28]))

        if collect_steps:
            row = {
                "episode": episode_index,
                "seed": seed,
                "step": steps,
                "reward": float(r),
                "difficulty": float(info.get("difficulty", np.nan)),
                "goal_r": float(info.get("goal_r", np.nan)),
                "capture_r": float(info.get("capture_r", np.nan)),
                "sensor_mode": str(info.get("sensor_mode", "")),
                "base_beta": float(info.get("base_beta", np.nan)),
                "policy_scale": float(info.get("residual_scale", np.nan)),
                "d_goal": float(info.get("d_goal", np.nan)),
                "goal_bearing": float(info.get("heading_bearing_rad", np.nan)),
                "e_x": float(info.get("e_x", np.nan)),
                "e_y": float(info.get("e_y", np.nan)),
                "dmin": float(info.get("dmin", np.nan)),
                "sensor_dmin": float(info.get("sensor_dmin", np.nan)),
                "sensor_radial_rate": float(info.get("sensor_radial_rate", np.nan)),
                "sensor_threat_confidence": float(info.get("sensor_threat_confidence", np.nan)),
                "sensor_warning": float(info.get("sensor_warning", np.nan)),
                "d1": float(info.get("d1", np.nan)),
                "d2": float(info.get("d2", np.nan)),
                "base_vx": float(info.get("base_action_x", np.nan)),
                "base_vy": float(info.get("base_action_y", np.nan)),
                "base_wz": float(info.get("base_action_w", np.nan)),
                "residual_vx": float(info.get("residual_action_x", np.nan)),
                "residual_vy": float(info.get("residual_action_y", np.nan)),
                "residual_wz": float(info.get("residual_action_w", np.nan)),
                "composed_vx": float(info.get("composed_action_x", np.nan)),
                "composed_vy": float(info.get("composed_action_y", np.nan)),
                "composed_wz": float(info.get("composed_action_w", np.nan)),
                "projected_vx": float(info.get("projected_action_x", np.nan)),
                "projected_vy": float(info.get("projected_action_y", np.nan)),
                "projected_wz": float(info.get("projected_action_w", np.nan)),
                "final_vx": float(info.get("final_action_x", np.nan)),
                "final_vy": float(info.get("final_action_y", np.nan)),
                "final_wz": float(info.get("final_action_w", np.nan)),
                "cmd_vx": float(info.get("cmd_vx", np.nan)),
                "cmd_vy": float(info.get("cmd_vy", np.nan)),
                "cmd_wz": float(info.get("cmd_wz", np.nan)),
                "real_vx": float(info.get("real_vx", np.nan)),
                "real_vy": float(info.get("real_vy", np.nan)),
                "real_wz": float(info.get("real_wz", np.nan)),
                "heading_correction": float(info.get("heading_wz_blended_norm", np.nan)) - float(info.get("heading_wz_policy_norm", np.nan)),
                "heading_wz_policy_norm": float(info.get("heading_wz_policy_norm", np.nan)),
                "heading_wz_head_norm": float(info.get("heading_wz_head_norm", np.nan)),
                "heading_wz_blended_norm": float(info.get("heading_wz_blended_norm", np.nan)),
                "goal_confidence": float(info.get("goal_confidence", np.nan)),
                "goal_measurement_age": float(info.get("goal_measurement_age", np.nan)),
                "goal_camera_visible": bool(info.get("goal_camera_visible", False)),
                "goal_depth_valid": bool(info.get("goal_depth_valid", False)),
                "goal_lidar_valid": bool(info.get("goal_lidar_valid", False)),
                "goal_lidar_hits": int(info.get("goal_lidar_hits", 0)),
                "lidar_scan_active": bool(info.get("lidar_scan_active", False)),
                "pursuer_guidance_mode": str(info.get("pursuer_guidance_mode", "")),
                "done_goal": bool(info.get("done_goal", False)),
                "done_caught": bool(info.get("done_caught", False)),
                "done_oob": bool(info.get("done_oob", False)),
                "done_timeout": bool(info.get("done_timeout", False)),
            }
            for obs_i, obs_value in enumerate(np.asarray(obs, dtype=np.float32).reshape(-1)):
                row[f"obs_{obs_i:02d}"] = float(obs_value)
            for key in REWARD_KEYS:
                row[key] = float(info.get(key, 0.0))
            for pursuer_index in (1, 2):
                prefix = f"pursuer{pursuer_index}_"
                for key in (
                    "sampled", "visible", "camera_visible", "lidar_visible", "acquired",
                    "valid", "stale", "measurement_age",
                    "range_true", "range_meas", "range_error",
                    "bearing_true", "bearing_meas", "bearing_error",
                    "radial_rate_true", "radial_rate_meas", "radial_rate_error",
                    "los_rate_true", "los_rate_meas", "los_rate_error",
                    "closing_speed_meas", "lateral_accel_cmd", "turn_rate_cmd",
                    "cmd_vx_norm", "cmd_vy_norm", "cmd_wz_norm",
                ):
                    row[prefix + key] = info.get(prefix + key, np.nan)
            step_rows.append(row)

        if terminated or truncated:
            break

    metrics = {}
    for key, values in traces.items():
        metrics[key] = float(np.mean(values)) if values else np.nan
    metrics["trajectory_mean_goal_distance"] = metrics.pop("d_goal")
    metrics["trajectory_mean_pursuer_distance"] = metrics.pop("dmin")
    metrics["trajectory_mean_p1_distance"] = metrics.pop("d1")
    metrics["trajectory_mean_p2_distance"] = metrics.pop("d2")
    metrics["pursuer_range_rmse"] = float(np.sqrt(metrics.pop("pursuer_range_sq_error")))
    metrics["pursuer_bearing_rmse_deg"] = float(np.sqrt(metrics.pop("pursuer_bearing_sq_error_deg")))
    metrics["pursuer_radial_rate_rmse"] = float(np.sqrt(metrics.pop("pursuer_radial_rate_sq_error")))
    metrics["pursuer_los_rate_rmse"] = float(np.sqrt(metrics.pop("pursuer_los_rate_sq_error")))
    outcome = "goal" if bool(last_info.get("done_goal", False)) else (
        "caught" if bool(last_info.get("done_caught", False)) else (
            "oob" if bool(last_info.get("done_oob", False)) else (
                "timeout" if bool(last_info.get("done_timeout", False)) else "other"
            )
        )
    )
    result = {
        "seed": seed,
        "episode": episode_index,
        "reward": total,
        "steps": steps,
        "outcome": outcome,
        "goal": bool(last_info.get("done_goal", False)),
        "caught": bool(last_info.get("done_caught", False)),
        "oob": bool(last_info.get("done_oob", False)),
        "timeout": bool(last_info.get("done_timeout", False)),
        **initial_geometry,
        **metrics,
        "d_goal": float(last_info.get("d_goal", np.nan)),
        "final_goal_distance": float(last_info.get("d_goal", np.nan)),
        "min_goal_distance": float(np.nanmin(traces["d_goal"])) if traces["d_goal"] else float("nan"),
        "min_pursuer_distance": float(np.nanmin(traces["dmin"])) if traces["dmin"] else float("nan"),
        "min_p1_distance": float(np.nanmin(traces["d1"])) if traces["d1"] else float("nan"),
        "min_p2_distance": float(np.nanmin(traces["d2"])) if traces["d2"] else float("nan"),
        "time_to_goal": float(steps) if bool(last_info.get("done_goal", False)) else float("nan"),
        "caught_step": float(steps) if bool(last_info.get("done_caught", False)) else float("nan"),
        "termination_step": int(steps),
        "dmin": float(last_info.get("dmin", np.nan)),
    }
    initial_distance = float(initial_geometry.get("initial_goal_distance", np.nan))
    final_distance = float(result["final_goal_distance"])
    denominator = max(1e-6, initial_distance - float(getattr(env.unwrapped.params, "goal_r", 0.30)))
    result["progress_ratio"] = float(np.clip((initial_distance - final_distance) / denominator, -1.0, 1.0))
    result["positive_progress_rate"] = float(metrics.get("positive_progress", np.nan))
    result["near_goal_rate"] = float(metrics.get("near_goal", np.nan))
    result.update(reward_sums)
    if collect_steps:
        result["_step_rows"] = step_rows
    return result


def mean_metric(rows, key):
    values = [float(r[key]) for r in rows if key in r and np.isfinite(float(r[key]))]
    return float(np.mean(values)) if values else float("nan")


def write_csv(path, rows, skip_private=True):
    if not path or not rows:
        return
    keys = []
    for row in rows:
        for key in row:
            if skip_private and str(key).startswith("_"):
                continue
            if key not in keys:
                keys.append(key)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in keys})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["model1", "model2"])
    ap.add_argument("--model_path", default=None)
    ap.add_argument("--baseline", default="model", choices=["model", "zero", "random"])
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--episode_csv", default=None)
    ap.add_argument("--step_csv", default=None)
    ap.add_argument("--summary_csv", default=None)
    ap.add_argument("--collect_steps", action="store_true")
    ap.add_argument("--max_episode_steps", type=int, default=2000)
    ap.add_argument("--frame_stack", type=int, default=1)
    ap.add_argument("--difficulty", type=float, default=1.0)
    ap.add_argument("--goal_r", type=float, default=0.30)
    ap.add_argument("--capture_r", type=float, default=0.80)
    ap.add_argument("--heading_enabled", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--heading_position", type=str, default="post_projection", choices=["post_projection"])
    ap.add_argument("--heading_alpha", type=float, default=0.15)
    ap.add_argument("--heading_kp", type=float, default=0.30)
    ap.add_argument("--heading_kd", type=float, default=0.05)
    ap.add_argument("--heading_deadband_deg", type=float, default=4.0)
    ap.add_argument("--heading_conf_min", type=float, default=0.40)
    ap.add_argument("--heading_age_max_s", type=float, default=0.25)
    ap.add_argument("--heading_sign", type=float, default=-1.0)
    ap.add_argument("--reward_mode", type=str, default="legacy", choices=["legacy", "m1_v3_potential", "m1_v4_delta", "m1_v4_formal", "m1_v5_balanced", "v6_direct_avoid"])
    ap.add_argument("--v4_reward_variant", choices=["goal_only", "balanced"], default="goal_only")
    ap.add_argument("--v4_goal_progress_w", type=float, default=4.0)
    ap.add_argument("--v4_goal_progress_norm_m", type=float, default=0.006)
    ap.add_argument("--v4_goal_component_clip", type=float, default=4.0)
    ap.add_argument("--v4_safety_improvement_w", type=float, default=0.0)
    ap.add_argument("--v4_safety_delta_scale", type=float, default=0.10)
    ap.add_argument("--v4_boundary_penalty_w", type=float, default=0.0)
    ap.add_argument("--v4_boundary_recovery_w", type=float, default=0.0)
    ap.add_argument("--v4_boundary_recovery_scale_m", type=float, default=0.10)
    ap.add_argument("--v4_formal_progress_w", type=float, default=1.20)
    ap.add_argument("--v4_formal_progress_norm_m", type=float, default=0.006)
    ap.add_argument("--v4_formal_safety_dmin_w", type=float, default=0.0)
    ap.add_argument("--v4_formal_safety_ttc_w", type=float, default=0.0)
    ap.add_argument("--v4_formal_safety_risk_w", type=float, default=0.0)
    ap.add_argument("--v4_formal_intercept_clear_bonus", type=float, default=0.0)
    ap.add_argument("--v4_formal_intercept_enter_risk", type=float, default=0.65)
    ap.add_argument("--v4_formal_intercept_clear_risk", type=float, default=0.30)
    ap.add_argument("--v4_formal_intercept_max_goal_regress_m", type=float, default=0.35)
    ap.add_argument("--v4_formal_intercept_cooldown_steps", type=int, default=120)
    ap.add_argument("--v4_formal_boundary_w", "--v4-formal-boundary-w", dest="v4_formal_boundary_w", type=float, default=0.0)
    ap.add_argument("--v4_formal_boundary_critical_occupancy", "--v4-formal-boundary-critical-occupancy", dest="v4_formal_boundary_critical_occupancy", type=float, default=0.0)
    ap.add_argument("--v4_formal_step_cost", "--v4-formal-step-cost", dest="v4_formal_step_cost", type=float, default=0.05)
    ap.add_argument("--v5_goal_progress_per_m", type=float, default=250.0)
    ap.add_argument("--v5_risk_cost_w", type=float, default=120.0)
    ap.add_argument("--v5_boundary_cost_w", type=float, default=120.0)
    ap.add_argument("--v5_step_cost", type=float, default=0.01)
    ap.add_argument("--v5_control_cost_w", type=float, default=0.005)
    ap.add_argument("--v5_action_delta_w", type=float, default=0.005)
    ap.add_argument("--v3_gamma", type=float, default=0.999)
    ap.add_argument("--v3_goal_scale_m", type=float, default=8.0)
    ap.add_argument("--v3_goal_potential_w", type=float, default=400.0)
    ap.add_argument("--v3_goal_risk_attenuation", type=float, default=0.20)
    ap.add_argument("--v3_goal_component_clip", type=float, default=4.0)
    ap.add_argument("--v3_safety_potential_w", type=float, default=220.0)
    ap.add_argument("--v3_safety_dmin_scale_m", type=float, default=2.5)
    ap.add_argument("--v3_safety_ttc_clip_s", type=float, default=6.0)
    ap.add_argument("--v3_safety_dmin_mix", type=float, default=0.40)
    ap.add_argument("--v3_safety_ttc_mix", type=float, default=0.30)
    ap.add_argument("--v3_safety_risk_mix", type=float, default=0.30)
    ap.add_argument("--v3_safety_component_clip", type=float, default=2.0)
    ap.add_argument("--v3_risk_gate_low", type=float, default=0.30)
    ap.add_argument("--v3_risk_gate_high", type=float, default=0.60)
    ap.add_argument("--v3_risk_ema_alpha", type=float, default=0.25)
    ap.add_argument("--v3_boundary_warning_m", type=float, default=1.20)
    ap.add_argument("--v3_boundary_critical_m", type=float, default=0.50)
    ap.add_argument("--v3_boundary_potential_w", type=float, default=180.0)
    ap.add_argument("--v3_boundary_component_clip", type=float, default=6.0)
    ap.add_argument("--v3_boundary_occupancy_w", type=float, default=2.0)
    ap.add_argument("--v3_near_goal_2m_bonus", type=float, default=50.0)
    ap.add_argument("--v3_near_goal_1m_bonus", type=float, default=100.0)
    ap.add_argument("--v3_control_cost_w", type=float, default=0.01)
    ap.add_argument("--v3_action_delta_w", type=float, default=0.01)
    ap.add_argument("--curriculum_eval", action="store_true")
    ap.add_argument("--res_scale", type=float, default=None)
    ap.add_argument("--residual_scale", type=float, default=None)
    ap.add_argument("--base_beta", type=float, default=None)
    ap.add_argument("--policy_scale", type=float, default=None)
    ap.add_argument("--pn_gain_evader", type=float, default=None)
    ap.add_argument("--guidance_base", type=str, default=None, choices=["pn", "lowspeed", "lowspeed_vf", "lowspeed_weakpn", "lowspeed_vf_weakpn", "multibase", "multibase_v2_ttc", "multibase_v2_gap_hold", "direct_goal_truth"])
    ap.add_argument("--sensor_mode", type=str, default=None, choices=["legacy", "realistic", "synthetic", "raycast", "field_fusion", "rtx", "ros_replay"])
    ap.add_argument("--field_network_timeout_s", type=float, default=0.40)
    ap.add_argument("--field_network_hz", type=float, default=20.0)
    ap.add_argument("--field_network_dropout", type=float, default=0.03)
    ap.add_argument("--field_lidar_dropout", type=float, default=0.03)
    ap.add_argument("--field_camera_dropout", type=float, default=0.08)
    ap.add_argument("--field_initial_position_std_m", type=float, default=0.06)
    ap.add_argument("--field_initial_yaw_std_deg", type=float, default=4.0)
    ap.add_argument("--field_odom_v_scale_std", type=float, default=0.08)
    ap.add_argument("--field_odom_w_scale_std", type=float, default=0.10)
    ap.add_argument("--field_burst_start_prob_per_s", type=float, default=0.015)
    ap.add_argument("--base_goal_w", type=float, default=None)
    ap.add_argument("--base_avoid_w", type=float, default=None)
    ap.add_argument("--base_gap_w", type=float, default=None)
    ap.add_argument("--base_pn_w", type=float, default=None)
    ap.add_argument("--base_near_goal_goal_w", type=float, default=None)
    ap.add_argument("--base_near_goal_avoid_w", type=float, default=None)
    ap.add_argument("--base_safe_radius", type=float, default=None)
    ap.add_argument("--base_heading_gain", type=float, default=None)
    ap.add_argument("--safety_w", type=float, default=None)
    ap.add_argument("--danger_w", type=float, default=None)
    ap.add_argument("--danger_dist_penalty_w", type=float, default=None)
    ap.add_argument("--R_GOAL", type=float, default=None)
    ap.add_argument("--R_CAUGHT", type=float, default=None)
    ap.add_argument("--R_OOB", type=float, default=None)
    ap.add_argument("--R_TIMEOUT", type=float, default=None)
    ap.add_argument("--reward_clip_abs", type=float, default=None)
    ap.add_argument("--early_caught_alpha", type=float, default=None)
    ap.add_argument("--anti_capture_warning_margin", type=float, default=None)
    ap.add_argument("--anti_capture_closing_w", type=float, default=None)
    ap.add_argument("--anti_capture_escape_w", type=float, default=None)
    ap.add_argument("--anti_capture_speed_scale", type=float, default=None)
    ap.add_argument("--anti_capture_min_confidence", type=float, default=None)
    ap.add_argument("--anti_capture_max_age_norm", type=float, default=None)
    ap.add_argument("--safe_speed_budget", type=float, default=None)
    ap.add_argument("--moderate_risk_speed_budget", type=float, default=None)
    ap.add_argument("--high_risk_speed_budget", type=float, default=None)
    ap.add_argument("--goal_approach_radius", type=float, default=None)
    ap.add_argument("--goal_approach_min_speed_scale", type=float, default=None)
    ap.add_argument("--goal_approach_turn_rate_scale", type=float, default=None)
    ap.add_argument("--align_w", type=float, default=None)
    ap.add_argument("--ctrl_cost", type=float, default=None)
    ap.add_argument("--progress_w", type=float, default=None)
    ap.add_argument("--goal_time_w", type=float, default=None)
    ap.add_argument("--timeout_dist_w", type=float, default=None)
    ap.add_argument("--near_goal_w", type=float, default=None)
    ap.add_argument("--near_goal_radius", type=float, default=None)
    ap.add_argument("--near_goal_time_w", type=float, default=None)
    ap.add_argument("--near_goal_heading_w", type=float, default=None)
    ap.add_argument("--seed", type=int, default=700000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--radar_range", type=float, default=None)
    ap.add_argument("--radar_fov_deg", type=float, default=None)
    ap.add_argument("--radar_range_noise", type=float, default=None)
    ap.add_argument("--radar_bearing_noise_deg", type=float, default=None)
    ap.add_argument("--radar_rate_noise", type=float, default=None)
    ap.add_argument("--radar_dropout", type=float, default=None)
    ap.add_argument("--camera_range", type=float, default=None)
    ap.add_argument("--camera_fov_deg", type=float, default=None)
    ap.add_argument("--camera_vfov_deg", type=float, default=None)
    ap.add_argument("--camera_bearing_noise_deg", type=float, default=None)
    ap.add_argument("--camera_rate_noise", type=float, default=None)
    ap.add_argument("--camera_box_noise", type=float, default=None)
    ap.add_argument("--camera_dropout", type=float, default=None)
    ap.add_argument("--hsv_marker_size", type=float, default=None)
    ap.add_argument("--hsv_min_marker_fraction", type=float, default=None)
    ap.add_argument("--sensor_global_obs", action="store_true")
    ap.add_argument("--realistic_env", action="store_true")

    ap.add_argument("--hsv_sim_camera", action="store_true")
    ap.add_argument("--hsv_image_width", type=int, default=None)
    ap.add_argument("--hsv_image_height", type=int, default=None)
    ap.add_argument("--hsv_pixel_noise_std", type=float, default=None)
    ap.add_argument("--hsv_blur_kernel", type=int, default=None)
    ap.add_argument("--hsv_occlusion_prob", type=float, default=None)
    ap.add_argument("--hsv_false_blob_prob", type=float, default=None)
    ap.add_argument("--hsv_brightness_randomization", type=float, default=None)
    ap.add_argument("--hsv_saturation_randomization", type=float, default=None)
    ap.add_argument("--real_device_bridge", action="store_true")
    ap.add_argument("--drive_model", choices=["ackermann", "mecanum"], default="ackermann")
    ap.add_argument("--obs_contract", choices=["legacy17", "mecanum_v1"], default="legacy17")
    ap.add_argument("--action_contract", choices=["legacy1d", "twist_v1"], default="legacy1d")
    ap.add_argument("--device_calibration", type=str, default=None)
    ap.add_argument("--randomization_config", type=str, default=None)
    ap.add_argument("--obs_range_scale", type=float, default=None)
    ap.add_argument("--obs_radial_rate_scale", type=float, default=None)
    ap.add_argument("--obs_bearing_rate_scale", type=float, default=None)
    ap.add_argument("--obs_speed_scale", type=float, default=None)
    ap.add_argument("--obs_yaw_rate_scale", type=float, default=None)
    ap.add_argument("--lidar_scan_enabled", action="store_true")
    ap.add_argument("--lidar_num_beams", type=int, default=None)
    ap.add_argument("--lidar_angle_min_deg", type=float, default=None)
    ap.add_argument("--lidar_angle_max_deg", type=float, default=None)
    ap.add_argument("--lidar_range_min", type=float, default=None)
    ap.add_argument("--lidar_range_max", type=float, default=None)
    ap.add_argument("--lidar_range_resolution", type=float, default=None)
    ap.add_argument("--lidar_object_radius", type=float, default=None)
    ap.add_argument("--lidar_goal_reflector", action="store_true")
    ap.add_argument("--ackermann_enabled", action="store_true")
    ap.add_argument("--ackermann_wheelbase", type=float, default=None)
    ap.add_argument("--ackermann_max_steer_deg", type=float, default=None)
    ap.add_argument("--ackermann_servo_resolution_deg", type=float, default=None)
    ap.add_argument("--ackermann_action_enabled", action="store_true")
    ap.add_argument("--ackermann_min_speed", type=float, default=None)
    ap.add_argument("--ackermann_max_speed", type=float, default=None)
    ap.add_argument("--speed_randomization", type=float, default=None)
    ap.add_argument("--accel_randomization", type=float, default=None)
    ap.add_argument("--tau_randomization", type=float, default=None)
    ap.add_argument("--action_delay_steps", type=int, default=None)
    ap.add_argument("--action_rate_limit", type=float, default=None)
    ap.add_argument("--action_deadband", type=float, default=None)
    ap.add_argument("--action_noise_std", type=float, default=None)
    ap.add_argument("--actuator_bias_std", type=float, default=None)
    ap.add_argument("--yaw_rate_scale_randomization", type=float, default=None)
    ap.add_argument("--slip_angle_std_deg", type=float, default=None)
    ap.add_argument("--velocity_noise_std", type=float, default=None)
    ap.add_argument("--global_pos_noise", type=float, default=None)
    ap.add_argument("--global_heading_noise_deg", type=float, default=None)
    ap.add_argument("--global_rate_noise", type=float, default=None)
    ap.add_argument("--initial_pose_noise", type=float, default=None)
    ap.add_argument("--initial_heading_noise_deg", type=float, default=None)
    ap.add_argument("--initial_yaw_span_deg", type=float, default=None)
    ap.add_argument("--tire_static_friction", type=float, default=None)
    ap.add_argument("--tire_dynamic_friction", type=float, default=None)
    ap.add_argument("--tire_friction_randomization", type=float, default=None)
    ap.add_argument("--lateral_friction_reserve", type=float, default=None)
    ap.add_argument("--longitudinal_tau", type=float, default=None)
    ap.add_argument("--longitudinal_accel_limit", type=float, default=None)
    ap.add_argument("--brake_accel_limit", type=float, default=None)
    ap.add_argument("--rolling_resistance_coeff", type=float, default=None)
    ap.add_argument("--air_drag_coeff", type=float, default=None)
    ap.add_argument("--frontal_area", type=float, default=None)
    ap.add_argument("--yaw_rate_tau", type=float, default=None)
    ap.add_argument("--yaw_inertia_randomization", type=float, default=None)
    ap.add_argument("--sensor_latency_steps", type=int, default=None)
    ap.add_argument("--car_mass", type=float, default=None)
    ap.add_argument("--car_length", type=float, default=None)
    ap.add_argument("--car_width", type=float, default=None)
    ap.add_argument("--car_height", type=float, default=None)
    ap.add_argument("--ground_static_friction", type=float, default=None)
    ap.add_argument("--ground_dynamic_friction", type=float, default=None)
    ap.add_argument("--ground_restitution", type=float, default=None)
    ap.add_argument("--gravity", type=float, default=None)
    ap.add_argument("--air_density", type=float, default=None)
    ap.add_argument("--yaw_inertia_kgm2", type=float, default=None)
    ap.add_argument("--tire_slip_gain_deg", type=float, default=None)
    ap.add_argument("--linear_damping", type=float, default=None)
    ap.add_argument("--angular_damping", type=float, default=None)
    ap.add_argument("--solver_position_iterations", type=int, default=None)
    ap.add_argument("--solver_velocity_iterations", type=int, default=None)
    ap.add_argument("--physics_dt", type=float, default=None)
    ap.add_argument("--fixed_initial_yaw_offset_deg", type=float, default=None)
    ap.add_argument("--m1_brick_scene", action="store_true")
    ap.add_argument("--m1_tile_size", type=float, default=None)
    ap.add_argument("--m1_field_tiles", type=int, default=None)
    ap.add_argument("--m1_start_margin_tiles", type=float, default=None)
    ap.add_argument("--m1_pos_noise", type=float, default=None)
    ap.add_argument("--m1_evader_offset_x", type=float, default=None)
    ap.add_argument("--m1_evader_offset_y", type=float, default=None)
    ap.add_argument("--m1_pursuer_distance", type=float, default=None)
    ap.add_argument("--m1_pursuer_distance_noise", type=float, default=None)
    ap.add_argument("--m1_intercept_angle_deg", type=float, default=None)
    ap.add_argument("--m1_intercept_angle_noise_deg", type=float, default=None)
    ap.add_argument("--m1_num_pursuers", type=int, choices=[1, 2], default=2)
    ap.add_argument(
        "--m1_scene_distribution",
        choices=["legacy", "formation_v6_train", "formation_v6_eval", "formation_v6_test", "formation_v8_easy", "formation_v8_bootstrap"],
        default="legacy",
    )
    ap.add_argument("--m1_single_pursuer_angle_center_deg", type=float, default=0.0)
    ap.add_argument("--m1_single_pursuer_angle_noise_deg", type=float, default=8.0)
    ap.add_argument("--m1_turn_forward_speed", type=float, default=None)
    ap.add_argument("--m1_max_yaw_rate", type=float, default=None)
    ap.add_argument("--mecanum_vx_max", type=float, default=None)
    ap.add_argument("--mecanum_vy_max", type=float, default=None)
    ap.add_argument("--mecanum_wz_max", type=float, default=None)
    ap.add_argument("--mecanum_vx_accel", type=float, default=None)
    ap.add_argument("--mecanum_vy_accel", type=float, default=None)
    ap.add_argument("--mecanum_wz_accel", type=float, default=None)
    ap.add_argument("--mecanum_vx_decel", type=float, default=None)
    ap.add_argument("--mecanum_vy_decel", type=float, default=None)
    ap.add_argument("--mecanum_wz_decel", type=float, default=None)
    ap.add_argument("--mecanum_vx_tau", type=float, default=None)
    ap.add_argument("--mecanum_vy_tau", type=float, default=None)
    ap.add_argument("--mecanum_wz_tau", type=float, default=None)
    ap.add_argument("--mecanum_deadband", type=float, default=None)
    ap.add_argument("--mecanum_vx_deadband", type=float, default=None)
    ap.add_argument("--mecanum_vy_deadband", type=float, default=None)
    ap.add_argument("--mecanum_wz_deadband", type=float, default=None)
    ap.add_argument("--mecanum_delay_ms", type=float, default=None)
    ap.add_argument("--mecanum_vx_delay_ms", type=float, default=None)
    ap.add_argument("--mecanum_vy_delay_ms", type=float, default=None)
    ap.add_argument("--mecanum_wz_delay_ms", type=float, default=None)
    ap.add_argument("--mecanum_vx_bias_std", type=float, default=None)
    ap.add_argument("--mecanum_vy_bias_std", type=float, default=None)
    ap.add_argument("--mecanum_wz_bias_std", type=float, default=None)
    ap.add_argument("--mecanum_vx_noise_std", type=float, default=None)
    ap.add_argument("--mecanum_vy_noise_std", type=float, default=None)
    ap.add_argument("--mecanum_wz_noise_std", type=float, default=None)
    ap.add_argument("--mecanum_additive_noise_vx", type=float, default=None)
    ap.add_argument("--mecanum_additive_noise_vy", type=float, default=None)
    ap.add_argument("--mecanum_additive_noise_wz", type=float, default=None)
    ap.add_argument("--mecanum_slip_randomization", type=float, default=None)
    ap.add_argument("--mecanum_vy_efficiency", type=float, default=None)
    ap.add_argument("--mecanum_cross_coupling", type=float, default=None)
    for i in range(3):
        for j in range(3):
            ap.add_argument(f"--mecanum_slip_m{i}{j}", type=float, default=None)
    ap.add_argument("--pursuer_speed_ratio", type=float, default=None)
    ap.add_argument("--pursuer_guidance_mode", choices=["global_pure_pursuit", "sensor_pn"], default="global_pure_pursuit")
    ap.add_argument("--pursuer_pn_gain", type=float, default=None)
    ap.add_argument("--pursuer_sensor_hz", type=float, default=None)
    ap.add_argument("--pursuer_sensor_range_min", type=float, default=None)
    ap.add_argument("--pursuer_sensor_range_max", type=float, default=None)
    ap.add_argument("--pursuer_sensor_rgb_range", type=float, default=None)
    ap.add_argument("--pursuer_sensor_fov_deg", type=float, default=None)
    ap.add_argument("--pursuer_sensor_range_noise", type=float, default=None)
    ap.add_argument("--pursuer_sensor_bearing_noise_deg", type=float, default=None)
    ap.add_argument("--pursuer_sensor_dropout", type=float, default=None)
    ap.add_argument("--pursuer_sensor_los_alpha", type=float, default=None)
    ap.add_argument("--pursuer_sensor_stale_timeout", type=float, default=None)
    ap.add_argument("--pursuer_sensor_reacquire_timeout", type=float, default=None)
    ap.add_argument("--pursuer_sensor_lidar_track", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--obs_camera_dropout", type=float, default=None)
    ap.add_argument("--obs_lidar_dropout", type=float, default=None)
    ap.add_argument("--obs_range_noise_std", type=float, default=None)
    ap.add_argument("--obs_bearing_noise_deg", type=float, default=None)
    ap.add_argument("--obs_radial_rate_noise_std", type=float, default=None)
    ap.add_argument("--obs_max_measurement_age", type=float, default=None)
    ap.add_argument("--obs_camera_hz", type=float, default=None)
    ap.add_argument("--obs_lidar_hz", type=float, default=None)
    ap.add_argument("--obs_imu_hz", type=float, default=None)
    ap.add_argument("--obs_odom_hz", type=float, default=None)
    ap.add_argument("--obs_camera_jitter_std", type=float, default=None)
    ap.add_argument("--obs_lidar_jitter_std", type=float, default=None)
    ap.add_argument("--obs_imu_jitter_std", type=float, default=None)
    ap.add_argument("--obs_odom_jitter_std", type=float, default=None)
    ap.add_argument("--obs_self_v_noise_std", type=float, default=None)
    ap.add_argument("--obs_self_wz_noise_std", type=float, default=None)
    ap.add_argument("--obs_self_bias_walk_std", type=float, default=None)
    args = ap.parse_args()
    speed_budgets = (
        1.0 if args.safe_speed_budget is None else float(args.safe_speed_budget),
        0.75 if args.moderate_risk_speed_budget is None else float(args.moderate_risk_speed_budget),
        0.60 if args.high_risk_speed_budget is None else float(args.high_risk_speed_budget),
    )
    if not all(0.0 < value <= 1.0 for value in speed_budgets):
        raise SystemExit("speed budgets must be in (0, 1]")
    if not speed_budgets[0] >= speed_budgets[1] >= speed_budgets[2]:
        raise SystemExit("speed budgets must satisfy safe >= moderate-risk >= high-risk")
    if int(args.frame_stack) < 1:
        raise SystemExit("--frame_stack must be at least 1")
    use_mecanum = bool(
        args.m1_brick_scene
        or args.drive_model == "mecanum"
        or args.obs_contract == "mecanum_v1"
        or args.action_contract == "twist_v1"
    )
    if use_mecanum:
        args.drive_model = "mecanum"
        args.obs_contract = "mecanum_v1"
        args.action_contract = "twist_v1"
        if bool(args.sensor_global_obs):
            raise SystemExit("--drive_model mecanum forbids --sensor_global_obs; use mecanum_v1 camera/lidar/IMU/odometry observations only")
        args.real_device_bridge = False
        args.ackermann_enabled = False
        args.ackermann_action_enabled = False
        args.hsv_sim_camera = False
        args.lidar_scan_enabled = False
    if args.sensor_mode in ("rtx", "ros_replay"):
        raise SystemExit(f"--sensor_mode {args.sensor_mode} is not implemented in mecanum_env_v1 Stage A; use synthetic/raycast or add the Stage C/D bridge.")
    if args.sensor_mode == "realistic":
        args.realistic_env = True
    if args.sensor_mode in ("synthetic", "raycast"):
        args.realistic_env = True
    if args.residual_scale is not None and args.res_scale is None:
        args.res_scale = float(args.residual_scale)
    if args.policy_scale is None and args.res_scale is not None:
        args.policy_scale = float(args.res_scale)

    if bool(args.m1_brick_scene):
        if args.sensor_mode is None:
            args.sensor_mode = "raycast"
            args.realistic_env = True
        if args.device_calibration is None:
            args.device_calibration = "mecanum_device_params.yaml"
        model_path = Path(args.model_path).resolve() if args.model_path else None
        internal_course_ckpt = bool(
            model_path
            and model_path.parent.name == "ckpt"
            and model_path.parent.parent.name == "external_eval"
        )
        curriculum_eval = bool(args.curriculum_eval or internal_course_ckpt)
        if float(args.goal_r) <= 0.0:
            raise SystemExit("--goal_r must be positive")
        if float(args.capture_r) <= 0.0:
            raise SystemExit("--capture_r must be positive")

    model = None
    if args.baseline == "model":
        model, model_type = load_model(args.model_path, args.device)
        print("[Load]", model_type, args.model_path)

    param_kwargs = dict(
        goal_r=args.goal_r,
        capture_r=args.capture_r,
        realistic_env=bool(args.realistic_env),
        hsv_camera_enabled=bool(args.hsv_sim_camera),
        sensor_global_obs=bool(args.sensor_global_obs),
        heading_position=str(args.heading_position),
        heading_enabled=bool(args.heading_enabled),
        heading_alpha=float(args.heading_alpha),
        heading_kp=float(args.heading_kp),
        heading_kd=float(args.heading_kd),
        heading_deadband_deg=float(args.heading_deadband_deg),
        heading_conf_min=float(args.heading_conf_min),
        heading_age_max_s=float(args.heading_age_max_s),
        heading_sign=float(args.heading_sign),
        reward_mode=str(args.reward_mode),
        v3_gamma=float(args.v3_gamma),
        v3_goal_scale_m=float(args.v3_goal_scale_m),
        v3_goal_potential_w=float(args.v3_goal_potential_w),
        v3_goal_risk_attenuation=float(args.v3_goal_risk_attenuation),
        v3_goal_component_clip=float(args.v3_goal_component_clip),
        v3_safety_potential_w=float(args.v3_safety_potential_w),
        v3_safety_dmin_scale_m=float(args.v3_safety_dmin_scale_m),
        v3_safety_ttc_clip_s=float(args.v3_safety_ttc_clip_s),
        v3_safety_dmin_mix=float(args.v3_safety_dmin_mix),
        v3_safety_ttc_mix=float(args.v3_safety_ttc_mix),
        v3_safety_risk_mix=float(args.v3_safety_risk_mix),
        v3_safety_component_clip=float(args.v3_safety_component_clip),
        v3_risk_gate_low=float(args.v3_risk_gate_low),
        v3_risk_gate_high=float(args.v3_risk_gate_high),
        v3_risk_ema_alpha=float(args.v3_risk_ema_alpha),
        v3_boundary_warning_m=float(args.v3_boundary_warning_m),
        v3_boundary_critical_m=float(args.v3_boundary_critical_m),
        v3_boundary_potential_w=float(args.v3_boundary_potential_w),
        v3_boundary_component_clip=float(args.v3_boundary_component_clip),
        v3_boundary_occupancy_w=float(args.v3_boundary_occupancy_w),
        v3_near_goal_2m_bonus=float(args.v3_near_goal_2m_bonus),
        v3_near_goal_1m_bonus=float(args.v3_near_goal_1m_bonus),
        v3_control_cost_w=float(args.v3_control_cost_w),
        v3_action_delta_w=float(args.v3_action_delta_w),
        v4_reward_variant=str(args.v4_reward_variant),
        v4_goal_progress_w=float(args.v4_goal_progress_w),
        v4_goal_progress_norm_m=float(args.v4_goal_progress_norm_m),
        v4_goal_component_clip=float(args.v4_goal_component_clip),
        v4_safety_improvement_w=float(args.v4_safety_improvement_w),
        v4_safety_delta_scale=float(args.v4_safety_delta_scale),
        v4_boundary_penalty_w=float(args.v4_boundary_penalty_w),
        v4_boundary_recovery_w=float(args.v4_boundary_recovery_w),
        v4_boundary_recovery_scale_m=float(args.v4_boundary_recovery_scale_m),
        v4_formal_progress_w=float(args.v4_formal_progress_w),
        v4_formal_progress_norm_m=float(args.v4_formal_progress_norm_m),
        v4_formal_safety_dmin_w=float(args.v4_formal_safety_dmin_w),
        v4_formal_safety_ttc_w=float(args.v4_formal_safety_ttc_w),
        v4_formal_safety_risk_w=float(args.v4_formal_safety_risk_w),
        v4_formal_intercept_clear_bonus=float(args.v4_formal_intercept_clear_bonus),
        v4_formal_intercept_enter_risk=float(args.v4_formal_intercept_enter_risk),
        v4_formal_intercept_clear_risk=float(args.v4_formal_intercept_clear_risk),
        v4_formal_intercept_max_goal_regress_m=float(args.v4_formal_intercept_max_goal_regress_m),
        v4_formal_intercept_cooldown_steps=int(args.v4_formal_intercept_cooldown_steps),
        v4_formal_boundary_w=float(args.v4_formal_boundary_w),
        v4_formal_boundary_critical_occupancy=float(args.v4_formal_boundary_critical_occupancy),
        v4_formal_step_cost=float(args.v4_formal_step_cost),
        v5_goal_progress_per_m=float(args.v5_goal_progress_per_m),
        v5_risk_cost_w=float(args.v5_risk_cost_w),
        v5_boundary_cost_w=float(args.v5_boundary_cost_w),
        v5_step_cost=float(args.v5_step_cost),
        v5_control_cost_w=float(args.v5_control_cost_w),
        v5_action_delta_w=float(args.v5_action_delta_w),
    )
    if use_mecanum:
        param_kwargs.update(load_mecanum_param_overrides(args.device_calibration, args.randomization_config))
        param_kwargs["pursuer_guidance_mode"] = str(args.pursuer_guidance_mode)
        if args.pursuer_speed_ratio is None:
            param_kwargs.pop("pursuer_speed_ratio", None)
        if args.sensor_mode is not None:
            param_kwargs["sensor_mode"] = str(args.sensor_mode)
        if str(param_kwargs.get("sensor_mode", "")).lower() in ("synthetic", "raycast", "field_fusion"):
            param_kwargs["realistic_env"] = True
    if bool(args.real_device_bridge):
        param_kwargs["real_device_bridge"] = True
        param_kwargs["hsv_camera_enabled"] = True
        param_kwargs["lidar_scan_enabled"] = True
        param_kwargs["ackermann_enabled"] = True
    if bool(args.lidar_scan_enabled):
        param_kwargs["lidar_scan_enabled"] = True
    if bool(args.lidar_goal_reflector):
        param_kwargs["lidar_goal_reflector"] = True
    if bool(args.ackermann_enabled):
        param_kwargs["ackermann_enabled"] = True
    if bool(args.ackermann_action_enabled):
        param_kwargs["ackermann_action_enabled"] = True
    for name in ["speed_randomization", "accel_randomization", "tau_randomization", "action_delay_steps", "action_rate_limit", "action_deadband", "action_noise_std", "actuator_bias_std", "yaw_rate_scale_randomization", "slip_angle_std_deg", "velocity_noise_std", "global_pos_noise", "global_heading_noise_deg", "global_rate_noise", "initial_pose_noise", "initial_heading_noise_deg", "initial_yaw_span_deg", "tire_static_friction", "tire_dynamic_friction", "tire_friction_randomization", "lateral_friction_reserve", "longitudinal_tau", "longitudinal_accel_limit", "brake_accel_limit", "rolling_resistance_coeff", "air_drag_coeff", "frontal_area", "yaw_rate_tau", "yaw_inertia_randomization", "sensor_latency_steps", "car_mass", "car_length", "car_width", "car_height", "ground_static_friction", "ground_dynamic_friction", "ground_restitution", "gravity", "air_density", "yaw_inertia_kgm2", "tire_slip_gain_deg", "linear_damping", "angular_damping", "solver_position_iterations", "solver_velocity_iterations", "physics_dt", "fixed_initial_yaw_offset_deg", "m1_tile_size", "m1_field_tiles", "m1_start_margin_tiles", "m1_pos_noise", "m1_pursuer_distance", "m1_pursuer_distance_noise", "m1_intercept_angle_deg", "m1_intercept_angle_noise_deg", "m1_turn_forward_speed", "m1_max_yaw_rate", "mecanum_vx_max", "mecanum_vy_max", "mecanum_wz_max", "mecanum_vx_accel", "mecanum_vy_accel", "mecanum_wz_accel", "mecanum_vx_decel", "mecanum_vy_decel", "mecanum_wz_decel", "mecanum_vx_tau", "mecanum_vy_tau", "mecanum_wz_tau", "mecanum_deadband", "mecanum_vx_deadband", "mecanum_vy_deadband", "mecanum_wz_deadband", "mecanum_delay_ms", "mecanum_vx_delay_ms", "mecanum_vy_delay_ms", "mecanum_wz_delay_ms", "mecanum_vx_bias_std", "mecanum_vy_bias_std", "mecanum_wz_bias_std", "mecanum_vx_noise_std", "mecanum_vy_noise_std", "mecanum_wz_noise_std", "mecanum_additive_noise_vx", "mecanum_additive_noise_vy", "mecanum_additive_noise_wz", "mecanum_slip_randomization", "mecanum_vy_efficiency", "mecanum_cross_coupling", "pursuer_speed_ratio", "pursuer_pn_gain", "pursuer_sensor_hz", "pursuer_sensor_range_min", "pursuer_sensor_range_max", "pursuer_sensor_rgb_range", "pursuer_sensor_fov_deg", "pursuer_sensor_range_noise", "pursuer_sensor_bearing_noise_deg", "pursuer_sensor_dropout", "pursuer_sensor_los_alpha", "pursuer_sensor_stale_timeout", "pursuer_sensor_reacquire_timeout", "obs_camera_dropout", "obs_lidar_dropout", "obs_range_scale", "obs_radial_rate_scale", "obs_bearing_rate_scale", "obs_speed_scale", "obs_yaw_rate_scale", "obs_range_noise_std", "obs_bearing_noise_deg", "obs_radial_rate_noise_std", "obs_max_measurement_age", "obs_camera_hz", "obs_lidar_hz", "obs_imu_hz", "obs_odom_hz", "obs_camera_jitter_std", "obs_lidar_jitter_std", "obs_imu_jitter_std", "obs_odom_jitter_std", "obs_self_v_noise_std", "obs_self_wz_noise_std", "obs_self_bias_walk_std", "field_network_timeout_s", "field_network_hz", "field_network_dropout", "field_lidar_dropout", "field_camera_dropout", "field_initial_position_std_m", "field_initial_yaw_std_deg", "field_odom_v_scale_std", "field_odom_w_scale_std", "field_burst_start_prob_per_s", "res_scale", "base_beta", "policy_scale", "pn_gain_evader", "guidance_base", "base_goal_w", "base_avoid_w", "base_gap_w", "base_pn_w", "base_near_goal_goal_w", "base_near_goal_avoid_w", "base_safe_radius", "base_heading_gain", "safety_w", "danger_w", "danger_dist_penalty_w", "R_GOAL", "R_CAUGHT", "R_OOB", "R_TIMEOUT", "reward_clip_abs", "early_caught_alpha", "anti_capture_warning_margin", "anti_capture_closing_w", "anti_capture_escape_w", "anti_capture_speed_scale", "anti_capture_min_confidence", "anti_capture_max_age_norm", "safe_speed_budget", "moderate_risk_speed_budget", "high_risk_speed_budget", "goal_approach_radius", "goal_approach_min_speed_scale", "goal_approach_turn_rate_scale", "align_w", "ctrl_cost", "progress_w", "goal_time_w", "timeout_dist_w", "near_goal_w", "near_goal_radius", "near_goal_time_w", "near_goal_heading_w", "radar_range", "radar_fov_deg", "radar_range_noise", "radar_bearing_noise_deg", "radar_rate_noise", "radar_dropout", "camera_range", "camera_fov_deg", "camera_vfov_deg", "camera_bearing_noise_deg", "camera_rate_noise", "camera_box_noise", "camera_dropout", "hsv_marker_size", "hsv_min_marker_fraction", "hsv_image_width", "hsv_image_height", "hsv_pixel_noise_std", "hsv_blur_kernel", "hsv_occlusion_prob", "hsv_false_blob_prob", "hsv_brightness_randomization", "hsv_saturation_randomization", "lidar_num_beams", "lidar_angle_min_deg", "lidar_angle_max_deg", "lidar_range_min", "lidar_range_max", "lidar_range_resolution", "lidar_object_radius", "ackermann_wheelbase", "ackermann_max_steer_deg", "ackermann_servo_resolution_deg", "ackermann_min_speed", "ackermann_max_speed"]:
        value = getattr(args, name)
        if value is not None:
            if name == "guidance_base":
                param_kwargs[name] = str(value)
            else:
                param_kwargs[name] = int(value) if name in ("action_delay_steps", "sensor_latency_steps", "solver_position_iterations", "solver_velocity_iterations", "lidar_num_beams", "m1_field_tiles") else float(value)
    if args.pursuer_sensor_lidar_track is not None:
        param_kwargs["pursuer_sensor_lidar_track"] = bool(args.pursuer_sensor_lidar_track)
    for name in ("m1_evader_offset_x", "m1_evader_offset_y"):
        value = getattr(args, name)
        if value is not None:
            param_kwargs[name] = float(value)
    for i in range(3):
        for j in range(3):
            name = f"mecanum_slip_m{i}{j}"
            value = getattr(args, name)
            if value is not None:
                param_kwargs[name] = float(value)
    if bool(args.m1_brick_scene):
        param_kwargs.update(
            dict(
                m1_brick_scene=True,
                m1_tile_size=0.60 if args.m1_tile_size is None else float(args.m1_tile_size),
                m1_field_tiles=12 if args.m1_field_tiles is None else int(args.m1_field_tiles),
                m1_start_margin_tiles=2.5 if args.m1_start_margin_tiles is None else float(args.m1_start_margin_tiles),
                m1_pos_noise=0.15 if args.m1_pos_noise is None else float(args.m1_pos_noise),
                m1_pursuer_distance=2.40 if args.m1_pursuer_distance is None else float(args.m1_pursuer_distance),
                m1_pursuer_distance_noise=0.12 if args.m1_pursuer_distance_noise is None else float(args.m1_pursuer_distance_noise),
                m1_intercept_angle_deg=45.0 if args.m1_intercept_angle_deg is None else float(args.m1_intercept_angle_deg),
                m1_intercept_angle_noise_deg=5.0 if args.m1_intercept_angle_noise_deg is None else float(args.m1_intercept_angle_noise_deg),
                m1_turn_forward_speed=0.04 if args.m1_turn_forward_speed is None else float(args.m1_turn_forward_speed),
                m1_max_yaw_rate=0.35 if args.m1_max_yaw_rate is None else float(args.m1_max_yaw_rate),
                pursuer_sensor_guidance=True,
                car_length=0.30,
                car_width=0.25,
                car_height=0.22,
                v_e=0.12,
                v_p_base=0.12,
                a_max_ez=0.042,
                a_max_pz=0.042,
                tau_ez=0.12,
                bound_r=2.40,
                goal_pos=(2.10, 2.10),
                obs_scale=4.80,
            )
        )
    if use_mecanum:
        param_kwargs.update(
            dict(
                drive_model="mecanum",
                obs_contract="mecanum_v1",
                action_contract="twist_v1",
            )
        )
        params_cls = IsaacMecanumParams
        env_cls = IsaacCar1v2MecanumEnv
    elif bool(args.real_device_bridge):
        if IsaacCar1v2RealDeviceEnv is None or IsaacRealDeviceParams is None:
            raise SystemExit("isaac_car_1v2_real_device_env.py is missing; use --drive_model mecanum or restore the legacy file")
        params_cls = IsaacRealDeviceParams
        env_cls = IsaacCar1v2RealDeviceEnv
    elif bool(args.hsv_sim_camera):
        if IsaacCar1v2HSVSimCameraEnv is None or IsaacHSVSimCameraParams is None:
            raise SystemExit("isaac_car_1v2_hsv_camera_env.py is missing; use --drive_model mecanum or restore the legacy file")
        params_cls = IsaacHSVSimCameraParams
        env_cls = IsaacCar1v2HSVSimCameraEnv
    else:
        if IsaacCar1v2RadarCameraEnv is None or IsaacRadarCameraParams is None:
            raise SystemExit("isaac_car_1v2_radar_camera_env.py is missing; use --drive_model mecanum or restore the legacy file")
        params_cls = IsaacRadarCameraParams
        env_cls = IsaacCar1v2RadarCameraEnv
    param_kwargs.update(
        m1_num_pursuers=int(args.m1_num_pursuers),
        m1_scene_distribution=str(args.m1_scene_distribution),
        m1_single_pursuer_angle_center_deg=float(args.m1_single_pursuer_angle_center_deg),
        m1_single_pursuer_angle_noise_deg=float(args.m1_single_pursuer_angle_noise_deg),
    )
    params = params_cls(**filter_param_kwargs(params_cls, param_kwargs))
    env = env_cls(
        mode=args.mode,
        difficulty=args.difficulty,
        max_episode_steps=int(args.max_episode_steps),
        params=params,
        render=False,
    )
    if int(args.frame_stack) > 1:
        env = SensorFrameStack(env, int(args.frame_stack))
        print(
            f"[SensorFrameStack] enabled frames={int(args.frame_stack)} "
            f"policy_observation_shape={env.observation_space.shape}"
        )

    rows = []
    step_rows = []
    for i in range(args.episodes):
        row = run_episode(
            env,
            model=model,
            baseline=args.baseline,
            seed=args.seed + i,
            episode_index=i,
            collect_steps=bool(args.collect_steps or args.step_csv),
            deterministic=bool(args.deterministic),
        )
        if "_step_rows" in row:
            step_rows.extend(row.pop("_step_rows"))
        rows.append(row)

        print(
            f"[{i+1:04d}/{args.episodes}] "
            f"goal={row['goal']} caught={row['caught']} oob={row['oob']} timeout={row['timeout']} "
            f"steps={row['steps']} final_d_goal={row['final_goal_distance']:.3f} min_d_goal={row['min_goal_distance']:.3f} "
            f"dmin={row['dmin']:.3f} goal_conf={row['goal_confidence']:.3f}"
        )

    print("\n===== Isaac Eval Summary =====")
    print("mode:", args.mode)
    print("baseline:", args.baseline)
    print("episodes:", args.episodes)
    print("max_episode_steps:", args.max_episode_steps)
    print("difficulty:", args.difficulty)
    print("goal_r:", args.goal_r)
    print("realistic_env:", bool(args.realistic_env))
    print("goal_rate:", np.mean([r["goal"] for r in rows]))
    print("caught_rate:", np.mean([r["caught"] for r in rows]))
    print("oob_rate:", np.mean([r["oob"] for r in rows]))
    print("timeout_rate:", np.mean([r["timeout"] for r in rows]))
    print("mean_reward:", np.mean([r["reward"] for r in rows]))
    print("mean_steps:", np.mean([r["steps"] for r in rows]))
    print("mean_d_goal:", np.mean([r["d_goal"] for r in rows]))
    print("mean_trajectory_goal_distance:", mean_metric(rows, "trajectory_mean_goal_distance"))
    print("mean_dmin:", np.mean([r["dmin"] for r in rows]))
    print("mean_final_goal_distance:", mean_metric(rows, "final_goal_distance"))
    print("mean_min_goal_distance:", mean_metric(rows, "min_goal_distance"))
    print("mean_progress_ratio:", mean_metric(rows, "progress_ratio"))
    print("positive_progress_rate:", mean_metric(rows, "positive_progress_rate"))
    print("near_goal_rate:", mean_metric(rows, "near_goal_rate"))
    print("mean_min_pursuer_distance:", mean_metric(rows, "min_pursuer_distance"))
    print("mean_time_to_goal:", mean_metric(rows, "time_to_goal"))
    print("mean_base_norm:", mean_metric(rows, "base_norm"))
    print("mean_residual_norm:", mean_metric(rows, "residual_norm"))
    print("mean_final_norm:", mean_metric(rows, "final_norm"))
    print("base_residual_cosine:", mean_metric(rows, "base_residual_cosine"))
    print("base_residual_opposition_rate:", mean_metric(rows, "base_residual_opposition"))
    print("residual_saturation_rate:", mean_metric(rows, "residual_saturation"))
    print("final_action_saturation_rate:", mean_metric(rows, "final_action_saturation"))
    print("mean_abs_final_action_x:", mean_metric(rows, "abs_final_action_x"))
    print("mean_abs_final_action_y:", mean_metric(rows, "abs_final_action_y"))
    print("mean_abs_final_action_w:", mean_metric(rows, "abs_final_action_w"))
    print("mean_abs_residual_action:", np.nanmean([
        mean_metric(rows, "abs_residual_action_x"),
        mean_metric(rows, "abs_residual_action_y"),
        mean_metric(rows, "abs_residual_action_w"),
    ]))
    print("mean_abs_base_action:", np.nanmean([
        mean_metric(rows, "abs_base_action_x"),
        mean_metric(rows, "abs_base_action_y"),
        mean_metric(rows, "abs_base_action_w"),
    ]))
    print("mean_abs_cmd_vx:", mean_metric(rows, "abs_cmd_vx"))
    print("mean_abs_cmd_vy:", mean_metric(rows, "abs_cmd_vy"))
    print("mean_abs_cmd_wz:", mean_metric(rows, "abs_cmd_wz"))
    print("mean_abs_real_vx:", mean_metric(rows, "abs_real_vx"))
    print("mean_abs_real_vy:", mean_metric(rows, "abs_real_vy"))
    print("mean_abs_real_wz:", mean_metric(rows, "abs_real_wz"))
    print("mean_cmd_real_vx_err:", mean_metric(rows, "cmd_real_vx_err"))
    print("mean_cmd_real_vy_err:", mean_metric(rows, "cmd_real_vy_err"))
    print("mean_cmd_real_wz_err:", mean_metric(rows, "cmd_real_wz_err"))
    print("mean_residual_base_ratio:", mean_metric(rows, "residual_base_ratio"))
    print("mean_obs_confidence:", mean_metric(rows, "obs_confidence"))
    print("mean_obs_age:", mean_metric(rows, "obs_age"))
    print("bearing_rate_valid_rate:", mean_metric(rows, "obs_bearing_rate_valid"))
    print("mean_camera_health:", mean_metric(rows, "camera_health"))
    print("mean_lidar_health:", mean_metric(rows, "lidar_health"))
    print("mean_goal_confidence:", mean_metric(rows, "goal_confidence"))
    print("mean_goal_measurement_age:", mean_metric(rows, "goal_measurement_age"))
    print("goal_camera_visible_rate:", mean_metric(rows, "goal_camera_visible"))
    print("goal_depth_valid_rate:", mean_metric(rows, "goal_depth_valid"))
    print("goal_lidar_valid_rate:", mean_metric(rows, "goal_lidar_valid"))
    print("mean_goal_lidar_hits:", mean_metric(rows, "goal_lidar_hits"))
    print("pursuer_guidance_mode:", args.pursuer_guidance_mode)
    print("pursuer_sensor_valid_rate:", mean_metric(rows, "pursuer_sensor_valid"))
    print("pursuer_sensor_visible_rate:", mean_metric(rows, "pursuer_sensor_visible"))
    print("pursuer_sensor_stale_rate:", mean_metric(rows, "pursuer_sensor_stale"))
    print("pursuer_range_mae_m:", mean_metric(rows, "pursuer_range_abs_error"))
    print("pursuer_range_rmse_m:", mean_metric(rows, "pursuer_range_rmse"))
    print("pursuer_bearing_mae_deg:", mean_metric(rows, "pursuer_bearing_abs_error_deg"))
    print("pursuer_bearing_rmse_deg:", mean_metric(rows, "pursuer_bearing_rmse_deg"))
    print("pursuer_radial_rate_mae_mps:", mean_metric(rows, "pursuer_radial_rate_abs_error"))
    print("pursuer_radial_rate_rmse_mps:", mean_metric(rows, "pursuer_radial_rate_rmse"))
    print("pursuer_los_rate_mae_rps:", mean_metric(rows, "pursuer_los_rate_abs_error"))
    print("pursuer_los_rate_rmse_rps:", mean_metric(rows, "pursuer_los_rate_rmse"))
    for key in REWARD_KEYS:
        print(f"mean_{key}:", mean_metric(rows, key))
    formations = sorted({str(r.get("scene_formation", "")) for r in rows if r.get("scene_formation")})
    for formation in formations:
        bucket = [r for r in rows if str(r.get("scene_formation", "")) == formation]
        print(
            f"formation[{formation}]: n={len(bucket)} "
            f"goal={np.mean([r['goal'] for r in bucket]):.4f} "
            f"caught={np.mean([r['caught'] for r in bucket]):.4f} "
            f"oob={np.mean([r['oob'] for r in bucket]):.4f} "
            f"progress={mean_metric(bucket, 'progress_ratio'):.4f}"
        )

    if args.episode_csv:
        write_csv(args.episode_csv, rows)
    if args.step_csv:
        write_csv(args.step_csv, step_rows)
    if args.summary_csv:
        summary = {
            "mode": args.mode,
            "baseline": args.baseline,
            "episodes": args.episodes,
            "max_episode_steps": args.max_episode_steps,
            "difficulty": args.difficulty,
            "goal_r": args.goal_r,
            "goal_rate": float(np.mean([r["goal"] for r in rows])),
            "caught_rate": float(np.mean([r["caught"] for r in rows])),
            "oob_rate": float(np.mean([r["oob"] for r in rows])),
            "timeout_rate": float(np.mean([r["timeout"] for r in rows])),
            "mean_reward": float(np.mean([r["reward"] for r in rows])),
            "mean_steps": float(np.mean([r["steps"] for r in rows])),
            "mean_final_goal_distance": mean_metric(rows, "final_goal_distance"),
            "mean_min_goal_distance": mean_metric(rows, "min_goal_distance"),
            "mean_progress_ratio": mean_metric(rows, "progress_ratio"),
            "positive_progress_rate": mean_metric(rows, "positive_progress_rate"),
            "near_goal_rate": mean_metric(rows, "near_goal_rate"),
            "mean_trajectory_goal_distance": mean_metric(rows, "trajectory_mean_goal_distance"),
            "mean_min_pursuer_distance": mean_metric(rows, "min_pursuer_distance"),
            "mean_time_to_goal": mean_metric(rows, "time_to_goal"),
            "mean_base_norm": mean_metric(rows, "base_norm"),
            "mean_residual_norm": mean_metric(rows, "residual_norm"),
            "mean_final_norm": mean_metric(rows, "final_norm"),
            "base_residual_cosine": mean_metric(rows, "base_residual_cosine"),
            "base_residual_opposition_rate": mean_metric(rows, "base_residual_opposition"),
            "residual_saturation_rate": mean_metric(rows, "residual_saturation"),
            "final_action_saturation_rate": mean_metric(rows, "final_action_saturation"),
            "mean_goal_confidence": mean_metric(rows, "goal_confidence"),
            "mean_goal_measurement_age": mean_metric(rows, "goal_measurement_age"),
            "goal_camera_visible_rate": mean_metric(rows, "goal_camera_visible"),
            "goal_depth_valid_rate": mean_metric(rows, "goal_depth_valid"),
            "goal_lidar_valid_rate": mean_metric(rows, "goal_lidar_valid"),
            "mean_goal_lidar_hits": mean_metric(rows, "goal_lidar_hits"),
            "pursuer_guidance_mode": args.pursuer_guidance_mode,
            "pursuer_sensor_valid_rate": mean_metric(rows, "pursuer_sensor_valid"),
            "pursuer_sensor_visible_rate": mean_metric(rows, "pursuer_sensor_visible"),
            "pursuer_sensor_stale_rate": mean_metric(rows, "pursuer_sensor_stale"),
            "pursuer_range_mae_m": mean_metric(rows, "pursuer_range_abs_error"),
            "pursuer_range_rmse_m": mean_metric(rows, "pursuer_range_rmse"),
            "pursuer_bearing_mae_deg": mean_metric(rows, "pursuer_bearing_abs_error_deg"),
            "pursuer_bearing_rmse_deg": mean_metric(rows, "pursuer_bearing_rmse_deg"),
            "pursuer_radial_rate_mae_mps": mean_metric(rows, "pursuer_radial_rate_abs_error"),
            "pursuer_radial_rate_rmse_mps": mean_metric(rows, "pursuer_radial_rate_rmse"),
            "pursuer_los_rate_mae_rps": mean_metric(rows, "pursuer_los_rate_abs_error"),
            "pursuer_los_rate_rmse_rps": mean_metric(rows, "pursuer_los_rate_rmse"),
        }
        for key in REWARD_KEYS:
            summary[f"mean_{key}"] = mean_metric(rows, key)
        write_csv(args.summary_csv, [summary])

    env.close()


if __name__ == "__main__":
    main()
