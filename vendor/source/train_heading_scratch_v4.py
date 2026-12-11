# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch as th
from stable_baselines3 import SAC, TD3, PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback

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
from global_state_supplement import GlobalStateSupplement

try:
    from llm_phase_a.sb3_callback import ActorTeacherPriorCallback, OnlineLLMAPIPriorCallback
except Exception:
    ActorTeacherPriorCallback = None
    OnlineLLMAPIPriorCallback = None


def filter_param_kwargs(params_cls, kwargs):
    valid = {field.name for field in dataclasses.fields(params_cls)}
    return {key: value for key, value in kwargs.items() if key in valid}


class SensorFrameStack(gym.Wrapper):
    """Keep the external sensor contract unchanged while stacking policy inputs."""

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


class MixedCurriculumWrapper(gym.Wrapper):
    """Select current, near-final, or final conditions before each reset."""

    def __init__(
        self,
        env,
        current_difficulty: float,
        current_capture_r: float,
        final_difficulty: float,
        final_capture_r: float,
        final_ratio: float,
        near_final_ratio: float,
        near_final_difficulty: float,
        near_final_capture_r: float,
        seed: int,
    ):
        super().__init__(env)
        self.current_difficulty = float(current_difficulty)
        self.current_capture_r = float(current_capture_r)
        self.final_difficulty = float(final_difficulty)
        self.final_capture_r = float(final_capture_r)
        self.final_ratio = float(final_ratio)
        self.near_final_ratio = float(near_final_ratio)
        self.near_final_difficulty = float(near_final_difficulty)
        self.near_final_capture_r = float(near_final_capture_r)
        self._rng = np.random.default_rng(int(seed) ^ 0x5EEDC0DE)
        self.last_sample_kind = "current"

    @property
    def difficulty(self):
        return self.current_difficulty

    def set_difficulty(self, value):
        self.current_difficulty = float(value)

    def set_capture_r(self, value):
        self.current_capture_r = float(value)

    def reset(self, **kwargs):
        seed = kwargs.get("seed")
        if seed is not None:
            self._rng = np.random.default_rng(int(seed) ^ 0x5EEDC0DE)
        sample = float(self._rng.random())
        if sample < self.final_ratio:
            difficulty = self.final_difficulty
            capture_r = self.final_capture_r
            self.last_sample_kind = "final"
        elif sample < self.final_ratio + self.near_final_ratio:
            difficulty = self.near_final_difficulty
            capture_r = self.near_final_capture_r
            self.last_sample_kind = "near_final"
        else:
            difficulty = self.current_difficulty
            capture_r = self.current_capture_r
            self.last_sample_kind = "current"
        self.env.set_difficulty(difficulty)
        self.env.set_capture_r(capture_r)
        obs, info = self.env.reset(**kwargs)
        if isinstance(info, dict):
            info["curriculum_sample_kind"] = self.last_sample_kind
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if isinstance(info, dict):
            info["curriculum_sample_kind"] = self.last_sample_kind
        return obs, reward, terminated, truncated, info


class YawEdgeCurriculumWrapper(gym.Wrapper):
    """Oversample difficult initial yaw offsets inside the frozen scene support."""

    def __init__(self, env, ratio: float, min_abs_deg: float, max_abs_deg: float, side: str, seed: int):
        super().__init__(env)
        self.ratio = float(ratio)
        self.min_abs_deg = float(min_abs_deg)
        self.max_abs_deg = float(max_abs_deg)
        self.side = str(side)
        self._rng = np.random.default_rng(int(seed) ^ 0xED9ECA5E)
        self.last_yaw_offset_deg = None

    @property
    def params(self):
        return self.env.unwrapped.params

    @property
    def difficulty(self):
        return self.env.difficulty

    def set_difficulty(self, value):
        return self.env.set_difficulty(value)

    def set_capture_r(self, value):
        return self.env.set_capture_r(value)

    def reset(self, **kwargs):
        seed = kwargs.get("seed")
        if seed is not None:
            self._rng = np.random.default_rng(int(seed) ^ 0xED9ECA5E)
        if float(self._rng.random()) < self.ratio:
            magnitude = float(self._rng.uniform(self.min_abs_deg, self.max_abs_deg))
            if self.side == "positive":
                sign = 1.0
            elif self.side == "negative":
                sign = -1.0
            else:
                sign = -1.0 if float(self._rng.random()) < 0.5 else 1.0
            self.last_yaw_offset_deg = sign * magnitude
        else:
            self.last_yaw_offset_deg = None
        self.env.unwrapped.params.fixed_initial_yaw_offset_deg = self.last_yaw_offset_deg
        obs, info = self.env.reset(**kwargs)
        if isinstance(info, dict):
            info["curriculum_yaw_edge"] = self.last_yaw_offset_deg is not None
            info["curriculum_yaw_offset_deg"] = (
                float(self.last_yaw_offset_deg) if self.last_yaw_offset_deg is not None else float("nan")
            )
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if isinstance(info, dict):
            info["curriculum_yaw_edge"] = self.last_yaw_offset_deg is not None
            info["curriculum_yaw_offset_deg"] = (
                float(self.last_yaw_offset_deg) if self.last_yaw_offset_deg is not None else float("nan")
            )
        return obs, reward, terminated, truncated, info


class CurriculumCallback(BaseCallback):
    def __init__(
        self,
        total_steps: int,
        start_difficulty: float,
        end_difficulty: float,
        start_capture_r: float,
        end_capture_r: float,
        sensor_start_scale: float = 1.0,
        sensor_end_scale: float = 1.0,
        slip_start_scale: float = 1.0,
        slip_end_scale: float = 1.0,
        dropout_start_scale: float = 1.0,
        dropout_end_scale: float = 1.0,
    ):
        super().__init__()
        self.total_steps = max(1, int(total_steps))
        self.start_difficulty = float(start_difficulty)
        self.end_difficulty = float(end_difficulty)
        self.start_capture_r = float(start_capture_r)
        self.end_capture_r = float(end_capture_r)
        self.sensor_start_scale = float(sensor_start_scale)
        self.sensor_end_scale = float(sensor_end_scale)
        self.slip_start_scale = float(slip_start_scale)
        self.slip_end_scale = float(slip_end_scale)
        self.dropout_start_scale = float(dropout_start_scale)
        self.dropout_end_scale = float(dropout_end_scale)
        self._base_values = None

    def _init_callback(self) -> None:
        self._base_values = []
        try:
            for param in self.training_env.get_attr("params"):
                self._base_values.append(
                    {
                        "obs_range_noise_std": float(getattr(param, "obs_range_noise_std", 0.0)),
                        "obs_bearing_noise_deg": float(getattr(param, "obs_bearing_noise_deg", 0.0)),
                        "obs_radial_rate_noise_std": float(getattr(param, "obs_radial_rate_noise_std", 0.0)),
                        "mecanum_slip_randomization": float(getattr(param, "mecanum_slip_randomization", 0.0)),
                        "obs_camera_dropout": float(getattr(param, "obs_camera_dropout", 0.0)),
                        "obs_lidar_dropout": float(getattr(param, "obs_lidar_dropout", 0.0)),
                    }
                )
        except Exception:
            self._base_values = []

    def _on_step(self) -> bool:
        frac = min(1.0, float(self.num_timesteps) / float(self.total_steps))
        difficulty = self.start_difficulty + frac * (self.end_difficulty - self.start_difficulty)
        capture_r = self.start_capture_r + frac * (self.end_capture_r - self.start_capture_r)
        self.training_env.env_method('set_difficulty', difficulty)
        self.training_env.env_method('set_capture_r', capture_r)
        sensor_scale = self.sensor_start_scale + frac * (self.sensor_end_scale - self.sensor_start_scale)
        slip_scale = self.slip_start_scale + frac * (self.slip_end_scale - self.slip_start_scale)
        dropout_scale = self.dropout_start_scale + frac * (self.dropout_end_scale - self.dropout_start_scale)
        try:
            params = self.training_env.get_attr("params")
            for idx, param in enumerate(params):
                base = self._base_values[idx] if self._base_values and idx < len(self._base_values) else {}
                for name in ("obs_range_noise_std", "obs_bearing_noise_deg", "obs_radial_rate_noise_std"):
                    if hasattr(param, name):
                        setattr(param, name, float(base.get(name, getattr(param, name))) * sensor_scale)
                if hasattr(param, "mecanum_slip_randomization"):
                    setattr(param, "mecanum_slip_randomization", float(base.get("mecanum_slip_randomization", getattr(param, "mecanum_slip_randomization"))) * slip_scale)
                for name in ("obs_camera_dropout", "obs_lidar_dropout"):
                    if hasattr(param, name):
                        setattr(param, name, float(base.get(name, getattr(param, name))) * dropout_scale)
        except Exception:
            pass
        return True


class PolicyWarmupCallback(BaseCallback):
    def __init__(self, warmup_steps: int):
        super().__init__()
        self.warmup_steps = max(0, int(warmup_steps))
        self.original_gradient_steps = None
        self.released = False

    def _init_callback(self) -> None:
        if self.warmup_steps <= 0 or not hasattr(self.model, "gradient_steps"):
            self.released = True
            return
        self.original_gradient_steps = int(getattr(self.model, "gradient_steps"))
        setattr(self.model, "gradient_steps", 0)
        print(
            "[PolicyWarmup] freeze_updates "
            f"warmup_steps={self.warmup_steps} original_gradient_steps={self.original_gradient_steps}"
        )

    def _on_step(self) -> bool:
        if not self.released and self.num_timesteps >= self.warmup_steps:
            if self.original_gradient_steps is not None and hasattr(self.model, "gradient_steps"):
                setattr(self.model, "gradient_steps", int(self.original_gradient_steps))
            self.released = True
            print(
                "[PolicyWarmup] release_updates "
                f"step={self.num_timesteps} gradient_steps={getattr(self.model, 'gradient_steps', 'n/a')}"
            )
        return True


class ActorFreezeCallback(BaseCallback):
    def __init__(self, freeze_steps: int):
        super().__init__()
        self.freeze_steps = max(0, int(freeze_steps))
        self.original_lrs: list[float] = []
        self.released = False

    def _actor_optimizer(self):
        actor = getattr(self.model, "actor", None)
        return None if actor is None else getattr(actor, "optimizer", None)

    def _init_callback(self) -> None:
        optimizer = self._actor_optimizer()
        if self.freeze_steps <= 0 or optimizer is None:
            self.released = True
            return
        self.original_lrs = [float(group.get("lr", 0.0)) for group in optimizer.param_groups]
        for group in optimizer.param_groups:
            group["lr"] = 0.0
        print(
            "[ActorFreeze] freeze_actor "
            f"freeze_steps={self.freeze_steps} original_lrs={self.original_lrs}"
        )

    def _on_step(self) -> bool:
        if not self.released and self.num_timesteps >= self.freeze_steps:
            optimizer = self._actor_optimizer()
            if optimizer is not None:
                for group, lr in zip(optimizer.param_groups, self.original_lrs):
                    group["lr"] = float(lr)
            self.released = True
            print(f"[ActorFreeze] release_actor step={self.num_timesteps}")
        return True


class GuidanceAnnealCallback(BaseCallback):
    def __init__(
        self,
        total_steps: int,
        start_alpha: float,
        end_alpha: float,
        start_step: int = 0,
        curve: str = "linear",
        log_freq: int = 25000,
    ):
        super().__init__()
        self.total_steps = max(1, int(total_steps))
        self.start_alpha = float(start_alpha)
        self.end_alpha = float(end_alpha)
        self.start_step = max(0, int(start_step))
        self.curve = str(curve).lower()
        self.log_freq = max(1, int(log_freq))
        self._last_logged_bucket = None

    def _alpha(self) -> float:
        if self.num_timesteps <= self.start_step:
            return self.start_alpha
        frac = min(1.0, max(0.0, (self.num_timesteps - self.start_step) / float(self.total_steps)))
        if self.curve in ("cos", "cosine"):
            import math
            frac = 0.5 - 0.5 * math.cos(math.pi * frac)
        return self.start_alpha + frac * (self.end_alpha - self.start_alpha)

    def _on_step(self) -> bool:
        alpha = float(self._alpha())
        try:
            params = self.training_env.get_attr("params")
            for param in params:
                setattr(param, "res_scale", alpha)
        except Exception as exc:
            print(f"[GuidanceAnneal] failed step={self.num_timesteps} alpha={alpha:.6f}: {exc}")
            return False
        bucket = self.num_timesteps // self.log_freq
        if bucket != self._last_logged_bucket or self.num_timesteps <= 1:
            self._last_logged_bucket = bucket
            print(f"[GuidanceAnneal] step={self.num_timesteps} alpha={alpha:.6f}")
        return True


class BlendAnnealCallback(BaseCallback):
    def __init__(
        self,
        total_steps: int,
        base_beta_start: float,
        base_beta_end: float,
        policy_scale_start: float,
        policy_scale_end: float,
        start_step: int = 0,
        curve: str = "linear",
        log_freq: int = 25000,
    ):
        super().__init__()
        self.total_steps = max(1, int(total_steps))
        self.base_beta_start = float(base_beta_start)
        self.base_beta_end = float(base_beta_end)
        self.policy_scale_start = float(policy_scale_start)
        self.policy_scale_end = float(policy_scale_end)
        self.start_step = max(0, int(start_step))
        self.curve = str(curve).lower()
        self.log_freq = max(1, int(log_freq))
        self._last_logged_bucket = None

    def _frac(self) -> float:
        if self.num_timesteps <= self.start_step:
            return 0.0
        frac = min(1.0, max(0.0, (self.num_timesteps - self.start_step) / float(self.total_steps)))
        if self.curve in ("cos", "cosine"):
            import math
            frac = 0.5 - 0.5 * math.cos(math.pi * frac)
        return frac

    def _values(self) -> tuple[float, float]:
        frac = self._frac()
        base_beta = self.base_beta_start + frac * (self.base_beta_end - self.base_beta_start)
        policy_scale = self.policy_scale_start + frac * (self.policy_scale_end - self.policy_scale_start)
        return float(base_beta), float(policy_scale)

    def _on_step(self) -> bool:
        base_beta, policy_scale = self._values()
        try:
            params = self.training_env.get_attr("params")
            for param in params:
                setattr(param, "base_beta", base_beta)
                setattr(param, "policy_scale", policy_scale)
                setattr(param, "res_scale", policy_scale)
        except Exception as exc:
            print(
                "[BlendAnneal] failed "
                f"step={self.num_timesteps} base_beta={base_beta:.6f} "
                f"policy_scale={policy_scale:.6f}: {exc}"
            )
            return False
        bucket = self.num_timesteps // self.log_freq
        if bucket != self._last_logged_bucket or self.num_timesteps <= 1:
            self._last_logged_bucket = bucket
            print(
                f"[BlendAnneal] step={self.num_timesteps} "
                f"base_beta={base_beta:.6f} policy_scale={policy_scale:.6f}"
            )
        return True


class AdaptiveCurriculumCallback(BaseCallback):
    def __init__(
        self,
        start_difficulty: float,
        end_difficulty: float,
        start_capture_r: float,
        end_capture_r: float,
        min_difficulty: float | None = None,
        min_capture_r: float | None = None,
        window_episodes: int = 40,
        promote_goal_rate: float = 0.55,
        demote_goal_rate: float = 0.15,
        max_caught_rate: float = 0.35,
        max_timeout_rate: float = 0.45,
        max_oob_rate: float = 0.10,
        difficulty_step: float = 0.015,
        capture_r_step: float = 0.05,
        min_update_steps: int = 20000,
        external_eval_only: bool = False,
        eval_promote_streak: int = 1,
    ):
        super().__init__()
        self.start_difficulty = float(start_difficulty)
        self.end_difficulty = float(end_difficulty)
        self.start_capture_r = float(start_capture_r)
        self.end_capture_r = float(end_capture_r)
        self.min_difficulty = float(start_difficulty if min_difficulty is None else min_difficulty)
        self.min_capture_r = float(start_capture_r if min_capture_r is None else min_capture_r)
        self.window_episodes = max(5, int(window_episodes))
        self.promote_goal_rate = float(promote_goal_rate)
        self.demote_goal_rate = float(demote_goal_rate)
        self.max_caught_rate = float(max_caught_rate)
        self.max_timeout_rate = float(max_timeout_rate)
        self.max_oob_rate = float(max_oob_rate)
        self.difficulty_step = abs(float(difficulty_step))
        self.capture_r_step = abs(float(capture_r_step))
        self.min_update_steps = max(1, int(min_update_steps))
        self.external_eval_only = bool(external_eval_only)
        self.eval_promote_streak = max(1, int(eval_promote_streak))
        self.eval_pass_streak = 0
        self.current_difficulty = float(start_difficulty)
        self.current_capture_r = float(start_capture_r)
        self.episodes = deque(maxlen=self.window_episodes)
        self.last_check_step = 0
        self.last_course_change_step = 0

    def _init_callback(self) -> None:
        self.training_env.env_method("set_difficulty", self.current_difficulty)
        self.training_env.env_method("set_capture_r", self.current_capture_r)
        print(
            "[AdaptiveCurriculum] init "
            f"difficulty={self.current_difficulty:.3f} capture_r={self.current_capture_r:.3f} "
            f"target_difficulty={self.end_difficulty:.3f} target_capture_r={self.end_capture_r:.3f} "
            f"min_difficulty={self.min_difficulty:.3f} min_capture_r={self.min_capture_r:.3f} "
            f"external_eval_only={self.external_eval_only} "
            f"eval_promote_streak={self.eval_promote_streak}"
        )

    @staticmethod
    def _mean(rows, key: str) -> float:
        if not rows:
            return 0.0
        return float(sum(1.0 for row in rows if bool(row.get(key, False))) / float(len(rows)))

    def _maybe_update(self) -> None:
        if self.external_eval_only:
            return
        if len(self.episodes) < self.window_episodes:
            return
        if self.num_timesteps - self.last_check_step < self.min_update_steps:
            return

        rows = list(self.episodes)
        goal_rate = self._mean(rows, "done_goal")
        caught_rate = self._mean(rows, "done_caught")
        oob_rate = self._mean(rows, "done_oob")
        timeout_rate = self._mean(rows, "done_timeout")
        old_difficulty = self.current_difficulty
        old_capture_r = self.current_capture_r

        if (
            goal_rate >= self.promote_goal_rate
            and caught_rate <= self.max_caught_rate
            and timeout_rate <= self.max_timeout_rate
            and oob_rate <= self.max_oob_rate
        ):
            self.current_difficulty = min(self.end_difficulty, self.current_difficulty + self.difficulty_step)
            self.current_capture_r = min(self.end_capture_r, self.current_capture_r + self.capture_r_step)
            decision = "promote"
        elif (
            goal_rate <= self.demote_goal_rate
            or timeout_rate >= (self.max_timeout_rate + 0.10)
            or oob_rate >= (self.max_oob_rate + 0.10)
            or caught_rate > self.max_caught_rate
        ):
            self.current_difficulty = max(self.min_difficulty, self.current_difficulty - self.difficulty_step)
            self.current_capture_r = max(self.min_capture_r, self.current_capture_r - self.capture_r_step)
            decision = "demote"
        else:
            decision = "hold"

        self.training_env.env_method("set_difficulty", self.current_difficulty)
        self.training_env.env_method("set_capture_r", self.current_capture_r)
        self.last_check_step = int(self.num_timesteps)
        if self.current_difficulty != old_difficulty or self.current_capture_r != old_capture_r:
            self.last_course_change_step = int(self.num_timesteps)
        print(
            "[AdaptiveCurriculum] "
            f"step={self.num_timesteps} decision={decision} "
            f"goal_rate={goal_rate:.3f} caught_rate={caught_rate:.3f} "
            f"oob_rate={oob_rate:.3f} timeout_rate={timeout_rate:.3f} "
            f"difficulty={old_difficulty:.3f}->{self.current_difficulty:.3f} "
            f"capture_r={old_capture_r:.3f}->{self.current_capture_r:.3f}"
        )

    def promote_from_eval(
        self,
        *,
        goal_rate: float,
        caught_rate: float,
        oob_rate: float,
        timeout_rate: float,
        step: int,
    ) -> bool:
        """Advance after consecutive deterministic evaluations pass the gate."""
        passed = (
            float(goal_rate) >= self.promote_goal_rate
            and float(caught_rate) <= self.max_caught_rate
            and float(timeout_rate) <= self.max_timeout_rate
            and float(oob_rate) <= self.max_oob_rate
        )
        if not passed:
            self.eval_pass_streak = 0
            print(
                "[AdaptiveCurriculum] source=external_eval decision=hold "
                f"step={int(step)} passed=False streak=0/{self.eval_promote_streak} "
                f"goal_rate={float(goal_rate):.3f} caught_rate={float(caught_rate):.3f} "
                f"oob_rate={float(oob_rate):.3f} timeout_rate={float(timeout_rate):.3f}"
            )
            return False
        if int(step) - self.last_course_change_step < self.min_update_steps:
            return False

        self.eval_pass_streak += 1
        if self.eval_pass_streak < self.eval_promote_streak:
            print(
                "[AdaptiveCurriculum] source=external_eval decision=hold "
                f"step={int(step)} passed=True "
                f"streak={self.eval_pass_streak}/{self.eval_promote_streak}"
            )
            return False
        old_difficulty = self.current_difficulty
        old_capture_r = self.current_capture_r
        self.current_difficulty = min(self.end_difficulty, self.current_difficulty + self.difficulty_step)
        self.current_capture_r = min(self.end_capture_r, self.current_capture_r + self.capture_r_step)
        if self.current_difficulty == old_difficulty and self.current_capture_r == old_capture_r:
            return False
        self.training_env.env_method("set_difficulty", self.current_difficulty)
        self.training_env.env_method("set_capture_r", self.current_capture_r)
        self.last_check_step = int(step)
        self.last_course_change_step = int(step)
        self.eval_pass_streak = 0
        self.episodes.clear()
        print(
            "[AdaptiveCurriculum] source=external_eval decision=promote "
            f"step={int(step)} goal_rate={float(goal_rate):.3f} "
            f"caught_rate={float(caught_rate):.3f} oob_rate={float(oob_rate):.3f} "
            f"timeout_rate={float(timeout_rate):.3f} "
            f"streak={self.eval_promote_streak}/{self.eval_promote_streak} "
            f"difficulty={old_difficulty:.3f}->{self.current_difficulty:.3f} "
            f"capture_r={old_capture_r:.3f}->{self.current_capture_r:.3f}"
        )
        return True

    def _on_step(self) -> bool:
        if self.external_eval_only:
            return True
        infos = self.locals.get("infos", [])
        for info in infos:
            if isinstance(info, dict) and (
                info.get("done_goal") or info.get("done_caught") or info.get("done_oob") or info.get("done_timeout")
            ):
                if str(info.get("curriculum_sample_kind", "current")) == "current":
                    self.episodes.append(info)
        self._maybe_update()
        return True


class MirrorSymmetryCallback(BaseCallback):
    """Enforce P1/P2 mirror equivariance on the live PPO rollout states."""

    def __init__(self, loss_weight: float = 0.03, batch_size: int = 128, gradient_steps: int = 8):
        super().__init__()
        self.loss_weight = float(loss_weight)
        self.batch_size = max(1, int(batch_size))
        self.gradient_steps = max(0, int(gradient_steps))

    @staticmethod
    def _mirror(obs: th.Tensor) -> th.Tensor:
        mirrored = obs.clone()
        for offset in (0, 7, 14):
            mirrored[:, offset + 2] *= -1.0
            mirrored[:, offset + 4] *= -1.0
        p1 = mirrored[:, 7:14].clone()
        mirrored[:, 7:14] = mirrored[:, 14:21]
        mirrored[:, 14:21] = p1
        mirrored[:, [22, 23, 25, 26]] *= -1.0
        return mirrored

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        if self.gradient_steps <= 0 or self.loss_weight <= 0.0 or not isinstance(self.model, PPO):
            return
        observations = np.asarray(self.model.rollout_buffer.observations, dtype=np.float32).reshape(-1, 29)
        if observations.size == 0:
            return
        optimizer = getattr(self.model.policy, "optimizer", None)
        if optimizer is None:
            return
        losses = []
        for _ in range(self.gradient_steps):
            indices = np.random.randint(0, observations.shape[0], size=min(self.batch_size, observations.shape[0]))
            obs = th.as_tensor(observations[indices], dtype=th.float32, device=self.model.device)
            mirrored = self._mirror(obs)
            original_action = self.model.policy.get_distribution(obs).mode()
            mirrored_action = self.model.policy.get_distribution(mirrored).mode()
            expected = original_action.detach().clone()
            expected[:, 1:] *= -1.0
            loss = self.loss_weight * (mirrored_action - expected).pow(2).mean()
            optimizer.zero_grad()
            loss.backward()
            th.nn.utils.clip_grad_norm_(self.model.policy.parameters(), 0.5)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        if losses:
            self.logger.record("train/mirror_symmetry_loss", float(np.mean(losses)))


class ExternalEvalCallback(BaseCallback):
    def __init__(
        self,
        run_dir: Path,
        mode: str,
        eval_freq: int,
        eval_episodes: int,
        eval_seed_base: int,
        difficulty: float,
        milestone_eval_freq: int,
        milestone_eval_episodes: int,
        eval_goal_r: float,
        eval_capture_r: float,
        max_episode_steps: int,
        device: str,
        target_goal_rate: float = 1.01,
        stop_on_target: bool = False,
        min_eval_step: int = 0,
        no_improve_evals: int = 0,
        no_improve_min_step: int = 0,
        stop_if_goal_below: float = -1.0,
        eval_current_course: bool = False,
        async_eval: bool = False,
        eval_active_gpu: int | None = None,
        eval_cuda_visible_devices: str | None = None,
        sensor_eval_args: dict[str, float] | None = None,
        adaptive_curriculum: AdaptiveCurriculumCallback | None = None,
    ):
        super().__init__()
        self.run_dir = Path(run_dir)
        self.mode = str(mode)
        self.eval_freq = max(1, int(eval_freq))
        self.eval_episodes = max(1, int(eval_episodes))
        self.eval_seed_base = int(eval_seed_base)
        self.milestone_eval_freq = max(0, int(milestone_eval_freq))
        self.milestone_eval_episodes = max(1, int(milestone_eval_episodes))
        self.difficulty = float(difficulty)
        self.eval_goal_r = float(eval_goal_r)
        self.eval_capture_r = float(eval_capture_r)
        self.max_episode_steps = int(max_episode_steps)
        self.device = str(device)
        self.target_goal_rate = float(target_goal_rate)
        self.stop_on_target = bool(stop_on_target)
        self.min_eval_step = int(min_eval_step)
        self.no_improve_evals = max(0, int(no_improve_evals))
        self.no_improve_min_step = int(no_improve_min_step)
        self.stop_if_goal_below = float(stop_if_goal_below)
        self.eval_current_course = bool(eval_current_course)
        self.async_eval = bool(async_eval)
        self.eval_active_gpu = None if eval_active_gpu is None else int(eval_active_gpu)
        self.eval_cuda_visible_devices = (
            None if eval_cuda_visible_devices is None else str(eval_cuda_visible_devices)
        )
        self.sensor_eval_args = dict(sensor_eval_args or {})
        self.adaptive_curriculum = adaptive_curriculum
        if self.async_eval and (
            self.eval_current_course
            or self.adaptive_curriculum is not None
            or self.stop_on_target
            or self.no_improve_evals > 0
        ):
            raise ValueError(
                "--eval_async is only valid for fixed-condition monitoring without "
                "curriculum promotion or evaluation-driven stopping"
            )
        self.async_process: subprocess.Popen | None = None
        self.async_step: int | None = None
        self.async_context: dict | None = None
        self.evals_without_improvement = 0
        self.eval_dir = self.run_dir / "external_eval"
        self.eval_ckpt_dir = self.eval_dir / "ckpt"
        self.eval_log_dir = self.eval_dir / "logs"
        self.metrics_path = self.eval_dir / "eval_metrics.csv"
        self.best_goal_rate = -1.0
        self.best_mean_reward = -float("inf")

    def _init_callback(self) -> None:
        self.eval_ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.eval_log_dir.mkdir(parents=True, exist_ok=True)
        if not self.metrics_path.exists():
            self.metrics_path.write_text(
                "timesteps,eval_kind,eval_difficulty,eval_goal_r,eval_capture_r,base_beta,policy_scale,res_scale,goal_rate,caught_rate,oob_rate,timeout_rate,mean_reward,mean_steps,model_path,log_path\n",
                encoding="utf-8",
            )

    @staticmethod
    def _parse_summary(text: str) -> dict:
        metrics = {}
        in_summary = False
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if line == "===== Isaac Eval Summary =====":
                in_summary = True
                continue
            if not in_summary or ":" not in line:
                continue
            key, value = line.split(":", 1)
            key = key.strip()
            value = value.strip()
            try:
                metrics[key] = float(value)
            except ValueError:
                metrics[key] = value
        return metrics

    def _record_async_completion(self, returncode: int) -> None:
        context = self.async_context
        if context is None:
            return
        log_path = context["log_path"]
        if returncode != 0:
            print(f"[ExternalEval] async evaluation failed rc={returncode}; log={log_path}")
            return
        output = log_path.read_text(encoding="utf-8", errors="replace")
        metrics = self._parse_summary(output)
        goal_rate = float(metrics.get("goal_rate", 0.0))
        caught_rate = float(metrics.get("caught_rate", 0.0))
        oob_rate = float(metrics.get("oob_rate", 0.0))
        timeout_rate = float(metrics.get("timeout_rate", 0.0))
        mean_reward = float(metrics.get("mean_reward", -float("inf")))
        mean_steps = float(metrics.get("mean_steps", 0.0))
        outcome_total = goal_rate + caught_rate + oob_rate + timeout_rate
        if (
            not np.isfinite(mean_reward)
            or mean_steps <= 0.0
            or not 0.95 <= outcome_total <= 1.05
        ):
            print(
                f"[ExternalEval] invalid async metrics step={context['step']} "
                f"outcome_total={outcome_total:.3f} mean_reward={mean_reward} "
                f"mean_steps={mean_steps}; log={log_path}"
            )
            return
        base_beta = self.sensor_eval_args.get("base_beta", "")
        policy_scale = self.sensor_eval_args.get("policy_scale", "")
        res_scale = self.sensor_eval_args.get("res_scale", "")
        with self.metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(
                f"{context['step']},{context['eval_kind']},"
                f"{context['eval_difficulty']},{context['eval_goal_r']},"
                f"{context['eval_capture_r']},{base_beta},{policy_scale},{res_scale},"
                f"{goal_rate},{caught_rate},{oob_rate},{timeout_rate},"
                f"{mean_reward},{mean_steps},{context['model_path']},{log_path}\n"
            )
        is_better = (goal_rate > self.best_goal_rate) or (
            goal_rate == self.best_goal_rate and mean_reward > self.best_mean_reward
        )
        if is_better:
            self.best_goal_rate = goal_rate
            self.best_mean_reward = mean_reward
            shutil.copyfile(context["model_path"], self.run_dir / "best_eval_model.zip")
        print(
            f"[ExternalEval] recorded async step={context['step']} "
            f"goal_rate={goal_rate:.3f} caught_rate={caught_rate:.3f} "
            f"oob_rate={oob_rate:.3f} timeout_rate={timeout_rate:.3f}"
        )

    def _on_step(self) -> bool:
        if self.async_process is not None and self.async_process.poll() is not None:
            returncode = int(self.async_process.returncode)
            print(
                f"[ExternalEval] async evaluation completed step={self.async_step} "
                f"rc={returncode}"
            )
            self._record_async_completion(returncode)
            self.async_process = None
            self.async_step = None
            self.async_context = None
        regular_due = self.num_timesteps > 0 and (self.num_timesteps % self.eval_freq) == 0
        milestone_due = self.num_timesteps > 0 and self.milestone_eval_freq > 0 and (self.num_timesteps % self.milestone_eval_freq) == 0
        if not (regular_due or milestone_due):
            return True

        model_path = self.eval_ckpt_dir / f"model_{self.num_timesteps}_steps.zip"
        log_path = self.eval_log_dir / f"eval_{self.num_timesteps}_steps.log"
        self.model.save(str(model_path))
        eval_kind = "fixed"
        eval_difficulty = self.difficulty
        eval_goal_r = self.eval_goal_r
        eval_capture_r = self.eval_capture_r
        if self.eval_current_course:
            eval_kind = "course"
            try:
                diffs = self.training_env.get_attr("difficulty")
                if diffs:
                    eval_difficulty = float(diffs[0])
            except Exception:
                pass
            try:
                params = self.training_env.get_attr("params")
                if params:
                    eval_goal_r = float(getattr(params[0], "goal_r", eval_goal_r))
                    eval_capture_r = float(getattr(params[0], "capture_r", eval_capture_r))
                    if hasattr(params[0], "base_beta"):
                        self.sensor_eval_args["base_beta"] = float(getattr(params[0], "base_beta"))
                    if hasattr(params[0], "policy_scale"):
                        self.sensor_eval_args["policy_scale"] = float(getattr(params[0], "policy_scale"))
                    if hasattr(params[0], "res_scale"):
                        self.sensor_eval_args["res_scale"] = float(getattr(params[0], "res_scale"))
            except Exception:
                pass

        episodes_now = (
            self.milestone_eval_episodes
            if self.milestone_eval_freq > 0 and self.num_timesteps % self.milestone_eval_freq == 0
            else self.eval_episodes
        )
        episode_csv_path = self.eval_dir / f"episodes_{self.num_timesteps}.csv"
        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).with_name("eval_heading_scratch_v4.py")),
            "--mode",
            self.mode,
            "--model_path",
            str(model_path),
            "--episodes",
            str(episodes_now),
            "--episode_csv",
            str(episode_csv_path),
            "--seed",
            str(self.eval_seed_base),
            "--difficulty",
            str(eval_difficulty),
            "--goal_r",
            str(eval_goal_r),
            "--capture_r",
            str(eval_capture_r),
            "--max_episode_steps",
            str(self.max_episode_steps),
            "--device",
            self.device,
        ]
        if self.eval_current_course:
            cmd.append("--curriculum_eval")
        for key, value in self.sensor_eval_args.items():
            if isinstance(value, bool):
                if value:
                    cmd.append(f"--{key}")
            else:
                cmd.extend([f"--{key}", str(value)])
        print(
            f"[ExternalEval] step={self.num_timesteps} kind={eval_kind} "
            f"difficulty={eval_difficulty:.3f} goal_r={eval_goal_r:.3f} capture_r={eval_capture_r:.3f} "
            f"eval_seed={self.eval_seed_base} episodes={episodes_now} "
            f"running: {' '.join(cmd)}"
        )
        eval_env = os.environ.copy()
        if self.eval_cuda_visible_devices is not None:
            eval_env["CUDA_VISIBLE_DEVICES"] = self.eval_cuda_visible_devices
        if self.eval_active_gpu is not None:
            eval_env["PE_ISAAC_ACTIVE_GPU"] = str(self.eval_active_gpu)
            eval_env["PE_ISAAC_PHYSICS_GPU"] = str(self.eval_active_gpu)
            eval_env["PE_ISAAC_MULTI_GPU"] = "0"
        if self.async_eval:
            if self.async_process is not None:
                print(
                    f"[ExternalEval] skipping async launch step={self.num_timesteps}; "
                    f"previous step={self.async_step} is still running"
                )
                return True
            episode_path = self.eval_dir / f"episodes_{self.num_timesteps}_steps.csv"
            summary_path = self.eval_dir / f"summary_{self.num_timesteps}_steps.csv"
            cmd.extend(
                [
                    "--episode_csv",
                    str(episode_path),
                    "--summary_csv",
                    str(summary_path),
                ]
            )
            with log_path.open("w", encoding="utf-8") as log_handle:
                self.async_process = subprocess.Popen(
                    cmd,
                    cwd=Path.cwd(),
                    text=True,
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    env=eval_env,
                )
            self.async_step = int(self.num_timesteps)
            self.async_context = {
                "step": int(self.num_timesteps),
                "model_path": model_path,
                "log_path": log_path,
                "eval_kind": eval_kind,
                "eval_difficulty": eval_difficulty,
                "eval_goal_r": eval_goal_r,
                "eval_capture_r": eval_capture_r,
            }
            print(
                f"[ExternalEval] launched asynchronously step={self.num_timesteps} "
                f"pid={self.async_process.pid} log={log_path}"
            )
            return True
        result = subprocess.run(
            cmd,
            cwd=Path.cwd(),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
            env=eval_env,
        )
        log_path.write_text(result.stdout, encoding="utf-8", errors="replace")
        if result.returncode != 0:
            print(f"[ExternalEval] failed rc={result.returncode}; log={log_path}")
            return True

        metrics = self._parse_summary(result.stdout)
        goal_rate = float(metrics.get("goal_rate", 0.0))
        mean_reward = float(metrics.get("mean_reward", -float("inf")))
        caught_rate = float(metrics.get("caught_rate", 0.0))
        oob_rate = float(metrics.get("oob_rate", 0.0))
        timeout_rate = float(metrics.get("timeout_rate", 0.0))
        mean_steps = float(metrics.get("mean_steps", 0.0))
        outcome_total = goal_rate + caught_rate + oob_rate + timeout_rate
        if (
            not np.isfinite(mean_reward)
            or mean_steps <= 0.0
            or not 0.95 <= outcome_total <= 1.05
        ):
            print(
                f"[ExternalEval] invalid metrics step={self.num_timesteps} "
                f"outcome_total={outcome_total:.3f} mean_reward={mean_reward} "
                f"mean_steps={mean_steps}; log={log_path}"
            )
            return True
        base_beta = self.sensor_eval_args.get("base_beta", "")
        policy_scale = self.sensor_eval_args.get("policy_scale", "")
        res_scale = self.sensor_eval_args.get("res_scale", "")

        with self.metrics_path.open("a", encoding="utf-8") as f:
            f.write(
                f"{self.num_timesteps},{eval_kind},{eval_difficulty},{eval_goal_r},{eval_capture_r},"
                f"{base_beta},{policy_scale},{res_scale},"
                f"{goal_rate},{caught_rate},{oob_rate},{timeout_rate},"
                f"{mean_reward},{mean_steps},{model_path},{log_path}\n"
            )

        if self.eval_current_course and self.adaptive_curriculum is not None:
            self.adaptive_curriculum.promote_from_eval(
                goal_rate=goal_rate,
                caught_rate=caught_rate,
                oob_rate=oob_rate,
                timeout_rate=timeout_rate,
                step=self.num_timesteps,
            )

        is_better = (goal_rate > self.best_goal_rate) or (
            goal_rate == self.best_goal_rate and mean_reward > self.best_mean_reward
        )
        if is_better:
            self.best_goal_rate = goal_rate
            self.best_mean_reward = mean_reward
            self.evals_without_improvement = 0
            best_path = self.run_dir / "best_eval_model.zip"
            shutil.copyfile(model_path, best_path)
            print(
                f"[ExternalEval] new best step={self.num_timesteps} "
                f"goal_rate={goal_rate:.3f} mean_reward={mean_reward:.2f} saved={best_path}"
            )
        else:
            self.evals_without_improvement += 1
            print(
                f"[ExternalEval] step={self.num_timesteps} "
                f"goal_rate={goal_rate:.3f} mean_reward={mean_reward:.2f} "
                f"no_improve={self.evals_without_improvement}"
            )
        if self.stop_on_target and self.num_timesteps >= self.min_eval_step and goal_rate >= self.target_goal_rate:
            target_path = self.run_dir / "target_eval_model.zip"
            shutil.copyfile(model_path, target_path)
            print(
                f"[ExternalEval] target reached step={self.num_timesteps} "
                f"goal_rate={goal_rate:.3f} >= {self.target_goal_rate:.3f}; saved={target_path}; stopping."
            )
            return False
        if (
            self.no_improve_evals > 0
            and self.num_timesteps >= self.no_improve_min_step
            and self.evals_without_improvement >= self.no_improve_evals
            and goal_rate <= self.stop_if_goal_below
        ):
            print(
                f"[ExternalEval] early stop: no improvement for {self.evals_without_improvement} evals "
                f"and goal_rate={goal_rate:.3f} <= {self.stop_if_goal_below:.3f}."
            )
            return False
        return True


def parse_net_arch(value: str | None) -> list[int]:
    if value is None or str(value).strip() == "":
        return [512, 512, 512]
    return [int(part.strip()) for part in str(value).split(",") if part.strip()]


def parse_float_vector(value: str | None, expected: int, name: str) -> list[float] | None:
    if value is None or str(value).strip() == "":
        return None
    result = [float(part.strip()) for part in str(value).split(",") if part.strip()]
    if len(result) != int(expected):
        raise SystemExit(f"--{name} requires {expected} comma-separated values, got {result}")
    return result


def apply_and_audit_ppo_initialization(model, args, run_dir: Path) -> None:
    """Apply formal-V4 trainable actor initialization and persist the actual tensors."""
    if not isinstance(model, PPO):
        if args.ppo_action_mean_init or args.ppo_log_std_vector:
            raise SystemExit("formal PPO initialization arguments require --algo ppo")
        return
    mean_bias = parse_float_vector(args.ppo_action_mean_init, 3, "ppo_action_mean_init")
    log_std = parse_float_vector(args.ppo_log_std_vector, 3, "ppo_log_std_vector")
    with th.no_grad():
        if mean_bias is not None:
            bias = getattr(model.policy.action_net, "bias", None)
            if bias is None or int(bias.numel()) != 3:
                raise SystemExit(f"unexpected PPO action_net.bias shape: {None if bias is None else tuple(bias.shape)}")
            bias.copy_(th.as_tensor(mean_bias, dtype=bias.dtype, device=bias.device))
        if log_std is not None:
            tensor = getattr(model.policy, "log_std", None)
            if tensor is None or int(tensor.numel()) != 3:
                raise SystemExit(f"unexpected PPO log_std shape: {None if tensor is None else tuple(tensor.shape)}")
            tensor.copy_(th.as_tensor(log_std, dtype=tensor.dtype, device=tensor.device).reshape_as(tensor))
    actual_bias = model.policy.action_net.bias.detach().cpu().reshape(-1).tolist()
    actual_log_std = model.policy.log_std.detach().cpu().reshape(-1).tolist()
    audit = {
        "requested_action_net_bias": mean_bias,
        "requested_log_std": log_std,
        "actual_action_net_bias": actual_bias,
        "actual_log_std": actual_log_std,
        "actual_std": np.exp(np.asarray(actual_log_std, dtype=np.float64)).tolist(),
        "action_net_bias_requires_grad": bool(model.policy.action_net.bias.requires_grad),
        "log_std_requires_grad": bool(model.policy.log_std.requires_grad),
    }
    if mean_bias is not None and not np.allclose(actual_bias, mean_bias, atol=1e-7, rtol=0):
        raise SystemExit(f"action bias initialization mismatch: {audit}")
    if log_std is not None and not np.allclose(actual_log_std, log_std, atol=1e-7, rtol=0):
        raise SystemExit(f"log_std initialization mismatch: {audit}")
    (run_dir / "policy_init_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print("[PolicyInitAudit]", json.dumps(audit, sort_keys=True))


def make_learning_rate_schedule(initial_lr: float, final_lr: float | None, schedule_type: str):
    if str(schedule_type).lower() != "linear" or final_lr is None:
        return float(initial_lr)
    start = float(initial_lr)
    end = float(final_lr)

    def schedule(progress_remaining: float) -> float:
        progress_remaining = max(0.0, min(1.0, float(progress_remaining)))
        return end + (start - end) * progress_remaining

    return schedule


def build_model(
    algo: str,
    env,
    device: str,
    mode: str,
    learning_rate: float | None = None,
    ent_coef: float | None = None,
    learning_rate_final: float | None = None,
    lr_schedule: str = "constant",
    sac_batch_size: int = 256,
    sac_buffer_size: int = 500_000,
    sac_learning_starts: int = 10_000,
    sac_gamma: float = 0.999,
    sac_tau: float = 0.005,
    sac_net_arch: str | None = "512,512,512",
    iq_net_arch: str | None = "512,512,512",
    ppo_n_steps: int = 1024,
    ppo_batch_size: int = 256,
    ppo_n_epochs: int = 10,
    ppo_clip_range: float = 0.2,
    ppo_vf_coef: float = 0.5,
    ppo_max_grad_norm: float = 0.5,
    ppo_log_std_init: float = 0.0,
    ppo_gamma: float = 0.999,
    ppo_gae_lambda: float = 0.98,
    ppo_activation: str = "tanh",
    ppo_separate_pi_vf: bool = False,
    ppo_ortho_init: bool = True,
):
    lr = float(learning_rate) if learning_rate is not None else None
    lr_value = make_learning_rate_schedule(lr, learning_rate_final, lr_schedule) if lr is not None else None
    ent = float(ent_coef) if ent_coef is not None else None
    net_arch = parse_net_arch(iq_net_arch or sac_net_arch)
    if algo == "sac":
        if mode == "model1":
            return SAC(
                "MlpPolicy",
                env,
                learning_rate=lr_value if lr_value is not None else 5e-5,
                buffer_size=int(sac_buffer_size),
                learning_starts=int(sac_learning_starts),
                batch_size=int(sac_batch_size),
                tau=float(sac_tau),
                gamma=float(sac_gamma),
                train_freq=1,
                gradient_steps=1,
                ent_coef=ent if ent is not None else 0.005,
                target_update_interval=1,
                policy_kwargs=dict(net_arch=net_arch),
                verbose=1,
                device=device,
            )
        else:
            return SAC(
                "MlpPolicy",
                env,
                learning_rate=lr_value if lr_value is not None else 3e-5,
                buffer_size=int(sac_buffer_size),
                learning_starts=int(sac_learning_starts),
                batch_size=int(sac_batch_size),
                tau=float(sac_tau),
                gamma=float(sac_gamma),
                train_freq=1,
                gradient_steps=1,
                ent_coef=ent if ent is not None else 0.02,
                target_update_interval=1,
                policy_kwargs=dict(net_arch=net_arch),
                verbose=1,
                device=device,
            )

    if algo == "td3":
        return TD3(
            "MlpPolicy",
            env,
            learning_rate=lr_value if lr_value is not None else 3e-4,
            buffer_size=500_000,
            learning_starts=10_000,
            batch_size=256,
            tau=0.02,
            gamma=0.99,
            train_freq=1,
            gradient_steps=1,
            policy_kwargs=dict(net_arch=net_arch),
            verbose=1,
            device=device,
        )

    if algo == "ppo":
        return PPO(
            "MlpPolicy",
            env,
            learning_rate=lr_value if lr_value is not None else 3e-4,
            n_steps=int(ppo_n_steps),
            batch_size=int(ppo_batch_size),
            gamma=float(ppo_gamma),
            gae_lambda=float(ppo_gae_lambda),
            n_epochs=int(ppo_n_epochs),
            clip_range=float(ppo_clip_range),
            ent_coef=ent if ent is not None else 0.005,
            vf_coef=float(ppo_vf_coef),
            max_grad_norm=float(ppo_max_grad_norm),
            policy_kwargs=dict(
                net_arch=(dict(pi=net_arch, vf=net_arch) if ppo_separate_pi_vf else net_arch),
                activation_fn=(th.nn.SiLU if str(ppo_activation).lower() == "silu" else th.nn.Tanh),
                ortho_init=bool(ppo_ortho_init),
                log_std_init=float(ppo_log_std_init),
            ),
            verbose=1,
            device=device,
        )

    raise ValueError(algo)


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--config_json",
        type=str,
        default=None,
        help="Load a complete prior resolved_args.json as parser defaults; explicit CLI values win.",
    )

    ap.add_argument("--mode", type=str, required=True, choices=["model1", "model2"])
    ap.add_argument("--algo", type=str, default="sac", choices=["sac", "td3", "ppo"])
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--init_only", action="store_true",
                    help="Build and audit the initialized policy, save init_model.zip, then exit before learn().")
    ap.add_argument("--run_dir", type=str, default=None)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=0)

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
    ap.add_argument("--reward_mode", type=str, default="legacy", choices=["legacy", "m1_v3_potential", "m1_v4_delta", "m1_v4_formal", "m1_v5_balanced"])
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
    ap.add_argument("--v4_formal_boundary_w", type=float, default=0.0)
    ap.add_argument("--v4_formal_boundary_critical_occupancy", type=float, default=0.0)
    ap.add_argument("--v4_formal_step_cost", type=float, default=0.05)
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
    ap.add_argument("--curriculum_enabled", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--curriculum_start_difficulty", type=float, default=0.85)
    ap.add_argument("--curriculum_end_difficulty", type=float, default=1.0)
    ap.add_argument("--curriculum_start_capture_r", type=float, default=None)
    ap.add_argument("--curriculum_end_capture_r", type=float, default=None)
    # Kept for old launch scripts; M1 keeps goal_r fixed and does not schedule this value.
    ap.add_argument("--curriculum_start_goal_r", type=float, default=0.40)
    ap.add_argument("--curriculum_steps", type=int, default=300_000)
    ap.add_argument("--curriculum_sensor_start_scale", type=float, default=1.0)
    ap.add_argument("--curriculum_sensor_end_scale", type=float, default=1.0)
    ap.add_argument("--curriculum_slip_start_scale", type=float, default=1.0)
    ap.add_argument("--curriculum_slip_end_scale", type=float, default=1.0)
    ap.add_argument("--curriculum_dropout_start_scale", type=float, default=1.0)
    ap.add_argument("--curriculum_dropout_end_scale", type=float, default=1.0)
    ap.add_argument("--adaptive_curriculum", action="store_true")
    ap.add_argument("--adaptive_min_difficulty", type=float, default=None)
    ap.add_argument("--adaptive_min_capture_r", type=float, default=None)
    # Deprecated compatibility option; M1 no longer schedules goal_r.
    ap.add_argument("--adaptive_max_goal_r", type=float, default=None)
    ap.add_argument("--adaptive_window_episodes", type=int, default=40)
    ap.add_argument("--adaptive_promote_goal_rate", type=float, default=0.55)
    ap.add_argument("--adaptive_demote_goal_rate", type=float, default=0.15)
    ap.add_argument("--adaptive_max_caught_rate", type=float, default=0.35)
    ap.add_argument("--adaptive_max_timeout_rate", type=float, default=0.45)
    ap.add_argument("--adaptive_max_oob_rate", type=float, default=0.10)
    ap.add_argument("--adaptive_difficulty_step", type=float, default=0.015)
    ap.add_argument("--adaptive_capture_r_step", type=float, default=0.05)
    ap.add_argument("--adaptive_goal_r_step", type=float, default=0.005)
    ap.add_argument("--adaptive_min_update_steps", type=int, default=20000)
    ap.add_argument("--adaptive_external_eval_only", action="store_true")
    ap.add_argument("--adaptive_eval_promote_streak", type=int, default=1)
    ap.add_argument("--curriculum_final_mix_ratio", type=float, default=0.0)
    ap.add_argument("--curriculum_near_final_mix_ratio", type=float, default=0.0)
    ap.add_argument("--curriculum_near_final_difficulty", type=float, default=None)
    ap.add_argument("--curriculum_near_final_capture_r", type=float, default=None)
    ap.add_argument("--curriculum_yaw_edge_ratio", type=float, default=0.0)
    ap.add_argument("--curriculum_yaw_edge_min_deg", type=float, default=24.0)
    ap.add_argument("--curriculum_yaw_edge_max_deg", type=float, default=32.0)
    ap.add_argument("--curriculum_yaw_edge_side", choices=["both", "positive", "negative"], default="both")
    ap.add_argument("--frame_stack", type=int, default=1)
    ap.add_argument("--global_supplement", action="store_true")
    ap.add_argument("--global_supplement_mode", choices=["clean", "noisy_delay", "dropout"], default="clean")
    ap.add_argument("--global_delay_s", type=float, default=0.0)
    ap.add_argument("--global_position_noise_m", type=float, default=0.0)
    ap.add_argument("--global_velocity_noise_mps", type=float, default=0.0)
    ap.add_argument("--global_dropout_probability", type=float, default=0.0)
    ap.add_argument(
        "--diagnostic_allow_scene_variants",
        action="store_true",
        help="Diagnostic-only: allow pursuer guidance/speed A/B variants that production M1 freezes.",
    )
    ap.add_argument("--eval_freq", type=int, default=50_000)
    ap.add_argument("--eval_episodes", type=int, default=50)
    ap.add_argument("--milestone_eval_freq", type=int, default=100000)
    ap.add_argument("--milestone_eval_episodes", type=int, default=100)
    ap.add_argument("--eval_seed_base", type=int, default=2026081200)
    ap.add_argument("--eval_goal_r", type=float, default=None)
    ap.add_argument("--eval_capture_r", type=float, default=None)
    # Keep fixed evaluation conditions explicit instead of inheriting hidden defaults.
    ap.add_argument("--eval_field_tiles", type=int, default=None)
    ap.add_argument("--eval_start_margin_tiles", type=float, default=None)
    ap.add_argument("--eval_max_episode_steps", type=int, default=None)
    ap.add_argument("--target_goal_rate", type=float, default=1.01)
    ap.add_argument("--stop_on_target", action="store_true")
    ap.add_argument("--min_eval_step", type=int, default=0)
    ap.add_argument("--no_improve_evals", type=int, default=0)
    ap.add_argument("--no_improve_min_step", type=int, default=0)
    ap.add_argument("--stop_if_goal_below", type=float, default=-1.0)
    ap.add_argument("--use_eval_callback", action="store_true", help="Run external periodic evaluation and save best_eval_model.zip.")
    ap.add_argument("--no_eval_callback", action="store_true")
    ap.add_argument("--eval_current_course", action="store_true")
    ap.add_argument(
        "--eval_async",
        action="store_true",
        help="Run fixed-condition external evaluation without blocking training.",
    )
    ap.add_argument("--eval_active_gpu", type=int, default=None)
    ap.add_argument("--eval_cuda_visible_devices", type=str, default=None)
    ap.add_argument("--use_llm_teacher_prior", action="store_true")
    ap.add_argument("--llm_phase_a_labels", type=str, default=None)
    ap.add_argument("--llm_actor_teacher_ckpt", type=str, default=None)
    ap.add_argument("--llm_prior_lambda", type=float, default=0.02)
    ap.add_argument("--llm_prior_batch_size", type=int, default=128)
    ap.add_argument("--llm_prior_gradient_steps", type=int, default=2)
    ap.add_argument("--llm_prior_start_step", type=int, default=0)
    ap.add_argument("--llm_prior_pretrain_gradient_steps", type=int, default=0)
    ap.add_argument("--llm_prior_pretrain_learning_rate", type=float, default=None)
    ap.add_argument("--llm_pretrain_labels", type=str, default=None)
    ap.add_argument("--llm_pretrain_teacher_ckpt", type=str, default=None)
    ap.add_argument("--use_online_llm_api", action="store_true")
    ap.add_argument("--online_llm_model", type=str, default="gpt-5.5")
    ap.add_argument("--online_llm_base_url", type=str, default=None)
    ap.add_argument("--online_llm_api_key_env", type=str, default="OPENAI_API_KEY")
    ap.add_argument("--online_llm_query_interval_steps", type=int, default=4096)
    ap.add_argument("--online_llm_query_states", type=int, default=32)
    ap.add_argument("--online_llm_high_risk_ratio", type=float, default=0.80)
    ap.add_argument("--online_llm_candidate_stride", type=int, default=64)
    ap.add_argument("--online_llm_replay_size", type=int, default=4096)
    ap.add_argument("--online_llm_prior_lambda", type=float, default=0.03)
    ap.add_argument("--online_llm_prior_batch_size", type=int, default=128)
    ap.add_argument("--online_llm_prior_gradient_steps", type=int, default=16)
    ap.add_argument("--online_llm_start_step", type=int, default=2048)
    ap.add_argument("--online_llm_timeout", type=float, default=90.0)
    ap.add_argument("--online_llm_max_retries", type=int, default=2)
    ap.add_argument("--online_llm_min_confidence", type=float, default=0.0)
    ap.add_argument(
        "--llm_teacher_target_semantics",
        type=str,
        default=None,
        choices=["full_twist", "residual_twist"],
    )
    ap.add_argument("--sensor_mode", type=str, default=None, choices=["legacy", "realistic", "synthetic", "raycast", "field_fusion", "oracle", "rtx", "ros_replay"])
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
    ap.add_argument(
        "--pursuer_guidance_mode",
        choices=["global_pure_pursuit", "sensor_pn"],
        default="sensor_pn",
    )
    ap.add_argument("--pursuer_pn_gain", type=float, default=3.0)
    ap.add_argument("--pursuer_sensor_hz", type=float, default=10.0)
    ap.add_argument("--pursuer_sensor_range_min", type=float, default=0.05)
    ap.add_argument("--pursuer_sensor_range_max", type=float, default=16.0)
    ap.add_argument("--pursuer_sensor_rgb_range", type=float, default=4.0)
    ap.add_argument("--pursuer_sensor_fov_deg", type=float, default=120.0)
    ap.add_argument("--pursuer_sensor_range_noise", type=float, default=0.03)
    ap.add_argument("--pursuer_sensor_bearing_noise_deg", type=float, default=0.8)
    ap.add_argument("--pursuer_sensor_dropout", type=float, default=0.02)
    ap.add_argument("--pursuer_sensor_los_alpha", type=float, default=0.35)
    ap.add_argument("--pursuer_sensor_stale_timeout", type=float, default=0.30)
    ap.add_argument("--pursuer_sensor_reacquire_timeout", type=float, default=1.0)
    ap.add_argument("--pursuer_sensor_lidar_track", action=argparse.BooleanOptionalAction, default=True)

    ap.add_argument("--resume_path", type=str, default=None)
    ap.add_argument("--resume_policy_warmup_steps", type=int, default=0)
    ap.add_argument("--freeze_actor_steps", type=int, default=0)
    ap.add_argument("--ckpt_freq", type=int, default=50_000)
    ap.add_argument("--max_episode_steps", type=int, default=1500)
    ap.add_argument("--learning_rate", type=float, default=None)
    ap.add_argument("--ent_coef", type=float, default=None)
    ap.add_argument("--learning_rate_final", type=float, default=None)
    ap.add_argument("--lr_schedule", type=str, default="constant", choices=["constant", "linear"])
    ap.add_argument("--sac_batch_size", type=int, default=256)
    ap.add_argument("--sac_buffer_size", type=int, default=500_000)
    ap.add_argument("--sac_learning_starts", type=int, default=10_000)
    ap.add_argument("--sac_gamma", type=float, default=0.999)
    ap.add_argument("--sac_tau", type=float, default=0.005)
    ap.add_argument("--sac_net_arch", type=str, default="512,512,512")
    ap.add_argument("--iq_net_arch", type=str, default="512,512,512")
    ap.add_argument("--ppo_n_steps", type=int, default=1024)
    ap.add_argument("--ppo_batch_size", type=int, default=256)
    ap.add_argument("--ppo_n_epochs", type=int, default=10)
    ap.add_argument("--ppo_clip_range", type=float, default=0.20)
    ap.add_argument("--ppo_vf_coef", type=float, default=0.5)
    ap.add_argument("--ppo_max_grad_norm", type=float, default=0.5)
    ap.add_argument("--ppo_log_std_init", type=float, default=0.0)
    ap.add_argument("--ppo_action_mean_init", type=str, default=None,
                    help="Formal V4 trainable action_net bias, e.g. 0.30,0,0")
    ap.add_argument("--ppo_log_std_vector", type=str, default=None,
                    help="Formal V4 per-axis trainable log_std, e.g. -0.90,-0.50,-0.70")
    ap.add_argument("--ppo_gamma", type=float, default=0.999)
    ap.add_argument("--ppo_gae_lambda", type=float, default=0.98)
    ap.add_argument("--ppo_activation", type=str, default="tanh", choices=["tanh", "silu"])
    ap.add_argument("--ppo_separate_pi_vf", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--ppo_ortho_init", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--use_mirror_symmetry", action="store_true")
    ap.add_argument("--mirror_symmetry_lambda", type=float, default=0.03)
    ap.add_argument("--mirror_symmetry_batch_size", type=int, default=128)
    ap.add_argument("--mirror_symmetry_gradient_steps", type=int, default=8)
    ap.add_argument(
        "--resume_ppo_log_std",
        type=float,
        default=None,
        help="Override PPO policy log_std after loading --resume_path.",
    )
    ap.add_argument("--res_scale", type=float, default=None)
    ap.add_argument("--residual_scale", type=float, default=None)
    ap.add_argument("--base_beta", type=float, default=None)
    ap.add_argument("--policy_scale", type=float, default=None)
    ap.add_argument("--guidance_alpha", type=float, default=None)
    ap.add_argument("--guidance_anneal", action="store_true")
    ap.add_argument("--guidance_start_alpha", type=float, default=None)
    ap.add_argument("--guidance_end_alpha", type=float, default=0.0)
    ap.add_argument("--guidance_anneal_steps", type=int, default=1_000_000)
    ap.add_argument("--guidance_anneal_start_step", type=int, default=0)
    ap.add_argument("--guidance_anneal_curve", type=str, default="linear", choices=["linear", "cosine", "cos"])
    ap.add_argument("--guidance_anneal_log_freq", type=int, default=25000)
    ap.add_argument("--blend_anneal", action="store_true")
    ap.add_argument("--base_beta_start", type=float, default=None)
    ap.add_argument("--base_beta_end", type=float, default=0.0)
    ap.add_argument("--policy_scale_start", type=float, default=None)
    ap.add_argument("--policy_scale_end", type=float, default=1.0)
    ap.add_argument("--blend_anneal_steps", type=int, default=1_000_000)
    ap.add_argument("--blend_anneal_start_step", type=int, default=0)
    ap.add_argument("--blend_anneal_curve", type=str, default="linear", choices=["linear", "cosine", "cos"])
    ap.add_argument("--blend_anneal_log_freq", type=int, default=25000)
    ap.add_argument("--pn_gain_evader", type=float, default=None)
    ap.add_argument("--guidance_base", type=str, default=None, choices=["pn", "lowspeed", "lowspeed_vf", "lowspeed_weakpn", "lowspeed_vf_weakpn", "multibase", "multibase_v2_ttc", "multibase_v2_gap_hold"])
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
    ap.add_argument("--risk_forward_speed_w", type=float, default=None)
    ap.add_argument("--risk_away_velocity_w", type=float, default=None)
    ap.add_argument("--action_direction_delta_w", type=float, default=None)
    ap.add_argument("--action_wz_delta_w", type=float, default=None)
    ap.add_argument("--escape_side_flip_w", type=float, default=None)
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
    ap.add_argument("--render", action="store_true")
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
    ap.add_argument("--action_frame", choices=["body", "goal", "hybrid"], default="body")
    ap.add_argument("--event_v2", action="store_true")
    ap.add_argument("--device_calibration", type=str, default=None)
    ap.add_argument("--randomization_config", type=str, default=None)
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
    ap.add_argument("--m1_brick_scene", action="store_true")
    ap.add_argument("--m1_tile_size", type=float, default=None)
    ap.add_argument("--m1_field_tiles", type=int, default=None)
    ap.add_argument("--m1_start_margin_tiles", type=float, default=None)
    ap.add_argument("--m1_pos_noise", type=float, default=None)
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
    ap.add_argument("--obs_camera_dropout", type=float, default=None)
    ap.add_argument("--obs_lidar_dropout", type=float, default=None)
    ap.add_argument("--obs_range_scale", type=float, default=None)
    ap.add_argument("--obs_radial_rate_scale", type=float, default=None)
    ap.add_argument("--obs_bearing_rate_scale", type=float, default=None)
    ap.add_argument("--obs_speed_scale", type=float, default=None)
    ap.add_argument("--obs_yaw_rate_scale", type=float, default=None)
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

    pre_args, _ = ap.parse_known_args()
    if pre_args.config_json:
        config_path = Path(pre_args.config_json)
        config_data = json.loads(config_path.read_text(encoding="utf-8"))
        valid_dests = {action.dest for action in ap._actions}
        unknown = sorted(set(config_data) - valid_dests)
        if unknown:
            raise SystemExit(f"config_json contains unknown arguments: {unknown}")
        ap.set_defaults(**config_data)
    args = ap.parse_args()
    if getattr(args, 'mode', 'train') == 'train' and not (
            getattr(args, 'steps', None) or getattr(args, 'bottom_steps', None)):
        ap.error('Provide the training duration at launch')
    speed_budgets = (
        1.0 if args.safe_speed_budget is None else float(args.safe_speed_budget),
        0.75 if args.moderate_risk_speed_budget is None else float(args.moderate_risk_speed_budget),
        0.60 if args.high_risk_speed_budget is None else float(args.high_risk_speed_budget),
    )
    if not all(0.0 < value <= 1.0 for value in speed_budgets):
        raise SystemExit("speed budgets must be in (0, 1]")
    if not speed_budgets[0] >= speed_budgets[1] >= speed_budgets[2]:
        raise SystemExit("speed budgets must satisfy safe >= moderate-risk >= high-risk")
    if args.goal_approach_radius is not None and float(args.goal_approach_radius) <= float(args.goal_r):
        raise SystemExit("--goal_approach_radius must be greater than --goal_r")
    if args.goal_approach_min_speed_scale is not None and not 0.0 < float(args.goal_approach_min_speed_scale) <= 1.0:
        raise SystemExit("--goal_approach_min_speed_scale must be in (0, 1]")
    if args.goal_approach_turn_rate_scale is not None and float(args.goal_approach_turn_rate_scale) < 1.0:
        raise SystemExit("--goal_approach_turn_rate_scale must be at least 1")
    if int(args.frame_stack) < 1:
        raise SystemExit("--frame_stack must be at least 1")
    if not 0.0 <= float(args.curriculum_final_mix_ratio) <= 1.0:
        raise SystemExit("--curriculum_final_mix_ratio must be in [0, 1]")
    if not 0.0 <= float(args.curriculum_near_final_mix_ratio) <= 1.0:
        raise SystemExit("--curriculum_near_final_mix_ratio must be in [0, 1]")
    if float(args.curriculum_final_mix_ratio) + float(args.curriculum_near_final_mix_ratio) > 1.0:
        raise SystemExit("curriculum final and near-final mix ratios must sum to at most 1")
    if not 0.0 <= float(args.curriculum_yaw_edge_ratio) <= 1.0:
        raise SystemExit("--curriculum_yaw_edge_ratio must be in [0, 1]")
    if not 0.0 <= float(args.curriculum_yaw_edge_min_deg) <= float(args.curriculum_yaw_edge_max_deg):
        raise SystemExit("yaw edge bounds must satisfy 0 <= min <= max")
    if float(args.curriculum_yaw_edge_max_deg) > 32.0:
        raise SystemExit("yaw edge curriculum must remain inside the frozen difficulty=0.4 support of +/-32 degrees")
    if bool(args.use_online_llm_api) and bool(args.use_llm_teacher_prior):
        raise SystemExit("online LLM API training cannot use cached label/teacher prior at the same time")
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
    if args.sensor_mode in ("synthetic", "raycast", "field_fusion", "oracle"):
        args.realistic_env = True
    if args.sensor_mode == "field_fusion" and args.obs_contract != "mecanum_v1":
        raise SystemExit("--sensor_mode field_fusion requires the unchanged mecanum_v1 29D actor contract")

    if bool(args.m1_brick_scene):
        if args.pursuer_guidance_mode != "sensor_pn" and not bool(args.diagnostic_allow_scene_variants):
            raise SystemExit("M1 real-car training requires --pursuer_guidance_mode sensor_pn")
        if args.pursuer_speed_ratio is not None and not bool(args.diagnostic_allow_scene_variants):
            raise SystemExit("M1 frozen scene forbids --pursuer_speed_ratio; use --difficulty only")
        if args.sensor_mode is None:
            args.sensor_mode = "raycast"
            args.realistic_env = True
        if args.device_calibration is None:
            args.device_calibration = "mecanum_device_params.yaml"
        if float(args.goal_r) <= 0.0:
            raise SystemExit("--goal_r must be positive")
        if float(args.capture_r) <= 0.0:
            raise SystemExit("--capture_r must be positive")
        if args.curriculum_start_difficulty == 0.85:
            args.curriculum_start_difficulty = float(args.difficulty)
        if args.curriculum_end_difficulty == 1.0:
            args.curriculum_end_difficulty = float(args.difficulty)
        if args.curriculum_start_capture_r is None:
            args.curriculum_start_capture_r = float(args.capture_r)
        if args.curriculum_end_capture_r is None:
            args.curriculum_end_capture_r = float(args.capture_r)
        args.curriculum_start_goal_r = float(args.goal_r)

    if args.curriculum_start_capture_r is None:
        args.curriculum_start_capture_r = float(args.capture_r)
    if args.curriculum_end_capture_r is None:
        args.curriculum_end_capture_r = float(args.capture_r)
    if float(args.curriculum_start_capture_r) > float(args.curriculum_end_capture_r):
        raise SystemExit("capture curriculum must progress from a smaller radius to the final radius")

    # ---- V3 scratch experiment invariants ----
    # No resume, no curriculum, no blend/guidance annealing.
    if args.resume_path is not None:
        raise SystemExit("heading scratch training forbids --resume_path")
    if bool(args.curriculum_enabled):
        raise SystemExit("V3 scratch training forbids --curriculum_enabled")
    if bool(args.adaptive_curriculum):
        raise SystemExit("heading scratch training forbids --adaptive_curriculum")
    if bool(args.guidance_anneal) or bool(args.blend_anneal):
        raise SystemExit("heading scratch training forbids guidance/blend annealing")
    args.curriculum_start_difficulty = float(args.difficulty)
    args.curriculum_end_difficulty = float(args.difficulty)
    args.curriculum_start_capture_r = float(args.capture_r)
    args.curriculum_end_capture_r = float(args.capture_r)
    args.curriculum_start_goal_r = float(args.goal_r)
    args.curriculum_steps = 1
    args.curriculum_final_mix_ratio = 0.0
    args.curriculum_near_final_mix_ratio = 0.0
    args.curriculum_yaw_edge_ratio = 0.0

    # ---- V3 contracts ----
    if str(args.reward_mode) in ("m1_v3_potential", "m1_v4_delta", "m1_v4_formal", "m1_v5_balanced"):
        if str(args.mode) != "model1":
            raise SystemExit(f"--reward_mode {args.reward_mode} is only valid with --mode model1")
        if args.algo != "ppo":
            raise SystemExit("M1 V3 requires pure PPO")
        # Old escape/risk/heading reward paths must be fully disabled.
        args.align_w = 0.0
        args.safety_w = 0.0
        args.danger_dist_penalty_w = 0.0
        args.anti_capture_closing_w = 0.0
        args.anti_capture_escape_w = 0.0
        args.risk_forward_speed_w = 0.0
        args.risk_away_velocity_w = 0.0
        args.action_direction_delta_w = 0.0
        args.action_wz_delta_w = 0.0
        args.escape_side_flip_w = 0.0
        args.goal_time_w = 0.0
        args.timeout_dist_w = 0.0
        args.near_goal_w = 0.0
        args.near_goal_time_w = 0.0
        args.early_caught_alpha = 0.0
        args.base_beta = 0.0
        args.policy_scale = 1.0
        args.res_scale = 1.0
        args.residual_scale = 1.0
        args.guidance_base = None
        if str(args.ppo_activation).lower() != "silu" or not bool(args.ppo_separate_pi_vf):
            raise SystemExit("M1 V3 requires --ppo_activation silu --ppo_separate_pi_vf")
        if str(args.reward_mode) == "m1_v4_delta":
            if args.v4_reward_variant == "goal_only":
                args.v4_safety_improvement_w = 0.0
                args.v4_boundary_penalty_w = 0.0
                args.v4_boundary_recovery_w = 0.0
            elif min(args.v4_safety_improvement_w, args.v4_boundary_penalty_w, args.v4_boundary_recovery_w) <= 0.0:
                raise SystemExit("balanced V4 requires positive safety/boundary weights")
        if str(args.reward_mode) == "m1_v4_formal":
            if args.ppo_action_mean_init is None or args.ppo_log_std_vector is None:
                raise SystemExit("M1 formal V4 requires --ppo_action_mean_init and --ppo_log_std_vector")
            if (not bool(args.diagnostic_allow_scene_variants)) and any(float(v) != 0.0 for v in (
                args.v4_formal_safety_dmin_w,
                args.v4_formal_safety_ttc_w,
                args.v4_formal_safety_risk_w,
                args.v4_formal_boundary_w,
                args.v4_formal_boundary_critical_occupancy,
            )):
                raise SystemExit("formal V4 first M1 contract requires Safety=0 and Boundary=0")
            if float(args.v4_formal_progress_w) <= 0.0:
                raise SystemExit("formal V4 goal progress must be positive")
        if str(args.reward_mode) == "m1_v5_balanced":
            if args.ppo_log_std_vector is None:
                raise SystemExit("M1 V5 requires --ppo_log_std_vector")
            if min(
                float(args.v5_goal_progress_per_m),
                float(args.v5_risk_cost_w),
                float(args.v5_boundary_cost_w),
            ) <= 0.0:
                raise SystemExit("M1 V5 goal/risk/boundary weights must be positive")
            if float(args.v5_goal_progress_per_m) <= max(
                float(args.v5_risk_cost_w), float(args.v5_boundary_cost_w)
            ):
                raise SystemExit("M1 V5 goal progress must dominate each auxiliary potential")
    if bool(args.m1_brick_scene):
        if args.m1_field_tiles is None:
            args.m1_field_tiles = 12
        if args.m1_start_margin_tiles is None:
            args.m1_start_margin_tiles = 2.5

    run_dir = (
        Path(args.run_dir)
        if args.run_dir
        else Path("runs_isaac") / f"{args.mode}_{args.algo.upper()}_radar_camera_{int(time.time())}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = run_dir / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "command.txt").write_text(shlex.join(sys.argv) + "\n", encoding="utf-8")
    (run_dir / "pid.txt").write_text(f"{os.getpid()}\n", encoding="ascii")
    (run_dir / "resolved_args.json").write_text(
        json.dumps(vars(args), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    print("===== Isaac physical radar+camera observation training =====")
    print("mode:", args.mode)
    print("algo:", args.algo)
    print("steps:", args.steps)
    print("resume:", args.resume_path)
    print("run_dir:", run_dir)

    param_kwargs = dict(
        goal_r=float(args.goal_r),
        capture_r=float(args.capture_r),
        realistic_env=bool(args.realistic_env),
        pursuer_guidance_mode=str(args.pursuer_guidance_mode),
        pursuer_pn_gain=float(args.pursuer_pn_gain),
        pursuer_sensor_hz=float(args.pursuer_sensor_hz),
        pursuer_sensor_range_min=float(args.pursuer_sensor_range_min),
        pursuer_sensor_range_max=float(args.pursuer_sensor_range_max),
        pursuer_sensor_rgb_range=float(args.pursuer_sensor_rgb_range),
        pursuer_sensor_fov_deg=float(args.pursuer_sensor_fov_deg),
        pursuer_sensor_range_noise=float(args.pursuer_sensor_range_noise),
        pursuer_sensor_bearing_noise_deg=float(args.pursuer_sensor_bearing_noise_deg),
        pursuer_sensor_dropout=float(args.pursuer_sensor_dropout),
        pursuer_sensor_los_alpha=float(args.pursuer_sensor_los_alpha),
        pursuer_sensor_stale_timeout=float(args.pursuer_sensor_stale_timeout),
        pursuer_sensor_reacquire_timeout=float(args.pursuer_sensor_reacquire_timeout),
        pursuer_sensor_lidar_track=bool(args.pursuer_sensor_lidar_track),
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
        if args.pursuer_speed_ratio is None:
            param_kwargs.pop("pursuer_speed_ratio", None)
        if args.sensor_mode is not None:
            param_kwargs["sensor_mode"] = str(args.sensor_mode)
        if str(param_kwargs.get("sensor_mode", "")).lower() in ("synthetic", "raycast", "field_fusion", "oracle"):
            param_kwargs["realistic_env"] = True
    if bool(args.sensor_global_obs):
        param_kwargs["sensor_global_obs"] = True
    if bool(args.hsv_sim_camera):
        param_kwargs["hsv_camera_enabled"] = True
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
    for name in [
        "speed_randomization",
        "accel_randomization",
        "tau_randomization",
        "action_delay_steps",
        "action_rate_limit",
        "action_deadband",
        "action_noise_std",
        "actuator_bias_std",
        "yaw_rate_scale_randomization",
        "slip_angle_std_deg",
        "velocity_noise_std",
        "global_pos_noise",
        "global_heading_noise_deg",
        "global_rate_noise",
        "initial_pose_noise",
        "initial_heading_noise_deg",
        "initial_yaw_span_deg",
        "tire_static_friction",
        "tire_dynamic_friction",
        "tire_friction_randomization",
        "lateral_friction_reserve",
        "longitudinal_tau",
        "longitudinal_accel_limit",
        "brake_accel_limit",
        "rolling_resistance_coeff",
        "air_drag_coeff",
        "frontal_area",
        "yaw_rate_tau",
        "yaw_inertia_randomization",
        "sensor_latency_steps",
        "car_mass",
        "car_length",
        "car_width",
        "car_height",
        "ground_static_friction",
        "ground_dynamic_friction",
        "ground_restitution",
        "gravity",
        "air_density",
        "yaw_inertia_kgm2",
        "tire_slip_gain_deg",
        "linear_damping",
        "angular_damping",
        "solver_position_iterations",
        "solver_velocity_iterations",
        "physics_dt",
        "m1_tile_size",
        "m1_field_tiles",
        "m1_start_margin_tiles",
        "m1_pos_noise",
        "m1_pursuer_distance",
        "m1_pursuer_distance_noise",
        "m1_intercept_angle_deg",
        "m1_intercept_angle_noise_deg",
        "m1_num_pursuers",
        "m1_single_pursuer_angle_center_deg",
        "m1_single_pursuer_angle_noise_deg",
        "m1_turn_forward_speed",
        "m1_max_yaw_rate",
        "mecanum_vx_max",
        "mecanum_vy_max",
        "mecanum_wz_max",
        "mecanum_vx_accel",
        "mecanum_vy_accel",
        "mecanum_wz_accel",
        "mecanum_vx_decel",
        "mecanum_vy_decel",
        "mecanum_wz_decel",
        "mecanum_vx_tau",
        "mecanum_vy_tau",
        "mecanum_wz_tau",
        "mecanum_deadband",
        "mecanum_vx_deadband",
        "mecanum_vy_deadband",
        "mecanum_wz_deadband",
        "mecanum_delay_ms",
        "mecanum_vx_delay_ms",
        "mecanum_vy_delay_ms",
        "mecanum_wz_delay_ms",
        "mecanum_vx_bias_std",
        "mecanum_vy_bias_std",
        "mecanum_wz_bias_std",
        "mecanum_vx_noise_std",
        "mecanum_vy_noise_std",
        "mecanum_wz_noise_std",
        "mecanum_additive_noise_vx",
        "mecanum_additive_noise_vy",
        "mecanum_additive_noise_wz",
        "mecanum_slip_randomization",
        "mecanum_vy_efficiency",
        "mecanum_cross_coupling",
        "mecanum_slip_m00",
        "mecanum_slip_m01",
        "mecanum_slip_m02",
        "mecanum_slip_m10",
        "mecanum_slip_m11",
        "mecanum_slip_m12",
        "mecanum_slip_m20",
        "mecanum_slip_m21",
        "mecanum_slip_m22",
        "pursuer_speed_ratio",
        "obs_camera_dropout",
        "obs_lidar_dropout",
        "obs_range_scale",
        "obs_radial_rate_scale",
        "obs_bearing_rate_scale",
        "obs_speed_scale",
        "obs_yaw_rate_scale",
        "obs_range_noise_std",
        "obs_bearing_noise_deg",
        "obs_radial_rate_noise_std",
        "obs_max_measurement_age",
        "obs_camera_hz",
        "obs_lidar_hz",
        "obs_imu_hz",
        "obs_odom_hz",
        "obs_camera_jitter_std",
        "obs_lidar_jitter_std",
        "obs_imu_jitter_std",
        "obs_odom_jitter_std",
        "obs_self_v_noise_std",
        "obs_self_wz_noise_std",
        "obs_self_bias_walk_std",
        "field_network_timeout_s",
        "field_network_hz",
        "field_network_dropout",
        "field_lidar_dropout",
        "field_camera_dropout",
        "field_initial_position_std_m",
        "field_initial_yaw_std_deg",
        "field_odom_v_scale_std",
        "field_odom_w_scale_std",
        "field_burst_start_prob_per_s",
        "res_scale",
        "base_beta",
        "policy_scale",
        "pn_gain_evader",
        "guidance_base",
        "base_goal_w",
        "base_avoid_w",
        "base_gap_w",
        "base_pn_w",
        "base_near_goal_goal_w",
        "base_near_goal_avoid_w",
        "base_safe_radius",
        "base_heading_gain",
        "safety_w",
        "danger_w",
        "danger_dist_penalty_w",
        "R_GOAL",
        "R_CAUGHT",
        "R_OOB",
        "R_TIMEOUT",
        "reward_clip_abs",
        "early_caught_alpha",
        "anti_capture_warning_margin",
        "anti_capture_closing_w",
        "anti_capture_escape_w",
        "anti_capture_speed_scale",
        "anti_capture_min_confidence",
        "anti_capture_max_age_norm",
        "risk_forward_speed_w",
        "risk_away_velocity_w",
        "action_direction_delta_w",
        "action_wz_delta_w",
        "escape_side_flip_w",
        "safe_speed_budget",
        "moderate_risk_speed_budget",
        "high_risk_speed_budget",
        "goal_approach_radius",
        "goal_approach_min_speed_scale",
        "goal_approach_turn_rate_scale",
        "align_w",
        "ctrl_cost",
        "progress_w",
        "goal_time_w",
        "timeout_dist_w",
        "near_goal_w",
        "near_goal_radius",
        "near_goal_time_w",
        "near_goal_heading_w",
        "radar_range",
        "radar_fov_deg",
        "radar_range_noise",
        "radar_bearing_noise_deg",
        "radar_rate_noise",
        "radar_dropout",
        "camera_range",
        "camera_fov_deg",
        "camera_vfov_deg",
        "camera_bearing_noise_deg",
        "camera_rate_noise",
        "camera_box_noise",
        "camera_dropout",
        "hsv_marker_size",
        "hsv_min_marker_fraction",
        "hsv_image_width",
        "hsv_image_height",
        "hsv_pixel_noise_std",
        "hsv_blur_kernel",
        "hsv_occlusion_prob",
        "hsv_false_blob_prob",
        "hsv_brightness_randomization",
        "hsv_saturation_randomization",
        "lidar_num_beams",
        "lidar_angle_min_deg",
        "lidar_angle_max_deg",
        "lidar_range_min",
        "lidar_range_max",
        "lidar_range_resolution",
        "lidar_object_radius",
        "ackermann_wheelbase",
        "ackermann_max_steer_deg",
        "ackermann_servo_resolution_deg",
        "ackermann_min_speed",
        "ackermann_max_speed",
    ]:
        value = getattr(args, name)
        if value is not None:
            if name == "guidance_base":
                param_kwargs[name] = str(value)
            else:
                param_kwargs[name] = int(value) if name in ("action_delay_steps", "sensor_latency_steps", "solver_position_iterations", "solver_velocity_iterations", "hsv_image_width", "hsv_image_height", "hsv_blur_kernel", "lidar_num_beams", "m1_field_tiles", "m1_num_pursuers") else float(value)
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
                m1_num_pursuers=int(args.m1_num_pursuers),
                m1_scene_distribution=str(args.m1_scene_distribution),
                m1_single_pursuer_angle_center_deg=float(args.m1_single_pursuer_angle_center_deg),
                m1_single_pursuer_angle_noise_deg=float(args.m1_single_pursuer_angle_noise_deg),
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
    if args.residual_scale is not None and args.res_scale is None:
        args.res_scale = float(args.residual_scale)
    if args.guidance_alpha is not None:
        param_kwargs["res_scale"] = float(args.guidance_alpha)
    elif args.guidance_start_alpha is not None:
        param_kwargs["res_scale"] = float(args.guidance_start_alpha)
    if args.base_beta is not None:
        param_kwargs["base_beta"] = float(args.base_beta)
    elif args.base_beta_start is not None:
        param_kwargs["base_beta"] = float(args.base_beta_start)
    if args.policy_scale is not None:
        param_kwargs["policy_scale"] = float(args.policy_scale)
        param_kwargs["res_scale"] = float(args.policy_scale)
    elif args.policy_scale_start is not None:
        param_kwargs["policy_scale"] = float(args.policy_scale_start)
        param_kwargs["res_scale"] = float(args.policy_scale_start)
    elif "res_scale" in param_kwargs:
        param_kwargs["policy_scale"] = float(param_kwargs["res_scale"])

    if use_mecanum:
        param_kwargs.update(
            dict(
                drive_model="mecanum",
                obs_contract="mecanum_v1",
                action_contract="twist_v1",
                action_frame=str(args.action_frame),
                event_v2=bool(args.event_v2),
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
    params = params_cls(**filter_param_kwargs(params_cls, param_kwargs))

    env = env_cls(
        mode=args.mode,
        difficulty=float(args.difficulty),
        max_episode_steps=int(args.max_episode_steps),
        params=params,
        render=bool(args.render),
    )
    if float(args.curriculum_yaw_edge_ratio) > 0.0:
        env = YawEdgeCurriculumWrapper(
            env,
            ratio=float(args.curriculum_yaw_edge_ratio),
            min_abs_deg=float(args.curriculum_yaw_edge_min_deg),
            max_abs_deg=float(args.curriculum_yaw_edge_max_deg),
            side=str(args.curriculum_yaw_edge_side),
            seed=int(args.seed),
        )
        print(
            "[YawEdgeCurriculum] enabled "
            f"ratio={float(args.curriculum_yaw_edge_ratio):.3f} "
            f"side={str(args.curriculum_yaw_edge_side)} "
            f"abs_yaw_deg={float(args.curriculum_yaw_edge_min_deg):.1f}-"
            f"{float(args.curriculum_yaw_edge_max_deg):.1f}"
        )
    if float(args.curriculum_final_mix_ratio) > 0.0 or float(args.curriculum_near_final_mix_ratio) > 0.0:
        near_final_difficulty = args.curriculum_near_final_difficulty
        if near_final_difficulty is None:
            near_final_difficulty = max(
                float(args.curriculum_start_difficulty),
                float(args.curriculum_end_difficulty) - 0.075,
            )
        near_final_capture_r = args.curriculum_near_final_capture_r
        if near_final_capture_r is None:
            near_final_capture_r = float(args.curriculum_end_capture_r)
        env = MixedCurriculumWrapper(
            env,
            current_difficulty=float(args.curriculum_start_difficulty),
            current_capture_r=float(args.curriculum_start_capture_r),
            final_difficulty=float(args.curriculum_end_difficulty),
            final_capture_r=float(args.curriculum_end_capture_r),
            final_ratio=float(args.curriculum_final_mix_ratio),
            near_final_ratio=float(args.curriculum_near_final_mix_ratio),
            near_final_difficulty=float(near_final_difficulty),
            near_final_capture_r=float(near_final_capture_r),
            seed=int(args.seed),
        )
        print(
            "[MixedCurriculum] enabled "
            f"final_ratio={float(args.curriculum_final_mix_ratio):.3f} "
            f"near_final_ratio={float(args.curriculum_near_final_mix_ratio):.3f} "
            f"near_final={float(near_final_difficulty):.3f}/{float(near_final_capture_r):.3f}"
        )
    if bool(args.global_supplement):
        env = GlobalStateSupplement(
            env,
            mode=str(args.global_supplement_mode),
            delay_s=float(args.global_delay_s),
            position_noise_m=float(args.global_position_noise_m),
            velocity_noise_mps=float(args.global_velocity_noise_mps),
            dropout_probability=float(args.global_dropout_probability),
            seed=int(args.seed),
        )
        print(
            "[GlobalStateSupplement] enabled "
            f"mode={args.global_supplement_mode} delay_s={args.global_delay_s} "
            f"pos_noise_m={args.global_position_noise_m} vel_noise_mps={args.global_velocity_noise_mps} "
            f"dropout={args.global_dropout_probability} policy_observation_shape={env.observation_space.shape}"
        )
    if int(args.frame_stack) > 1:
        env = SensorFrameStack(env, int(args.frame_stack))
        print(
            f"[SensorFrameStack] enabled frames={int(args.frame_stack)} "
            f"policy_observation_shape={env.observation_space.shape}"
        )
    env.reset(seed=args.seed)
    monitor_info_keywords = [
        "done_goal",
        "done_caught",
        "done_oob",
        "done_timeout",
        "difficulty",
        "goal_r",
        "capture_r",
        "d_goal",
        "dmin",
        "sensor_dmin",
        "sensor_radial_rate",
        "sensor_threat_confidence",
        "sensor_warning",
        "sensor_closing_norm",
        "sensor_escape_norm",
        "sensor_ttc",
        "sensor_risk",
        "speed_budget",
        "direction_delta_rad",
        "escape_side",
        "escape_hold_steps",
    ]
    if float(args.curriculum_final_mix_ratio) > 0.0 or float(args.curriculum_near_final_mix_ratio) > 0.0:
        monitor_info_keywords.append("curriculum_sample_kind")
    if float(args.curriculum_yaw_edge_ratio) > 0.0:
        monitor_info_keywords.extend(("curriculum_yaw_edge", "curriculum_yaw_offset_deg"))
    env = Monitor(
        env,
        filename=str(run_dir / "monitor.csv"),
        info_keywords=tuple(monitor_info_keywords),
    )

    model_cls = {"sac": SAC, "td3": TD3, "ppo": PPO}[args.algo]

    if args.resume_path:
        model = model_cls.load(args.resume_path, env=env, device=args.device)
        print("[Resume] loaded:", args.resume_path)

        if args.learning_rate is not None:
            resumed_lr_schedule = make_learning_rate_schedule(
                float(args.learning_rate),
                None if args.learning_rate_final is None else float(args.learning_rate_final),
                str(args.lr_schedule),
            )
            model.lr_schedule = resumed_lr_schedule if callable(resumed_lr_schedule) else (lambda _: resumed_lr_schedule)
            try:
                model.learning_rate = float(args.learning_rate)
            except Exception:
                pass
            for optimizer in [getattr(model, "policy", None) and getattr(model.policy, "optimizer", None),
                              getattr(model, "actor", None) and getattr(model.actor, "optimizer", None),
                              getattr(model, "critic", None) and getattr(model.critic, "optimizer", None)]:
                if optimizer is None:
                    continue
                for group in optimizer.param_groups:
                    group["lr"] = float(args.learning_rate)
            print(
                "[Resume] override learning_rate: "
                f"initial={float(args.learning_rate):.6g} "
                f"final={args.learning_rate_final} schedule={args.lr_schedule}"
            )

        if isinstance(model, PPO):
            resumed_clip_range = float(args.ppo_clip_range)
            model.clip_range = lambda _progress_remaining: resumed_clip_range
            model.n_epochs = int(args.ppo_n_epochs)
            model.vf_coef = float(args.ppo_vf_coef)
            model.max_grad_norm = float(args.ppo_max_grad_norm)
            print(
                "[Resume] override PPO optimization:",
                f"clip_range={float(args.ppo_clip_range)}",
                f"n_epochs={model.n_epochs}",
                f"vf_coef={model.vf_coef}",
                f"max_grad_norm={model.max_grad_norm}",
            )
            if args.ent_coef is not None:
                model.ent_coef = float(args.ent_coef)
                print("[Resume] override PPO ent_coef:", model.ent_coef)
            if args.resume_ppo_log_std is not None:
                with th.no_grad():
                    model.policy.log_std.fill_(float(args.resume_ppo_log_std))
                print(
                    "[Resume] override PPO log_std:",
                    float(model.policy.log_std.detach().mean().cpu().item()),
                )

        if isinstance(model, SAC):
            resumed_ent_coef = 0.01 if args.ent_coef is None else float(args.ent_coef)
            model.ent_coef = resumed_ent_coef
            model.ent_coef_tensor = th.tensor(resumed_ent_coef, device=model.device)
            model.log_ent_coef = None
            model.ent_coef_optimizer = None
    else:
        model = build_model(
            args.algo,
            env,
            args.device,
            args.mode,
            args.learning_rate,
            args.ent_coef,
            args.learning_rate_final,
            args.lr_schedule,
            args.sac_batch_size,
            args.sac_buffer_size,
            args.sac_learning_starts,
            args.sac_gamma,
            args.sac_tau,
            args.sac_net_arch,
            args.iq_net_arch,
            int(args.ppo_n_steps),
            int(args.ppo_batch_size),
            int(args.ppo_n_epochs),
            float(args.ppo_clip_range),
            float(args.ppo_vf_coef),
            float(args.ppo_max_grad_norm),
            float(args.ppo_log_std_init),
            float(args.ppo_gamma),
            float(args.ppo_gae_lambda),
            str(args.ppo_activation),
            bool(args.ppo_separate_pi_vf),
            bool(args.ppo_ortho_init),
        )

    apply_and_audit_ppo_initialization(model, args, run_dir)

    if bool(args.init_only):
        init_path = run_dir / "init_model"
        model.save(str(init_path))
        print("[InitOnly] saved:", str(init_path) + ".zip")
        env.close()
        return

    ckpt_cb = CheckpointCallback(
        save_freq=max(1, int(args.ckpt_freq)),
        save_path=str(ckpt_dir),
        name_prefix="model",
    )
    if bool(args.adaptive_curriculum):
        curriculum_cb = AdaptiveCurriculumCallback(
            start_difficulty=float(args.curriculum_start_difficulty),
            end_difficulty=float(args.curriculum_end_difficulty),
            start_capture_r=float(args.curriculum_start_capture_r),
            end_capture_r=float(args.curriculum_end_capture_r),
            min_difficulty=None if args.adaptive_min_difficulty is None else float(args.adaptive_min_difficulty),
            min_capture_r=None if args.adaptive_min_capture_r is None else float(args.adaptive_min_capture_r),
            window_episodes=int(args.adaptive_window_episodes),
            promote_goal_rate=float(args.adaptive_promote_goal_rate),
            demote_goal_rate=float(args.adaptive_demote_goal_rate),
            max_caught_rate=float(args.adaptive_max_caught_rate),
            max_timeout_rate=float(args.adaptive_max_timeout_rate),
            max_oob_rate=float(args.adaptive_max_oob_rate),
            difficulty_step=float(args.adaptive_difficulty_step),
            capture_r_step=float(args.adaptive_capture_r_step),
            min_update_steps=int(args.adaptive_min_update_steps),
            external_eval_only=bool(args.adaptive_external_eval_only),
            eval_promote_streak=int(args.adaptive_eval_promote_streak),
        )
    else:
        curriculum_cb = CurriculumCallback(
            total_steps=min(int(args.steps), int(args.curriculum_steps)),
            start_difficulty=float(args.curriculum_start_difficulty),
            end_difficulty=float(args.curriculum_end_difficulty),
            start_capture_r=float(args.curriculum_start_capture_r),
            end_capture_r=float(args.curriculum_end_capture_r),
            sensor_start_scale=float(args.curriculum_sensor_start_scale),
            sensor_end_scale=float(args.curriculum_sensor_end_scale),
            slip_start_scale=float(args.curriculum_slip_start_scale),
            slip_end_scale=float(args.curriculum_slip_end_scale),
            dropout_start_scale=float(args.curriculum_dropout_start_scale),
            dropout_end_scale=float(args.curriculum_dropout_end_scale),
        )
    callbacks = []
    if bool(args.use_mirror_symmetry):
        callbacks.append(
            MirrorSymmetryCallback(
                loss_weight=float(args.mirror_symmetry_lambda),
                batch_size=int(args.mirror_symmetry_batch_size),
                gradient_steps=int(args.mirror_symmetry_gradient_steps),
            )
        )
    if bool(args.guidance_anneal):
        start_alpha = args.guidance_start_alpha
        if start_alpha is None:
            start_alpha = args.guidance_alpha if args.guidance_alpha is not None else args.res_scale
        if start_alpha is None:
            start_alpha = 1.0
        callbacks.append(
            GuidanceAnnealCallback(
                total_steps=int(args.guidance_anneal_steps),
                start_alpha=float(start_alpha),
                end_alpha=float(args.guidance_end_alpha),
                start_step=int(args.guidance_anneal_start_step),
                curve=str(args.guidance_anneal_curve),
                log_freq=int(args.guidance_anneal_log_freq),
            )
        )
    if bool(args.blend_anneal):
        base_beta_start = args.base_beta_start if args.base_beta_start is not None else args.base_beta
        if base_beta_start is None:
            base_beta_start = 1.0
        policy_scale_start = args.policy_scale_start if args.policy_scale_start is not None else args.policy_scale
        if policy_scale_start is None:
            if args.guidance_alpha is not None:
                policy_scale_start = args.guidance_alpha
            elif args.res_scale is not None:
                policy_scale_start = args.res_scale
            else:
                policy_scale_start = 1.0
        callbacks.append(
            BlendAnnealCallback(
                total_steps=int(args.blend_anneal_steps),
                base_beta_start=float(base_beta_start),
                base_beta_end=float(args.base_beta_end),
                policy_scale_start=float(policy_scale_start),
                policy_scale_end=float(args.policy_scale_end),
                start_step=int(args.blend_anneal_start_step),
                curve=str(args.blend_anneal_curve),
                log_freq=int(args.blend_anneal_log_freq),
            )
        )
    if int(args.resume_policy_warmup_steps) > 0:
        callbacks.append(PolicyWarmupCallback(int(args.resume_policy_warmup_steps)))
    if int(args.freeze_actor_steps) > 0:
        callbacks.append(ActorFreezeCallback(int(args.freeze_actor_steps)))
    if bool(args.use_llm_teacher_prior):
        if ActorTeacherPriorCallback is None:
            raise SystemExit("llm_phase_a.sb3_callback is unavailable; sync llm_phase_a/ before using --use_llm_teacher_prior")
        if not args.llm_phase_a_labels or not args.llm_actor_teacher_ckpt:
            raise SystemExit("--use_llm_teacher_prior requires --llm_phase_a_labels and --llm_actor_teacher_ckpt")
        teacher_semantics = args.llm_teacher_target_semantics
        if teacher_semantics is None:
            teacher_semantics = "residual_twist" if args.mode == "model2" else "full_twist"
        callbacks.append(
            ActorTeacherPriorCallback(
                labels_path=str(args.llm_phase_a_labels),
                teacher_ckpt=str(args.llm_actor_teacher_ckpt),
                prior_lambda=float(args.llm_prior_lambda),
                batch_size=int(args.llm_prior_batch_size),
                gradient_steps=int(args.llm_prior_gradient_steps),
                start_step=int(args.llm_prior_start_step),
                pretrain_gradient_steps=int(args.llm_prior_pretrain_gradient_steps),
                pretrain_learning_rate=args.llm_prior_pretrain_learning_rate,
                pretrain_labels_path=args.llm_pretrain_labels,
                pretrain_teacher_ckpt=args.llm_pretrain_teacher_ckpt,
                expected_mode=str(args.mode),
                target_semantics=str(teacher_semantics),
            )
        )
    if bool(args.use_online_llm_api):
        if OnlineLLMAPIPriorCallback is None:
            raise SystemExit("OnlineLLMAPIPriorCallback is unavailable; sync llm_phase_a/ before using --use_online_llm_api")
        online_base_url = args.online_llm_base_url or os.environ.get("OPENAI_BASE_URL")
        if not online_base_url:
            raise SystemExit("--use_online_llm_api requires --online_llm_base_url or OPENAI_BASE_URL")
        online_policy_scale = 1.0 if args.mode == "model1" else (
            args.policy_scale if args.policy_scale is not None else (
                args.res_scale if args.res_scale is not None else 0.25
            )
        )
        online_base_beta = 0.0 if args.mode == "model1" else (
            1.0 if args.base_beta is None else float(args.base_beta)
        )
        callbacks.append(
            OnlineLLMAPIPriorCallback(
                run_dir=run_dir,
                mode=str(args.mode),
                model_name=str(args.online_llm_model),
                base_url=str(online_base_url),
                api_key_env=str(args.online_llm_api_key_env),
                query_interval_steps=int(args.online_llm_query_interval_steps),
                query_states=int(args.online_llm_query_states),
                high_risk_ratio=float(args.online_llm_high_risk_ratio),
                candidate_stride=int(args.online_llm_candidate_stride),
                replay_size=int(args.online_llm_replay_size),
                prior_lambda=float(args.online_llm_prior_lambda),
                batch_size=int(args.online_llm_prior_batch_size),
                gradient_steps=int(args.online_llm_prior_gradient_steps),
                start_step=int(args.online_llm_start_step),
                timeout=float(args.online_llm_timeout),
                max_retries=int(args.online_llm_max_retries),
                min_confidence=float(args.online_llm_min_confidence),
                difficulty=float(args.curriculum_start_difficulty),
                goal_r=float(args.goal_r),
                capture_r=float(args.curriculum_start_capture_r),
                policy_scale=float(online_policy_scale),
                base_beta=float(online_base_beta),
                guidance_base="none" if args.mode == "model1" else str(args.guidance_base or "multibase"),
                sensor_mode=str(args.sensor_mode or "realistic"),
            )
        )
    callbacks.append(ckpt_cb)
    if args.use_eval_callback and not args.no_eval_callback:
        sensor_eval_args = {
            "realistic_env": bool(args.realistic_env),
            "frame_stack": int(args.frame_stack),
            "pursuer_guidance_mode": str(args.pursuer_guidance_mode),
            "pursuer_pn_gain": float(args.pursuer_pn_gain),
            "pursuer_sensor_hz": float(args.pursuer_sensor_hz),
            "pursuer_sensor_range_min": float(args.pursuer_sensor_range_min),
            "pursuer_sensor_range_max": float(args.pursuer_sensor_range_max),
            "pursuer_sensor_rgb_range": float(args.pursuer_sensor_rgb_range),
            "pursuer_sensor_fov_deg": float(args.pursuer_sensor_fov_deg),
            "pursuer_sensor_range_noise": float(args.pursuer_sensor_range_noise),
            "pursuer_sensor_bearing_noise_deg": float(args.pursuer_sensor_bearing_noise_deg),
            "pursuer_sensor_dropout": float(args.pursuer_sensor_dropout),
            "pursuer_sensor_los_alpha": float(args.pursuer_sensor_los_alpha),
            "pursuer_sensor_stale_timeout": float(args.pursuer_sensor_stale_timeout),
            "pursuer_sensor_reacquire_timeout": float(args.pursuer_sensor_reacquire_timeout),
            "pursuer_sensor_lidar_track": bool(args.pursuer_sensor_lidar_track),
            "sensor_global_obs": bool(args.sensor_global_obs),
            "hsv_sim_camera": bool(args.hsv_sim_camera),
            "real_device_bridge": bool(args.real_device_bridge),
            "lidar_scan_enabled": bool(args.lidar_scan_enabled),
            "lidar_goal_reflector": bool(args.lidar_goal_reflector),
            "ackermann_enabled": bool(args.ackermann_enabled),
            "ackermann_action_enabled": bool(args.ackermann_action_enabled),
            "m1_brick_scene": bool(args.m1_brick_scene),
            "heading_position": str(args.heading_position),
            "heading_enabled": bool(args.heading_enabled),
            "heading_alpha": float(args.heading_alpha),
            "heading_kp": float(args.heading_kp),
            "heading_kd": float(args.heading_kd),
            "heading_deadband_deg": float(args.heading_deadband_deg),
            "heading_conf_min": float(args.heading_conf_min),
            "heading_age_max_s": float(args.heading_age_max_s),
            "heading_sign": float(args.heading_sign),
            "reward_mode": str(args.reward_mode),
            "v3_gamma": float(args.v3_gamma),
            "v3_goal_scale_m": float(args.v3_goal_scale_m),
            "v3_goal_potential_w": float(args.v3_goal_potential_w),
            "v3_goal_risk_attenuation": float(args.v3_goal_risk_attenuation),
            "v3_goal_component_clip": float(args.v3_goal_component_clip),
            "v3_safety_potential_w": float(args.v3_safety_potential_w),
            "v3_safety_dmin_scale_m": float(args.v3_safety_dmin_scale_m),
            "v3_safety_ttc_clip_s": float(args.v3_safety_ttc_clip_s),
            "v3_safety_dmin_mix": float(args.v3_safety_dmin_mix),
            "v3_safety_ttc_mix": float(args.v3_safety_ttc_mix),
            "v3_safety_risk_mix": float(args.v3_safety_risk_mix),
            "v3_safety_component_clip": float(args.v3_safety_component_clip),
            "v3_risk_gate_low": float(args.v3_risk_gate_low),
            "v3_risk_gate_high": float(args.v3_risk_gate_high),
            "v3_risk_ema_alpha": float(args.v3_risk_ema_alpha),
            "v3_boundary_warning_m": float(args.v3_boundary_warning_m),
            "v3_boundary_critical_m": float(args.v3_boundary_critical_m),
            "v3_boundary_potential_w": float(args.v3_boundary_potential_w),
            "v3_boundary_component_clip": float(args.v3_boundary_component_clip),
            "v3_boundary_occupancy_w": float(args.v3_boundary_occupancy_w),
            "v3_near_goal_2m_bonus": float(args.v3_near_goal_2m_bonus),
            "v3_near_goal_1m_bonus": float(args.v3_near_goal_1m_bonus),
            "v3_control_cost_w": float(args.v3_control_cost_w),
            "v3_action_delta_w": float(args.v3_action_delta_w),
            "v4_reward_variant": str(args.v4_reward_variant),
            "v4_goal_progress_w": float(args.v4_goal_progress_w),
            "v4_goal_progress_norm_m": float(args.v4_goal_progress_norm_m),
            "v4_goal_component_clip": float(args.v4_goal_component_clip),
            "v4_safety_improvement_w": float(args.v4_safety_improvement_w),
            "v4_safety_delta_scale": float(args.v4_safety_delta_scale),
            "v4_boundary_penalty_w": float(args.v4_boundary_penalty_w),
            "v4_boundary_recovery_w": float(args.v4_boundary_recovery_w),
            "v4_boundary_recovery_scale_m": float(args.v4_boundary_recovery_scale_m),
            "v4_formal_progress_w": float(args.v4_formal_progress_w),
            "v4_formal_progress_norm_m": float(args.v4_formal_progress_norm_m),
            "v4_formal_safety_dmin_w": float(args.v4_formal_safety_dmin_w),
            "v4_formal_safety_ttc_w": float(args.v4_formal_safety_ttc_w),
            "v4_formal_safety_risk_w": float(args.v4_formal_safety_risk_w),
            "v4_formal_intercept_clear_bonus": float(args.v4_formal_intercept_clear_bonus),
            "v4_formal_intercept_enter_risk": float(args.v4_formal_intercept_enter_risk),
            "v4_formal_intercept_clear_risk": float(args.v4_formal_intercept_clear_risk),
            "v4_formal_intercept_max_goal_regress_m": float(args.v4_formal_intercept_max_goal_regress_m),
            "v4_formal_intercept_cooldown_steps": int(args.v4_formal_intercept_cooldown_steps),
            "v4_formal_boundary_w": float(args.v4_formal_boundary_w),
            "v4_formal_boundary_critical_occupancy": float(args.v4_formal_boundary_critical_occupancy),
            "v4_formal_step_cost": float(args.v4_formal_step_cost),
            "v5_goal_progress_per_m": float(args.v5_goal_progress_per_m),
            "v5_risk_cost_w": float(args.v5_risk_cost_w),
            "v5_boundary_cost_w": float(args.v5_boundary_cost_w),
            "v5_step_cost": float(args.v5_step_cost),
            "v5_control_cost_w": float(args.v5_control_cost_w),
            "v5_action_delta_w": float(args.v5_action_delta_w),
            "m1_field_tiles": int(args.eval_field_tiles if args.eval_field_tiles is not None else args.m1_field_tiles),
            "m1_start_margin_tiles": float(args.eval_start_margin_tiles if args.eval_start_margin_tiles is not None else args.m1_start_margin_tiles),
            "m1_scene_distribution": "formation_v6_eval" if str(args.m1_scene_distribution).startswith("formation_v6_") else str(args.m1_scene_distribution),
        }
        if args.sensor_mode is not None:
            sensor_eval_args["sensor_mode"] = str(args.sensor_mode)
        if args.device_calibration is not None:
            sensor_eval_args["device_calibration"] = str(args.device_calibration)
        if args.randomization_config is not None:
            sensor_eval_args["randomization_config"] = str(args.randomization_config)
        if use_mecanum:
            sensor_eval_args.update(
                {
                    "drive_model": "mecanum",
                    "obs_contract": "mecanum_v1",
                    "action_contract": "twist_v1",
                }
            )
            if args.policy_scale is None and args.res_scale is not None:
                sensor_eval_args["policy_scale"] = float(args.res_scale)
        for name in [
            "speed_randomization",
            "accel_randomization",
            "tau_randomization",
            "action_delay_steps",
            "action_rate_limit",
            "action_deadband",
            "action_noise_std",
            "actuator_bias_std",
            "yaw_rate_scale_randomization",
            "slip_angle_std_deg",
            "velocity_noise_std",
            "global_pos_noise",
            "global_heading_noise_deg",
            "global_rate_noise",
            "initial_pose_noise",
            "initial_heading_noise_deg",
            "initial_yaw_span_deg",
            "tire_static_friction",
            "tire_dynamic_friction",
            "tire_friction_randomization",
            "lateral_friction_reserve",
            "longitudinal_tau",
            "longitudinal_accel_limit",
            "brake_accel_limit",
            "rolling_resistance_coeff",
            "air_drag_coeff",
            "frontal_area",
            "yaw_rate_tau",
            "yaw_inertia_randomization",
            "sensor_latency_steps",
            "car_mass",
            "car_length",
            "car_width",
            "car_height",
            "ground_static_friction",
            "ground_dynamic_friction",
            "ground_restitution",
            "gravity",
            "air_density",
            "yaw_inertia_kgm2",
            "tire_slip_gain_deg",
            "linear_damping",
            "angular_damping",
            "solver_position_iterations",
            "solver_velocity_iterations",
            "physics_dt",
            "res_scale",
            "base_beta",
            "policy_scale",
            "pn_gain_evader",
            "guidance_base",
            "base_goal_w",
            "base_avoid_w",
            "base_gap_w",
            "base_pn_w",
            "base_near_goal_goal_w",
            "base_near_goal_avoid_w",
            "base_safe_radius",
            "base_heading_gain",
            "safety_w",
            "danger_w",
            "danger_dist_penalty_w",
            "R_GOAL",
            "R_CAUGHT",
            "R_OOB",
            "R_TIMEOUT",
            "reward_clip_abs",
            "early_caught_alpha",
            "anti_capture_warning_margin",
            "anti_capture_closing_w",
            "anti_capture_escape_w",
            "anti_capture_speed_scale",
            "anti_capture_min_confidence",
            "anti_capture_max_age_norm",
            "safe_speed_budget",
            "moderate_risk_speed_budget",
            "high_risk_speed_budget",
            "goal_approach_radius",
            "goal_approach_min_speed_scale",
            "goal_approach_turn_rate_scale",
            "align_w",
            "ctrl_cost",
            "progress_w",
            "goal_time_w",
            "timeout_dist_w",
            "near_goal_w",
            "near_goal_radius",
            "near_goal_time_w",
            "near_goal_heading_w",
            "radar_range",
            "radar_fov_deg",
            "radar_range_noise",
            "radar_bearing_noise_deg",
            "radar_rate_noise",
            "radar_dropout",
            "camera_range",
            "camera_fov_deg",
            "camera_vfov_deg",
            "camera_bearing_noise_deg",
            "camera_rate_noise",
            "camera_box_noise",
            "camera_dropout",
            "hsv_marker_size",
            "hsv_min_marker_fraction",
            "m1_tile_size",
            "m1_field_tiles",
            "m1_start_margin_tiles",
            "m1_pos_noise",
            "m1_pursuer_distance",
            "m1_pursuer_distance_noise",
            "m1_intercept_angle_deg",
            "m1_intercept_angle_noise_deg",
            "m1_num_pursuers",
            "m1_single_pursuer_angle_center_deg",
            "m1_single_pursuer_angle_noise_deg",
            "mecanum_vx_max",
            "mecanum_vy_max",
            "mecanum_wz_max",
            "mecanum_vx_accel",
            "mecanum_vy_accel",
            "mecanum_wz_accel",
            "mecanum_vx_decel",
            "mecanum_vy_decel",
            "mecanum_wz_decel",
            "mecanum_vx_tau",
            "mecanum_vy_tau",
            "mecanum_wz_tau",
            "mecanum_deadband",
            "mecanum_vx_deadband",
            "mecanum_vy_deadband",
            "mecanum_wz_deadband",
            "mecanum_delay_ms",
            "mecanum_vx_delay_ms",
            "mecanum_vy_delay_ms",
            "mecanum_wz_delay_ms",
            "mecanum_vx_bias_std",
            "mecanum_vy_bias_std",
            "mecanum_wz_bias_std",
            "mecanum_vx_noise_std",
            "mecanum_vy_noise_std",
            "mecanum_wz_noise_std",
            "mecanum_additive_noise_vx",
            "mecanum_additive_noise_vy",
            "mecanum_additive_noise_wz",
            "mecanum_slip_randomization",
            "mecanum_vy_efficiency",
            "mecanum_cross_coupling",
            "mecanum_slip_m00",
            "mecanum_slip_m01",
            "mecanum_slip_m02",
            "mecanum_slip_m10",
            "mecanum_slip_m11",
            "mecanum_slip_m12",
            "mecanum_slip_m20",
            "mecanum_slip_m21",
            "mecanum_slip_m22",
            "pursuer_speed_ratio",
            "obs_camera_dropout",
            "obs_lidar_dropout",
            "obs_range_noise_std",
            "obs_bearing_noise_deg",
            "obs_radial_rate_noise_std",
            "obs_max_measurement_age",
            "obs_camera_hz",
            "obs_lidar_hz",
            "obs_imu_hz",
            "obs_odom_hz",
            "obs_camera_jitter_std",
            "obs_lidar_jitter_std",
            "obs_imu_jitter_std",
            "obs_odom_jitter_std",
            "obs_self_v_noise_std",
            "obs_self_wz_noise_std",
            "obs_self_bias_walk_std",
            "hsv_image_width",
            "hsv_image_height",
            "hsv_pixel_noise_std",
            "hsv_blur_kernel",
            "hsv_occlusion_prob",
            "hsv_false_blob_prob",
            "hsv_brightness_randomization",
            "hsv_saturation_randomization",
            "lidar_num_beams",
            "lidar_angle_min_deg",
            "lidar_angle_max_deg",
            "lidar_range_min",
            "lidar_range_max",
            "lidar_range_resolution",
            "lidar_object_radius",
            "ackermann_wheelbase",
            "ackermann_max_steer_deg",
            "ackermann_servo_resolution_deg",
            "ackermann_min_speed",
            "ackermann_max_speed",
        ]:
            value = getattr(args, name)
            if value is not None:
                if name == "guidance_base":
                    sensor_eval_args[name] = str(value)
                else:
                    sensor_eval_args[name] = int(value) if name in ("action_delay_steps", "sensor_latency_steps", "solver_position_iterations", "solver_velocity_iterations", "hsv_image_width", "hsv_image_height", "hsv_blur_kernel", "lidar_num_beams", "m1_field_tiles", "m1_num_pursuers") else float(value)
        callbacks.append(
            ExternalEvalCallback(
                run_dir=run_dir,
                mode=args.mode,
                eval_freq=int(args.eval_freq),
                eval_episodes=int(args.eval_episodes),
                eval_seed_base=int(args.eval_seed_base),
                difficulty=float(args.difficulty),
                milestone_eval_freq=int(args.milestone_eval_freq),
                milestone_eval_episodes=int(args.milestone_eval_episodes),
                eval_goal_r=float(args.goal_r if args.eval_goal_r is None else args.eval_goal_r),
                eval_capture_r=float(args.capture_r if args.eval_capture_r is None else args.eval_capture_r),
                max_episode_steps=int(args.eval_max_episode_steps if args.eval_max_episode_steps is not None else args.max_episode_steps),
                device=args.device,
                target_goal_rate=float(args.target_goal_rate),
                stop_on_target=bool(args.stop_on_target),
                min_eval_step=int(args.min_eval_step),
                no_improve_evals=int(args.no_improve_evals),
                no_improve_min_step=int(args.no_improve_min_step),
                stop_if_goal_below=float(args.stop_if_goal_below),
                eval_current_course=bool(args.eval_current_course),
                async_eval=bool(args.eval_async),
                eval_active_gpu=args.eval_active_gpu,
                eval_cuda_visible_devices=args.eval_cuda_visible_devices,
                sensor_eval_args=sensor_eval_args,
                adaptive_curriculum=(curriculum_cb if isinstance(curriculum_cb, AdaptiveCurriculumCallback) else None),
            )
        )
    callback = CallbackList(callbacks)

    model.learn(total_timesteps=int(args.steps), callback=callback)

    model.save(str(run_dir / "last_model.zip"))
    print("[Done] saved:", run_dir)

    env.close()


if __name__ == "__main__":
    main()
