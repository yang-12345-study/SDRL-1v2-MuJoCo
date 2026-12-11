# -*- coding: utf-8 -*-
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Optional

import numpy as np


def _wrap_pi(x: float) -> float:
    return (float(x) + math.pi) % (2.0 * math.pi) - math.pi


@dataclass
class TargetMeasurement:
    name: str
    rel_pos_world: np.ndarray
    rel_vel_world: np.ndarray
    confidence: float = 1.0
    visible: bool = True
    camera_valid: bool = True
    lidar_valid: bool = True


@dataclass
class MecanumObservationParams:
    range_scale: float = 4.80
    radial_rate_scale: float = 0.30
    bearing_rate_scale: float = 2.0
    speed_scale: float = 0.35
    yaw_rate_scale: float = 0.35
    max_measurement_age: float = 1.0
    camera_dropout: float = 0.0
    lidar_dropout: float = 0.0
    range_noise_std: float = 0.015
    bearing_noise_std: float = math.radians(1.0)
    radial_rate_noise_std: float = 0.01
    camera_hz: float = 15.0
    lidar_hz: float = 10.0
    imu_hz: float = 50.0
    odom_hz: float = 30.0
    camera_jitter_std: float = 0.005
    lidar_jitter_std: float = 0.004
    imu_jitter_std: float = 0.002
    odom_jitter_std: float = 0.003
    self_v_noise_std: float = 0.006
    self_wz_noise_std: float = 0.008
    self_bias_walk_std: float = 0.0005


@dataclass
class AsyncSensorState:
    timestamp: float = 0.0
    age: float = 999.0
    valid: bool = False
    sequence_id: int = 0
    next_update_time: float = 0.0
    updated: bool = False


class AsyncSensorManager:
    """Small deterministic sensor clock model for camera/LiDAR/IMU/odom streams."""

    def __init__(
        self,
        params: MecanumObservationParams,
        rng: Optional[np.random.Generator] = None,
    ):
        self.params = params
        self.rng = rng if rng is not None else np.random.default_rng()
        self.time_s = 0.0
        self.streams = {
            "camera": AsyncSensorState(),
            "lidar": AsyncSensorState(),
            "imu": AsyncSensorState(),
            "odom": AsyncSensorState(),
        }
        self.reset(self.rng)

    def reset(self, rng: Optional[np.random.Generator] = None) -> None:
        if rng is not None:
            self.rng = rng
        self.time_s = 0.0
        for name, state in self.streams.items():
            state.timestamp = 0.0
            state.age = 999.0
            state.valid = False
            state.sequence_id = 0
            state.next_update_time = 0.0
            state.updated = False

    def _period(self, name: str) -> float:
        hz = float(getattr(self.params, f"{name}_hz"))
        return 1.0 / hz if hz > 0.0 else float("inf")

    def _jitter(self, name: str) -> float:
        std = float(getattr(self.params, f"{name}_jitter_std", 0.0))
        return float(self.rng.normal(0.0, std)) if std > 0.0 else 0.0

    def advance(self, dt: float) -> dict[str, AsyncSensorState]:
        self.time_s += max(0.0, float(dt))
        for name, state in self.streams.items():
            state.updated = False
            period = self._period(name)
            if self.time_s + 1e-9 >= state.next_update_time:
                state.timestamp = self.time_s
                state.age = 0.0
                state.valid = True
                state.sequence_id += 1
                state.updated = True
                state.next_update_time = self.time_s + max(1e-6, period + self._jitter(name))
            else:
                state.age = self.time_s - state.timestamp
        return self.streams


class MecanumObservationBuilder:
    """Builds the 29D mecanum_obs_v1 contract from sensor-like measurements.

    Observation layout:
      3 targets * 7 = 21:
        range_norm, radial_rate_norm, sin(bearing), cos(bearing),
        bearing_rate_norm, confidence, measurement_age_norm
      self state 6:
        measured_vx, measured_vy, measured_wz, prev_cmd_vx, prev_cmd_vy, prev_cmd_wz
      health 2:
        camera_health, lidar_health
    """

    OBS_DIM = 29

    def __init__(
        self,
        params: Optional[MecanumObservationParams] = None,
        rng: Optional[np.random.Generator] = None,
    ):
        self.params = params if params is not None else MecanumObservationParams()
        self.rng = rng if rng is not None else np.random.default_rng()
        self._clock = AsyncSensorManager(self.params, self.rng)
        self._last_bearing = np.zeros(3, dtype=np.float32)
        self._last_range = np.zeros(3, dtype=np.float32)
        self._last_radial_rate = np.zeros(3, dtype=np.float32)
        self._last_bearing_rate = np.zeros(3, dtype=np.float32)
        self._last_confidence = np.zeros(3, dtype=np.float32)
        self._last_measurement_time = np.zeros(3, dtype=np.float32)
        self._age = np.full(3, 999.0, dtype=np.float32)
        self._have_prev = np.zeros(3, dtype=bool)
        self._self_bias = np.zeros(3, dtype=np.float32)
        self._last_self_measured = np.zeros(3, dtype=np.float32)

    def reset(self, rng: Optional[np.random.Generator] = None) -> None:
        if rng is not None:
            self.rng = rng
        self._clock.reset(self.rng)
        self._last_bearing[:] = 0.0
        self._last_range[:] = 0.0
        self._last_radial_rate[:] = 0.0
        self._last_bearing_rate[:] = 0.0
        self._last_confidence[:] = 0.0
        self._last_measurement_time[:] = 0.0
        self._age[:] = 999.0
        self._have_prev[:] = False
        self._self_bias[:] = 0.0
        self._last_self_measured[:] = 0.0

    def build(
        self,
        targets: Iterable[TargetMeasurement],
        ego_psi: float,
        measured_twist_body: Iterable[float],
        prev_cmd_body: Iterable[float],
        dt: float,
        camera_health: float = 1.0,
        lidar_health: float = 1.0,
    ) -> np.ndarray:
        p = self.params
        dt = max(1e-6, float(dt))
        streams = self._clock.advance(dt)
        targets_list: List[TargetMeasurement] = list(targets)
        if len(targets_list) != 3:
            raise ValueError(f"mecanum_obs_v1 requires exactly 3 targets, got {len(targets_list)}")

        obs_parts = []
        c = math.cos(float(ego_psi))
        s = math.sin(float(ego_psi))
        for i, tm in enumerate(targets_list):
            camera_fresh = bool(streams["camera"].updated and streams["camera"].valid)
            lidar_fresh = bool(streams["lidar"].updated and streams["lidar"].valid)
            camera_update = bool(tm.camera_valid and camera_fresh)
            lidar_update = bool(tm.lidar_valid and lidar_fresh)
            if camera_update and float(p.camera_dropout) > 0.0 and self.rng.random() < float(p.camera_dropout):
                camera_update = False
            if lidar_update and float(p.lidar_dropout) > 0.0 and self.rng.random() < float(p.lidar_dropout):
                lidar_update = False
            has_new_measurement = bool(tm.visible and (camera_update or lidar_update))
            confidence = float(np.clip(tm.confidence, 0.0, 1.0))

            if has_new_measurement and confidence > 1e-4:
                rel_w = np.asarray(tm.rel_pos_world, dtype=np.float32).reshape(2)
                vel_w = np.asarray(tm.rel_vel_world, dtype=np.float32).reshape(2)
                rel_body = np.array([c * rel_w[0] - s * rel_w[1], s * rel_w[0] + c * rel_w[1]], dtype=np.float32)
                vel_body = np.array([c * vel_w[0] - s * vel_w[1], s * vel_w[0] + c * vel_w[1]], dtype=np.float32)

                rng_true = max(1e-6, float(np.linalg.norm(rel_body)))
                bearing = math.atan2(float(rel_body[1]), float(rel_body[0]))
                if float(p.range_noise_std) > 0.0:
                    rng_true = max(0.0, rng_true + float(self.rng.normal(0.0, float(p.range_noise_std))))
                if float(p.bearing_noise_std) > 0.0:
                    bearing = _wrap_pi(bearing + float(self.rng.normal(0.0, float(p.bearing_noise_std))))

                unit = np.array([math.cos(bearing), math.sin(bearing)], dtype=np.float32)
                _ = vel_body, unit  # Keep the synthetic measurement path explicit; rates come from tracker history.
                meas_time = float(self._clock.time_s)
                if self._have_prev[i]:
                    meas_dt = max(1e-6, meas_time - float(self._last_measurement_time[i]))
                    radial_rate = (float(rng_true) - float(self._last_range[i])) / meas_dt
                    bearing_rate = _wrap_pi(bearing - float(self._last_bearing[i])) / meas_dt
                else:
                    radial_rate = 0.0
                    bearing_rate = 0.0
                if float(p.radial_rate_noise_std) > 0.0:
                    radial_rate += float(self.rng.normal(0.0, float(p.radial_rate_noise_std)))
                self._last_bearing[i] = float(bearing)
                self._last_range[i] = float(rng_true)
                self._last_radial_rate[i] = float(radial_rate)
                self._last_bearing_rate[i] = float(bearing_rate)
                self._last_confidence[i] = float(confidence)
                self._last_measurement_time[i] = meas_time
                fresh_ages = []
                if camera_update:
                    fresh_ages.append(float(streams["camera"].age))
                if lidar_update:
                    fresh_ages.append(float(streams["lidar"].age))
                self._age[i] = min(fresh_ages) if fresh_ages else min(float(streams["camera"].age), float(streams["lidar"].age))
                self._have_prev[i] = True
            else:
                if self._have_prev[i]:
                    self._age[i] = float(self._clock.time_s) - float(self._last_measurement_time[i])
                else:
                    self._age[i] += dt
                rng_true = float(self._last_range[i]) if self._have_prev[i] else float(p.range_scale)
                bearing = float(self._last_bearing[i]) if self._have_prev[i] else 0.0
                radial_rate = float(self._last_radial_rate[i]) if self._have_prev[i] else 0.0
                bearing_rate = float(self._last_bearing_rate[i]) if self._have_prev[i] else 0.0
                stale_scale = max(0.0, 1.0 - float(self._age[i]) / max(1e-6, float(p.max_measurement_age)))
                confidence = float(self._last_confidence[i]) * stale_scale if self._have_prev[i] else 0.0

            obs_parts.extend([
                float(np.clip(rng_true / max(1e-6, float(p.range_scale)), 0.0, 2.0)),
                float(np.clip(radial_rate / max(1e-6, float(p.radial_rate_scale)), -2.0, 2.0)),
                math.sin(bearing),
                math.cos(bearing),
                float(np.clip(bearing_rate / max(1e-6, float(p.bearing_rate_scale)), -2.0, 2.0)),
                float(confidence),
                float(np.clip(float(self._age[i]) / max(1e-6, float(p.max_measurement_age)), 0.0, 1.0)),
            ])

        true_measured = np.asarray(measured_twist_body, dtype=np.float32).reshape(3).copy()
        odom_fresh = bool(streams["odom"].updated and streams["odom"].valid)
        imu_fresh = bool(streams["imu"].updated and streams["imu"].valid)
        if odom_fresh or imu_fresh:
            self._self_bias += self.rng.normal(0.0, float(p.self_bias_walk_std), size=3).astype(np.float32)
        measured = self._last_self_measured.copy()
        if odom_fresh:
            measured[:2] = true_measured[:2] + self._self_bias[:2]
            measured[:2] += self.rng.normal(0.0, float(p.self_v_noise_std), size=2).astype(np.float32)
        if imu_fresh:
            measured[2] = true_measured[2] + self._self_bias[2]
            measured[2] += float(self.rng.normal(0.0, float(p.self_wz_noise_std)))
        self._last_self_measured = measured.astype(np.float32)
        prev_cmd = np.asarray(prev_cmd_body, dtype=np.float32).reshape(3)
        camera_health = float(camera_health) if streams["camera"].valid else 0.0
        lidar_health = float(lidar_health) if streams["lidar"].valid else 0.0
        obs_parts.extend([
            float(np.clip(measured[0] / max(1e-6, float(p.speed_scale)), -2.0, 2.0)),
            float(np.clip(measured[1] / max(1e-6, float(p.speed_scale)), -2.0, 2.0)),
            float(np.clip(measured[2] / max(1e-6, float(p.yaw_rate_scale)), -2.0, 2.0)),
            float(np.clip(prev_cmd[0] / max(1e-6, float(p.speed_scale)), -2.0, 2.0)),
            float(np.clip(prev_cmd[1] / max(1e-6, float(p.speed_scale)), -2.0, 2.0)),
            float(np.clip(prev_cmd[2] / max(1e-6, float(p.yaw_rate_scale)), -2.0, 2.0)),
            float(np.clip(camera_health, 0.0, 1.0)),
            float(np.clip(lidar_health, 0.0, 1.0)),
        ])

        obs = np.asarray(obs_parts, dtype=np.float32)
        if obs.shape != (self.OBS_DIM,):
            raise RuntimeError(f"mecanum_obs_v1 shape mismatch: {obs.shape}")
        return obs
