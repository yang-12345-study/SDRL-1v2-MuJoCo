# -*- coding: utf-8 -*-
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, Optional, Tuple

import numpy as np


def _clip(x: float, lo: float, hi: float) -> float:
    return float(np.clip(float(x), float(lo), float(hi)))


@dataclass
class MecanumChannelParams:
    max_value: float
    max_accel: float
    max_decel: float
    tau: float
    deadband: float = 0.0
    delay_ms: float = 0.0
    bias_std: float = 0.0
    noise_std: float = 0.0


@dataclass
class MecanumDriveParams:
    vx: MecanumChannelParams = field(default_factory=lambda: MecanumChannelParams(0.12, 0.30, 0.45, 0.12, 0.01, 50.0, 0.003, 0.002))
    vy: MecanumChannelParams = field(default_factory=lambda: MecanumChannelParams(0.08, 0.22, 0.35, 0.16, 0.01, 60.0, 0.003, 0.002))
    wz: MecanumChannelParams = field(default_factory=lambda: MecanumChannelParams(0.35, 0.90, 1.10, 0.10, 0.01, 40.0, 0.004, 0.003))
    slip_matrix: Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]] = (
        (1.00, 0.015, 0.004),
        (0.020, 0.78, 0.006),
        (0.010, 0.012, 0.96),
    )
    slip_randomization: float = 0.04
    additive_noise_std: Tuple[float, float, float] = (0.002, 0.002, 0.003)


class MecanumDriveModel:
    """Three-channel actuator and slip model for a mecanum chassis.

    The policy action is normalized as [u_x, u_y, u_w] in [-1, 1]^3. The
    returned twist is body-frame [vx, vy, wz] after delay, deadband, rate limit,
    first-order actuator response, bias, noise, saturation, and mecanum
    slip/coupling.
    """

    CHANNELS = ("vx", "vy", "wz")

    def __init__(
        self,
        params: Optional[MecanumDriveParams] = None,
        dt: float = 0.05,
        rng: Optional[np.random.Generator] = None,
    ):
        self.params = params if params is not None else MecanumDriveParams()
        self.dt = float(dt)
        self.rng = rng if rng is not None else np.random.default_rng()
        self.state = np.zeros(3, dtype=np.float32)
        self.prev_cmd = np.zeros(3, dtype=np.float32)
        self._bias = np.zeros(3, dtype=np.float32)
        self._delay_buffers = []
        self._episode_slip = np.eye(3, dtype=np.float32)
        self.reset()

    def reset(self, rng: Optional[np.random.Generator] = None) -> None:
        if rng is not None:
            self.rng = rng
        self.state[:] = 0.0
        self.prev_cmd[:] = 0.0
        self._bias[:] = 0.0
        self._delay_buffers = []
        for i, name in enumerate(self.CHANNELS):
            ch = getattr(self.params, name)
            self._bias[i] = float(self.rng.normal(0.0, float(ch.bias_std))) if ch.bias_std > 0.0 else 0.0
            delay_steps = max(0, int(round(float(ch.delay_ms) / 1000.0 / max(1e-6, self.dt))))
            self._delay_buffers.append([0.0 for _ in range(delay_steps)])

        base = np.asarray(self.params.slip_matrix, dtype=np.float32)
        frac = max(0.0, float(self.params.slip_randomization))
        if frac > 0.0:
            jitter = self.rng.normal(0.0, frac, size=(3, 3)).astype(np.float32)
            self._episode_slip = base + jitter * np.maximum(np.abs(base), 0.05)
        else:
            self._episode_slip = base.copy()

    @staticmethod
    def body_to_world(twist_body: Iterable[float], psi: float) -> np.ndarray:
        vx, vy, wz = np.asarray(twist_body, dtype=np.float32).reshape(3)
        c = math.cos(float(psi))
        s = math.sin(float(psi))
        return np.array([c * vx + s * vy, -s * vx + c * vy, wz], dtype=np.float32)

    @staticmethod
    def world_to_body(v_world: Iterable[float], psi: float) -> np.ndarray:
        vx, vy = np.asarray(v_world, dtype=np.float32).reshape(2)
        c = math.cos(float(psi))
        s = math.sin(float(psi))
        return np.array([c * vx - s * vy, s * vx + c * vy], dtype=np.float32)

    def normalized_action_to_command(self, action: Iterable[float]) -> np.ndarray:
        a = np.asarray(action, dtype=np.float32).reshape(-1)
        if a.size < 3:
            a = np.pad(a, (0, 3 - a.size), constant_values=0.0)
        a = np.clip(a[:3], -1.0, 1.0)
        return np.array([
            a[0] * float(self.params.vx.max_value),
            a[1] * float(self.params.vy.max_value),
            a[2] * float(self.params.wz.max_value),
        ], dtype=np.float32)

    def _advance_channel(self, idx: int, raw_cmd: float) -> float:
        name = self.CHANNELS[idx]
        ch: MecanumChannelParams = getattr(self.params, name)
        max_abs = max(1e-6, float(ch.max_value))
        cmd = float(raw_cmd)
        if abs(cmd) < float(ch.deadband) * max_abs:
            cmd = 0.0
        cmd += float(self._bias[idx])

        buf = self._delay_buffers[idx]
        if buf:
            buf.append(float(cmd))
            cmd = float(buf.pop(0))

        max_delta = (float(ch.max_accel) if cmd >= float(self.prev_cmd[idx]) else float(ch.max_decel)) * self.dt
        cmd = _clip(cmd, float(self.prev_cmd[idx]) - max_delta, float(self.prev_cmd[idx]) + max_delta)
        cmd = _clip(cmd, -max_abs, max_abs)
        self.prev_cmd[idx] = cmd

        current = float(self.state[idx])
        current += (cmd - current) * min(1.0, self.dt / max(1e-4, float(ch.tau)))
        if float(ch.noise_std) > 0.0:
            current += float(self.rng.normal(0.0, float(ch.noise_std)))
        self.state[idx] = _clip(current, -max_abs, max_abs)
        return float(self.state[idx])

    def step(self, action: Iterable[float]) -> Dict[str, np.ndarray]:
        raw_cmd = self.normalized_action_to_command(action)
        actuator_twist = np.array([
            self._advance_channel(0, float(raw_cmd[0])),
            self._advance_channel(1, float(raw_cmd[1])),
            self._advance_channel(2, float(raw_cmd[2])),
        ], dtype=np.float32)

        real_twist = self._episode_slip @ actuator_twist
        noise_std = np.asarray(self.params.additive_noise_std, dtype=np.float32)
        if np.any(noise_std > 0.0):
            real_twist = real_twist + self.rng.normal(0.0, noise_std).astype(np.float32)
        limits = np.array([self.params.vx.max_value, self.params.vy.max_value, self.params.wz.max_value], dtype=np.float32)
        real_twist = np.clip(real_twist, -limits, limits).astype(np.float32)

        return {
            "raw_cmd": raw_cmd.astype(np.float32),
            "limited_cmd": self.prev_cmd.copy(),
            "actuator_twist": actuator_twist,
            "real_twist": real_twist,
            "slip_matrix": self._episode_slip.copy(),
        }
