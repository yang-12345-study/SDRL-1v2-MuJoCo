from __future__ import annotations

from collections import deque
import math

import gymnasium as gym
import numpy as np


class GlobalStateSupplement(gym.Wrapper):
    """Append normalized global/communication state to the existing 29D sensor observation.

    The supplement is expressed in the evader body frame.  It never replaces or
    edits the original observation.  Modes differ only in delay, noise, and dropout.
    """

    FEATURE_DIM = 18

    def __init__(
        self,
        env,
        mode: str = "clean",
        delay_s: float = 0.0,
        position_noise_m: float = 0.0,
        velocity_noise_mps: float = 0.0,
        dropout_probability: float = 0.0,
        seed: int = 0,
    ):
        super().__init__(env)
        if mode not in {"clean", "noisy_delay", "dropout"}:
            raise ValueError(f"unsupported global supplement mode: {mode}")
        if not isinstance(env.observation_space, gym.spaces.Box):
            raise TypeError("global supplement requires a Box observation space")
        self.mode = mode
        self.delay_s = max(0.0, float(delay_s))
        self.position_noise_m = max(0.0, float(position_noise_m))
        self.velocity_noise_mps = max(0.0, float(velocity_noise_mps))
        self.dropout_probability = float(np.clip(dropout_probability, 0.0, 1.0))
        self._seed = int(seed)
        self._rng = np.random.default_rng(self._seed)
        base = self.env.unwrapped
        self.dt = float(getattr(getattr(base, "params", None), "dt", 0.05))
        self.delay_steps = max(0, int(round(self.delay_s / max(self.dt, 1e-6))))
        self._queue = deque(maxlen=self.delay_steps + 1)
        self._last_delivered = None
        self._last_age_s = 0.0
        low = np.concatenate(
            [env.observation_space.low, np.full(self.FEATURE_DIM, -np.inf, dtype=np.float32)]
        )
        high = np.concatenate(
            [env.observation_space.high, np.full(self.FEATURE_DIM, np.inf, dtype=np.float32)]
        )
        self.observation_space = gym.spaces.Box(low=low, high=high, dtype=np.float32)

    @staticmethod
    def _body_components(vec_world: np.ndarray, psi: float) -> np.ndarray:
        forward = np.array([math.cos(psi), -math.sin(psi)], dtype=np.float32)
        lateral = np.array([math.sin(psi), math.cos(psi)], dtype=np.float32)
        return np.array([np.dot(vec_world, forward), np.dot(vec_world, lateral)], dtype=np.float32)

    @staticmethod
    def _linear_velocity(car) -> np.ndarray:
        try:
            return np.asarray(car.get_linear_velocity(), dtype=np.float32)[:2].copy()
        except Exception:
            return np.zeros(2, dtype=np.float32)

    @staticmethod
    def _angular_velocity_z(car) -> float:
        try:
            return float(np.asarray(car.get_angular_velocity(), dtype=np.float32)[2])
        except Exception:
            return 0.0

    def _raw_sample(self) -> dict:
        base = self.env.unwrapped
        e_pos, psi_e, p_pos, _ = base._get_states()
        goal = np.asarray(base.params.goal_pos, dtype=np.float32)
        e_vel = self._linear_velocity(base.evader)
        p_vel = self._linear_velocity(base.p1)
        return {
            "e_pos": np.asarray(e_pos, dtype=np.float32),
            "psi_e": float(psi_e),
            "goal": goal,
            "p_pos": np.asarray(p_pos[0], dtype=np.float32),
            "e_vel": e_vel,
            "p_vel": p_vel,
            "e_wz": self._angular_velocity_z(base.evader),
        }

    def _deliver(self, sample: dict) -> tuple[dict, float, float]:
        self._queue.append(sample)
        delayed = self._queue[0]
        dropped = self.mode == "dropout" and self._rng.random() < self.dropout_probability
        if dropped and self._last_delivered is not None:
            self._last_age_s += self.dt
            return self._last_delivered, 0.0, self._last_age_s
        delivered = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in delayed.items()}
        if self.position_noise_m > 0.0:
            delivered["e_pos"] += self._rng.normal(0.0, self.position_noise_m, 2).astype(np.float32)
            delivered["goal"] += self._rng.normal(0.0, self.position_noise_m, 2).astype(np.float32)
            delivered["p_pos"] += self._rng.normal(0.0, self.position_noise_m, 2).astype(np.float32)
        if self.velocity_noise_mps > 0.0:
            delivered["e_vel"] += self._rng.normal(0.0, self.velocity_noise_mps, 2).astype(np.float32)
            delivered["p_vel"] += self._rng.normal(0.0, self.velocity_noise_mps, 2).astype(np.float32)
        self._last_delivered = delivered
        self._last_age_s = self.delay_steps * self.dt
        return delivered, 1.0, self._last_age_s

    def _features(self, delivered: dict, valid: float, age_s: float) -> np.ndarray:
        base = self.env.unwrapped
        scale_pos = max(float(getattr(base.params, "bound_r", 8.0)), 1.0)
        scale_vel = max(float(getattr(base.params, "v_e", 1.0)), 0.25)
        scale_wz = max(float(getattr(base.params, "wz_max", 0.35)), 0.1)
        psi = float(delivered["psi_e"])
        goal_rel = self._body_components(delivered["goal"] - delivered["e_pos"], psi)
        pursuer_rel = self._body_components(delivered["p_pos"] - delivered["e_pos"], psi)
        self_vel = self._body_components(delivered["e_vel"], psi)
        rel_vel = self._body_components(delivered["p_vel"] - delivered["e_vel"], psi)
        goal_dist = float(np.linalg.norm(goal_rel))
        p_dist = max(float(np.linalg.norm(pursuer_rel)), 1e-6)
        goal_bearing = math.atan2(float(goal_rel[1]), float(goal_rel[0]))
        p_bearing = math.atan2(float(pursuer_rel[1]), float(pursuer_rel[0]))
        closing = -float(np.dot(pursuer_rel, rel_vel)) / p_dist
        return np.asarray(
            [
                goal_rel[0] / scale_pos,
                goal_rel[1] / scale_pos,
                goal_dist / scale_pos,
                math.sin(goal_bearing),
                math.cos(goal_bearing),
                self_vel[0] / scale_vel,
                self_vel[1] / scale_vel,
                delivered["e_wz"] / scale_wz,
                pursuer_rel[0] / scale_pos,
                pursuer_rel[1] / scale_pos,
                rel_vel[0] / scale_vel,
                rel_vel[1] / scale_vel,
                p_dist / scale_pos,
                math.sin(p_bearing),
                math.cos(p_bearing),
                closing / scale_vel,
                valid,
                min(age_s, 2.0) / 2.0,
            ],
            dtype=np.float32,
        )

    def _augment(self, obs, info):
        delivered, valid, age_s = self._deliver(self._raw_sample())
        features = self._features(delivered, valid, age_s)
        info = dict(info)
        info.update(
            global_supplement_mode=self.mode,
            global_supplement_valid=float(valid),
            global_supplement_age_s=float(age_s),
        )
        return np.concatenate([np.asarray(obs, dtype=np.float32), features]), info

    def reset(self, **kwargs):
        seed = kwargs.get("seed")
        if seed is not None:
            self._rng = np.random.default_rng(int(seed) ^ 0x61A0BA1)
        obs, info = self.env.reset(**kwargs)
        self._queue.clear()
        self._last_delivered = None
        self._last_age_s = 0.0
        initial = self._raw_sample()
        for _ in range(self.delay_steps):
            self._queue.append({k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in initial.items()})
        return self._augment(obs, info)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        obs, info = self._augment(obs, info)
        return obs, reward, terminated, truncated, info
