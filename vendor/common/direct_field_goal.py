from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


@dataclass(frozen=True)
class DirectFieldGoalConfig:
    """Sensor-only Goal primitive using the 29D Field-Fusion Goal block.

    The primitive is deliberately expressed in physical m/s first and only then
    normalized by the anisotropic mecanum limits.  This avoids the historical
    normalized-space rotation bug when vx_max != vy_max.
    """

    vx_max: float = 0.12
    vy_max: float = 0.08
    range_scale: float = 4.80
    far_speed_mps: float = 0.10
    near_gain_s_inv: float = 0.12
    near_min_speed_mps: float = 0.025
    near_radius_m: float = 1.00


def _safe_goal_bearing(obs29: np.ndarray, fallback: float = 0.0) -> Tuple[float, bool]:
    arr = np.asarray(obs29, dtype=np.float32).reshape(-1)
    if arr.size < 7:
        raise ValueError(f"29D observation required, got {arr.size}")
    s = float(arr[2]); c = float(arr[3])
    finite = bool(np.isfinite([s, c]).all())
    n = float(math.hypot(s, c)) if finite else 0.0
    if n <= 1e-5:
        return float(fallback), False
    return float(math.atan2(s, c)), True


def _goal_range_m(obs29: np.ndarray, range_scale: float) -> float:
    arr = np.asarray(obs29, dtype=np.float32).reshape(-1)
    return float(max(0.0, arr[0]) * max(1e-6, float(range_scale)))


def physical_direction_to_normalized(
    vx_phys: float,
    vy_phys: float,
    *,
    vx_max: float,
    vy_max: float,
) -> Tuple[np.ndarray, float]:
    """Normalize body velocity while preserving the physical XY direction.

    If either axis would saturate, both normalized axes are divided by the same
    scale.  This preserves the requested direction in m/s.
    """

    vx_max = max(1e-6, float(vx_max))
    vy_max = max(1e-6, float(vy_max))
    ax = float(vx_phys) / vx_max
    ay = float(vy_phys) / vy_max
    scale = max(1.0, abs(ax), abs(ay))
    return np.array([ax / scale, ay / scale], dtype=np.float32), float(scale)


def direct_field_goal_action(
    obs29: np.ndarray,
    cfg: DirectFieldGoalConfig,
    *,
    last_bearing: float = 0.0,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Return normalized body [vx, vy, wz] from Field-Fusion Goal bearing/range.

    Confidence is intentionally *not* multiplied into the speed magnitude.
    Confidence/age may be logged by the caller, but a temporarily predicted Goal
    must not make the vehicle silently stop during long-distance navigation.
    """

    arr = np.asarray(obs29, dtype=np.float32).reshape(-1)
    bearing, fresh = _safe_goal_bearing(arr, fallback=last_bearing)
    d_goal = _goal_range_m(arr, cfg.range_scale)

    if d_goal <= cfg.near_radius_m:
        speed = float(np.clip(
            cfg.near_gain_s_inv * d_goal,
            cfg.near_min_speed_mps,
            cfg.far_speed_mps,
        ))
    else:
        speed = float(cfg.far_speed_mps)

    vx_phys = speed * math.cos(bearing)
    vy_phys = speed * math.sin(bearing)
    xy_norm, rescale = physical_direction_to_normalized(
        vx_phys, vy_phys, vx_max=cfg.vx_max, vy_max=cfg.vy_max
    )
    out = np.array([xy_norm[0], xy_norm[1], 0.0], dtype=np.float32)
    info = {
        "direct_goal_bearing_rad": float(bearing),
        "direct_goal_bearing_fresh": float(fresh),
        "direct_goal_range_m": float(d_goal),
        "direct_goal_speed_mps": float(speed),
        "direct_goal_vx_phys": float(vx_phys),
        "direct_goal_vy_phys": float(vy_phys),
        "direct_goal_vx_norm": float(out[0]),
        "direct_goal_vy_norm": float(out[1]),
        "direct_goal_rescale": float(rescale),
    }
    return np.clip(out, -1.0, 1.0), info


def normalized_to_physical_xy(action: np.ndarray, vx_max: float, vy_max: float) -> np.ndarray:
    a = np.asarray(action, dtype=np.float32).reshape(-1)
    return np.array([float(a[0]) * float(vx_max), float(a[1]) * float(vy_max)], dtype=np.float32)


def physical_angle_deg(vxy: np.ndarray) -> float:
    v = np.asarray(vxy, dtype=np.float32).reshape(2)
    if float(np.linalg.norm(v)) < 1e-9:
        return float("nan")
    return float(math.degrees(math.atan2(float(v[1]), float(v[0]))))
