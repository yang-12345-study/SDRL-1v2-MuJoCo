from __future__ import annotations
import math
import numpy as np


def wrap_pi(x: float) -> float:
    return (float(x) + math.pi) % (2.0 * math.pi) - math.pi


def body_to_world(v_body, yaw: float) -> np.ndarray:
    """Clockwise-positive yaw convention used by the existing project."""
    vx, vy = float(v_body[0]), float(v_body[1])
    c, s = math.cos(float(yaw)), math.sin(float(yaw))
    return np.array([c * vx + s * vy, -s * vx + c * vy], dtype=np.float64)


def world_to_body(v_world, yaw: float) -> np.ndarray:
    wx, wy = float(v_world[0]), float(v_world[1])
    c, s = math.cos(float(yaw)), math.sin(float(yaw))
    return np.array([c * wx - s * wy, s * wx + c * wy], dtype=np.float64)


def polar_to_world(range_m: float, bearing_rad: float, ego_xy, ego_yaw: float) -> np.ndarray:
    angle_world = float(bearing_rad) - float(ego_yaw)
    rel = np.array([math.cos(angle_world), math.sin(angle_world)], dtype=np.float64) * float(range_m)
    return np.asarray(ego_xy, dtype=np.float64).reshape(2) + rel


def global_to_polar(obj_xy, ego_xy, ego_yaw: float) -> tuple[float, float]:
    rel = np.asarray(obj_xy, dtype=np.float64).reshape(2) - np.asarray(ego_xy, dtype=np.float64).reshape(2)
    rng = max(1e-9, float(np.linalg.norm(rel)))
    bearing = wrap_pi(math.atan2(float(rel[1]), float(rel[0])) + float(ego_yaw))
    return rng, bearing


def psd_clip(P: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    P = 0.5 * (np.asarray(P, dtype=np.float64) + np.asarray(P, dtype=np.float64).T)
    vals, vecs = np.linalg.eigh(P)
    vals = np.maximum(vals, eps)
    return (vecs * vals) @ vecs.T


def safe_inv(M: np.ndarray) -> np.ndarray:
    try:
        return np.linalg.inv(M)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(M)
