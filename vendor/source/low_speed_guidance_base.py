# -*- coding: utf-8 -*-
from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def wrap_pi(x: float) -> float:
    return float((float(x) + math.pi) % (2.0 * math.pi) - math.pi)


def norm2(v: Sequence[float] | np.ndarray, eps: float = 1e-6) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float32)
    n = float(np.linalg.norm(arr))
    if n < eps:
        return np.zeros(2, dtype=np.float32)
    return (arr / n).astype(np.float32)


def los_psi(vec: Sequence[float] | np.ndarray) -> float:
    arr = np.asarray(vec, dtype=np.float32)
    return math.atan2(-float(arr[1]), max(1e-9, float(arr[0])))


def signed_heading_error(desired_vec: Sequence[float] | np.ndarray, psi_e: float) -> float:
    desired = norm2(desired_vec)
    if float(np.linalg.norm(desired)) < 1e-6:
        return 0.0
    return wrap_pi(los_psi(desired) - float(psi_e))


def lowspeed_vector_field_accel(
    *,
    e_pos,
    psi_e: float,
    p_pos,
    goal_pos,
    v_e: float,
    a_max: float,
    d_goal: float,
    d1: float,
    d2: float,
    cr1: float = 0.0,
    cr2: float = 0.0,
    goal_w: float = 1.15,
    avoid_w: float = 1.30,
    gap_w: float = 0.65,
    near_goal_goal_w: float = 1.70,
    near_goal_avoid_w: float = 0.75,
    safe_radius: float = 2.8,
    heading_gain: float = 1.25,
) -> float:
    """Low-speed Ackermann-friendly vector-field guidance.

    The output is a lateral acceleration command.  It intentionally builds a
    desired heading from geometry first, then tracks the heading error.  That
    shape is more compatible with low-speed steering limits than making PN the
    dominant base command.
    """

    e_pos = np.asarray(e_pos, dtype=np.float32)
    p_pos = np.asarray(p_pos, dtype=np.float32).reshape(2, 2)
    goal_pos = np.asarray(goal_pos, dtype=np.float32)

    u_goal = norm2(goal_pos - e_pos)

    avoid = np.zeros(2, dtype=np.float32)
    dists = [max(float(d1), 1e-6), max(float(d2), 1e-6)]
    closings = [float(cr1), float(cr2)]
    safe_radius = max(float(safe_radius), 1e-6)

    for k in range(2):
        u_away = norm2(e_pos - p_pos[k])
        dist_w = math.exp(-dists[k] / safe_radius)
        closing_w = 1.0 + min(2.0, max(0.0, -closings[k]) / 0.4)
        avoid += float(dist_w * closing_w) * u_away

    u_avoid = norm2(avoid)
    u_gap = norm2((e_pos - p_pos[0]) + (e_pos - p_pos[1]))

    if float(d_goal) < 3.0:
        gw = float(near_goal_goal_w)
        aw = float(near_goal_avoid_w)
    else:
        gw = float(goal_w)
        aw = float(avoid_w)

    desired = gw * u_goal + aw * u_avoid + float(gap_w) * u_gap

    if min(float(d1), float(d2)) > 4.5:
        desired = 1.4 * u_goal + 0.2 * u_avoid

    desired = norm2(desired)
    err = signed_heading_error(desired, float(psi_e))
    az = -float(heading_gain) * err * max(0.15, float(v_e))
    return float(np.clip(az, -float(a_max), float(a_max)))
