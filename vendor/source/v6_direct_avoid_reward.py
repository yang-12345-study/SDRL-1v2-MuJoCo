# -*- coding: utf-8 -*-
"""Unified V6 direct-avoid reward for 1v1/1v2 and Model1/Model2.

Task semantics stay identical across all four routes:
  1) make progress toward goal;
  2) when a pursuer is already dangerous, immediately reward increasing its
     TRUE simulator distance;
  3) stay inside boundary;
  4) terminal success/failure remains owned by the Isaac environment.

Privileged truth is used ONLY for training reward. Policy observation remains
29D Field-Fusion / mecanum_v1.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Iterable
import numpy as np


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if float(x) >= edge1 else 0.0
    t = float(np.clip((float(x) - edge0) / (edge1 - edge0), 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


@dataclass(frozen=True)
class V6DirectAvoidConfig:
    goal_progress_per_m: float = 250.0
    avoid_w: float = 1.50
    danger_inner_m: float = 1.00
    danger_outer_m: float = 1.80
    distance_delta_norm_m: float = 0.01
    boundary_cost_w: float = 120.0
    boundary_warning_m: float = 1.20
    boundary_critical_m: float = 0.40
    near_goal_2m_bonus: float = 50.0
    near_goal_1m_bonus: float = 100.0
    step_cost: float = 0.01
    control_cost_w: float = 0.005
    action_delta_w: float = 0.005


def boundary_danger_level(margin: float, cfg: V6DirectAvoidConfig) -> float:
    return float(np.clip(
        1.0 - smoothstep(cfg.boundary_critical_m, cfg.boundary_warning_m, float(margin)),
        0.0, 1.0,
    ))


def danger_gate(prev_distance: float, cfg: V6DirectAvoidConfig) -> float:
    # Gate uses PRE-action distance: was the state dangerous when action was chosen?
    return float(np.clip(
        1.0 - smoothstep(cfg.danger_inner_m, cfg.danger_outer_m, float(prev_distance)),
        0.0, 1.0,
    ))


def compute_v6_direct_avoid_reward_components(
    *,
    prev_d_goal: float,
    d_goal: float,
    prev_distances: Iterable[float],
    distances: Iterable[float],
    active_mask: Iterable[float],
    prev_boundary_margin: float,
    boundary_margin: float,
    action: np.ndarray,
    prev_action: np.ndarray,
    crossed_2m: bool = False,
    crossed_1m: bool = False,
    cfg: V6DirectAvoidConfig | None = None,
) -> Dict[str, float]:
    cfg = cfg or V6DirectAvoidConfig()

    prev_ds = np.asarray(list(prev_distances), dtype=np.float64).reshape(-1)
    ds = np.asarray(list(distances), dtype=np.float64).reshape(-1)
    mask = np.asarray(list(active_mask), dtype=np.float64).reshape(-1)
    if not (prev_ds.size == ds.size == mask.size):
        raise ValueError("prev_distances/distances/active_mask must have equal length")
    if prev_ds.size == 0:
        raise ValueError("at least one pursuer slot is required")

    # 1) Goal progress: same scale as V5, direct in metres.
    delta_goal = float(prev_d_goal) - float(d_goal)
    r_goal = cfg.goal_progress_per_m * delta_goal

    # 2) Direct avoidance. Each ACTIVE dangerous pursuer contributes a local
    # delta-distance signal. Gate-weighted mean gives full-scale credit when
    # only one pursuer is dangerous and prevents double reward in 1v2.
    gates = np.zeros_like(prev_ds)
    deltas = np.zeros_like(prev_ds)
    norms = np.zeros_like(prev_ds)
    for i in range(prev_ds.size):
        if mask[i] <= 0.0:
            continue
        gates[i] = danger_gate(float(prev_ds[i]), cfg)
        deltas[i] = float(ds[i] - prev_ds[i])
        norms[i] = float(np.clip(
            deltas[i] / max(1e-6, cfg.distance_delta_norm_m), -1.0, 1.0
        ))

    gate_sum = float(np.sum(gates))
    avoid_signal = float(np.sum(gates * norms) / gate_sum) if gate_sum > 1e-8 else 0.0
    r_avoid = cfg.avoid_w * avoid_signal

    # 3) Boundary: preserve V5 potential-difference semantics.
    prev_b = boundary_danger_level(float(prev_boundary_margin), cfg)
    curr_b = boundary_danger_level(float(boundary_margin), cfg)
    r_boundary = cfg.boundary_cost_w * (prev_b - curr_b)

    # 4) Near-goal and tiny regularizers.
    r_near_2m = cfg.near_goal_2m_bonus if crossed_2m else 0.0
    r_near_1m = cfg.near_goal_1m_bonus if crossed_1m else 0.0
    r_step = -float(cfg.step_cost)
    a = np.asarray(action, dtype=np.float32).reshape(-1)
    ap = np.asarray(prev_action, dtype=np.float32).reshape(-1)
    if ap.size != a.size:
        ap = np.zeros_like(a)
    r_control = -cfg.control_cost_w * float(np.mean(np.square(a))) if a.size else 0.0
    r_delta = -cfg.action_delta_w * float(np.mean(np.square(a - ap))) if a.size else 0.0

    out: Dict[str, float] = {
        "reward_v6_goal_progress": float(r_goal),
        "reward_v6_direct_avoid": float(r_avoid),
        "reward_v6_boundary_potential": float(r_boundary),
        "reward_v6_near_goal_2m": float(r_near_2m),
        "reward_v6_near_goal_1m": float(r_near_1m),
        "reward_v6_step": float(r_step),
        "reward_v6_control": float(r_control),
        "reward_v6_action_delta": float(r_delta),
        "reward_v6_d_goal": float(d_goal),
        "reward_v6_delta_d_goal": float(delta_goal),
        "reward_v6_avoid_signal": float(avoid_signal),
        "reward_v6_gate_sum": float(gate_sum),
        "reward_v6_boundary_state": float(curr_b),
    }
    for i in range(prev_ds.size):
        j = i + 1
        out[f"reward_v6_prev_d{j}"] = float(prev_ds[i])
        out[f"reward_v6_d{j}"] = float(ds[i])
        out[f"reward_v6_delta_d{j}"] = float(deltas[i])
        out[f"reward_v6_gate_d{j}"] = float(gates[i])
        out[f"reward_v6_norm_delta_d{j}"] = float(norms[i])
    return out


SUM_KEYS = (
    "reward_v6_goal_progress",
    "reward_v6_direct_avoid",
    "reward_v6_boundary_potential",
    "reward_v6_near_goal_2m",
    "reward_v6_near_goal_1m",
    "reward_v6_step",
    "reward_v6_control",
    "reward_v6_action_delta",
)
