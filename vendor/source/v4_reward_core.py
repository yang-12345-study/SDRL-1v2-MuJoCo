# -*- coding: utf-8 -*-
"""Pure, dependency-light reward core for M1 V3.

All values returned by :func:`compute_v3_reward_components` are *raw* reward
values. The Isaac environment applies its existing ``reward_scale`` exactly
once at the end of ``step``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict
import math
import numpy as np


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = float(np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


def ema(previous: float, current: float, alpha: float) -> float:
    a = float(np.clip(alpha, 0.0, 1.0))
    return (1.0 - a) * float(previous) + a * float(current)


@dataclass(frozen=True)
class V3RewardConfig:
    gamma: float = 0.999

    # Goal potential: bounded positive potential, so stationary behavior cannot
    # collect positive shaping from the gamma term.
    goal_scale_m: float = 8.0
    goal_potential_w: float = 400.0
    goal_risk_attenuation: float = 0.20
    goal_component_clip: float = 4.0

    # Danger-gated safety potential.
    safety_potential_w: float = 220.0
    safety_dmin_scale_m: float = 2.5
    safety_ttc_clip_s: float = 6.0
    safety_dmin_mix: float = 0.40
    safety_ttc_mix: float = 0.30
    safety_risk_mix: float = 0.30
    safety_component_clip: float = 2.0
    risk_gate_low: float = 0.30
    risk_gate_high: float = 0.60
    risk_ema_alpha: float = 0.25

    # Boundary potential: positive safe-interior potential. Near the boundary
    # the potential falls toward zero; moving inward therefore receives a
    # positive potential difference, while stationary behavior is <= 0.
    boundary_warning_m: float = 1.20
    boundary_critical_m: float = 0.50
    boundary_potential_w: float = 180.0
    boundary_component_clip: float = 6.0
    boundary_occupancy_w: float = 2.0

    near_goal_2m_bonus: float = 50.0
    near_goal_1m_bonus: float = 100.0
    control_cost_w: float = 0.01
    action_delta_w: float = 0.01


def goal_phi(d_goal: float, cfg: V3RewardConfig) -> float:
    score = float(np.clip(1.0 - float(d_goal) / max(1e-6, cfg.goal_scale_m), 0.0, 1.0))
    return cfg.goal_potential_w * score


def safety_phi(dmin: float, ttc: float, risk_ema: float, cfg: V3RewardConfig) -> float:
    d_score = float(np.clip(float(dmin) / max(1e-6, cfg.safety_dmin_scale_m), 0.0, 1.0))
    ttc_used = float(np.clip(float(ttc), 0.0, cfg.safety_ttc_clip_s))
    t_score = ttc_used / max(1e-6, cfg.safety_ttc_clip_s)
    r_score = 1.0 - float(np.clip(risk_ema, 0.0, 1.0))
    mix_sum = max(1e-6, cfg.safety_dmin_mix + cfg.safety_ttc_mix + cfg.safety_risk_mix)
    score = (
        cfg.safety_dmin_mix * d_score
        + cfg.safety_ttc_mix * t_score
        + cfg.safety_risk_mix * r_score
    ) / mix_sum
    return cfg.safety_potential_w * float(np.clip(score, 0.0, 1.0))


def boundary_safe_score(margin: float, cfg: V3RewardConfig) -> float:
    m = float(margin)
    if m >= cfg.boundary_warning_m:
        return 1.0
    if m <= cfg.boundary_critical_m:
        return 0.0
    return smoothstep(cfg.boundary_critical_m, cfg.boundary_warning_m, m)


def boundary_phi(margin: float, cfg: V3RewardConfig) -> float:
    return cfg.boundary_potential_w * boundary_safe_score(margin, cfg)


def boundary_occupancy(margin: float, cfg: V3RewardConfig) -> float:
    m = float(margin)
    if m >= cfg.boundary_critical_m:
        return 0.0
    depth = float(np.clip((cfg.boundary_critical_m - m) / max(1e-6, cfg.boundary_critical_m), 0.0, 1.5))
    return -cfg.boundary_occupancy_w * depth * depth


def compute_v3_reward_components(
    *,
    prev_d_goal: float,
    d_goal: float,
    prev_dmin: float,
    dmin: float,
    prev_ttc: float,
    ttc: float,
    prev_risk_ema: float,
    risk_ema: float,
    prev_boundary_margin: float,
    boundary_margin: float,
    action: np.ndarray,
    prev_action: np.ndarray,
    crossed_2m: bool = False,
    crossed_1m: bool = False,
    cfg: V3RewardConfig | None = None,
) -> Dict[str, float]:
    cfg = cfg or V3RewardConfig()
    gamma = float(cfg.gamma)

    risk_max = max(float(prev_risk_ema), float(risk_ema))
    goal_gate = 1.0 - cfg.goal_risk_attenuation * float(np.clip(risk_max, 0.0, 1.0))
    r_goal = goal_gate * (gamma * goal_phi(d_goal, cfg) - goal_phi(prev_d_goal, cfg))
    r_goal = float(np.clip(r_goal, -cfg.goal_component_clip, cfg.goal_component_clip))

    risk_gate = smoothstep(cfg.risk_gate_low, cfg.risk_gate_high, risk_max)
    phi_safe_prev = safety_phi(prev_dmin, min(prev_ttc, cfg.safety_ttc_clip_s), prev_risk_ema, cfg)
    phi_safe_now = safety_phi(dmin, min(ttc, cfg.safety_ttc_clip_s), risk_ema, cfg)
    r_safety = risk_gate * (gamma * phi_safe_now - phi_safe_prev)
    r_safety = float(np.clip(r_safety, -cfg.safety_component_clip, cfg.safety_component_clip))

    r_boundary = gamma * boundary_phi(boundary_margin, cfg) - boundary_phi(prev_boundary_margin, cfg)
    r_boundary = float(np.clip(r_boundary, -cfg.boundary_component_clip, cfg.boundary_component_clip))
    r_boundary_occ = float(boundary_occupancy(boundary_margin, cfg))

    r_near = (cfg.near_goal_2m_bonus if crossed_2m else 0.0) + (cfg.near_goal_1m_bonus if crossed_1m else 0.0)
    a = np.asarray(action, dtype=np.float32).reshape(-1)
    a_prev = np.asarray(prev_action, dtype=np.float32).reshape(-1)
    if a_prev.size != a.size:
        a_prev = np.zeros_like(a)
    r_control = -cfg.control_cost_w * float(np.mean(np.square(a))) if a.size else 0.0
    r_delta = -cfg.action_delta_w * float(np.mean(np.square(a - a_prev))) if a.size else 0.0

    return {
        "reward_goal_potential": float(r_goal),
        "reward_safety_potential": float(r_safety),
        "reward_boundary_potential": float(r_boundary),
        "reward_boundary_occupancy": float(r_boundary_occ),
        "reward_near_goal_crossing": float(r_near),
        "reward_control": float(r_control),
        "reward_action_delta": float(r_delta),
        "reward_risk_gate": float(risk_gate),
        "reward_goal_gate": float(goal_gate),
        "reward_ttc_used": float(np.clip(ttc, 0.0, cfg.safety_ttc_clip_s)),
    }


@dataclass(frozen=True)
class V4RewardConfig:
    """Direct state-improvement reward used by the controlled V4 A/B test."""

    goal_progress_w: float = 4.0
    goal_progress_norm_m: float = 0.006
    goal_component_clip: float = 4.0

    safety_improvement_w: float = 0.0
    safety_delta_scale: float = 0.10
    risk_gate_low: float = 0.30
    risk_gate_high: float = 0.60

    boundary_warning_m: float = 1.20
    boundary_critical_m: float = 0.50
    boundary_penalty_w: float = 0.0
    boundary_recovery_w: float = 0.0
    boundary_recovery_scale_m: float = 0.10

    near_goal_2m_bonus: float = 100.0
    near_goal_1m_bonus: float = 250.0
    control_cost_w: float = 0.01
    action_delta_w: float = 0.01


def boundary_local_penalty(margin: float, cfg: V4RewardConfig) -> float:
    """Zero in the interior and smoothly negative inside the warning band."""
    if cfg.boundary_penalty_w <= 0.0 or margin >= cfg.boundary_warning_m:
        return 0.0
    if margin <= cfg.boundary_critical_m:
        return -float(cfg.boundary_penalty_w)
    safe_fraction = smoothstep(cfg.boundary_critical_m, cfg.boundary_warning_m, margin)
    return -float(cfg.boundary_penalty_w) * (1.0 - safe_fraction)


def compute_v4_reward_components(
    *,
    prev_d_goal: float,
    d_goal: float,
    prev_risk_ema: float,
    risk_ema: float,
    prev_boundary_margin: float,
    boundary_margin: float,
    action: np.ndarray,
    prev_action: np.ndarray,
    crossed_2m: bool = False,
    crossed_1m: bool = False,
    cfg: V4RewardConfig | None = None,
) -> Dict[str, float]:
    cfg = cfg or V4RewardConfig()

    goal_delta = float(prev_d_goal) - float(d_goal)
    r_goal = cfg.goal_progress_w * goal_delta / max(1e-6, cfg.goal_progress_norm_m)
    r_goal = float(np.clip(r_goal, -cfg.goal_component_clip, cfg.goal_component_clip))

    risk_max = max(float(prev_risk_ema), float(risk_ema))
    risk_gate = smoothstep(cfg.risk_gate_low, cfg.risk_gate_high, risk_max)
    risk_improvement = float(prev_risk_ema) - float(risk_ema)
    r_safety = (
        risk_gate
        * cfg.safety_improvement_w
        * float(np.clip(risk_improvement / max(1e-6, cfg.safety_delta_scale), -1.0, 1.0))
    )

    r_boundary_penalty = boundary_local_penalty(float(boundary_margin), cfg)
    in_warning_band = min(float(prev_boundary_margin), float(boundary_margin)) < cfg.boundary_warning_m
    r_boundary_recovery = 0.0
    if in_warning_band and cfg.boundary_recovery_w > 0.0:
        margin_delta = float(boundary_margin) - float(prev_boundary_margin)
        r_boundary_recovery = cfg.boundary_recovery_w * float(
            np.clip(margin_delta / max(1e-6, cfg.boundary_recovery_scale_m), -1.0, 1.0)
        )

    r_near = (cfg.near_goal_2m_bonus if crossed_2m else 0.0) + (
        cfg.near_goal_1m_bonus if crossed_1m else 0.0
    )
    a = np.asarray(action, dtype=np.float32).reshape(-1)
    a_prev = np.asarray(prev_action, dtype=np.float32).reshape(-1)
    if a_prev.size != a.size:
        a_prev = np.zeros_like(a)
    r_control = -cfg.control_cost_w * float(np.mean(np.square(a))) if a.size else 0.0
    r_delta = -cfg.action_delta_w * float(np.mean(np.square(a - a_prev))) if a.size else 0.0

    # Keep the existing component names so V3/V4 diagnostics remain directly comparable.
    return {
        "reward_goal_potential": float(r_goal),
        "reward_safety_potential": float(r_safety),
        "reward_boundary_potential": float(r_boundary_recovery),
        "reward_boundary_occupancy": float(r_boundary_penalty),
        "reward_near_goal_crossing": float(r_near),
        "reward_control": float(r_control),
        "reward_action_delta": float(r_delta),
        "reward_risk_gate": float(risk_gate),
        "reward_goal_gate": 1.0,
        "reward_ttc_used": 0.0,
    }


@dataclass(frozen=True)
class V4FormalRewardConfig:
    """Formal V4 reward contract; distinct from the diagnostic A/B reward."""

    progress_w: float = 1.20
    progress_norm_m: float = 0.006
    # Formal V4 M1 starts from the selected Goal-only backbone.  Safety and
    # boundary shaping remain explicit fields for diagnostics/ablations, but
    # are disabled by contract in the first formal run.
    safety_dmin_w: float = 0.0
    safety_ttc_w: float = 0.0
    safety_risk_w: float = 0.0
    safety_distance_norm_m: float = 0.006
    safety_ttc_clip_s: float = 6.0
    risk_gate_low: float = 0.30
    risk_gate_high: float = 0.60
    boundary_warning_m: float = 1.20
    boundary_critical_m: float = 0.40
    boundary_w: float = 0.0
    boundary_critical_occupancy: float = 0.0
    near_goal_2m_bonus: float = 50.0
    near_goal_1m_bonus: float = 100.0
    step_cost: float = 0.05
    control_cost_w: float = 0.01
    action_delta_w: float = 0.01


def compute_v4_formal_reward_components(
    *,
    prev_d_goal: float,
    d_goal: float,
    prev_dmin: float,
    dmin: float,
    prev_ttc: float,
    ttc: float,
    prev_risk_ema: float,
    risk_ema: float,
    boundary_margin: float,
    action: np.ndarray,
    prev_action: np.ndarray,
    crossed_2m: bool = False,
    crossed_1m: bool = False,
    cfg: V4FormalRewardConfig | None = None,
) -> Dict[str, float]:
    cfg = cfg or V4FormalRewardConfig()
    progress = float(np.clip(
        (float(prev_d_goal) - float(d_goal)) / max(1e-6, cfg.progress_norm_m), -1.0, 1.0
    ))
    r_goal = cfg.progress_w * progress

    prev_ttc_used = float(np.clip(prev_ttc, 0.0, cfg.safety_ttc_clip_s))
    ttc_used = float(np.clip(ttc, 0.0, cfg.safety_ttc_clip_s))
    risk_gate = smoothstep(cfg.risk_gate_low, cfg.risk_gate_high,
                           max(float(prev_risk_ema), float(risk_ema)))
    delta_dmin = float(np.clip(
        (float(dmin) - float(prev_dmin)) / max(1e-6, cfg.safety_distance_norm_m), -1.0, 1.0
    ))
    delta_ttc = float(np.clip(
        (ttc_used - prev_ttc_used) / max(1e-6, cfg.safety_ttc_clip_s), -1.0, 1.0
    ))
    delta_risk = float(np.clip(float(prev_risk_ema) - float(risk_ema), -1.0, 1.0))
    r_safe_dmin = risk_gate * cfg.safety_dmin_w * delta_dmin
    r_safe_ttc = risk_gate * cfg.safety_ttc_w * delta_ttc
    r_safe_risk = risk_gate * cfg.safety_risk_w * delta_risk

    boundary_level = 1.0 - smoothstep(
        cfg.boundary_critical_m, cfg.boundary_warning_m, float(boundary_margin)
    )
    boundary_level = float(np.clip(boundary_level, 0.0, 1.0))
    r_boundary = -cfg.boundary_w * boundary_level * boundary_level
    r_boundary_occ = -cfg.boundary_critical_occupancy if boundary_margin < cfg.boundary_critical_m else 0.0

    a = np.asarray(action, dtype=np.float32).reshape(-1)
    a_prev = np.asarray(prev_action, dtype=np.float32).reshape(-1)
    if a_prev.size != a.size:
        a_prev = np.zeros_like(a)
    r_control = -cfg.control_cost_w * float(np.mean(np.square(a))) if a.size else 0.0
    r_delta = -cfg.action_delta_w * float(np.mean(np.square(a - a_prev))) if a.size else 0.0

    return {
        "reward_goal_progress": float(r_goal),
        "reward_safety_dmin": float(r_safe_dmin),
        "reward_safety_ttc": float(r_safe_ttc),
        "reward_safety_risk": float(r_safe_risk),
        "reward_boundary": float(r_boundary),
        "reward_boundary_occupancy": float(r_boundary_occ),
        "reward_near_goal_2m": float(cfg.near_goal_2m_bonus if crossed_2m else 0.0),
        "reward_near_goal_1m": float(cfg.near_goal_1m_bonus if crossed_1m else 0.0),
        "reward_step": -float(cfg.step_cost),
        "reward_control": float(r_control),
        "reward_action_delta": float(r_delta),
        "reward_risk_gate": float(risk_gate),
        "reward_ttc_used": float(ttc_used),
    }


@dataclass(frozen=True)
class V5RewardConfig:
    """Bounded, additive reward used by the V5 M1 screening runs.

    Goal progress is expressed directly in metres and is intentionally not
    clipped per step. Risk and boundary terms are differences of bounded
    state costs, so neither auxiliary objective can dominate the task goal
    over a complete episode.
    """

    goal_progress_per_m: float = 250.0
    risk_cost_w: float = 120.0
    boundary_cost_w: float = 120.0
    boundary_warning_m: float = 1.20
    boundary_critical_m: float = 0.40
    near_goal_2m_bonus: float = 50.0
    near_goal_1m_bonus: float = 100.0
    step_cost: float = 0.01
    control_cost_w: float = 0.005
    action_delta_w: float = 0.005


def compute_v5_reward_components(
    *,
    prev_d_goal: float,
    d_goal: float,
    prev_risk_ema: float,
    risk_ema: float,
    prev_boundary_margin: float,
    boundary_margin: float,
    action: np.ndarray,
    prev_action: np.ndarray,
    crossed_2m: bool = False,
    crossed_1m: bool = False,
    cfg: V5RewardConfig | None = None,
) -> Dict[str, float]:
    cfg = cfg or V5RewardConfig()

    # This term telescopes in undiscounted episode sums. Do not normalize by a
    # tiny distance or clip individual steps: both broke the V4 task signal.
    r_goal = cfg.goal_progress_per_m * (float(prev_d_goal) - float(d_goal))

    prev_risk = float(np.clip(prev_risk_ema, 0.0, 1.0))
    current_risk = float(np.clip(risk_ema, 0.0, 1.0))
    r_risk = cfg.risk_cost_w * (prev_risk - current_risk)

    prev_boundary_level = 1.0 - smoothstep(
        cfg.boundary_critical_m, cfg.boundary_warning_m, float(prev_boundary_margin)
    )
    boundary_level = 1.0 - smoothstep(
        cfg.boundary_critical_m, cfg.boundary_warning_m, float(boundary_margin)
    )
    prev_boundary_level = float(np.clip(prev_boundary_level, 0.0, 1.0))
    boundary_level = float(np.clip(boundary_level, 0.0, 1.0))
    r_boundary = cfg.boundary_cost_w * (prev_boundary_level - boundary_level)

    a = np.asarray(action, dtype=np.float32).reshape(-1)
    a_prev = np.asarray(prev_action, dtype=np.float32).reshape(-1)
    if a_prev.size != a.size:
        a_prev = np.zeros_like(a)
    r_control = -cfg.control_cost_w * float(np.mean(np.square(a))) if a.size else 0.0
    r_delta = -cfg.action_delta_w * float(np.mean(np.square(a - a_prev))) if a.size else 0.0

    return {
        "reward_v5_goal_progress": float(r_goal),
        "reward_v5_risk_potential": float(r_risk),
        "reward_v5_boundary_potential": float(r_boundary),
        "reward_v5_near_goal_2m": float(cfg.near_goal_2m_bonus if crossed_2m else 0.0),
        "reward_v5_near_goal_1m": float(cfg.near_goal_1m_bonus if crossed_1m else 0.0),
        "reward_v5_step": -float(cfg.step_cost),
        "reward_v5_control": float(r_control),
        "reward_v5_action_delta": float(r_delta),
        "reward_v5_risk_state": float(current_risk),
        "reward_v5_boundary_state": float(boundary_level),
    }
