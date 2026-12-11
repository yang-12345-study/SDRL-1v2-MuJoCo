# -*- coding: utf-8 -*-
from __future__ import annotations

import numpy as np


def _target(obs: np.ndarray, index: int) -> dict[str, float]:
    base = int(index) * 7
    return {
        "range": float(obs[base + 0]),
        "radial_rate": float(obs[base + 1]),
        "sin_bearing": float(obs[base + 2]),
        "cos_bearing": float(obs[base + 3]),
        "bearing_rate": float(obs[base + 4]),
        "confidence": float(obs[base + 5]),
        "age": float(obs[base + 6]),
    }


def _bearing_vec(t: dict[str, float]) -> np.ndarray:
    v = np.array([t["cos_bearing"], t["sin_bearing"]], dtype=np.float32)
    n = float(np.linalg.norm(v))
    return v / max(1e-6, n)


def _target_valid(t: dict[str, float]) -> bool:
    return bool(float(t["confidence"]) > 0.10 and float(t["age"]) < 0.99)


def _unit_xy(value: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    vec = np.asarray(value, dtype=np.float32).reshape(2)
    norm = float(np.linalg.norm(vec))
    if norm > 1e-6:
        return vec / norm
    if fallback is None:
        return np.array([1.0, 0.0], dtype=np.float32)
    fallback_vec = np.asarray(fallback, dtype=np.float32).reshape(2)
    return fallback_vec / max(1e-6, float(np.linalg.norm(fallback_vec)))


def _ttc_seconds(t: dict[str, float], capture_norm: float = 0.80 / 4.80) -> float:
    closing_norm = max(0.0, -float(t["radial_rate"]))
    if closing_norm <= 1e-6:
        return 99.0
    return float(max(0.0, float(t["range"]) - capture_norm) * 4.80 / max(1e-6, closing_norm * 0.30))


def _gap_hold_vec(goal_vec: np.ndarray, threat_vec: np.ndarray, hold_state: dict | None) -> tuple[np.ndarray, dict[str, float]]:
    candidates = {
        "left": np.array([goal_vec[0] - 0.45 * goal_vec[1], goal_vec[1] + 0.45 * goal_vec[0]], dtype=np.float32),
        "middle": goal_vec.copy(),
        "right": np.array([goal_vec[0] + 0.45 * goal_vec[1], goal_vec[1] - 0.45 * goal_vec[0]], dtype=np.float32),
    }
    scores = {}
    for name, vec in candidates.items():
        unit = vec / max(1e-6, float(np.linalg.norm(vec)))
        progress = float(np.dot(unit, goal_vec))
        clearance = -float(np.dot(unit, threat_vec))
        lateral_cost = 0.08 * abs(float(unit[1]))
        scores[name] = progress + 0.8 * clearance - lateral_cost
    selected = max(scores, key=scores.get)
    if hold_state is not None:
        last = hold_state.get("gap_choice")
        remaining = int(hold_state.get("gap_hold_steps", 0))
        if last in candidates and remaining > 0:
            selected = str(last)
            hold_state["gap_hold_steps"] = remaining - 1
        else:
            hold_state["gap_choice"] = selected
            hold_state["gap_hold_steps"] = 7
        for key, value in scores.items():
            hold_state[f"gap_score_{key}"] = float(value)
    return candidates[selected], scores


def _single_threat_gap_vec(
    goal_vec: np.ndarray,
    threat_vec: np.ndarray,
    hold_state: dict | None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Choose a persistent lateral pass; middle is invalid for one blocker."""

    goal_unit = _unit_xy(goal_vec)
    threat_unit = _unit_xy(threat_vec, fallback=goal_unit)
    lateral = np.array([-goal_unit[1], goal_unit[0]], dtype=np.float32)
    candidates = {
        "left": _unit_xy(goal_unit + 0.90 * lateral),
        "right": _unit_xy(goal_unit - 0.90 * lateral),
    }
    scores: dict[str, float] = {}
    for name, unit in candidates.items():
        progress = float(np.dot(unit, goal_unit))
        clearance = -float(np.dot(unit, threat_unit))
        scores[name] = 0.65 * progress + 1.25 * clearance - 0.04 * abs(float(unit[1]))

    selected = max(scores, key=scores.get)
    if hold_state is not None:
        last = hold_state.get("single_gap_choice")
        remaining = int(hold_state.get("single_gap_hold_steps", 0))
        if last in candidates and remaining > 0:
            selected = str(last)
            hold_state["single_gap_hold_steps"] = remaining - 1
        else:
            hold_state["single_gap_choice"] = selected
            hold_state["single_gap_hold_steps"] = 15
        for key, value in scores.items():
            hold_state[f"single_gap_score_{key}"] = float(value)
    return candidates[selected], scores


def sensoronly_multibase_action(
    obs: np.ndarray,
    *,
    base_goal_w: float = 1.15,
    base_avoid_w: float = 1.30,
    base_gap_w: float = 0.65,
    base_heading_gain: float = 1.25,
    danger_range_norm: float = 0.65,
    variant: str = "multibase",
    hold_state: dict | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, float]]:
    """Model2 base guidance using only mecanum_obs_v1, never simulator state."""

    obs = np.asarray(obs, dtype=np.float32).reshape(-1)
    # A zero layer weight is an explicit staged-gate disable, not a hint.
    # Risk presets below may retune enabled layers but must not resurrect one.
    avoid_enabled = float(base_avoid_w) > 0.0
    gap_enabled = float(base_gap_w) > 0.0
    if obs.size != 29:
        raise ValueError(f"mecanum_obs_v1 requires 29 values, got {obs.size}")

    variant = str(variant or "multibase")
    goal = _target(obs, 0)
    p1 = _target(obs, 1)
    p2 = _target(obs, 2)
    goal_observed = _target_valid(goal)
    if goal_observed:
        # Confidence gates whether a measurement is usable; it must not scale
        # the commanded speed in the goal-only navigation gate.
        goal_vec = _bearing_vec(goal)
        if hold_state is not None:
            hold_state["last_goal_vec"] = _unit_xy(goal_vec).copy()
    else:
        remembered_goal = None if hold_state is None else hold_state.get("last_goal_vec")
        # Initial chassis yaw points toward the goal. Forward is therefore the
        # only safe sensor-only fallback before the first valid goal return.
        goal_vec = _unit_xy(
            np.asarray(remembered_goal, dtype=np.float32)
            if remembered_goal is not None
            else np.array([1.0, 0.0], dtype=np.float32)
        )
    goal_base = np.array([goal_vec[0], goal_vec[1], 0.0], dtype=np.float32)

    avoid_xy = np.zeros(2, dtype=np.float32)
    pursuer_vecs = []
    danger_terms = []
    ttc_terms = []
    active_pursuers = []
    for p in (p1, p2):
        if not _target_valid(p):
            ttc_terms.append(99.0)
            continue
        conf = max(0.0, p["confidence"]) * (1.0 - min(1.0, max(0.0, p["age"])))
        vec_to_p = _bearing_vec(p)
        range_danger = max(0.0, (float(danger_range_norm) - p["range"]) / max(1e-6, float(danger_range_norm)))
        range_danger *= conf
        ttc = _ttc_seconds(p)
        ttc_risk = (float(np.clip((8.0 - ttc) / 8.0, 0.0, 1.0)) * conf
                     if p["range"] <= float(danger_range_norm) else 0.0)
        # All production multibase variants use TTC. Range-only risk reacts too
        # late against PN and was the main cause of the old goal-dominated base.
        danger = max(range_danger, ttc_risk)
        avoid_xy -= vec_to_p * danger
        pursuer_vecs.append(vec_to_p * conf)
        active_pursuers.append(p)
        danger_terms.append(float(danger))
        ttc_terms.append(float(ttc))

    avoid_norm = float(np.linalg.norm(avoid_xy))
    if avoid_norm > 1e-6:
        avoid_xy = avoid_xy / avoid_norm
    avoid_base = np.array([avoid_xy[0], avoid_xy[1], 0.0], dtype=np.float32)
    threat_vec = np.sum(pursuer_vecs, axis=0) if pursuer_vecs else np.zeros(2, dtype=np.float32)
    gap_xy = -threat_vec
    if float(np.linalg.norm(gap_xy)) < 1e-5:
        gap_xy = goal_vec.copy()
    gap_scores: dict[str, float] = {}
    if len(active_pursuers) == 1:
        gap_xy, gap_scores = _single_threat_gap_vec(goal_vec, threat_vec, hold_state)
    elif len(active_pursuers) >= 2 and hold_state is not None:
        gap_xy, gap_scores = _gap_hold_vec(goal_vec, threat_vec, hold_state)
    gap_base = np.array([gap_xy[0], gap_xy[1], 0.0], dtype=np.float32)

    heading_err_proxy = float(np.arctan2(goal_vec[1], max(1e-6, goal_vec[0]))) if np.linalg.norm(goal_vec) > 1e-6 else 0.0
    danger = float(np.clip(max(danger_terms) if danger_terms else 0.0, 0.0, 1.0))
    if danger >= 0.50:
        base_goal_w, base_avoid_w, base_gap_w, base_heading_gain = 0.55, 1.75, 1.10, 0.30
    elif danger >= 0.20:
        base_goal_w, base_avoid_w, base_gap_w, base_heading_gain = 1.05, 1.25, 0.70, 0.50
    if not avoid_enabled:
        base_avoid_w = 0.0
    if not gap_enabled:
        base_gap_w = 0.0
    rotate_base = np.array(
        [0.0, 0.0, float(np.clip(base_heading_gain * heading_err_proxy / np.pi, -1.0, 1.0))],
        dtype=np.float32,
    )
    weights = {
        "goal": float(base_goal_w) * (1.0 - 0.35 * danger),
        # avoid_base is normalized, so danger is applied exactly once here.
        "avoid": float(base_avoid_w) * danger,
        "gap": float(base_gap_w) * (1.0 if danger >= 0.20 else 0.0) * (0.25 + danger),
        "rotate": 1.0,
        "risk": float(danger),
        "ttc_p1": float(ttc_terms[0]) if ttc_terms else 99.0,
        "ttc_p2": float(ttc_terms[1]) if len(ttc_terms) > 1 else 99.0,
        "active_pursuers": float(len(active_pursuers)),
        "goal_observed": float(goal_observed),
        "goal_fallback": float(not goal_observed),
    }
    for key, value in gap_scores.items():
        weights[f"gap_score_{key}"] = float(value)
    if hold_state is not None and "gap_hold_steps" in hold_state:
        weights["gap_hold_steps"] = float(hold_state["gap_hold_steps"])

    if danger < 1e-6:
        # No active threat: keep the pure Goal-only vector intact.
        desired = goal_base.copy()
    else:
        desired = (
            weights["goal"] * goal_base
            + weights["avoid"] * avoid_base
            + weights["gap"] * gap_base
            + weights["rotate"] * rotate_base
        )
    goal_unit = _unit_xy(goal_vec)
    progress_projection = float(np.dot(desired[:2], goal_unit))
    if danger < 0.65 and progress_projection < 0.15:
        desired[:2] += (0.15 - progress_projection) * goal_unit
    weights["progress_projection"] = float(np.dot(desired[:2], goal_unit))
    actions = {
        "goal": goal_base.astype(np.float32),
        "avoid": avoid_base.astype(np.float32),
        "gap": gap_base.astype(np.float32),
        "rotate": rotate_base.astype(np.float32),
        "combined": np.clip(desired, -1.0, 1.0).astype(np.float32),
    }
    return actions["combined"], actions, weights
