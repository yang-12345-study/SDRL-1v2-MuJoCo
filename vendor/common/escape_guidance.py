"""Sensor-only Escape Base for M2 next-stage gates.

Input is the existing 29D mecanum observation.  The implementation keeps the
Goal vector intact when no threat is valid, then adaptively shifts authority to
an away/tangent vector as distance or TTC danger rises.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, Optional, Tuple

import numpy as np


def _unit(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32).reshape(2)
    n = float(np.linalg.norm(v))
    if n > 1e-6:
        return v / n
    f = np.asarray(fallback, dtype=np.float32).reshape(2)
    return f / max(float(np.linalg.norm(f)), 1e-6)


def _slot(obs: np.ndarray, slot: int, range_scale: float, radial_rate_scale: float) -> Optional[Dict[str, float]]:
    base = int(slot) * 7
    if base + 6 >= obs.size:
        return None
    conf = float(obs[base + 5])
    age = float(obs[base + 6])
    if conf <= 0.10 or age >= 0.99:
        return None
    distance = max(0.0, float(obs[base]) * float(range_scale))
    radial_rate = float(obs[base + 1]) * float(radial_rate_scale)
    bearing = math.atan2(float(obs[base + 2]), float(obs[base + 3]))
    return {
        "distance": distance,
        "radial_rate": radial_rate,
        "bearing": bearing,
        "confidence": conf * (1.0 - min(1.0, max(0.0, age))),
        "slot": float(slot),
    }


def _dual_candidate(threats, goal_vec: np.ndarray, speed: float, horizon: float, candidate_count: int):
    """Choose a direction that improves both threat margins without breaking Goal alignment."""
    best_direction = goal_vec.copy()
    best_score = -1.0e9
    best_angle = math.atan2(float(goal_vec[1]), float(goal_vec[0]))
    for index in range(max(8, int(candidate_count))):
        angle = 2.0 * math.pi * index / float(max(8, int(candidate_count)))
        direction = np.array([math.cos(angle), math.sin(angle)], dtype=np.float32)
        future_distances = []
        future_ttc = []
        for risk, threat, _ in threats:
            # threat bearing points from ego toward pursuer; ego motion subtracts
            # from the pursuer-relative vector.
            relative = float(threat["distance"]) * np.array(
                [math.cos(threat["bearing"]), math.sin(threat["bearing"])], dtype=np.float32
            )
            closing = max(0.0, -float(threat["radial_rate"]))
            predicted = max(0.0, float(np.linalg.norm(relative - direction * speed * horizon)) - closing * horizon)
            future_distances.append(predicted)
            future_ttc.append(predicted / max(closing, 0.05))
        if not future_distances:
            continue
        score = (
            1.40 * min(future_distances)
            + 0.45 * float(np.mean(future_distances))
            + 0.08 * min(future_ttc)
            + 0.18 * float(np.dot(direction, goal_vec))
        )
        if score > best_score:
            best_score = score
            best_direction = direction
            best_angle = angle
    return _unit(best_direction, goal_vec), float(best_angle), float(best_score)


def escape_base_action(
    obs: np.ndarray,
    *,
    range_scale: float = 4.8,
    radial_rate_scale: float = 0.30,
    goal_speed: float = 0.10,
    escape_speed: float = 0.11,
    danger_radius: float = 2.8,
    danger_ttc: float = 6.0,
    tangent_gain: float = 0.55,
    goal_safe_weight: float = 0.80,
    escape_safe_weight: float = 0.20,
    goal_danger_weight: float = 0.30,
    escape_danger_weight: float = 0.70,
    vx_max: float = 0.12,
    vy_max: float = 0.08,
    state: Optional[Dict[str, float]] = None,
    active_slots: Optional[Iterable[int]] = None,
    candidate_count: int = 16,
    candidate_horizon: float = 1.0,
) -> Tuple[np.ndarray, Dict[str, float]]:
    obs = np.asarray(obs, dtype=np.float32).reshape(-1)
    state = state if state is not None else {}
    active_set = None if active_slots is None else {int(x) for x in active_slots}
    goal = _slot(obs, 0, range_scale, radial_rate_scale)
    goal_vec = np.array([1.0, 0.0], dtype=np.float32)
    if goal is not None:
        goal_vec = np.array([math.cos(goal["bearing"]), math.sin(goal["bearing"])], dtype=np.float32)
    goal_vec = _unit(goal_vec, np.array([1.0, 0.0], dtype=np.float32))

    threats = [
        item for item in (
            _slot(obs, 1, range_scale, radial_rate_scale),
            _slot(obs, 2, range_scale, radial_rate_scale),
        )
        if item is not None and (active_set is None or int(item["slot"]) in active_set)
    ]
    danger = 0.0
    escape_vec = np.zeros(2, dtype=np.float32)
    nearest_distance = 999.0
    nearest_ttc = 99.0
    active_slot = -1.0
    scored = []
    for threat in threats:
        distance = float(threat["distance"])
        closing = max(0.0, -float(threat["radial_rate"]))
        ttc = 99.0 if closing <= 1e-6 else max(0.0, distance - 0.60) / closing
        d_risk = np.clip((danger_radius - distance) / max(danger_radius - 0.60, 1e-6), 0.0, 1.0)
        ttc_risk = np.clip((danger_ttc - ttc) / max(danger_ttc, 1e-6), 0.0, 1.0)
        risk = float(max(d_risk, ttc_risk) * threat["confidence"])
        scored.append((risk, threat, ttc))
        if risk > danger:
            danger = risk
            nearest_distance = distance
            nearest_ttc = ttc
            active_slot = threat["slot"]
        away = -np.array([math.cos(threat["bearing"]), math.sin(threat["bearing"])], dtype=np.float32)
        tangent = np.array([-away[1], away[0]], dtype=np.float32)
        if float(np.dot(tangent, goal_vec)) < 0.0:
            tangent = -tangent
        escape_vec += risk * _unit(away + tangent_gain * tangent, away)

    # Preserve the Gate A single-threat controller exactly. Only use the
    # candidate planner when two genuinely active threats are present.
    dual_active = len(scored) >= 2 and sum(1 for risk, _, _ in scored if risk > 0.05) >= 2
    if dual_active:
        escape_vec, chosen_angle, candidate_score = _dual_candidate(
            scored, goal_vec, escape_speed, candidate_horizon, candidate_count
        )
    else:
        chosen_angle = math.atan2(float(escape_vec[1]), float(escape_vec[0]))
        candidate_score = 0.0

    if float(np.linalg.norm(escape_vec)) > 1e-6:
        escape_vec = _unit(escape_vec, goal_vec)
    else:
        escape_vec = goal_vec.copy()
    previous_mode = str(state.get("mode", "GOAL"))
    # Keep the old smooth weighting for the single-threat Gate A branch.
    goal_weight = goal_safe_weight * (1.0 - danger) + goal_danger_weight * danger
    escape_weight = escape_safe_weight * (1.0 - danger) + escape_danger_weight * danger
    desired = goal_weight * goal_vec + escape_weight * escape_vec
    desired = _unit(desired, goal_vec)
    speed = float(goal_speed * (1.0 - danger) + escape_speed * danger)
    vx = speed * float(desired[0])
    vy = speed * float(desired[1])
    action = np.array([np.clip(vx / max(vx_max, 1e-6), -1.0, 1.0), np.clip(vy / max(vy_max, 1e-6), -1.0, 1.0), 0.0], dtype=np.float32)
    return action, {
        "escape_danger": float(danger),
        "escape_goal_weight": float(goal_weight),
        "escape_weight": float(escape_weight),
        "escape_nearest_distance": float(nearest_distance),
        "escape_nearest_ttc": float(nearest_ttc),
        "escape_active_slot": float(active_slot),
        "escape_mode": 1.0 if danger >= 0.05 else 0.0,
        "escape_chosen_direction_rad": float(chosen_angle),
        "escape_candidate_score": float(candidate_score),
        "escape_switch_count": float(state.get("switch_count", 0.0)),
        "escape_vx_mps": float(vx),
        "escape_vy_mps": float(vy),
    }
