"""Threat-conditioned reward additions used by the next-stage wrappers.

The functions are deliberately pure so the reward contract can be unit-tested
without Isaac Sim.  Sensor values use the existing mecanum observation/info
contract: distance in metres, radial rate in m/s, TTC in seconds.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class ThreatRewardConfig:
    variant: str = "goal_sep_away_ttc"
    sep_weight: float = 0.80
    away_weight: float = 0.35
    ttc_weight: float = 0.25
    danger_distance_m: float = 2.80
    danger_ttc_s: float = 6.0
    delta_ttc_clip_s: float = 1.0
    delta_distance_clip_m: float = 0.25
    max_abs_bonus: float = 3.0


def _clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, float(value)))


def _finite_or(value: float, fallback: float) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return float(fallback)
    return value if isfinite(value) else float(fallback)


def danger_score(*, sensor_dmin: float, sensor_ttc: float, confidence: float,
                 danger_distance_m: float, danger_ttc_s) -> float:
    d = _finite_or(sensor_dmin, 999.0)
    ttc = _finite_or(sensor_ttc, 999.0)
    d_term = _clip((danger_distance_m - d) / max(danger_distance_m, 1e-6), 0.0, 1.0)
    ttc_term = _clip((danger_ttc_s - ttc) / max(danger_ttc_s, 1e-6), 0.0, 1.0)
    return _clip(max(d_term, ttc_term) * _clip(confidence, 0.0, 1.0), 0.0, 1.0)


def compute_threat_bonus(*, prev_sensor_dmin: float, sensor_dmin: float,
                         prev_sensor_ttc: float, sensor_ttc: float,
                         sensor_escape_norm: float, sensor_confidence: float,
                         cfg: ThreatRewardConfig) -> dict[str, float]:
    """Return reward components; no terminal or Goal reward is included."""

    variant = str(cfg.variant).lower()
    current_d = _finite_or(sensor_dmin, 999.0)
    previous_d = _finite_or(prev_sensor_dmin, current_d)
    current_ttc = _finite_or(sensor_ttc, 99.0)
    previous_ttc = _finite_or(prev_sensor_ttc, current_ttc)
    danger = danger_score(
        sensor_dmin=current_d,
        sensor_ttc=current_ttc,
        confidence=sensor_confidence,
        danger_distance_m=cfg.danger_distance_m,
        danger_ttc_s=cfg.danger_ttc_s,
    )

    # Positive when the nearest pursuer gets farther away.
    sep_delta = _clip(current_d - previous_d, -cfg.delta_distance_clip_m, cfg.delta_distance_clip_m)
    sep_norm = sep_delta / max(cfg.delta_distance_clip_m, 1e-6)
    r_sep = float(cfg.sep_weight) * danger * sep_norm

    # The existing sensor contract already provides positive radial-rate
    # escape evidence, so this is robust to body/world frame conventions.
    away_norm = _clip(sensor_escape_norm, 0.0, 1.0)
    r_away = float(cfg.away_weight) * danger * away_norm

    ttc_delta = _clip(current_ttc - previous_ttc, -cfg.delta_ttc_clip_s, cfg.delta_ttc_clip_s)
    ttc_norm = ttc_delta / max(cfg.delta_ttc_clip_s, 1e-6)
    r_ttc = float(cfg.ttc_weight) * danger * ttc_norm

    if variant in ("goal_only", "a"):
        r_sep = r_away = r_ttc = 0.0
    elif variant in ("goal_sep_away", "goal+sep+away", "b"):
        r_ttc = 0.0

    total = _clip(r_sep + r_away + r_ttc, -cfg.max_abs_bonus, cfg.max_abs_bonus)
    return {
        "reward_threat_sep": float(r_sep),
        "reward_threat_away": float(r_away),
        "reward_threat_ttc": float(r_ttc),
        "reward_threat_total": float(total),
        "threat_danger_score": float(danger),
        "threat_sep_delta_m": float(sep_delta),
        "threat_ttc_delta_s": float(ttc_delta),
    }
