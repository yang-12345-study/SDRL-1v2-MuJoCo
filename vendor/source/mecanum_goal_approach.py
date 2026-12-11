from __future__ import annotations


def goal_approach_profile(
    d_goal: float,
    goal_r: float,
    approach_radius: float,
    min_speed_scale: float,
    turn_rate_scale: float,
    risk: float,
) -> tuple[float, float]:
    """Return speed and turn-rate scales for a low-risk final approach."""
    if approach_radius <= goal_r or d_goal >= approach_radius:
        return 1.0, 1.0

    progress = (d_goal - goal_r) / max(1e-6, approach_radius - goal_r)
    progress = min(1.0, max(0.0, progress))
    close_fraction = 1.0 - progress
    threat = min(1.0, max(0.0, risk))
    minimum = min(1.0, max(0.0, min_speed_scale))

    low_risk_speed = minimum + (1.0 - minimum) * progress
    speed_scale = low_risk_speed + threat * (1.0 - low_risk_speed)
    turn_scale = 1.0 + max(0.0, turn_rate_scale - 1.0) * close_fraction * (1.0 - threat)
    return speed_scale, turn_scale
