from __future__ import annotations
from dataclasses import dataclass, field, asdict
import json
from pathlib import Path


@dataclass
class EgoFilterConfig:
    initial_position_std_m: float = 0.06
    initial_yaw_std_rad: float = 0.0698131701  # 4 deg
    initial_bias_v_std_mps: float = 0.01
    initial_bias_w_std_rps: float = 0.012
    process_position_std_m: float = 0.003
    process_yaw_std_rad: float = 0.003
    bias_v_walk_std: float = 0.002
    bias_w_walk_std: float = 0.003
    radar_goal_range_std_m: float = 0.05
    radar_goal_bearing_std_rad: float = 0.0349065850  # 2 deg
    camera_goal_range_std_m: float = 0.06
    camera_goal_bearing_std_rad: float = 0.0523598776  # 3 deg
    mahalanobis_gate: float = 16.0


@dataclass
class TrackConfig:
    process_accel_std_mps2: float = 0.35
    initial_position_std_m: float = 0.30
    initial_velocity_std_mps: float = 0.20
    radar_range_std_m: float = 0.05
    radar_bearing_std_rad: float = 0.0349065850
    camera_range_std_m: float = 0.06
    camera_bearing_std_rad: float = 0.0523598776
    association_mahalanobis_gate: float = 16.0
    tracked_age_s: float = 0.30
    stale_age_s: float = 1.00
    lost_age_s: float = 2.50
    confidence_sigma_ref_m: float = 1.0
    confidence_tau_s: float = 0.8


@dataclass
class ObservationConfig:
    range_scale_m: float = 4.8
    radial_rate_scale_mps: float = 0.30
    bearing_rate_scale_rps: float = 2.0
    speed_scale_mps: float = 0.35
    yaw_rate_scale_rps: float = 0.35
    max_age_s: float = 1.0
    camera_health_timeout_s: float = 0.50
    lidar_health_timeout_s: float = 0.35
    missing_range_norm: float = 1.0


@dataclass
class BoundaryConfig:
    enabled: bool = True
    kind: str = "circle"  # circle | rectangle
    circle_radius_m: float = 24.0
    rect_xmin_m: float = -24.0
    rect_xmax_m: float = 24.0
    rect_ymin_m: float = -24.0
    rect_ymax_m: float = 24.0
    enter_effective_margin_m: float = 1.2
    critical_effective_margin_m: float = 0.6
    exit_effective_margin_m: float = 2.0
    exit_hold_s: float = 1.0
    k_sigma: float = 2.0
    decel_mps2: float = 0.35
    latency_s: float = 0.15
    inward_speed_mps: float = 0.05
    max_outward_when_warning_mps: float = 0.0
    absolute_fix_stale_s: float = 1.0
    stale_extra_margin_m: float = 0.8


@dataclass
class GoalArrivalConfig:
    goal_radius_m: float = 0.10
    direct_range_radius_m: float = 0.12
    direct_measurement_max_age_s: float = 0.25
    max_position_sigma_m: float = 0.12
    consecutive_frames: int = 3


@dataclass
class FieldFusionV2Config:
    ego: EgoFilterConfig = field(default_factory=EgoFilterConfig)
    track: TrackConfig = field(default_factory=TrackConfig)
    obs: ObservationConfig = field(default_factory=ObservationConfig)
    boundary: BoundaryConfig = field(default_factory=BoundaryConfig)
    arrival: GoalArrivalConfig = field(default_factory=GoalArrivalConfig)

    @classmethod
    def from_json(cls, path: str | Path) -> "FieldFusionV2Config":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            ego=EgoFilterConfig(**data.get("ego", {})),
            track=TrackConfig(**data.get("track", {})),
            obs=ObservationConfig(**data.get("obs", {})),
            boundary=BoundaryConfig(**data.get("boundary", {})),
            arrival=GoalArrivalConfig(**data.get("arrival", {})),
        )

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False), encoding="utf-8")
