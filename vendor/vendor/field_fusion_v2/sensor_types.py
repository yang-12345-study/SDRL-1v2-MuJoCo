from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
import numpy as np


@dataclass
class Pose2D:
    x: float
    y: float
    yaw: float


@dataclass
class OdomImuSample:
    vx_body_mps: float
    vy_body_mps: float
    wz_rps: float


@dataclass
class PolarDetection:
    range_m: float
    bearing_rad: float
    timestamp_s: float
    sensor: str = "radar"
    label: Optional[str] = None  # goal | p1 | p2 | None


@dataclass
class LabeledDetection(PolarDetection):
    label: str = "unknown"


@dataclass
class GlobalTrackHint:
    label: str
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    covariance_xy_m2: float = 0.25
    timestamp_s: float = 0.0


@dataclass
class SensorHealth:
    radar_ok: bool = True
    camera_ok: bool = True
    odom_ok: bool = True
    imu_ok: bool = True
    radar_age_s: float = 0.0
    camera_age_s: float = 0.0


@dataclass
class FusionPacket:
    timestamp_s: float
    dt_s: float
    odom_imu: OdomImuSample
    prev_cmd_body: np.ndarray
    radar_goal: Optional[PolarDetection] = None
    camera_goal: Optional[PolarDetection] = None
    radar_objects: List[PolarDetection] = field(default_factory=list)
    camera_objects: List[LabeledDetection] = field(default_factory=list)
    global_hints: List[GlobalTrackHint] = field(default_factory=list)
    health: SensorHealth = field(default_factory=SensorHealth)


@dataclass
class FusionOutput:
    actor_obs_29: np.ndarray
    ego_pose: Pose2D
    ego_cov: np.ndarray
    tracks: Dict[str, Dict[str, Any]]
    safety_state: Dict[str, Any]
    goal_arrived: bool
    audit: Dict[str, Any]
