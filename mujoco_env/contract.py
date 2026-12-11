"""Canonical builder, unmodified normalization/clipping and ordering."""
from mecanum_observation_bridge import MecanumObservationBuilder, MecanumObservationParams, TargetMeasurement
OBS_FIELDS=tuple(f'{obj}.{field}' for obj in ('goal','pursuer1','pursuer2') for field in
    ('range_norm','radial_rate_norm','sin_bearing','cos_bearing','bearing_rate_norm','confidence','age_norm'))+(
    'ego.vx_norm','ego.vy_norm','ego.wz_norm','prev_cmd.vx_norm','prev_cmd.vy_norm','prev_cmd.wz_norm',
    'camera_health','lidar_health')
