# -*- coding: utf-8 -*-
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from gymnasium import spaces

from isaac_car_1v2_global_env import IsaacCar1v2GlobalEnv, IsaacCarParams, _dir_from_psi, _wrap_pi
from mecanum_drive_model import MecanumDriveModel, MecanumDriveParams
from mecanum_observation_bridge import MecanumObservationBuilder, MecanumObservationParams, TargetMeasurement
from mecanum_raycast_lidar import RaycastLidar2D, RaycastLidarParams, RaycastObject2D
from mecanum_sensor_profile import depth_measurement_valid, sensor_mode_uses_lidar
from mecanum_sensoronly_guidance import sensoronly_multibase_action
from mecanum_synthetic_camera import SyntheticCamera2D, SyntheticCameraObject2D, SyntheticCameraParams
from mecanum_goal_approach import goal_approach_profile
from v4_reward_core import (
    V3RewardConfig, V4RewardConfig, V4FormalRewardConfig, V5RewardConfig, ema,
    compute_v3_reward_components, compute_v4_reward_components,
    compute_v4_formal_reward_components, compute_v5_reward_components,
)
from scene_v6_action_contract import attenuate_policy_xy
from field_fusion_observation import FieldFusionObservation, FieldFusionParams


@dataclass
class IsaacMecanumParams(IsaacCarParams):
    drive_model: str = "mecanum"
    sensor_mode: str = "synthetic"
    obs_contract: str = "mecanum_v1"
    action_contract: str = "twist_v1"
    # Policy action coordinates.  ``goal`` interprets the first two policy
    # outputs in a goal-aligned planar frame, then converts them to body twist.
    action_frame: str = "body"
    event_v2: bool = False
    event_enter_dmin: float = 1.50
    event_clear_dmin: float = 1.65
    event_escape_w: float = 0.60
    event_clear_bonus: float = 8.0
    event_recovery_bonus: float = 6.0

    # Heading-aware common outer layer.
    # IMPORTANT: action values are normalized; controller output is computed in rad/s then normalized.
    heading_position: str = "post_projection"
    heading_enabled: bool = True
    heading_alpha: float = 0.15
    heading_kp: float = 0.30
    heading_kd: float = 0.05
    heading_deadband_deg: float = 4.0
    heading_conf_min: float = 0.40
    heading_age_max_s: float = 0.25
    # In this project +bearing means target is to body-left, while +wz produces clockwise yaw.
    # Therefore default sign is -1. Verify with heading_preflight.py before long training.
    heading_sign: float = -1.0

    # Goal-FOV keeper: wz-only yaw bias that keeps the goal inside the 120 deg camera FOV.
    goal_fov_keeper_enabled: bool = True
    goal_fov_keeper_start_deg: float = 50.0
    goal_fov_keeper_full_deg: float = 60.0
    goal_fov_keeper_kp: float = 0.80
    goal_fov_keeper_wz_max: float = 0.30
    goal_fov_keeper_min_conf: float = 0.20
    goal_fov_keeper_max_age_s: float = 1.00


    # Model2 Base-only terminal controller. This bypasses the multibase
    # blend only near the goal, using deployable Field-Fusion state estimates.
    model2_near_goal_direct_enabled: bool = True
    model2_near_goal_direct_radius_m: float = 1.0
    model2_near_goal_direct_speed_gain: float = 0.10
    model2_near_goal_direct_min_speed_mps: float = 0.03
    model2_near_goal_direct_max_speed_mps: float = 0.06

    # Model2 Base-only boundary component. The component sees only the
    # Field-Fusion pose estimate and adds an inward XY velocity near a square
    # scene boundary. It stays separate from projection for staged gates.
    model2_boundary_enabled: bool = True
    model2_boundary_warning_m: float = 1.50
    model2_boundary_critical_m: float = 0.50
    model2_boundary_max_speed_mps: float = 0.12
    mecanum_vx_max: float = 0.12
    mecanum_vy_max: float = 0.08
    mecanum_wz_max: float = 0.35
    mecanum_vx_accel: float = 0.30
    mecanum_vy_accel: float = 0.22
    mecanum_wz_accel: float = 0.90
    mecanum_vx_decel: float = 0.45
    mecanum_vy_decel: float = 0.35
    mecanum_wz_decel: float = 1.10
    mecanum_vx_tau: float = 0.12
    mecanum_vy_tau: float = 0.16
    mecanum_wz_tau: float = 0.10
    mecanum_deadband: float = 0.01
    mecanum_vx_deadband: float = 0.01
    mecanum_vy_deadband: float = 0.01
    mecanum_wz_deadband: float = 0.01
    mecanum_delay_ms: float = 50.0
    mecanum_vx_delay_ms: float = 50.0
    mecanum_vy_delay_ms: float = 60.0
    mecanum_wz_delay_ms: float = 40.0
    mecanum_vx_bias_std: float = 0.003
    mecanum_vy_bias_std: float = 0.003
    mecanum_wz_bias_std: float = 0.004
    mecanum_vx_noise_std: float = 0.002
    mecanum_vy_noise_std: float = 0.002
    mecanum_wz_noise_std: float = 0.003
    mecanum_additive_noise_vx: float = 0.002
    mecanum_additive_noise_vy: float = 0.002
    mecanum_additive_noise_wz: float = 0.003
    mecanum_slip_randomization: float = 0.04
    mecanum_vy_efficiency: float = 0.78
    mecanum_cross_coupling: float = 0.015
    mecanum_slip_m00: float = 1.00
    mecanum_slip_m01: float = 0.015
    mecanum_slip_m02: float = 0.004
    mecanum_slip_m10: float = 0.020
    mecanum_slip_m11: float = 0.78
    mecanum_slip_m12: float = 0.006
    mecanum_slip_m20: float = 0.010
    mecanum_slip_m21: float = 0.012
    mecanum_slip_m22: float = 0.96
    pursuer_speed_ratio: float = 1.00
    pursuer_guidance_mode: str = "global_pure_pursuit"
    pursuer_pn_gain: float = 3.0
    pursuer_sensor_hz: float = 10.0
    pursuer_sensor_range_min: float = 0.05
    pursuer_sensor_range_max: float = 16.0
    pursuer_sensor_rgb_range: float = 4.0
    pursuer_sensor_fov_deg: float = 120.0
    pursuer_sensor_range_noise: float = 0.03
    pursuer_sensor_bearing_noise_deg: float = 0.8
    pursuer_sensor_dropout: float = 0.02
    pursuer_sensor_los_alpha: float = 0.35
    pursuer_sensor_stale_timeout: float = 0.30
    pursuer_sensor_reacquire_timeout: float = 1.00
    pursuer_sensor_lidar_track: bool = True

    obs_camera_dropout: float = 0.02
    obs_lidar_dropout: float = 0.02
    obs_range_scale: float = 4.80
    obs_radial_rate_scale: float = 0.30
    obs_bearing_rate_scale: float = 2.0
    obs_speed_scale: float = 0.35
    obs_yaw_rate_scale: float = 0.35
    reward_clip_abs: float = 4000.0
    early_caught_alpha: float = 0.0
    anti_capture_warning_margin: float = 0.0
    anti_capture_closing_w: float = 0.0
    anti_capture_escape_w: float = 0.0
    anti_capture_speed_scale: float = 0.30
    anti_capture_min_confidence: float = 0.10
    anti_capture_max_age_norm: float = 0.99
    risk_distance_warn: float = 2.0
    risk_ttc_warn: float = 6.0
    risk_ttc_critical: float = 2.0
    risk_progress_suppression: float = 0.70
    risk_forward_speed_w: float = 1.0
    risk_away_velocity_w: float = 0.65
    reward_scale: float = 0.01
    direction_control_enabled: bool = True
    direction_slew_rate_deg_s: float = 75.0
    escape_side_lock_s: float = 0.75
    safe_speed_budget: float = 1.0
    moderate_risk_speed_budget: float = 0.75
    high_risk_speed_budget: float = 0.60
    goal_approach_radius: float = 1.20
    goal_approach_min_speed_scale: float = 0.25
    goal_approach_turn_rate_scale: float = 2.0
    action_direction_delta_w: float = 0.12
    action_wz_delta_w: float = 0.06
    escape_side_flip_w: float = 0.20
    normalized_wz_slew_rate: float = 3.0
    obs_range_noise_std: float = 0.015
    obs_bearing_noise_deg: float = 1.0
    obs_radial_rate_noise_std: float = 0.01
    obs_max_measurement_age: float = 1.0
    obs_camera_hz: float = 15.0
    obs_lidar_hz: float = 10.0
    obs_imu_hz: float = 50.0
    obs_odom_hz: float = 30.0
    obs_camera_jitter_std: float = 0.005
    obs_lidar_jitter_std: float = 0.004
    obs_imu_jitter_std: float = 0.002
    obs_odom_jitter_std: float = 0.003
    obs_self_v_noise_std: float = 0.006
    obs_self_wz_noise_std: float = 0.008
    obs_self_bias_walk_std: float = 0.0005
    camera_range: float = 4.0
    camera_depth_range_min: float = 0.20
    camera_depth_range_max: float = 3.0
    camera_fov_deg: float = 120.0
    camera_bearing_noise_deg: float = 0.8
    camera_box_noise: float = 0.02
    camera_dropout: float = 0.02
    hsv_occlusion_prob: float = 0.04
    hsv_marker_size: float = 0.18
    hsv_min_marker_fraction: float = 0.20
    lidar_num_beams: int = 720
    lidar_angle_min_deg: float = -180.0
    lidar_angle_max_deg: float = 180.0
    lidar_range_min: float = 0.05
    lidar_range_max: float = 16.0
    lidar_range_resolution: float = 0.005
    lidar_object_radius: float = 0.18
    lidar_goal_reflector: bool = True

    # Deployable field-coordinate fusion. Actor output remains mecanum_v1 29D.
    field_network_timeout_s: float = 0.40
    field_network_hz: float = 20.0
    field_network_dropout: float = 0.03
    field_lidar_dropout: float = 0.03
    field_camera_dropout: float = 0.08
    field_initial_position_std_m: float = 0.06
    field_initial_yaw_std_deg: float = 4.0
    field_odom_v_scale_std: float = 0.08
    field_odom_w_scale_std: float = 0.10
    field_burst_start_prob_per_s: float = 0.015

    # V3 reward contract. "legacy" leaves Model2/V2 reward semantics untouched.
    reward_mode: str = "legacy"
    v3_gamma: float = 0.999
    v3_goal_scale_m: float = 8.0
    v3_goal_potential_w: float = 400.0
    v3_goal_risk_attenuation: float = 0.20
    v3_goal_component_clip: float = 4.0
    v3_safety_potential_w: float = 220.0
    v3_safety_dmin_scale_m: float = 2.5
    v3_safety_ttc_clip_s: float = 6.0
    v3_safety_dmin_mix: float = 0.40
    v3_safety_ttc_mix: float = 0.30
    v3_safety_risk_mix: float = 0.30
    v3_safety_component_clip: float = 2.0
    v3_risk_gate_low: float = 0.30
    v3_risk_gate_high: float = 0.60
    v3_risk_ema_alpha: float = 0.25
    v3_boundary_warning_m: float = 1.20
    v3_boundary_critical_m: float = 0.50
    v3_boundary_potential_w: float = 180.0
    v3_boundary_component_clip: float = 6.0
    v3_boundary_occupancy_w: float = 2.0
    v3_near_goal_2m_bonus: float = 50.0
    v3_near_goal_1m_bonus: float = 100.0
    v3_control_cost_w: float = 0.01
    v3_action_delta_w: float = 0.01

    # V4 direct-delta A/B reward. The variant freezes the only intended difference.
    v4_reward_variant: str = "goal_only"
    v4_goal_progress_w: float = 4.0
    v4_goal_progress_norm_m: float = 0.006
    v4_goal_component_clip: float = 4.0
    v4_safety_improvement_w: float = 0.0
    v4_safety_delta_scale: float = 0.10
    v4_boundary_penalty_w: float = 0.0
    v4_boundary_recovery_w: float = 0.0
    v4_boundary_recovery_scale_m: float = 0.10
    v4_formal_progress_w: float = 1.20
    v4_formal_progress_norm_m: float = 0.006
    v4_formal_safety_dmin_w: float = 0.20
    v4_formal_safety_ttc_w: float = 0.10
    v4_formal_safety_risk_w: float = 0.15
    v4_formal_safety_distance_norm_m: float = 0.10
    # One-shot credit for completing an interception manoeuvre.  The event
    # starts only after risk becomes genuinely high and clears only after the
    # EMA returns to the safe region without materially retreating from goal.
    v4_formal_intercept_clear_bonus: float = 0.0
    v4_formal_intercept_enter_risk: float = 0.65
    v4_formal_intercept_clear_risk: float = 0.30
    v4_formal_intercept_max_goal_regress_m: float = 0.35
    v4_formal_intercept_cooldown_steps: int = 120
    v4_formal_boundary_w: float = 0.30
    v4_formal_boundary_critical_occupancy: float = 0.15
    v4_formal_step_cost: float = 0.05
    v5_goal_progress_per_m: float = 250.0
    v5_risk_cost_w: float = 120.0
    v5_boundary_cost_w: float = 120.0
    v5_step_cost: float = 0.01
    v5_control_cost_w: float = 0.005
    v5_action_delta_w: float = 0.005


class IsaacCar1v2MecanumEnv(IsaacCar1v2GlobalEnv):
    """Stage-A M1 mecanum environment.

    This environment keeps the existing Isaac cuboid scene/reward/reset, but
    replaces the control and observation contracts:
      action: [u_x, u_y, u_w] in [-1, 1]^3
      observation: 29D mecanum_obs_v1 sensor-style measurements
    """

    def __init__(
        self,
        mode: str = "model1",
        difficulty: float = 1.0,
        max_episode_steps: int = 1200,
        params: Optional[IsaacMecanumParams] = None,
        render: bool = False,
    ):
        mecanum_params = params if params is not None else IsaacMecanumParams()
        super().__init__(
            mode=mode,
            difficulty=difficulty,
            max_episode_steps=max_episode_steps,
            params=mecanum_params,
            render=render,
        )
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(29,), dtype=np.float32)

        self._drive_e = self._make_drive_model()
        self._drive_p = [self._make_drive_model(), self._make_drive_model()]
        self._obs_builder = self._make_obs_builder()
        self._raycast_lidar = self._make_raycast_lidar()
        self._synthetic_camera = self._make_synthetic_camera()
        self._field_fusion = self._make_field_fusion()
        self._last_lidar_scan_summary: Dict[str, object] = {}
        self._last_camera_summary: Dict[str, object] = {}
        self._last_depth_summary: Dict[str, object] = {}
        self._mecanum_e_twist = np.zeros(3, dtype=np.float32)
        self._mecanum_p_twist = np.zeros((2, 3), dtype=np.float32)
        self._pn_rng = np.random.default_rng(0)
        self._pn_trackers = [self._new_pn_tracker(), self._new_pn_tracker()]
        self._last_pursuer_guidance = [{}, {}]
        self._last_direction_angle = 0.0
        self._last_projected_action = np.zeros(3, dtype=np.float32)
        self._last_direction_delta = 0.0
        self._last_wz_delta = 0.0
        self._escape_side = 0
        self._escape_hold_steps = 0
        self._escape_side_flipped = False
        self._last_speed_budget = 1.0
        # M1 V3 reward state. Reset every episode.
        self._v3_risk_ema = 0.0
        self._v3_prev_risk_ema = 0.0
        self._v3_prev_ttc = 6.0
        self._v3_prev_sensor_dmin = float(getattr(self.params, "risk_distance_warn", 2.0))
        self._v4_intercept_active = False
        self._v4_intercept_start_d_goal = 0.0
        self._v4_intercept_cooldown = 0
        self._v4_intercept_clear_count = 0
        self._v3_prev_boundary_margin = float(getattr(self.params, "bound_r", 3.0))
        self._v3_near_2m_latched = False
        self._v3_near_1m_latched = False
        self._v3_prev_policy_action = np.zeros(3, dtype=np.float32)

    def _make_field_fusion(self) -> FieldFusionObservation:
        p = self.params
        return FieldFusionObservation(
            FieldFusionParams(
                policy_dt=float(p.policy_dt),
                range_scale=float(p.obs_range_scale),
                radial_rate_scale=float(p.obs_radial_rate_scale),
                bearing_rate_scale=float(p.obs_bearing_rate_scale),
                speed_scale=float(p.obs_speed_scale),
                yaw_rate_scale=float(p.obs_yaw_rate_scale),
                network_timeout_s=float(p.field_network_timeout_s),
                network_hz=float(p.field_network_hz),
                network_dropout=float(p.field_network_dropout),
                lidar_hz=float(p.obs_lidar_hz),
                lidar_dropout=float(p.field_lidar_dropout),
                camera_hz=float(p.obs_camera_hz),
                camera_dropout=float(p.field_camera_dropout),
                camera_range_m=float(p.camera_range),
                camera_fov_rad=math.radians(float(p.camera_fov_deg)),
                initial_position_std_m=float(p.field_initial_position_std_m),
                initial_yaw_std_rad=math.radians(float(p.field_initial_yaw_std_deg)),
                odom_v_scale_std=float(p.field_odom_v_scale_std),
                odom_w_scale_std=float(p.field_odom_w_scale_std),
                burst_start_prob_per_s=float(p.field_burst_start_prob_per_s),
            ),
            self._rng,
        )

    @staticmethod
    def _new_pn_tracker() -> Dict[str, object]:
        return {
            "sample_elapsed": float("inf"),
            "measurement_age": float("inf"),
            "last_range": None,
            "last_los": None,
            "range": float("nan"),
            "bearing": float("nan"),
            "radial_rate": 0.0,
            "los_rate": 0.0,
            "valid": False,
            "acquired": False,
        }

    def _make_drive_params(self) -> MecanumDriveParams:
        p = self.params
        params = MecanumDriveParams()
        params.vx.max_value = float(p.mecanum_vx_max)
        params.vx.max_accel = float(p.mecanum_vx_accel)
        params.vx.max_decel = float(p.mecanum_vx_decel)
        params.vx.tau = float(p.mecanum_vx_tau)
        params.vx.deadband = float(getattr(p, "mecanum_vx_deadband", p.mecanum_deadband))
        params.vx.delay_ms = float(getattr(p, "mecanum_vx_delay_ms", p.mecanum_delay_ms))
        params.vx.bias_std = float(p.mecanum_vx_bias_std)
        params.vx.noise_std = float(p.mecanum_vx_noise_std)

        params.vy.max_value = float(p.mecanum_vy_max)
        params.vy.max_accel = float(p.mecanum_vy_accel)
        params.vy.max_decel = float(p.mecanum_vy_decel)
        params.vy.tau = float(p.mecanum_vy_tau)
        params.vy.deadband = float(getattr(p, "mecanum_vy_deadband", p.mecanum_deadband))
        params.vy.delay_ms = float(getattr(p, "mecanum_vy_delay_ms", p.mecanum_delay_ms))
        params.vy.bias_std = float(p.mecanum_vy_bias_std)
        params.vy.noise_std = float(p.mecanum_vy_noise_std)

        params.wz.max_value = float(p.mecanum_wz_max)
        params.wz.max_accel = float(p.mecanum_wz_accel)
        params.wz.max_decel = float(p.mecanum_wz_decel)
        params.wz.tau = float(p.mecanum_wz_tau)
        params.wz.deadband = float(getattr(p, "mecanum_wz_deadband", p.mecanum_deadband))
        params.wz.delay_ms = float(getattr(p, "mecanum_wz_delay_ms", p.mecanum_delay_ms))
        params.wz.bias_std = float(p.mecanum_wz_bias_std)
        params.wz.noise_std = float(p.mecanum_wz_noise_std)

        params.slip_matrix = self._slip_matrix_from_params()
        params.slip_randomization = float(p.mecanum_slip_randomization)
        params.additive_noise_std = (
            float(p.mecanum_additive_noise_vx),
            float(p.mecanum_additive_noise_vy),
            float(p.mecanum_additive_noise_wz),
        )
        return params

    def _slip_matrix_from_params(self) -> Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]:
        p = self.params
        return (
            (float(p.mecanum_slip_m00), float(p.mecanum_slip_m01), float(p.mecanum_slip_m02)),
            (float(p.mecanum_slip_m10), float(p.mecanum_slip_m11), float(p.mecanum_slip_m12)),
            (float(p.mecanum_slip_m20), float(p.mecanum_slip_m21), float(p.mecanum_slip_m22)),
        )

    def _make_drive_model(self) -> MecanumDriveModel:
        return MecanumDriveModel(self._make_drive_params(), dt=float(self.params.physics_dt), rng=self._rng)

    def _make_obs_builder(self) -> MecanumObservationBuilder:
        p = self.params
        return MecanumObservationBuilder(
            MecanumObservationParams(
                range_scale=float(getattr(p, "obs_range_scale", p.obs_scale)),
                radial_rate_scale=max(1e-6, float(getattr(p, "obs_radial_rate_scale", max(0.05, float(p.mecanum_vx_max) + float(p.mecanum_vy_max))))),
                bearing_rate_scale=max(1e-6, float(getattr(p, "obs_bearing_rate_scale", max(0.1, float(p.mecanum_wz_max) * 4.0)))),
                speed_scale=max(1e-6, float(getattr(p, "obs_speed_scale", max(0.05, float(p.mecanum_vx_max), float(p.mecanum_vy_max))))),
                yaw_rate_scale=max(1e-6, float(getattr(p, "obs_yaw_rate_scale", max(0.05, float(p.mecanum_wz_max))))),
                max_measurement_age=float(p.obs_max_measurement_age),
                camera_dropout=float(p.obs_camera_dropout) if bool(p.realistic_env) else 0.0,
                lidar_dropout=float(p.obs_lidar_dropout) if bool(p.realistic_env) else 0.0,
                range_noise_std=float(p.obs_range_noise_std) if bool(p.realistic_env) else 0.0,
                bearing_noise_std=math.radians(float(p.obs_bearing_noise_deg)) if bool(p.realistic_env) else 0.0,
                radial_rate_noise_std=float(p.obs_radial_rate_noise_std) if bool(p.realistic_env) else 0.0,
                camera_hz=float(p.obs_camera_hz),
                lidar_hz=float(p.obs_lidar_hz),
                imu_hz=float(p.obs_imu_hz),
                odom_hz=float(p.obs_odom_hz),
                camera_jitter_std=float(p.obs_camera_jitter_std),
                lidar_jitter_std=float(p.obs_lidar_jitter_std),
                imu_jitter_std=float(p.obs_imu_jitter_std),
                odom_jitter_std=float(p.obs_odom_jitter_std),
                self_v_noise_std=float(p.obs_self_v_noise_std) if bool(p.realistic_env) else 0.0,
                self_wz_noise_std=float(p.obs_self_wz_noise_std) if bool(p.realistic_env) else 0.0,
                self_bias_walk_std=float(p.obs_self_bias_walk_std) if bool(p.realistic_env) else 0.0,
            ),
            rng=self._rng,
        )

    def _make_raycast_lidar(self) -> RaycastLidar2D:
        p = self.params
        return RaycastLidar2D(
            RaycastLidarParams(
                num_beams=int(getattr(p, "lidar_num_beams", 720)),
                angle_min_deg=float(getattr(p, "lidar_angle_min_deg", -180.0)),
                angle_max_deg=float(getattr(p, "lidar_angle_max_deg", 180.0)),
                range_min=float(getattr(p, "lidar_range_min", 0.05)),
                range_max=float(getattr(p, "lidar_range_max", 16.0)),
                range_resolution=float(getattr(p, "lidar_range_resolution", 0.005)),
                object_radius=float(getattr(p, "lidar_object_radius", 0.18)),
                goal_radius=float(max(float(getattr(p, "goal_r", 0.30)) * 0.5, 0.12)),
                wall_half_extent=float(getattr(p, "bound_r", 2.40)),
                include_walls=bool(getattr(p, "m1_brick_scene", False)),
            )
        )

    def _make_synthetic_camera(self) -> SyntheticCamera2D:
        p = self.params
        return SyntheticCamera2D(
            SyntheticCameraParams(
                range_max=float(getattr(p, "camera_range", 4.0)),
                fov_deg=float(getattr(p, "camera_fov_deg", 120.0)),
                bearing_noise_deg=float(getattr(p, "camera_bearing_noise_deg", 0.8)),
                box_noise=float(getattr(p, "camera_box_noise", 0.02)),
                occlusion_prob=float(getattr(p, "hsv_occlusion_prob", 0.04)),
                dropout=float(getattr(p, "camera_dropout", getattr(p, "obs_camera_dropout", 0.0))),
                min_marker_fraction=float(getattr(p, "hsv_min_marker_fraction", 0.20)),
            ),
            rng=self._rng,
        )

    def _set_car_body_twist(self, car, psi: float, twist_body: np.ndarray) -> None:
        twist_world = MecanumDriveModel.body_to_world(twist_body, psi)
        try:
            car.set_linear_velocity(np.array([twist_world[0], twist_world[1], 0.0], dtype=np.float32))
            car.set_angular_velocity(np.array([0.0, 0.0, -float(twist_world[2])], dtype=np.float32))
        except Exception:
            pass

    def _single_pursuer_enabled(self) -> bool:
        return int(getattr(self.params, "m1_num_pursuers", 2)) == 1

    def _refresh_mecanum_obs(self, e_pos, psi_e, p_pos, psi_p) -> None:
        goal = np.array(self.params.goal_pos, dtype=np.float32)
        single_pursuer = self._single_pursuer_enabled()
        e_world = MecanumDriveModel.body_to_world(self._mecanum_e_twist, psi_e)[:2]
        p_world = np.stack([
            MecanumDriveModel.body_to_world(self._mecanum_p_twist[0], float(psi_p[0]))[:2],
            MecanumDriveModel.body_to_world(self._mecanum_p_twist[1], float(psi_p[1]))[:2],
        ], axis=0)
        sensor_mode = str(getattr(self.params, "sensor_mode", "synthetic") or "synthetic").lower()
        if sensor_mode == "field_fusion":
            self.obs = self._field_fusion.step(
                goal, e_pos, float(psi_e), p_pos, self._mecanum_e_twist, p_world,
                self._drive_e.prev_cmd, single_pursuer,
            )
            audit = dict(self._field_fusion.audit)
            self._last_camera_summary = {
                "sensor_mode": sensor_mode,
                "active": True,
                "auxiliary_only": True,
                "updated": bool(audit.get("camera_updated", False)),
                "correction_count": int(audit.get("vision_corrections", 0)),
            }
            self._last_lidar_scan_summary = {
                "sensor_mode": sensor_mode,
                "active": True,
                "primary_correction": True,
                "updated": bool(audit.get("lidar_updated", False)),
                "correction_count": int(audit.get("radar_corrections", 0)),
            }
            self._last_depth_summary = {"sensor_mode": sensor_mode, "auxiliary_only": True}
            return
        targets = [
            TargetMeasurement("goal", goal - e_pos, -e_world, confidence=1.0, visible=True, lidar_valid=False),
            TargetMeasurement("pursuer1", p_pos[0] - e_pos, p_world[0] - e_world, confidence=1.0, visible=True, lidar_valid=False),
            TargetMeasurement(
                "pursuer2",
                np.zeros(2, dtype=np.float32) if single_pursuer else p_pos[1] - e_pos,
                np.zeros(2, dtype=np.float32) if single_pursuer else p_world[1] - e_world,
                confidence=0.0 if single_pursuer else 1.0,
                visible=not single_pursuer,
                lidar_valid=False,
            ),
        ]
        camera_objects = [
            SyntheticCameraObject2D("goal", goal, marker_size=float(getattr(self.params, "hsv_marker_size", 0.18))),
            SyntheticCameraObject2D("pursuer1", p_pos[0], marker_size=float(getattr(self.params, "hsv_marker_size", 0.18))),
        ]
        if not single_pursuer:
            camera_objects.append(
                SyntheticCameraObject2D("pursuer2", p_pos[1], marker_size=float(getattr(self.params, "hsv_marker_size", 0.18)))
            )
        detections = self._synthetic_camera.detections(e_pos, float(psi_e), camera_objects)
        visible_count = 0
        depth_validity: Dict[str, bool] = {}
        for idx, name in enumerate(("goal", "pursuer1", "pursuer2")):
            det = detections.get(name, {})
            camera_visible = bool(det.get("visible", False))
            targets[idx].camera_valid = camera_visible
            targets[idx].visible = camera_visible
            targets[idx].confidence = float(det.get("confidence", 0.0))
            depth_validity[name] = depth_measurement_valid(
                float(det.get("range", float("inf"))),
                rgb_visible=camera_visible,
                range_min=float(getattr(self.params, "camera_depth_range_min", 0.20)),
                range_max=float(getattr(self.params, "camera_depth_range_max", 3.0)),
            )
            if camera_visible:
                bearing = float(det.get("bearing", 0.0))
                rng = float(det.get("range", 0.0))
                rel_body = np.array([math.cos(bearing) * rng, math.sin(bearing) * rng], dtype=np.float32)
                c = math.cos(float(psi_e))
                s = math.sin(float(psi_e))
                targets[idx].rel_pos_world = np.array(
                    [c * rel_body[0] + s * rel_body[1], -s * rel_body[0] + c * rel_body[1]],
                    dtype=np.float32,
                )
                visible_count += 1
        self._last_camera_summary = {
            "sensor_mode": sensor_mode,
            "visible_count": int(visible_count),
            "detections": detections,
        }
        self._last_depth_summary = {
            "range_min": float(getattr(self.params, "camera_depth_range_min", 0.20)),
            "range_max": float(getattr(self.params, "camera_depth_range_max", 3.0)),
            "valid": depth_validity,
        }
        lidar_active = sensor_mode_uses_lidar(sensor_mode)
        if lidar_active:
            scan_objects = [
                RaycastObject2D("goal", goal, radius=float(max(float(self.params.goal_r) * 0.5, 0.12)), reflectable=bool(getattr(self.params, "lidar_goal_reflector", True))),
                RaycastObject2D("pursuer1", p_pos[0], radius=float(getattr(self.params, "lidar_object_radius", 0.18)), reflectable=True),
            ]
            if not single_pursuer:
                scan_objects.append(
                    RaycastObject2D("pursuer2", p_pos[1], radius=float(getattr(self.params, "lidar_object_radius", 0.18)), reflectable=True)
                )
            scan = self._raycast_lidar.scan(e_pos, float(psi_e), scan_objects)
            hit_counts: Dict[str, int] = {}
            for idx, name in enumerate(("goal", "pursuer1", "pursuer2")):
                meas = self._raycast_lidar.measurement_for(scan, name)
                if meas is None:
                    targets[idx].lidar_valid = False
                    targets[idx].confidence *= 0.35
                    hit_counts[name] = 0
                    continue
                hit_counts[name] = int(meas["beam_count"])
                bearing = float(meas["bearing"])
                rng = float(meas["range"])
                rel_body = np.array([math.cos(bearing) * rng, math.sin(bearing) * rng], dtype=np.float32)
                c = math.cos(float(psi_e))
                s = math.sin(float(psi_e))
                targets[idx].rel_pos_world = np.array(
                    [c * rel_body[0] + s * rel_body[1], -s * rel_body[0] + c * rel_body[1]],
                    dtype=np.float32,
                )
                targets[idx].confidence = min(1.0, 0.55 + 0.05 * int(meas["beam_count"]))
                targets[idx].lidar_valid = True
                targets[idx].visible = bool(targets[idx].camera_valid or targets[idx].lidar_valid)
            self._last_lidar_scan_summary = {
                "sensor_mode": sensor_mode,
                "active": True,
                "num_beams": int(len(scan["ranges"])),
                "min_range": float(np.min(scan["ranges"])),
                "hit_counts": hit_counts,
            }
        else:
            self._last_lidar_scan_summary = {"sensor_mode": sensor_mode, "active": False, "hit_counts": {}}
        self.obs = self._obs_builder.build(
            targets,
            ego_psi=float(psi_e),
            measured_twist_body=self._mecanum_e_twist,
            prev_cmd_body=self._drive_e.prev_cmd,
            dt=float(self.params.policy_dt),
            camera_health=1.0,
            lidar_health=1.0 if lidar_active else 0.0,
        )

    def reset(self, seed: Optional[int] = None, options=None):
        _, info = super().reset(seed=seed, options=options)
        self._drive_e = self._make_drive_model()
        self._drive_p = [self._make_drive_model(), self._make_drive_model()]
        self._drive_e.reset(self._rng)
        for drive in self._drive_p:
            drive.reset(self._rng)
        self._obs_builder = self._make_obs_builder()
        self._obs_builder.reset(self._rng)
        self._raycast_lidar = self._make_raycast_lidar()
        self._synthetic_camera = self._make_synthetic_camera()
        self._synthetic_camera.reset(self._rng)
        self._field_fusion = self._make_field_fusion()
        self._last_lidar_scan_summary = {}
        self._last_camera_summary = {}
        self._last_depth_summary = {}
        self._multibase_hold_state = {}
        pn_seed = 0 if seed is None else int(seed)
        self._pn_rng = np.random.default_rng(pn_seed ^ 0x5A17C3D9)
        self._pn_trackers = [self._new_pn_tracker(), self._new_pn_tracker()]
        self._last_pursuer_guidance = [{}, {}]
        self._mecanum_e_twist[:] = 0.0
        self._mecanum_p_twist[:] = 0.0
        e_pos, psi_e, p_pos, psi_p = self._get_states()
        self._field_fusion.reset(e_pos, float(psi_e), p_pos)
        self._refresh_mecanum_obs(e_pos, psi_e, p_pos, psi_p)
        self._last_direction_angle = float(math.atan2(float(self.obs[2]), float(self.obs[3])))
        self._last_projected_action[:] = 0.0
        self._last_direction_delta = 0.0
        self._last_wz_delta = 0.0
        self._escape_side = 0
        self._escape_hold_steps = 0
        self._escape_side_flipped = False
        self._last_speed_budget = 1.0
        initial_risk, initial_ttc, _ = self._sensor_risk(self.obs)
        self._v3_risk_ema = float(initial_risk)
        self._v3_prev_risk_ema = float(initial_risk)
        self._v3_prev_ttc = float(np.clip(initial_ttc, 0.0, float(getattr(self.params, "v3_safety_ttc_clip_s", 6.0))))
        e0, _, _, _ = self._get_states()
        d0 = float(np.linalg.norm(e0 - np.asarray(self.params.goal_pos, dtype=np.float32)))
        self._v3_near_2m_latched = bool(d0 < 2.0)
        self._v3_near_1m_latched = bool(d0 < 1.0)
        self._v3_prev_sensor_dmin = float(self.prev_dmin)
        self._v4_intercept_active = False
        self._v4_intercept_start_d_goal = float(self.prev_d_goal)
        self._v4_intercept_cooldown = 0
        self._v4_intercept_clear_count = 0
        self._v3_prev_boundary_margin = float(self.params.bound_r - max(abs(float(e0[0])), abs(float(e0[1]))))
        self._v3_prev_policy_action = np.zeros(3, dtype=np.float32)
        info.update({"obs_contract": "mecanum_obs_v1", "action_contract": "twist_v1", "reward_mode": str(getattr(self.params, "reward_mode", "legacy"))})
        return self.obs.copy(), info

    def _sensor_risk(self, obs: np.ndarray) -> tuple[float, float, int]:
        p = self.params
        risks = []
        for index, offset in enumerate((7, 14), start=1):
            confidence = float(obs[offset + 5])
            age_norm = float(obs[offset + 6])
            if confidence < float(p.anti_capture_min_confidence) or age_norm > float(p.anti_capture_max_age_norm):
                continue
            distance = float(obs[offset]) * float(p.obs_range_scale)
            radial_rate = float(obs[offset + 1]) * float(p.obs_radial_rate_scale)
            closing = max(0.0, -radial_rate)
            ttc = 99.0 if closing <= 1e-5 else max(0.0, distance - float(p.capture_r)) / closing
            distance_den = max(1e-6, float(p.risk_distance_warn) - float(p.capture_r))
            distance_risk = float(np.clip((float(p.risk_distance_warn) - distance) / distance_den, 0.0, 1.0))
            ttc_den = max(1e-6, float(p.risk_ttc_warn) - float(p.risk_ttc_critical))
            ttc_risk = float(np.clip((float(p.risk_ttc_warn) - ttc) / ttc_den, 0.0, 1.0))
            risks.append((max(distance_risk, ttc_risk) * confidence, ttc, index))
        if not risks:
            return 0.0, 99.0, 0
        return max(risks, key=lambda item: item[0])

    def _project_evader_action(self, action: np.ndarray, risk: float, d_goal: float) -> np.ndarray:
        p = self.params
        raw = np.asarray(action, dtype=np.float32).reshape(3)
        if not bool(p.direction_control_enabled):
            return np.clip(raw, -1.0, 1.0)

        raw_xy = np.clip(raw[:2], -1.0, 1.0)
        norm = float(np.linalg.norm(raw_xy))
        desired_angle = self._last_direction_angle if norm < 1e-8 else float(math.atan2(float(raw_xy[1]), float(raw_xy[0])))
        approach_speed_scale, approach_turn_scale = goal_approach_profile(
            d_goal=float(d_goal),
            goal_r=float(p.goal_r),
            approach_radius=float(p.goal_approach_radius),
            min_speed_scale=float(p.goal_approach_min_speed_scale),
            turn_rate_scale=float(p.goal_approach_turn_rate_scale),
            risk=float(risk),
        )
        # Scene V6 PPO-authority contract: projection may only attenuate XY.
        # It must not rotate the policy vector, synthesize motion from zero, or
        # inflate a small command to the available speed budget.
        angle_delta = 0.0 if norm < 1e-8 else float(_wrap_pi(desired_angle - self._last_direction_angle))
        projected_angle = desired_angle
        self._escape_side_flipped = False

        if risk >= 0.65:
            speed_budget = float(p.high_risk_speed_budget)
        elif risk >= 0.25:
            speed_budget = float(p.moderate_risk_speed_budget)
        else:
            speed_budget = float(p.safe_speed_budget)
        speed_budget *= approach_speed_scale
        xy_scale = float(np.clip(speed_budget, 0.0, 1.0))
        target_wz = float(np.clip(raw[2], -1.0, 1.0))
        max_wz_delta = float(p.normalized_wz_slew_rate) * float(p.policy_dt)
        wz = float(np.clip(target_wz, float(self._last_projected_action[2]) - max_wz_delta, float(self._last_projected_action[2]) + max_wz_delta))
        projected_xy = attenuate_policy_xy(raw_xy, xy_scale)
        projected = np.array([projected_xy[0], projected_xy[1], wz], dtype=np.float32)
        self._last_direction_delta = abs(angle_delta)
        self._last_wz_delta = abs(wz - float(self._last_projected_action[2]))
        self._last_direction_angle = projected_angle
        self._last_projected_action = projected.copy()
        self._last_speed_budget = xy_scale
        return projected

    def _heading_assist(self, composed_action: np.ndarray) -> tuple[np.ndarray, Dict[str, float]]:
        """Apply a weak, sensor-only heading correction after expert composition.

        This is the common outer layer for BOTH model1 and model2:
          model1: policy -> heading assist -> projection/drive
          model2: multibase + policy residual -> heading assist -> projection/drive

        The controller only uses the goal block from the 29D mecanum observation:
          [range, radial, sin(bearing), cos(bearing), bearing_rate, confidence, age].
        When the goal measurement is stale/low-confidence, no heading correction is applied.
        """
        p = self.params
        raw = np.asarray(composed_action, dtype=np.float32).reshape(3).copy()
        detail = {
            "heading_enabled": float(bool(getattr(p, "heading_enabled", True))),
            "heading_valid": 0.0,
            "heading_bearing_rad": 0.0,
            "heading_bearing_rate": 0.0,
            "heading_confidence": 0.0,
            "heading_age_s": 999.0,
            "heading_wz_policy_norm": float(raw[2]),
            "heading_wz_head_norm": 0.0,
            "heading_wz_blended_norm": float(raw[2]),
            "heading_alpha": float(getattr(p, "heading_alpha", 0.15)),
            "goal_fov_keeper_active": 0.0,
            "goal_fov_keeper_strength": 0.0,
            "goal_fov_keeper_wz_norm": 0.0,
        }
        if not bool(getattr(p, "heading_enabled", True)) or self.obs.size != 29:
            return raw, detail

        goal_sin = float(self.obs[2])
        goal_cos = float(self.obs[3])
        bearing = math.atan2(goal_sin, goal_cos)
        bearing_rate = float(self.obs[4]) * float(getattr(p, "obs_bearing_rate_scale", 2.0))
        confidence = float(np.clip(self.obs[5], 0.0, 1.0))
        age_s = float(max(0.0, self.obs[6])) * float(getattr(p, "obs_max_measurement_age", 1.0))

        detail.update({
            "heading_bearing_rad": bearing,
            "heading_bearing_rate": bearing_rate,
            "heading_confidence": confidence,
            "heading_age_s": age_s,
        })

        # Keep the goal observable without touching vx/vy.  This remains active
        # on a fresh Field-Fusion prediction (confidence >= 0.20) so a target
        # that is about to leave the 120 deg FOV can be brought back first.
        keeper_enabled = bool(getattr(p, "goal_fov_keeper_enabled", True))
        keeper_min_conf = float(getattr(p, "goal_fov_keeper_min_conf", 0.20))
        keeper_max_age = float(getattr(p, "goal_fov_keeper_max_age_s", 1.00))
        if keeper_enabled and confidence >= keeper_min_conf and age_s <= keeper_max_age:
            start = math.radians(float(getattr(p, "goal_fov_keeper_start_deg", 50.0)))
            full = max(start + 1e-6, math.radians(float(getattr(p, "goal_fov_keeper_full_deg", 60.0))))
            abs_bearing = abs(bearing)
            strength = float(np.clip((abs_bearing - start) / (full - start), 0.0, 1.0))
            if strength > 0.0:
                keeper_err = math.copysign(max(0.0, abs_bearing - start), bearing)
                keeper_wz_max = max(1e-6, float(getattr(p, "goal_fov_keeper_wz_max", 0.30)))
                sign = float(getattr(p, "heading_sign", -1.0))
                keeper_wz_phys = sign * float(getattr(p, "goal_fov_keeper_kp", 0.80)) * keeper_err
                keeper_wz_norm = float(np.clip(keeper_wz_phys / keeper_wz_max, -1.0, 1.0))
                raw[2] = float(np.clip((1.0 - strength) * float(raw[2]) + strength * keeper_wz_norm, -1.0, 1.0))
                detail["goal_fov_keeper_active"] = 1.0
                detail["goal_fov_keeper_strength"] = strength
                detail["goal_fov_keeper_wz_norm"] = keeper_wz_norm

        valid = confidence >= float(getattr(p, "heading_conf_min", 0.40)) and age_s <= float(getattr(p, "heading_age_max_s", 0.25))
        if not valid:
            return raw, detail
        detail["heading_valid"] = 1.0

        deadband = math.radians(float(getattr(p, "heading_deadband_deg", 4.0)))
        err = 0.0 if abs(bearing) <= deadband else bearing
        wz_max = max(1e-6, float(getattr(p, "mecanum_wz_max", 0.35)))
        sign = float(getattr(p, "heading_sign", -1.0))
        wz_head_phys = sign * (
            float(getattr(p, "heading_kp", 0.30)) * err
            + float(getattr(p, "heading_kd", 0.05)) * bearing_rate
        )
        wz_head_phys = float(np.clip(wz_head_phys, -wz_max, wz_max))
        wz_head_norm = float(np.clip(wz_head_phys / wz_max, -1.0, 1.0))
        alpha = float(np.clip(float(getattr(p, "heading_alpha", 0.15)), 0.0, 1.0))
        blended = float(np.clip((1.0 - alpha) * float(raw[2]) + alpha * wz_head_norm, -1.0, 1.0))
        raw[2] = blended
        detail["heading_wz_head_norm"] = wz_head_norm
        detail["heading_wz_blended_norm"] = blended
        return raw, detail

    def _apply_model2_boundary_component(
        self,
        base: np.ndarray,
        actions: Dict[str, np.ndarray],
        weights: Dict[str, float],
    ) -> np.ndarray:
        """Add a Field-Fusion-only inward velocity close to a square boundary."""
        p = self.params
        boundary_action = np.zeros(3, dtype=np.float32)
        margin_est = float("inf")
        activation = 0.0
        if bool(getattr(p, "model2_boundary_enabled", True)):
            ego_est = np.asarray(self._field_fusion.ego_est, dtype=np.float32)
            bound_r = max(1e-6, float(getattr(p, "bound_r", 24.0)))
            margins = bound_r - np.abs(ego_est)
            margin_est = float(np.min(margins))
            warning_m = max(1e-6, float(getattr(p, "model2_boundary_warning_m", 1.20)))
            critical_m = min(warning_m - 1e-6, max(0.0, float(getattr(p, "model2_boundary_critical_m", 0.40))))
            activation = float(np.clip((warning_m - margin_est) / max(1e-6, warning_m - critical_m), 0.0, 1.0))
            if activation > 0.0:
                inward_world = np.zeros(2, dtype=np.float32)
                for axis in range(2):
                    axis_activation = float(np.clip((warning_m - float(margins[axis])) / max(1e-6, warning_m - critical_m), 0.0, 1.0))
                    if axis_activation > 0.0:
                        inward_world[axis] = -math.copysign(axis_activation, float(ego_est[axis]))
                inward_norm = float(np.linalg.norm(inward_world))
                if inward_norm > 1e-6:
                    inward_world /= inward_norm
                    inward_body = MecanumDriveModel.world_to_body(inward_world, float(self._field_fusion.yaw_est))
                    speed = float(getattr(p, "model2_boundary_max_speed_mps", 0.12))
                    vx_max = max(1e-6, float(getattr(p, "mecanum_vx_max", 0.12)))
                    vy_max = max(1e-6, float(getattr(p, "mecanum_vy_max", 0.08)))
                    boundary_action[:2] = np.asarray([
                        float(np.clip(inward_body[0] * speed / vx_max, -1.0, 1.0)),
                        float(np.clip(inward_body[1] * speed / vy_max, -1.0, 1.0)),
                    ], dtype=np.float32)

        combined = np.asarray(base, dtype=np.float32).copy()
        # Near the critical band, boundary safety has priority over the
        # outward Base request. A pure additive term would only cancel the
        # command, leaving momentum to carry the chassis through the wall.
        combined[:2] = np.clip(
            (1.0 - activation) * combined[:2] + activation * boundary_action[:2],
            -1.0,
            1.0,
        )
        actions["boundary"] = boundary_action.copy()
        actions["combined"] = combined.copy()
        weights["boundary"] = float(activation)
        weights["boundary_strength"] = float(activation)
        weights["boundary_margin_est"] = float(margin_est)
        return combined

    def _model2_base_action(self) -> np.ndarray:
        p = self.params
        if str(getattr(p, "guidance_base", "multibase")).lower() == "direct_goal_truth":
            e_pos, psi_e, _, _ = self._get_states()
            goal = np.asarray(getattr(p, "goal_pos", (0.0, 0.0)), dtype=np.float32)
            rel = goal - np.asarray(e_pos, dtype=np.float32)
            dist = max(1e-6, float(np.linalg.norm(rel)))
            body_unit = MecanumDriveModel.world_to_body(rel / dist, float(psi_e))
            vx_max = max(1e-6, float(getattr(p, "mecanum_vx_max", 0.12)))
            vy_max = max(1e-6, float(getattr(p, "mecanum_vy_max", 0.08)))
            base = np.asarray([float(np.clip(body_unit[0], -1.0, 1.0)), float(np.clip(body_unit[1] * vx_max / vy_max, -1.0, 1.0)), 0.0], dtype=np.float32)
            self._last_multibase_actions = {"direct_goal_truth": base.copy()}
            self._last_multibase_weights = {"direct_goal_truth": 1.0}
            return base

        base, actions, weights = sensoronly_multibase_action(
            self.obs,
            base_goal_w=float(getattr(p, "base_goal_w", 1.15)),
            base_avoid_w=float(getattr(p, "base_avoid_w", 1.30)),
            base_gap_w=float(getattr(p, "base_gap_w", 0.65)),
            base_heading_gain=float(getattr(p, "base_heading_gain", 1.25)),
            danger_range_norm=float(getattr(p, "base_safe_radius", 2.8))
            / max(1e-6, float(getattr(p, "obs_range_scale", p.obs_scale))),
            variant=str(getattr(p, "guidance_base", "multibase")),
            hold_state=self._multibase_hold_state,
        )

        # Terminal convergence is independent of Multibase confidence, gap,
        # and heading terms. It uses Field-Fusion estimates only, so it does
        # not leak simulator truth into the deployable control path.
        near_goal_radius = max(0.0, float(getattr(p, "model2_near_goal_direct_radius_m", 1.0)))
        use_near_goal_direct = False
        if bool(getattr(p, "model2_near_goal_direct_enabled", True)) and near_goal_radius > 0.0:
            goal = np.asarray(getattr(p, "goal_pos", (0.0, 0.0)), dtype=np.float32)
            ego_est = np.asarray(self._field_fusion.ego_est, dtype=np.float32)
            yaw_est = float(self._field_fusion.yaw_est)
            rel_est = goal - ego_est
            d_goal_est = float(np.linalg.norm(rel_est))
            if d_goal_est <= near_goal_radius:
                unit_body = MecanumDriveModel.world_to_body(rel_est / max(1e-6, d_goal_est), yaw_est)
                v_ref = float(np.clip(
                    float(getattr(p, "model2_near_goal_direct_speed_gain", 0.10)) * d_goal_est,
                    float(getattr(p, "model2_near_goal_direct_min_speed_mps", 0.03)),
                    float(getattr(p, "model2_near_goal_direct_max_speed_mps", 0.06)),
                ))
                vx_max = max(1e-6, float(getattr(p, "mecanum_vx_max", 0.12)))
                vy_max = max(1e-6, float(getattr(p, "mecanum_vy_max", 0.08)))
                base = np.asarray([
                    float(np.clip(unit_body[0] * v_ref / vx_max, -1.0, 1.0)),
                    float(np.clip(unit_body[1] * v_ref / vy_max, -1.0, 1.0)),
                    0.0,
                ], dtype=np.float32)
                actions = {"near_goal_direct": base.copy(), "combined": base.copy()}
                weights = {"near_goal_direct": 1.0, "near_goal_d_est": d_goal_est, "near_goal_v_ref": v_ref}
                use_near_goal_direct = True

        if not use_near_goal_direct:
            # Convert the unit bearing vector into the anisotropic command space.
            lateral_gain = max(1e-6, float(getattr(p, "mecanum_vx_max", 0.12))) / max(1e-6, float(getattr(p, "mecanum_vy_max", 0.08)))
            base = np.asarray(base, dtype=np.float32).copy()
            base[1] = float(np.clip(base[1] * lateral_gain, -1.0, 1.0))
            actions["combined"] = base.copy()
            weights["lateral_action_gain"] = float(lateral_gain)

        base = self._apply_model2_boundary_component(base, actions, weights)
        self._last_multibase_actions = actions
        self._last_multibase_weights = weights
        return base

    def _global_pure_pursuit_action(self, k: int, e_pos, p_pos, psi_pk: float) -> np.ndarray:
        rel = e_pos - p_pos[k]
        dist = max(1e-6, float(np.linalg.norm(rel)))
        body = MecanumDriveModel.world_to_body(rel / dist, psi_pk)
        desired_heading = math.atan2(-float(rel[1]), float(rel[0]))
        heading_err = _wrap_pi(desired_heading - float(psi_pk))
        speed_scale = float(self.difficulty) * float(getattr(self.params, "pursuer_speed_ratio", 1.00))
        return np.array([
            float(np.clip(body[0] * speed_scale, -1.0, 1.0)),
            float(np.clip(body[1] * speed_scale, -1.0, 1.0)),
            float(np.clip(heading_err / math.pi, -1.0, 1.0)),
        ], dtype=np.float32)

    def _sensor_pn_action(
        self,
        k: int,
        e_pos: np.ndarray,
        psi_e: float,
        p_pos: np.ndarray,
        psi_p: np.ndarray,
    ) -> np.ndarray:
        p = self.params
        tracker = self._pn_trackers[k]
        dt = float(p.physics_dt)
        tracker["sample_elapsed"] = float(tracker["sample_elapsed"]) + dt
        tracker["measurement_age"] = float(tracker["measurement_age"]) + dt

        rel = np.asarray(e_pos, dtype=np.float32) - np.asarray(p_pos[k], dtype=np.float32)
        dist_true = max(1e-6, float(np.linalg.norm(rel)))
        los_true = math.atan2(-float(rel[1]), float(rel[0]))
        bearing_true = float(_wrap_pi(los_true - float(psi_p[k])))
        evader_world = MecanumDriveModel.body_to_world(self._mecanum_e_twist, float(psi_e))[:2]
        pursuer_world = MecanumDriveModel.body_to_world(self._mecanum_p_twist[k], float(psi_p[k]))[:2]
        rel_vel = np.asarray(evader_world, dtype=np.float32) - np.asarray(pursuer_world, dtype=np.float32)
        radial_rate_true = float(np.dot(rel, rel_vel) / dist_true)
        los_rate_true = float((rel[1] * rel_vel[0] - rel[0] * rel_vel[1]) / (dist_true * dist_true))

        sampled = False
        visible = False
        sample_period = 1.0 / max(1e-6, float(p.pursuer_sensor_hz))
        if float(tracker["sample_elapsed"]) >= sample_period:
            time_since_valid = float(tracker["measurement_age"])
            tracker["sample_elapsed"] = 0.0
            sampled = True
            if time_since_valid > float(p.pursuer_sensor_reacquire_timeout):
                tracker["acquired"] = False
            camera_visible = bool(
                float(p.pursuer_sensor_range_min) <= dist_true <= float(p.pursuer_sensor_rgb_range)
                and abs(bearing_true) <= 0.5 * math.radians(float(p.pursuer_sensor_fov_deg))
                and self._pn_rng.random() >= float(p.pursuer_sensor_dropout)
            )
            if camera_visible:
                tracker["acquired"] = True
            lidar_visible = bool(
                bool(p.pursuer_sensor_lidar_track)
                and bool(tracker["acquired"])
                and float(p.pursuer_sensor_range_min) <= dist_true <= float(p.pursuer_sensor_range_max)
                and self._pn_rng.random() >= float(p.pursuer_sensor_dropout)
            )
            visible = bool(camera_visible or lidar_visible)
            if visible:
                range_meas = max(
                    float(p.pursuer_sensor_range_min),
                    dist_true + float(self._pn_rng.normal(0.0, float(p.pursuer_sensor_range_noise))),
                )
                bearing_meas = float(_wrap_pi(
                    bearing_true
                    + float(self._pn_rng.normal(0.0, math.radians(float(p.pursuer_sensor_bearing_noise_deg))))
                ))
                los_meas = float(_wrap_pi(float(psi_p[k]) + bearing_meas))
                previous_range = tracker["last_range"]
                previous_los = tracker["last_los"]
                derivative_dt = max(sample_period, time_since_valid)
                radial_raw = radial_rate_true if previous_range is None else (range_meas - float(previous_range)) / derivative_dt
                los_raw = los_rate_true if previous_los is None else _wrap_pi(los_meas - float(previous_los)) / derivative_dt
                alpha = float(np.clip(float(p.pursuer_sensor_los_alpha), 0.0, 1.0))
                tracker["radial_rate"] = alpha * radial_raw + (1.0 - alpha) * float(tracker["radial_rate"])
                tracker["los_rate"] = alpha * los_raw + (1.0 - alpha) * float(tracker["los_rate"])
                tracker["last_range"] = float(range_meas)
                tracker["last_los"] = float(los_meas)
                tracker["range"] = float(range_meas)
                tracker["bearing"] = float(bearing_meas)
                tracker["measurement_age"] = 0.0
                tracker["valid"] = True

        stale = float(tracker["measurement_age"]) > float(p.pursuer_sensor_stale_timeout)
        valid = bool(tracker["valid"]) and not stale
        speed_scale = float(self.difficulty) * float(getattr(p, "pursuer_speed_ratio", 1.00))
        closing_speed = max(0.0, -float(tracker["radial_rate"]))
        commanded_speed = max(1e-3, float(p.mecanum_vx_max) * max(0.0, speed_scale))
        lateral_accel = float(p.pursuer_pn_gain) * closing_speed * float(tracker["los_rate"])
        turn_rate = lateral_accel / commanded_speed
        if valid:
            action = np.array([
                float(np.clip(speed_scale, 0.0, 1.0)),
                0.0,
                float(np.clip(turn_rate / max(1e-6, float(p.mecanum_wz_max)), -1.0, 1.0)),
            ], dtype=np.float32)
        else:
            action = np.zeros(3, dtype=np.float32)

        self._last_pursuer_guidance[k] = {
            "sampled": sampled,
            "visible": visible,
            "camera_visible": bool(camera_visible) if sampled else False,
            "lidar_visible": bool(lidar_visible) if sampled else False,
            "acquired": bool(tracker["acquired"]),
            "valid": valid,
            "stale": stale,
            "measurement_age": float(tracker["measurement_age"]),
            "range_true": dist_true,
            "range_meas": float(tracker["range"]),
            "range_error": float(tracker["range"]) - dist_true,
            "bearing_true": bearing_true,
            "bearing_meas": float(tracker["bearing"]),
            "bearing_error": _wrap_pi(float(tracker["bearing"]) - bearing_true),
            "radial_rate_true": radial_rate_true,
            "radial_rate_meas": float(tracker["radial_rate"]),
            "radial_rate_error": float(tracker["radial_rate"]) - radial_rate_true,
            "los_rate_true": los_rate_true,
            "los_rate_meas": float(tracker["los_rate"]),
            "los_rate_error": float(tracker["los_rate"]) - los_rate_true,
            "closing_speed_meas": closing_speed,
            "lateral_accel_cmd": lateral_accel,
            "turn_rate_cmd": turn_rate,
            "cmd_vx_norm": float(action[0]),
            "cmd_vy_norm": float(action[1]),
            "cmd_wz_norm": float(action[2]),
        }
        return action

    def _pursuer_action(self, k: int, e_pos, psi_e: float, p_pos, psi_p) -> np.ndarray:
        mode = str(getattr(self.params, "pursuer_guidance_mode", "global_pure_pursuit")).lower()
        if mode == "sensor_pn":
            return self._sensor_pn_action(k, e_pos, psi_e, p_pos, psi_p)
        if mode != "global_pure_pursuit":
            raise ValueError(f"unsupported pursuer_guidance_mode={mode!r}")
        action = self._global_pure_pursuit_action(k, e_pos, p_pos, float(psi_p[k]))
        self._last_pursuer_guidance[k] = {
            "sampled": False,
            "visible": True,
            "valid": True,
            "stale": False,
            "measurement_age": 0.0,
            "cmd_vx_norm": float(action[0]),
            "cmd_vy_norm": float(action[1]),
            "cmd_wz_norm": float(action[2]),
        }
        return action

    def _compose_evader_action(self, policy_action: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (base_action, composed_action) using the exact runtime blend."""
        policy_action = np.asarray(policy_action, dtype=np.float32).reshape(3)
        if self.mode == "model2":
            base_action = self._model2_base_action()
            base_beta = float(getattr(self.params, "base_beta", 1.0))
            policy_scale = float(getattr(self.params, "policy_scale", getattr(self.params, "res_scale", 1.0)))
            composed_action = np.clip(base_beta * base_action + policy_scale * policy_action, -1.0, 1.0)
        else:
            base_action = np.zeros(3, dtype=np.float32)
            composed_action = policy_action.copy()
        return base_action.astype(np.float32), composed_action.astype(np.float32)

    def step(self, action):
        p = self.params
        self._step_count += 1

        policy_action = np.asarray(action, dtype=np.float32).reshape(-1)
        if policy_action.size < 3:
            policy_action = np.pad(policy_action, (0, 3 - policy_action.size), constant_values=0.0)
        policy_action = np.clip(policy_action[:3], -1.0, 1.0)

        e_pos, psi_e, p_pos, psi_p = self._get_states()
        if str(getattr(p, "action_frame", "body")).lower() in ("goal", "hybrid"):
            # Goal-frame policy: [u_goal, u_cross, u_wz].  Convert the planar
            # vector from goal-aligned coordinates into the current body frame;
            # all projection, heading, and actuator dynamics remain unchanged.
            g = np.asarray(p.goal_pos, dtype=np.float32) - np.asarray(e_pos, dtype=np.float32)
            goal_bearing = float(_wrap_pi(math.atan2(float(g[1]), float(g[0])) - float(psi_e)))
            if str(getattr(p, "action_frame", "body")).lower() == "hybrid":
                dvecs = [np.asarray(pp, dtype=np.float32) - np.asarray(e_pos, dtype=np.float32) for pp in p_pos]
                threat = dvecs[0] if self._single_pursuer_enabled() else min(dvecs, key=lambda x: float(np.linalg.norm(x)))
                th_ang = float(_wrap_pi(math.atan2(float(threat[1]), float(threat[0])) - float(psi_e)))
                dmin_now = float(np.linalg.norm(threat))
                gate = float(np.clip((1.80 - dmin_now) / 0.30, 0.0, 1.0))
                # Blend the two *cross axes* in body coordinates.  Keep the
                # threat tangent in the same half-plane as goal-left so the
                # sign of u_cross never flips when danger begins.
                goal_axis = np.asarray([math.cos(goal_bearing), math.sin(goal_bearing)], dtype=np.float32)
                goal_cross = np.asarray([-math.sin(goal_bearing), math.cos(goal_bearing)], dtype=np.float32)
                threat_cross = np.asarray([-math.sin(th_ang), math.cos(th_ang)], dtype=np.float32)
                if float(np.dot(threat_cross, goal_cross)) < 0.0:
                    threat_cross = -threat_cross
                cross_axis = (1.0 - gate) * goal_cross + gate * threat_cross
                n = float(np.linalg.norm(cross_axis))
                if n < 0.20:
                    cross_axis = goal_cross
                else:
                    cross_axis = cross_axis / n
                ug, uc = float(policy_action[0]), float(policy_action[1])
                policy_action[:2] = ug * goal_axis + uc * cross_axis
            else:
                cg, sg = math.cos(goal_bearing), math.sin(goal_bearing)
                ug, uc = float(policy_action[0]), float(policy_action[1])
                policy_action[:2] = np.asarray([ug * cg - uc * sg, ug * sg + uc * cg], dtype=np.float32)
        pre_action_risk, _, _ = self._sensor_risk(self.obs)
        pre_action_d_goal = float(np.linalg.norm(e_pos - np.asarray(p.goal_pos, dtype=np.float32)))
        base_action, composed_action = self._compose_evader_action(policy_action)

        # V3/V2 validated action chain: composition -> projection -> post-heading(wz only) -> drive.
        projected_action = self._project_evader_action(composed_action, pre_action_risk, pre_action_d_goal)
        evader_action, heading_info = self._heading_assist(projected_action)
        if not np.array_equal(evader_action[:2], projected_action[:2]):
            raise RuntimeError("post-projection heading modified vx/vy")

        n_sub = max(1, int(round(float(p.policy_dt) / max(1e-6, float(p.physics_dt)))))
        for _ in range(n_sub):
            e_pos_now, psi_e_now, p_pos_now, psi_p_now = self._get_states()
            e_out = self._drive_e.step(evader_action)
            self._mecanum_e_twist = e_out["real_twist"]
            self._set_car_body_twist(self.evader, float(psi_e_now), self._mecanum_e_twist)

            for k, car in enumerate([self.p1, self.p2]):
                if k == 1 and self._single_pursuer_enabled():
                    self._mecanum_p_twist[k] = 0.0
                    self._set_car_body_twist(car, float(psi_p_now[k]), self._mecanum_p_twist[k])
                    continue
                pa = self._pursuer_action(k, e_pos_now, float(psi_e_now), p_pos_now, psi_p_now)
                pout = self._drive_p[k].step(pa)
                self._mecanum_p_twist[k] = pout["real_twist"]
                self._set_car_body_twist(car, float(psi_p_now[k]), self._mecanum_p_twist[k])
            self.world.step(render=self.render)

        e_pos, psi_e, p_pos, psi_p = self._get_states()
        goal = np.array(p.goal_pos, dtype=np.float32)
        d_goal = float(np.linalg.norm(e_pos - goal))
        d1 = float(np.linalg.norm(e_pos - p_pos[0]))
        d2 = float(np.linalg.norm(e_pos - p_pos[1]))
        single_pursuer = self._single_pursuer_enabled()
        dmin = d1 if single_pursuer else min(d1, d2)

        done_goal = bool(d_goal <= p.goal_r)
        done_caught = bool(d1 <= p.capture_r) if single_pursuer else bool(
            (d1 <= p.capture_r) or (d2 <= p.capture_r)
        )
        if bool(getattr(p, "m1_brick_scene", False)):
            done_oob = bool(max(abs(float(e_pos[0])), abs(float(e_pos[1]))) > float(p.bound_r))
        else:
            done_oob = bool(float(np.linalg.norm(e_pos)) > p.bound_r)

        self._update_obs(e_pos, psi_e, p_pos, psi_p, d_goal, d1, d2)
        legacy_los_g = np.asarray(self.los_g, dtype=np.float32)
        self._refresh_mecanum_obs(e_pos, psi_e, p_pos, psi_p)

        sensor_dmin = float("nan")
        sensor_radial_rate = 0.0
        sensor_confidence = 0.0
        sensor_warning = 0.0
        sensor_closing_norm = 0.0
        sensor_escape_norm = 0.0
        sensor_ttc = 99.0
        sensor_risk = 0.0
        sensor_threat_index = 0
        sensor_threat_bearing_sin = 0.0
        if self.obs.size == 29:
            measured_threats = []
            for index, offset in enumerate((7, 14), start=1):
                confidence = float(self.obs[offset + 5])
                age_norm = float(self.obs[offset + 6])
                if (
                    confidence >= float(p.anti_capture_min_confidence)
                    and age_norm <= float(p.anti_capture_max_age_norm)
                ):
                    measured_threats.append(
                        (
                            float(self.obs[offset]) * float(p.obs_range_scale),
                            float(self.obs[offset + 1]) * float(p.obs_radial_rate_scale),
                            confidence,
                            index,
                            float(self.obs[offset + 2]),
                        )
                    )
            if measured_threats:
                sensor_dmin, sensor_radial_rate, sensor_confidence, sensor_threat_index, sensor_threat_bearing_sin = min(
                    measured_threats, key=lambda item: item[0]
                )
                warning_margin = max(0.0, float(p.anti_capture_warning_margin))
                if warning_margin > 0.0:
                    sensor_warning = float(
                        np.clip(
                            (float(p.capture_r) + warning_margin - sensor_dmin) / warning_margin,
                            0.0,
                            1.0,
                        )
                    )
                speed_scale = max(1e-6, float(p.anti_capture_speed_scale))
                sensor_closing_norm = float(np.clip(-sensor_radial_rate / speed_scale, 0.0, 1.0))
                sensor_escape_norm = float(np.clip(sensor_radial_rate / speed_scale, 0.0, 1.0))
                closing_speed = max(0.0, -sensor_radial_rate)
                sensor_ttc = 99.0 if closing_speed <= 1e-5 else max(0.0, sensor_dmin - float(p.capture_r)) / closing_speed
                distance_den = max(1e-6, float(p.risk_distance_warn) - float(p.capture_r))
                distance_risk = float(np.clip((float(p.risk_distance_warn) - sensor_dmin) / distance_den, 0.0, 1.0))
                ttc_den = max(1e-6, float(p.risk_ttc_warn) - float(p.risk_ttc_critical))
                ttc_risk = float(np.clip((float(p.risk_ttc_warn) - sensor_ttc) / ttc_den, 0.0, 1.0))
                sensor_risk = max(distance_risk, ttc_risk) * sensor_confidence
                sensor_warning = max(sensor_warning, sensor_risk)

        reward_mode = str(getattr(p, "reward_mode", "legacy")).lower()
        if reward_mode in ("m1_v3_potential", "m1_v4_delta", "m1_v4_formal", "m1_v5_balanced") and self.mode != "model1":
            raise RuntimeError(f"{reward_mode} reward is only valid for mode=model1")

        if reward_mode == "m1_v5_balanced":
            prev_risk_ema = float(self._v3_risk_ema)
            risk_ema_now = ema(prev_risk_ema, float(sensor_risk), float(getattr(p, "v3_risk_ema_alpha", 0.25)))
            boundary_margin = float(p.bound_r - max(abs(float(e_pos[0])), abs(float(e_pos[1]))))
            crossed_2m = bool((not self._v3_near_2m_latched) and d_goal < 2.0)
            crossed_1m = bool((not self._v3_near_1m_latched) and d_goal < 1.0)
            self._v3_near_2m_latched = bool(self._v3_near_2m_latched or crossed_2m)
            self._v3_near_1m_latched = bool(self._v3_near_1m_latched or crossed_1m)
            cfg = V5RewardConfig(
                goal_progress_per_m=float(getattr(p, "v5_goal_progress_per_m", 250.0)),
                risk_cost_w=float(getattr(p, "v5_risk_cost_w", 120.0)),
                boundary_cost_w=float(getattr(p, "v5_boundary_cost_w", 120.0)),
                boundary_warning_m=float(getattr(p, "v3_boundary_warning_m", 1.20)),
                boundary_critical_m=float(getattr(p, "v3_boundary_critical_m", 0.40)),
                near_goal_2m_bonus=float(getattr(p, "v3_near_goal_2m_bonus", 50.0)),
                near_goal_1m_bonus=float(getattr(p, "v3_near_goal_1m_bonus", 100.0)),
                step_cost=float(getattr(p, "v5_step_cost", 0.01)),
                control_cost_w=float(getattr(p, "v5_control_cost_w", 0.005)),
                action_delta_w=float(getattr(p, "v5_action_delta_w", 0.005)),
            )
            reward_parts = compute_v5_reward_components(
                prev_d_goal=float(self.prev_d_goal), d_goal=float(d_goal),
                prev_risk_ema=prev_risk_ema, risk_ema=risk_ema_now,
                prev_boundary_margin=float(self._v3_prev_boundary_margin),
                boundary_margin=boundary_margin, action=policy_action,
                prev_action=self._v3_prev_policy_action,
                crossed_2m=crossed_2m, crossed_1m=crossed_1m, cfg=cfg,
            )
            reward_parts.update({
                "reward_goal_terminal": 0.0, "reward_caught_terminal": 0.0,
                "reward_oob_terminal": 0.0, "reward_timeout_terminal": 0.0,
            })
            reward = sum(
                float(v) for k, v in reward_parts.items()
                if k.startswith("reward_")
                and k not in ("reward_v5_risk_state", "reward_v5_boundary_state")
            )
            if done_oob:
                reward_parts["reward_oob_terminal"] = -float(p.R_OOB)
                reward += reward_parts["reward_oob_terminal"]
            elif done_goal:
                reward_parts["reward_goal_terminal"] = float(p.R_GOAL)
                reward += reward_parts["reward_goal_terminal"]
            elif done_caught:
                reward_parts["reward_caught_terminal"] = -float(p.R_CAUGHT)
                reward += reward_parts["reward_caught_terminal"]
            self._v3_prev_risk_ema = prev_risk_ema
            self._v3_risk_ema = risk_ema_now
            self._v3_prev_boundary_margin = boundary_margin
            self._v3_prev_policy_action = policy_action.copy()
        elif reward_mode == "m1_v4_formal":
            prev_risk_ema = float(self._v3_risk_ema)
            risk_ema_now = ema(prev_risk_ema, float(sensor_risk), float(getattr(p, "v3_risk_ema_alpha", 0.20)))
            ttc_now = float(np.clip(sensor_ttc, 0.0, 6.0))
            dmin_used = float(sensor_dmin) if np.isfinite(sensor_dmin) else float(dmin)
            boundary_margin = float(p.bound_r - max(abs(float(e_pos[0])), abs(float(e_pos[1]))))
            crossed_2m = bool((not self._v3_near_2m_latched) and d_goal < 2.0)
            crossed_1m = bool((not self._v3_near_1m_latched) and d_goal < 1.0)
            self._v3_near_2m_latched = bool(self._v3_near_2m_latched or crossed_2m)
            self._v3_near_1m_latched = bool(self._v3_near_1m_latched or crossed_1m)
            cfg = V4FormalRewardConfig(
                progress_w=float(getattr(p, "v4_formal_progress_w", 1.20)),
                progress_norm_m=float(getattr(p, "v4_formal_progress_norm_m", 0.006)),
                safety_dmin_w=float(getattr(p, "v4_formal_safety_dmin_w", 0.0)),
                safety_ttc_w=float(getattr(p, "v4_formal_safety_ttc_w", 0.0)),
                safety_risk_w=float(getattr(p, "v4_formal_safety_risk_w", 0.0)),
                safety_distance_norm_m=float(getattr(p, "v4_formal_safety_distance_norm_m", 0.10)),
                risk_gate_low=float(getattr(p, "v3_risk_gate_low", 0.30)),
                risk_gate_high=float(getattr(p, "v3_risk_gate_high", 0.60)),
                boundary_warning_m=float(getattr(p, "v3_boundary_warning_m", 1.20)),
                boundary_critical_m=float(getattr(p, "v3_boundary_critical_m", 0.40)),
                boundary_w=float(getattr(p, "v4_formal_boundary_w", 0.0)),
                boundary_critical_occupancy=float(getattr(p, "v4_formal_boundary_critical_occupancy", 0.0)),
                near_goal_2m_bonus=float(getattr(p, "v3_near_goal_2m_bonus", 50.0)),
                near_goal_1m_bonus=float(getattr(p, "v3_near_goal_1m_bonus", 100.0)),
                step_cost=float(getattr(p, "v4_formal_step_cost", 0.05)),
                control_cost_w=float(getattr(p, "v3_control_cost_w", 0.01)),
                action_delta_w=float(getattr(p, "v3_action_delta_w", 0.01)),
            )
            reward_parts = compute_v4_formal_reward_components(
                prev_d_goal=float(self.prev_d_goal), d_goal=float(d_goal),
                prev_dmin=float(self._v3_prev_sensor_dmin), dmin=dmin_used,
                prev_ttc=float(self._v3_prev_ttc), ttc=ttc_now,
                prev_risk_ema=prev_risk_ema, risk_ema=risk_ema_now,
                boundary_margin=boundary_margin, action=policy_action,
                prev_action=self._v3_prev_policy_action,
                crossed_2m=crossed_2m, crossed_1m=crossed_1m, cfg=cfg,
            )
            if self._v4_intercept_cooldown > 0:
                self._v4_intercept_cooldown -= 1
            enter_risk = float(getattr(p, "v4_formal_intercept_enter_risk", 0.65))
            clear_risk = float(getattr(p, "v4_formal_intercept_clear_risk", 0.30))
            max_regress = float(getattr(p, "v4_formal_intercept_max_goal_regress_m", 0.35))
            clear_bonus = 0.0
            if (not self._v4_intercept_active) and self._v4_intercept_cooldown <= 0 and risk_ema_now >= enter_risk:
                self._v4_intercept_active = True
                self._v4_intercept_start_d_goal = float(d_goal)
            elif self._v4_intercept_active and risk_ema_now <= clear_risk:
                if (not done_caught) and (not done_oob) and float(d_goal) <= self._v4_intercept_start_d_goal + max_regress:
                    clear_bonus = float(getattr(p, "v4_formal_intercept_clear_bonus", 0.0))
                    self._v4_intercept_clear_count += 1
                self._v4_intercept_active = False
                self._v4_intercept_cooldown = int(getattr(p, "v4_formal_intercept_cooldown_steps", 120))
            reward_parts["reward_intercept_clear"] = clear_bonus
            reward_parts.update({
                "reward_goal_terminal": 0.0, "reward_caught_terminal": 0.0,
                "reward_oob_terminal": 0.0, "reward_timeout_terminal": 0.0,
                "reward_timeout_dist": 0.0,
            })
            reward = sum(float(v) for k, v in reward_parts.items() if k.startswith("reward_") and k not in ("reward_risk_gate", "reward_ttc_used"))
            if done_oob:
                reward_parts["reward_oob_terminal"] = -float(p.R_OOB); reward += reward_parts["reward_oob_terminal"]
            elif done_goal:
                reward_parts["reward_goal_terminal"] = float(p.R_GOAL); reward += reward_parts["reward_goal_terminal"]
            elif done_caught:
                reward_parts["reward_caught_terminal"] = -float(p.R_CAUGHT); reward += reward_parts["reward_caught_terminal"]
            self._v3_prev_risk_ema = prev_risk_ema
            self._v3_risk_ema = risk_ema_now
            self._v3_prev_ttc = ttc_now
            self._v3_prev_sensor_dmin = dmin_used
            self._v3_prev_boundary_margin = boundary_margin
            self._v3_prev_policy_action = policy_action.copy()
        elif reward_mode == "m1_v4_delta":
            prev_risk_ema = float(self._v3_risk_ema)
            risk_ema_now = ema(prev_risk_ema, float(sensor_risk), float(getattr(p, "v3_risk_ema_alpha", 0.25)))
            boundary_margin = float(p.bound_r - max(abs(float(e_pos[0])), abs(float(e_pos[1]))))
            crossed_2m = bool((not self._v3_near_2m_latched) and d_goal < 2.0)
            crossed_1m = bool((not self._v3_near_1m_latched) and d_goal < 1.0)
            if crossed_2m:
                self._v3_near_2m_latched = True
            if crossed_1m:
                self._v3_near_1m_latched = True

            cfg = V4RewardConfig(
                goal_progress_w=float(getattr(p, "v4_goal_progress_w", 4.0)),
                goal_progress_norm_m=float(getattr(p, "v4_goal_progress_norm_m", 0.006)),
                goal_component_clip=float(getattr(p, "v4_goal_component_clip", 4.0)),
                safety_improvement_w=float(getattr(p, "v4_safety_improvement_w", 0.0)),
                safety_delta_scale=float(getattr(p, "v4_safety_delta_scale", 0.10)),
                risk_gate_low=float(getattr(p, "v3_risk_gate_low", 0.30)),
                risk_gate_high=float(getattr(p, "v3_risk_gate_high", 0.60)),
                boundary_warning_m=float(getattr(p, "v3_boundary_warning_m", 1.20)),
                boundary_critical_m=float(getattr(p, "v3_boundary_critical_m", 0.50)),
                boundary_penalty_w=float(getattr(p, "v4_boundary_penalty_w", 0.0)),
                boundary_recovery_w=float(getattr(p, "v4_boundary_recovery_w", 0.0)),
                boundary_recovery_scale_m=float(getattr(p, "v4_boundary_recovery_scale_m", 0.10)),
                near_goal_2m_bonus=float(getattr(p, "v3_near_goal_2m_bonus", 100.0)),
                near_goal_1m_bonus=float(getattr(p, "v3_near_goal_1m_bonus", 250.0)),
                control_cost_w=float(getattr(p, "v3_control_cost_w", 0.01)),
                action_delta_w=float(getattr(p, "v3_action_delta_w", 0.01)),
            )
            reward_parts = compute_v4_reward_components(
                prev_d_goal=float(self.prev_d_goal), d_goal=float(d_goal),
                prev_risk_ema=prev_risk_ema, risk_ema=risk_ema_now,
                prev_boundary_margin=float(self._v3_prev_boundary_margin), boundary_margin=boundary_margin,
                action=policy_action, prev_action=self._v3_prev_policy_action,
                crossed_2m=crossed_2m, crossed_1m=crossed_1m, cfg=cfg,
            )
            reward_parts.update({
                "reward_step": 0.0, "reward_align": 0.0, "reward_progress": 0.0,
                "reward_safety": 0.0, "reward_near_goal": 0.0, "reward_near_goal_time": 0.0,
                "reward_danger": 0.0, "reward_sensor_closing": 0.0, "reward_sensor_escape": 0.0,
                "reward_risk_forward_speed": 0.0, "reward_away_velocity": 0.0,
                "reward_direction_delta": 0.0, "reward_escape_side_flip": 0.0,
                "reward_jerk": 0.0, "reward_goal_terminal": 0.0, "reward_caught_terminal": 0.0,
                "reward_oob_terminal": 0.0, "reward_timeout_terminal": 0.0, "reward_timeout_dist": 0.0,
            })
            reward = sum(float(reward_parts[k]) for k in (
                "reward_goal_potential", "reward_safety_potential", "reward_boundary_potential",
                "reward_boundary_occupancy", "reward_near_goal_crossing", "reward_control", "reward_action_delta"
            ))
            if done_oob:
                reward_parts["reward_oob_terminal"] = -float(p.R_OOB)
                reward += reward_parts["reward_oob_terminal"]
            elif done_goal:
                reward_parts["reward_goal_terminal"] = float(p.R_GOAL)
                reward += reward_parts["reward_goal_terminal"]
            elif done_caught:
                reward_parts["reward_caught_terminal"] = -float(p.R_CAUGHT)
                reward += reward_parts["reward_caught_terminal"]

            self._v3_prev_risk_ema = prev_risk_ema
            self._v3_risk_ema = risk_ema_now
            self._v3_prev_ttc = float(np.clip(sensor_ttc, 0.0, 6.0))
            self._v3_prev_sensor_dmin = float(sensor_dmin) if np.isfinite(sensor_dmin) else float(dmin)
            self._v3_prev_boundary_margin = boundary_margin
            self._v3_prev_policy_action = policy_action.copy()
        elif reward_mode == "m1_v3_potential":
            # Update filtered risk with the newly observed state. TTC is always clipped before reward use.
            prev_risk_ema = float(self._v3_risk_ema)
            risk_ema_now = ema(prev_risk_ema, float(sensor_risk), float(getattr(p, "v3_risk_ema_alpha", 0.25)))
            ttc_now = float(np.clip(sensor_ttc, 0.0, float(getattr(p, "v3_safety_ttc_clip_s", 6.0))))
            dmin_used = float(sensor_dmin) if np.isfinite(sensor_dmin) else float(dmin)
            boundary_margin = float(p.bound_r - max(abs(float(e_pos[0])), abs(float(e_pos[1]))))

            crossed_2m = bool((not self._v3_near_2m_latched) and d_goal < 2.0)
            crossed_1m = bool((not self._v3_near_1m_latched) and d_goal < 1.0)
            if crossed_2m:
                self._v3_near_2m_latched = True
            if crossed_1m:
                self._v3_near_1m_latched = True

            cfg = V3RewardConfig(
                gamma=float(getattr(p, "v3_gamma", 0.999)),
                goal_scale_m=float(getattr(p, "v3_goal_scale_m", 8.0)),
                goal_potential_w=float(getattr(p, "v3_goal_potential_w", 400.0)),
                goal_risk_attenuation=float(getattr(p, "v3_goal_risk_attenuation", 0.20)),
                goal_component_clip=float(getattr(p, "v3_goal_component_clip", 4.0)),
                safety_potential_w=float(getattr(p, "v3_safety_potential_w", 220.0)),
                safety_dmin_scale_m=float(getattr(p, "v3_safety_dmin_scale_m", 2.5)),
                safety_ttc_clip_s=float(getattr(p, "v3_safety_ttc_clip_s", 6.0)),
                safety_dmin_mix=float(getattr(p, "v3_safety_dmin_mix", 0.40)),
                safety_ttc_mix=float(getattr(p, "v3_safety_ttc_mix", 0.30)),
                safety_risk_mix=float(getattr(p, "v3_safety_risk_mix", 0.30)),
                safety_component_clip=float(getattr(p, "v3_safety_component_clip", 2.0)),
                risk_gate_low=float(getattr(p, "v3_risk_gate_low", 0.30)),
                risk_gate_high=float(getattr(p, "v3_risk_gate_high", 0.60)),
                risk_ema_alpha=float(getattr(p, "v3_risk_ema_alpha", 0.25)),
                boundary_warning_m=float(getattr(p, "v3_boundary_warning_m", 1.20)),
                boundary_critical_m=float(getattr(p, "v3_boundary_critical_m", 0.50)),
                boundary_potential_w=float(getattr(p, "v3_boundary_potential_w", 180.0)),
                boundary_component_clip=float(getattr(p, "v3_boundary_component_clip", 6.0)),
                boundary_occupancy_w=float(getattr(p, "v3_boundary_occupancy_w", 2.0)),
                near_goal_2m_bonus=float(getattr(p, "v3_near_goal_2m_bonus", 50.0)),
                near_goal_1m_bonus=float(getattr(p, "v3_near_goal_1m_bonus", 100.0)),
                control_cost_w=float(getattr(p, "v3_control_cost_w", 0.01)),
                action_delta_w=float(getattr(p, "v3_action_delta_w", 0.01)),
            )
            reward_parts = compute_v3_reward_components(
                prev_d_goal=float(self.prev_d_goal), d_goal=float(d_goal),
                prev_dmin=float(self._v3_prev_sensor_dmin), dmin=float(dmin_used),
                prev_ttc=float(self._v3_prev_ttc), ttc=float(ttc_now),
                prev_risk_ema=float(prev_risk_ema), risk_ema=float(risk_ema_now),
                prev_boundary_margin=float(self._v3_prev_boundary_margin), boundary_margin=float(boundary_margin),
                action=policy_action, prev_action=self._v3_prev_policy_action,
                crossed_2m=crossed_2m, crossed_1m=crossed_1m, cfg=cfg,
            )
            reward_parts.update({
                "reward_step": 0.0, "reward_align": 0.0, "reward_progress": 0.0,
                "reward_safety": 0.0, "reward_near_goal": 0.0, "reward_near_goal_time": 0.0,
                "reward_danger": 0.0, "reward_sensor_closing": 0.0, "reward_sensor_escape": 0.0,
                "reward_risk_forward_speed": 0.0, "reward_away_velocity": 0.0,
                "reward_direction_delta": 0.0, "reward_escape_side_flip": 0.0,
                "reward_jerk": 0.0, "reward_goal_terminal": 0.0, "reward_caught_terminal": 0.0,
                "reward_oob_terminal": 0.0, "reward_timeout_terminal": 0.0, "reward_timeout_dist": 0.0,
            })
            shaping_sum = sum(float(reward_parts[k]) for k in (
                "reward_goal_potential", "reward_safety_potential", "reward_boundary_potential",
                "reward_boundary_occupancy", "reward_near_goal_crossing", "reward_control", "reward_action_delta"
            ))
            reward = 0.0 if (done_goal or done_caught or done_oob) else shaping_sum
            if done_oob:
                reward_parts["reward_oob_terminal"] = -float(p.R_OOB)
                reward += reward_parts["reward_oob_terminal"]
            elif done_goal:
                reward_parts["reward_goal_terminal"] = float(p.R_GOAL)
                reward += reward_parts["reward_goal_terminal"]
            elif done_caught:
                reward_parts["reward_caught_terminal"] = -float(p.R_CAUGHT)
                reward += reward_parts["reward_caught_terminal"]

            self._v3_prev_risk_ema = prev_risk_ema
            self._v3_risk_ema = risk_ema_now
            self._v3_prev_ttc = ttc_now
            self._v3_prev_sensor_dmin = dmin_used
            self._v3_prev_boundary_margin = boundary_margin
            self._v3_prev_policy_action = policy_action.copy()
        else:
            reward = 0.0
            reward_parts: Dict[str, float] = {
                "reward_step": 0.0,
                "reward_align": 0.0,
                "reward_progress": 0.0,
                "reward_safety": 0.0,
                "reward_near_goal": 0.0,
                "reward_near_goal_time": 0.0,
                "reward_danger": 0.0,
                "reward_sensor_closing": 0.0,
                "reward_sensor_escape": 0.0,
                "reward_risk_forward_speed": 0.0,
                "reward_away_velocity": 0.0,
                "reward_direction_delta": 0.0,
                "reward_escape_side_flip": 0.0,
                "reward_control": 0.0,
                "reward_jerk": 0.0,
                "reward_goal_terminal": 0.0,
                "reward_caught_terminal": 0.0,
                "reward_oob_terminal": 0.0,
                "reward_timeout_terminal": 0.0,
                "reward_timeout_dist": 0.0,
            }
            if done_oob:
                reward_parts["reward_oob_terminal"] = -float(p.R_OOB)
                reward += reward_parts["reward_oob_terminal"]
            elif done_goal:
                reward_parts["reward_goal_terminal"] = float(p.R_GOAL)
                reward += reward_parts["reward_goal_terminal"]
            elif done_caught:
                episode_fraction = float(np.clip(self._step_count / max(1, self.max_episode_steps), 0.0, 1.0))
                caught_multiplier = 1.0 + float(p.early_caught_alpha) * (1.0 - episode_fraction)
                reward_parts["reward_caught_terminal"] = -float(p.R_CAUGHT) * caught_multiplier
                reward += reward_parts["reward_caught_terminal"]
            else:
                e_world = MecanumDriveModel.body_to_world(self._mecanum_e_twist, psi_e)[:2]
                speed = max(1e-6, float(np.linalg.norm(e_world)))
                alignment = float(np.dot(e_world / speed, legacy_los_g)) if speed > 1e-6 else 0.0
                progress_term = (self.prev_d_goal - d_goal) / max(1e-6, float(p.mecanum_vx_max) * p.policy_dt)
                safety_term = (dmin - self.prev_dmin) / max(1e-6, p.obs_scale)
                reward_parts["reward_step"] = -float(p.step_cost)
                reward_parts["reward_align"] = float(p.align_w) * (alignment - 1.0)
                reward_parts["reward_progress"] = float(p.progress_w) * progress_term * (
                    1.0 - float(p.risk_progress_suppression) * sensor_risk
                )
                reward_parts["reward_safety"] = float(p.safety_w) * safety_term
                reward += reward_parts["reward_step"]
                reward += reward_parts["reward_align"]
                reward += reward_parts["reward_progress"]
                reward += reward_parts["reward_safety"]
                if d_goal < p.near_goal_radius:
                    near_frac = (p.near_goal_radius - d_goal) / max(1e-6, p.near_goal_radius)
                    reward_parts["reward_near_goal"] = float(p.near_goal_w) * near_frac
                    reward_parts["reward_near_goal_time"] = float(p.near_goal_time_w) * near_frac * (
                        float(self.max_episode_steps - self._step_count) / float(self.max_episode_steps)
                    )
                    reward += reward_parts["reward_near_goal"]
                    reward += reward_parts["reward_near_goal_time"]
                if dmin < p.danger_r:
                    reward_parts["reward_danger"] = -float(p.danger_dist_penalty_w) / (dmin / max(1e-6, 0.15) + 1.0)
                    reward += reward_parts["reward_danger"]
                reward_parts["reward_sensor_closing"] = (
                    -float(p.anti_capture_closing_w)
                    * sensor_warning
                    * sensor_closing_norm
                    * sensor_confidence
                )
                reward_parts["reward_sensor_escape"] = (
                    float(p.anti_capture_escape_w)
                    * sensor_warning
                    * sensor_escape_norm
                    * sensor_confidence
                )
                reward += reward_parts["reward_sensor_closing"]
                reward += reward_parts["reward_sensor_escape"]
                reward_parts["reward_risk_forward_speed"] = -float(p.risk_forward_speed_w) * sensor_risk * max(0.0, float(evader_action[0]))
                away_sign = -float(np.sign(sensor_threat_bearing_sin))
                away_velocity = away_sign * float(self._mecanum_e_twist[1]) / max(1e-6, float(p.mecanum_vy_max))
                reward_parts["reward_away_velocity"] = float(p.risk_away_velocity_w) * sensor_risk * float(np.clip(away_velocity, -1.0, 1.0))
                reward_parts["reward_direction_delta"] = -float(p.action_direction_delta_w) * (
                    self._last_direction_delta / max(1e-6, math.radians(float(p.direction_slew_rate_deg_s)) * float(p.policy_dt))
                ) ** 2 - float(p.action_wz_delta_w) * self._last_wz_delta ** 2
                reward_parts["reward_escape_side_flip"] = -float(p.escape_side_flip_w) if self._escape_side_flipped else 0.0
                reward += reward_parts["reward_risk_forward_speed"]
                reward += reward_parts["reward_away_velocity"]
                reward += reward_parts["reward_direction_delta"]
                reward += reward_parts["reward_escape_side_flip"]
                reward_parts["reward_control"] = -float(p.ctrl_cost) * float(np.mean(np.square(policy_action)))
                reward_parts["reward_jerk"] = -0.01 * float(
                    np.mean(np.square(evader_action - getattr(self, "_last_evader_action", np.zeros(3))))
                )
                reward += reward_parts["reward_control"]
                reward += reward_parts["reward_jerk"]

        self._last_evader_action = evader_action.copy()
        self.prev_d_goal = d_goal
        self.prev_d1 = d1
        self.prev_d2 = d2
        self.prev_dmin = dmin
        self.prev_abs_y = self._m1_diag_lateral_abs(e_pos) if bool(getattr(p, "m1_brick_scene", False)) else abs(float(e_pos[1]))

        terminated = bool(done_goal or done_caught)
        time_limit = bool(self._step_count >= self.max_episode_steps)
        truncated = bool(done_oob or (time_limit and not terminated))
        if reward_mode in (
            "m1_v3_potential",
            "m1_v4_delta",
            "m1_v4_formal",
            "m1_v5_balanced",
        ) and time_limit and (not terminated) and (not done_oob):
            reward_parts["reward_timeout_terminal"] = -float(p.R_TIMEOUT)
            reward += reward_parts["reward_timeout_terminal"]
        if reward_mode not in ("m1_v3_potential", "m1_v4_delta", "m1_v4_formal", "m1_v5_balanced") and done_goal and p.goal_time_w > 0:
            reward_parts["reward_goal_terminal"] += float(p.goal_time_w) * (
                float(self.max_episode_steps - self._step_count) / float(self.max_episode_steps)
            )
            reward += reward_parts["reward_goal_terminal"] - float(p.R_GOAL)
            if time_limit and (not terminated) and (not done_oob):
                reward_parts["reward_timeout_terminal"] = -float(p.R_TIMEOUT)
                reward += reward_parts["reward_timeout_terminal"]
            if reward_mode not in ("m1_v3_potential", "m1_v4_delta", "m1_v4_formal", "m1_v5_balanced") and p.timeout_dist_w > 0:
                reward_parts["reward_timeout_dist"] = -float(p.timeout_dist_w) * (d_goal / float(p.obs_scale))
                reward += reward_parts["reward_timeout_dist"]
        reward_parts["reward_total_raw"] = float(reward)

        camera_detections = self._last_camera_summary.get("detections", {})
        goal_camera_detection = camera_detections.get("goal", {}) if isinstance(camera_detections, dict) else {}
        depth_validity = self._last_depth_summary.get("valid", {})
        hit_counts = self._last_lidar_scan_summary.get("hit_counts", {})
        info: Dict[str, object] = {
            "done_goal": done_goal,
            "done_caught": done_caught,
            "done_oob": done_oob,
            "done_timeout": bool(time_limit and (not terminated) and (not done_oob)),
            "mode": self.mode,
            "difficulty": float(self.difficulty),
            "goal_r": float(p.goal_r),
            "capture_r": float(p.capture_r),
            "episode_step": int(self._step_count),
            "max_episode_steps": int(self.max_episode_steps),
            "policy_dt": float(p.policy_dt),
            "mecanum_vx_max": float(p.mecanum_vx_max),
            "mecanum_vy_max": float(p.mecanum_vy_max),
            "mecanum_wz_max": float(p.mecanum_wz_max),
            "num_pursuers": 1 if single_pursuer else 2,
            **getattr(self, "_scene_v6_info", {}),
            "d_goal": d_goal,
            "d1": d1,
            "d2": d2,
            "dmin": dmin,
            "sensor_dmin": sensor_dmin,
            "sensor_radial_rate": sensor_radial_rate,
            "sensor_threat_confidence": sensor_confidence,
            "sensor_warning": sensor_warning,
            "sensor_closing_norm": sensor_closing_norm,
            "sensor_escape_norm": sensor_escape_norm,
            "sensor_ttc": sensor_ttc,
            "sensor_risk": sensor_risk,
            "sensor_threat_index": sensor_threat_index,
            "obs_contract": "mecanum_obs_v1",
            "action_contract": "twist_v1",
            "base_action_x": float(base_action[0]),
            "base_action_y": float(base_action[1]),
            "base_action_w": float(base_action[2]),
            "residual_action_x": float(policy_action[0]),
            "residual_action_y": float(policy_action[1]),
            "residual_action_w": float(policy_action[2]),
            "final_action_x": float(evader_action[0]),
            "final_action_y": float(evader_action[1]),
            "final_action_w": float(evader_action[2]),
            "composed_action_x": float(composed_action[0]),
            "composed_action_y": float(composed_action[1]),
            "composed_action_w": float(composed_action[2]),
            "projected_action_x": float(projected_action[0]),
            "projected_action_y": float(projected_action[1]),
            "projected_action_w": float(projected_action[2]),
            "reward_mode": reward_mode,
            "heading_enabled": bool(getattr(p, "heading_enabled", True)),
            "heading_valid": bool(heading_info.get("heading_valid", 0.0) > 0.5),
            "heading_alpha": float(heading_info.get("heading_alpha", 0.0)),
            "heading_bearing_rad": float(heading_info.get("heading_bearing_rad", 0.0)),
            "heading_bearing_rate": float(heading_info.get("heading_bearing_rate", 0.0)),
            "heading_confidence": float(heading_info.get("heading_confidence", 0.0)),
            "heading_age_s": float(heading_info.get("heading_age_s", 999.0)),
            "heading_wz_policy_norm": float(heading_info.get("heading_wz_policy_norm", composed_action[2])),
            "heading_wz_head_norm": float(heading_info.get("heading_wz_head_norm", 0.0)),
            "goal_fov_keeper_active": bool(heading_info.get("goal_fov_keeper_active", 0.0) > 0.5),
            "goal_fov_keeper_strength": float(heading_info.get("goal_fov_keeper_strength", 0.0)),
            "goal_fov_keeper_wz_norm": float(heading_info.get("goal_fov_keeper_wz_norm", 0.0)),
            "heading_wz_blended_norm": float(heading_info.get("heading_wz_blended_norm", composed_action[2])),
            "speed_budget": float(self._last_speed_budget),
            "intercept_active": bool(self._v4_intercept_active),
            "intercept_clear_count": int(self._v4_intercept_clear_count),
            "direction_delta_rad": float(self._last_direction_delta),
            "wz_delta": float(self._last_wz_delta),
            "escape_side": int(self._escape_side),
            "escape_hold_steps": int(self._escape_hold_steps),
            "base_beta": float(getattr(p, "base_beta", 1.0)),
            "residual_scale": float(getattr(p, "policy_scale", getattr(p, "res_scale", 1.0))),
            "residual_base_ratio": float(np.linalg.norm(policy_action) / (np.linalg.norm(base_action) + 1e-6)),
            "cmd_vx": float(self._drive_e.prev_cmd[0]),
            "cmd_vy": float(self._drive_e.prev_cmd[1]),
            "cmd_wz": float(self._drive_e.prev_cmd[2]),
            "real_vx": float(self._mecanum_e_twist[0]),
            "real_vy": float(self._mecanum_e_twist[1]),
            "real_wz": float(self._mecanum_e_twist[2]),
            "e_x": float(e_pos[0]),
            "e_y": float(e_pos[1]),
            "goal_x": float(goal[0]),
            "goal_y": float(goal[1]),
            "sensor_mode": str(getattr(p, "sensor_mode", "synthetic")),
            "lidar_min_range": float(self._last_lidar_scan_summary.get("min_range", float("nan"))),
            "lidar_scan_active": bool(self._last_lidar_scan_summary.get("active", False)),
            "camera_visible_count": int(self._last_camera_summary.get("visible_count", 0)),
            "goal_camera_visible": bool(goal_camera_detection.get("visible", False)),
            "goal_depth_valid": bool(depth_validity.get("goal", False)) if isinstance(depth_validity, dict) else False,
            "goal_lidar_valid": bool(hit_counts.get("goal", 0) > 0) if isinstance(hit_counts, dict) else False,
            "goal_lidar_hits": int(hit_counts.get("goal", 0)) if isinstance(hit_counts, dict) else 0,
            "goal_confidence": float(self.obs[5]) if self.obs.size == 29 else 0.0,
            "goal_measurement_age": float(self.obs[6]) if self.obs.size == 29 else 1.0,
            "pursuer_guidance_mode": str(getattr(p, "pursuer_guidance_mode", "global_pure_pursuit")),
        }
        if str(getattr(p, "sensor_mode", "")).lower() == "field_fusion":
            audit = self._field_fusion.audit
            network_age = np.asarray(audit.get("network_age", [999.0, 999.0]), dtype=np.float32)
            estimate_error = np.asarray(audit.get("pursuer_position_error_m", [float("nan"), float("nan")]), dtype=np.float32)
            pursuer_sources = audit.get("pursuer_sources", ("missing", "missing"))
            info.update({
                "field_goal_source": str(audit.get("goal_source", "missing")),
                "field_pursuer1_source": str(pursuer_sources[0]),
                "field_pursuer2_source": str(pursuer_sources[1]),
                "field_network_age_p1": float(network_age[0]),
                "field_network_age_p2": float(network_age[1]),
                "field_radar_corrections": int(audit.get("radar_corrections", 0)),
                "field_vision_corrections": int(audit.get("vision_corrections", 0)),
                "field_ego_position_error_m": float(audit.get("ego_position_error_m", float("nan"))),
                "field_ego_yaw_error_rad": float(audit.get("ego_yaw_error_rad", float("nan"))),
                "field_pursuer1_position_error_m": float(estimate_error[0]),
                "field_pursuer2_position_error_m": float(estimate_error[1]),
            })
        for k, guidance in enumerate(self._last_pursuer_guidance, start=1):
            for key, value in guidance.items():
                info[f"pursuer{k}_{key}"] = value
        info.update(reward_parts)
        if isinstance(hit_counts, dict):
            for name, count in hit_counts.items():
                info[f"lidar_hits_{name}"] = int(count)
        for key, value in getattr(self, "_last_multibase_weights", {}).items():
            info[f"base_weight_{key}"] = float(value)
        for key, value in getattr(self, "_last_multibase_actions", {}).items():
            info[f"base_{key}_x"] = float(value[0])
            info[f"base_{key}_y"] = float(value[1])
            info[f"base_{key}_w"] = float(value[2])
        if info["done_timeout"]:
            info["TimeLimit.truncated"] = True
        reward_clip_abs = max(0.0, float(p.reward_clip_abs))
        reward_clipped_raw = float(reward) if reward_clip_abs <= 0.0 else float(
            np.clip(reward, -reward_clip_abs, reward_clip_abs)
        )
        reward_out = reward_clipped_raw * float(p.reward_scale)
        info["reward_total_clipped"] = reward_out
        return self.obs.copy(), reward_out, terminated, truncated, info
