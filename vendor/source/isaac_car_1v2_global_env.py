# -*- coding: utf-8 -*-
from __future__ import annotations

import os
import math
import random
from dataclasses import dataclass
from typing import Optional, Tuple, Dict

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from low_speed_guidance_base import lowspeed_vector_field_accel
from scene_v6_sampler import as_dict as scene_v6_as_dict, mirror_formation, sample_formation

from mujoco_env.backend import World, DynamicCuboid, FixedCuboid, VisualCuboid, PhysicsMaterial
Gf = UsdPhysics = PhysxSchema = None


def _wrap_pi(x: float) -> float:
    return (x + math.pi) % (2.0 * math.pi) - math.pi


def _dir_from_psi(psi: float) -> np.ndarray:
    # 和前面 Gym 版保持一致：[cos(psi), -sin(psi)]
    return np.array([math.cos(psi), -math.sin(psi)], dtype=np.float32)


def _los_psi(vec: np.ndarray) -> float:
    x, y = float(vec[0]), float(vec[1])
    return math.atan2(-y, x)


def _yaw_to_quat_wxyz(yaw: float) -> np.ndarray:
    # Isaac Core set_world_pose 一般用 wxyz
    return np.array([math.cos(yaw * 0.5), 0.0, 0.0, math.sin(yaw * 0.5)], dtype=np.float32)


def _quat_wxyz_to_yaw(q) -> float:
    q = np.asarray(q, dtype=np.float64).reshape(-1)
    if q.shape[0] != 4:
        return 0.0
    w, x, y, z = q
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


@dataclass
class IsaacCarParams:
    # 场景缩放参数，和前面 Gym 小车版一致
    scale_factor: float = 0.002

    # policy 控制周期和物理步长
    policy_dt: float = 0.05
    physics_dt: float = 0.01

    # 小车真实比例
    car_length: float = 0.40
    car_width: float = 0.25
    car_height: float = 0.18
    car_mass: float = 2.0

    # 速度/加速度，沿用前面缩放后的设定
    v_e: float = 0.40
    v_p_base: float = 0.30
    a_max_ez: float = 0.20
    a_max_pz: float = 0.16
    tau_ez: float = 0.20

    # 物理场景参数
    ground_static_friction: float = 1.0
    ground_dynamic_friction: float = 0.8
    ground_restitution: float = 0.0
    gravity: float = 9.81
    tire_static_friction: float = 1.15
    tire_dynamic_friction: float = 0.95
    tire_friction_randomization: float = 0.06
    lateral_friction_reserve: float = 0.85
    longitudinal_tau: float = 0.30
    longitudinal_accel_limit: float = 0.80
    brake_accel_limit: float = 1.00
    rolling_resistance_coeff: float = 0.010
    air_density: float = 1.225
    air_drag_coeff: float = 0.35
    frontal_area: float = 0.018
    yaw_rate_tau: float = 0.10
    yaw_inertia_randomization: float = 0.08
    yaw_inertia_kgm2: float = 0.0
    tire_slip_gain_deg: float = 1.2
    sensor_latency_steps: int = 1
    linear_damping: float = 0.02
    angular_damping: float = 0.04
    solver_position_iterations: int = 8
    solver_velocity_iterations: int = 2

    # 任务参数
    goal_pos: Tuple[float, float] = (18.0, 0.0)
    bound_r: float = 24.0
    goal_r: float = 0.10        # 真实物理第一版先放宽，后面再缩小到 0.04
    capture_r: float = 0.40
    danger_r: float = 3.0
    obs_scale: float = 20.0

    # reward 参数，保持和前面版本接近
    R_GOAL: float = 800.0
    R_CAUGHT: float = 900.0
    R_OOB: float = 400.0
    R_TIMEOUT: float = 120.0
    goal_time_w: float = 500.0
    timeout_dist_w: float = 80.0
    near_goal_w: float = 0.0
    near_goal_radius: float = 2.0
    near_goal_time_w: float = 0.0
    near_goal_heading_w: float = 0.0

    step_cost: float = 0.03
    ctrl_cost: float = 0.04
    jerk_cost_w: float = 0.03
    progress_w: float = 0.8
    align_w: float = 0.2
    los_rate_goal_w: float = 0.2
    centerline_y_w: float = 0.10
    safety_w: float = 1.2
    danger_w: float = 2.5
    danger_dist_penalty_w: float = 2.0

    pn_gain_evader: float = 3.0
    pn_gain_pursuer: float = 3.0
    res_scale: float = 1.0
    base_beta: float = 1.0
    policy_scale: float = 1.0
    guidance_base: str = "pn"
    base_goal_w: float = 1.15
    base_avoid_w: float = 1.30
    base_gap_w: float = 0.65
    base_pn_w: float = 0.10
    base_near_goal_goal_w: float = 1.70
    base_near_goal_avoid_w: float = 0.75
    base_safe_radius: float = 2.8
    base_heading_gain: float = 1.25

    realistic_env: bool = False
    speed_randomization: float = 0.08
    accel_randomization: float = 0.10
    tau_randomization: float = 0.25
    action_delay_steps: int = 2
    action_rate_limit: float = 0.55
    action_deadband: float = 0.03
    action_noise_std: float = 0.015
    actuator_bias_std: float = 0.015
    yaw_rate_scale_randomization: float = 0.06
    slip_angle_std_deg: float = 1.0
    velocity_noise_std: float = 0.01
    global_pos_noise: float = 0.015
    global_heading_noise_deg: float = 0.25
    global_rate_noise: float = 0.006
    initial_pose_noise: float = 0.08
    initial_heading_noise_deg: float = 3.0
    initial_yaw_span_deg: float = 0.0
    fixed_initial_yaw_offset_deg: Optional[float] = None

    # M1 brick-field scene preset. The training field is an 8x8 board of
    # 0.60m tiles, with the evader and goal placed on opposite diagonal corners.
    m1_brick_scene: bool = False
    m1_tile_size: float = 0.60
    m1_field_tiles: int = 8
    m1_start_margin_tiles: float = 0.5
    m1_pos_noise: float = 0.15
    m1_num_pursuers: int = 2
    m1_scene_distribution: str = "legacy"
    paired_scene_resets: bool = False
    m1_single_pursuer_angle_center_deg: float = 0.0
    m1_single_pursuer_angle_noise_deg: float = 8.0
    m1_evader_offset_x: float = 0.0
    m1_evader_offset_y: float = 0.0
    m1_pursuer_distance: float = 2.40
    m1_pursuer_distance_noise: float = 0.12
    m1_intercept_angle_deg: float = 45.0
    m1_intercept_angle_noise_deg: float = 5.0
    m1_turn_forward_speed: float = 0.04
    m1_max_yaw_rate: float = 0.35
    pursuer_sensor_guidance: bool = True
    pursuer_sensor_range: float = 6.0
    pursuer_sensor_fov_deg: float = 140.0
    pursuer_sensor_range_noise: float = 0.03
    pursuer_sensor_bearing_noise_deg: float = 1.5
    pursuer_sensor_rate_noise: float = 0.01
    pursuer_sensor_dropout: float = 0.0


class IsaacCar1v2GlobalEnv(gym.Env):
    """
    Isaac Sim 物理场景版：
    - 1 evader + 2 pursuer
    - 刚体小车，带质量、碰撞、地面接触、摩擦
    - 观测仍然是全局坐标计算出的 17 维状态
    - action 仍然是 1 维
    - mode=model1: pure RL
    - mode=model2: fixed guidance + residual RL

    说明：
    这一版为了先跑通真实 PhysX 场景，低层控制采用刚体速度控制。
    它已经包含刚体、质量、碰撞、摩擦和物理 step；
    但还不是 wheel joint / torque 级别的真实轮胎模型。
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        mode: str = "model1",
        difficulty: float = 1.0,
        max_episode_steps: int = 2000,
        params: Optional[IsaacCarParams] = None,
        render: bool = False,
    ):
        super().__init__()
        assert mode in ("model1", "model2")

        self.mode = mode
        self.difficulty = float(difficulty)
        self.max_episode_steps = int(max_episode_steps)
        self.params = params if params is not None else IsaacCarParams()
        self.render = bool(render)

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(17,), dtype=np.float32)

        self._rng = np.random.default_rng()
        self._step_count = 0
        self._paired_formation = None
        self._scene_pair_id = 0
        self._scene_pair_index = 0

        self.a_ez = 0.0
        self.prev_a_cmd = 0.0
        self._last_uz = 0.0
        self._action_delay_buffer = [0.0]
        self._episode_v_e = float(self.params.v_e)
        self._episode_v_p_base = float(self.params.v_p_base)
        self._episode_a_max_ez = float(self.params.a_max_ez)
        self._episode_a_max_pz = float(self.params.a_max_pz)
        self._episode_tau_ez = float(self.params.tau_ez)
        self._episode_actuator_bias = 0.0
        self._episode_yaw_rate_scale_e = 1.0
        self._episode_yaw_rate_scale_p = np.ones(2, dtype=np.float32)
        self._episode_slip_angle_e = 0.0
        self._episode_slip_angle_p = np.zeros(2, dtype=np.float32)
        self._episode_v_noise_e = 0.0
        self._episode_v_noise_p = np.zeros(2, dtype=np.float32)
        self._episode_mu_lat = float(self.params.tire_dynamic_friction)
        self._episode_mu_long = float(self.params.tire_dynamic_friction)
        self._episode_yaw_inertia_scale_e = 1.0
        self._episode_yaw_inertia_scale_p = np.ones(2, dtype=np.float32)
        self._v_e_state = float(self.params.v_e)
        self._v_p_state = np.full(2, float(self.params.v_p_base), dtype=np.float32)
        self._yaw_rate_e_state = 0.0
        self._yaw_rate_p_state = np.zeros(2, dtype=np.float32)
        self._obs_delay_buffer: list[np.ndarray] = []

        self.obs = np.zeros(17, dtype=np.float32)

        self.prev_d_goal = 0.0
        self.prev_d1 = 0.0
        self.prev_d2 = 0.0
        self.prev_dmin = 0.0
        self.prev_abs_y = 0.0

        self.cr_g = 0.0
        self.los_g = np.zeros(2, dtype=np.float32)
        self.los_rate_g = 0.0
        self.cr_1 = 0.0
        self.cr_2 = 0.0
        self.los_rate_1 = 0.0
        self.los_rate_2 = 0.0

        self._build_world()

    def _rand_scale(self, frac: float) -> float:
        frac = max(0.0, float(frac))
        if frac <= 0.0:
            return 1.0
        return float(self._rng.uniform(1.0 - frac, 1.0 + frac))

    def _obs_noise(self, std: float) -> float:
        if (not bool(self.params.realistic_env)) or std <= 0.0:
            return 0.0
        return float(self._rng.normal(0.0, float(std)))

    def _current_v_e(self) -> float:
        return float(self._episode_v_e if bool(self.params.realistic_env) else self.params.v_e)

    def _current_v_p_base(self) -> float:
        return float(self._episode_v_p_base if bool(self.params.realistic_env) else self.params.v_p_base)

    def _current_a_max_ez(self) -> float:
        return float(self._episode_a_max_ez if bool(self.params.realistic_env) else self.params.a_max_ez)

    def _current_a_max_pz(self) -> float:
        base = float(self._episode_a_max_pz if bool(self.params.realistic_env) else self.params.a_max_pz)
        if bool(getattr(self.params, "m1_brick_scene", False)):
            return float(base * self.difficulty)
        return base

    def _current_tau_ez(self) -> float:
        return float(self._episode_tau_ez if bool(self.params.realistic_env) else self.params.tau_ez)

    def _current_mu_lat(self) -> float:
        return float(self._episode_mu_lat if bool(self.params.realistic_env) else self.params.tire_dynamic_friction)

    def _current_mu_long(self) -> float:
        return float(self._episode_mu_long if bool(self.params.realistic_env) else self.params.tire_dynamic_friction)

    def _evader_speed_for_kinematics(self) -> float:
        speed = float(self._v_e_state) if bool(self.params.realistic_env) else float(self._current_v_e())
        if bool(getattr(self.params, "m1_brick_scene", False)):
            yaw_frac = min(1.0, abs(float(self._yaw_rate_e_state)) / max(1e-6, float(self.params.m1_max_yaw_rate)))
            turn_speed = min(speed, float(self.params.m1_turn_forward_speed))
            speed = (1.0 - yaw_frac) * speed + yaw_frac * turn_speed
        return float(speed)

    def _pursuer_speed_for_kinematics(self, idx: int) -> float:
        if bool(self.params.realistic_env):
            return float(self._v_p_state[int(idx)])
        return float(self._current_v_p_base() * self.difficulty)

    def _realistic_speed(self, base_speed: float, noise: float) -> float:
        if not bool(self.params.realistic_env):
            return float(base_speed)
        return float(max(1e-4, float(base_speed) + float(noise)))

    def _traction_limited_lat_accel(self, accel: float) -> float:
        p = self.params
        if not bool(p.realistic_env):
            return float(accel)
        max_lat = max(1e-4, self._current_mu_lat() * float(p.gravity) * float(p.lateral_friction_reserve))
        return float(np.clip(float(accel), -max_lat, max_lat))

    def _advance_speed_state(self, current: float, target: float, dt: float) -> float:
        p = self.params
        if not bool(p.realistic_env):
            return float(target)
        current = max(0.0, float(current))
        target = max(0.0, float(target))
        desired_accel = (target - current) / max(1e-3, float(p.longitudinal_tau))
        mu_scale = max(0.1, self._current_mu_long() / max(1e-6, float(p.tire_dynamic_friction)))
        desired_accel = float(np.clip(
            desired_accel,
            -float(p.brake_accel_limit) * mu_scale,
            float(p.longitudinal_accel_limit) * mu_scale,
        ))
        rolling = float(p.rolling_resistance_coeff) * float(p.gravity) if current > 1e-4 else 0.0
        drag = 0.5 * float(p.air_density) * float(p.air_drag_coeff) * float(p.frontal_area) * current * current
        net_accel = desired_accel - rolling - drag / max(1e-6, float(p.car_mass))
        return float(max(0.0, current + net_accel * float(dt)))

    @staticmethod
    def _advance_first_order(current: float, target: float, dt: float, tau: float) -> float:
        return float(current + (float(target) - float(current)) * min(1.0, float(dt) / max(1e-3, float(tau))))

    def _nominal_yaw_inertia(self) -> float:
        p = self.params
        return float(p.car_mass * (p.car_length ** 2 + p.car_width ** 2) / 12.0)

    def _effective_yaw_tau(self, inertia_scale: float) -> float:
        p = self.params
        nominal = max(1e-6, self._nominal_yaw_inertia())
        if float(p.yaw_inertia_kgm2) > 0.0:
            inertia_ratio = float(p.yaw_inertia_kgm2) / nominal
        else:
            inertia_ratio = 1.0
        return float(p.yaw_rate_tau) * float(inertia_scale) * max(0.2, inertia_ratio)

    def _dynamic_slip_angle(self, lat_accel: float) -> float:
        p = self.params
        if not bool(p.realistic_env):
            return 0.0
        max_lat = max(1e-4, self._current_mu_lat() * float(p.gravity) * float(p.lateral_friction_reserve))
        slip_gain = math.radians(float(p.tire_slip_gain_deg))
        return float(np.clip(float(lat_accel) / max_lat, -1.0, 1.0) * slip_gain)

    @staticmethod
    def _create_attr(api, method_name: str, value) -> None:
        try:
            getattr(api, method_name)().Set(value)
        except Exception:
            pass

    def _apply_car_physics(self, car) -> None:
        p = self.params
        try:
            car.apply_physics_material(self.tire_mat)
        except Exception:
            pass
        try:
            car.set_mass(float(p.car_mass))
        except Exception:
            pass

        prim = getattr(car, "prim", None)
        if prim is None or UsdPhysics is None:
            return

        try:
            UsdPhysics.RigidBodyAPI.Apply(prim)
        except Exception:
            pass

        try:
            mass_api = UsdPhysics.MassAPI.Apply(prim)
            ix = float(p.car_mass * (p.car_width ** 2 + p.car_height ** 2) / 12.0)
            iy = float(p.car_mass * (p.car_length ** 2 + p.car_height ** 2) / 12.0)
            iz_default = float(p.car_mass * (p.car_length ** 2 + p.car_width ** 2) / 12.0)
            iz = float(p.yaw_inertia_kgm2) if float(p.yaw_inertia_kgm2) > 0.0 else iz_default
            self._create_attr(mass_api, "CreateMassAttr", float(p.car_mass))
            if Gf is not None:
                self._create_attr(mass_api, "CreateDiagonalInertiaAttr", Gf.Vec3f(ix, iy, iz))
                self._create_attr(mass_api, "CreateCenterOfMassAttr", Gf.Vec3f(0.0, 0.0, 0.0))
        except Exception:
            pass

        if PhysxSchema is None:
            return
        try:
            physx_api = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
            self._create_attr(physx_api, "CreateLinearDampingAttr", float(p.linear_damping))
            self._create_attr(physx_api, "CreateAngularDampingAttr", float(p.angular_damping))
            self._create_attr(physx_api, "CreateSolverPositionIterationCountAttr", int(p.solver_position_iterations))
            self._create_attr(physx_api, "CreateSolverVelocityIterationCountAttr", int(p.solver_velocity_iterations))
        except Exception:
            pass

    def _build_world(self):
        p = self.params

        try:
            World.clear_instance()
        except Exception:
            pass

        self.world = World(
            stage_units_in_meters=1.0,
            physics_dt=p.physics_dt,
            rendering_dt=p.policy_dt,
        )

        self.ground_mat = None
        self.tire_mat = None
        if PhysicsMaterial is not None:
            try:
                self.ground_mat = PhysicsMaterial(
                    prim_path="/World/PhysicsMaterials/GroundMat",
                    dynamic_friction=p.ground_dynamic_friction,
                    static_friction=p.ground_static_friction,
                    restitution=p.ground_restitution,
                )
                self.tire_mat = PhysicsMaterial(
                    prim_path="/World/PhysicsMaterials/TireMat",
                    dynamic_friction=p.tire_dynamic_friction,
                    static_friction=p.tire_static_friction,
                    restitution=0.0,
                )
            except Exception:
                self.world.scene.add_default_ground_plane()
        else:
            self.world.scene.add_default_ground_plane()

        # 三辆小车：动态刚体 Cuboid
        h = p.car_height
        scale = np.array([p.car_length, p.car_width, p.car_height], dtype=np.float32)

        self.evader = self.world.scene.add(
            DynamicCuboid(
                prim_path="/World/Evader",
                name="evader",
                position=np.array([0.0, 0.0, h / 2.0], dtype=np.float32),
                scale=scale,
                color=np.array([0.0, 0.85, 0.15], dtype=np.float32),
                mass=p.car_mass,
            )
        )

        self.p1 = self.world.scene.add(
            DynamicCuboid(
                prim_path="/World/Pursuer1",
                name="pursuer1",
                position=np.array([6.0, 2.5, h / 2.0], dtype=np.float32),
                scale=scale,
                color=np.array([0.0, 0.25, 1.0], dtype=np.float32),
                mass=p.car_mass,
            )
        )

        self.p2 = self.world.scene.add(
            DynamicCuboid(
                prim_path="/World/Pursuer2",
                name="pursuer2",
                position=np.array([6.0, -2.5, h / 2.0], dtype=np.float32),
                scale=scale,
                color=np.array([1.0, 0.85, 0.0], dtype=np.float32),
                mass=p.car_mass,
            )
        )
        self._apply_car_physics(self.evader)
        self._apply_car_physics(self.p1)
        self._apply_car_physics(self.p2)

        # 目标点可视化
        self.goal_vis = self.world.scene.add(
            VisualCuboid(
                prim_path="/World/Goal",
                name="goal",
                position=np.array([p.goal_pos[0], p.goal_pos[1], 0.02], dtype=np.float32),
                scale=np.array([0.25, 0.25, 0.04], dtype=np.float32),
                color=np.array([1.0, 0.0, 0.0], dtype=np.float32),
            )
        )

        # 边界可视化：简单四条边，不参与碰撞
        br = p.bound_r
        self.world.scene.add(
            VisualCuboid(
                prim_path="/World/BoundaryXPos",
                name="boundary_x_pos",
                position=np.array([br, 0.0, 0.01], dtype=np.float32),
                scale=np.array([0.05, br * 2.0, 0.02], dtype=np.float32),
                color=np.array([0.4, 0.4, 0.4], dtype=np.float32),
            )
        )
        self.world.scene.add(
            VisualCuboid(
                prim_path="/World/BoundaryXNeg",
                name="boundary_x_neg",
                position=np.array([-br, 0.0, 0.01], dtype=np.float32),
                scale=np.array([0.05, br * 2.0, 0.02], dtype=np.float32),
                color=np.array([0.4, 0.4, 0.4], dtype=np.float32),
            )
        )
        self.world.scene.add(
            VisualCuboid(
                prim_path="/World/BoundaryYPos",
                name="boundary_y_pos",
                position=np.array([0.0, br, 0.01], dtype=np.float32),
                scale=np.array([br * 2.0, 0.05, 0.02], dtype=np.float32),
                color=np.array([0.4, 0.4, 0.4], dtype=np.float32),
            )
        )
        self.world.scene.add(
            VisualCuboid(
                prim_path="/World/BoundaryYNeg",
                name="boundary_y_neg",
                position=np.array([0.0, -br, 0.01], dtype=np.float32),
                scale=np.array([br * 2.0, 0.05, 0.02], dtype=np.float32),
                color=np.array([0.4, 0.4, 0.4], dtype=np.float32),
            )
        )

        self.world.reset()

    def set_difficulty(self, difficulty: float) -> None:
        self.difficulty = float(difficulty)

    def get_goal_r(self) -> float:
        return float(self.params.goal_r)

    def set_goal_r(self, new_r: float) -> None:
        self.params.goal_r = float(new_r)

    def get_capture_r(self) -> float:
        return float(self.params.capture_r)

    def set_capture_r(self, new_r: float) -> None:
        self.params.capture_r = float(new_r)

    def _set_car_pose(self, car, pos2: np.ndarray, psi: float):
        p = self.params
        yaw = -float(psi)
        car.set_world_pose(
            position=np.array([float(pos2[0]), float(pos2[1]), p.car_height / 2.0], dtype=np.float32),
            orientation=_yaw_to_quat_wxyz(yaw),
        )
        try:
            car.set_linear_velocity(np.zeros(3, dtype=np.float32))
            car.set_angular_velocity(np.zeros(3, dtype=np.float32))
        except Exception:
            pass

    def _get_car_pose2_psi(self, car):
        pos, quat = car.get_world_pose()
        pos = np.asarray(pos, dtype=np.float32)
        yaw = _quat_wxyz_to_yaw(quat)
        psi = _wrap_pi(-yaw)
        return pos[:2].copy(), psi

    def _set_car_velocity(self, car, psi: float, speed: float, psi_dot: float):
        # world yaw = -psi, 所以 yaw_dot = -psi_dot
        v2 = float(speed) * _dir_from_psi(float(psi))
        yaw_dot = -float(psi_dot)

        try:
            car.set_linear_velocity(np.array([v2[0], v2[1], 0.0], dtype=np.float32))
            car.set_angular_velocity(np.array([0.0, 0.0, yaw_dot], dtype=np.float32))
        except Exception:
            pass

    def _get_states(self):
        e_pos, psi_e = self._get_car_pose2_psi(self.evader)
        p1_pos, psi_p1 = self._get_car_pose2_psi(self.p1)
        p2_pos, psi_p2 = self._get_car_pose2_psi(self.p2)

        p_pos = np.stack([p1_pos, p2_pos], axis=0).astype(np.float32)
        psi_p = np.array([psi_p1, psi_p2], dtype=np.float32)
        return e_pos.astype(np.float32), float(psi_e), p_pos, psi_p

    def _m1_diag_lateral_abs(self, e_pos: np.ndarray) -> float:
        p = self.params
        half = 0.5 * float(p.m1_field_tiles) * float(p.m1_tile_size)
        margin = float(p.m1_start_margin_tiles) * float(p.m1_tile_size)
        start = np.array([-half + margin, -half + margin], dtype=np.float32)
        goal = np.array([half - margin, half - margin], dtype=np.float32)
        path = goal - start
        path_norm = max(1e-6, float(np.linalg.norm(path)))
        normal = np.array([-path[1], path[0]], dtype=np.float32) / path_norm
        return abs(float(np.dot(np.asarray(e_pos, dtype=np.float32) - start, normal)))

    def _get_kinematics(self, e_pos, psi_e, pos_target, vel_target, d_target):
        p = self.params
        v_e_vec = self._evader_speed_for_kinematics() * _dir_from_psi(float(psi_e))
        rel_pos = pos_target - e_pos
        rel_vel = vel_target - v_e_vec

        dist = max(float(d_target), 1e-6)
        los_unit = rel_pos / dist
        closing_rate = float(np.dot(rel_pos, rel_vel) / dist)

        safe_dist = max(float(d_target), 0.02)
        los_rate = float((rel_pos[1] * rel_vel[0] - rel_pos[0] * rel_vel[1]) / (safe_dist ** 2))
        return closing_rate, los_unit.astype(np.float32), los_rate

    def _update_obs(self, e_pos, psi_e, p_pos, psi_p, d_goal, d1, d2):
        p = self.params
        goal = np.array(p.goal_pos, dtype=np.float32)

        v_p1_vec = self._pursuer_speed_for_kinematics(0) * _dir_from_psi(float(psi_p[0]))
        v_p2_vec = self._pursuer_speed_for_kinematics(1) * _dir_from_psi(float(psi_p[1]))

        self.cr_g, self.los_g, self.los_rate_g = self._get_kinematics(
            e_pos, psi_e, goal, np.zeros(2, dtype=np.float32), d_goal
        )
        self.cr_1, los_1, self.los_rate_1 = self._get_kinematics(
            e_pos, psi_e, p_pos[0], v_p1_vec, d1
        )
        self.cr_2, los_2, self.los_rate_2 = self._get_kinematics(
            e_pos, psi_e, p_pos[1], v_p2_vec, d2
        )

        self.obs = np.array([
            d_goal / p.obs_scale + self._obs_noise(p.global_pos_noise / max(1e-6, p.obs_scale)),
            self.cr_g / 0.8 + self._obs_noise(p.global_rate_noise / 0.8),
            self.los_g[0] + self._obs_noise(p.global_pos_noise / max(d_goal, 1.0)),
            self.los_g[1] + self._obs_noise(p.global_pos_noise / max(d_goal, 1.0)),
            self.los_rate_g / 0.1 + self._obs_noise(p.global_rate_noise / 0.1),
            d1 / p.obs_scale + self._obs_noise(p.global_pos_noise / max(1e-6, p.obs_scale)),
            self.cr_1 / 0.8 + self._obs_noise(p.global_rate_noise / 0.8),
            los_1[0] + self._obs_noise(p.global_pos_noise / max(d1, 1.0)),
            los_1[1] + self._obs_noise(p.global_pos_noise / max(d1, 1.0)),
            self.los_rate_1 / 0.1 + self._obs_noise(p.global_rate_noise / 0.1),
            d2 / p.obs_scale + self._obs_noise(p.global_pos_noise / max(1e-6, p.obs_scale)),
            self.cr_2 / 0.8 + self._obs_noise(p.global_rate_noise / 0.8),
            los_2[0] + self._obs_noise(p.global_pos_noise / max(d2, 1.0)),
            los_2[1] + self._obs_noise(p.global_pos_noise / max(d2, 1.0)),
            self.los_rate_2 / 0.1 + self._obs_noise(p.global_rate_noise / 0.1),
            float(_wrap_pi(psi_e + self._obs_noise(math.radians(float(p.global_heading_noise_deg)))) / math.pi),
            float(np.clip(self.a_ez / max(1e-6, self._current_a_max_ez()), -1.5, 1.5)),
        ], dtype=np.float32)

    def _fixed_guidance_accel_pn(self, e_pos, psi_e):
        p = self.params
        goal = np.array(p.goal_pos, dtype=np.float32)
        v_e = self._evader_speed_for_kinematics()
        a_max_ez = self._current_a_max_ez()
        ve_vec = v_e * _dir_from_psi(float(psi_e))

        dx = float(goal[0] - e_pos[0])
        dy = float(goal[1] - e_pos[1])
        dvx = -float(ve_vec[0])
        dvy = -float(ve_vec[1])

        r_sq = max(dx * dx + dy * dy, 1e-8)
        los_rate_g = (dy * dvx - dx * dvy) / r_sq

        az_pn = float(np.clip(
            -(p.pn_gain_evader * los_rate_g) * v_e,
            -a_max_ez,
            a_max_ez,
        ))
        return az_pn

    def _fixed_guidance_accel_lowspeed(self, e_pos, psi_e):
        p = self.params
        goal = np.array(p.goal_pos, dtype=np.float32)
        e_pos2, psi_e2, p_pos, psi_p = self._get_states()
        d_goal = float(np.linalg.norm(e_pos2 - goal))
        d1 = float(np.linalg.norm(e_pos2 - p_pos[0]))
        d2 = float(np.linalg.norm(e_pos2 - p_pos[1]))

        v_p1_vec = self._pursuer_speed_for_kinematics(0) * _dir_from_psi(float(psi_p[0]))
        v_p2_vec = self._pursuer_speed_for_kinematics(1) * _dir_from_psi(float(psi_p[1]))
        cr1, _, _ = self._get_kinematics(e_pos2, psi_e2, p_pos[0], v_p1_vec, d1)
        cr2, _, _ = self._get_kinematics(e_pos2, psi_e2, p_pos[1], v_p2_vec, d2)

        return lowspeed_vector_field_accel(
            e_pos=e_pos2,
            psi_e=psi_e2,
            p_pos=p_pos,
            goal_pos=goal,
            v_e=self._evader_speed_for_kinematics(),
            a_max=self._current_a_max_ez(),
            d_goal=d_goal,
            d1=d1,
            d2=d2,
            cr1=cr1,
            cr2=cr2,
            goal_w=float(getattr(p, "base_goal_w", 1.15)),
            avoid_w=float(getattr(p, "base_avoid_w", 1.30)),
            gap_w=float(getattr(p, "base_gap_w", 0.65)),
            near_goal_goal_w=float(getattr(p, "base_near_goal_goal_w", 1.70)),
            near_goal_avoid_w=float(getattr(p, "base_near_goal_avoid_w", 0.75)),
            safe_radius=float(getattr(p, "base_safe_radius", 2.8)),
            heading_gain=float(getattr(p, "base_heading_gain", 1.25)),
        )

    def _fixed_guidance_accel(self, e_pos, psi_e):
        p = self.params
        guidance_base = str(getattr(p, "guidance_base", "pn")).lower()
        if guidance_base in ("lowspeed", "lowspeed_vf"):
            return self._fixed_guidance_accel_lowspeed(e_pos, psi_e)
        if guidance_base in ("lowspeed_weakpn", "lowspeed_vf_weakpn", "weakpn"):
            az_base = self._fixed_guidance_accel_lowspeed(e_pos, psi_e)
            az_pn = self._fixed_guidance_accel_pn(e_pos, psi_e)
            return float(np.clip(
                az_base + float(getattr(p, "base_pn_w", 0.10)) * az_pn,
                -self._current_a_max_ez(),
                self._current_a_max_ez(),
            ))
        return self._fixed_guidance_accel_pn(e_pos, psi_e)

    def _pursuer_guidance_los_rate(self, k: int, e_pos, psi_e, p_pos, psi_p, ve_vec, vp_vec) -> float:
        dx = float(e_pos[0] - p_pos[k, 0])
        dy = float(e_pos[1] - p_pos[k, 1])
        dvx = float(ve_vec[0] - vp_vec[0])
        dvy = float(ve_vec[1] - vp_vec[1])

        r_sq = max(dx ** 2 + dy ** 2, 1e-8)
        return float((dy * dvx - dx * dvy) / r_sq)

    def _pursuer_sensor_los_rate(self, k: int, e_pos, psi_e, p_pos, psi_p, ve_vec, vp_vec) -> float:
        p = self.params
        rel = np.asarray(e_pos, dtype=np.float32) - np.asarray(p_pos[k], dtype=np.float32)
        dist_true = max(float(np.linalg.norm(rel)), 1e-6)
        bearing_world = math.atan2(float(rel[1]), float(rel[0]))
        bearing_body = float(_wrap_pi(bearing_world - float(psi_p[k])))

        if dist_true > float(p.pursuer_sensor_range):
            return 0.0
        if abs(bearing_body) > math.radians(float(p.pursuer_sensor_fov_deg)) * 0.5:
            return 0.0
        if float(p.pursuer_sensor_dropout) > 0.0 and self._rng.random() < float(p.pursuer_sensor_dropout):
            return 0.0

        dist_meas = max(0.02, dist_true + float(self._rng.normal(0.0, float(p.pursuer_sensor_range_noise))))
        bearing_meas = bearing_body + math.radians(float(self._rng.normal(0.0, float(p.pursuer_sensor_bearing_noise_deg))))
        los_world = float(_wrap_pi(float(psi_p[k]) + bearing_meas))
        rel_meas = dist_meas * np.array([math.cos(los_world), math.sin(los_world)], dtype=np.float32)
        rel_vel = np.asarray(ve_vec, dtype=np.float32) - np.asarray(vp_vec, dtype=np.float32)

        los_rate = float((rel_meas[1] * rel_vel[0] - rel_meas[0] * rel_vel[1]) / max(dist_meas * dist_meas, 1e-8))
        los_rate += float(self._rng.normal(0.0, float(p.pursuer_sensor_rate_noise)))
        return los_rate

    def reset(self, seed: Optional[int] = None, options=None):
        super().reset(seed=seed)

        if seed is not None:
            self._rng = np.random.default_rng(int(seed))
            random.seed(int(seed))
            np.random.seed(int(seed))

        p = self.params
        s = p.scale_factor
        goal = np.array(p.goal_pos, dtype=np.float32)

        self._step_count = 0
        self.a_ez = 0.0
        self.prev_a_cmd = 0.0
        self._last_uz = 0.0
        delay_len = max(1, int(p.action_delay_steps) + 1) if bool(p.realistic_env) else 1
        self._action_delay_buffer = [0.0 for _ in range(delay_len)]
        if bool(p.realistic_env):
            self._episode_v_e = float(p.v_e * self._rand_scale(p.speed_randomization))
            self._episode_v_p_base = float(p.v_p_base * self._rand_scale(p.speed_randomization))
            self._episode_a_max_ez = float(p.a_max_ez * self._rand_scale(p.accel_randomization))
            self._episode_a_max_pz = float(p.a_max_pz * self._rand_scale(p.accel_randomization))
            self._episode_tau_ez = float(max(1e-3, p.tau_ez * self._rand_scale(p.tau_randomization)))
            self._episode_actuator_bias = float(self._rng.normal(0.0, float(p.actuator_bias_std)))
            yaw_rate_frac = max(0.0, float(p.yaw_rate_scale_randomization))
            self._episode_yaw_rate_scale_e = float(self._rng.uniform(1.0 - yaw_rate_frac, 1.0 + yaw_rate_frac))
            self._episode_yaw_rate_scale_p = self._rng.uniform(
                1.0 - yaw_rate_frac,
                1.0 + yaw_rate_frac,
                size=2,
            ).astype(np.float32)
            slip_std = math.radians(float(p.slip_angle_std_deg))
            self._episode_slip_angle_e = float(self._rng.normal(0.0, slip_std))
            self._episode_slip_angle_p = self._rng.normal(0.0, slip_std, size=2).astype(np.float32)
            self._episode_v_noise_e = float(self._rng.normal(0.0, float(p.velocity_noise_std)))
            self._episode_v_noise_p = self._rng.normal(0.0, float(p.velocity_noise_std), size=2).astype(np.float32)
            tire_frac = max(0.0, float(p.tire_friction_randomization))
            self._episode_mu_lat = float(max(0.05, p.tire_dynamic_friction * self._rng.uniform(1.0 - tire_frac, 1.0 + tire_frac)))
            self._episode_mu_long = float(max(0.05, p.tire_dynamic_friction * self._rng.uniform(1.0 - tire_frac, 1.0 + tire_frac)))
            yaw_inertia_frac = max(0.0, float(p.yaw_inertia_randomization))
            self._episode_yaw_inertia_scale_e = float(self._rng.uniform(1.0 - yaw_inertia_frac, 1.0 + yaw_inertia_frac))
            self._episode_yaw_inertia_scale_p = self._rng.uniform(
                1.0 - yaw_inertia_frac,
                1.0 + yaw_inertia_frac,
                size=2,
            ).astype(np.float32)
        else:
            self._episode_v_e = float(p.v_e)
            self._episode_v_p_base = float(p.v_p_base)
            self._episode_a_max_ez = float(p.a_max_ez)
            self._episode_a_max_pz = float(p.a_max_pz)
            self._episode_tau_ez = float(p.tau_ez)
            self._episode_actuator_bias = 0.0
            self._episode_yaw_rate_scale_e = 1.0
            self._episode_yaw_rate_scale_p = np.ones(2, dtype=np.float32)
            self._episode_slip_angle_e = 0.0
            self._episode_slip_angle_p = np.zeros(2, dtype=np.float32)
            self._episode_v_noise_e = 0.0
            self._episode_v_noise_p = np.zeros(2, dtype=np.float32)
            self._episode_mu_lat = float(p.tire_dynamic_friction)
            self._episode_mu_long = float(p.tire_dynamic_friction)
            self._episode_yaw_inertia_scale_e = 1.0
            self._episode_yaw_inertia_scale_p = np.ones(2, dtype=np.float32)

        diff01 = float(np.clip(self.difficulty, 0.0, 1.2))
        num_pursuers = int(getattr(p, "m1_num_pursuers", 2))
        if num_pursuers not in (1, 2):
            raise ValueError(f"m1_num_pursuers must be 1 or 2, got {num_pursuers}")
        if bool(getattr(p, "m1_brick_scene", False)):
            half = 0.5 * float(p.m1_field_tiles) * float(p.m1_tile_size)
            margin = float(p.m1_start_margin_tiles) * float(p.m1_tile_size)
            start = np.array([-half + margin, -half + margin], dtype=np.float32)
            goal = np.array([half - margin, half - margin], dtype=np.float32)
            p.goal_pos = (float(goal[0]), float(goal[1]))
            p.bound_r = float(half)
            p.obs_scale = float(p.m1_field_tiles) * float(p.m1_tile_size)

            e_pos = start + self._rng.uniform(
                -float(p.m1_pos_noise),
                float(p.m1_pos_noise),
                size=2,
            ).astype(np.float32)
            if bool(p.realistic_env):
                e_pos += self._rng.normal(0.0, float(p.initial_pose_noise), size=2).astype(np.float32)
            e_pos += np.array([float(p.m1_evader_offset_x), float(p.m1_evader_offset_y)], dtype=np.float32)

            path = goal - start
            path = path / max(1e-6, float(np.linalg.norm(path)))
            normal = np.array([-path[1], path[0]], dtype=np.float32)
            p_pos = np.zeros((2, 2), dtype=np.float32)
            scene_distribution = str(getattr(p, "m1_scene_distribution", "legacy"))
            self._scene_v6_info = {
                "scene_distribution": scene_distribution,
                "scene_formation": "legacy",
                "scene_s1_m": float("nan"),
                "scene_l1_m": float("nan"),
                "scene_s2_m": float("nan"),
                "scene_l2_m": float("nan"),
                "scene_mirror": 0,
            }
            if scene_distribution.startswith("formation_v6_"):
                if bool(getattr(p, "paired_scene_resets", False)) and self._paired_formation is not None:
                    formation = self._paired_formation
                    self._paired_formation = None
                    self._scene_pair_index = 1
                else:
                    formation = sample_formation(self._rng, num_pursuers, scene_distribution)
                    if bool(getattr(p, "paired_scene_resets", False)):
                        self._paired_formation = mirror_formation(formation)
                        self._scene_pair_id += 1
                        self._scene_pair_index = 0
                self._scene_v6_info.update(scene_v6_as_dict(formation))
                self._scene_v6_info.update({
                    "scene_pair_id": int(self._scene_pair_id),
                    "scene_pair_index": int(self._scene_pair_index),
                    "paired_scene_resets": bool(getattr(p, "paired_scene_resets", False)),
                })
                p_pos[0] = e_pos + float(formation.s1) * path + float(formation.l1) * normal
                if num_pursuers == 2:
                    p_pos[1] = e_pos + float(formation.s2) * path + float(formation.l2) * normal
                if bool(p.realistic_env):
                    p_pos[:num_pursuers] += self._rng.normal(
                        0.0, float(p.initial_pose_noise), size=(num_pursuers, 2)
                    ).astype(np.float32)
                if num_pursuers == 1:
                    parking = float(p.bound_r) + max(
                        float(getattr(p, "pursuer_sensor_range_max", 16.0)),
                        float(getattr(p, "camera_range", 4.0)),
                    ) + 1.0
                    p_pos[1] = np.array([parking, -parking], dtype=np.float32)
            elif num_pursuers == 1:
                dist = float(p.m1_pursuer_distance) + float(
                    self._rng.uniform(-float(p.m1_pursuer_distance_noise), float(p.m1_pursuer_distance_noise))
                )
                center = float(getattr(p, "m1_single_pursuer_angle_center_deg", 0.0))
                noise = float(getattr(p, "m1_single_pursuer_angle_noise_deg", 8.0))
                angle = math.radians(center + float(self._rng.uniform(-noise, noise)))
                p_pos[0] = e_pos + dist * (math.cos(angle) * path + math.sin(angle) * normal)
                if bool(p.realistic_env):
                    p_pos[0] += self._rng.normal(0.0, float(p.initial_pose_noise), size=2).astype(np.float32)
                parking = float(p.bound_r) + max(
                    float(getattr(p, "pursuer_sensor_range_max", 16.0)),
                    float(getattr(p, "camera_range", 4.0)),
                ) + 1.0
                p_pos[1] = np.array([parking, -parking], dtype=np.float32)
            else:
                dist = float(p.m1_pursuer_distance) + float(
                    self._rng.uniform(-float(p.m1_pursuer_distance_noise), float(p.m1_pursuer_distance_noise))
                )
                angle = math.radians(
                    float(p.m1_intercept_angle_deg)
                    + float(self._rng.uniform(-float(p.m1_intercept_angle_noise_deg), float(p.m1_intercept_angle_noise_deg)))
                )
                p_pos[0] = e_pos + dist * (math.cos(angle) * path + math.sin(angle) * normal)
                p_pos[1] = e_pos + dist * (math.cos(angle) * path - math.sin(angle) * normal)
                if bool(p.realistic_env):
                    p_pos += self._rng.normal(0.0, float(p.initial_pose_noise), size=(2, 2)).astype(np.float32)
        else:
            diff01 = float(np.clip(self.difficulty, 0.6, 1.2))
            ease = max(0.0, 1.0 - diff01)

            y_e = float(self._rng.uniform(-(1200.0 + 300.0 * diff01) * s, (1200.0 + 300.0 * diff01) * s))
            e_pos = np.array([0.0, y_e], dtype=np.float32)
            if bool(p.realistic_env):
                e_pos += self._rng.normal(0.0, float(p.initial_pose_noise), size=2).astype(np.float32)

            x_p = (3000.0 + 1800.0 * ease) * s
            y_center = float(self._rng.uniform(-(250.0 + 150.0 * diff01) * s, (250.0 + 150.0 * diff01) * s))
            y_sep = float(self._rng.uniform((1100.0 + 200.0 * ease) * s, (1900.0 + 500.0 * ease) * s))
            p_pos = np.zeros((2, 2), dtype=np.float32)
            p_pos[0] = np.array([x_p, y_center + y_sep], dtype=np.float32)
            p_pos[1] = np.array([x_p, y_center - y_sep], dtype=np.float32)
            if bool(p.realistic_env):
                p_pos += self._rng.normal(0.0, float(p.initial_pose_noise), size=(2, 2)).astype(np.float32)
            if num_pursuers == 1:
                parking = float(p.bound_r) + max(
                    float(getattr(p, "pursuer_sensor_range_max", 16.0)),
                    float(getattr(p, "camera_range", 4.0)),
                ) + 1.0
                p_pos[1] = np.array([parking, -parking], dtype=np.float32)

        psi_goal = _los_psi(goal - e_pos)
        heading_span_deg = float(p.initial_yaw_span_deg) if float(p.initial_yaw_span_deg) > 0.0 else 20.0 + 30.0 * diff01
        if p.fixed_initial_yaw_offset_deg is None:
            psi_e = _wrap_pi(psi_goal + float(self._rng.uniform(-math.radians(heading_span_deg), math.radians(heading_span_deg))))
        else:
            psi_e = _wrap_pi(psi_goal + math.radians(float(p.fixed_initial_yaw_offset_deg)))
        if bool(p.realistic_env) and p.fixed_initial_yaw_offset_deg is None:
            psi_e = _wrap_pi(psi_e + self._obs_noise(math.radians(float(p.initial_heading_noise_deg))))

        psi_p = np.zeros(2, dtype=np.float32)
        for k in range(2):
            psi_p[k] = _wrap_pi(_los_psi(e_pos - p_pos[k]))
            if bool(p.realistic_env):
                psi_p[k] = _wrap_pi(float(psi_p[k]) + self._obs_noise(math.radians(float(p.initial_heading_noise_deg))))

        self._set_car_pose(self.evader, e_pos, psi_e)
        self._set_car_pose(self.p1, p_pos[0], float(psi_p[0]))
        self._set_car_pose(self.p2, p_pos[1], float(psi_p[1]))
        self._v_e_state = self._realistic_speed(self._current_v_e(), self._episode_v_noise_e)
        self._v_p_state = np.array([
            self._realistic_speed(self._current_v_p_base() * self.difficulty, float(self._episode_v_noise_p[0])),
            self._realistic_speed(self._current_v_p_base() * self.difficulty, float(self._episode_v_noise_p[1])),
        ], dtype=np.float32)
        self._yaw_rate_e_state = 0.0
        self._yaw_rate_p_state = np.zeros(2, dtype=np.float32)
        obs_delay_len = max(1, int(p.sensor_latency_steps) + 1) if bool(p.realistic_env) else 1
        self._obs_delay_buffer = [np.zeros(17, dtype=np.float32) for _ in range(obs_delay_len)]

        self.world.step(render=False)

        e_pos, psi_e, p_pos, psi_p = self._get_states()

        d_goal = float(np.linalg.norm(e_pos - goal))
        d1 = float(np.linalg.norm(e_pos - p_pos[0]))
        d2 = float(np.linalg.norm(e_pos - p_pos[1]))
        dmin = min(d1, d2)

        self.prev_d_goal = d_goal
        self.prev_d1 = d1
        self.prev_d2 = d2
        self.prev_dmin = dmin
        if bool(getattr(p, "m1_brick_scene", False)):
            self.prev_abs_y = self._m1_diag_lateral_abs(e_pos)
        else:
            self.prev_abs_y = abs(float(e_pos[1]))

        self._update_obs(e_pos, psi_e, p_pos, psi_p, d_goal, d1, d2)
        if bool(p.realistic_env):
            self._obs_delay_buffer = [self.obs.copy() for _ in range(len(self._obs_delay_buffer))]

        info = {
            "done_goal": False,
            "done_caught": False,
            "done_oob": False,
            "mode": self.mode,
            "goal_r": float(p.goal_r),
            "capture_r": float(p.capture_r),
            "difficulty": float(self.difficulty),
            **getattr(self, "_scene_v6_info", {}),
        }
        return self.obs.copy(), info

    def step(self, action):
        p = self.params
        self._step_count += 1

        act = np.asarray(action, dtype=np.float32).reshape(-1)
        uz = float(act[0]) if act.shape[0] > 0 else 0.0
        uz = float(np.clip(uz, -1.0, 1.0))
        if bool(p.realistic_env):
            if abs(uz) < float(p.action_deadband):
                uz = 0.0
            if float(p.action_noise_std) > 0.0:
                uz += float(self._rng.normal(0.0, float(p.action_noise_std)))
            uz += float(self._episode_actuator_bias)
            max_du = float(p.action_rate_limit) * float(p.policy_dt)
            uz = float(np.clip(uz, self._last_uz - max_du, self._last_uz + max_du))
            self._last_uz = float(np.clip(uz, -1.0, 1.0))
            self._action_delay_buffer.append(self._last_uz)
            uz = float(self._action_delay_buffer.pop(0))
        uz = float(np.clip(uz, -1.0, 1.0))

        e_pos, psi_e, p_pos, psi_p = self._get_states()

        if self.mode == "model1":
            az_pn = 0.0
            az_cmd = uz * self._current_a_max_ez()
        else:
            az_pn = self._fixed_guidance_accel(e_pos, psi_e)
            base_beta = float(getattr(p, "base_beta", 1.0))
            policy_scale = float(getattr(p, "policy_scale", getattr(p, "res_scale", 1.0)))
            az_cmd = float(np.clip(
                base_beta * az_pn + uz * self._current_a_max_ez() * policy_scale,
                -self._current_a_max_ez(),
                self._current_a_max_ez(),
            ))

        jerk_cost = 0.5 * ((az_cmd - self.prev_a_cmd) ** 2) / max(1e-8, self._current_a_max_ez() ** 2)
        self.prev_a_cmd = az_cmd

        # 一阶执行器响应
        self.a_ez += p.policy_dt * (az_cmd - self.a_ez) / self._current_tau_ez()
        self.a_ez = self._traction_limited_lat_accel(
            float(np.clip(self.a_ez, -self._current_a_max_ez(), self._current_a_max_ez()))
        )

        # evader 的期望航向角速度
        psi_dot_e = -self.a_ez / max(1e-6, self._current_v_e())
        if bool(getattr(p, "m1_brick_scene", False)):
            psi_dot_e = float(np.clip(psi_dot_e, -float(p.m1_max_yaw_rate), float(p.m1_max_yaw_rate)))
        if bool(p.realistic_env):
            psi_dot_e *= float(self._episode_yaw_rate_scale_e)

        # pursuer PN
        v_p = float(self._current_v_p_base() * self.difficulty)
        ve_vec = self._evader_speed_for_kinematics() * _dir_from_psi(float(psi_e))
        psi_dot_p = np.zeros(2, dtype=np.float32)
        az_cmd_p_arr = np.zeros(2, dtype=np.float32)

        for k in range(2):
            vp_speed = self._pursuer_speed_for_kinematics(k)
            vp_vec = vp_speed * _dir_from_psi(float(psi_p[k]))
            if bool(getattr(p, "m1_brick_scene", False)) and bool(getattr(p, "pursuer_sensor_guidance", True)):
                los_rate = self._pursuer_sensor_los_rate(k, e_pos, psi_e, p_pos, psi_p, ve_vec, vp_vec)
            else:
                los_rate = self._pursuer_guidance_los_rate(k, e_pos, psi_e, p_pos, psi_p, ve_vec, vp_vec)

            az_cmd_p = float(np.clip(
                -v_p * (p.pn_gain_pursuer * los_rate),
                -self._current_a_max_pz(),
                self._current_a_max_pz(),
            ))

            az_cmd_p = self._traction_limited_lat_accel(az_cmd_p)
            az_cmd_p_arr[k] = float(az_cmd_p)
            psi_dot_p[k] = -az_cmd_p / max(1e-6, vp_speed)
            if bool(p.realistic_env):
                psi_dot_p[k] *= float(self._episode_yaw_rate_scale_p[k])

        n_sub = max(1, int(round(p.policy_dt / p.physics_dt)))

        for _ in range(n_sub):
            e_pos_now, psi_e_now, p_pos_now, psi_p_now = self._get_states()
            dt = float(p.physics_dt)
            self._v_e_state = self._advance_speed_state(
                self._v_e_state,
                self._realistic_speed(self._current_v_e(), self._episode_v_noise_e),
                dt,
            )
            self._v_p_state[0] = self._advance_speed_state(
                float(self._v_p_state[0]),
                self._realistic_speed(v_p, float(self._episode_v_noise_p[0])),
                dt,
            )
            self._v_p_state[1] = self._advance_speed_state(
                float(self._v_p_state[1]),
                self._realistic_speed(v_p, float(self._episode_v_noise_p[1])),
                dt,
            )
            if bool(p.realistic_env):
                self._yaw_rate_e_state = self._advance_first_order(
                    self._yaw_rate_e_state,
                    psi_dot_e,
                    dt,
                    self._effective_yaw_tau(float(self._episode_yaw_inertia_scale_e)),
                )
                self._yaw_rate_p_state[0] = self._advance_first_order(
                    float(self._yaw_rate_p_state[0]),
                    float(psi_dot_p[0]),
                    dt,
                    self._effective_yaw_tau(float(self._episode_yaw_inertia_scale_p[0])),
                )
                self._yaw_rate_p_state[1] = self._advance_first_order(
                    float(self._yaw_rate_p_state[1]),
                    float(psi_dot_p[1]),
                    dt,
                    self._effective_yaw_tau(float(self._episode_yaw_inertia_scale_p[1])),
                )
            else:
                self._yaw_rate_e_state = float(psi_dot_e)
                self._yaw_rate_p_state = psi_dot_p.astype(np.float32)

            evader_psi_cmd = psi_e_now + (
                self._episode_slip_angle_e + self._dynamic_slip_angle(self.a_ez)
                if bool(p.realistic_env) else 0.0
            )
            p1_psi_cmd = float(psi_p_now[0]) + (
                float(self._episode_slip_angle_p[0]) + self._dynamic_slip_angle(float(az_cmd_p_arr[0]))
                if bool(p.realistic_env) else 0.0
            )
            p2_psi_cmd = float(psi_p_now[1]) + (
                float(self._episode_slip_angle_p[1]) + self._dynamic_slip_angle(float(az_cmd_p_arr[1]))
                if bool(p.realistic_env) else 0.0
            )
            self._set_car_velocity(
                self.evader,
                evader_psi_cmd,
                float(self._v_e_state),
                float(self._yaw_rate_e_state),
            )
            self._set_car_velocity(
                self.p1,
                p1_psi_cmd,
                float(self._v_p_state[0]),
                float(self._yaw_rate_p_state[0]),
            )
            self._set_car_velocity(
                self.p2,
                p2_psi_cmd,
                float(self._v_p_state[1]),
                float(self._yaw_rate_p_state[1]),
            )

            self.world.step(render=self.render)

        e_pos, psi_e, p_pos, psi_p = self._get_states()

        goal = np.array(p.goal_pos, dtype=np.float32)
        d_goal = float(np.linalg.norm(e_pos - goal))
        d1 = float(np.linalg.norm(e_pos - p_pos[0]))
        d2 = float(np.linalg.norm(e_pos - p_pos[1]))
        dmin = min(d1, d2)

        done_goal = bool(d_goal <= p.goal_r)
        done_caught = bool((d1 <= p.capture_r) or (d2 <= p.capture_r))
        if bool(getattr(p, "m1_brick_scene", False)):
            done_oob = bool(max(abs(float(e_pos[0])), abs(float(e_pos[1]))) > float(p.bound_r))
        else:
            done_oob = bool(float(np.linalg.norm(e_pos)) > p.bound_r)

        self._update_obs(e_pos, psi_e, p_pos, psi_p, d_goal, d1, d2)
        if bool(p.realistic_env) and self._obs_delay_buffer:
            measured_obs = self.obs.copy()
            self._obs_delay_buffer.append(measured_obs)
            self.obs = self._obs_delay_buffer.pop(0).copy()

        reward = 0.0

        if done_oob:
            reward -= p.R_OOB
        elif done_goal:
            reward += p.R_GOAL
        elif done_caught:
            reward -= p.R_CAUGHT
        else:
            reward -= p.step_cost

            ve_vec_now = self._evader_speed_for_kinematics() * _dir_from_psi(float(psi_e))
            v_e_unit = ve_vec_now / max(self._evader_speed_for_kinematics(), 1e-6)
            alignment = float(np.dot(v_e_unit, self.los_g))

            progress_term = (self.prev_d_goal - d_goal) / max(1e-6, self._evader_speed_for_kinematics() * p.policy_dt)
            safety_term = (dmin - self.prev_dmin) / max(1e-6, p.obs_scale)

            reward += p.align_w * (alignment - 1.0)
            reward += p.progress_w * progress_term
            reward -= p.los_rate_goal_w * min(abs(self.los_rate_g), 2.0)

            if d_goal < p.near_goal_radius:
                near_frac = (p.near_goal_radius - d_goal) / max(1e-6, p.near_goal_radius)
                reward += p.near_goal_w * near_frac
                reward += p.near_goal_time_w * near_frac / max(1.0, float(self.max_episode_steps))
                reward += p.near_goal_heading_w * max(0.0, alignment) * near_frac

            if bool(getattr(p, "m1_brick_scene", False)):
                abs_y_now = self._m1_diag_lateral_abs(e_pos)
            else:
                abs_y_now = abs(float(e_pos[1]))
            reward += p.centerline_y_w * ((self.prev_abs_y - abs_y_now) / max(1e-6, p.obs_scale))
            reward += p.safety_w * safety_term

            # If the evader is in immediate danger, prioritize opening distance over
            # aggressively cutting straight toward the goal.
            if dmin < p.danger_r:
                reward -= 0.8 * max(progress_term, 0.0)

            improving_1 = (d1 - self.prev_d1) > 0.0
            improving_2 = (d2 - self.prev_d2) > 0.0

            if self.cr_1 < 0 and d1 < p.danger_r:
                urgency = math.exp(-d1 / max(1e-6, 1.5))
                if improving_1:
                    reward += abs(self.los_rate_1) * urgency * p.danger_w
                reward -= p.danger_dist_penalty_w / (d1 / max(1e-6, 0.15) + 1.0)

            if self.cr_2 < 0 and d2 < p.danger_r:
                urgency = math.exp(-d2 / max(1e-6, 1.5))
                if improving_2:
                    reward += abs(self.los_rate_2) * urgency * p.danger_w
                reward -= p.danger_dist_penalty_w / (d2 / max(1e-6, 0.15) + 1.0)

            reward -= p.ctrl_cost * ((self.a_ez / max(1e-6, self._current_a_max_ez())) ** 2)
            reward -= p.jerk_cost_w * jerk_cost
            reward -= 0.01 * (uz ** 2)

        self.prev_d_goal = d_goal
        self.prev_d1 = d1
        self.prev_d2 = d2
        self.prev_dmin = dmin
        if bool(getattr(p, "m1_brick_scene", False)):
            self.prev_abs_y = self._m1_diag_lateral_abs(e_pos)
        else:
            self.prev_abs_y = abs(float(e_pos[1]))

        terminated = bool(done_goal or done_caught)
        time_limit = bool(self._step_count >= self.max_episode_steps)
        truncated = bool(done_oob or (time_limit and not terminated))

        if done_goal and p.goal_time_w > 0:
            remaining = float(self.max_episode_steps - self._step_count)
            reward += float(p.goal_time_w) * (remaining / float(self.max_episode_steps))

        info: Dict[str, object] = {
            "done_goal": done_goal,
            "done_caught": done_caught,
            "done_oob": done_oob,
            "mode": self.mode,
            "d_goal": d_goal,
            "d1": d1,
            "d2": d2,
            "dmin": dmin,
            "difficulty": float(self.difficulty),
            "uz": float(uz),
            "az_cmd": float(az_cmd),
            "az_pn": float(az_pn),
            "psi_e": float(psi_e),
            "a_ez": float(self.a_ez),
            "e_x": float(e_pos[0]),
            "e_y": float(e_pos[1]),
            "p1_x": float(p_pos[0, 0]),
            "p1_y": float(p_pos[0, 1]),
            "p2_x": float(p_pos[1, 0]),
            "p2_y": float(p_pos[1, 1]),
            "goal_x": float(goal[0]),
            "goal_y": float(goal[1]),
        }

        if time_limit and (not terminated) and (not done_oob):
            info["done_timeout"] = True
            info["TimeLimit.truncated"] = True
            reward -= float(p.R_TIMEOUT)
            if p.timeout_dist_w > 0:
                reward -= float(p.timeout_dist_w) * (d_goal / float(p.obs_scale))
            if dmin < p.danger_r:
                reward -= 120.0 * ((p.danger_r - dmin) / max(1e-6, p.danger_r))
        else:
            info["done_timeout"] = False

        reward = float(np.clip(reward, -1000.0, 1000.0))
        return self.obs.copy(), reward, terminated, truncated, info

    def close(self):
        try:
            self.world.stop()
        except Exception:
            pass
