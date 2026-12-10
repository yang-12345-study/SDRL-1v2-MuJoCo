# -*- coding: utf-8 -*-
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Optional

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except Exception:
    import gym  # type: ignore
    from gym import spaces  # type: ignore


# 将角度限制在 [-pi, pi] 之间，确保留在主值区间
def _wrap_pi(x: float) -> float:
    return (x + math.pi) % (2 * math.pi) - math.pi

# 将数值 x 限制在 [lo, hi] 范围内
def _clip(x: float, lo: float, hi: float) -> float:
    return float(min(max(x, lo), hi))

# 根据偏航角(psi)和俯仰角(theta)计算三维空间中的单位方向向量
def _dir_from_angles(theta: float, psi: float) -> np.ndarray:
    cth = math.cos(theta)
    return np.array([
        cth * math.cos(psi),  # X轴分量
        math.sin(theta),      # Y轴分量，表示高度
        -cth * math.sin(psi), # Z轴分量
    ], dtype=np.float32)

# 根据三维向量计算视线(Line-Of-Sight, LOS)的俯仰角和偏航角
def _los_angles(vec: np.ndarray) -> tuple[float, float]:
    x, y, z = float(vec[0]), float(vec[1]), float(vec[2])
    # 水平面（X-Z 平面）上的投影长度
    r_h = math.hypot(x, z)
    # 俯仰角：Y轴分量与水平投影长度的反正切
    theta = math.atan2(y, max(1e-9, r_h))
    # 偏航角：Z轴分量（带负号）与X轴分量的反正切
    psi = math.atan2(-z, x)
    return theta, psi


@dataclass
class PursuitEvasion3DNoPNParams:
    # ===== 步长与时间控制 =====
    dt: float = 0.05  # 物理仿真的时间步长 (秒)

    # ===== 逃避者 (Evader)：纯强化学习控制 =====
    v_e: float = 200.0        # 逃避者的恒定速度
    tau_ey: float = 0.2       # Y轴方向的加速度一阶延迟时间常数
    tau_ez: float = 0.2       # Z轴方向的加速度一阶延迟时间常数
    a_max_ey: float = 100.0   # Y轴最大加速度限制
    a_max_ez: float = 100.0   # Z轴最大加速度限制
    theta_e_limit: float = math.radians(80.0) # 逃避者最大极限俯仰角(限制在80度以内)

    # ===== 追踪者 (Pursuers)：硬约束，采用特定导引律 =====
    v_p_base: float = 150.0   # 追踪者的基础速度
    a_max_py: float = 80.0    # 追踪者Y轴最大加速度限制
    a_max_pz: float = 80.0    # 追踪者Z轴最大加速度限制
    theta_p_limit: float = math.radians(80.0) # 追踪者最大极限俯仰角

    # ===== 场景与环境设置 =====
    bound_r: float = 12000.0  # 游戏场景的最大边界半径（逃逸此范围算失败或出界）
    capture_r: float = 80.0   # 捕捉半径：追捕者距离逃避者小于此值算抓住
    goal_pos: tuple[float, float, float] = (9000.0, 0.0, 0.0) # 逃避者的目标位置(终点)
    goal_r: float = 300.0     # 目标点的容差距离，进入此范围算到达目标
    scale: float = 10000.0    # 用于观测值归一化的距离尺度参数

    # ===== 强化学习奖励设置 =====
    R_GOAL: float = 1000.0    # 成功到达终点的奖励
    R_CAUGHT: float = 220.0   # 逃避者被抓住的惩罚值(作为负奖励)
    R_OOB: float = 220.0      # Out of Bound(出界)的惩罚值
    R_TIMEOUT: float = 500.0  # 超时未能到达终点的惩罚值
    goal_time_w: float = 1000.0 # 越快到达目标，获得的额外时间奖励权重
    timeout_dist_w: float = 400.0 # 超时后，距离目标越远扣除越多的权重

    # ===== 步进控制与平滑度惩罚 =====
    step_cost: float = 0.05   # 每存活一个时间步的固有生存消耗（促使尽快完成任务）
    ctrl_cost: float = 0.08   # 控制指令输出过大的惩罚系数
    jerk_cost_w: float = 0.08 # 指令切换过猛（即急动度Jerk）的惩罚系数

    # ===== 辅助奖励函数权重（用于密集奖励设计，指导Agent学习） =====
    progress_w: float = 1.5   # 朝着目标逐步靠近的奖励权重
    align_w: float = 0.8      # 速度方向与目标视线对齐的奖励权重
    los_rate_goal_w: float = 0.5 # 与目标之间视线旋转率过大的惩罚权重
    centerline_y_w: float = 0.35 # 促使回归Y轴中心线的奖励权重（避免Y轴偏差）
    centerline_z_w: float = 0.35 # 促使回归Z轴中心线的奖励权重（避免高度Z轴偏差）
    safety_w: float = 0.25    # 远离追踪者（保持安全距离）的奖励权重

    danger_r: float = 1500.0  # 危险半径：追逃距离小于该值开启惩罚机制
    danger_w: float = 1.0     # 危险区内，为了避开追踪者所需的防御奖励权重
    danger_dist_penalty_w: float = 0.5 # 危险区内的距离反比例惩罚权重


class _Core3DNoPN:
    """
    该类实现了 1对2（一个逃避者，两个追踪者）的三维空间追逃物理核心逻辑。
    不使用固定导引律（例如纯比例导引PN）控制逃避者，而是暴露给RL算法输出纯控制指令。
    """
    def __init__(self, p: PursuitEvasion3DNoPNParams):
        self.p = p
        self.steps = 0 # 记录当前步数

        # 逃避者的状态 (Evader)
        self.e_pos = np.zeros(3, dtype=np.float32) # 逃避者三维坐标 (x,y,z)
        self.theta_e = 0.0 # 逃避者俯仰角
        self.psi_e = 0.0   # 逃避者偏航角
        self.a_ey = 0.0    # 逃避者当前Y方向实际加速度 (包含一阶延迟机制)
        self.a_ez = 0.0    # 逃避者当前Z方向实际加速度

        # 两个追踪者的状态 (Pursuers)
        self.p_pos = np.zeros((2, 3), dtype=np.float32) # 两架追踪者坐标
        self.theta_p = np.zeros(2, dtype=np.float32)    # 两架追踪者俯仰角
        self.psi_p = np.zeros(2, dtype=np.float32)      # 两架追踪者偏航角

        # 相对运动学几何状态
        self.cr_g = 0.0 # 逃避者与目标的闭合率 (Closing Rate)
        self.los_g = np.zeros(3, dtype=np.float32) # 指向目标的视线单位向量
        self.los_rate_g = np.zeros(3, dtype=np.float32) # 对目标的视线角速率
        
        self.cr_1 = 0.0 # 逃避者与追踪者1的闭合率
        self.cr_2 = 0.0 # 逃避者与追踪者2的闭合率
        self.los_rate_1 = np.zeros(3, dtype=np.float32) # 逃避者与追踪者1的视线速率
        self.los_rate_2 = np.zeros(3, dtype=np.float32) # 逃避者与追踪者2的视线速率

        self.prev_a_cmd = np.zeros(2, dtype=np.float32) # 上一时刻的控制指令 (用于计算急动度)
        self.obs = np.zeros(28, dtype=np.float32)       # 存储观测值的最终向量 (28维)

        # 记录前一时刻的项，用于计算各种进度的差分奖励 (Reward)
        self.prev_d_goal = 0.0
        self.prev_d1 = 0.0
        self.prev_d2 = 0.0
        self.prev_dmin = 0.0
        self.prev_abs_y = 0.0
        self.prev_abs_z = 0.0

    def reset(self, rng: np.random.Generator, difficulty: float = 1.0) -> np.ndarray:
        """
        初始化环境，采用“1v1 相对生成 -> 1v2 对称扩展”的构型。
        - 编队中心固定在 x=3000, y=0, z=0
        - 两个追踪者在 z 轴方向对称展开
        - 逃避者相对编队中心按“距离 + 方位角”生成（位于 x-z 平面）
        - 逃避者初始机头指向目标，并叠加 ±50° 偏航扰动
        - 两个追踪者初始机头均直接指向逃避者
        """
        self.steps = 0
        self.a_ey = 0.0
        self.a_ez = 0.0
        self.prev_a_cmd[:] = 0.0

        goal = np.array(self.p.goal_pos, dtype=np.float32)

        # 逃逸者固定在 x=0 平面上，y/z 随机分布；
        # 两个拦截者固定在 x=3000 平面上，并围绕随机编队中心中心对称展开。
        y_e = float(rng.uniform(-1500.0, 1500.0))
        z_e = float(rng.uniform(-1500.0, 1500.0))
        self.e_pos = np.array([0.0, y_e, z_e], dtype=np.float32)

        x_p = 3000.0
        y_center = float(rng.uniform(-400.0, 400.0))
        z_center = float(rng.uniform(-400.0, 400.0))
        y_sep = float(rng.uniform(800.0, 1700.0))
        z_sep = float(rng.uniform(800.0, 1700.0))

        self.p_pos[0] = np.array([x_p, y_center + y_sep, z_center + z_sep], dtype=np.float32)
        self.p_pos[1] = np.array([x_p, y_center - y_sep, z_center - z_sep], dtype=np.float32)

        # 逃逸者初始机头：朝向目标 + 有限偏航扰动
        _, ps = _los_angles(goal - self.e_pos)
        self.theta_e = 0.0
        self.psi_e = _wrap_pi(ps + float(rng.uniform(-math.radians(50.0), math.radians(50.0))))

        # 两个拦截者初始机头：严格指向逃逸者，不再附加角度噪声
        for k in range(2):
            thp, psp = _los_angles(self.e_pos - self.p_pos[k])
            self.theta_p[k] = _clip(thp, -self.p.theta_p_limit, self.p.theta_p_limit)
            self.psi_p[k] = _wrap_pi(psp)

        d_goal = float(np.linalg.norm(self.e_pos - goal))
        d1 = float(np.linalg.norm(self.e_pos - self.p_pos[0]))
        d2 = float(np.linalg.norm(self.e_pos - self.p_pos[1]))
        dmin = min(d1, d2)

        self.prev_d_goal = d_goal
        self.prev_d1 = d1
        self.prev_d2 = d2
        self.prev_dmin = dmin
        self.prev_abs_y = abs(float(self.e_pos[1]))
        self.prev_abs_z = abs(float(self.e_pos[2]))

        self._update_obs(d_goal, d1, d2, difficulty)
        return self.obs.copy()

    def _update_obs(self, d_goal: float, d1: float, d2: float, difficulty: float = 1.0) -> None:
        """
        观测状态 (Observation) 的核心更新器：提取 28维度 纯连续数值信息。
        提供给强化学习网络的网络输入以供策略评估。
        """
        p = self.p
        goal = np.array(p.goal_pos, dtype=np.float32)

        # 逃避者的固定速度标量与向量计算
        v_e_vec = p.v_e * _dir_from_angles(float(self.theta_e), float(self.psi_e))
        
        # 追踪者的当前速度向量，带游戏难度乘数缩放控制
        v_p = float(p.v_p_base * difficulty)
        v_p1_vec = v_p * _dir_from_angles(float(self.theta_p[0]), float(self.psi_p[0]))
        v_p2_vec = v_p * _dir_from_angles(float(self.theta_p[1]), float(self.psi_p[1]))

        # 获取各类物理视线特性的推导函数（复用代码，减少冗余）
        def get_kinematics(pos_target, vel_target, d_target):
            rel_pos = pos_target - self.e_pos      # 在直角坐标下的相对位置
            rel_vel = vel_target - v_e_vec         # 在直角坐标下的相对速度
            dist = max(d_target, 1e-4)
            los_unit = rel_pos / dist              # 视线(Line Of Sight)方向的单位向量
            closing_rate = float(np.dot(rel_pos, rel_vel) / dist) # 闭合率（相对速度沿视线方向）
            safe_dist = max(d_target, 20.0)
            # 视线角速率向量 (基于垂直分量除以视距得到)
            los_rate_vec = (rel_vel - closing_rate * los_unit) / safe_dist
            return closing_rate, los_unit, los_rate_vec

        # 计算 目标点、追踪者1、追踪者2 的详细运动学数据
        self.cr_g, self.los_g, self.los_rate_g = get_kinematics(goal, np.zeros(3, dtype=np.float32), d_goal)
        self.cr_1, los_1, self.los_rate_1 = get_kinematics(self.p_pos[0], v_p1_vec, d1)
        self.cr_2, los_2, self.los_rate_2 = get_kinematics(self.p_pos[1], v_p2_vec, d2)

        # 把这些信息统一拼装进一个具有良好归一化系数放缩的 numpy array 内 (28维)
        self.obs = np.concatenate([
            [d_goal / p.scale, self.cr_g / 400.0], self.los_g, self.los_rate_g / 0.1, # 到目标的特征
            [d1 / p.scale, self.cr_1 / 400.0], los_1, self.los_rate_1 / 0.1,          # 和追踪者1对抗的特征
            [d2 / p.scale, self.cr_2 / 400.0], los_2, self.los_rate_2 / 0.1,          # 和追踪者2对抗的特征
            [float(self.theta_e / math.pi), float(self.psi_e / math.pi)],             # 逃逸方本身的当前角度反馈
            [float(self.a_ey / p.a_max_ey), float(self.a_ez / p.a_max_ez)],           # 逃逸方当前的法向和横向加速度反馈
        ]).astype(np.float32)

    def step(self, uy: float, uz: float, difficulty: float = 1.0):
        """
        步进仿真系统，输入逃避方网络指令并产生下一步环境状态与反馈。
        :param uy: Actor网络输出的横向 (Y轴) 加速度指令 [-1.0 到 1.0] 的归一化浮点数
        :param uz: Actor网络输出的法向 (Z轴) 加速度指令 [-1.0 到 1.0] 的归一化浮点数
        """
        self.steps += 1
        p = self.p
        goal = np.array(p.goal_pos, dtype=np.float32)

        # 标准化和限制传入的控制值
        uy = float(np.clip(uy, -1.0, 1.0))
        uz = float(np.clip(uz, -1.0, 1.0))
        # 解码物理仿真层的目标加速度命令
        ay_cmd = uy * p.a_max_ey
        az_cmd = uz * p.a_max_ez

        # Jerk惩罚 (急动项: 两步控制信号之差). 用于改善机器摇摆不定的输出以达到更为平滑现实的操作轨迹
        jerk_cost = 0.5 * ((az_cmd - self.prev_a_cmd[0]) ** 2 + (ay_cmd - self.prev_a_cmd[1]) ** 2) / (p.a_max_ez ** 2)
        self.prev_a_cmd = np.array([az_cmd, ay_cmd], dtype=np.float32)

        # ====== 逃避者的动力学状态计算 =======
        # 一阶惯性时间延迟模块，使机动动作有真实物理中的系统惯性响应效果
        self.a_ey += p.dt * (ay_cmd - self.a_ey) / p.tau_ey
        self.a_ez += p.dt * (az_cmd - self.a_ez) / p.tau_ez
        self.a_ey = float(np.clip(self.a_ey, -p.a_max_ey, p.a_max_ey))
        self.a_ez = float(np.clip(self.a_ez, -p.a_max_ez, p.a_max_ez))

        # 根据运动学方程将加速度反解推算得出飞机所需的角变化速率
        cth = max(1e-6, math.cos(float(self.theta_e)))
        theta_dot = self.a_ey / max(1e-6, p.v_e)
        psi_dot = -self.a_ez / max(1e-6, p.v_e * cth)

        # 前移积分并计算位置
        self.theta_e = _clip(float(self.theta_e) + p.dt * theta_dot, -p.theta_e_limit, p.theta_e_limit)
        self.psi_e = _wrap_pi(float(self.psi_e) + p.dt * psi_dot)
        self.e_pos = self.e_pos + p.dt * p.v_e * _dir_from_angles(float(self.theta_e), float(self.psi_e))

        # ====== 追踪者的硬导引规律推进 =======
        v_p = float(p.v_p_base * difficulty)
        N_pursuer = 3.0 # 基于 比例导引(PN) 规律设置的参数，设定为较为常规的 N = 3
        ve_vec = p.v_e * _dir_from_angles(float(self.theta_e), float(self.psi_e))

        for k in range(2):
            vp_vec = v_p * _dir_from_angles(float(self.theta_p[k]), float(self.psi_p[k]))
            dx = float(self.e_pos[0] - self.p_pos[k, 0])
            dy = float(self.e_pos[1] - self.p_pos[k, 1])
            dz = float(self.e_pos[2] - self.p_pos[k, 2])
            dvx = float(ve_vec[0] - vp_vec[0])
            dvy = float(ve_vec[1] - vp_vec[1])
            dvz = float(ve_vec[2] - vp_vec[2])

            r_sq = max(dx ** 2 + dy ** 2 + dz ** 2, 1e-6)
            r_xz_sq = max(dx ** 2 + dz ** 2, 1e-6)
            r_xz = math.sqrt(r_xz_sq)

            ps_los_rate = (dz * dvx - dx * dvz) / r_xz_sq
            r_xz_dot = (dx * dvx + dz * dvz) / max(r_xz, 1e-6)
            th_los_rate = (r_xz * dvy - dy * r_xz_dot) / r_sq

            th_rate_cmd = N_pursuer * th_los_rate
            ps_rate_cmd = N_pursuer * ps_los_rate

            cth_p = max(1e-6, math.cos(float(self.theta_p[k])))
            ay_cmd_p = float(np.clip(v_p * th_rate_cmd, -p.a_max_py, p.a_max_py))
            az_cmd_p = float(np.clip(-v_p * cth_p * ps_rate_cmd, -p.a_max_pz, p.a_max_pz))


            th_rate_p = ay_cmd_p / max(1e-6, v_p)
            ps_rate_p = -az_cmd_p / max(1e-6, v_p * cth_p)

            self.theta_p[k] = _clip(float(self.theta_p[k]) + p.dt * th_rate_p, -p.theta_p_limit, p.theta_p_limit)
            self.psi_p[k] = _wrap_pi(float(self.psi_p[k]) + p.dt * ps_rate_p)
            self.p_pos[k] = self.p_pos[k] + p.dt * v_p * _dir_from_angles(float(self.theta_p[k]), float(self.psi_p[k]))

        # 计算并更新新本帧所有相关实体间的相对距离特征，进而用在评判结果
        d_goal = float(np.linalg.norm(self.e_pos - goal))
        d1 = float(np.linalg.norm(self.e_pos - self.p_pos[0]))
        d2 = float(np.linalg.norm(self.e_pos - self.p_pos[1]))
        dmin = min(d1, d2)

        # =========== 终结状态监控与判定 ==============
        done_goal = bool(d_goal <= p.goal_r)  # 逃护区命中(过关要求)
        done_caught = bool((d1 <= p.capture_r) or (d2 <= p.capture_r)) # 被对方扑获(失败要求)
        done_oob = bool(float(np.linalg.norm(self.e_pos)) > p.bound_r) # 行驶出规定边界半径(失败要求)

        self._update_obs(d_goal, d1, d2, difficulty)

        # =========== 奖励(Reward)打分方程评估模块 ===========
        reward = 0.0
        if done_oob:
            reward -= p.R_OOB     # 出界予以严重负惩罚
        elif done_goal:
            reward += p.R_GOAL    # 通关正高额激赏
        elif done_caught:
            reward -= p.R_CAUGHT  # 失败负惩罚
        else:
            reward -= p.step_cost # 每帧的负环境消耗用于催动网络提高用时缩短效应

            # 鼓励逃避者飞行机头正确向终点保持指向
            v_e_unit = ve_vec / max(p.v_e, 1e-6)
            alignment = float(np.dot(v_e_unit, self.los_g))
            reward += p.align_w * (alignment - 1.0)

            # 鼓励直线进步 (Progress reward, 本回合距离与前一次相对接程度比值判断是否缩减逼近终区)
            reward += p.progress_w * ((self.prev_d_goal - d_goal) / max(1e-6, p.v_e * p.dt))

            # 抑制视线急剧变更，这暗示飞机在兜圈浪费时间或做未对向终点规避
            los_rate_mag_goal = float(np.linalg.norm(self.los_rate_g))
            reward -= p.los_rate_goal_w * min(los_rate_mag_goal, 2.0)

            # 让机头航路在不被追赶情况中回归中点水平和垂线坐标系
            abs_y_now = abs(float(self.e_pos[1]))
            abs_z_now = abs(float(self.e_pos[2]))
            reward += p.centerline_y_w * ((self.prev_abs_y - abs_y_now) / max(1e-6, p.scale))
            reward += p.centerline_z_w * ((self.prev_abs_z - abs_z_now) / max(1e-6, p.scale))

            # 防护预感：只要在把距离拉开（最小安全距离拉远）就能拿回分
            reward += p.safety_w * ((dmin - self.prev_dmin) / max(1e-6, p.scale))

            improving_1 = (d1 - self.prev_d1) > 0.0
            improving_2 = (d2 - self.prev_d2) > 0.0

            # 紧急关头回避分块，只有在迫近与靠近警戒危险区（1500m内）有效激发逃脱躲闪
            if self.cr_1 < 0 and d1 < p.danger_r:
                urgency = math.exp(-d1 / 1000.0)
                if improving_1:
                    reward += float(np.linalg.norm(self.los_rate_1)) * urgency * p.danger_w
                # 反之受限与太近的压制扣分项罚单
                reward -= p.danger_dist_penalty_w / (d1 / 100.0 + 1.0)

            if self.cr_2 < 0 and d2 < p.danger_r:
                urgency = math.exp(-d2 / 1000.0)
                if improving_2:
                    reward += float(np.linalg.norm(self.los_rate_2)) * urgency * p.danger_w
                reward -= p.danger_dist_penalty_w / (d2 / 100.0 + 1.0)

            # 打压频繁剧烈换油门、剧猛扯杆（不稳健）的机械动荡惩罚负报酬机制（使动作变顺滑漂亮降低功耗）
            reward -= p.ctrl_cost * ((self.a_ey / p.a_max_ey) ** 2 + (self.a_ez / p.a_max_ez) ** 2)
            reward -= p.jerk_cost_w * jerk_cost
            reward -= 0.01 * (uy ** 2 + uz ** 2)

        # 保存本阵步骤以备对比与后继评价分参考
        self.prev_d_goal = d_goal
        self.prev_d1 = d1
        self.prev_d2 = d2
        self.prev_dmin = dmin
        self.prev_abs_y = abs(float(self.e_pos[1]))
        self.prev_abs_z = abs(float(self.e_pos[2]))

        extra = {
            'd_goal': d_goal, 'd1': d1, 'd2': d2, 'dmin': dmin,
            'difficulty': float(difficulty), 'uy': uy, 'uz': uz,
            'ay_cmd': float(ay_cmd), 'az_cmd': float(az_cmd),
            'theta_e': float(self.theta_e), 'psi_e': float(self.psi_e),
            'a_ey': float(self.a_ey), 'a_ez': float(self.a_ez),
        }
        return self.obs.copy(), float(reward), done_goal, done_caught, done_oob, extra


class PursuitEvasionEnv(gym.Env):
    """
    包裹为标准的兼容 Gymnasium 接口模式。
    包含核心定义、回合重装过程、动作维度配置
    """
    metadata = {'render_modes': []}

    def __init__(self, max_episode_steps: int = 2000, difficulty: float = 1.0, eval_mode: bool = False, params=None):
        super().__init__()
        self.max_episode_steps = int(max_episode_steps)
        self.difficulty = float(difficulty)
        self.eval_mode = bool(eval_mode)
        self.params = params if params is not None else PursuitEvasion3DNoPNParams()
        self.core = _Core3DNoPN(self.params)

        # PPO 或者 SAC 等纯强化学习 Actor 出端口的设置：两个对应俯仰偏航操作参数 (归一化界限）
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        # 对应输入的感知层维度设定为 28 层
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(28,), dtype=np.float32)

        self._rng = np.random.default_rng()
        self._step_count = 0

    # ...下设与外界交涉的难易程度修改函数和容错设置...
    def set_difficulty(self, difficulty: float) -> None:
        self.difficulty = float(difficulty)

    def get_goal_r(self) -> float:
        return float(self.params.goal_r)

    def set_goal_r(self, new_r: float) -> None:
        self.params.goal_r = float(new_r)

    # 回合结束刷新器：向gym基底注册环境返回起始观测
    def reset(self, seed: Optional[int] = None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(int(seed))
            random.seed(int(seed))
            np.random.seed(int(seed))
        self._step_count = 0
        obs = self.core.reset(self._rng, self.difficulty)
        return obs, {'done_goal': False, 'done_caught': False, 'done_oob': False}

    # 一步一决策的环境前突推演反馈给强化核心模块的奖励器
    def step(self, action):
        self._step_count += 1
        act = np.asarray(action, dtype=np.float32).reshape(-1)
        uy = float(act[0]) if act.shape[0] > 0 else 0.0
        uz = float(act[1]) if act.shape[0] > 1 else 0.0

        obs, r, done_goal, done_caught, done_oob, extra = self.core.step(uy=uy, uz=uz, difficulty=self.difficulty)

        terminated = bool(done_goal or done_caught)
        time_limit = bool(self._step_count >= self.max_episode_steps)
        truncated = bool(done_oob or (time_limit and not terminated))
        info = {'done_goal': done_goal, 'done_caught': done_caught, 'done_oob': done_oob, **extra}

        # 根据环境时间剩余度在成功过关点上打额外赏赐红利（追求速达高得分）
        if done_goal and self.params.goal_time_w > 0:
            remaining = float(self.max_episode_steps - self._step_count)
            r += float(self.params.goal_time_w) * (remaining / float(self.max_episode_steps))

        # 时间截止依然未能胜利与被抓打判定情况下的超时结算减益分机制
        if time_limit and (not terminated) and (not done_oob):
            info['TimeLimit.truncated'] = True
            info['done_timeout'] = True
            r -= float(self.params.R_TIMEOUT)
            if self.params.timeout_dist_w > 0:
                d_goal = float(extra.get('d_goal', 0.0))
                r -= float(self.params.timeout_dist_w) * (d_goal / float(self.params.scale))

        return obs, r, terminated, truncated, info

    def close(self):
        return None
