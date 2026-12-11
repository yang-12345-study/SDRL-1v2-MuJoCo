from __future__ import annotations
import math
from dataclasses import dataclass
import numpy as np
from field_fusion_v2.sensor_types import FusionPacket,OdomImuSample,PolarDetection,LabeledDetection,SensorHealth


def wrap_pi(x: float) -> float:
    return (float(x)+math.pi)%(2*math.pi)-math.pi

@dataclass
class IsaacSensorSimConfig:
    policy_dt: float = 0.05
    radar_hz: float = 10.0
    radar_goal_range_m: float = 16.0
    radar_object_range_m: float = 16.0
    radar_dropout: float = 0.03
    radar_range_noise_m: float = 0.04
    radar_bearing_noise_rad: float = math.radians(2.0)
    camera_hz: float = 12.5
    camera_range_m: float = 4.0
    camera_half_fov_rad: float = math.radians(60.0)
    camera_dropout: float = 0.08
    camera_range_noise_m: float = 0.06
    camera_bearing_noise_rad: float = math.radians(3.0)
    odom_v_scale_std: float = 0.08
    odom_w_scale_std: float = 0.10
    odom_v_bias_mps: float = 0.01
    odom_w_bias_rps: float = 0.012
    odom_v_noise_mps: float = 0.006
    imu_w_noise_rps: float = 0.008
    bias_walk_v: float = 0.003
    bias_walk_w: float = 0.006

class IsaacSensorSimulatorV2:
    """Truth is used only to synthesize deployable radar/camera/odom/IMU messages."""
    def __init__(self, rng: np.random.Generator, cfg: IsaacSensorSimConfig|None=None):
        self.rng=rng; self.cfg=cfg or IsaacSensorSimConfig(); self.reset()
    def reset(self):
        c=self.cfg; self.t=0.0; self.next_radar=0.0; self.next_camera=0.0
        self.v_scale=1.0+self.rng.normal(0.0,c.odom_v_scale_std,size=2)
        self.w_scale=1.0+float(self.rng.normal(0.0,c.odom_w_scale_std))
        self.v_bias=self.rng.uniform(-c.odom_v_bias_mps,c.odom_v_bias_mps,size=2)
        self.w_bias=float(self.rng.uniform(-c.odom_w_bias_rps,c.odom_w_bias_rps))
        self.last_radar_t=-1e9; self.last_camera_t=-1e9
    def _bearing(self, rel, yaw):
        return wrap_pi(math.atan2(float(rel[1]),float(rel[0]))+float(yaw))
    def make_packet(self, *, dt, ego_pos, ego_yaw, pursuer_pos, real_twist_body, prev_cmd_body, goal_xy):
        c=self.cfg; dt=float(dt); self.t += dt
        tw=np.asarray(real_twist_body,dtype=float).reshape(3)
        self.v_bias += self.rng.normal(0.0,c.bias_walk_v*math.sqrt(max(dt,1e-9)),size=2)
        self.w_bias += float(self.rng.normal(0.0,c.bias_walk_w*math.sqrt(max(dt,1e-9))))
        mv=tw[:2]*self.v_scale+self.v_bias+self.rng.normal(0.0,c.odom_v_noise_mps,size=2)
        mw=tw[2]*self.w_scale+self.w_bias+float(self.rng.normal(0.0,c.imu_w_noise_rps))
        odom=OdomImuSample(float(mv[0]),float(mv[1]),float(mw))
        ego=np.asarray(ego_pos,dtype=float).reshape(2); pp=np.asarray(pursuer_pos,dtype=float).reshape(2,2); goal=np.asarray(goal_xy,dtype=float).reshape(2)
        radar_goal=None; radar_objs=[]; cam_goal=None; cam_objs=[]
        if self.t+1e-9 >= self.next_radar:
            self.next_radar=self.t+1.0/max(c.radar_hz,1e-6)
            if self.rng.random() >= c.radar_dropout:
                rel=goal-ego; r=float(np.linalg.norm(rel)); b=self._bearing(rel,ego_yaw)
                if r<=c.radar_goal_range_m:
                    radar_goal=PolarDetection(max(0.01,r+float(self.rng.normal(0,c.radar_range_noise_m))), wrap_pi(b+float(self.rng.normal(0,c.radar_bearing_noise_rad))), self.t,'radar','goal')
                for k,label in enumerate(('p1','p2')):
                    rel=pp[k]-ego; r=float(np.linalg.norm(rel)); b=self._bearing(rel,ego_yaw)
                    if r<=c.radar_object_range_m:
                        # Radar is intentionally unlabeled; camera/track continuity preserves identity.
                        radar_objs.append(PolarDetection(max(0.01,r+float(self.rng.normal(0,c.radar_range_noise_m))), wrap_pi(b+float(self.rng.normal(0,c.radar_bearing_noise_rad))), self.t,'radar',None))
                self.last_radar_t=self.t
        if self.t+1e-9 >= self.next_camera:
            self.next_camera=self.t+1.0/max(c.camera_hz,1e-6)
            if self.rng.random() >= c.camera_dropout:
                rel=goal-ego; r=float(np.linalg.norm(rel)); b=self._bearing(rel,ego_yaw)
                if r<=c.camera_range_m and abs(b)<=c.camera_half_fov_rad:
                    cam_goal=PolarDetection(max(0.01,r+float(self.rng.normal(0,c.camera_range_noise_m))), wrap_pi(b+float(self.rng.normal(0,c.camera_bearing_noise_rad))), self.t,'camera','goal')
                for k,label in enumerate(('p1','p2')):
                    rel=pp[k]-ego; r=float(np.linalg.norm(rel)); b=self._bearing(rel,ego_yaw)
                    if r<=c.camera_range_m and abs(b)<=c.camera_half_fov_rad:
                        cam_objs.append(LabeledDetection(max(0.01,r+float(self.rng.normal(0,c.camera_range_noise_m))), wrap_pi(b+float(self.rng.normal(0,c.camera_bearing_noise_rad))), self.t,'camera',label))
                self.last_camera_t=self.t
        health=SensorHealth(radar_ok=True,camera_ok=True,odom_ok=True,imu_ok=True,
            radar_age_s=max(0.0,self.t-self.last_radar_t),camera_age_s=max(0.0,self.t-self.last_camera_t))
        return FusionPacket(self.t,dt,odom,np.asarray(prev_cmd_body,dtype=float).reshape(3),radar_goal,cam_goal,radar_objs,cam_objs,[],health)
