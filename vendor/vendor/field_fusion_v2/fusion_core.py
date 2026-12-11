from __future__ import annotations
import math
import numpy as np
from .config import FieldFusionV2Config
from .sensor_types import Pose2D,FusionPacket,FusionOutput
from .ego_pose_ekf import EgoPoseEKF
from .object_tracker import TargetTrack, assign_unlabeled_measurements
from .math_utils import polar_to_world, body_to_world, global_to_polar
from .boundary_safety import BoundarySafetyShield
from .goal_arrival_guard import GoalArrivalGuard
from .observation_builder import ActorObservationBuilder29


class FieldFusionV2:
    """Unified deployable fusion core.

    Truth is never required. Inputs are initial global pose, odom/IMU, known Goal global
    coordinate, radar/camera detections and optional network hints.
    """
    def __init__(self, goal_global_xy, cfg:FieldFusionV2Config|None=None):
        self.cfg=cfg or FieldFusionV2Config()
        self.goal=np.asarray(goal_global_xy,dtype=np.float64).reshape(2)
        self.ego=EgoPoseEKF(self.cfg.ego)
        self.tracks={"p1":TargetTrack("p1",self.cfg.track),"p2":TargetTrack("p2",self.cfg.track)}
        self.boundary=BoundarySafetyShield(self.cfg.boundary)
        self.arrival=GoalArrivalGuard(self.cfg.arrival)
        self.obs_builder=ActorObservationBuilder29(self.cfg.obs)
        self.initialized=False
        self.last_radar_goal_s=-1e9; self.last_camera_goal_s=-1e9
        self.last_direct_goal_range=None; self.last_direct_goal_time=-1e9
        self.last_time=0.0

    def reset(self,initial_pose:Pose2D,pursuer_initial:dict|None=None):
        self.ego.reset(initial_pose.x,initial_pose.y,initial_pose.yaw)
        if pursuer_initial:
            for label,xy in pursuer_initial.items():
                if label in self.tracks:
                    self.tracks[label].initialize(xy,0.0,"initial")
        self.boundary.reset(); self.arrival.reset(); self.obs_builder.reset()
        self.initialized=True; self.last_time=0.0

    def _meas_cov_world(self,det,ego_yaw:float,range_std:float,bearing_std:float):
        r=max(0.01,float(det.range_m)); b=float(det.bearing_rad); a=b-ego_yaw
        J=np.array([[math.cos(a),-r*math.sin(a)],[math.sin(a),r*math.cos(a)]],dtype=np.float64)
        Rpol=np.diag([range_std**2,bearing_std**2])
        return J@Rpol@J.T + self.ego.position_cov

    def _update_tracks(self,p: FusionPacket):
        ex,ey,yaw=self.ego.pose
        # Predict first
        for t in self.tracks.values(): t.predict(p.dt_s)
        # Optional global hints, strong identity-preserving update
        for h in p.global_hints:
            label=str(h.label).lower()
            if label in self.tracks:
                cov=np.eye(2)*float(h.covariance_xy_m2)
                self.tracks[label].update_xy((h.x,h.y),cov,p.timestamp_s,"global_hint")
                self.tracks[label].x[2:4]=[h.vx,h.vy]
        # Camera labeled detections first
        for d in p.camera_objects:
            label=str(d.label).lower()
            if label not in self.tracks: continue
            xy=polar_to_world(d.range_m,d.bearing_rad,(ex,ey),yaw)
            cov=self._meas_cov_world(d,yaw,self.cfg.track.camera_range_std_m,self.cfg.track.camera_bearing_std_rad)
            self.tracks[label].update_xy(xy,cov,p.timestamp_s,"camera")
        # Radar labeled first, unlabeled association second
        unl=[]
        for d in p.radar_objects:
            xy=polar_to_world(d.range_m,d.bearing_rad,(ex,ey),yaw)
            cov=self._meas_cov_world(d,yaw,self.cfg.track.radar_range_std_m,self.cfg.track.radar_bearing_std_rad)
            label=(d.label or "").lower()
            if label in self.tracks:
                self.tracks[label].update_xy(xy,cov,p.timestamp_s,"radar_labeled")
            else:
                unl.append((xy,cov,"radar",p.timestamp_s))
        active=[self.tracks["p1"],self.tracks["p2"]]
        assignments=assign_unlabeled_measurements(active,unl,self.cfg.track.association_mahalanobis_gate)
        used=set()
        for ti,mi,_ in assignments:
            xy,cov,src,ts=unl[mi]; active[ti].update_xy(xy,cov,ts,src); used.add(mi)
        # Bootstrap missing tracks from unmatched radar measurements
        for mi,m in enumerate(unl):
            if mi in used: continue
            missing=[t for t in active if not t.initialized]
            if missing:
                xy,cov,src,ts=m; missing[0].initialize(xy,ts,src)

    def step(self,p: FusionPacket)->FusionOutput:
        if not self.initialized: raise RuntimeError("reset() first")
        self.last_time=float(p.timestamp_s)
        oi=p.odom_imu
        self.ego.predict(oi.vx_body_mps,oi.vy_body_mps,oi.wz_rps,p.dt_s)
        # Radar Goal is a first-class absolute anchor in V2
        if p.radar_goal is not None:
            if self.ego.update_known_anchor(self.goal,p.radar_goal.range_m,p.radar_goal.bearing_rad,
                    self.cfg.ego.radar_goal_range_std_m,self.cfg.ego.radar_goal_bearing_std_rad,p.timestamp_s,"radar_goal"):
                self.last_radar_goal_s=p.timestamp_s
            self.last_direct_goal_range=float(p.radar_goal.range_m); self.last_direct_goal_time=p.timestamp_s
        if p.camera_goal is not None:
            if self.ego.update_known_anchor(self.goal,p.camera_goal.range_m,p.camera_goal.bearing_rad,
                    self.cfg.ego.camera_goal_range_std_m,self.cfg.ego.camera_goal_bearing_std_rad,p.timestamp_s,"camera_goal"):
                self.last_camera_goal_s=p.timestamp_s
            self.last_direct_goal_range=float(p.camera_goal.range_m); self.last_direct_goal_time=p.timestamp_s
        self._update_tracks(p)
        ex,ey,yaw=self.ego.pose
        body_tw=np.array([oi.vx_body_mps,oi.vy_body_mps,oi.wz_rps],dtype=np.float64)
        world_v=body_to_world(body_tw[:2],yaw)
        tracks={k:v.as_dict(p.timestamp_s) for k,v in self.tracks.items()}
        goal_rng,_=global_to_polar(self.goal,(ex,ey),yaw)
        pos_sigma=math.sqrt(max(1e-12,float(np.trace(self.ego.position_cov))/2.0))
        fix_age=max(0.0,p.timestamp_s-self.ego.last_absolute_fix_s)
        goal_conf=float(np.clip(math.exp(-pos_sigma/0.75)*math.exp(-fix_age/1.0),0,1))
        obs=self.obs_builder.build(self.goal,(ex,ey),yaw,body_tw,world_v,tracks,p.prev_cmd_body,p.health,p.timestamp_s,p.dt_s,goal_conf,fix_age)
        safety=self.boundary.compute_state((ex,ey),self.ego.position_cov,body_tw[:2],yaw,fix_age,p.dt_s)
        direct_age=max(0.0,p.timestamp_s-self.last_direct_goal_time)
        arrived=self.arrival.update(goal_rng,self.ego.position_cov,self.last_direct_goal_range,direct_age)
        audit={
            "ego_x":ex,"ego_y":ey,"ego_yaw":yaw,"ego_cov":self.ego.P.copy(),
            "ego_position_sigma_m":pos_sigma,"absolute_fix_age_s":fix_age,"last_fix_source":self.ego.last_fix_source,
            "accepted_anchor_updates":self.ego.accepted_updates,"rejected_anchor_updates":self.ego.rejected_updates,
            "goal_range_fused_m":goal_rng,"goal_confidence":goal_conf,"direct_goal_age_s":direct_age,
            "tracks":tracks,"boundary":safety,
        }
        return FusionOutput(obs,Pose2D(ex,ey,yaw),self.ego.P.copy(),tracks,safety,arrived,audit)

    def apply_boundary_shield(self,v_body_xy,output:FusionOutput):
        return self.boundary.apply(v_body_xy,output.ego_pose.yaw,output.safety_state)
