from __future__ import annotations
import math
import numpy as np
from .config import ObservationConfig
from .math_utils import global_to_polar, wrap_pi


class ActorObservationBuilder29:
    OBS_DIM=29
    def __init__(self,cfg:ObservationConfig):
        self.cfg=cfg
        self.last={"goal":None,"p1":None,"p2":None}
    def reset(self): self.last={"goal":None,"p1":None,"p2":None}
    def _slot(self,label,obj_xy,obj_v,ego_xy,ego_world_v,ego_yaw,confidence,age_s,dt):
        if obj_xy is None:
            return [self.cfg.missing_range_norm,0.0,0.0,1.0,0.0,0.0,1.0]
        rng,b=global_to_polar(obj_xy,ego_xy,ego_yaw)
        rel=np.asarray(obj_xy)-np.asarray(ego_xy)
        relv=np.asarray(obj_v)-np.asarray(ego_world_v)
        rr=float(rel@relv/max(1e-9,rng))
        br=0.0
        prev=self.last.get(label)
        if prev is not None and dt>1e-6:
            br=wrap_pi(b-prev[1])/dt
        self.last[label]=(rng,b)
        return [
            float(np.clip(rng/self.cfg.range_scale_m,0,2)),
            float(np.clip(rr/self.cfg.radial_rate_scale_mps,-2,2)),
            math.sin(b),math.cos(b),
            float(np.clip(br/self.cfg.bearing_rate_scale_rps,-2,2)),
            float(np.clip(confidence,0,1)),
            float(np.clip(age_s/max(1e-6,self.cfg.max_age_s),0,1)),
        ]
    def build(self,goal_xy,ego_xy,ego_yaw,ego_body_twist,ego_world_v,tracks,prev_cmd,health,now_s,dt,goal_confidence,goal_age_s):
        slots=[]
        slots += self._slot("goal",goal_xy,(0,0),ego_xy,ego_world_v,ego_yaw,goal_confidence,goal_age_s,dt)
        for label in ("p1","p2"):
            t=tracks.get(label)
            if not t or not t.get("initialized",False) or t.get("track_state")=="LOST":
                slots += self._slot(label,None,(0,0),ego_xy,ego_world_v,ego_yaw,0,999,dt)
            else:
                slots += self._slot(label,(t["x"],t["y"]),(t["vx"],t["vy"]),ego_xy,ego_world_v,ego_yaw,t["confidence"],t["age_s"],dt)
        vx,vy,wz=np.asarray(ego_body_twist,dtype=float).reshape(3)
        pc=np.asarray(prev_cmd,dtype=float).reshape(3)
        slots += [
            float(np.clip(vx/self.cfg.speed_scale_mps,-2,2)),float(np.clip(vy/self.cfg.speed_scale_mps,-2,2)),
            float(np.clip(wz/self.cfg.yaw_rate_scale_rps,-2,2)),
            float(np.clip(pc[0]/self.cfg.speed_scale_mps,-2,2)),float(np.clip(pc[1]/self.cfg.speed_scale_mps,-2,2)),
            float(np.clip(pc[2]/self.cfg.yaw_rate_scale_rps,-2,2)),
            float(np.clip(1.0-health.camera_age_s/max(1e-6,self.cfg.camera_health_timeout_s),0,1)) if health.camera_ok else 0.0,
            float(np.clip(1.0-health.radar_age_s/max(1e-6,self.cfg.lidar_health_timeout_s),0,1)) if health.radar_ok else 0.0,
        ]
        arr=np.asarray(slots,dtype=np.float32)
        if arr.shape!=(29,) or not np.all(np.isfinite(arr)):
            raise RuntimeError(f"invalid obs29: {arr.shape}, finite={np.all(np.isfinite(arr))}")
        return arr
