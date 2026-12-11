from __future__ import annotations
import math
import numpy as np
from .config import GoalArrivalConfig


class GoalArrivalGuard:
    def __init__(self,cfg:GoalArrivalConfig):
        self.cfg=cfg; self.count=0
    def reset(self): self.count=0
    def update(self,fused_goal_distance_m:float,Pxy:np.ndarray,direct_goal_range_m=None,direct_goal_age_s=None)->bool:
        sigma=math.sqrt(max(0.0,float(np.trace(np.asarray(Pxy)[:2,:2]))/2.0))
        direct_ok=(direct_goal_range_m is not None and direct_goal_age_s is not None and
                   float(direct_goal_age_s)<=self.cfg.direct_measurement_max_age_s and
                   float(direct_goal_range_m)<=self.cfg.direct_range_radius_m)
        fused_ok=(float(fused_goal_distance_m)<=self.cfg.goal_radius_m and sigma<=self.cfg.max_position_sigma_m)
        if direct_ok or fused_ok: self.count+=1
        else: self.count=0
        return self.count>=self.cfg.consecutive_frames
