from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
from .config import BoundaryConfig
from .math_utils import body_to_world, world_to_body


@dataclass
class BoundaryMap:
    kind: str = "circle"
    circle_radius_m: float = 24.0
    rect_xmin_m: float = -24.0
    rect_xmax_m: float = 24.0
    rect_ymin_m: float = -24.0
    rect_ymax_m: float = 24.0

    def margin_and_outward_normal(self, xy) -> tuple[float,np.ndarray]:
        p = np.asarray(xy, dtype=np.float64).reshape(2)
        if self.kind == "circle":
            r = float(np.linalg.norm(p))
            n = np.array([1.0,0.0]) if r < 1e-9 else p/r
            return float(self.circle_radius_m-r), n
        if self.kind == "rectangle":
            distances = [
                p[0]-self.rect_xmin_m,
                self.rect_xmax_m-p[0],
                p[1]-self.rect_ymin_m,
                self.rect_ymax_m-p[1],
            ]
            idx=int(np.argmin(distances))
            normals=[np.array([-1.,0.]),np.array([1.,0.]),np.array([0.,-1.]),np.array([0.,1.])]
            return float(distances[idx]), normals[idx]
        raise ValueError(f"unsupported boundary kind: {self.kind}")


class BoundarySafetyShield:
    def __init__(self, cfg: BoundaryConfig):
        self.cfg=cfg
        self.map=BoundaryMap(cfg.kind,cfg.circle_radius_m,cfg.rect_xmin_m,cfg.rect_xmax_m,cfg.rect_ymin_m,cfg.rect_ymax_m)
        self.active=False
        self.safe_hold_s=0.0

    def reset(self):
        self.active=False
        self.safe_hold_s=0.0

    def compute_state(self, ego_xy, Pxy, v_body, yaw: float, absolute_fix_age_s: float, dt_s: float) -> dict:
        cfg=self.cfg
        margin,n=self.map.margin_and_outward_normal(ego_xy)
        Pxy=np.asarray(Pxy,dtype=np.float64).reshape(2,2)
        sigma=math.sqrt(max(0.0,float(n.T@Pxy@n)))
        vw=body_to_world(v_body,yaw)
        v_out=max(0.0,float(vw@n))
        d_brake=v_out*v_out/(2.0*max(1e-6,cfg.decel_mps2))
        d_latency=v_out*max(0.0,cfg.latency_s)
        stale_extra=cfg.stale_extra_margin_m if absolute_fix_age_s>cfg.absolute_fix_stale_s else 0.0
        eff=margin-cfg.k_sigma*sigma-d_brake-d_latency-stale_extra
        if not self.active and eff<cfg.enter_effective_margin_m:
            self.active=True; self.safe_hold_s=0.0
        elif self.active:
            fresh=absolute_fix_age_s<=cfg.absolute_fix_stale_s
            if eff>cfg.exit_effective_margin_m and fresh:
                self.safe_hold_s += max(0.0,float(dt_s))
                if self.safe_hold_s>=cfg.exit_hold_s:
                    self.active=False; self.safe_hold_s=0.0
            else:
                self.safe_hold_s=0.0
        return {
            "active":bool(self.active), "estimated_margin_m":float(margin),
            "effective_margin_m":float(eff), "sigma_boundary_m":float(sigma),
            "outward_speed_mps":float(v_out), "braking_margin_m":float(d_brake),
            "latency_margin_m":float(d_latency), "stale_extra_margin_m":float(stale_extra),
            "outward_normal_world":n.copy(), "absolute_fix_age_s":float(absolute_fix_age_s),
        }

    def apply(self, v_body, yaw: float, state: dict) -> tuple[np.ndarray,dict]:
        v=np.asarray(v_body,dtype=np.float64).reshape(2)
        if not self.cfg.enabled or not state.get("active",False):
            return v.copy(), {"shield_changed":False,"removed_outward_mps":0.0}
        vw=body_to_world(v,yaw)
        n=np.asarray(state["outward_normal_world"],dtype=np.float64)
        out=float(vw@n)
        removed=0.0
        if out>self.cfg.max_outward_when_warning_mps:
            removed=out-self.cfg.max_outward_when_warning_mps
            vw=vw-removed*n
        if float(state["effective_margin_m"])<=self.cfg.critical_effective_margin_m:
            current_inward=max(0.0,float((-vw)@n))
            need=max(0.0,self.cfg.inward_speed_mps-current_inward)
            vw=vw-need*n
        return world_to_body(vw,yaw), {"shield_changed":bool(removed>1e-9 or state["effective_margin_m"]<=self.cfg.critical_effective_margin_m),"removed_outward_mps":float(removed)}
