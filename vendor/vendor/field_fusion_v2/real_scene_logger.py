from __future__ import annotations
import csv, math
from pathlib import Path
from .math_utils import wrap_pi

FIELDS=[
"timestamp_s","ref_ego_x","ref_ego_y","ref_ego_yaw","est_ego_x","est_ego_y","est_ego_yaw",
"ego_pos_err_m","ego_yaw_err_deg","ego_sigma_m","absolute_fix_age_s","last_fix_source",
"boundary_ref_margin_m","boundary_est_margin_m","boundary_effective_margin_m","boundary_active","boundary_false_safe",
"ref_p1_x","ref_p1_y","est_p1_x","est_p1_y","p1_err_m","p1_conf","p1_age_s","p1_state",
"ref_p2_x","ref_p2_y","est_p2_x","est_p2_y","p2_err_m","p2_conf","p2_age_s","p2_state","track_id_swap_flag",
"goal_ref_range_m","goal_fused_range_m","goal_range_err_m","goal_confidence","goal_arrived"
]

class RealSceneErrorLogger:
    """CSV logger for field coordinate error measurement.

    Reference pose may come from overhead camera/AprilTag/UWB. Reference values are
    measurement-only and must never be fed into FieldFusionV2.
    Pass boundary_map=fusion.boundary.map and goal_global_xy=fusion.goal for extra metrics.
    """
    def __init__(self,path,boundary_map=None,goal_global_xy=None,false_safe_warning_m=1.2):
        self.path=Path(path); self.path.parent.mkdir(parents=True,exist_ok=True)
        self.boundary_map=boundary_map; self.goal=goal_global_xy; self.false_safe_warning_m=float(false_safe_warning_m)
        self.f=self.path.open("w",newline="",encoding="utf-8")
        self.w=csv.DictWriter(self.f,fieldnames=FIELDS); self.w.writeheader(); self.f.flush()
    def log(self,timestamp_s,output,ref_ego=None,ref_p1=None,ref_p2=None):
        a=output.audit; tracks=output.tracks; row={k:"" for k in FIELDS}; row["timestamp_s"]=timestamp_s
        row.update({"est_ego_x":output.ego_pose.x,"est_ego_y":output.ego_pose.y,"est_ego_yaw":output.ego_pose.yaw,
                    "ego_sigma_m":a["ego_position_sigma_m"],"absolute_fix_age_s":a["absolute_fix_age_s"],"last_fix_source":a["last_fix_source"],
                    "boundary_est_margin_m":output.safety_state["estimated_margin_m"],"boundary_effective_margin_m":output.safety_state["effective_margin_m"],
                    "boundary_active":int(output.safety_state["active"]),"goal_fused_range_m":a["goal_range_fused_m"],"goal_confidence":a["goal_confidence"],
                    "goal_arrived":int(output.goal_arrived)})
        if ref_ego is not None:
            rx,ry,ryaw=map(float,ref_ego); row.update({"ref_ego_x":rx,"ref_ego_y":ry,"ref_ego_yaw":ryaw})
            row["ego_pos_err_m"]=math.hypot(output.ego_pose.x-rx,output.ego_pose.y-ry)
            row["ego_yaw_err_deg"]=math.degrees(abs(wrap_pi(output.ego_pose.yaw-ryaw)))
            if self.boundary_map is not None:
                ref_margin,_=self.boundary_map.margin_and_outward_normal((rx,ry)); row["boundary_ref_margin_m"]=ref_margin
                row["boundary_false_safe"]=int(ref_margin<=self.false_safe_warning_m and not bool(output.safety_state["active"]))
            if self.goal is not None:
                gr=math.hypot(float(self.goal[0])-rx,float(self.goal[1])-ry); row["goal_ref_range_m"]=gr
                row["goal_range_err_m"]=abs(float(a["goal_range_fused_m"])-gr)
        for label,ref in (("p1",ref_p1),("p2",ref_p2)):
            t=tracks.get(label,{})
            row.update({f"est_{label}_x":t.get("x",""),f"est_{label}_y":t.get("y",""),f"{label}_conf":t.get("confidence",0),f"{label}_age_s":t.get("age_s",999),f"{label}_state":t.get("track_state","LOST")})
            if ref is not None and t.get("initialized",False):
                row.update({f"ref_{label}_x":ref[0],f"ref_{label}_y":ref[1],f"{label}_err_m":math.hypot(t["x"]-ref[0],t["y"]-ref[1])})
        if ref_p1 is not None and ref_p2 is not None and tracks.get("p1",{}).get("initialized") and tracks.get("p2",{}).get("initialized"):
            p1,p2=tracks["p1"],tracks["p2"]
            own=math.hypot(p1["x"]-ref_p1[0],p1["y"]-ref_p1[1])+math.hypot(p2["x"]-ref_p2[0],p2["y"]-ref_p2[1])
            swap=math.hypot(p1["x"]-ref_p2[0],p1["y"]-ref_p2[1])+math.hypot(p2["x"]-ref_p1[0],p2["y"]-ref_p1[1])
            row["track_id_swap_flag"]=int(swap+0.05<own)
        self.w.writerow(row); self.f.flush()
    def close(self):
        if not self.f.closed: self.f.close()
    def __enter__(self): return self
    def __exit__(self,*args): self.close()
