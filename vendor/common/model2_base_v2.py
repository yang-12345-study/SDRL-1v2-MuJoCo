from __future__ import annotations
import math, numpy as np
from direct_field_goal import DirectFieldGoalConfig,direct_field_goal_action,physical_direction_to_normalized

def _slot(obs,idx,range_scale):
    s=7+idx*7; d=float(max(0.0,obs[s])*range_scale); b=math.atan2(float(obs[s+2]),float(obs[s+3])); conf=float(obs[s+5]); age=float(obs[s+6]); return d,b,conf,age

def model2_v2_base_action(raw, *, avoid_gain:float=0.45, safe_radius:float=2.8):
    obs=np.asarray(raw.obs,dtype=np.float32).reshape(-1)[-29:]
    p=raw.params; vxmax=float(getattr(p,'mecanum_vx_max',0.12)); vymax=float(getattr(p,'mecanum_vy_max',0.08)); rs=float(getattr(p,'obs_range_scale',4.8))
    cfg=DirectFieldGoalConfig(vx_max=vxmax,vy_max=vymax,range_scale=rs,far_speed_mps=float(getattr(raw,'_v2_goal_speed',0.10)),near_min_speed_mps=0.030,near_radius_m=1.0)
    goal,gi=direct_field_goal_action(obs,cfg,last_bearing=float(getattr(raw,'_v2_last_goal_bearing',0.0))); raw._v2_last_goal_bearing=float(gi['direct_goal_bearing_rad'])
    vg=np.array([goal[0]*vxmax,goal[1]*vymax],dtype=float); va=np.zeros(2)
    risks=[]
    for i in (0,1):
        d,b,conf,age=_slot(obs,i,rs)
        if conf<=0.01 or d>=safe_radius: risks.append(0.0); continue
        risk=float(np.clip((safe_radius-d)/max(safe_radius-0.60,1e-6),0,1))*float(np.clip(0.25+0.75*conf,0,1))
        # physical away vector; predicted/coasting tracks remain usable with lower confidence
        va += avoid_gain*risk*0.10*np.array([-math.cos(b),-math.sin(b)])
        risks.append(risk)
    v=vg+va
    # Soft inward recovery from V2 safety state; hard shield is applied after residual composition.
    out=getattr(raw,'_v2_output',None)
    if out is not None and bool(out.safety_state.get('active',False)):
        n=np.asarray(out.safety_state['outward_normal_world'],dtype=float); yaw=float(out.ego_pose.yaw)
        c,s=math.cos(yaw),math.sin(yaw); # world->body in project convention
        nb=np.array([c*n[0]-s*n[1],s*n[0]+c*n[1]])
        strength=float(np.clip((1.5-float(out.safety_state.get('effective_margin_m',1.5)))/1.5,0,1))
        v -= 0.05*strength*nb
    xy,scale=physical_direction_to_normalized(v[0],v[1],vx_max=vxmax,vy_max=vymax)
    act=np.array([xy[0],xy[1],0.0],dtype=np.float32)
    raw._v2_base_info={'goal_vx':float(vg[0]),'goal_vy':float(vg[1]),'avoid_vx':float(va[0]),'avoid_vy':float(va[1]),'risk_p1':float(risks[0]),'risk_p2':float(risks[1]),'base_vx':float(act[0]),'base_vy':float(act[1]),'rescale':float(scale)}
    return act
