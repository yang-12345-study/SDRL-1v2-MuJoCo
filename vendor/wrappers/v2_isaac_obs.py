from __future__ import annotations
import os, math
import numpy as np
from field_fusion_v2 import FieldFusionV2, FieldFusionV2Config, Pose2D
from v2_sensor_sim import IsaacSensorSimulatorV2, IsaacSensorSimConfig

class IsaacFieldFusionV2Mixin:
    """Replace only the 29D observation/fusion source; keep Isaac physics/reward/task."""
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw)
        self._v2_ready=False; self._v2_output=None
        self._v2_sensor_rng=np.random.default_rng(int(os.environ.get('V2_SENSOR_SEED','20260820')))
        self._v2_sensor=IsaacSensorSimulatorV2(self._v2_sensor_rng,IsaacSensorSimConfig(
            radar_goal_range_m=float(os.environ.get('V2_RADAR_GOAL_RANGE','16.0')),
            radar_object_range_m=float(os.environ.get('V2_RADAR_OBJECT_RANGE','16.0')),
            radar_dropout=float(os.environ.get('V2_RADAR_DROPOUT','0.03')),
            camera_dropout=float(os.environ.get('V2_CAMERA_DROPOUT','0.08')),
        ))
        self._v2_core=None
    def _make_v2(self, goal):
        cfg=FieldFusionV2Config()
        cfg.track.tracked_age_s=float(os.environ.get('V2_TRACKED_AGE','0.60'))
        cfg.track.stale_age_s=float(os.environ.get('V2_STALE_AGE','1.50'))
        cfg.track.lost_age_s=float(os.environ.get('V2_LOST_AGE','2.50'))
        cfg.boundary.circle_radius_m=float(os.environ.get('V2_BOUND_R',str(getattr(self.params,'bound_r',24.0))))
        cfg.boundary.enter_effective_margin_m=float(os.environ.get('V2_BOUND_ENTER','1.20'))
        cfg.boundary.critical_effective_margin_m=float(os.environ.get('V2_BOUND_CRIT','0.60'))
        cfg.boundary.exit_effective_margin_m=float(os.environ.get('V2_BOUND_EXIT','2.00'))
        cfg.boundary.stale_extra_margin_m=float(os.environ.get('V2_BOUND_STALE_EXTRA','0.80'))
        cfg.boundary.k_sigma=float(os.environ.get('V2_BOUND_KSIGMA','2.0'))
        self._v2_core=FieldFusionV2(goal,cfg)
    def reset(self,*a,**kw):
        obs,info=super().reset(*a,**kw)
        e_pos,psi_e,p_pos,psi_p=self._get_states(); goal=np.asarray(self.params.goal_pos,dtype=float)
        self._v2_sensor.reset(); self._make_v2(goal)
        init={'p1':np.asarray(p_pos[0],dtype=float),'p2':np.asarray(p_pos[1],dtype=float)}
        self._v2_core.reset(Pose2D(float(e_pos[0]),float(e_pos[1]),float(psi_e)),init)
        self._v2_ready=True
        self._refresh_mecanum_obs(e_pos,psi_e,p_pos,psi_p)
        info=dict(info or {}); info['field_fusion']='v2'; info['v2_manifest_contract']='29D'
        return self.obs.copy(),info
    def _refresh_mecanum_obs(self,e_pos,psi_e,p_pos,psi_p):
        if not getattr(self,'_v2_ready',False) or self._v2_core is None:
            return super()._refresh_mecanum_obs(e_pos,psi_e,p_pos,psi_p)
        goal=np.asarray(self.params.goal_pos,dtype=float); dt=float(getattr(self.params,'policy_dt',0.05))
        tw=np.asarray(getattr(self,'_mecanum_e_twist',np.zeros(3)),dtype=float)
        prev=np.asarray(getattr(getattr(self,'_drive_e',None),'prev_cmd',np.zeros(3)),dtype=float)
        pkt=self._v2_sensor.make_packet(dt=dt,ego_pos=e_pos,ego_yaw=psi_e,pursuer_pos=p_pos,real_twist_body=tw,prev_cmd_body=prev,goal_xy=goal)
        out=self._v2_core.step(pkt); self._v2_output=out; self.obs=np.asarray(out.actor_obs_29,dtype=np.float32)
        self._last_camera_summary={'sensor_mode':'field_fusion_v2','active':True}
        self._last_lidar_scan_summary={'sensor_mode':'field_fusion_v2','active':True}
    def step(self,action):
        obs,reward,terminated,truncated,info=super().step(action)
        info=dict(info or {})
        if hasattr(self,'_port_sensor_twist'):
            info['port_interface_version']='mujoco-interface-v2-20261025'
            info['port_drive_twist_body']=np.asarray(getattr(self,'_mecanum_e_twist',[]),dtype=float).tolist()
            info['port_sensor_twist_body']=np.asarray(self._port_sensor_twist,dtype=float).tolist()
            info['port_actual_velocity_world']=np.asarray(self.evader.get_linear_velocity(),dtype=float).tolist()
            info['port_actual_angular_velocity_world']=np.asarray(self.evader.get_angular_velocity(),dtype=float).tolist()
        if self._v2_output is not None:
            a=self._v2_output.audit; s=self._v2_output.safety_state
            info.update({
              'v2_ego_position_sigma_m':float(a.get('ego_position_sigma_m',0.0)),
              'v2_absolute_fix_age_s':float(a.get('absolute_fix_age_s',999.0)),
              'v2_goal_confidence':float(a.get('goal_confidence',0.0)),
              'v2_boundary_active':bool(s.get('active',False)),
              'v2_boundary_margin_m':float(s.get('estimated_margin_m',999.0)),
              'v2_boundary_effective_margin_m':float(s.get('effective_margin_m',999.0)),
              'v2_p1_state':str(a.get('tracks',{}).get('p1',{}).get('track_state','LOST')),
              'v2_p2_state':str(a.get('tracks',{}).get('p2',{}).get('track_state','LOST')),
            })
        return obs,reward,terminated,truncated,info
