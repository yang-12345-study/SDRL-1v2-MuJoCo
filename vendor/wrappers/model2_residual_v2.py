from __future__ import annotations
import os, numpy as np
from model2_base_v2 import model2_v2_base_action

class Model2ResidualV2Mixin:
    def _configure_m2_v2(self):
        self._m2v2_step=0; self._v2_last_goal_bearing=0.0
        self._m2_avoid_gain=float(os.environ.get('M2_AVOID_GAIN','0.45'))
        self._m2_safe_radius=float(os.environ.get('M2_SAFE_RADIUS','2.8'))
        self._m2_auth_steps=max(1,int(os.environ.get('M2_AUTH_STEPS','1000000')))
        fixed=os.environ.get('M2_AUTHORITY_FIXED_STEP','').strip(); self._m2_fixed_step=None if not fixed else int(fixed)
        self._m2_fwd0=float(os.environ.get('M2_FWD0','0.15')); self._m2_fwd1=float(os.environ.get('M2_FWD1','0.50'))
        self._m2_lat0=float(os.environ.get('M2_LAT0','0.04')); self._m2_lat1=float(os.environ.get('M2_LAT1','0.12'))
        self._m2_yaw0=float(os.environ.get('M2_YAW0','0.04')); self._m2_yaw1=float(os.environ.get('M2_YAW1','0.12'))
    def _auth(self):
        step=self._m2v2_step if self._m2_fixed_step is None else self._m2_fixed_step
        t=float(np.clip(step/self._m2_auth_steps,0,1))
        lerp=lambda a,b: a+(b-a)*t
        return lerp(self._m2_fwd0,self._m2_fwd1),lerp(self._m2_lat0,self._m2_lat1),lerp(self._m2_yaw0,self._m2_yaw1)
    def _model2_base_action(self):
        return model2_v2_base_action(self,avoid_gain=self._m2_avoid_gain,safe_radius=self._m2_safe_radius)
    def _compose_evader_action(self,policy_action):
        r=np.asarray(policy_action,dtype=np.float32).reshape(3); base=np.asarray(self._model2_base_action(),dtype=np.float32)
        af,al,aw=self._auth(); out=base.copy()
        # forward residual only attenuates existing forward sign; never reverses/adds forward thrust
        out[0]=base[0]*(1.0-af*max(0.0,-float(r[0])))
        out[1]=np.clip(base[1]+al*float(r[1]),-1,1); out[2]=np.clip(base[2]+aw*float(r[2]),-1,1)
        shield={}; v2=getattr(self,'_v2_output',None)
        if v2 is not None:
            vxmax=float(getattr(self.params,'mecanum_vx_max',0.12)); vymax=float(getattr(self.params,'mecanum_vy_max',0.08))
            v=np.array([out[0]*vxmax,out[1]*vymax]); vv,shield=self._v2_core.apply_boundary_shield(v,v2)
            out[0]=np.clip(vv[0]/max(vxmax,1e-6),-1,1); out[1]=np.clip(vv[1]/max(vymax,1e-6),-1,1)
        self._m2v2_last={'af':af,'al':al,'aw':aw,'r0':float(r[0]),'r1':float(r[1]),'r2':float(r[2]),'base0':float(base[0]),'base1':float(base[1]),'final0':float(out[0]),'final1':float(out[1]),'shield':bool(shield.get('shield_changed',False))}
        return base,np.asarray(out,dtype=np.float32)
    def step(self,action):
        obs,r,t,tr,info=super().step(action); self._m2v2_step+=1; info=dict(info or {})
        for k,v in getattr(self,'_m2v2_last',{}).items(): info[f'm2v2_{k}']=v
        return obs,r,t,tr,info
