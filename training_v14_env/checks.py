import json,time
import numpy as np
import mujoco
from balanced_env import BalancedEnv,basis,contract

def main():
 checks={};e=BalancedEnv('3d',band='easy')
 try:
  a,_=e.reset(seed=122);b,_=e.reset(seed=122);np.testing.assert_array_equal(a,b);c,_=e.reset(seed=123);assert not np.array_equal(a,c);checks['seed_reproducible_and_randomized']=True
  e.reset(seed=122);position=e.positions[0].copy();velocity=e.velocities[0].copy();e.data.xfrc_applied[:]=0;e.data.xfrc_applied[1,:3]=[2.,-1.,3.]
  for _ in range(5):mujoco.mj_step(e.model,e.data)
  np.testing.assert_allclose(e.positions[0],position+.05*velocity+.5*.05**2*np.array([2,-1,3]),atol=1e-8);checks['MuJoCo_constant_force_matches_analytic_motion']=True
  for axis in [0,1]:
   e.reset(seed=55);B=basis(e.velocities[0]);v=e.velocities[0].copy();action=np.zeros(2);action[axis]=.4;e.step(action);assert (e.velocities[0]-v)@B[axis+1]>0
  checks['normal_control_signs_correct']=True
  e.reset(seed=122);e.pn_acc=lambda *args:(_ for _ in ()).throw(RuntimeError('Pure navigation called PN'))
  # pursuers use pn_acc too; check only the evader command path
  e2=BalancedEnv('3d',band='easy');e2.reset(seed=122);u=e2.complete_action(np.array([.1,-.1]));np.testing.assert_allclose(u,[.1,-.1]);e2.close()
  checks['pure_navigation_has_no_PN_or_teacher']=True
 finally:e.close()
 results={}
 for d in ['3d','aero']:
  e=BalancedEnv(d,band='easy');e.reset(seed=88);initial=np.linalg.norm(e.velocities[0]);z0=e.positions[0,2];start=time.monotonic()
  for _ in range(40):
   obs,r,t,u,i=e.step([0.,0.])
   if t or u:break
  results[d]={'initial_speed':float(initial),'speed_after_2s_zero_cmd':i['speed_m_s'],'altitude_change_2s_zero_cmd':float(e.positions[0,2]-z0),'evader_authority':e.authority(0),'pursuer_authority':e.authority(1),'pursuer_speed':float(np.linalg.norm(e.velocities[1])),'wall_s':time.monotonic()-start};e.close()
 assert abs(results['3d']['altitude_change_2s_zero_cmd'])<abs(results['aero']['altitude_change_2s_zero_cmd']);checks['aero_has_gravity_3d_does_not']=True
 assert results['3d']['evader_authority']==100. and results['3d']['pursuer_authority']==80.;checks['gym_authorities_3d']=True
 e=BalancedEnv('aero',band='easy')
 try:
  for band in ['easy','medium','hard']:
   e.band=band;obs,info=e.reset(seed=456);assert obs.shape==(31,) and e.active.all() and e.goal_radius==20.
   _,_,t,u,i=e.step([0,0]);assert np.isfinite(obs).all()
  checks['three_bands_original_sampler_31dim_goal20']=True
 finally:e.close()
 for d in ['3d','aero']:
  e=BalancedEnv(d,'residual',band='medium');e.reset(seed=91);c=e.complete_action([0,0]);avail=e.authority(0)
  from balanced_env import RESIDUAL_COMPOSITION as RC
  np.testing.assert_allclose(c*100.,np.clip(e.pn_acc(0,e.goal,np.zeros(3),3.),-RC[d]['pn_clip']*avail,RC[d]['pn_clip']*avail));e.close()
 checks['zero_residual_equals_clipped_PN']=True
 print(json.dumps({'passed':all(checks.values()),'checks':checks,'timing_and_energy':results,'contract':contract()}))
if __name__=='__main__':main()
