"""V14 MuJoCo 3DOF training model with Gym-parity task parameters (2026-12-01).

Shared-Pure-reward release: Pure and residual use the Pure reward.
Scene sampler, observation layout, dynamics and residual composition retain V14 behavior.
Changed to match the Gym project (reference_3d_aero/01_Pure source_snapshot, model1/model2 envs + sns_base_env):
  * pursuer speed 150*difficulty (no extra factor), pursuer accel 80 m/s^2, PN gain N=3 in every band, no pursuer lag
  * evader accel 100 m/s^2 with first-order lag tau=0.2 s (Gym explicit Euler), control/decision dt 0.05 s, 2000 steps
  * goal radius 20 m (sns_base_env set_goal_r(20)), Gym yaw bands (10-45 / 30-60 / 45-75 deg), bound radius 12 km
  * aero: Gym dynamic-pressure authority (evader floor .35, pursuer floor .45, exponent .7, rho/rho0 with h clipped
    to 6 km), Gym speed ODE (tau_v, quadratic over-speed drag, induced drag, gravity), speed clamps, and gravity on
    the normal axis; pursuer accel vector-norm clipped to 80
Positions/velocities still integrate via MuJoCo forces (RK4, 0.01 s physics, 5 substeps per 0.05 s step).
"""
import hashlib,importlib.util,math,os,random,sys
from functools import lru_cache
from pathlib import Path
import gymnasium as gym
import mujoco
import numpy as np

SCHEMA='target_mujoco_navigation_tracks_31_v14_gym_parity'
ACTION_SCHEMA='target_complete_normal_acceleration_2_v14'
GYM_YAW={'easy':[10.,45.],'medium':[30.,60.],'hard':[45.,75.]}
PARAMETERS={d:{b:{'speed':1.0,'cap':80.,'gain':3.0,'yaw':list(GYM_YAW[b]),'radius':20.} for b in ['easy','medium','hard']} for d in ['3d','aero']}
RADII={'easy':20.,'medium':20.,'hard':20.}
REWARD_PROFILES={'neutral':{'progress':1.5,'align':2.0,'step':.05,'goal_time':0.,'danger':0.,'danger_dist':0.,'safety':0.},
 'pure':{'progress':2.4,'align':2.75,'step':.08,'goal_time':375.,'danger':.4,'danger_dist':.5,'safety':.10},
}
# Compatibility name; both roles use the same Pure shaping parameters.
REWARD_PROFILES['residual']=dict(REWARD_PROFILES['pure'])
REWARD_REVISION='v14_shared_pure_reward_v1'
RESIDUAL_COMPOSITION={'3d':{'pn_clip':1.0,'ratio':.35},'aero':{'pn_clip':.6,'ratio':.6}}
DANGER_R=1500.
G=9.81
A_EVADER=100.;A_PURSUER=80.;TAU_E=.2;PN_N=3.;BOUND_R=12000.;MAX_STEPS=2000
AERO={'h_clip':6000.,'h_scale':8500.,'v_ref_e':200.,'v_ref_p':150.,'floor_e':.35,'floor_p':.45,'q_exp':.7,
      'tau_v_e':2.5,'tau_v_p':2.8,'dq_e':.0012,'dq_p':.0015,'ind_e':.20,'ind_p':.14,'v_e0':200.,'v_e_min':140.,'v_e_max':260.,'v_p_min':120.,'v_p_max':240.}
ORIGIN=np.array([0.,0.,2500.])

def _cross(a,b):
 return np.array([a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]])

def basis(v):
 f=np.asarray(v,float)/max(float(np.linalg.norm(v)),1e-8)
 up=np.array([0.,0.,1.])-f[2]*f;up/=max(float(np.linalg.norm(up)),1e-8)
 return np.stack([f,up,_cross(up,f)])

@lru_cache(maxsize=1)
def original_sampler():
 path=Path(os.environ.get('CPS_REFERENCE_ROOT',str(Path(__file__).resolve().parents[1]/'reference_3d_aero')))/'01_Pure/sns_base_env.py'
 spec=importlib.util.spec_from_file_location('_balanced_original_sampler',path);module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module);return module

def scene(domain,band,seed):
 module=original_sampler();rng_state=np.random.get_state();python_state=random.getstate();e=module.make_env(domain,'pure',band,seed=seed)
 try:
  e.rng=np.random.default_rng(seed);e.reset(seed=seed);c=e.unwrapped.core
  def world(p):return np.array([p[0],p[2],p[1]+2500.]) if domain=='3d' else np.array([p[0],-p[1],p[2]])
  yaw=np.array([c.psi_e,*c.psi_p])  # Gym yaw bands used unchanged (no remapping)
  return {'positions':np.array([world(c.e_pos),*[world(p) for p in c.p_pos]]),'goal':world(c.p.goal_pos),'pitch':np.array([c.theta_e,*c.theta_p]),'yaw':yaw,'speeds':np.array([200.,150.*e.unwrapped.difficulty,150.*e.unwrapped.difficulty]),'difficulty':float(e.unwrapped.difficulty)}
 finally:e.close();np.random.set_state(rng_state);random.setstate(python_state)

class BalancedEnv(gym.Env):
 metadata={'render_modes':[]}
 def __init__(self,domain='3d',method='pure',band='easy',stage=2,seed=0,worker=0,workers=1,split='train',goal_radius=None,reward_profile=None):
  assert domain in ['3d','aero'] and method in ['pure','residual'] and band in RADII
  assert stage==2,'V14 supports only the scenario stage'
  self.reward_profile='pure' if reward_profile in (None,'pure','residual') else reward_profile;assert self.reward_profile in REWARD_PROFILES
  self.domain=domain;self.method=method;self.band=band;self.stage=stage;self.stream_seed=seed;self.worker=worker;self.workers=workers;self.split=split;self.radius_override=goal_radius
  self.episode_index=-1;self.dt=.05;self.substeps=5;self.max_steps=MAX_STEPS
  bodies=''.join(f'<body name="vehicle{i}" pos="0 0 0"><joint name="x{i}" type="slide" axis="1 0 0"/><joint name="y{i}" type="slide" axis="0 1 0"/><joint name="z{i}" type="slide" axis="0 0 1"/><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/><geom type="sphere" size="8" rgba=".3 .6 .9 1" contype="0" conaffinity="0"/></body>' for i in range(3))
  self.model=mujoco.MjModel.from_xml_string(f'<mujoco model="balanced_air_training_v14"><option timestep=".01" gravity="0 0 0" integrator="RK4"><flag contact="disable"/></option><worldbody>{bodies}</worldbody></mujoco>');self.data=mujoco.MjData(self.model)
  self.action_space=gym.spaces.Box(-1.,1.,(2,),np.float32);self.observation_space=gym.spaces.Box(-np.inf,np.inf,(31,),np.float32)
  self.acc=np.zeros((3,2));self.previous_action=np.zeros(2);self.active=np.zeros(3,bool)
 @property
 def positions(self):return self.data.qpos.reshape(3,3)
 @property
 def velocities(self):return self.data.qvel.reshape(3,3)
 def set_stage(self,stage):
  assert stage==2;return stage
 def reset(self,*,seed=None,options=None):
  super().reset(seed=seed);self.episode_index+=1;case=int((options or {}).get('case_id',self.episode_index*self.workers+self.worker))
  self.case_seed=int(seed) if seed is not None else 93000000+int(self.domain=='aero')*30000000+['easy','medium','hard'].index(self.band)*1000000+self.stream_seed*100000+case
  mujoco.mj_resetData(self.model,self.data);self.acc[:]=0;self.previous_action[:]=0;self.steps=0;self.spawn_stage=2
  sample=scene(self.domain,self.band,self.case_seed);self.positions[:]=sample['positions'];self.goal=sample['goal'];self.target_speeds=sample['speeds'].astype(float);self.difficulty=sample['difficulty'];self.active[:]=True;self.goal_radius=PARAMETERS[self.domain][self.band]['radius']
  self.target_speeds[1:]*=PARAMETERS[self.domain][self.band]['speed']
  minimum=800.
  for k in [1,2]:
   r=self.positions[k]-self.positions[0];distance=float(np.linalg.norm(r))
   if distance<minimum:self.positions[k]=self.positions[0]+r/max(distance,1.)*minimum
  for k in range(3):
   theta,psi=sample['pitch'][k],sample['yaw'][k];self.velocities[k]=self.target_speeds[k]*np.array([math.cos(theta)*math.cos(psi),-math.cos(theta)*math.sin(psi),math.sin(theta)])
  if self.radius_override is not None:self.goal_radius=float(self.radius_override)
  mujoco.mj_forward(self.model,self.data);self.previous_pursuer_distance=np.array([float(np.linalg.norm(self.positions[k]-self.positions[0])) for k in range(3)]);self.previous_distance=float(np.linalg.norm(self.goal-self.positions[0]));self.initial_distance=self.previous_distance;self.origin=ORIGIN.copy();self.closest=self.previous_distance
  return self.observe(),{'case_id':case,'case_seed':self.case_seed,'stage':2,'band':self.band,'goal_radius_m':self.goal_radius,'model':'target_mujoco_3dof_v14_gym_parity','difficulty':self.difficulty}
 def rho_ratio(self,k=0):return float(math.exp(-min(max(float(self.positions[k,2]),0.),AERO['h_clip'])/AERO['h_scale']))
 def density(self,k=0):return float(np.exp(-np.clip(self.positions[k,2],0,18000)/8500.))
 def authority(self,k=0):
  """Available normal acceleration per axis (m/s^2)."""
  struct=A_EVADER if k==0 else A_PURSUER
  if self.domain=='3d':return struct
  speed=max(float(np.linalg.norm(self.velocities[k])),1e-3);ref=AERO['v_ref_e'] if k==0 else AERO['v_ref_p'];floor=AERO['floor_e'] if k==0 else AERO['floor_p']
  q=max(.05,self.rho_ratio(k)*(speed/ref)**2);return struct*max(floor,min(1.,q**AERO['q_exp']))
 def observe(self):
  v=self.velocities[0];speed=max(float(np.linalg.norm(v)),1.);B=basis(v);r=self.goal-self.positions[0];distance=max(float(np.linalg.norm(r)),1.)
  fields=[B@r/distance,B@r/8000.,np.array([speed/200.]),self.acc[0]/A_EVADER,np.array([self.steps/self.max_steps,(self.positions[0,2]-2500)/3000.,distance/10000.])]
  for k in [1,2]:
   fields += [B@(self.positions[k]-self.positions[0])/10000. if self.active[k] else np.zeros(3),B@(self.velocities[k]-v)/200. if self.active[k] else np.zeros(3),np.array([float(self.active[k])])]
  fields += [self.previous_action.copy(),np.array([v[2]/speed,self.density(),self.authority()/A_EVADER])]
  result=np.concatenate(fields).astype(np.float32)
  if result.shape!=(31,) or not np.isfinite(result).all():raise FloatingPointError('Invalid balanced observation')
  return result
 def pn_acc(self,k,target_position,target_velocity,gain):
  """True-PN normal acceleration (m/s^2) on the (up, lateral) axes of vehicle k."""
  v=self.velocities[k];speed=max(float(np.linalg.norm(v)),1.);B=basis(v);r=target_position-self.positions[k];omega=_cross(r,target_velocity-v)/max(float(r@r),1.);normal=gain*speed*_cross(omega,B[0]);return (B@normal)[1:]
 def pn(self,k,target_position,target_velocity):
  """Normalized PN command (kept for API compatibility): acceleration / structural limit."""
  return np.clip(self.pn_acc(k,target_position,target_velocity,PN_N)/(A_EVADER if k==0 else A_PURSUER),-1,1)
 def complete_action(self,action):
  action=np.asarray(action,float)
  if action.shape!=(2,) or not np.isfinite(action).all():raise ValueError('Invalid two-axis action')
  action=np.clip(action,-1,1)
  return action if self.method=='pure' else self.compose_residual(action)
 def compose_residual(self,action):
  """Gym model2: PN (clipped to pn_clip*avail) + ratio*avail*u, clipped to avail; returned in pure-command units (/100)."""
  c=RESIDUAL_COMPOSITION[self.domain];avail=self.authority(0)
  pn=np.clip(self.pn_acc(0,self.goal,np.zeros(3),PN_N),-c['pn_clip']*avail,c['pn_clip']*avail)
  return np.clip(pn+c['ratio']*avail*np.clip(np.asarray(action,float),-1,1),-avail,avail)/A_EVADER
 @staticmethod
 def segment_distance(a,b):
  d=b-a;alpha=float(np.clip(-a@d/max(float(d@d),1e-12),0,1));return float(np.linalg.norm(a+alpha*d))
 def tangent(self,k,speed,B,n_cmd):
  """Tangential acceleration (m/s^2), including gravity's tangential part for aero."""
  if self.domain=='3d':return float(np.clip((self.target_speeds[k]-speed)/1.5,-10,10))
  A=AERO;rho=self.rho_ratio(k)
  if k==0:v0,tau,dq,ind,lo,hi=A['v_e0'],A['tau_v_e'],A['dq_e'],A['ind_e'],A['v_e_min'],A['v_e_max']
  else:v0,tau,dq,ind,lo,hi=self.target_speeds[k],A['tau_v_p'],A['dq_p'],A['ind_p'],A['v_p_min'],A['v_p_max']
  v_eq=v0*math.sqrt(max(.25,rho));v_dot=(v_eq-speed)/tau-dq*max(speed-v0,0.)**2-ind*n_cmd**2-G*float(B[0,2])
  return (float(np.clip(speed+self.dt*v_dot,lo,hi))-speed)/self.dt
 def step(self,action):
  action=np.asarray(action,np.float32);complete=self.complete_action(action);oldpos=self.positions.copy();oldvel=self.velocities.copy()
  forces=np.zeros((3,3));saturations=0;gvec=np.array([0.,0.,-G])
  for k in range(3):
   if not self.active[k]:continue
   B=basis(self.velocities[k]);speed=max(float(np.linalg.norm(self.velocities[k])),1.);avail=self.authority(k)
   if k==0:
    request=np.asarray(complete,float)*A_EVADER;clipped=np.clip(request,-avail,avail);saturations+=int(np.any(clipped!=request))
    self.acc[0]+=(self.dt/TAU_E)*(clipped-self.acc[0]);self.acc[0]=np.clip(self.acc[0],-avail,avail);n_cmd=float(np.linalg.norm(self.acc[0]/A_EVADER))
   else:
    request=self.pn_acc(k,oldpos[0],oldvel[0],PN_N);clipped=np.clip(request,-avail,avail)
    if self.domain=='aero':
     norm=float(np.linalg.norm(clipped))
     if norm>A_PURSUER:clipped*=A_PURSUER/norm
    saturations+=int(np.any(clipped!=request));self.acc[k]=clipped;n_cmd=float(np.linalg.norm(clipped/A_PURSUER))
   forces[k]=self.tangent(k,speed,B,n_cmd)*B[0]+self.acc[k,0]*B[1]+self.acc[k,1]*B[2]
   if self.domain=='aero':forces[k]+=gvec-float(gvec@B[0])*B[0]
  self.data.xfrc_applied[:]=0;self.data.xfrc_applied[1:4,:3]=forces
  for _ in range(self.substeps):mujoco.mj_step(self.model,self.data)
  if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():raise FloatingPointError('Nonfinite MuJoCo state')
  self.steps+=1;distance=float(np.linalg.norm(self.goal-self.positions[0]));swept=self.segment_distance(oldpos[0]-self.goal,self.positions[0]-self.goal);self.closest=min(self.closest,swept)
  goal=bool(swept<=self.goal_radius);caught=any(self.segment_distance(oldpos[k]-oldpos[0],self.positions[k]-self.positions[0])<=80. for k in [1,2] if self.active[k]);crash=self.positions[0,2]<=0;speed=float(np.linalg.norm(self.velocities[0]));stall=speed<65.;oob=float(np.linalg.norm(self.positions[0]-self.origin))>BOUND_R;timeout=self.steps>=self.max_steps
  for k in [1,2]:
   if self.active[k] and (self.positions[k,2]<=0 or np.linalg.norm(self.velocities[k])<55):self.active[k]=False
  outcome='caught' if caught else 'crash' if crash else 'stall' if stall else 'oob' if oob else 'goal' if goal else 'timeout' if timeout else None
  progress=(self.previous_distance-distance)/max(self.target_speeds[0]*self.dt,1.);alignment=float(basis(self.velocities[0])[0]@(self.goal-self.positions[0])/max(distance,1.))
  W=REWARD_PROFILES[self.reward_profile]
  reward=W['progress']*progress-W['align']*(1-alignment)-W['step']-.005*float(complete@complete)-.01*float((complete-self.previous_action)@(complete-self.previous_action))
  distances=np.array([float(np.linalg.norm(self.positions[k]-self.positions[0])) for k in range(3)]);live=[k for k in [1,2] if self.active[k]]
  if outcome is None and live:
   dmin=min(distances[k] for k in live);prev=min(self.previous_pursuer_distance[k] for k in live);reward+=W['safety']*(dmin-prev)/10000.
   for k in live:
    r=self.positions[k]-self.positions[0];rel=self.velocities[k]-self.velocities[0];d=max(distances[k],1.);closing=float(r@rel)/d
    if closing<0 and d<DANGER_R:
     if d>self.previous_pursuer_distance[k]:reward+=float(np.linalg.norm(_cross(r,rel)))/d**2*math.exp(-d/1000.)*W['danger']
     reward-=W['danger_dist']/(d/100.+1.)
  self.previous_pursuer_distance=distances
  if self.domain=='aero':reward-=.04*max(0.,(self.target_speeds[0]-speed)/self.target_speeds[0])
  if outcome=='goal':reward+=250.+W['goal_time']*max(0.,(self.max_steps-self.steps)/self.max_steps)
  elif outcome is not None:reward-=1500. if outcome in ['crash','stall'] else 1000. if outcome in ['caught','oob'] else 500.+300.*min(distance/max(self.initial_distance,1.),2.)
  self.previous_action=np.asarray(complete,float).copy();self.previous_distance=distance
  info={'outcome':outcome,'done_goal':outcome=='goal','stage':2,'band':self.band,'goal_radius_m':self.goal_radius,'distance_m':distance,'closest_goal_m':self.closest,'speed_m_s':speed,'source_authority_saturations':saturations,'reward_profile':self.reward_profile,'task_transitions':1,'valid_for_training':True,'valid_for_evaluation':True}
  return self.observe(),float(reward),outcome is not None and not timeout,timeout,info
 def close(self):pass

def contract():
 return {'schema':SCHEMA,'action_schema':ACTION_SCHEMA,'dimensions':31,'reward_revision':REWARD_REVISION,'default_lowlevel_reward':'pure','parameters':PARAMETERS,'v12_reward_profiles':REWARD_PROFILES,'v12_residual_composition':RESIDUAL_COMPOSITION,
  'gym_parity':{'evader_accel':A_EVADER,'pursuer_accel':A_PURSUER,'evader_tau_s':TAU_E,'pn_gain':PN_N,'dt_s':.05,'physics_dt_s':.01,'max_steps':MAX_STEPS,'bound_r_m':BOUND_R,'goal_r_m':20.,'yaw_deg':GYM_YAW,'aero':AERO,'gravity_aero':G},
  'physics':'MuJoCo 3DOF point masses, RK4 0.01 s, forces held for each 0.05 s control step; gravity on aero only'}
