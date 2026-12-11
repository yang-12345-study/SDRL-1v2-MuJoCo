"""Original expert/meta feature and primitive execution wrappers.

The default initialization is noisy navigation + empty object tracks.
`legacy_truth_init` explicitly reproduces historical truth-assisted reset.
It is logged as such and is not evidence for fully local perception.
"""
import sys,os,math
from pathlib import Path
import numpy as np
from .env import VENDOR,BackendParametersMixin
import hier_pe_v1_hard_bottom_budget_20260831 as h
sys.modules['hier_pe_v1']=h
import hier_m2_selector_hard_bottom_budget_20260831 as m2
sys.modules['hier_m2_selector']=m2
import hier_switch_dual_tier5m_20260906 as switch
from isaac_car_1v2_mecanum_heading_env_v4 import IsaacCar1v2MecanumEnv
from v2_isaac_obs import IsaacFieldFusionV2Mixin
from field_fusion_v2 import Pose2D
from mecanum_drive_model import MecanumDriveModel
from v2_sensor_sim import IsaacSensorSimulatorV2

INTERFACE_VERSION='mujoco-interface-v2-20261025'
_original_pose_sensor=h._pose_sensor

def _protocol_pose_sensor(env_raw):
    result=_original_pose_sensor(env_raw)
    if result is not None and getattr(env_raw,'_port_repair_boundary',False):
        xy,yaw,_=result
        # Physical car footprint plus 2 cm, instead of a 90 cm large-arena margin.
        p=env_raw.params
        margin=.5*math.hypot(float(p.car_length),float(p.car_width))+.02
        return xy,yaw,margin
    return result

h._pose_sensor=_protocol_pose_sensor
m2._pose_sensor=_protocol_pose_sensor

# Per-tier 1v2 scene ranges (protocol 20261118b).  The interceptor start is sampled
# uniformly in distance r and bearing b (from the evader->goal line, random side);
# the evader's initial heading offset from the goal direction is uniform in
# [-h, h] via initial_yaw_span_deg.  Splits: train (experts and selector),
# test (held-out, widest).  Encoded in the distribution name so it survives
# the vendored reset code unchanged.
import isaac_car_1v2_global_env as _scene_env
import scene_v6_sampler as _v6
_original_sample_formation=_v6.sample_formation
def _sample_formation(rng,num_pursuers,distribution):
    if not distribution.startswith('formation_v6_custom:'):
        return _original_sample_formation(rng,num_pursuers,distribution)
    values=[float(x) for x in distribution.split(':')[1].split(',')]
    rlo,rhi,blo,bhi=values[:4]
    def draw():
        r=_v6._uniform(rng,(rlo,rhi));b=math.radians(_v6._uniform(rng,(blo,bhi)))
        return r*math.cos(b),r*math.sin(b)
    mirror=1 if float(rng.random())<.5 else -1
    if int(num_pursuers)==1:
        s,l=draw();return _v6.FormationSample('tier_range',s,mirror*l,mirror=mirror)
    if int(num_pursuers)!=2:raise ValueError(num_pursuers)
    # 1v2: both interceptors from the tier's ranges, on opposite sides of the
    # evader->goal line (a gate), at least `sep` metres apart.
    sep=values[4] if len(values)>4 else .6
    for _ in range(1000):
        (s1,l1),(s2,l2)=draw(),draw()
        if math.hypot(s1-s2,l1+l2)>=sep:break
    else:raise RuntimeError('could not place two interceptors')
    return _v6.FormationSample('tier_range_gate',s1,mirror*l1,s2,-mirror*l2,mirror=mirror)
_scene_env.sample_formation=_sample_formation

def tier_scene_ranges(tiers,widen,difficulty,split):
    """Ranges for the tier whose training difficulty equals `difficulty`."""
    match=[v for v in tiers.values() if abs(float(v['difficulty'])-float(difficulty))<1e-6]
    if len(match)!=1:raise ValueError(f'No unique scene tier for difficulty {difficulty}')
    t=match[0]
    da,dr=(0.,0.) if split=='train' else widen[split]
    return dict(heading_deg=min(60.,float(t['heading_deg'])+da),
                bearing_deg=[max(0.,t['bearing_deg'][0]-da),t['bearing_deg'][1]+da],
                distance_m=[t['distance_m'][0]-dr,t['distance_m'][1]+dr])

class AlignedSensorSimulator(IsaacSensorSimulatorV2):
    """Retain sensor phase: 12.5 Hz cannot be rounded down to 10 Hz."""
    def make_packet(self, **kwargs):
        radar,camera=self.next_radar,self.next_camera
        packet=super().make_packet(**kwargs)
        for name,old,hz in (('next_radar',radar,self.cfg.radar_hz),('next_camera',camera,self.cfg.camera_hz)):
            if self.t+1e-9>=old:
                period=1./max(hz,1e-6)
                while old<=self.t+1e-9:old+=period
                setattr(self,name,old)
        return packet

class SensorOnlyMixin(IsaacFieldFusionV2Mixin):
    """V2 messages, no oracle track initialization. Reset is seeded explicitly."""
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._port_scene_rng=np.random.default_rng(int(seed))
            self._port_episode_index=0
        elif not hasattr(self,'_port_scene_rng'):
            self._port_scene_rng=np.random.default_rng(0);self._port_episode_index=0
        if seed is None:seed=int(self._port_scene_rng.integers(1,1000000000))
        self._port_episode_index+=1
        self._port_scene_seed=int(seed)
        self._v2_ready=False
        obs,info=super(IsaacFieldFusionV2Mixin,self).reset(seed=seed,options=options)
        sensor_seed=int(seed or 0)+500000
        self._v2_sensor_rng=np.random.default_rng(sensor_seed)
        self._v2_sensor=AlignedSensorSimulator(self._v2_sensor_rng,self._v2_sensor.cfg)
        e,yaw,pp,py=self._get_states();goal=np.asarray(self.params.goal_pos,float)
        self._make_v2(goal)
        nav_rng=np.random.default_rng(int(seed or 0)+900000)
        position=e+nav_rng.normal(0,.06,2); angle=yaw+float(nav_rng.normal(0,math.radians(4)))
        self._v2_core.reset(Pose2D(*position,angle),None)
        self._v2_ready=True;self._port_initial_packet=True
        self._refresh_mecanum_obs(e,yaw,pp,py);self._port_initial_packet=False
        return self.obs.copy(),dict(info,initialization='noisy_navigation_empty_tracks',sensor_seed=sensor_seed,
                                    scene_seed=int(seed),navigation_seed=int(seed)+900000,
                                    interface_version=INTERFACE_VERSION,oracle_track_initialization=False)

    def _make_v2(self,goal):
        super()._make_v2(goal)
        cfg=self._v2_core.cfg;p=self.params
        # The physical task uses a square for brick scenes, a circle otherwise.
        cfg.boundary.kind='rectangle' if bool(p.m1_brick_scene) else 'circle'
        cfg.boundary.rect_xmin_m=cfg.boundary.rect_ymin_m=-float(p.bound_r)
        cfg.boundary.rect_xmax_m=cfg.boundary.rect_ymax_m=float(p.bound_r)
        cfg.boundary.circle_radius_m=float(p.bound_r)
        cfg.arrival.goal_radius_m=cfg.arrival.direct_range_radius_m=float(p.goal_r)
        cfg.obs.range_scale_m=float(p.obs_range_scale)
        cfg.obs.radial_rate_scale_mps=float(p.obs_radial_rate_scale)
        cfg.obs.bearing_rate_scale_rps=float(p.obs_bearing_rate_scale)
        cfg.obs.max_age_s=float(p.obs_max_measurement_age)

    def _refresh_mecanum_obs(self,e_pos,psi_e,p_pos,psi_p):
        if not getattr(self,'_v2_ready',False) or self._v2_core is None:
            return super()._refresh_mecanum_obs(e_pos,psi_e,p_pos,psi_p)
        # True rigid-body motion is used only to synthesize noisy odometry/IMU.
        # The policy and filter receive sensor messages, never the raw velocities.
        body=MecanumDriveModel.world_to_body(self.evader.get_linear_velocity()[:2],psi_e)
        tw=np.r_[body,-self.evader.get_angular_velocity()[2]]
        self._port_sensor_twist=tw.copy()
        dt=0. if getattr(self,'_port_initial_packet',False) else float(self.params.policy_dt)
        prev=np.asarray(self._drive_e.prev_cmd,dtype=float)
        pkt=self._v2_sensor.make_packet(dt=dt,ego_pos=e_pos,ego_yaw=psi_e,pursuer_pos=p_pos,
            real_twist_body=tw,prev_cmd_body=prev,goal_xy=np.asarray(self.params.goal_pos))
        self._port_last_packet=pkt
        self._v2_output=self._v2_core.step(pkt)
        self.obs=np.asarray(self._v2_output.actor_obs_29,dtype=np.float32)
        self._last_camera_summary={'sensor_mode':'field_fusion_v2','active':True}
        self._last_lidar_scan_summary={'sensor_mode':'field_fusion_v2','active':True}

def _bodies_touch(a,yaw_a,b,yaw_b,p,slack=.01):
    """Separating-axis test for the two car footprints (true poses)."""
    half=np.array([.5*float(p.car_length),.5*float(p.car_width)])
    axes=[]
    for yaw in (float(yaw_a),float(yaw_b)):
        c,s=math.cos(yaw),math.sin(yaw);axes.append(np.array([[c,s],[-s,c]]))
    d=np.asarray(b,float)[:2]-np.asarray(a,float)[:2]
    for R in axes:
        for axis in R:
            ra=sum(half[i]*abs(float(axis@axes[0][i])) for i in range(2))
            rb=sum(half[i]*abs(float(axis@axes[1][i])) for i in range(2))
            if abs(float(axis@d))>ra+rb+slack:return False
    return True

def configure_raw_factory(difficulty=.5, capture_r=.6, profile='sensor_noisy', scenario='test', config=None):
    if profile not in ('sensor_noisy','legacy_truth_init'):raise ValueError(profile)
    from night_diagnostics import _params
    settings=dict(config or {})
    repair_boundary=bool(settings.pop('port_repair_boundary',False))
    repair_speed=bool(settings.pop('port_repair_pursuer_speed',False))
    repair_primitive=bool(settings.pop('port_repair_primitive_units',False))
    # Spatial primitive constants (dodge radius, blocker lateral gate) were tuned on
    # the 7.2 m Isaac arena; scale them with the arena side length.
    repair_geometry=bool(settings.pop('port_repair_geometry',False))
    # Physical body contact between interceptor and evader counts as interception.
    contact_capture=bool(settings.pop('port_contact_capture',False))
    scene_tiers=settings.pop('port_scene_tiers',None)
    scene_widen=settings.pop('port_scene_widen',None)
    wall_clearance=settings.pop('port_start_wall_clearance',None)
    pursuer_separation=settings.pop('port_pursuer_min_separation',None)
    scene_split={'train':'train','test':'test'}.get(scenario)
    class Raw(SensorOnlyMixin if profile=='sensor_noisy' else IsaacFieldFusionV2Mixin,BackendParametersMixin,IsaacCar1v2MecanumEnv):
        def _model2_base_action(self):return np.zeros(3,np.float32)
        def step(self,action):
            obs,reward,terminated,truncated,info=super().step(action)
            if contact_capture and not info.get('done_goal') and not info.get('done_caught'):
                e,psi_e,pp,psi_p=self._get_states()
                n=1 if self._single_pursuer_enabled() else 2
                if any(_bodies_touch(e,psi_e,pp[k],psi_p[k],self.params) for k in range(n)):
                    info=dict(info,done_caught=True,done_oob=False,done_timeout=False,contact_capture=True)
                    terminated,truncated=True,False
            return obs,reward,terminated,truncated,info
        def _set_car_pose(self,car,pos2,psi):
            # Keep the evader footprint inside the field at reset (start jitter could
            # otherwise put its centre 0.14 m from a wall, i.e. overlapping it).
            if wall_clearance is not None and getattr(self,'_port_placing',False) and car is self.evader:
                lim=float(self.params.bound_r)-float(wall_clearance)
                pos2=np.clip(np.asarray(pos2,dtype=np.float32),-lim,lim)
            return super()._set_car_pose(car,pos2,psi)
        def reset(self,**kwargs):
            self._port_placing=True
            try:result=super().reset(**kwargs)
            finally:self._port_placing=False
            e,psi_e,pp,_=self._get_states();goal=np.asarray(self.params.goal_pos,float)
            rel=goal-np.asarray(e,float)
            los=math.atan2(-rel[1],rel[0])  # same clockwise convention as the vendored env
            path=rel/max(1e-9,np.linalg.norm(rel))
            dist,bear=[],[]
            for k in range(1 if self._single_pursuer_enabled() else 2):
                d=np.asarray(pp[k],float)[:2]-np.asarray(e,float)[:2]
                dist.append(float(np.linalg.norm(d)))
                bear.append(float(math.degrees(math.atan2(abs(path[0]*d[1]-path[1]*d[0]),float(path@d)))))
            self._port_scene_record=dict(heading_offset_deg=float(math.degrees((float(psi_e)-los+math.pi)%(2*math.pi)-math.pi)),
                interceptor_distance_m=dist[0],interceptor_bearing_deg=bear[0],
                interceptor_distances_m=dist,interceptor_bearings_deg=bear,
                evader_wall_clearance_m=float(self.params.bound_r-np.max(np.abs(e))))
            self._port_repair_boundary=repair_boundary
            if repair_speed:
                for drive in self._drive_p:
                    drive.params.vx.max_value=float(self.params.v_p_base)
            return result
        def _sensor_pn_action(self,k,e_pos,psi_e,p_pos,psi_p):
            action=super()._sensor_pn_action(k,e_pos,psi_e,p_pos,psi_p)
            if repair_speed:
                detail=self._last_pursuer_guidance[k]
                nominal=max(1e-3,float(self.params.v_p_base)*float(self.difficulty)*float(self.params.pursuer_speed_ratio))
                turn=float(detail['lateral_accel_cmd'])/nominal
                if detail['valid']:
                    action[2]=np.clip(turn/max(1e-6,float(self.params.mecanum_wz_max)),-1.,1.)
                detail.update(turn_rate_cmd=turn,cmd_wz_norm=float(action[2]),nominal_forward_speed_mps=nominal)
            return action
    def factory(pursuers,goal_r,truth=False):
        if truth:raise ValueError('Truth policies are not part of this migration')
        p=_params();p.goal_r=goal_r;p.capture_r=capture_r;p.m1_num_pursuers=pursuers
        p.m1_scene_distribution='formation_v6_'+scenario
        for key, value in settings.items():
            if not hasattr(p,key):raise ValueError(f'Unknown protocol parameter: {key}')
            setattr(p,key,value)
        if repair_primitive:
            h.VX_MAX=float(p.mecanum_vx_max);h.VY_MAX=float(p.mecanum_vy_max)
            h.RANGE_SCALE=float(p.obs_range_scale);h.RR_SCALE=float(p.obs_radial_rate_scale)
        else:
            h.VX_MAX=.12;h.VY_MAX=.08;h.RANGE_SCALE=4.8;h.RR_SCALE=.30
        if repair_geometry:
            scale=float(p.m1_field_tiles)*float(p.m1_tile_size)/7.2
            m2._apply_prim_knobs(1.05*scale,1.1*scale)
        if scene_tiers is not None:
            if scene_split is None:raise ValueError(f'Unknown scene split {scenario}')
            ranges=tier_scene_ranges(scene_tiers,scene_widen,difficulty,scene_split)
            p.initial_yaw_span_deg=ranges['heading_deg']
            p.m1_scene_distribution='formation_v6_custom:%g,%g,%g,%g'%(*ranges['distance_m'],*ranges['bearing_deg'])
            if pursuer_separation is not None:p.m1_scene_distribution+=',%g'%float(pursuer_separation)
        return Raw(mode='model1',difficulty=difficulty,max_episode_steps=h.EP_STEPS,params=p,render=False)
    h.make_env=factory
    m2.make_env=factory
    m2.make_env_cfg=factory
    switch.make_env_cfg=factory
    return factory

def make_policy_env(arch, pursuers=1, difficulty=.5, goal_r=.3, capture_r=.6,
                    m1_path=None,m2_path=None,start_expert='m2',max_switches=2,
                    profile='sensor_noisy',lure_max=None,scenario='test',config=None):
    factory=configure_raw_factory(difficulty,capture_r,profile,scenario,config=config)
    m2._apply_env_knobs(difficulty,capture_r)
    if arch=='raw':return factory(pursuers,goal_r)
    if arch=='m1':return h.HierEnv(pursuers,goal_r,'m1')
    if arch=='m2':
        m2._apply_dodge_tangent(1.1)
        return m2.M2SelectorEnv(pursuers,goal_r,lure_max=450 if pursuers==1 else 0)
    if arch=='switch':
        if not m1_path or not m2_path:raise ValueError('Switch needs both expert checkpoint paths')
        original=h.prim_dodge;m2._apply_dodge_tangent(1.1);dodge=m2.prim_dodge;h.prim_dodge=original
        return switch.DualExpertSwitchEnv(m1_path,m2_path,pursuers,goal_r=goal_r,
            expert_device='cpu',run_both=True,start_expert=0 if start_expert=='m1' else 1,
            max_switches=max_switches,lure_max=lure_max if lure_max is not None else (450 if pursuers==1 else 0),
            frame_stack=3,m2_dodge_fn=dodge)
    raise ValueError(arch)
