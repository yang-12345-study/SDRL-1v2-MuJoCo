"""Isaac Core surface implemented by real MuJoCo rigid bodies, not Isaac stubs."""
import xml.etree.ElementTree as ET
import numpy as np
import mujoco

class PhysicsMaterial:
    def __init__(self, **kwargs): self.parameters = kwargs

class Cuboid:
    dynamic = False
    def __init__(self, name, position, scale, color=None, mass=1., **kwargs):
        self.name=name; self.position=np.asarray(position,float);self.scale=np.asarray(scale,float)
        self.color=np.asarray(color if color is not None else [.5]*3,float)
        self.mass=mass;self.orientation=np.array([1.,0,0,0]);self.material=None;self.world=None;self.prim=None
    def apply_physics_material(self, material): self.material=material
    def set_mass(self, mass): self.mass=mass
    def set_world_pose(self, position=None, orientation=None):
        if position is not None:self.position=np.asarray(position,float)
        if orientation is not None:self.orientation=np.asarray(orientation,float)
        if self.world is None or self.world.data is None:return
        if self.dynamic:
            adr=self.world.model.jnt_qposadr[self.jid]
            self.world.data.qpos[adr:adr+7]=np.r_[self.position,self.orientation]
        else:
            self.world.model.body_pos[self.bid]=self.position
            self.world.model.body_quat[self.bid]=self.orientation
        mujoco.mj_forward(self.world.model,self.world.data)
    def get_world_pose(self):
        if self.world is None or self.world.data is None:return self.position.copy(),self.orientation.copy()
        return self.world.data.xpos[self.bid].copy(),self.world.data.xquat[self.bid].copy()
    def set_linear_velocity(self, value):
        adr=self.world.model.jnt_dofadr[self.jid];self.world.data.qvel[adr:adr+3]=value
    def set_angular_velocity(self, value):
        adr=self.world.model.jnt_dofadr[self.jid];rotation=self.world.data.xmat[self.bid].reshape(3,3)
        self.world.data.qvel[adr+3:adr+6]=rotation.T@np.asarray(value)
    def get_linear_velocity(self):
        adr=self.world.model.jnt_dofadr[self.jid];return self.world.data.qvel[adr:adr+3].copy()
    def get_angular_velocity(self):
        adr=self.world.model.jnt_dofadr[self.jid];rotation=self.world.data.xmat[self.bid].reshape(3,3)
        return rotation@self.world.data.qvel[adr+3:adr+6]

class DynamicCuboid(Cuboid): dynamic=True
class VisualCuboid(Cuboid): pass
class FixedCuboid(Cuboid): pass

class Scene:
    def __init__(self, world):self.world=world
    def add(self, obj):obj.world=self.world;self.world.objects.append(obj);return obj
    def add_default_ground_plane(self, **kwargs):self.world.has_ground=True

class World:
    def __init__(self, physics_dt=.02, **kwargs):
        self.dt=physics_dt;self.objects=[];self.scene=Scene(self);self.data=None;self.model=None;self.has_ground=False;self.viewer=None
    @staticmethod
    def clear_instance():pass
    def reset(self):
        root=ET.Element('mujoco',model='ported_isaac_cuboids')
        ET.SubElement(root,'option',timestep=str(self.dt),gravity='0 0 -9.81',integrator='implicitfast')
        visual=ET.SubElement(root,'visual');ET.SubElement(visual,'global',offwidth='1280',offheight='720')
        wb=ET.SubElement(root,'worldbody');ET.SubElement(wb,'light',pos='0 0 10',dir='0 0 -1')
        # Explicit floor; original code may omit the floor when materials load.
        # The Isaac task writes the already filtered Mecanum body velocity into
        # the dynamic cuboid every physics tick.  A normal Coulomb plane would
        # apply a second, unmodeled tire friction pass and make the actual body
        # motion diverge from the drive model.  Keep normal support/collision,
        # while leaving tangential resistance to MecanumDriveModel.
        ET.SubElement(wb,'geom',name='ground',type='plane',size='20 20 .1',
                      friction='0 0 0',rgba='.3 .3 .3 1')
        for obj in self.objects:
            body=ET.SubElement(wb,'body',name=obj.name,pos=' '.join(map(str,obj.position)))
            if obj.dynamic:ET.SubElement(body,'freejoint',name=obj.name+'_joint')
            attrs=dict(name=obj.name+'_geom',type='box',size=' '.join(map(str,obj.scale/2)),rgba=' '.join(map(str,[*obj.color,1])))
            if obj.dynamic:
                attrs['mass']=str(obj.mass)
                if obj.material:attrs['friction']=f"{obj.material.parameters.get('dynamic_friction',.5)} .005 .0001"
            elif isinstance(obj,FixedCuboid):attrs.update(contype='1',conaffinity='1')
            else:attrs.update(contype='0',conaffinity='0')
            ET.SubElement(body,'geom',**attrs)
        # MuJoCo otherwise mixes floor/body friction using the maximum.  An
        # explicit pair is needed to make only the support contact frictionless.
        contact=ET.SubElement(root,'contact')
        for obj in self.objects:
            if obj.dynamic:
                ET.SubElement(contact,'pair',geom1='ground',geom2=obj.name+'_geom',
                              condim='1',friction='0 0 0 0 0')
        self.xml=ET.tostring(root,encoding='unicode')
        self.model=mujoco.MjModel.from_xml_string(self.xml);self.data=mujoco.MjData(self.model)
        for obj in self.objects:
            obj.bid=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_BODY,obj.name)
            if obj.dynamic:obj.jid=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_JOINT,obj.name+'_joint')
        mujoco.mj_forward(self.model,self.data)
    def step(self, render=False):
        mujoco.mj_step(self.model,self.data);mujoco.mj_forward(self.model,self.data)
        if render:
            if self.viewer is None:
                from mujoco import viewer
                self.viewer=viewer.launch_passive(self.model,self.data)
            self.viewer.sync()
    def stop(self):
        if self.viewer:self.viewer.close()
    def apply_parameters(self,p):
        """Explicit mapping; PhysX static/dynamic friction has no exact MJ equivalent."""
        self.model.opt.gravity[:]=[0,0,-float(p.gravity)]
        self.model.opt.iterations=int(p.solver_position_iterations)+int(p.solver_velocity_iterations)
        floor=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_GEOM,'ground')
        # See the support comment in reset().  Ground material values remain
        # recorded in resolved_parameters.json, but are not applied as a
        # second lateral drive model.
        self.model.geom_friction[floor,:]=0.0
        for obj in self.objects:
            if not obj.dynamic:continue
            b=obj.bid;adr=self.model.jnt_dofadr[obj.jid]
            length,width,height=obj.scale;m=float(p.car_mass)
            iz=float(p.yaw_inertia_kgm2) or m*(length**2+width**2)/12
            self.model.body_inertia[b]=[m*(width**2+height**2)/12,m*(length**2+height**2)/12,iz]
            # MuJoCo damping is force/velocity; PhysX damping is acceleration/velocity.
            self.model.dof_damping[adr:adr+3]=m*float(p.linear_damping)
            self.model.dof_damping[adr+3:adr+6]=self.model.body_inertia[b]*float(p.angular_damping)
        mujoco.mj_setConst(self.model,self.data);mujoco.mj_forward(self.model,self.data)
    def render_rgb(self, width=640, height=480):
        with mujoco.Renderer(self.model,width=width,height=height) as renderer:
            camera=mujoco.MjvCamera();mujoco.mjv_defaultCamera(camera)
            ego=next(x for x in self.objects if x.name=='evader')
            camera.lookat[:]=self.data.xpos[ego.bid];camera.distance=9.;camera.elevation=-75.;camera.azimuth=90.
            renderer.update_scene(self.data,camera=camera);return renderer.render()
