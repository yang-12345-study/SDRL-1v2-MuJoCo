"""One outcome rule and numeric-only reward accounting for train/eval."""
import math
import numpy as np
import gymnasium as gym

def reward_parts(info):
    return {k:float(v) for k,v in info.items() if k.startswith('reward_')
            and k not in ('reward_total_raw','reward_total_clipped')
            and isinstance(v,(int,float,np.integer,np.floating))}

def outcome(info):
    # Same priority as native legacy terminal reward calculation.
    return next((k for k in ('oob','goal','caught','timeout') if info.get('done_'+k)), 'running')

class EpisodeStats(gym.Wrapper):
    def reset(self,**kwargs):
        obs,info=self.env.reset(**kwargs)
        self.seed_info={k:info[k] for k in ('scene_seed','sensor_seed','navigation_seed','interface_version') if k in info}
        self.sums={};self.ret=0.;self.steps=0
        return obs,info
    def step(self,action):
        obs,r,t,tr,info=self.env.step(action)
        self.steps+=1;self.ret+=float(r)
        for k,v in reward_parts(info).items():self.sums[k]=self.sums.get(k,0.)+v
        if t or tr:
            info=dict(info);info['episode_audit']=dict(self.seed_info,reward=self.ret,length=self.steps,
                outcome=outcome(info),success=outcome(info)=='goal',reward_parts_sum=self.sums.copy(),
                terminated=bool(t),truncated=bool(tr))
        return obs,r,t,tr,info
