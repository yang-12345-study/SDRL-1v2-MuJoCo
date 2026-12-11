"""Fresh MuJoCo expert training, native interfaces, explicit bottom limit."""
import argparse,json,sys,time,hashlib,os,csv,subprocess
from collections import Counter,deque
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.logger import configure
import gymnasium as gym
from mujoco_env.policies import make_policy_env

def atomic_json(path,data):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data,indent=2,allow_nan=False))
    temporary.replace(path)

class EpisodeLog(gym.Wrapper):
    """Record true terminal outcomes separately from reward-based estimates."""
    def __init__(self,env,out):
        super().__init__(env);self.counts=Counter();self.recent=deque(maxlen=100)
        self.stream=(out/'episodes.csv').open('w',newline='')
        self.writer=csv.DictWriter(self.stream,fieldnames=[
            'episode','scene_seed','sensor_seed','return','outcome','success','high_steps','bottom_steps'])
        self.writer.writeheader();self.stream.flush()
    def reset(self,**kwargs):
        result=self.env.reset(**kwargs)
        self.reward_sum=0.;self.high_steps=0;self.bottom_start=self.env.total_bottom_steps
        self.scene_seed=int(self.env.env._port_scene_seed)
        return result
    def step(self,action):
        obs,reward,terminated,truncated,info=self.env.step(action)
        self.reward_sum+=float(reward);self.high_steps+=1
        if terminated or truncated:
            outcome=info['outcome']
            if outcome not in ('goal','caught','oob','timeout'):raise ValueError(outcome)
            self.counts[outcome]+=1;self.recent.append((outcome,self.reward_sum))
            self.writer.writerow(dict(episode=sum(self.counts.values())-1,
                scene_seed=self.scene_seed,sensor_seed=self.scene_seed+500000,
                **{'return':self.reward_sum},outcome=outcome,success=int(outcome=='goal'),
                high_steps=self.high_steps,bottom_steps=self.env.total_bottom_steps-self.bottom_start))
            self.stream.flush()
        return obs,reward,terminated,truncated,info
    def stats(self):
        n=len(self.recent)
        return dict(training_episodes=sum(self.counts.values()),training_outcomes=dict(self.counts),
            recent_window_episodes=n,
            recent_training_success_rate=sum(x[0]=='goal' for x in self.recent)/n if n else None,
            recent_training_mean_return=sum(x[1] for x in self.recent)/n if n else None)
    def close(self):
        self.stream.close();super().close()

def main():
    p=argparse.ArgumentParser();p.add_argument('--arch',choices=['m1','m2'],required=True)
    p.add_argument('--tier',type=int,choices=[8],required=True);p.add_argument('--limit',type=int,required=True)
    p.add_argument('--seed',type=int,default=0);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--config',type=Path,required=True);p.add_argument('--scenario',choices=['train'],default='train')
    p.add_argument('--eval-every-bottom',type=int,default=0)
    p.add_argument('--eval-episodes',type=int,default=20)
    p.add_argument('--final-eval-episodes',type=int,default=0)
    p.add_argument('--pursuers',type=int,choices=[2],default=2)
    a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    a.out.mkdir(parents=True,exist_ok=True)
    if (a.out/'config.json').exists():raise RuntimeError('Output exists; refusing to overwrite training')
    full_protocol=json.loads(a.config.read_text()) if a.config else {}
    task_params=dict(full_protocol.get('task_params', full_protocol))
    difficulty=float(full_protocol.get('training_difficulties', {}).get(f'D{a.tier}', .25+.05*a.tier))
    if a.pursuers==2 and a.eval_every_bottom:raise ValueError('Use evaluate.py after training is complete')
    env=make_policy_env(a.arch,pursuers=a.pursuers,difficulty=difficulty,scenario=a.scenario,
        goal_r=float(task_params.get('goal_r',.3)),capture_r=float(task_params.get('capture_r',.6)),config=task_params)
    assert env.env.params.capture_r==float(task_params.get('capture_r',.6))
    # SB3 supplies the first seed explicitly. Continue with the next case.
    env._ep_seed = a.seed + 1
    episodes=EpisodeLog(env,a.out)
    wrapped=Monitor(episodes,str(a.out/'monitor.csv'),info_keywords=('outcome',))
    model=RecurrentPPO('MlpLstmPolicy',wrapped,device='cpu',seed=a.seed,
        n_steps=240,batch_size=120,n_epochs=10,gamma=.997,gae_lambda=.95,
        clip_range=.2,ent_coef=.01,learning_rate=3e-4,policy_kwargs={'net_arch':[128,128]},verbose=1)
    model.set_logger(configure(str(a.out/'ppo'),['csv']))
    config=vars(a).copy();config['out']=str(a.out);config['config']=str(a.config) if a.config else None
    config.update(backend='mujoco',initialization='from_scratch',profile='sensor_noisy',
        scene_distribution='formation_v6_'+a.scenario,difficulty=difficulty,oracle_track_initialization=False,
        cross_engine_equivalence_verified=False,torch_threads=1,protocol=full_protocol,
        protocol_sha256=hashlib.sha256(a.config.read_bytes()).hexdigest() if a.config else None,
        pid=os.getpid(),cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES',''),
        effective_capture_r=float(env.env.params.capture_r),effective_goal_r=float(env.env.params.goal_r),
        trainer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    atomic_json(a.out/'config.json',config)
    start=time.time();last=0;next_eval=a.eval_every_bottom;eval_jobs=[]
    def launch_eval(weights,label,count,seed):
        out=a.out/label;out.mkdir(exist_ok=False)
        command=[sys.executable,str(Path(__file__).with_name('eval_trained_1v2.py')),
            '--run',str(a.out),'--weights',str(weights),'--episodes',str(count),
            '--seed',str(seed),'--out',str(out)]
        with (out/'eval.log').open('w') as log:
            child=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,
                stderr=subprocess.STDOUT,start_new_session=True)
        eval_jobs.append(dict(label=label,pid=child.pid,weights=str(weights),episodes=count,scene_seed_start=seed))
        atomic_json(a.out/'eval_jobs.json',eval_jobs)
        print(json.dumps(dict(event='evaluation_started',**eval_jobs[-1])),flush=True)
    print(json.dumps(dict(event='training_started',pid=os.getpid(),arch=a.arch,tier=a.tier,
        capture_r=env.env.params.capture_r,goal_r=env.env.params.goal_r,limit=a.limit)),flush=True)
    while env.total_bottom_steps<a.limit:
        model.learn(total_timesteps=240,reset_num_timesteps=False)
        actual=int(env.total_bottom_steps)
        state={'bottom_steps':actual,'target':a.limit,'high_steps':int(model.num_timesteps),
               'elapsed_seconds':time.time()-start,'bottom_steps_per_second':actual/(time.time()-start),
               **episodes.stats()}
        atomic_json(a.out/'progress.json',state)
        model.logger.record('task/bottom_steps',actual)
        if episodes.recent:
            model.logger.record('task/recent_training_success_rate',state['recent_training_success_rate'])
            model.logger.record('task/recent_training_mean_return',state['recent_training_mean_return'])
        model.logger.dump(step=model.num_timesteps)
        if actual//250000>last:
            model.save(a.out/f'checkpoint_{actual:09d}');last=actual//250000
            print(json.dumps(dict(event='training_progress',**state)),flush=True)
        if a.eval_every_bottom>0 and actual>=next_eval and actual<a.limit:
            weights=a.out/f'eval_checkpoint_{actual:09d}.zip';model.save(weights)
            launch_eval(weights,f'eval_at_{actual:09d}',a.eval_episodes,73414000)
            next_eval=(actual//a.eval_every_bottom+1)*a.eval_every_bottom
    model.save(a.out/'final');atomic_json(a.out/'complete.json',state);wrapped.close()
    if a.final_eval_episodes:
        launch_eval(a.out/'final.zip','eval100_paired_v1',a.final_eval_episodes,73114000)
    print(json.dumps(dict(event='training_complete',**state)),flush=True)
if __name__=='__main__':main()
