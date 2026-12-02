"""Bounded curriculum PPO, independent artifacts for a simplified MuJoCo model."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import argparse,collections,concurrent.futures,hashlib,json,pickle,random,time
from functools import partial
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv,VecNormalize
from balanced_env import BalancedEnv,contract
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(p,value):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(value,ensure_ascii=False,indent=2));q.replace(p)
def factory(domain,method,index,out):return Monitor(BalancedEnv(domain,method,stage=0,worker=index,workers=8),str(Path(out)/'episodes'/f'worker_{index:02d}'),info_keywords=('outcome','stage','band'))

def evaluate_case(spec):
 cfg,bundle,stage,band,case=spec;torch.set_num_threads(1);model=PPO.load(Path(bundle)/'model.zip',device='cpu')
 with (Path(bundle)/'vecnormalize.pkl').open('rb') as f:norm=pickle.load(f)
 norm.training=False;norm.norm_reward=False;e=BalancedEnv(cfg['domain'],cfg['method'],band=band,stage=stage,split='dev');total=0
 try:
  obs,initial=e.reset(options={'case_id':case})
  for tick in range(e.max_steps):
   a=model.predict(norm.normalize_obs(obs[None,:]),deterministic=True)[0][0];obs,r,t,u,i=e.step(a);total+=r
   if t or u:break
  return {'case':case,'case_seed':initial['case_seed'],'stage':stage,'band':band,'goal_radius_m':initial['goal_radius_m'],'success':i['done_goal'],'outcome':i['outcome'],'return':total,'closest_goal_m':i['closest_goal_m'],'speed_m_s':i['speed_m_s'],'steps':tick+1}
 finally:e.close()

def evaluate(cfg,bundle,out,scenarios,case_start=1000,n=16):
 out=Path(out);out.mkdir(parents=True,exist_ok=False);specs=[(cfg,str(bundle),s,b,c) for s,b in scenarios for c in range(case_start,case_start+n)];rows=[]
 with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
  futures=[pool.submit(evaluate_case,s) for s in specs]
  for future in concurrent.futures.as_completed(futures):
   row=future.result();rows.append(row);atomic(out/f"stage{row['stage']}_{row['band']}_{row['case']}.json",row);atomic(out/'progress.json',{'done':len(rows),'total':len(specs)})
 summary={f'stage{s}_{b}':{'success':sum(r['success'] for r in rows if r['stage']==s and r['band']==b),'n':n,'mean_closest_goal_m':float(np.mean([r['closest_goal_m'] for r in rows if r['stage']==s and r['band']==b])),'goal_radius_m':next(r['goal_radius_m'] for r in rows if r['stage']==s and r['band']==b),'outcomes':dict(collections.Counter(r['outcome'] for r in rows if r['stage']==s and r['band']==b))} for s,b in scenarios}
 result={'summary':summary,'rows':rows,'model':'mild_mujoco_3dof_v11','scope':'simplified training/development tasks, not strict F16 success or final generalization','case_start':case_start};atomic(out/'summary.json',result);return result

def run(domain,method,budget):
 assert budget in [524288,1048576];torch.set_num_threads(1);cfg={'domain':domain,'method':method,'seed':0,'budget':budget,'workers':8,'n_steps':256,'dt':.1,'physics_dt':.02,'contract':contract(),'source_manifest_sha256':sha(ROOT/'source_manifest.json'),'purpose':'bounded curriculum validation; simplified environment','learning_rate':1e-4,'gamma':.999,'gae_lambda':.995,'epochs':5,'target_kl':.03,'actor':[128,128]}
 assert all(sha(ROOT/n)==h for n,h in json.loads((ROOT/'source_manifest.json').read_text()).items())
 out=ROOT/'runs'/f'{domain}_{method}_s0';out.mkdir(parents=True,exist_ok=False);(out/'episodes').mkdir();atomic(out/'configuration.json',cfg)
 raw=SubprocVecEnv([partial(factory,domain,method,i,str(out)) for i in range(8)],start_method='spawn');norm=VecNormalize(raw,norm_obs=False,norm_reward=True,gamma=.999,clip_reward=10.)
 model=PPO('MlpPolicy',norm,seed=0,device='cpu',learning_rate=1e-4,n_steps=256,batch_size=512,n_epochs=5,gamma=.999,gae_lambda=.995,ent_coef=.003,clip_range=.2,target_kl=.03,policy_kwargs={'net_arch':{'pi':[128,128],'vf':[128,128]},'log_std_init':-1.6 if method=='pure' else -2.3})
 if method=='residual':
  with torch.no_grad():model.policy.action_net.weight.zero_();model.policy.action_net.bias.zero_()
 steps=trained=rollouts=stage=0;counts=collections.Counter();recent={s:collections.deque(maxlen=64) for s in [0,1,2]};promotions=[];development=[];beg=time.monotonic()
 def state(phase,error=None):atomic(out/'state.json',{'phase':phase,'domain':domain,'method':method,'steps':steps,'trained_steps':trained,'budget':budget,'rollouts':rollouts,'curriculum_stage':stage,'outcomes':dict(counts),'recent_stage_outcomes':{str(s):dict(collections.Counter(x)) for s,x in recent.items()},'promotions':promotions,'development':development,'wall_s':time.monotonic()-beg,'error':error,'environment':'mild_mujoco_3dof_v11'})
 def save(name):
  p=out/'checkpoints'/name;p.mkdir(parents=True,exist_ok=False);model.save(p/'model.zip');norm.save(p/'vecnormalize.pkl')
  with (p/'rng.pkl').open('wb') as f:pickle.dump({'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state()},f)
  atomic(p/'manifest.json',{'domain':domain,'method':method,'seed':0,'trained_steps':trained,'sampled_steps':steps,'curriculum_stage':stage,'optimizer_epochs':model._n_updates,'model':'mild_mujoco_3dof_v11','contract':contract(),'source_manifest_sha256':sha(ROOT/'source_manifest.json'),'files':{n:sha(p/n) for n in ['model.zip','vecnormalize.pkl','rng.pkl']},'checkpoint_scope':'learner/optimizer/normalizer/RNG; environment trajectories are not restored bit for bit'})
  return p
 class Track(BaseCallback):
  def _on_step(self):
   nonlocal steps
   steps+=8
   for info in self.locals['infos']:
    if 'episode' in info:
     ep=info['episode'];counts[ep['outcome']]+=1;recent[int(ep['stage'])].append(ep['outcome'])
   if self.n_calls%32==0:state('training')
   return True
 try:
  state('initializing');norm.reset();initial=save('task_0');state('evaluating_initial')
  report=evaluate(cfg,initial,out/'development/task_0',[(0,'easy'),(2,'easy')],n=16);development.append({'steps':0,**report['summary']});state('training')
  while steps<budget:
   model.learn(2048,reset_num_timesteps=False,callback=Track());trained=steps;rollouts+=1
   if stage<2 and len(recent[stage])>=64 and recent[stage].count('goal')/64>=(.8 if stage==0 else .75):
    old=stage;stage+=1;raw.env_method('set_stage',stage);promotions.append({'steps':steps,'from_stage':old,'to_stage':stage,'recent64_goals':recent[old].count('goal'),'criterion':'training recent64 at least80%/75%; no development selection'})
   metrics={n:float(v) for n,v in model.logger.name_to_value.items() if isinstance(v,(int,float,np.number))};atomic(out/'optimization'/f'rollout_{rollouts:04d}.json',{'steps':steps,'metrics':metrics})
   if steps%65536==0 or steps==budget:
    bundle=save(f'task_{steps}')
    if steps==budget or steps in [131072,262144]:
     state('evaluating_development');tasks=[(0,'easy'),(1,'easy'),(2,'easy')]+([(2,'medium'),(2,'hard')] if steps==budget else [])
     result=evaluate(cfg,bundle,out/'development'/f'task_{steps}',tasks,n=16);development.append({'steps':steps,**result['summary']})
   state('training')
  atomic(out/'completed.json',{'steps':steps,'trained_steps':trained,'curriculum_stage':stage,'promotions':promotions,'development':development,'strict_environment_success_claimed':False});state('complete')
 except BaseException as error:
  try:save('interrupted')
  except Exception:pass
  state('failed',repr(error));raise
 finally:norm.close()

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--domain',choices=['3d','aero'],required=True);p.add_argument('--method',choices=['pure','residual'],required=True);p.add_argument('--budget',type=int,default=524288);a=p.parse_args();run(a.domain,a.method,a.budget)
