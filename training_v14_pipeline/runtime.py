"""V14: Gym-parity task parameters (training_v14_env); V12c gate options; seed base 2.8e9."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import hashlib,json,pickle,sys
from pathlib import Path
import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
ROOT=Path(__file__).resolve().parent;BASE=ROOT.parent
ENVROOT=BASE/'training_v14_env'
sys.path.insert(0,str(ENVROOT));os.environ['CPS_REFERENCE_ROOT']=str(BASE/'reference_3d_aero')
from balanced_env import BalancedEnv,contract,original_sampler
from train_balanced import atomic,sha
SPLITS=['baseline_train','baseline_dev','nn_train','nn_dev','rule_fit','rule_dagger1','rule_dagger2','fidelity','test','smoke','smoke_train','smoke_dev','smoke_fit','smoke_dagger1','smoke_dagger2','smoke_fidelity','smoke_compare','easy_train','easy_dev','comp_audit','nn_select','confirm']

def scenario_seed(domain,band,split,case,run=0):
 assert domain in ['3d','aero'] and band in ['easy','medium','hard'] and split in SPLITS
 assert 0<=case<100000 and 0<=run<3
 return 2800000000+200000000*int(domain=='aero')+50000000*['easy','medium','hard'].index(band)+2000000*SPLITS.index(split)+100000*run+case

def verify_code():
 manifest=json.loads((ROOT/'source_manifest.json').read_text())
 for name,digest in manifest['files'].items():assert sha(ROOT/name)==digest,name
 for name,digest in manifest['environment_files'].items():assert sha(ENVROOT/name)==digest,name
 assert sha(BASE/'reference_3d_aero/01_Pure/sns_base_env.py')==manifest['reference_sampler_sha256']
 return sha(ROOT/'source_manifest.json')

def load_policy(bundle):
 bundle=Path(bundle);manifest=json.loads((bundle/'manifest.json').read_text())
 assert all(sha(bundle/name)==value for name,value in manifest['files'].items())
 with (bundle/'vecnormalize.pkl').open('rb') as stream:norm=pickle.load(stream)
 norm.training=False;norm.norm_reward=False
 model=PPO.load(bundle/'model.zip',device='cpu');model.policy.set_training_mode(False)
 return model,norm

def action(policy,obs):
 model,norm=policy
 return model.predict(norm.normalize_obs(np.asarray(obs,np.float32)[None,:]),deterministic=True)[0][0]

class ScenarioEnv(BalancedEnv):
 def __init__(self,domain,method,band,split,worker=0,workers=1,run=0,reward_profile=None):
  if split.startswith('easy'):assert band=='easy','Easy splits are Easy-band only'
  elif split not in ['test','comp_audit','confirm'] and not split.startswith('smoke') and band!='medium':raise ValueError('Baseline/high-level/teacher stages are Medium only')
  super().__init__(domain,method,band,stage=2,worker=worker,workers=workers,reward_profile=reward_profile)
  self.namespace=split;self.run=run
 def reset(self,*,seed=None,options=None):
  case=int((options or {}).get('case_id',(self.episode_index+1)*self.workers+self.worker))
  assigned=scenario_seed(self.domain,self.band,self.namespace,case,self.run)
  obs,info=super().reset(seed=assigned,options={'case_id':case})
  state=np.concatenate([self.positions.ravel(),self.velocities.ravel(),self.goal]).astype('<f8')
  info.update(split=self.namespace,initial_sha256=hashlib.sha256(state.tobytes()).hexdigest())
  return obs,info

class ExpertBank:
 def __init__(self,paths,pool=None):
  self.paths=paths;self.pool=pool or [{'name':m,'kind':m,'path':paths[m]} for m in ['pure','residual']]
  self.policies=[load_policy(e['path']) if e['kind']!='pn' else None for e in self.pool]
  self.hashes={e['name']:sha(Path(e['path'])/'manifest.json') for e in self.pool if e['kind']!='pn'}
 def controls(self,obs,env):
  out=[]
  for e,policy in zip(self.pool,self.policies):
   if e['kind']=='pn':out.append(np.asarray(env.compose_residual(np.zeros(2,np.float32)),np.float32));continue
   u=np.clip(np.asarray(action(policy,obs),np.float32),-1,1)
   out.append(u if e['kind']=='pure' else np.asarray(env.compose_residual(u),np.float32))
  return out

class GateEnv(gym.Env):
 def __init__(self,domain,experts,band='medium',split='nn_train',worker=0,workers=1,run=0,gate=None):
  super().__init__();gate=gate or {};self.base=ScenarioEnv(domain,'pure',band,split,worker,workers,run,reward_profile='neutral')
  self.bank=ExpertBank(experts,gate.get('pool'));self.period=int(gate.get('period',5));self.reward_mode=gate.get('reward','neutral');assert self.reward_mode in ['neutral','success','hybrid'];self.K=len(self.bank.pool)
  self.observation_space=gym.spaces.Box(-np.inf,np.inf,(31+4*self.K-2,),np.float32);self.action_space=gym.spaces.Discrete(self.K)
 def features(self):
  self.candidates=self.bank.controls(self.obs,self.base);c=self.candidates
  return np.concatenate([self.obs,*c,*[x-c[0] for x in c[1:]]]).astype(np.float32)
 def reset(self,*,seed=None,options=None):
  super().reset(seed=seed);self.obs,info=self.base.reset(options=options)
  self.last_choice=None;self.choices=[0]*self.K;self.expert_steps=[0]*self.K;self.switches=0;self.total_steps=0;self.decisions=0
  return self.features(),info
 def step(self,choice):
  choice=int(np.asarray(choice).item());assert 0<=choice<self.K
  switched=self.last_choice is not None and choice!=self.last_choice;self.last_choice=choice;self.switches+=int(switched)
  reward=0.;ticks=0;terminal=truncated=False
  for tick in range(self.period):
   if tick:self.candidates=self.bank.controls(self.obs,self.base)
   self.obs,r,terminal,truncated,info=self.base.step(self.candidates[choice]);reward+=r;ticks+=1
   if terminal or truncated:break
  if self.reward_mode!='neutral':
   term=0. if info['outcome'] is None else (1. if info['outcome']=='goal' else -1.)
   reward=term if self.reward_mode=='success' else .2*reward+500.*term
  self.choices[choice]+=1;self.expert_steps[choice]+=ticks;self.total_steps+=ticks;self.decisions+=1
  info.update(task_transitions=ticks,expert_choice=choice,expert_switch=bool(switched))
  if terminal or truncated:info['gate_episode']={'choices':list(self.choices),'expert_task_steps':list(self.expert_steps),'switches':self.switches,'task_steps':self.total_steps,'decisions':self.decisions}
  return self.features(),float(reward),terminal,truncated,info
 def close(self):self.base.close()

class ForestPolicy:
 """Plain probability-mean tree routing; never calls an NN teacher at inference."""
 def __init__(self,path):self.data=json.loads(Path(path).read_text())
 def predict(self,obs):
  x=np.asarray(obs,np.float32);sums=np.zeros(len(self.data['classes']))
  for tree in self.data['trees']:
   node=0
   while tree['left'][node]!=tree['right'][node]:
    node=tree['left'][node] if float(x[tree['feature'][node]])<=tree['threshold'][node] else tree['right'][node]
   sums+=tree['probabilities'][node]
  return int(self.data['classes'][int(np.argmax(sums))])

def export_forest(forest,path,count):
 trees=[]
 for estimator in forest.estimators_[:count]:
  tree=estimator.tree_;values=tree.value[:,0,:];values=values/np.maximum(values.sum(axis=1,keepdims=True),1e-15)
  trees.append({'left':tree.children_left.tolist(),'right':tree.children_right.tolist(),'feature':tree.feature.tolist(),'threshold':tree.threshold.tolist(),'probabilities':values.tolist()})
 atomic(path,{'schema':'v8_probability_mean_forest_v1','classes':[int(c) for c in forest.classes_],'input_dim':int(forest.n_features_in_),'trees':trees,'aggregation':'mean per-tree class probability then argmax; first class on tie','prefix_indices':list(range(count)),'NN_fallback':False})
