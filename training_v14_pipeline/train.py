"""V12b: Medium-only SDRL high-level PPO with configurable expert pool / period / PPO settings."""
import argparse,collections,json,pickle,random,time
from functools import partial
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv,VecNormalize
from runtime import ROOT,ScenarioEnv,GateEnv,atomic,sha,verify_code
from evaluate import evaluate

def factory(cfg,index,out):
 kwargs={'band':cfg['train_band'],'split':cfg['train_split'],'worker':index,'workers':cfg['workers']}
 env=GateEnv(cfg['domain'],cfg['experts'],gate=cfg.get('gate'),**kwargs) if cfg['method']=='nn' else ScenarioEnv(cfg['domain'],cfg['method'],**kwargs)
 return Monitor(env,str(Path(out)/'episodes'/f'worker_{index:02d}'),info_keywords=('outcome','band'))

def actor_signature(model):
 import hashlib
 digest=hashlib.sha256()
 for name,value in sorted(model.policy.state_dict().items()):
  if name.startswith(('mlp_extractor.policy_net.','action_net.')) or name=='log_std':digest.update(name.encode());digest.update(value.detach().cpu().numpy().tobytes())
 return digest.hexdigest()

def validate_training_inputs(cfg):
 if cfg['method'] in ['pure','residual'] and cfg.get('init') not in ['gym','random']:
  source=Path(cfg.get('source',cfg['experts'][cfg['method']]))
  m=json.loads((source/'manifest.json').read_text())
  if m.get('reward_profile')!='pure' or m.get('reward_revision')!='v14_shared_pure_reward_v1':
   raise ValueError('Shared-reward continuation requires a verified shared-reward source checkpoint')
 if cfg['method']=='nn':
  paths=set(cfg['experts'].values())|{e['path'] for e in cfg.get('gate',{}).get('pool',[]) if e['kind']!='pn'}
  for path in paths:
   m=json.loads((Path(path)/'manifest.json').read_text())
   if m.get('reward_profile')!='pure' or m.get('reward_revision')!='v14_shared_pure_reward_v1':
    raise ValueError('Train and register shared-reward experts before training this release gate')
   if m.get('domain')!=cfg['domain']:
    raise ValueError('Expert domain mismatch')

def train(cfg,out):
 source_hash=verify_code();validate_training_inputs(cfg);torch.set_num_threads(1);out=Path(out);out.mkdir(parents=True,exist_ok=False);(out/'episodes').mkdir()
 assert cfg['method'] in ['pure','residual','nn'] and cfg['train_band'] in ['easy','medium'] and (cfg['train_band']=='medium' or cfg['method']!='nn')
 if not cfg.get('smoke',False):assert all(not json.loads((Path(path)/'manifest.json').read_text()).get('smoke',False) for path in cfg['experts'].values())
 atomic(out/'configuration.json',cfg)
 raw=SubprocVecEnv([partial(factory,cfg,index,str(out)) for index in range(cfg['workers'])],start_method='spawn')
 if cfg['method']=='nn':
  norm=VecNormalize(raw,norm_obs=True,norm_reward=True,gamma=.999,clip_obs=10.)
  model=PPO('MlpPolicy',norm,seed=int(cfg.get('seed',0)),device='cpu',learning_rate=cfg['learning_rate'],n_steps=cfg['rollout_steps'],batch_size=cfg['batch_size'],n_epochs=int(cfg.get('gate',{}).get('n_epochs',10)),gamma=.999,gae_lambda=.99 if cfg['domain']=='3d' else .95,ent_coef=float(cfg.get('gate',{}).get('ent_coef',.01)),policy_kwargs={'net_arch':{'pi':list(cfg.get('gate',{}).get('net',[256,256])),'vf':list(cfg.get('gate',{}).get('net',[256,256]))}})
  source_steps=source_decisions=0
 elif cfg.get('init')=='gym':
  norm=VecNormalize(raw,norm_obs=True,norm_reward=True,gamma=.999,clip_obs=10.)
  model=PPO('MlpPolicy',norm,seed=cfg['seed'],device='cpu',learning_rate=3e-4,n_steps=cfg['rollout_steps'],batch_size=512,n_epochs=10,gamma=.999,gae_lambda=.95,clip_range=.2,ent_coef=.01 if cfg['method']=='pure' else .004,policy_kwargs={'net_arch':{'pi':[256,256],'vf':[256,256]}})
  assert cfg['rollout_steps']==2048
  source_steps=source_decisions=0
 elif cfg.get('init')=='random':
  norm=VecNormalize(raw,norm_obs=False,norm_reward=True,gamma=.999,clip_reward=10.)
  model=PPO('MlpPolicy',norm,seed=cfg['seed'],device='cpu',learning_rate=cfg['learning_rate'],n_steps=cfg['rollout_steps'],batch_size=cfg['batch_size'],n_epochs=5,gamma=.999,gae_lambda=.995,ent_coef=cfg.get('ent_coef',.003),clip_range=.2,target_kl=.03,policy_kwargs={'net_arch':{'pi':[128,128],'vf':[128,128]},'log_std_init':-1.6 if cfg['method']=='pure' else -2.3})
  source_steps=source_decisions=0
 else:
  source=Path(cfg.get('source',cfg['experts'][cfg['method']]));manifest=json.loads((source/'manifest.json').read_text())
  assert all(sha(source/name)==value for name,value in manifest['files'].items())
  norm=VecNormalize.load(source/'vecnormalize.pkl',raw);model=PPO.load(source/'model.zip',env=norm,device='cpu')
  assert model.n_steps==cfg['rollout_steps'];source_decisions=model.num_timesteps
  source_steps=manifest.get('combined_trained_steps',manifest.get('trained_steps'))
  if source_steps is None and 'trained_task_transitions' in manifest:source_steps=int(manifest['trained_task_transitions'])+int(manifest.get('source_task_transitions') or 0)
  assert source_steps is not None
  model.learning_rate=cfg['learning_rate'];model.lr_schedule=lambda _:cfg['learning_rate'];model.ent_coef=cfg.get('ent_coef',.001)
  for group in model.policy.optimizer.param_groups:group['lr']=cfg['learning_rate']
 norm.training=True;norm.norm_reward=True
 task_steps=trained_tasks=decisions=rollouts=0;counts=collections.Counter();development=[];best=None;beg=time.monotonic();initial_actor=actor_signature(model)
 def state(phase,error=None):
  atomic(out/'state.json',{'phase':phase,'domain':cfg['domain'],'method':cfg['method'],'training_band':cfg['train_band'],'task_transitions':task_steps,'trained_task_transitions':trained_tasks,'gate_or_actor_decisions':decisions,'source_task_transitions':source_steps,'budget':cfg['budget'],'rollouts':rollouts,'optimizer_updates':model._n_updates,'outcomes':dict(counts),'development':development,'wall_s':time.monotonic()-beg,'error':error,'smoke':cfg.get('smoke',False)})
 def save(tag):
  folder=out/'checkpoints'/tag;folder.mkdir(parents=True,exist_ok=False);model.save(folder/'model.zip');norm.save(folder/'vecnormalize.pkl')
  with (folder/'rng.pkl').open('wb') as stream:pickle.dump({'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state()},stream)
  manifest={'domain':cfg['domain'],'method':cfg['method'],'training_band':cfg['train_band'],'reward_profile':'pure' if cfg['method']!='nn' else 'neutral','reward_revision':'v14_shared_pure_reward_v1','gate_reward_mode':cfg.get('gate',{}).get('reward','neutral') if cfg['method']=='nn' else None,'trained_task_transitions':trained_tasks,'source_task_transitions':source_steps,'source_actor_decisions':source_decisions,'actor_or_gate_decisions':decisions,'source_code_manifest_sha256':source_hash,'experts':{key:sha(Path(path)/'manifest.json') for key,path in cfg['experts'].items()},'gate':cfg.get('gate'),'files':{name:sha(folder/name) for name in ['model.zip','vecnormalize.pkl','rng.pkl']},'smoke':cfg.get('smoke',False),'resume':'learner,optimizer,normalizer,RNG saved; fresh environment trajectories'}
  atomic(folder/'manifest.json',manifest);atomic(out/'latest_checkpoint.json',{'checkpoint':str(folder),**manifest});return folder
 def develop(bundle):
  nonlocal best
  state('evaluating_development')
  split='smoke_dev' if cfg.get('smoke') else ('easy_dev' if cfg['train_band']=='easy' else 'nn_dev' if cfg['method']=='nn' else 'baseline_dev')
  result=evaluate(cfg,bundle,cfg['experts'],out/'development'/f'task_{trained_tasks}',cfg['train_band'],split,cfg['development_cases'],cfg['eval_workers'])
  score=(result['success'],result['mean_raw_return']);development.append({'trained_task_transitions':trained_tasks,**{key:value for key,value in result.items() if key!='rows'}})
  if trained_tasks>0 and (best is None or score>best):
   best=score;atomic(out/'selected_checkpoint.json',{'checkpoint':str(bundle),'trained_task_transitions':trained_tasks,'selection':cfg['train_band']+' development success, then mean raw return, then earlier checkpoint; no test/Hard use','score':list(score)})
 class Track(BaseCallback):
  def _on_step(self):
   nonlocal task_steps,decisions
   decisions+=cfg['workers']
   for info in self.locals['infos']:
    task_steps+=int(info['task_transitions'])
    if 'episode' in info:counts[info['episode']['outcome']]+=1
   if self.n_calls%32==0:state('training')
   return True
 try:
  first=save('task_0');develop(first);state('training');next_checkpoint=cfg['checkpoint_every']
  while task_steps<cfg['budget']:
   model.learn(cfg['workers']*cfg['rollout_steps'],reset_num_timesteps=False,callback=Track());trained_tasks=task_steps;rollouts+=1
   assert model.num_timesteps==source_decisions+decisions
   metrics={name:float(value) for name,value in model.logger.name_to_value.items() if isinstance(value,(int,float,np.number))}
   assert all(np.isfinite(value) for value in metrics.values())
   atomic(out/'optimization'/f'rollout_{rollouts:05d}.json',{'task_transitions':trained_tasks,'metrics':metrics})
   if rollouts==1:
    assert actor_signature(model)!=initial_actor
    bundle=save('first_update');atomic(out/'first_update_receipt.json',{'actor_changed':True,'trained_task_transitions':trained_tasks,'actor_or_gate_decisions':decisions,'source_task_transitions':source_steps,'checkpoint':str(bundle),'initial_actor_sha256':initial_actor,'updated_actor_sha256':actor_signature(model)})
   if trained_tasks>=next_checkpoint or trained_tasks>=cfg['budget']:
    bundle=save(f'task_{trained_tasks}');develop(bundle)
    while next_checkpoint<=trained_tasks:next_checkpoint+=cfg['checkpoint_every']
   state('training')
  selected=json.loads((out/'selected_checkpoint.json').read_text())
  atomic(out/'completed.json',{'domain':cfg['domain'],'method':cfg['method'],'training_band':cfg['train_band'],'trained_task_transitions':trained_tasks,'requested_task_transitions':cfg['budget'],'budget_overshoot':trained_tasks-cfg['budget'],'selected':selected,'smoke':cfg.get('smoke',False),'test_selection':False});state('complete')
 except BaseException as error:
  try:save('interrupted')
  except Exception:pass
  state('failed',repr(error));raise
 finally:norm.close()

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--config',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();train(json.loads(args.config.read_text()),args.output)
