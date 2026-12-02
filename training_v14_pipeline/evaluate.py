"""Paired four-method evaluation with immutable models and independent cases."""
import collections,concurrent.futures,json
from pathlib import Path
import numpy as np
import torch
from runtime import ScenarioEnv,GateEnv,ForestPolicy,load_policy,action,atomic,sha
_ENV=None;_POLICY=None;_METHOD=None;_BUNDLE=None

def initialize(cfg,bundle,experts,band,split):
 global _ENV,_POLICY,_METHOD,_BUNDLE
 torch.set_num_threads(1);_METHOD=cfg['method'];_BUNDLE=Path(bundle)
 _ENV=ScenarioEnv(cfg['domain'],_METHOD,band,split) if _METHOD in ['pure','residual'] else GateEnv(cfg['domain'],experts,band,split,gate=cfg.get('gate'))
 if _METHOD=='rule':
  manifest=json.loads((_BUNDLE/'manifest.json').read_text());assert sha(_BUNDLE/'rf16.json')==manifest['files']['rf16.json'];_POLICY=ForestPolicy(_BUNDLE/'rf16.json')
 else:_POLICY=load_policy(bundle)

def episode(case):
 obs,initial=_ENV.reset(options={'case_id':case});total=0.;steps=0
 while True:
  command=_POLICY.predict(obs) if _METHOD=='rule' else action(_POLICY,obs)
  obs,reward,terminal,truncated,info=_ENV.step(command);total+=reward;steps+=info['task_transitions']
  if terminal or truncated:break
 return {'case':case,'case_seed':initial['case_seed'],'initial_sha256':initial['initial_sha256'],'band':initial['band'],'method':_METHOD,'success':info['done_goal'],'outcome':info['outcome'],'raw_return':total,'task_transitions':steps,'closest_goal_m':info['closest_goal_m'],'gate_episode':info.get('gate_episode')}

def evaluate(cfg,bundle,experts,out,band,split,n=256,workers=8):
 out=Path(out);out.mkdir(parents=True,exist_ok=False);rows=[]
 with concurrent.futures.ProcessPoolExecutor(max_workers=workers,initializer=initialize,initargs=(cfg,str(bundle),experts,band,split)) as pool:
  for row in pool.map(episode,range(n)):
   rows.append(row)
   if len(rows)%16==0:atomic(out/'progress.json',{'done':len(rows),'total':n})
 result={'domain':cfg['domain'],'method':cfg['method'],'band':band,'split':split,'n':n,'success':sum(row['success'] for row in rows),'mean_raw_return':float(np.mean([row['raw_return'] for row in rows])),'outcomes':dict(collections.Counter(row['outcome'] for row in rows)),'task_transitions':sum(row['task_transitions'] for row in rows),'rows':rows,'scope':'simplified V8; independent paired initial conditions; no normalizer updates'}
 atomic(out/'summary.json',result);return result

def compare(domain,baselines,nn,rule,experts,out,n=1000,workers=8):
 out=Path(out);out.mkdir(parents=True,exist_ok=False);results={};initials={}
 for band in ['easy','medium','hard']:
  results[band]={}
  for method,bundle in [('pure',baselines['pure']),('residual',baselines['residual']),('nn',nn),('rule',rule)]:
   result=evaluate({'domain':domain,'method':method},bundle,experts,out/f'{band}_{method}',band,'test',n,workers)
   seeds=[(row['case_seed'],row['initial_sha256']) for row in result['rows']]
   if band in initials:assert seeds==initials[band],'Comparison scenes differ'
   else:initials[band]=seeds
   results[band][method]={key:value for key,value in result.items() if key!='rows'}
   atomic(out/'progress.json',{'completed_conditions':sum(len(value) for value in results.values()),'total_conditions':12})
 atomic(out/'summary.json',{'domain':domain,'baselines':'Pure/Residual additional Medium-trained controls, not the Easy expert checkpoints','paired_initial_states_verified':True,'results':results,'test_used_for_selection':False});return results
