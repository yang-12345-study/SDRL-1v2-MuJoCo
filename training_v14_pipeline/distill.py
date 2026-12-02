"""Medium teacher data + two DAgger rounds; RF256 and fixed first-16 prefix."""
import argparse,collections,concurrent.futures,copy,json,time
from pathlib import Path
import joblib
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from runtime import GateEnv,ForestPolicy,load_policy,action,export_forest,atomic,sha,verify_code
_ENV=None;_TEACHER=None;_BEHAVIOR=None;_FIDELITY=False

def initialize(cfg,teacher,split,behavior,fidelity=False):
 global _ENV,_TEACHER,_BEHAVIOR,_FIDELITY
 torch.set_num_threads(1);_ENV=GateEnv(cfg['domain'],cfg['experts'],band='medium',split=split,gate=cfg.get('gate'));_TEACHER=load_policy(teacher)
 _BEHAVIOR=ForestPolicy(behavior) if behavior else None;_FIDELITY=fidelity

def collect(case):
 obs,initial=_ENV.reset(options={'case_id':case});features=[];labels=[]
 while True:
  label=int(action(_TEACHER,obs));features.append(obs.copy());labels.append(label)
  obs,_,terminal,truncated,info=_ENV.step(_BEHAVIOR.predict(obs) if _BEHAVIOR and not _FIDELITY else label)
  if terminal or truncated:break
 return np.asarray(features,np.float32),np.asarray(labels,np.int64),{'case':case,'case_seed':initial['case_seed'],'initial_sha256':initial['initial_sha256'],'outcome':info['outcome'],'success':info['done_goal'],'task_transitions':_ENV.total_steps,'gate_decisions':_ENV.decisions}

def collect_cases(cfg,teacher,split,behavior,n,fidelity=False):
 chunks=[]
 with concurrent.futures.ProcessPoolExecutor(max_workers=cfg['eval_workers'],initializer=initialize,initargs=(cfg,str(teacher),split,str(behavior) if behavior else None,fidelity)) as pool:
  for item in pool.map(collect,range(n)):chunks.append(item)
 return chunks

def run(cfg,teacher,out):
 if not cfg.get('smoke',False):assert all(not json.loads((Path(path)/'manifest.json').read_text()).get('smoke',False) for path in [teacher,*cfg['experts'].values()])
 verify_code();out=Path(out);out.mkdir(parents=True,exist_ok=False);atomic(out/'configuration.json',cfg);x=[];y=[];rounds=[];behavior=None;beg=time.monotonic()
 for iteration,n in enumerate([cfg['fit_cases'],cfg['dagger_cases'],cfg['dagger_cases']]):
  split=(['smoke_fit','smoke_dagger1','smoke_dagger2'] if cfg.get('smoke') else ['rule_fit','rule_dagger1','rule_dagger2'])[iteration]
  atomic(out/'state.json',{'phase':'collecting','iteration':iteration,'split':split,'cases':n,'wall_s':time.monotonic()-beg})
  chunks=collect_cases(cfg,teacher,split,behavior,n)
  features=np.concatenate([c[0] for c in chunks]);labels=np.concatenate([c[1] for c in chunks]);x.append(features);y.append(labels)
  atomic(out/f'round{iteration}_episodes.json',[c[2] for c in chunks]);data=np.concatenate(x);target=np.concatenate(y)
  np.savez_compressed(out/f'round{iteration}_teacher_data.npz',features=data,teacher_choices=target)
  atomic(out/'state.json',{'phase':'fitting_RF256','iteration':iteration,'samples':len(target),'wall_s':time.monotonic()-beg})
  forest=RandomForestClassifier(n_estimators=256,max_depth=16,n_jobs=min(cfg['eval_workers'],8),random_state=0,min_samples_leaf=1)
  forest.fit(data,target);forest.n_jobs=1;joblib.dump(forest,out/f'round{iteration}_rf256.joblib');behavior=out/f'round{iteration}_rf256.json';export_forest(forest,behavior,256)
  interpreter=ForestPolicy(behavior);probe=data[::max(1,len(data)//128)]
  np.testing.assert_array_equal(forest.predict(probe),[interpreter.predict(v) for v in probe])
  rounds.append({'round':iteration,'split':split,'cases':n,'cumulative_teacher_decisions':len(target),'labels':dict(collections.Counter(map(int,target))),'teacher_data_sha256':sha(out/f'round{iteration}_teacher_data.npz')})
 prefix=copy.deepcopy(forest);prefix.estimators_=prefix.estimators_[:16];prefix.n_estimators=16
 joblib.dump(forest,out/'rf256.joblib');joblib.dump(prefix,out/'rf16.joblib');export_forest(forest,out/'rf256.json',256);export_forest(forest,out/'rf16.json',16)
 data256=json.loads((out/'rf256.json').read_text());data16=json.loads((out/'rf16.json').read_text());assert data16['trees']==data256['trees'][:16]
 for name,model in [('rf256',forest),('rf16',prefix)]:
  routing=ForestPolicy(out/f'{name}.json');np.testing.assert_array_equal(model.predict(probe),[routing.predict(v) for v in probe])
 atomic(out/'state.json',{'phase':'checking_heldout_fidelity','rounds':rounds,'wall_s':time.monotonic()-beg})
 split='smoke_fidelity' if cfg.get('smoke') else 'fidelity';chunks=collect_cases(cfg,teacher,split,None,cfg['fidelity_cases'],True)
 features=np.concatenate([c[0] for c in chunks]);labels=np.concatenate([c[1] for c in chunks])
 fidelity={'split':split,'cases':cfg['fidelity_cases'],'decisions':len(labels),'rf256_choice_agreement':float(np.mean(forest.predict(features)==labels)),'rf16_choice_agreement':float(np.mean(prefix.predict(features)==labels)),'used_for_fitting_or_selection':False}
 np.savez_compressed(out/'heldout_fidelity_data.npz',features=features,teacher_choices=labels);atomic(out/'heldout_fidelity.json',fidelity)
 manifest={'domain':cfg['domain'],'method':'rule','training_band':'medium','experts':{key:sha(Path(path)/'manifest.json') for key,path in cfg['experts'].items()},'teacher_manifest_sha256':sha(Path(teacher)/'manifest.json'),'rounds':rounds,'trees':256,'deployed_trees':16,'max_depth':16,'prefix_indices':list(range(16)),'fidelity':fidelity,'physical_formula':False,'test_used_for_tree_selection':False,'smoke':cfg.get('smoke',False),'files':{name:sha(out/name) for name in ['rf256.joblib','rf16.joblib','rf256.json','rf16.json']}}
 atomic(out/'manifest.json',manifest);atomic(out/'completed.json',manifest);atomic(out/'state.json',{'phase':'complete','wall_s':time.monotonic()-beg,'fidelity':fidelity})
 return out

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--config',type=Path,required=True);parser.add_argument('--teacher',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();run(json.loads(args.config.read_text()),args.teacher,args.output)
