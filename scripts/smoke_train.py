"""Small actual PPO updates and save/load checks for all four role/domain pairs."""
from pathlib import Path
import argparse,hashlib,json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'training_v14_env'))
from balanced_env import BalancedEnv

def main():
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize
    import torch
    torch.set_num_threads(1)
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);rows=[]
    for domain in ['3d','aero']:
        for method in ['pure','residual']:
            raw=DummyVecEnv([lambda:BalancedEnv(domain,method,'easy')])
            env=VecNormalize(raw,norm_obs=True,norm_reward=True)
            try:
                model=PPO('MlpPolicy',env,device='cpu',seed=0,n_steps=32,batch_size=32,n_epochs=2,
                          policy_kwargs={'net_arch':dict(pi=[32,32],vf=[32,32])})
                before={k:v.clone() for k,v in model.policy.state_dict().items()}
                model.learn(64)
                assert any(not torch.equal(v,before[k]) for k,v in model.policy.state_dict().items())
                dest=a.output/f'{domain}_{method}';dest.mkdir()
                model.save(dest/'model.zip');env.save(dest/'vecnormalize.pkl')
                restored=PPO.load(dest/'model.zip',device='cpu')
                assert all(torch.equal(v,restored.policy.state_dict()[k]) for k,v in model.policy.state_dict().items())
                obs=np.zeros((1,31),np.float32)
                np.testing.assert_array_equal(model.predict(obs,deterministic=True)[0],restored.predict(obs,deterministic=True)[0])
                assert raw.envs[0].reward_profile=='pure'
                manifest=dict(domain=domain,method=method,reward_profile='pure',reward_revision='v14_shared_pure_reward_v1',smoke=True,
                              files={n:hashlib.sha256((dest/n).read_bytes()).hexdigest() for n in ['model.zip','vecnormalize.pkl']})
                (dest/'manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
                rows.append(dict(domain=domain,method=method,physical_steps=64,ppo_updates=model._n_updates,
                                 actual_parameter_update=True,save_load='PASS',reward_profile='pure'))
            finally:env.close()
    sys.path.insert(0,str(ROOT/'training_v14_pipeline'))
    from runtime import GateEnv,verify_code
    verify_code();gates=[]
    for domain in ['3d','aero']:
        paths={method:str((a.output/f'{domain}_{method}').resolve()) for method in ['pure','residual']}
        hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for path in paths.values() for p in Path(path).iterdir() if p.is_file()}
        gate=GateEnv(domain,paths,band='medium',split='smoke_train')
        norm=VecNormalize(DummyVecEnv([lambda:gate]),norm_obs=True,norm_reward=True)
        try:
            assert gate.observation_space.shape==(37,) and gate.base.reward_profile=='neutral'
            expert_tensors=[{k:v.clone() for k,v in model.policy.state_dict().items()} for model,_ in gate.bank.policies]
            norm_stats=[(n.obs_rms.mean.copy(),n.obs_rms.var.copy(),n.obs_rms.count) for _,n in gate.bank.policies]
            model=PPO('MlpPolicy',norm,device='cpu',seed=0,n_steps=16,batch_size=16,n_epochs=2,
                      policy_kwargs={'net_arch':dict(pi=[32,32],vf=[32,32])})
            model.learn(32)
            for (expert,n),tensors,stats in zip(gate.bank.policies,expert_tensors,norm_stats):
                assert all(torch.equal(v,tensors[k]) for k,v in expert.policy.state_dict().items())
                np.testing.assert_array_equal(n.obs_rms.mean,stats[0]);np.testing.assert_array_equal(n.obs_rms.var,stats[1])
                assert n.obs_rms.count==stats[2] and not n.training
            assert all(hashlib.sha256(Path(path).read_bytes()).hexdigest()==h for path,h in hashes.items())
            gates.append(dict(domain=domain,decisions=32,ppo_updates=model._n_updates,gate_reward='neutral',frozen_experts='PASS'))
        finally:norm.close()
    result=dict(status='PASS_LOWLEVEL_AND_SDRL_TRAINING_SMOKES',scope='Integration weights only; not formal trained experts or paper results',runs=rows,gates=gates)
    (a.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result))

if __name__=='__main__':main()
