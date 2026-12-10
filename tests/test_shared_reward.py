"""Real MuJoCo reward/trajectory checks; optional comparison with archived V14."""
from pathlib import Path
import importlib.util, json, os, sys, unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'training_v14_env'))
from balanced_env import BalancedEnv, REWARD_PROFILES, contract

class SharedRewardTests(unittest.TestCase):
    def test_default_and_explicit_residual_profile_use_pure(self):
        self.assertEqual(REWARD_PROFILES['pure'],REWARD_PROFILES['residual'])
        for domain in ['3d','aero']:
            for method in ['pure','residual']:
                for profile in [None,'pure','residual']:
                    with self.subTest(domain=domain,method=method,profile=profile):
                        env=BalancedEnv(domain,method,reward_profile=profile)
                        self.assertEqual(env.reward_profile,'pure')
                        env.close()
        self.assertEqual(contract()['default_lowlevel_reward'],'pure')

    def pair(self,domain,band,seed,terminal=None):
        pure=BalancedEnv(domain,'pure',band)
        residual=BalancedEnv(domain,'residual',band)
        try:
            np.testing.assert_array_equal(pure.reset(seed=seed)[0],residual.reset(seed=seed)[0])
            if terminal:
                for e in [pure,residual]:
                    if terminal=='goal':e.goal=e.positions[0].copy()
                    elif terminal=='caught':e.positions[1]=e.positions[0].copy()
                    elif terminal=='crash':e.positions[0,2]=-10.
                    elif terminal=='oob':e.positions[0]=[13000.,0.,2500.]
                    elif terminal=='timeout':e.steps=e.max_steps-1
                    elif terminal=='stall':
                        e.velocities[0]=[1.,0.,0.]
                        e.tangent=lambda *args:0.
            rng=np.random.default_rng(seed)
            for _ in range(1 if terminal else 256):
                action=rng.uniform(-1,1,2).astype(np.float32)
                full=residual.complete_action(action).copy()
                # Feed exactly the same complete float64 physical command to both
                # cores; avoid comparing rounding from different action interfaces.
                pure.complete_action=lambda _,full=full:full.copy()
                a=pure.step(action);b=residual.step(action)
                np.testing.assert_array_equal(a[0],b[0])
                np.testing.assert_array_equal(pure.data.qpos,residual.data.qpos)
                np.testing.assert_array_equal(pure.data.qvel,residual.data.qvel)
                self.assertEqual(a[1:4],b[1:4])
                self.assertEqual(a[4]['outcome'],b[4]['outcome'])
                self.assertEqual(b[4]['reward_profile'],'pure')
                if terminal:self.assertEqual(b[4]['outcome'],terminal)
                if a[2] or a[3]:break
        finally:pure.close();residual.close()

    def test_equal_rewards_on_identical_applied_control(self):
        for domain in ['3d','aero']:
            for band in ['easy','medium','hard']:
                for seed in [12345,54321]:
                    with self.subTest(domain=domain,band=band,seed=seed):self.pair(domain,band,seed)

    def test_equal_terminal_rewards(self):
        for domain in ['3d','aero']:
            for outcome in ['goal','caught','crash','stall','oob','timeout']:
                with self.subTest(domain=domain,outcome=outcome):self.pair(domain,'medium',9851,outcome)

    @unittest.skipUnless(os.environ.get('CPS_ORIGINAL_V14_ROOT'),'Archived source comparison requires CPS_ORIGINAL_V14_ROOT')
    def test_original_dynamics_pure_reward_and_residual_composition_preserved(self):
        path=Path(os.environ['CPS_ORIGINAL_V14_ROOT'])/'training_v14_env/balanced_env.py'
        spec=importlib.util.spec_from_file_location('archived_v14',path)
        original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
        for domain in ['3d','aero']:
            for band in ['easy','medium','hard']:
                for method in ['pure','residual']:
                    with self.subTest(domain=domain,band=band,method=method):
                        old=original.BalancedEnv(domain,method,band);new=BalancedEnv(domain,method,band)
                        try:
                            np.testing.assert_array_equal(old.reset(seed=12345)[0],new.reset(seed=12345)[0])
                            rng=np.random.default_rng(29)
                            for _ in range(128):
                                u=rng.uniform(-1,1,2).astype(np.float32)
                                np.testing.assert_array_equal(old.complete_action(u),new.complete_action(u))
                                a=old.step(u);b=new.step(u)
                                np.testing.assert_array_equal(a[0],b[0])
                                np.testing.assert_array_equal(old.data.qpos,new.data.qpos)
                                np.testing.assert_array_equal(old.data.qvel,new.data.qvel)
                                self.assertEqual(a[2:4],b[2:4])
                                if method=='pure':self.assertEqual(a[1],b[1])
                                if a[2] or a[3]:break
                        finally:old.close();new.close()

if __name__=='__main__':unittest.main(verbosity=2)
