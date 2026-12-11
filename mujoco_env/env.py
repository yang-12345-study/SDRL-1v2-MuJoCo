"""Original task, observation, actuator and reward code on MuJoCo."""
import sys
from pathlib import Path
VENDOR = Path(__file__).resolve().parents[1] / 'vendor'
for directory in ('source', 'common', 'entrypoints', 'wrappers', 'vendor'):
    sys.path.insert(0, str(VENDOR / directory))
from isaac_car_1v2_mecanum_heading_env_v4 import IsaacCar1v2MecanumEnv, IsaacMecanumParams
from night_diagnostics import _params

class BackendParametersMixin:
    def _build_world(self):
        super()._build_world()
        self.world.apply_parameters(self.params)

class MjPursuitEvasionEnv(BackendParametersMixin,IsaacCar1v2MecanumEnv):
    def __init__(self, num_pursuers=1, difficulty=.5, config=None,
                 max_episode_steps=1200, mode='model1', render=False, **kwargs):
        params = _params()
        params.goal_r = .30
        params.m1_num_pursuers = num_pursuers
        params.m1_scene_distribution = 'formation_v6_test'
        for key, value in (config or {}).items():
            if not hasattr(params, key): raise ValueError(f'Unknown task parameter: {key}')
            setattr(params, key, value)
        super().__init__(mode=mode, difficulty=difficulty, params=params,
                         max_episode_steps=max_episode_steps, render=render)
    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        info = dict(info)
        state = self._get_states()
        info['evaluation_truth'] = {'ego_xy': state[0].tolist(), 'pursuer_xy': state[2].tolist()}
        info['backend'] = 'mujoco'
        return obs, reward, terminated, truncated, info
