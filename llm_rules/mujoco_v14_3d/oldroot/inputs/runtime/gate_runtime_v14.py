"""V14 MuJoCo 3D gate environment exposed through the LLM-rule (v2/v4lib) GateEnv interface.

Physics, experts, PN-residual composition and the gate step are those of training_v14_pipeline/runtime.py (GateEnv):
the selected expert acts for 5 control steps (0.25 s), candidate commands are recomputed every step.
The rule sees a Gym-format 34-dim gate observation (same 28 raw names as the Gym 3D gate + pure_u, pn_residual_u, delta_u)
computed from the MuJoCo state; the V14 SDRL-NN teacher sees its own native 37-dim features (LAST['v14']).
Gym-format frame: gym(p) = [x, z_world - 2500, y_world] (y up), the inverse of balanced_env.scene's world() for 3D.
"""
import hashlib, json, math, sys
from pathlib import Path
import numpy as np

V14 = Path(os.environ.get('V14_PIPELINE_ROOT', 'training_v14_pipeline'))
if str(V14) not in sys.path:
    sys.path.insert(0, str(V14))
import runtime as RT  # noqa: E402  (V14: BalancedEnv, ExpertBank, ScenarioEnv)

ASSETS = V14 / 'assets' / '3d_msel' / 'experts'
EXPERTS = {m: str(ASSETS / m) for m in ('pure', 'residual')}
LAST = {}
_CACHE = {}


def gym_pos(w):
    return np.array([w[0], w[2] - 2500., w[1]], np.float64)


def gym_vel(v):
    return np.array([v[0], v[2], v[1]], np.float64)


def obs28(env):
    P, V = env.positions, env.velocities
    e, ve = gym_pos(P[0]), gym_vel(V[0])
    out = []
    for pos, vel in ((gym_pos(env.goal), np.zeros(3)), (gym_pos(P[1]), gym_vel(V[1])), (gym_pos(P[2]), gym_vel(V[2]))):
        rel_p, rel_v = pos - e, vel - ve
        d = float(np.linalg.norm(rel_p)); dist = max(d, 1e-4)
        los = rel_p / dist; cr = float(rel_p @ rel_v) / dist
        rate = (rel_v - cr * los) / max(d, 20.)
        out += [d / 10000., cr / 400., *los, *(rate / 0.1)]
    theta = math.atan2(ve[1], math.hypot(ve[0], ve[2])); psi = math.atan2(-ve[2], ve[0])
    out += [theta / math.pi, psi / math.pi, env.acc[0][0] / 100., env.acc[0][1] / 100.]
    return np.asarray(out, np.float32)


def state_hash(env):
    s = np.concatenate([env.positions.ravel(), env.velocities.ravel(), env.goal]).astype('<f8')
    return hashlib.sha256(s.tobytes()).hexdigest()


class GateEnv:
    """GateEnv(cfg, evaluation=True); reset(options=seeds) with seeds['scenario_seed'] = V14 case seed."""

    def __init__(self, config, evaluation=True):
        self.config = config; self.domain = config['domain']; assert self.domain == '3d'
        self.band = config.get('band', 'medium'); self.period = 5
        key = self.band
        if key not in _CACHE:
            base = RT.BalancedEnv('3d', 'pure', self.band, stage=2, reward_profile='neutral')
            _CACHE[key] = (base, RT.ExpertBank(EXPERTS))
        self.base, self.bank = _CACHE[key]

    def _features(self):
        self.candidates = self.bank.controls(self.obs, self.base); c = self.candidates
        v14 = np.concatenate([self.obs, *c, *[x - c[0] for x in c[1:]]]).astype(np.float32)
        ap, ar = c[0].astype(np.float32), c[1].astype(np.float32)
        g = np.concatenate([obs28(self.base), ap, ar, ar - ap]).astype(np.float32)
        LAST['gym'] = g; LAST['v14'] = v14
        return g

    def reset(self, *, seed=None, options=None):
        o = options or {}
        self.case_id = int(o.get('case_id', 0)); self.scenario_seed = int(o['scenario_seed'])
        self.obs, info = self.base.reset(seed=self.scenario_seed, options={'case_id': self.case_id})
        self.initial_sha256 = state_hash(self.base)
        self.decisions = self.switches = self.physical = 0; self.last = None; self.ret = 0.
        return self._features(), info

    def step(self, choice):
        choice = int(np.asarray(choice).reshape(-1)[0]); assert choice in (0, 1)
        self.switches += int(self.last is not None and choice != self.last); self.last = choice
        term = trunc = False; info = {}
        for tick in range(self.period):
            if tick:
                self.candidates = self.bank.controls(self.obs, self.base)
            self.obs, r, term, trunc, info = self.base.step(self.candidates[choice]); self.ret += r; self.physical += 1
            if term or trunc:
                break
        self.decisions += 1
        feats = self._features()
        if term or trunc:
            info = dict(info, episode_record=dict(domain='3d', band=self.band, case_id=self.case_id, scenario_seed=self.scenario_seed,
                                                  initial_sha256=self.initial_sha256, success=int(bool(info.get('done_goal'))),
                                                  outcome=info.get('outcome'), decisions=self.decisions, switches=self.switches,
                                                  physical_steps=self.physical, raw_return=self.ret, complete=True))
        return feats, 0., bool(term or trunc), False, info

    def frozen_checks(self):
        ok = all(RT.sha(Path(p) / 'manifest.json') == h for p, h in ((e['path'], self.bank.hashes[e['name']]) for e in self.bank.pool))
        return {'bank_frozen': bool(ok)}

    def close(self):
        pass


class ShapeEnv:  # interface parity only
    pass
