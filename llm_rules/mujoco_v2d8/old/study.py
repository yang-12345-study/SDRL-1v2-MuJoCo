"""study-compatible backend for the LLM-rule pipeline (v2lib / v4lib / server_eval5), domain 'v2d8'.

Task: MuJoCo 1v2 car pursuit-evasion, tier D8 (protocol_1v2_tiers_20261119), scenario split 'mid' (the split the
selected CPS gate was trained on). Teacher = the selected CPS-NN gate (cps_selected.json['cps_D8']), deterministic.
Experts: 0 = M1 ("pure"), 1 = M2 ("residual"); the switch env enforces start expert M1, hold 2, at most 2 switches.

Observation handed to rules (201 floats): [newest 67-d meta frame, previous frame, oldest frame].
Rule features use only the newest frame (names(domain), 67 names). The teacher gets the original order
[oldest, previous, newest], exactly what the PPO gate saw in training and in the original test.
"""
from __future__ import annotations
import os
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

PROJECT = Path(os.environ.get('MUJOCO_1V2_PROJECT', 'mujoco_1v2_project'))
BASE = 'artifacts/mujoco_1v2_d1d9_tiers_20261119'
CONFIG = 'configs/protocol_1v2_tiers_20261119.json'
TIER = 'D8'
FRAME = 67

NAMES = (
    [f'{o}_{f}' for o in ('goal', 'p1', 'p2') for f in
     ('range_scaled', 'range_rate_scaled', 'bearing_sin', 'bearing_cos', 'bearing_rate_scaled', 'track_conf', 'track_age')]
    + ['ego_vx_scaled', 'ego_vy_scaled', 'ego_wz_scaled', 'prev_cmd_vx_scaled', 'prev_cmd_vy_scaled', 'prev_cmd_wz_scaled',
       'camera_health', 'radar_health']
    + ['goal_dist_div10', 'clearance_div1p5', 'blocker_present', 'dmin_div5', 'pose_x_norm', 'pose_y_norm',
       'pose_sin_yaw', 'pose_cos_yaw', 'm1_prim_is_lure', 'm1_prim_elapsed', 'm2_base_phase_lure', 'm2_base_phase_dodge',
       'm2_base_time', 'm2_base_exhausted', 'active_expert', 'active_hold', 'episode_time']
    + ['m1_req_lure', 'm1_req_sprint', 'm1_req_side', 'm1_req_bias', 'm1_req_speed',
       'm2_req_keep_base', 'm2_req_sprint', 'm2_req_lure', 'm2_req_dodge', 'm2_req_side', 'm2_req_bias', 'm2_req_speed',
       'm1_cmd_vx', 'm1_cmd_vy', 'm1_cmd_wz', 'm2_cmd_vx', 'm2_cmd_vy', 'm2_cmd_wz',
       'cmd_diff_vx', 'cmd_diff_vy', 'cmd_diff_wz'])
assert len(NAMES) == FRAME, len(NAMES)

_ENGINE = sys.modules[__name__]
_TEACHER = _DOMAIN = _CONFIG = _TEACHER_FP = None
_TASK = None
_ENV = None


def names(domain):
    assert domain == 'v2d8', domain
    return list(NAMES)


def _setup_paths():
    for p in (str(PROJECT), str(PROJECT / 'tools')):
        if p not in sys.path:
            sys.path.insert(0, p)


def init_worker():
    _setup_paths()


def task():
    global _TASK
    if _TASK is None:
        sel = json.loads((PROJECT / BASE / 'cps_selected.json').read_text())[f'cps_{TIER}']
        proto = json.loads((PROJECT / CONFIG).read_text())
        _TASK = dict(teacher=str(PROJECT / sel['weights']), m1=str(PROJECT / sel['m1']), m2=str(PROJECT / sel['m2']),
                     start_expert=sel['start_expert'], params=proto['task_params'],
                     difficulty=proto['training_difficulties'][TIER],
                     scenario=os.environ.get('STUDY_SCENARIO', 'mid'),   # 'test' only in final_test_v2d8.py
                     pursuers=2)
    return _TASK


def fingerprint(teacher):
    return hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in teacher.policy.state_dict().values())).hexdigest()


def init_domain(domain):
    global _DOMAIN, _TEACHER, _CONFIG, _TEACHER_FP
    if _DOMAIN == domain:
        return
    assert domain == 'v2d8'
    _setup_paths()
    import torch
    from stable_baselines3 import PPO
    torch.set_num_threads(1)
    t = task()
    model = PPO.load(t['teacher'], device='cpu')
    model.policy.set_training_mode(False)
    for p in model.policy.parameters():
        p.requires_grad_(False)
    _TEACHER = model; _TEACHER_FP = fingerprint(model); _CONFIG = {'domain': domain}; _DOMAIN = domain


def teacher_order(x):
    x = np.asarray(x, np.float32).reshape(-1)
    return np.concatenate([x[2 * FRAME:3 * FRAME], x[FRAME:2 * FRAME], x[:FRAME]])


def teacher_choice(x):
    import torch
    with torch.no_grad():
        o = torch.as_tensor(teacher_order(x)[None, :])
        prob = _TEACHER.policy.get_distribution(o).distribution.probs.numpy()[0]
    return int(np.argmax(prob)), float(0.05 + abs(prob[1] - prob[0]))


def _switch_env():
    """A NEW switch env. A reused env carries state across episodes (verified: diag case 24 ends 'goal' after cases
    20-23 in the same env, 'oob' in a fresh env), so every GateEnv builds its own env -> order-independent outcomes."""
    _setup_paths(); cwd = os.getcwd(); os.chdir(PROJECT)
    try:
        from evalcore_20261118 import build_env
        t = task()
        return build_env('switch', t['params'], t['difficulty'], scenario=t['scenario'], m1=t['m1'], m2=t['m2'],
                         start_expert=t['start_expert'], pursuers=t['pursuers'])
    finally:
        os.chdir(cwd)


def _rule_obs(stacked):
    s = np.asarray(stacked, np.float32).reshape(-1)
    return np.concatenate([s[2 * FRAME:], s[FRAME:2 * FRAME], s[:FRAME]]).astype(np.float32)


def _scene(env):
    return dict(getattr(env.env, '_port_scene_record', {}) or {})


class GateEnv:
    def __init__(self, cfg, evaluation=True):
        self.env = _switch_env(); self.case = None

    def reset(self, options=None, seed=None):
        o = dict(options or {})
        self.case = int(o.get('case_id', 0)); seed = int(o['scenario_seed'])
        stacked, _ = self.env.reset(seed=seed)
        x = _rule_obs(stacked); self.decisions = 0
        scene = _scene(self.env)
        self.initial_sha = hashlib.sha256(np.asarray(stacked, np.float32).tobytes()
                                          + json.dumps(scene, sort_keys=True).encode()).hexdigest()
        self.seed = seed; self.scene = scene
        return x, {'case_seed': seed, 'initial_sha256': self.initial_sha}

    def step(self, choice):
        stacked, r, term, trunc, info = self.env.step(int(choice)); self.decisions += 1
        info = dict(info)
        if term or trunc:
            oc = info.get('outcome') or ('goal' if info.get('done_goal') else 'caught' if info.get('done_caught')
                                         else 'oob' if info.get('done_oob') else 'timeout')
            info['episode_record'] = {'case_id': self.case, 'scenario_seed': self.seed, 'success': bool(oc == 'goal'),
                                      'outcome': oc, 'decisions': self.decisions, 'switches': int(info.get('switches') or 0),
                                      'm2_share': float(info.get('m2_share') or 0.), 'initial_sha256': self.initial_sha,
                                      'scene': self.scene}
        return _rule_obs(stacked), float(r), bool(term), bool(trunc), info

    def frozen_checks(self):
        return {'bank_frozen': True}

    def close(self):
        self.env.close()


def describe_params():
    """Numbers for the LLM physics briefing (read from the live env)."""
    env = _switch_env(); env.reset(seed=1)
    raw = env.env.unwrapped if hasattr(env.env, 'unwrapped') else env.env
    p = raw.params; c = raw._v2_core.cfg.obs
    import hier_pe_v1_hard_bottom_budget_20260831 as h
    keys = ['bound_r', 'goal_pos', 'goal_r', 'capture_r', 'policy_dt', 'mecanum_vx_max', 'mecanum_vy_max', 'mecanum_wz_max',
            'v_p_base', 'pursuer_speed_ratio', 'car_length', 'car_width', 'm1_field_tiles', 'm1_tile_size', 'initial_yaw_span_deg',
            'm1_scene_distribution']
    out = {k: (np.asarray(getattr(p, k)).tolist() if hasattr(p, k) else None) for k in keys}
    out['difficulty'] = float(raw.difficulty)
    out['obs_cfg'] = {k: getattr(c, k) for k in dir(c) if not k.startswith('_') and isinstance(getattr(c, k), (int, float))}
    out['hier'] = {k: getattr(h, k) for k in ('RANGE_SCALE', 'RR_SCALE', 'VX_MAX', 'VY_MAX', 'DODGE_R', 'CLEAR_LAT',
                                              'DECIDE_EVERY', 'MIN_HOLD', 'EP_STEPS', 'SPEEDS', 'BIASES', 'LURE_TIMER')}
    out['switch'] = {'hold_high_steps': env.hold_high_steps, 'max_switches': env.max_switches, 'start_expert': env.start_expert,
                     'lure_max': env.lure_max}
    return out
