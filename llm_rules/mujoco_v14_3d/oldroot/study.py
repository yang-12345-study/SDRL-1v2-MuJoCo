"""V14 replacement for the LLM-rule `study` module (same API used by v2lib / v4lib / server_eval5).

Teacher = V14 SDRL-NN gate of the final table (runs/gym_3d_msel_nn_h5_s0/checkpoints/task_7007816) over the two frozen
Medium-selected Easy experts (assets/3d_msel). Environment = gate_runtime_v14.GateEnv (MuJoCo V14).
"""
from __future__ import annotations
import os
for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from pathlib import Path
import hashlib
import sys
import numpy as np
from transport import read

ROOT = Path(__file__).resolve().parent
TEACHER = Path(os.environ.get('V14_TEACHER_CHECKPOINT',
                              'runs/gym_3d_msel_nn_h5_s0/checkpoints/task_7007816'))
_ENGINE = _TEACHER = _DOMAIN = _CONFIG = None
_TEACHER_FP = None
_NAMES = {}


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def names(domain):
    if domain not in _NAMES:
        _NAMES[domain] = [r['name'] for r in read(ROOT / 'inputs' / f'{domain}.features.json')['columns']]
    return list(_NAMES[domain])


def init_worker():
    global _ENGINE
    sys.path.insert(0, str(ROOT / 'inputs/runtime'))
    import gate_runtime_v14
    _ENGINE = gate_runtime_v14


def fingerprint(teacher):
    m, n = teacher
    return {'policy': hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in m.policy.state_dict().values())).hexdigest(),
            'rms': hashlib.sha256(n.obs_rms.mean.tobytes() + n.obs_rms.var.tobytes() + np.asarray(n.obs_rms.count).tobytes()).hexdigest(),
            'norm_training': n.training,
            'requires_grad': any(p.requires_grad for p in m.policy.parameters())}


def init_domain(domain):
    global _DOMAIN, _TEACHER, _CONFIG, _TEACHER_FP
    if _DOMAIN == domain:
        return
    assert domain == '3d', 'V14 port is 3D only'
    if _ENGINE is None:
        init_worker()
    import torch
    torch.set_num_threads(1)
    import runtime as RT  # V14 runtime (path set by gate_runtime_v14)
    model, norm = RT.load_policy(TEACHER)
    for p in model.policy.parameters():
        p.requires_grad_(False)
    _CONFIG = {'domain': '3d', 'period': 5, 'teacher': str(TEACHER), 'environment': 'training_v14_env (MuJoCo V14)'}
    _TEACHER = (model, norm); _DOMAIN = domain; _TEACHER_FP = fingerprint(_TEACHER)


def teacher_choice(x):
    """Label + confidence (0.05 + |p1 - p0|) of the V14 SDRL-NN on the state whose rule features are x."""
    import torch
    L = _ENGINE.LAST
    assert np.array_equal(np.asarray(x, np.float32), L['gym']), 'teacher_choice must be called on the current env state'
    model, norm = _TEACHER
    with torch.no_grad():
        v = norm.normalize_obs(np.asarray(L['v14'], np.float32)[None, :].copy())
        prob = model.policy.get_distribution(torch.as_tensor(v)).distribution.probs.numpy()[0]
    return int(np.argmax(prob)), float(0.05 + abs(prob[1] - prob[0]))
