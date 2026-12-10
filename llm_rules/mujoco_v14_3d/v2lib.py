"""Shared runtime for v2: CPS-NN (SDRL-NN) teacher labels, rule/tree policies, cached rollouts.

Reuses the frozen experts, teacher, normalizers and GateEnv of the first LLM run
(read-only) at OLD. All new outputs go under this directory.
"""
from __future__ import annotations
import os
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from pathlib import Path
import concurrent.futures
import hashlib
import json
import math
import sys
import time
import numpy as np

OLD = Path(os.environ.get('LLM_RULE_OLD_ROOT', 'oldroot'))
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(OLD))
import study  # noqa: E402  (frozen teacher/expert loading, GateEnv access)
from transport import encode, digest, read, write  # noqa: E402

OLD_RUN = OLD / 'runs' / 'first_run_r0'
OLD_PROTOCOL = read(OLD / 'protocol.json')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def names(domain):
    return study.names(domain)


# ---------------------------------------------------------------- policies
# A policy is None (CPS-NN teacher drives) or one of:
#   {"kind":"tree","root":NODE}  NODE = {"leaf":0|1} |
#        {"feature":NAME,"op":"<="|"<"|">"|">=","threshold":T,"then":NODE,"else":NODE}
#   {"kind":"table","default":0|1,"rules":[{"conditions":[[NAME,OP,T],...],"expert":k}, ...]}
# Features may be raw names or derived names (see DERIVED).

def _derived(domain):
    n = names(domain)
    ix = {k: i for i, k in enumerate(n)}
    d = {
        'min_pursuer_distance': lambda X: np.minimum(X[:, ix['p1_distance_scaled']], X[:, ix['p2_distance_scaled']]),
        'max_pursuer_closing': lambda X: np.maximum(-X[:, ix['p1_radial_velocity_scaled']], -X[:, ix['p2_radial_velocity_scaled']]),
        'p1_time_to_go': lambda X: X[:, ix['p1_distance_scaled']] / np.maximum(-X[:, ix['p1_radial_velocity_scaled']], 1e-3),
        'p2_time_to_go': lambda X: X[:, ix['p2_distance_scaled']] / np.maximum(-X[:, ix['p2_radial_velocity_scaled']], 1e-3),
        'goal_time_to_go': lambda X: X[:, ix['goal_distance_scaled']] / np.maximum(-X[:, ix['goal_radial_velocity_scaled']], 1e-3),
        'delta_norm': lambda X: np.hypot(X[:, ix['delta_u0']], X[:, ix['delta_u1']]),
        'pure_norm': lambda X: np.hypot(X[:, ix['pure_u0']], X[:, ix['pure_u1']]),
        'pn_residual_norm': lambda X: np.hypot(X[:, ix['pn_residual_u0']], X[:, ix['pn_residual_u1']]),
        'goal_los_rate_norm': lambda X: np.sqrt(X[:, ix['goal_los_rate_x_scaled']]**2 + X[:, ix['goal_los_rate_y_scaled']]**2 + X[:, ix['goal_los_rate_z_scaled']]**2),
        'p1_los_rate_norm': lambda X: np.sqrt(X[:, ix['p1_los_rate_x_scaled']]**2 + X[:, ix['p1_los_rate_y_scaled']]**2 + X[:, ix['p1_los_rate_z_scaled']]**2),
        'p2_los_rate_norm': lambda X: np.sqrt(X[:, ix['p2_los_rate_x_scaled']]**2 + X[:, ix['p2_los_rate_y_scaled']]**2 + X[:, ix['p2_los_rate_z_scaled']]**2),
        'goal_minus_min_pursuer_distance': lambda X: X[:, ix['goal_distance_scaled']] - np.minimum(X[:, ix['p1_distance_scaled']], X[:, ix['p2_distance_scaled']]),
    }
    return d


DERIVED_DOC = {
    'min_pursuer_distance': 'min(p1_distance_scaled, p2_distance_scaled)',
    'max_pursuer_closing': 'max(-p1_radial_velocity_scaled, -p2_radial_velocity_scaled); >0 means a pursuer is closing',
    'p1_time_to_go': 'p1_distance_scaled / max(-p1_radial_velocity_scaled, 1e-3) (large if not closing)',
    'p2_time_to_go': 'same for p2',
    'goal_time_to_go': 'goal_distance_scaled / max(-goal_radial_velocity_scaled, 1e-3)',
    'delta_norm': 'hypot(delta_u0, delta_u1): size of disagreement between the two experts',
    'pure_norm': 'hypot(pure_u0, pure_u1)',
    'pn_residual_norm': 'hypot(pn_residual_u0, pn_residual_u1)',
    'goal_los_rate_norm': 'Euclidean norm of goal LOS rate (scaled)',
    'p1_los_rate_norm': 'Euclidean norm of p1 LOS rate (scaled)',
    'p2_los_rate_norm': 'Euclidean norm of p2 LOS rate (scaled)',
    'goal_minus_min_pursuer_distance': 'goal_distance_scaled - min_pursuer_distance',
}

_DER_CACHE = {}


def column(domain, X, name):
    n = names(domain)
    if name in n:
        return X[:, n.index(name)].astype(np.float64)
    key = domain
    if key not in _DER_CACHE:
        _DER_CACHE[key] = _derived(domain)
    if name not in _DER_CACHE[key]:
        raise ValueError('Unknown feature ' + name)
    return _DER_CACHE[key][name](X.astype(np.float64))


def all_feature_names(domain):
    return names(domain) + list(DERIVED_DOC)


_OPS = {'<': np.less, '<=': np.less_equal, '>': np.greater, '>=': np.greater_equal}


def predict(policy, X, domain):
    X = np.asarray(X, np.float32)
    if X.ndim == 1:
        X = X[None, :]
    if policy['kind'] == 'table':
        out = np.full(len(X), policy['default'], np.int64)
        pend = np.ones(len(X), bool)
        for row in policy['rules']:
            m = pend.copy()
            for f, op, t in row['conditions']:
                m &= _OPS[op](column(domain, X, f), float(t))
            out[m] = row['expert']; pend[m] = False
        return out
    if policy['kind'] == 'tree':
        out = np.empty(len(X), np.int64)
        stack = [(policy['root'], np.arange(len(X)))]
        cache = {}
        while stack:
            node, idx = stack.pop()
            if not len(idx):
                continue
            if 'leaf' in node:
                out[idx] = node['leaf']; continue
            f = node['feature']
            if f not in cache:
                cache[f] = column(domain, X, f)
            m = _OPS[node['op']](cache[f][idx], float(node['threshold']))
            stack.append((node['then'], idx[m])); stack.append((node['else'], idx[~m]))
        return out
    raise ValueError('unknown policy kind')


def tree_stats(node, depth=0):
    if 'leaf' in node:
        return {'leaves': 1, 'splits': 0, 'depth': depth}
    a = tree_stats(node['then'], depth + 1); b = tree_stats(node['else'], depth + 1)
    return {'leaves': a['leaves'] + b['leaves'], 'splits': a['splits'] + b['splits'] + 1,
            'depth': max(a['depth'], b['depth'])}


def complexity(policy):
    if policy is None:
        return None
    if policy['kind'] == 'tree':
        return tree_stats(policy['root'])
    c = sum(len(r['conditions']) for r in policy['rules'])
    return {'rules': len(policy['rules']), 'conditions': c}


def validate(policy, domain, max_splits=63, max_depth=8, max_rules=24, max_conditions=60):
    allowed = set(all_feature_names(domain))
    if not isinstance(policy, dict) or policy.get('kind') not in ('tree', 'table'):
        raise ValueError('policy.kind must be "tree" or "table"')
    if policy['kind'] == 'tree':
        if set(policy) != {'kind', 'root'}:
            raise ValueError('tree policy has exactly kind, root')

        def walk(n, d):
            if not isinstance(n, dict):
                raise ValueError('node must be an object')
            if 'leaf' in n:
                if set(n) != {'leaf'} or n['leaf'] not in (0, 1) or type(n['leaf']) is not int:
                    raise ValueError('leaf node is {"leaf":0|1}')
                return
            if set(n) != {'feature', 'op', 'threshold', 'then', 'else'}:
                raise ValueError('split node keys are feature, op, threshold, then, else')
            if n['feature'] not in allowed:
                raise ValueError('unknown feature ' + str(n['feature']))
            if n['op'] not in _OPS:
                raise ValueError('bad op')
            if type(n['threshold']) not in (int, float) or not math.isfinite(n['threshold']):
                raise ValueError('threshold must be finite number')
            if d >= max_depth:
                raise ValueError(f'max depth {max_depth} exceeded')
            walk(n['then'], d + 1); walk(n['else'], d + 1)
        walk(policy['root'], 0)
        if tree_stats(policy['root'])['splits'] > max_splits:
            raise ValueError(f'at most {max_splits} split nodes')
    else:
        if set(policy) != {'kind', 'default', 'rules'}:
            raise ValueError('table policy has exactly kind, default, rules')
        if policy['default'] not in (0, 1):
            raise ValueError('default 0|1')
        if not isinstance(policy['rules'], list) or len(policy['rules']) > max_rules:
            raise ValueError(f'at most {max_rules} rules')
        total = 0
        for r in policy['rules']:
            if set(r) - {'conditions', 'expert', 'why'} or r.get('expert') not in (0, 1):
                raise ValueError('rule row: conditions, expert (0|1), optional why')
            if not isinstance(r['conditions'], list) or not 1 <= len(r['conditions']) <= 4:
                raise ValueError('1..4 conditions per rule')
            for c in r['conditions']:
                if not isinstance(c, list) or len(c) != 3 or c[0] not in allowed or c[1] not in _OPS \
                        or type(c[2]) not in (int, float) or not math.isfinite(c[2]):
                    raise ValueError('condition [feature, op, finite threshold]; bad: ' + json.dumps(c))
            total += len(r['conditions'])
        if total > max_conditions:
            raise ValueError(f'at most {max_conditions} conditions')
        policy = {'kind': 'table', 'default': policy['default'],
                  'rules': [{'conditions': r['conditions'], 'expert': r['expert']} for r in policy['rules']]}
    return policy


# ---------------------------------------------------------------- rollouts

def init_worker():
    study.init_worker()


def episode(task):
    study.init_domain(task['domain'])
    E = study._ENGINE
    key = digest({k: v for k, v in task.items() if k != 'destination'})
    folder = Path(task['destination']); meta = folder / f"{task['case']:05d}.json"
    arrays = meta.with_suffix('.npz')
    if meta.exists() and arrays.exists():
        row = read(meta)
        if row.get('task_identity') == key and row.get('arrays_sha256') == sha(arrays):
            return row
    cfg = dict(study._CONFIG, band=task['band'])
    env = E.GateEnv(cfg, evaluation=True)
    obs, _ = env.reset(options=task['seeds'])
    xx, yy, ww, aa = [], [], [], []
    pol = task['policy']
    force = task.get('force')  # {'t': decision index, 'choice': 0|1} single-decision counterfactual
    try:
        while True:
            expected = np.concatenate((env._raw, env.ap, env.ar, env.ar - env.ap)).astype(np.float32)
            np.testing.assert_array_equal(obs, expected)
            label, weight = study.teacher_choice(obs)
            choice = label if pol is None else int(predict(pol, obs, task['domain'])[0])
            if force is not None and len(yy) == int(force['t']):
                choice = int(force['choice'])
            xx.append(obs.copy()); yy.append(label); ww.append(weight); aa.append(choice)
            obs, _, term, trunc, info = env.step(choice)
            if term or trunc:
                break
        assert study.fingerprint(study._TEACHER) == study._TEACHER_FP
        checks = env.frozen_checks(); assert checks['bank_frozen']
        row = dict(info['episode_record'])
        assert row['decisions'] == len(yy)
        folder.mkdir(parents=True, exist_ok=True)
        tmp = arrays.with_suffix('.npz.tmp')
        with tmp.open('wb') as f:
            np.savez_compressed(f, x=np.asarray(xx, np.float32), y=np.asarray(yy, np.int64),
                                w=np.asarray(ww, np.float32), a=np.asarray(aa, np.int64))
        tmp.replace(arrays)
        row.update(task_identity=key, arrays_sha256=sha(arrays), teacher_fingerprint=study._TEACHER_FP,
                   own_state_teacher_agreement=float(np.mean(np.asarray(yy) == np.asarray(aa))))
        write(meta, row)
        return row
    finally:
        env.close()


def seeds(base, i):
    return {'case_id': i, 'scenario_seed': base + i, 'reset_seed': base + 10000 + i,
            'noise_seed': base + 20000 + i, 'opponent_n': 3}


def make_tasks(out_root, domain, stage, base, n, policy, band='medium'):
    folder = Path(out_root) / domain / 'episodes' / stage
    return [{'domain': domain, 'band': band, 'case': i, 'policy': policy, 'seeds': seeds(base, i),
             'destination': str(folder)} for i in range(n)]


def run_batches(pool, specs, log=print):
    """specs: list of dict(name, tasks). Submits everything at once; returns {name: summary}."""
    futs = {}
    for s in specs:
        manifest = Path(s['tasks'][0]['destination']) / 'complete.json'
        ident = digest([{k: v for k, v in t.items() if k != 'destination'} for t in s['tasks']])
        s['manifest'] = manifest; s['identity'] = ident
        if manifest.exists() and read(manifest).get('identity') == ident:
            s['done'] = read(manifest); continue
        futs[s['name']] = [pool.submit(episode, t) for t in s['tasks']]
    total = sum(len(v) for v in futs.values()); done = 0; t0 = time.time()
    results = {}
    pending = {f: name for name, fl in futs.items() for f in fl}
    rows_by = {name: [] for name in futs}
    for f in concurrent.futures.as_completed(list(pending)):
        rows_by[pending[f]].append(f.result()); done += 1
        if done % 200 == 0:
            log(encode({'event': 'progress', 'done': done, 'total': total, 'sec': round(time.time() - t0)}))
    for s in specs:
        if 'done' in s:
            results[s['name']] = s['done']; continue
        rows = sorted(rows_by[s['name']], key=lambda r: r['case_id'])
        folder = Path(s['tasks'][0]['destination'])
        summ = {'identity': s['identity'], 'name': s['name'], 'n': len(rows),
                'success': int(sum(r['success'] for r in rows)),
                'decisions': int(sum(r['decisions'] for r in rows)),
                'mean_switches': float(np.mean([r['switches'] for r in rows])),
                'own_state_teacher_agreement': float(np.average([r['own_state_teacher_agreement'] for r in rows],
                                                                weights=[r['decisions'] for r in rows])),
                'folder': str(folder),
                'cases': [{'case': r['case_id'], 'success': int(r['success']), 'initial_sha256': r['initial_sha256'],
                           'arrays_sha256': r['arrays_sha256'], 'decisions': r['decisions'], 'switches': r['switches']}
                          for r in rows]}
        write(s['manifest'], summ)
        results[s['name']] = summ
    return results


def load_arrays(summaries):
    xs, ys, ws, as_ = [], [], [], []
    for s in summaries:
        for c in s['cases']:
            p = Path(s['folder']) / f"{c['case']:05d}.npz"
            with np.load(p) as d:
                xs.append(d['x']); ys.append(d['y']); ws.append(d['w']); as_.append(d['a'])
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ws), np.concatenate(as_)


def old_teacher_test_arrays(domain, band):
    folder = OLD_RUN / domain / 'episodes' / f'test_{band}_teacher'
    xs, ys = [], []
    for i in range(100):
        with np.load(folder / f'{i:05d}.npz') as d:
            xs.append(d['x']); ys.append(d['y'])
    return np.concatenate(xs), np.concatenate(ys)


def old_case_rows(domain, stage):
    folder = OLD_RUN / domain / 'episodes' / stage
    return [read(folder / f'{i:05d}.json') for i in range(100)]


def streams(domain):
    return OLD_PROTOCOL['streams'][domain]
