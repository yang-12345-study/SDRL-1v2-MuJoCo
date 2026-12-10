"""v4 runtime = v2lib + LLM-defined feature formulas carried inside each policy.

policy = {"kind":"tree","root":NODE, "features":{"name":"formula", ...}}   (features optional)
policy = {"kind":"table", ..., "features":{...}}
Formulas may reference raw and built-in derived features only.
"""
from __future__ import annotations
import concurrent.futures
import time
from pathlib import Path
import numpy as np
import v2lib as B
import featexpr as FX
from v2lib import (read, write, encode, digest, sha, names, seeds, make_tasks, load_arrays, old_case_rows,  # noqa: F401
                   old_teacher_test_arrays, streams, study, OLD_RUN, HERE, DERIVED_DOC, init_worker)

_OPS = B._OPS


def base_names(domain):
    return names(domain) + list(DERIVED_DOC)


def column(domain, X, name, defs=None):
    if defs and name in defs:
        f = defs[name]
        v = (FX.evaluate_program(f, lambda n: B.column(domain, X, n)) if isinstance(f, list)
             else FX.evaluate(f, lambda n: B.column(domain, X, n)))
        return np.broadcast_to(v, (len(X),)).astype(np.float64)
    return B.column(domain, X, name)


def check_defs(defs, domain):
    if defs is None:
        return {}
    if not isinstance(defs, dict) or len(defs) > 16:
        raise ValueError('features must be an object of at most 16 name->formula entries')
    base = set(base_names(domain))
    for k, v in defs.items():
        if not isinstance(k, str) or not k.isidentifier() or k in base or k in FX.FUNCS:
            raise ValueError('bad custom feature name ' + str(k))
        if isinstance(v, list):
            FX.check_program(v, base)
        else:
            FX.check(v, base)
    return dict(defs)


def predict(policy, X, domain):
    X = np.asarray(X, np.float32)
    if X.ndim == 1:
        X = X[None, :]
    defs = policy.get('features') or {}
    if policy['kind'] == 'vote':
        votes = sum(predict(m, X, domain) for m in policy['members'])
        return (2 * votes > len(policy['members'])).astype(np.int64)
    if policy['kind'] == 'table':
        out = np.full(len(X), policy['default'], np.int64); pend = np.ones(len(X), bool)
        for row in policy['rules']:
            m = pend.copy()
            for f, op, t in row['conditions']:
                m &= _OPS[op](column(domain, X, f, defs), float(t))
            out[m] = row['expert']; pend[m] = False
        return out
    out = np.empty(len(X), np.int64); stack = [(policy['root'], np.arange(len(X)))]; cache = {}
    while stack:
        node, idx = stack.pop()
        if not len(idx):
            continue
        if 'leaf' in node:
            out[idx] = node['leaf']; continue
        f = node['feature']
        if f not in cache:
            cache[f] = column(domain, X, f, defs)
        m = _OPS[node['op']](cache[f][idx], float(node['threshold']))
        stack.append((node['then'], idx[m])); stack.append((node['else'], idx[~m]))
    return out


def validate(policy, domain, max_splits=63, max_depth=10, max_rules=24, max_conditions=60):
    if not isinstance(policy, dict):
        raise ValueError('policy must be an object')
    if policy.get('kind') == 'vote':
        ms = policy.get('members')
        if not isinstance(ms, list) or not 3 <= len(ms) <= 63 or len(ms) % 2 == 0:
            raise ValueError('vote needs an odd number (3..63) of members')
        return {'kind': 'vote', 'members': [validate(m, domain, max_splits, max_depth, max_rules, max_conditions) for m in ms]}
    defs = check_defs(policy.get('features'), domain)
    core = {k: v for k, v in policy.items() if k != 'features'}
    allowed = set(base_names(domain)) | set(defs)
    if core.get('kind') == 'tree':
        if set(core) != {'kind', 'root'}:
            raise ValueError('tree policy keys: kind, root, optional features')
        cnt = [0]

        def walk(n, d):
            if 'leaf' in n:
                if set(n) != {'leaf'} or n['leaf'] not in (0, 1):
                    raise ValueError('bad leaf')
                return
            if set(n) != {'feature', 'op', 'threshold', 'then', 'else'} or n['feature'] not in allowed or n['op'] not in _OPS:
                raise ValueError('bad split node')
            if not np.isfinite(float(n['threshold'])):
                raise ValueError('bad threshold')
            if d >= max_depth:
                raise ValueError('too deep')
            cnt[0] += 1; walk(n['then'], d + 1); walk(n['else'], d + 1)
        walk(core['root'], 0)
        if cnt[0] > max_splits:
            raise ValueError('too many splits')
    elif core.get('kind') == 'table':
        if set(core) != {'kind', 'default', 'rules'} or core['default'] not in (0, 1) or len(core['rules']) > max_rules:
            raise ValueError('bad table')
        tot = 0
        for r in core['rules']:
            for c in r['conditions']:
                if c[0] not in allowed or c[1] not in _OPS:
                    raise ValueError('bad condition')
            tot += len(r['conditions'])
        if tot > max_conditions:
            raise ValueError('too many conditions')
        core = {'kind': 'table', 'default': core['default'],
                'rules': [{'conditions': r['conditions'], 'expert': r['expert']} for r in core['rules']]}
    else:
        raise ValueError('kind must be tree or table')
    if defs:
        core['features'] = defs
    return core


def complexity(policy):
    if policy['kind'] == 'vote':
        cs = [complexity(m) for m in policy['members']]
        return {'members': len(cs), 'total_splits_or_conditions': int(sum(c.get('splits', c.get('conditions', 0)) for c in cs))}
    if policy['kind'] == 'tree':
        return B.tree_stats(policy['root'])
    return {'rules': len(policy['rules']), 'conditions': sum(len(r['conditions']) for r in policy['rules'])}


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
    pol = task['policy']; force = task.get('force')
    try:
        while True:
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
        row = dict(info['episode_record']); assert row['decisions'] == len(yy)
        folder.mkdir(parents=True, exist_ok=True)
        tmp = arrays.with_suffix('.npz.tmp')
        with tmp.open('wb') as f:
            np.savez_compressed(f, x=np.asarray(xx, np.float32), y=np.asarray(yy, np.int64),
                                w=np.asarray(ww, np.float32), a=np.asarray(aa, np.int64))
        tmp.replace(arrays)
        row.update(task_identity=key, arrays_sha256=sha(arrays),
                   own_state_teacher_agreement=float(np.mean(np.asarray(yy) == np.asarray(aa))))
        write(meta, row)
        return row
    finally:
        env.close()


def run_batches(pool, specs, log=print):
    futs = {}
    for s in specs:
        manifest = Path(s['tasks'][0]['destination']) / f"complete_{len(s['tasks'])}.json"
        ident = digest([{k: v for k, v in t.items() if k != 'destination'} for t in s['tasks']])
        s['manifest'] = manifest; s['identity'] = ident
        if manifest.exists() and read(manifest).get('identity') == ident:
            s['done'] = read(manifest); continue
        futs[s['name']] = [pool.submit(episode, t) for t in s['tasks']]
    pending = {f: name for name, fl in futs.items() for f in fl}
    rows_by = {name: [] for name in futs}
    t0 = time.time(); done = 0; total = len(pending)
    for f in concurrent.futures.as_completed(list(pending)):
        rows_by[pending[f]].append(f.result()); done += 1
        if done % 500 == 0:
            log(encode({'event': 'progress', 'done': done, 'total': total, 'sec': round(time.time() - t0)}))
    results = {}
    for s in specs:
        if 'done' in s:
            results[s['name']] = s['done']; continue
        order = {t['case']: i for i, t in enumerate(s['tasks'])}
        rows = rows_by[s['name']]
        # file-case order (task['case']) is authoritative; rows carry env case_id
        by_file = {}
        for t in s['tasks']:
            by_file[t['case']] = read(Path(t['destination']) / f"{t['case']:05d}.json")
        rows = [by_file[t['case']] for t in s['tasks']]
        folder = Path(s['tasks'][0]['destination'])
        summ = {'identity': s['identity'], 'name': s['name'], 'n': len(rows),
                'success': int(sum(r['success'] for r in rows)), 'decisions': int(sum(r['decisions'] for r in rows)),
                'mean_switches': float(np.mean([r['switches'] for r in rows])),
                'own_state_teacher_agreement': float(np.average([r['own_state_teacher_agreement'] for r in rows],
                                                                weights=[r['decisions'] for r in rows])),
                'folder': str(folder),
                'cases': [{'case': t['case'], 'success': int(r['success']), 'initial_sha256': r['initial_sha256'],
                           'arrays_sha256': r['arrays_sha256'], 'decisions': r['decisions'], 'switches': r['switches']}
                          for t, r in zip(s['tasks'], rows)]}
        write(s['manifest'], summ); results[s['name']] = summ
        del order
    return results
