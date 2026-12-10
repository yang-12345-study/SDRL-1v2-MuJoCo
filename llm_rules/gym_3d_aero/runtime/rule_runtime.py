"""Standalone runtime for LLM-extracted policies (tree / table / vote, optional formula & program features).

Feature vector = gate_obs(obs, pure, residual) = [obs, ap, ar, ar-ap] (34-d 3D, 44-d Aero), identical to the
layout the rules were developed on. No fitting, no network.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import featexpr as FX

HERE = Path(__file__).resolve().parent
NAMES = json.loads((HERE / 'rule_features.json').read_text(encoding='utf-8'))
_OPS = {'<': np.less, '<=': np.less_equal, '>': np.greater, '>=': np.greater_equal}


def builtin(d, X, name):
    n = NAMES[d]; ix = {k: i for i, k in enumerate(n)}
    if name in ix:
        return X[:, ix[name]].astype(np.float64)
    X = X.astype(np.float64); g = lambda k: X[:, ix[k]]
    f = {
        'min_pursuer_distance': lambda: np.minimum(g('p1_distance_scaled'), g('p2_distance_scaled')),
        'max_pursuer_closing': lambda: np.maximum(-g('p1_radial_velocity_scaled'), -g('p2_radial_velocity_scaled')),
        'p1_time_to_go': lambda: g('p1_distance_scaled') / np.maximum(-g('p1_radial_velocity_scaled'), 1e-3),
        'p2_time_to_go': lambda: g('p2_distance_scaled') / np.maximum(-g('p2_radial_velocity_scaled'), 1e-3),
        'goal_time_to_go': lambda: g('goal_distance_scaled') / np.maximum(-g('goal_radial_velocity_scaled'), 1e-3),
        'delta_norm': lambda: np.hypot(g('delta_u0'), g('delta_u1')),
        'pure_norm': lambda: np.hypot(g('pure_u0'), g('pure_u1')),
        'pn_residual_norm': lambda: np.hypot(g('pn_residual_u0'), g('pn_residual_u1')),
        'goal_los_rate_norm': lambda: np.sqrt(g('goal_los_rate_x_scaled')**2 + g('goal_los_rate_y_scaled')**2 + g('goal_los_rate_z_scaled')**2),
        'p1_los_rate_norm': lambda: np.sqrt(g('p1_los_rate_x_scaled')**2 + g('p1_los_rate_y_scaled')**2 + g('p1_los_rate_z_scaled')**2),
        'p2_los_rate_norm': lambda: np.sqrt(g('p2_los_rate_x_scaled')**2 + g('p2_los_rate_y_scaled')**2 + g('p2_los_rate_z_scaled')**2),
        'goal_minus_min_pursuer_distance': lambda: g('goal_distance_scaled') - np.minimum(g('p1_distance_scaled'), g('p2_distance_scaled')),
    }
    return f[name]()


def column(d, X, name, defs):
    if defs and name in defs:
        fm = defs[name]
        v = (FX.evaluate_program(fm, lambda n: builtin(d, X, n)) if isinstance(fm, list)
             else FX.evaluate(fm, lambda n: builtin(d, X, n)))
        return np.broadcast_to(v, (len(X),)).astype(np.float64)
    return builtin(d, X, name)


def predict(policy, X, d):
    X = np.asarray(X, np.float32)
    if X.ndim == 1:
        X = X[None, :]
    assert X.shape[1] == len(NAMES[d]), ('feature width', X.shape, len(NAMES[d]))
    if policy['kind'] == 'vote':
        v = sum(predict(m, X, d) for m in policy['members'])
        return (2 * v > len(policy['members'])).astype(np.int64)
    defs = policy.get('features') or {}
    if policy['kind'] == 'table':
        out = np.full(len(X), policy['default'], np.int64); pend = np.ones(len(X), bool)
        for r in policy['rules']:
            m = pend.copy()
            for f, op, t in r['conditions']:
                m &= _OPS[op](column(d, X, f, defs), float(t))
            out[m] = r['expert']; pend[m] = False
        return out
    node = policy['root']; cache = {}
    while 'leaf' not in node:
        f = node['feature']
        if f not in cache:
            cache[f] = column(d, X, f, defs)
        node = node['then'] if _OPS[node['op']](cache[f], float(node['threshold']))[0] else node['else']
    return np.asarray([node['leaf']], np.int64)
