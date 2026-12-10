"""Step 2: Claude writes the expert-selection rule itself, imitating CPS-NN (SDRL-NN).

Division of labour
  * Claude (API, local machine): analyses CPS-NN-labelled states through read-only
    statistics tools, writes complete rules (tree or ordered table) with its own thresholds,
    reads closed-loop feedback, revises.  No program fits or searches thresholds.
  * Server: rollouts only (dev closed loop, DAgger states labelled by frozen CPS-NN).

Run:  python llm_loop.py --run-id llm_v2_r0 [--rounds 6]
"""
from __future__ import annotations
import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
KEYFILE = Path(os.environ.get('LLM_RULE_API_KEY_FILE', 'api_key.json'))
SSH = ['ssh', '-i', os.environ.get('LLM_RULE_SSH_KEY', ''), '-p', os.environ.get('LLM_RULE_SSH_PORT', '22'), '-o', 'BatchMode=yes',
       os.environ.get('LLM_RULE_SSH_HOST', '')]
SCP = ['scp', '-q', '-i', os.environ.get('LLM_RULE_SSH_KEY', ''), '-P', os.environ.get('LLM_RULE_SSH_PORT', '22')]
REMOTE = os.environ.get('LLM_RULE_REMOTE_ROOT', 'llm_rules')
RPY = os.environ.get('LLM_RULE_REMOTE_PYTHON', 'python')
MODEL = 'claude-opus-5-5'

sys.path.insert(0, str(HERE))
os.environ.setdefault('LLM_RULE_OLD_ROOT', str(HERE / '_unused'))


def enc(o):
    return json.dumps(o, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def jwrite(p, v):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(v, ensure_ascii=False, indent=2, default=str) + '\n', encoding='utf-8')


def jread(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


# ------------------------------------------------------------------ local policy semantics (mirror of v2lib)
FEATURES = jread(HERE / 'features.json')  # {domain: [names]}
DERIVED_DOC = jread(HERE / 'derived.json')
LIMITS = jread(HERE / 'limits.json')
_OPS = {'<': np.less, '<=': np.less_equal, '>': np.greater, '>=': np.greater_equal}


def column(d, X, name):
    n = FEATURES[d]; ix = {k: i for i, k in enumerate(n)}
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
    if name not in f:
        raise ValueError('unknown feature ' + str(name))
    return f[name]()


def allowed(d):
    return FEATURES[d] + list(DERIVED_DOC)


def validate(pol, d):
    lim = LIMITS
    ok = set(allowed(d))
    if not isinstance(pol, dict) or pol.get('kind') not in ('tree', 'table'):
        raise ValueError('policy.kind must be "tree" or "table"')
    if pol['kind'] == 'tree':
        if set(pol) != {'kind', 'root'}:
            raise ValueError('tree policy has exactly keys kind, root')
        cnt = [0]

        def walk(n, depth):
            if not isinstance(n, dict):
                raise ValueError('node must be object')
            if 'leaf' in n:
                if set(n) != {'leaf'} or type(n['leaf']) is not int or n['leaf'] not in (0, 1):
                    raise ValueError('leaf node is exactly {"leaf":0} or {"leaf":1}')
                return
            if set(n) != {'feature', 'op', 'threshold', 'then', 'else'}:
                raise ValueError('split node keys: feature, op, threshold, then, else; got ' + str(sorted(n)))
            if n['feature'] not in ok:
                raise ValueError('unknown feature ' + str(n['feature']))
            if n['op'] not in _OPS:
                raise ValueError('op must be one of < <= > >=')
            if type(n['threshold']) not in (int, float) or not math.isfinite(n['threshold']):
                raise ValueError('threshold must be a finite number')
            if depth >= lim['max_depth']:
                raise ValueError(f"tree deeper than max_depth={lim['max_depth']}")
            cnt[0] += 1
            walk(n['then'], depth + 1); walk(n['else'], depth + 1)
        walk(pol['root'], 0)
        if cnt[0] > lim['max_splits']:
            raise ValueError(f"{cnt[0]} split nodes > max_splits={lim['max_splits']}")
        return pol
    if set(pol) != {'kind', 'default', 'rules'}:
        raise ValueError('table policy has exactly keys kind, default, rules')
    if pol['default'] not in (0, 1):
        raise ValueError('default must be 0 or 1')
    if not isinstance(pol['rules'], list) or len(pol['rules']) > lim['max_rules']:
        raise ValueError(f"at most {lim['max_rules']} rules")
    tot = 0; rows = []
    for r in pol['rules']:
        if not isinstance(r, dict) or 'conditions' not in r or r.get('expert') not in (0, 1) or set(r) - {'conditions', 'expert', 'why'}:
            raise ValueError('rule row: {"conditions":[...], "expert":0|1, optional "why"}')
        if not isinstance(r['conditions'], list) or not 1 <= len(r['conditions']) <= 4:
            raise ValueError('1..4 conditions per rule row')
        for c in r['conditions']:
            if not isinstance(c, list) or len(c) != 3 or c[0] not in ok or c[1] not in _OPS \
                    or type(c[2]) not in (int, float) or not math.isfinite(c[2]):
                raise ValueError('condition must be [feature, op, finite number]; bad: ' + enc(c))
        tot += len(r['conditions']); rows.append({'conditions': r['conditions'], 'expert': r['expert']})
    if tot > lim['max_conditions']:
        raise ValueError(f"{tot} conditions > max_conditions={lim['max_conditions']}")
    return {'kind': 'table', 'default': pol['default'], 'rules': rows}


def route(pol, X, d):
    """Return (prediction, region_id, region_descriptions)."""
    n = len(X); out = np.empty(n, np.int64); reg = np.empty(n, np.int64); desc = []
    if pol['kind'] == 'table':
        out[:] = pol['default']; reg[:] = len(pol['rules']); pend = np.ones(n, bool)
        for i, r in enumerate(pol['rules']):
            m = pend.copy()
            for f, op, t in r['conditions']:
                m &= _OPS[op](column(d, X, f), float(t))
            out[m] = r['expert']; reg[m] = i; pend[m] = False
            desc.append({'region': i, 'rule_row': i, 'conditions': r['conditions'], 'expert': r['expert']})
        desc.append({'region': len(pol['rules']), 'rule_row': 'default', 'conditions': [], 'expert': pol['default']})
        return out, reg, desc
    stack = [(pol['root'], np.arange(n), [])]; cache = {}
    while stack:
        node, idx, path = stack.pop()
        if 'leaf' in node:
            rid = len(desc); desc.append({'region': rid, 'path': path, 'expert': node['leaf']})
            out[idx] = node['leaf']; reg[idx] = rid; continue
        f = node['feature']
        if f not in cache:
            cache[f] = column(d, X, f)
        m = _OPS[node['op']](cache[f][idx], float(node['threshold']))
        inv = {'<': '>=', '<=': '>', '>': '<=', '>=': '<'}[node['op']]
        stack.append((node['else'], idx[~m], path + [[f, inv, node['threshold']]]))
        stack.append((node['then'], idx[m], path + [[f, node['op'], node['threshold']]]))
    return out, reg, desc


def complexity(pol):
    if pol['kind'] == 'table':
        return {'rules': len(pol['rules']), 'conditions': sum(len(r['conditions']) for r in pol['rules'])}
    s = [0, 0]

    def w(n):
        if 'leaf' in n:
            s[1] += 1; return
        s[0] += 1; w(n['then']); w(n['else'])
    w(pol['root']); return {'splits': s[0], 'leaves': s[1]}


# ------------------------------------------------------------------ data
class Data:
    def __init__(self, run, d):
        self.run = run; self.d = d; self.parts = {}
        for p in sorted((run / d / 'data').glob('*.npz')):
            self.add(p.stem, p)
        self.dev = dict(np.load(HERE / 'packs' / f'{d}_dev_teacher.npz'))

    def add(self, name, path):
        with np.load(path) as z:
            self.parts[name] = {k: z[k] for k in ('x', 'y', 'w')}
        self.X = np.concatenate([v['x'] for v in self.parts.values()])
        self.y = np.concatenate([v['y'] for v in self.parts.values()])
        self.w = np.concatenate([v['w'] for v in self.parts.values()])
        self.src = np.concatenate([np.full(len(v['y']), k) for k, v in self.parts.items()])


def mask_of(D, conds):
    m = np.ones(len(D.y), bool)
    for c in conds or []:
        if not isinstance(c, list) or len(c) != 3 or c[1] not in _OPS:
            raise ValueError('condition must be [feature, op, number]')
        m &= _OPS[c[1]](column(D.d, D.X, c[0]), float(c[2]))
    return m


def r4(v):
    return None if v is None else float(round(float(v), 4))


# ------------------------------------------------------------------ tools (read-only analysis + submit)
TOOLS = [
    {'name': 'describe_features',
     'description': 'Overview of every usable feature (raw + derived): meaning, quantiles over the current labelled pool, '
                    'and the CPS-NN PN-Residual fraction in each quintile. Call once at the start.',
     'input_schema': {'type': 'object', 'properties': {}, 'additionalProperties': False}},
    {'name': 'subset_stats',
     'description': 'Statistics of the CPS-NN-labelled pool restricted to a conjunction of conditions. Returns the subset size, '
                    'CPS-NN PN-Residual fraction, mean teacher confidence, and for each requested feature a 10-bin quantile '
                    'table (bin edges, count, residual fraction) inside the subset. Use this to locate decision boundaries; '
                    'you choose the thresholds yourself.',
     'input_schema': {'type': 'object', 'properties': {
         'conditions': {'type': 'array', 'items': {'type': 'array'}, 'description': 'list of [feature, op, number]; empty = whole pool'},
         'features': {'type': 'array', 'items': {'type': 'string'}, 'description': 'up to 8 features to bin inside the subset'},
         'bins': {'type': 'integer', 'description': 'number of quantile bins, 4..20 (default 10)'}},
         'required': ['conditions', 'features'], 'additionalProperties': False}},
    {'name': 'evaluate_offline',
     'description': 'Apply a complete candidate policy to the labelled pool and to the CPS-NN-driven development states. Returns '
                    'agreement with CPS-NN, confusion counts, complexity, and per-region (leaf / rule row) statistics sorted '
                    'by error count. No closed-loop simulation; that happens only after submit_candidates.',
     'input_schema': {'type': 'object', 'properties': {'policy': {'type': 'object'}}, 'required': ['policy'],
                      'additionalProperties': False}},
    {'name': 'submit_candidates',
     'description': 'End this round: submit 1..3 complete candidate policies for closed-loop evaluation on the 100 fixed '
                    'development cases plus new DAgger rollouts labelled by CPS-NN. Each candidate needs id, policy, rationale.',
     'input_schema': {'type': 'object', 'properties': {'candidates': {'type': 'array', 'items': {'type': 'object', 'properties': {
         'id': {'type': 'string'}, 'policy': {'type': 'object'}, 'rationale': {'type': 'string'}},
         'required': ['id', 'policy', 'rationale']}}}, 'required': ['candidates'], 'additionalProperties': False}},
]


def tool_describe(D):
    rows = []
    for f in allowed(D.d):
        v = column(D.d, D.X, f)
        q = np.quantile(v, [0, .05, .25, .5, .75, .95, 1])
        edges = np.unique(np.quantile(v, np.linspace(0, 1, 6)))
        quint = []
        for i in range(len(edges) - 1):
            m = (v >= edges[i]) & ((v <= edges[i + 1]) if i == len(edges) - 2 else (v < edges[i + 1]))
            if m.any():
                quint.append([r4(edges[i]), r4(edges[i + 1]), int(m.sum()), r4(D.y[m].mean())])
        rows.append({'feature': f, 'meaning': DERIVED_DOC.get(f, 'raw input (see field notes)'),
                     'q0_5_25_50_75_95_100': [r4(x) for x in q], 'quintiles[lo,hi,n,residual_frac]': quint})
    return {'pool_states': int(len(D.y)), 'pool_residual_fraction': r4(D.y.mean()), 'features': rows}


def tool_subset(D, a):
    m = mask_of(D, a.get('conditions'))
    n = int(m.sum()); res = {'n': n, 'share_of_pool': r4(n / len(D.y))}
    if n == 0:
        return res
    res.update(residual_fraction=r4(D.y[m].mean()), mean_teacher_confidence=r4(D.w[m].mean() - 0.05))
    k = int(min(20, max(4, a.get('bins', 10))))
    tabs = {}
    for f in (a.get('features') or [])[:8]:
        v = column(D.d, D.X[m], f); y = D.y[m]
        edges = np.unique(np.quantile(v, np.linspace(0, 1, k + 1)))
        t = []
        for i in range(len(edges) - 1):
            mm = (v >= edges[i]) & ((v <= edges[i + 1]) if i == len(edges) - 2 else (v < edges[i + 1]))
            if mm.any():
                t.append([r4(edges[i]), r4(edges[i + 1]), int(mm.sum()), r4(y[mm].mean())])
        tabs[f] = t
    res['bins[lo,hi,n,residual_frac]'] = tabs
    return res


def tool_eval_offline(D, a):
    pol = validate(a['policy'], D.d)
    p, reg, desc = route(pol, D.X, D.d)
    pd, _, _ = route(pol, D.dev['x'], D.d)
    regions = []
    for r in desc:
        m = reg == r['region']; n = int(m.sum())
        if n == 0:
            regions.append({**r, 'n': 0}); continue
        err = int((p[m] != D.y[m]).sum())
        regions.append({**r, 'n': n, 'residual_fraction': r4(D.y[m].mean()), 'errors': err})
    regions.sort(key=lambda r: -r.get('errors', 0))
    return {'complexity': complexity(pol), 'pool_agreement': r4((p == D.y).mean()),
            'pool_weighted_agreement': r4(np.average(p == D.y, weights=D.w)),
            'dev_teacher_state_agreement': r4((pd == D.dev['y']).mean()),
            'confusion_pool': {'teacher_pure_rule_residual': int(((D.y == 0) & (p == 1)).sum()),
                               'teacher_residual_rule_pure': int(((D.y == 1) & (p == 0)).sum())},
            'regions_by_errors': regions[:25], 'regions_total': len(regions)}


# ------------------------------------------------------------------ server plumbing
def remote(cmd, timeout=7200):
    r = subprocess.run(SSH + [cmd], capture_output=True, text=True, timeout=timeout)
    if r.returncode:
        raise RuntimeError('remote failed: ' + r.stderr[-3000:])
    return r.stdout


def put(local, rpath):
    subprocess.run(SCP + [str(local), os.environ.get('LLM_RULE_SSH_HOST', '') + ':' + rpath], check=True)


def get(rpath, local):
    Path(local).parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(SCP + [os.environ.get('LLM_RULE_SSH_HOST', '') + ':' + rpath, str(local)], check=True)


def closed_loop(run_id, run, rnd, cands, dagger_cases):
    jobs = {'run_id': run_id, 'workers': 48, 'limits': {'max_splits': LIMITS['max_splits'], 'max_depth': LIMITS['max_depth'],
            'max_rules': LIMITS['max_rules'], 'max_conditions': LIMITS['max_conditions']},
            'jobs': [{'domain': c['domain'], 'tag': c['tag'], 'policy': c['policy'], 'round': rnd, 'slot': c['slot'],
                      'dagger_cases': dagger_cases} for c in cands]}
    lj = run / 'jobs' / f'round{rnd}.json'; jwrite(lj, jobs)
    rdir = f'{REMOTE}/llm_runs/{run_id}'
    remote(f'mkdir -p {rdir}/jobs')
    put(lj, f'{rdir}/jobs/round{rnd}.json')
    remote(f'cd {REMOTE} && {RPY} server_eval.py eval --jobs {rdir}/jobs/round{rnd}.json --out {rdir}/jobs/round{rnd}_result.json > {rdir}/jobs/round{rnd}.log 2>&1')
    get(f'{rdir}/jobs/round{rnd}_result.json', run / 'jobs' / f'round{rnd}_result.json')
    res = jread(run / 'jobs' / f'round{rnd}_result.json')
    for tag, item in res.items():
        if 'dagger_pack' in item:
            get(item['dagger_pack'], run / item['domain'] / 'data' / f'dagger_{tag}.npz')
    return res


# ------------------------------------------------------------------ the conversation per round
SYSTEM = """You are extracting an interpretable expert-selection rule for a simulated 1-vs-2 pursuit-evasion game.

Setting
- An evader must reach a goal while two pursuers try to capture it. Two frozen low-level experts exist:
  0 = Pure PPO policy, 1 = PN-Residual policy (proportional navigation plus a learned residual).
- A frozen neural selector, CPS-NN, chooses between them every 5 physics steps (0.25 s). Your job is to write a compact,
  human-readable rule that IMITATES CPS-NN's choices, so that the rule can replace CPS-NN while keeping its closed-loop
  success rate. The labels you see are CPS-NN's choices (with its confidence); they are not ground-truth optimal actions.
- The rule is executed in closed loop at every decision; switching experts any number of times is allowed.

What you do
- Investigate the labelled data with the read-only tools, decide the structure, features AND numeric thresholds yourself.
  No program will fit, tune or search thresholds for you. evaluate_offline only reports how your rule matches CPS-NN.
- Then call submit_candidates with 1-3 complete candidates. Prefer candidates that differ in a meaningful way
  (e.g. one refinement of the incumbent, one structural alternative).

Policy formats (pick per candidate)
- Tree: {"kind":"tree","root":NODE}, NODE = {"leaf":0|1} or
  {"feature":F,"op":"<="|"<"|">"|">=","threshold":T,"then":NODE,"else":NODE}  ("then" taken when the comparison is true).
- Ordered table: {"kind":"table","default":0|1,"rules":[{"conditions":[[F,OP,T],...],"expert":0|1,"why":"..."}]}
  first matching row wins; 1-4 AND-conditions per row.
Limits: tree <= {max_splits} split nodes and depth <= {max_depth}; table <= {max_rules} rows and <= {max_conditions} conditions.
Smaller rules that keep agreement and success are better.

Objective (how the program ranks candidates after closed-loop evaluation)
1. Development closed-loop successes on 100 fixed cases (CPS-NN itself scores {teacher_dev}/100 on them).
2. Among candidates within 2 successes of the best, higher agreement with CPS-NN on the CPS-NN-driven development states wins.
3. Then fewer split nodes / conditions.
The aim is to come as close as possible to CPS-NN in BOTH success and agreement. Report only what tools returned; do not
invent numbers."""


def field_notes(d):
    base = ('Raw features (float32, scaled): goal[0:8], pursuer1[8:16], pursuer2[16:24]; each block = distance (scaled by '
            'environment size), radial velocity (/400; negative = closing), LOS unit vector xyz, LOS angular-rate xyz (/0.1). '
            'theta_over_pi, psi_over_pi = evader attitude angles / pi; accel_channel0/1 = normalized current acceleration. '
            'pure_u0/u1 = complete command of expert 0; pn_residual_u0/u1 = complete command of expert 1; '
            'delta_u = pn_residual_u - pure_u. ')
    if d == '3d':
        return base + '3D domain: y is vertical.'
    return base + ('Aero domain: z is vertical; extra state: speed, air density, available acceleration per channel, '
                   'pursuer speeds and accelerations, lateral position and altitude error (all scaled).')


def run_round(client, run, D, rnd, state, log, max_turns=40):
    d = D.d
    sysmsg = SYSTEM.replace('{teacher_dev}', str(state['teacher_dev']))
    for k, v in LIMITS.items():
        sysmsg = sysmsg.replace('{' + k + '}', str(v))
    hist = [{'tag': h['tag'], 'round': h['round'], 'complexity': h['complexity'], 'rationale': h.get('rationale', ''),
             'policy': h['policy'], 'dev_success': h['dev_success'], 'dev_teacher_state_agreement': h['dev_agreement'],
             'dev_own_state_agreement': h['dev_own_state_agreement'], 'dev_mean_switches': h['dev_mean_switches'],
             'paired_rule_only_success': h['paired_rule_only_success'],
             'paired_teacher_only_success': h['paired_teacher_only_success'],
             'failed_cases_teacher_succeeded': h['failed_cases_teacher_succeeded']} for h in state['history']]
    user = {'domain': d, 'round': rnd, 'rounds_total': state['rounds'], 'field_notes': field_notes(d),
            'derived_features': DERIVED_DOC,
            'labelled_pool': {'states': int(len(D.y)), 'sources': {k: int(len(v['y'])) for k, v in D.parts.items()},
                              'note': 'CPS-NN-driven training rollouts plus DAgger rollouts driven by earlier candidates, '
                                      'all labelled by frozen CPS-NN.'},
            'reference_scores_on_dev': {'CPS-NN': f"{state['teacher_dev']}/100", 'always_pure': state['const'][0],
                                        'always_pn_residual': state['const'][1]},
            'incumbent': state.get('incumbent_tag'), 'history_of_evaluated_candidates': hist,
            'instruction': ('Analyse, write and check your rules with the tools, then call submit_candidates once. '
                            if rnd < state['rounds'] - 1 else
                            'This is the LAST round. Submit your best final candidates. ')}
    messages = [{'role': 'user', 'content': 'Task state (JSON):\n' + enc(user)}]
    transcript = run / d / f'round{rnd}_transcript.jsonl'
    turns = 0; usage = {'input': 0, 'output': 0, 'cache_read': 0}
    while True:
        turns += 1
        if turns > max_turns:
            messages.append({'role': 'user', 'content': 'Tool budget for this round is exhausted. Call submit_candidates now.'})
        with client.beta.messages.stream(model=MODEL, max_tokens=64000, system=sysmsg, tools=TOOLS, messages=messages,
                                         output_config={'effort': 'high'}, cache_control={'type': 'ephemeral'},
                                         betas=['server-side-fallback-2026-07-01'], fallbacks='default') as s:
            resp = s.get_final_message()
        u = resp.usage
        usage['input'] += u.input_tokens or 0; usage['output'] += u.output_tokens or 0
        usage['cache_read'] += getattr(u, 'cache_read_input_tokens', 0) or 0
        with transcript.open('a', encoding='utf-8') as f:
            f.write(enc({'turn': turns, 'model': resp.model, 'stop_reason': resp.stop_reason,
                         'content': [b.model_dump() for b in resp.content],
                         'usage': u.model_dump()}) + '\n')
        if resp.stop_reason == 'refusal':
            raise RuntimeError('model refused')
        messages.append({'role': 'assistant', 'content': resp.content})
        calls = [b for b in resp.content if b.type == 'tool_use']
        if not calls:
            messages.append({'role': 'user', 'content': 'Please continue using the tools and finish with submit_candidates.'})
            continue
        results = []; submitted = None
        for c in calls:
            try:
                if c.name == 'describe_features':
                    out = tool_describe(D)
                elif c.name == 'subset_stats':
                    out = tool_subset(D, c.input)
                elif c.name == 'evaluate_offline':
                    out = tool_eval_offline(D, c.input)
                elif c.name == 'submit_candidates':
                    cs = c.input['candidates']
                    if not 1 <= len(cs) <= 3:
                        raise ValueError('submit 1..3 candidates')
                    clean = []
                    for i, x in enumerate(cs):
                        clean.append({'id': str(x['id']), 'policy': validate(x['policy'], d), 'rationale': str(x['rationale'])})
                    submitted = clean; out = {'accepted': len(clean), 'note': 'closed-loop evaluation started'}
                else:
                    raise ValueError('unknown tool')
                results.append({'type': 'tool_result', 'tool_use_id': c.id, 'content': enc(out)})
            except Exception as e:  # noqa: BLE001
                results.append({'type': 'tool_result', 'tool_use_id': c.id, 'content': 'ERROR: ' + str(e), 'is_error': True})
        with transcript.open('a', encoding='utf-8') as f:
            f.write(enc({'turn': turns, 'tool_results': results}) + '\n')
        if submitted:
            log(enc({'event': 'submitted', 'domain': d, 'round': rnd, 'turns': turns, 'usage': usage,
                     'candidates': [x['id'] for x in submitted]}))
            return submitted, usage
        messages.append({'role': 'user', 'content': results})


def rank_key(h, best):
    near = h['dev_success'] >= best - 2
    return (0 if near else 1, -h['dev_agreement'] if near else -h['dev_success'], sum(h['complexity'].values()), h['tag'])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--run-id', required=True); ap.add_argument('--rounds', type=int, default=6)
    ap.add_argument('--domains', default='3d,aero'); ap.add_argument('--dagger-cases', type=int, default=64)
    a = ap.parse_args()
    import anthropic
    client = anthropic.Anthropic(api_key=KEYFILE.read_text().strip(), max_retries=4, timeout=1800)
    run = HERE / 'llm_runs' / a.run_id; run.mkdir(parents=True, exist_ok=True)
    logf = run / 'loop.log'

    def log(s):
        print(s, flush=True)
        with logf.open('a', encoding='utf-8') as f:
            f.write(s + '\n')
    domains = a.domains.split(',')
    states = {}
    for d in domains:
        sp = run / d / 'state.json'
        if sp.exists():
            states[d] = jread(sp); continue
        (run / d / 'data').mkdir(parents=True, exist_ok=True)
        import shutil
        shutil.copy(HERE / 'packs' / f'{d}_teacher_train.npz', run / d / 'data' / 'teacher_train.npz')
        ref = jread(HERE / 'packs' / f'{d}_dev_reference.json')
        states[d] = {'rounds': a.rounds, 'next_round': 0, 'history': [], 'teacher_dev': ref['teacher_dev_success'],
                     'const': ref['constant_dev_success'], 'incumbent_tag': None}
        jwrite(sp, states[d])
    for rnd in range(a.rounds):
        todo = [d for d in domains if states[d]['next_round'] == rnd]
        if not todo:
            continue
        cands = []
        for d in todo:
            D = Data(run, d)
            sub_path = run / d / f'round{rnd}_submitted.json'
            if sub_path.exists():
                sub = jread(sub_path)
            else:
                sub, usage = run_round(client, run, D, rnd, states[d], log)
                jwrite(sub_path, sub); jwrite(run / d / f'round{rnd}_usage.json', usage)
            for i, c in enumerate(sub):
                cands.append({'domain': d, 'tag': f'{d}_r{rnd}_c{i}', 'slot': i, 'policy': c['policy'], 'id': c['id'],
                              'rationale': c['rationale']})
        res = closed_loop(a.run_id, run, rnd, cands, a.dagger_cases)
        for c in cands:
            d = c['domain']; r = res[c['tag']]; D = Data(run, d)
            pd, _, _ = route(c['policy'], D.dev['x'], d)
            h = {'tag': c['tag'], 'round': rnd, 'llm_id': c['id'], 'rationale': c['rationale'], 'policy': c['policy'],
                 'complexity': complexity(c['policy']), 'dev_success': r['dev_success'],
                 'dev_agreement': float((pd == D.dev['y']).mean()), 'dev_own_state_agreement': r['dev_own_state_agreement'],
                 'dev_mean_switches': r['dev_mean_switches'], 'paired_rule_only_success': r['paired_rule_only_success'],
                 'paired_teacher_only_success': r['paired_teacher_only_success'],
                 'failed_cases_teacher_succeeded': [{k: p[k] for k in ('case', 'decisions', 'switches', 'own_state_disagreement')}
                                                    for p in r['dev_cases'] if p['teacher_success'] and not p['rule_success']][:15],
                 'dagger_states_added': int(r.get('dagger_n', 0))}
            states[d]['history'].append(h)
            log(enc({'event': 'evaluated', 'tag': c['tag'], 'dev_success': h['dev_success'],
                     'dev_agreement': round(h['dev_agreement'], 4), 'complexity': h['complexity']}))
        for d in todo:
            hs = states[d]['history']; best = max(h['dev_success'] for h in hs)
            inc = min(hs, key=lambda h: rank_key(h, best))
            states[d]['incumbent_tag'] = inc['tag']; states[d]['next_round'] = rnd + 1
            jwrite(run / d / 'state.json', states[d])
            log(enc({'event': 'incumbent', 'domain': d, 'round': rnd, 'tag': inc['tag'], 'dev_success': inc['dev_success'],
                     'dev_agreement': round(inc['dev_agreement'], 4)}))
    final = {}
    for d in domains:
        hs = states[d]['history']; inc = next(h for h in hs if h['tag'] == states[d]['incumbent_tag'])
        final[d] = {'tag': inc['tag'], 'policy': inc['policy'], 'dev_success': inc['dev_success'],
                    'dev_agreement': inc['dev_agreement'], 'complexity': inc['complexity']}
    jwrite(run / 'frozen.json', {'frozen_unix': time.time(), 'final': final})
    log(enc({'event': 'frozen', 'final': {d: {k: v for k, v in f.items() if k != 'policy'} for d, f in final.items()}}))


if __name__ == '__main__':
    main()
