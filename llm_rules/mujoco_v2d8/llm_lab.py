"""LLM rule-extraction lab: compare LLM workflows/architectures under one Hard-first evaluation.

Variants (--mode):
  propose : each round K parallel proposers with different focuses (+ LLM-defined physical features),
            all candidates pre-screened on 50 Hard dev cases, top M fully evaluated (dev 150H+150M, DAgger,
            counterfactual replays), incumbent replaced only if confirmed on 150 extra Hard cases.
  regimes : a planner defines ordered regimes (one condition each, may use custom features); per round,
            parallel writers each rewrite ONE regime's subtree on that regime's data; composed and evaluated.
  evolve  : population search, LLM as mutation operator: K parallel short calls each mutate a parent from the
            top of the population into one child; screen, evaluate best.
In all variants the LLM writes structure, features and thresholds; the program only measures.

python llm_lab.py --mode propose --run-id lab_B --rounds 6
"""
from __future__ import annotations
import argparse
import concurrent.futures
import copy
import json
import os
import threading
import time
from pathlib import Path
import numpy as np
import requests
import llm_loop as M
import llm_loop3 as V3
import featexpr as FX
from llm_loop import enc, jread, jwrite, r4

HERE = M.HERE
KEY = Path(os.environ['LLM_RULE_API_KEY_FILE']).read_text().strip()
URL, MODEL = os.environ['LLM_RULE_API_ENDPOINT'], 'gpt-6.1-sol'
LIB = {'3d': {}, 'aero': {}}          # custom features: name -> {'formula','meaning'}
LIB_LOCK = threading.Lock()
_orig_column = M.column
API_SEM = threading.Semaphore(8)


def column(d, X, name):
    lib = LIB.get(d, {})
    if name in lib:
        f = lib[name]['formula']
        v = (FX.evaluate_program(f, lambda n: _orig_column(d, X, n)) if isinstance(f, list)
             else FX.evaluate(f, lambda n: _orig_column(d, X, n)))
        return np.broadcast_to(v, (len(X),)).astype(np.float64)
    return _orig_column(d, X, name)


M.column = column; V3.column = column
M.allowed = lambda d: M.FEATURES[d] + list(M.DERIVED_DOC) + list(LIB.get(d, {}))


def base_names(d):
    return M.FEATURES[d] + list(M.DERIVED_DOC)


def strip(pol):
    return {k: v for k, v in pol.items() if k != 'features'}


def used_features(node, acc):
    if isinstance(node, dict):
        if 'feature' in node:
            acc.add(node['feature'])
        for k in ('then', 'else', 'root'):
            if k in node:
                used_features(node[k], acc)
    return acc


def attach(pol, d):
    """Validated core policy + definitions of every custom feature it uses (self-contained for the server)."""
    core = M.validate(strip(pol), d)
    used = set()
    if core['kind'] == 'tree':
        used_features(core['root'], used)
    else:
        used = {c[0] for r in core['rules'] for c in r['conditions']}
    defs = {n: LIB[d][n]['formula'] for n in sorted(used) if n in LIB[d]}
    if defs:
        core = dict(core, features=defs)
    return core


# ------------------------------------------------------------------ tools
DEFINE_TOOL = {'name': 'define_feature',
               'description': 'Define a new physical feature as a formula over raw and built-in derived features '
                              '(+ - * / **, abs sqrt minimum maximum hypot arctan2 clip sign where exp log1p tanh sin cos '
                              'arcsin arccos, pi; '
                              'comparisons only inside where). It becomes usable in all tools and policies. Returns its '
                              'quantiles and per-quintile CPS-NN PN-Residual fraction (all / confident / critical).',
               'input_schema': {'type': 'object', 'properties': {'name': {'type': 'string'}, 'formula': {'type': 'string'},
                                                                 'meaning': {'type': 'string'}},
                                'required': ['name', 'formula', 'meaning'], 'additionalProperties': False}}


def tool_define(D, a):
    d = D.d; name = a['name']
    if not name.isidentifier() or name in base_names(d) or name in FX.FUNCS:
        raise ValueError('name must be a new identifier')
    FX.check(a['formula'], set(base_names(d)))
    with LIB_LOCK:
        if name in LIB[d] and LIB[d][name]['formula'] != a['formula']:
            raise ValueError('name already defined with a different formula: ' + LIB[d][name]['formula'])
        if len(LIB[d]) >= 60 and name not in LIB[d]:
            raise ValueError('feature library full (60)')
        LIB[d][name] = {'formula': a['formula'], 'meaning': a.get('meaning', '')[:300]}
    v = column(d, D.X, name); cv = column(d, D.CX, name) if len(D.Cy) else np.zeros(0)
    return {'name': name, 'q0_5_25_50_75_95_100': [r4(x) for x in np.quantile(v, [0, .05, .25, .5, .75, .95, 1])],
            'quintiles[lo,hi,n,res,conf_res,crit_n,crit_res]': V3.bins_table(d, v, D.y, D.w - .05, cv, D.Cy, 5),
            'deciles[lo,hi,n,res,conf_res,crit_n,crit_res]': V3.bins_table(d, v, D.y, D.w - .05, cv, D.Cy, 10)}


PROGRAM_TOOL = {'name': 'define_program',
                'description': 'Define a feature computed by a short physics PROGRAM: "steps" is a list of '
                               '[variable, formula] pairs evaluated in order (vectorised over all states); each formula may '
                               'use raw/built-in features and earlier variables; the value of the LAST variable is the '
                               'feature. Same formula grammar as define_feature. Returns quantiles and per-quintile/decile '
                               'CPS-NN statistics (all / confident / critical) of the result.',
                'input_schema': {'type': 'object', 'properties': {'name': {'type': 'string'},
                                                                  'steps': {'type': 'array', 'items': {'type': 'array'}},
                                                                  'meaning': {'type': 'string'}},
                                 'required': ['name', 'steps', 'meaning'], 'additionalProperties': False}}


def tool_program(D, a):
    d = D.d; name = a['name']
    if not name.isidentifier() or name in base_names(d) or name in FX.FUNCS:
        raise ValueError('name must be a new identifier')
    steps = [list(s) for s in a['steps']]
    FX.check_program(steps, set(base_names(d)))
    with LIB_LOCK:
        if name in LIB[d] and LIB[d][name]['formula'] != steps:
            raise ValueError('name already defined differently; choose a new name')
        LIB[d][name] = {'formula': steps, 'meaning': a.get('meaning', '')[:400]}
    v = column(d, D.X, name); cv = column(d, D.CX, name) if len(D.Cy) else np.zeros(0)
    conf = D.w - .05; m = conf > 0.6
    qs = np.unique(np.quantile(v[m], np.linspace(.02, .98, 49))) if m.any() else []
    single = max([max(((v[m] <= t) == D.y[m]).mean(), ((v[m] > t) == D.y[m]).mean()) for t in qs], default=None)
    return {'name': name, 'q0_5_25_50_75_95_100': [r4(x) for x in np.quantile(v, [0, .05, .25, .5, .75, .95, 1])],
            'best_single_threshold_agreement_on_confident_states': r4(single),
            'reference_best_raw_feature_single_threshold_on_confident_states': {'3d': 0.653, 'aero': 0.865}.get(d),
            'deciles[lo,hi,n,res,conf_res,crit_n,crit_res]': V3.bins_table(d, v, D.y, conf, cv, D.Cy, 10)}


def run_tool(D, name, args):
    if name == 'define_feature':
        return tool_define(D, args)
    if name == 'define_program':
        return tool_program(D, args)
    if name == 'fit_tree':
        return tool_fit(D, args)
    if name == 'describe_features':
        return V3.tool_describe(D)
    if name == 'subset_stats':
        return V3.tool_subset(D, args)
    if name == 'evaluate_offline':
        a = dict(args); a['policy'] = strip(a['policy']); return V3.tool_eval(D, a)
    if name == 'threshold_scan':
        a = dict(args); a['policy'] = strip(a['policy']); return V3.tool_scan(D, a)
    raise ValueError('unknown tool ' + name)


ANALYSIS_TOOLS = [t for t in V3.TOOLS if t['name'] != 'submit_candidates'] + [DEFINE_TOOL]
PHYSICS_TOOLS = ANALYSIS_TOOLS + [PROGRAM_TOOL]

PHYSICS_3D = """
EXACT 3D SIMULATOR PHYSICS (from the source code; SI units unless stated)
- World frame x,y,z with y UP. Goal at (9000,0,0), goal radius 300 m. Capture radius 80 m. Out of bounds if |evader position| > 12000 m.
- Evader: constant speed 200 m/s. Velocity direction from attitude: theta = theta_over_pi*pi, psi = psi_over_pi*pi,
  dir = [cos(theta)cos(psi), sin(theta), -cos(theta)sin(psi)].
- Expert commands u0,u1 in [-1,1] (pure_u0/u1 for Pure, pn_residual_u0/u1 for PN-Residual): commanded accelerations
  a_y = 100*u0 (pitch plane) and a_z = 100*u1 (lateral), realised through a first-order lag with time constant 0.2 s;
  accel_channel0/1 = current realised a_y/100, a_z/100. Commanded acceleration VECTOR in the world frame:
  a = 100*u0*[-sin(theta)cos(psi), cos(theta), sin(theta)sin(psi)] + 100*u1*[sin(psi), 0, cos(psi)].
  Pitch is limited to |theta| <= 80 deg.
- Pursuers: speed 150*difficulty m/s (Hard: difficulty 1.00-1.08), proportional navigation N=3, max accel 80 m/s^2 per channel.
- Observation of each object k in {goal, p1, p2}: k_distance_scaled = d/10000; k_radial_velocity_scaled = (d d/dt)/400
  (NEGATIVE = closing); k_los_x/y/z = unit vector FROM the evader TO the object; k_los_rate_*_scaled = 10*w where
  w = (component of the object's velocity relative to the evader perpendicular to the LOS) / d  [1/s].
  Hence relative position r = d*los and relative velocity v_rel = (400*radial)*los + (0.1*los_rate_scaled)*d  (vectors).
- If the evader applies a constant extra acceleration a for time t, every object's relative position changes by -0.5*a*t^2.
  Time of closest approach without manoeuvre t* = -(r . v_rel)/|v_rel|^2; miss distance |r + v_rel*t*|.
- Decision period: the selected expert acts for 0.25 s, then CPS-NN (or your rule) re-selects.
Use these to compute, per expert, quantities such as predicted miss distance to each pursuer at its time-to-go,
predicted goal progress, or acceleration demand vs pursuer capability, and combine them into a decision score."""

PHYS_FOCUS = [
    'PHYSICS ARBITER (miss distance): write a define_program that, for EACH expert command, predicts the closest-approach '
    'miss distance to each pursuer (use the exact physics above, horizon = each pursuer\'s time-to-go capped at a few '
    'seconds) and turns it into a score favouring the expert that keeps the evader safer while still progressing to the '
    'goal. Policy = a small tree whose first split is on your score, plus at most a few evidence-based patches.',
    'PHYSICS ARBITER (time margins): write a define_program comparing the experts through time margins: time-to-capture '
    'of each pursuer vs time-to-goal, and how much each command changes the line-of-sight rates the PN pursuers must '
    'null (their 80 m/s^2 limit). Build the policy around the resulting score.',
    'PHYSICS + DATA: first find, with subset_stats on confident and critical states, which combinations of geometry make '
    'CPS-NN prefer PN-Residual; then encode that combination as a physically meaningful define_program and build a compact tree.',
    'BOOSTING REPAIR: take the current incumbent (or the best rule so far) and its critical states / failure snippets; write '
    'one or two define_program "patch" quantities that detect the situations it gets wrong, and add them as overriding '
    'branches in front of / inside the incumbent tree.',
]


def oa(t):
    return {'type': 'function', 'name': t['name'], 'description': t['description'], 'parameters': t['input_schema']}


# ------------------------------------------------------------------ GPT conversation with tools
def chat(sysmsg, user_text, tools, finisher, D, tr_path, log, max_turns=30, effort='high'):
    """finisher: (name, args) -> result or None (None = not a finishing tool). Returns finisher result."""
    items = [{'role': 'user', 'content': user_text}]; spec = [oa(t) for t in tools]
    usage = {'input': 0, 'output': 0, 'cached': 0}; turns = 0
    while True:
        turns += 1
        if turns > max_turns:
            items.append({'role': 'user', 'content': 'Tool budget exhausted. Call the submit tool now.'})
        if turns > max_turns + 3:
            raise RuntimeError('no submission')
        body = {'model': MODEL, 'instructions': sysmsg, 'input': items, 'tools': spec, 'store': False,
                'include': ['reasoning.encrypted_content'], 'reasoning': {'effort': effort}, 'max_output_tokens': 64000}
        b = None
        for attempt in range(7):
            try:
                with API_SEM:
                    r = requests.post(URL, json=body, headers={'Authorization': 'Bearer ' + KEY}, timeout=(30, 1500))
                if r.status_code == 200:
                    b = r.json()
                    if b.get('output') is not None:
                        break
                if r.status_code in (400, 401, 403, 404):
                    raise RuntimeError(f'API {r.status_code}: ' + r.text[:400].replace(KEY, '[K]'))
                log(enc({'event': 'api_retry', 'status': r.status_code, 'attempt': attempt}))
            except requests.RequestException as e:
                log(enc({'event': 'api_retry', 'error': type(e).__name__, 'attempt': attempt}))
            time.sleep(15 * (attempt + 1))
        if b is None:
            raise RuntimeError('API failed after retries')
        u = b.get('usage') or {}
        usage['input'] += u.get('input_tokens', 0); usage['output'] += u.get('output_tokens', 0)
        usage['cached'] += (u.get('input_tokens_details') or {}).get('cached_tokens', 0) or 0
        out = b.get('output', [])
        with open(tr_path, 'a', encoding='utf-8') as f:
            f.write(enc({'turn': turns, 'model': b.get('model'),
                         'output': [{k: v for k, v in o.items() if k != 'encrypted_content'} for o in out], 'usage': u}) + '\n')
        items += out
        calls = [o for o in out if o.get('type') == 'function_call']
        if not calls:
            items.append({'role': 'user', 'content': 'Continue with the tools and finish with the submit tool.'}); continue
        results = []; final = None
        for c in calls:
            try:
                args = json.loads(c.get('arguments') or '{}')
                fin = finisher(c['name'], args)
                if fin is not None:
                    final = fin; content = enc({'accepted': True})
                else:
                    content = enc(run_tool(D, c['name'], args))
            except Exception as e:  # noqa: BLE001
                content = 'ERROR: ' + str(e)[:800]
            results.append({'type': 'function_call_output', 'call_id': c['call_id'], 'output': content})
        with open(tr_path, 'a', encoding='utf-8') as f:
            f.write(enc({'turn': turns, 'tool_results': [{'call_id': r_['call_id'], 'output': r_['output'][:4000]} for r_ in results]}) + '\n')
        if final is not None:
            return final, usage, turns
        items += results


# ------------------------------------------------------------------ server
LIMITS = {'max_splits': 63, 'max_depth': 10, 'max_rules': 24, 'max_conditions': 60}


def server(cmd, run_id, run, name, jobs):
    lj = run / 'jobs' / f'{name}.json'; jwrite(lj, jobs)
    rdir = f'{M.REMOTE}/llm_runs/{run_id}'
    if not (run / 'jobs' / f'{name}_result.json').exists():
        M.remote(f'mkdir -p {rdir}/jobs'); M.put(lj, f'{rdir}/jobs/{name}.json')
        M.remote(f'cd {M.REMOTE} && {M.RPY} server_eval4.py {cmd} --jobs {rdir}/jobs/{name}.json --out {rdir}/jobs/{name}_result.json > {rdir}/jobs/{name}.log 2>&1')
        M.get(f'{rdir}/jobs/{name}_result.json', run / 'jobs' / f'{name}_result.json')
    return jread(run / 'jobs' / f'{name}_result.json')


# ------------------------------------------------------------------ prompts
FEATURE_NOTE = """
Custom physical features
- With define_feature you can create new features as formulas (e.g. zero-effort-miss style quantities, time-to-go
  ratios, pincer angles between the two pursuers, alignment of an expert's command with a line of sight, margins).
  Good physical features let a SMALL tree express what CPS-NN does. Defined features are shared with other
  workers on this domain and listed in the task state; reuse them by name."""

SUBMIT_CANDS = {'name': 'submit_candidates',
                'description': 'Finish: submit 1..3 complete candidate policies (id, policy, rationale). Policies may use '
                               'custom feature names; their formulas are attached automatically.',
                'input_schema': V3.TOOLS[-1]['input_schema']}


def system_prompt(extra=''):
    s = V3.SYSTEM.replace('{teacher_dev}', '{teacher_dev}')
    for k, v in LIMITS.items():
        s = s.replace('{' + k + '}', str(v))
    return s + FEATURE_NOTE + extra


# ------------------------------------------------------------------ shared run state
class Lab:
    def __init__(self, a):
        self.a = a; self.run = HERE / 'llm_runs' / a.run_id; self.run.mkdir(parents=True, exist_ok=True)
        src = HERE / 'llm_runs' / 'llm_v3_r0' / 'packs'
        if not (self.run / 'packs').exists():
            import shutil
            shutil.copytree(src, self.run / 'packs')
            M.remote(f'mkdir -p {M.REMOTE}/llm_runs/{a.run_id} && cp -rn {M.REMOTE}/llm_runs/llm_v3_r0/packs {M.REMOTE}/llm_runs/{a.run_id}/')
        self.ref = jread(self.run / 'packs' / 'reference.json')
        self.logf = self.run / 'loop.log'; self.lock = threading.Lock()
        self.st = {}
        for d in a.domains.split(','):
            p = self.run / d / 'state.json'
            if p.exists():
                self.st[d] = jread(p)
            else:
                r = self.ref[d]
                self.st[d] = {'next': 0, 'history': [], 'incumbent': None, 'mode': a.mode,
                              'teacher_dev_text': f"Hard {r['dev_hard']['success']}/150 (Medium {r['dev_medium']['success']}/150)",
                              'teacher_hard_confirm': r['confirm_hard']['success']}
            (self.run / d / 'data').mkdir(parents=True, exist_ok=True)
            fp = self.run / d / 'features.json'
            if fp.exists():
                LIB[d].update(jread(fp))

    def log(self, s):
        print(s, flush=True)
        with self.lock, self.logf.open('a', encoding='utf-8') as f:
            f.write(s + '\n')

    def save(self, d):
        jwrite(self.run / d / 'state.json', self.st[d]); jwrite(self.run / d / 'features.json', LIB[d])

    def sysmsg(self, d, extra=''):
        return system_prompt(extra).replace('{teacher_dev}', self.st[d]['teacher_dev_text'])

    def data(self, d):
        return V3.Data(self.run, d)

    def lib_view(self, d):
        with LIB_LOCK:
            return {k: dict(v) for k, v in LIB[d].items()}

    def inc(self, d):
        return next((h for h in self.st[d]['history'] if h['tag'] == self.st[d]['incumbent']), None)

    def history_view(self, d, full_tags=()):
        out = []
        for h in self.st[d]['history']:
            e = {k: h.get(k) for k in ('tag', 'round', 'llm_id', 'worker', 'complexity', 'screen_hard50', 'dev_hard_success',
                                       'dev_medium_success', 'confirm', 'offline', 'replays', 'rescued_replays',
                                       'accepted_as_incumbent') if h.get(k) is not None}
            e['rationale'] = (h.get('rationale') or '')[:400]
            if h['tag'] in full_tags or h['tag'] == self.st[d]['incumbent']:
                e['policy'] = h['policy']; e['failure_snippets'] = (h.get('failure_snippets') or [])[:4]
            out.append(e)
        return out

    # ---- evaluation pipeline shared by all modes
    def evaluate(self, rnd, cands, top_m):
        """cands: list of dicts(domain, tag, policy(attached), id, rationale, worker). Screens all, fully evaluates top_m per domain."""
        a = self.a
        scr = server('screen', a.run_id, self.run, f'r{rnd}_screen',
                     {'run_id': a.run_id, 'workers': a.workers, 'limits': LIMITS, 'n': 50,
                      'jobs': [{'domain': c['domain'], 'tag': c['tag'], 'policy': c['policy']} for c in cands]})
        full = []
        for d in {c['domain'] for c in cands}:
            cs = [c for c in cands if c['domain'] == d]
            for c in cs:
                c['screen_hard50'] = scr[c['tag']]['hard_success']
                self.log(enc({'event': 'screen', 'tag': c['tag'], 'hard50': c['screen_hard50'],
                              'teacher50': scr[c['tag']]['teacher_hard_success'], 'worker': c.get('worker')}))
            cs.sort(key=lambda c: (-c['screen_hard50'], c['tag']))
            for i, c in enumerate(cs[:top_m]):
                c['slot'] = i; full.append(c)
            for c in cs[top_m:]:
                self.st[d]['history'].append({k: c.get(k) for k in ('tag', 'id', 'rationale', 'worker', 'policy', 'screen_hard50')}
                                             | {'round': rnd, 'llm_id': c.get('id'), 'complexity': M.complexity(strip(c['policy']))})
        res = server('eval', a.run_id, self.run, f'r{rnd}_eval',
                     {'run_id': a.run_id, 'workers': a.workers, 'limits': LIMITS, 'dagger_per_band': 16,
                      'dagger_hard': 48, 'dagger_medium': 16, 'replay_hard_eps': 20, 'replay_medium_eps': 5,
                      'jobs': [{'domain': c['domain'], 'tag': c['tag'], 'slot': c['slot'], 'round': rnd, 'policy': c['policy']}
                               for c in full]})
        for c in full:
            r = res[c['tag']]; d = c['domain']
            M.get(r['dagger_pack'], self.run / d / 'data' / f"dagger_{c['tag']}.npz")
            if r.get('critical_pack'):
                M.get(r['critical_pack'], self.run / d / 'data' / f"critical_{c['tag']}.npz")
        new = {}
        for c in full:
            d = c['domain']; r = res[c['tag']]; D = self.data(d)
            off, _, _, _ = V3.metrics(D, strip(c['policy']))
            h = {'tag': c['tag'], 'round': rnd, 'llm_id': c.get('id'), 'worker': c.get('worker'), 'rationale': c.get('rationale'),
                 'policy': c['policy'], 'complexity': M.complexity(strip(c['policy'])), 'screen_hard50': c['screen_hard50'],
                 'dev_hard_success': r['dev_hard_success'], 'dev_medium_success': r['dev_medium_success'],
                 'offline': off, 'replays': r['replays'], 'rescued_replays': r['rescued_replays'],
                 'failure_snippets': r['failure_snippets'], 'extra': c.get('extra')}
            self.st[d]['history'].append(h); new.setdefault(d, []).append(h)
            self.log(enc({'event': 'evaluated', 'tag': h['tag'], 'H': h['dev_hard_success'], 'M': h['dev_medium_success'],
                          'complexity': h['complexity'], 'worker': h['worker'], 'custom_features': sorted((c['policy'].get('features') or {}))}))
        # confirmation & incumbent
        conf = []
        for d, hs in new.items():
            best = min(hs, key=V3.rank); inc = self.inc(d)
            if inc is None or best['dev_hard_success'] > inc['dev_hard_success']:
                conf.append(best)
                if inc is not None and 'confirm' not in inc:
                    conf.append(inc)
        if conf:
            cr = server('confirm', a.run_id, self.run, f'r{rnd}_confirm',
                        {'run_id': a.run_id, 'workers': a.workers, 'limits': LIMITS,
                         'jobs': [{'domain': h['tag'].split('_')[0], 'tag': h['tag'], 'policy': h['policy']} for h in conf]})
            for h in conf:
                h['confirm'] = cr[h['tag']]
        for d, hs in new.items():
            best = min(hs, key=V3.rank); inc = self.inc(d)
            ok = inc is None or (best['dev_hard_success'] > inc['dev_hard_success'] and V3.hard_total(best) > V3.hard_total(inc))
            best['accepted_as_incumbent'] = bool(ok)
            if ok:
                self.st[d]['incumbent'] = best['tag']
            cur = self.inc(d)
            self.log(enc({'event': 'incumbent', 'domain': d, 'round': rnd, 'tag': cur['tag'], 'dev_hard': cur['dev_hard_success'],
                          'confirm_hard': cur['confirm']['hard'], 'teacher_hard_dev': self.ref[d]['dev_hard']['success'],
                          'teacher_hard_confirm': self.ref[d]['confirm_hard']['success']}))
        return new

    def freeze(self):
        final = {}
        for d in self.st:
            inc = self.inc(d)
            final[d] = {k: inc.get(k) for k in ('tag', 'policy', 'dev_hard_success', 'dev_medium_success', 'confirm', 'complexity')}
        jwrite(self.run / 'frozen.json', {'mode': self.a.mode, 'final': final, 'frozen_unix': time.time()})
        self.log(enc({'event': 'frozen', 'final': {d: {k: v for k, v in f.items() if k != 'policy'} for d, f in final.items()}}))


# ------------------------------------------------------------------ mode: propose
FOCUS = [
    'TARGETED REPAIR: study the incumbent\'s critical states and failure snippets (Hard first) and add/alter the few '
    'branches responsible; keep everything else.',
    'NEW PHYSICS FEATURES: invent 2-6 physically meaningful features with define_feature that separate CPS-NN\'s choices '
    'in Hard scenarios and on critical states, then build a compact tree on them.',
    'RESTRUCTURE: design a phase/regime tree from scratch (e.g. engagement geometry first), each regime with a small subtree.',
    'SIMPLIFY & ROBUSTIFY: the smallest rule that keeps Hard success; remove splits that do not matter on critical states; '
    'prefer thresholds in stable regions of threshold_scan.',
]


def mode_propose(lab, rnd, d, log):
    D = lab.data(d); inc = lab.inc(d)
    last = [h['tag'] for h in lab.st[d]['history'] if h['round'] == rnd - 1]
    state = {'domain': d, 'round': rnd, 'rounds_total': lab.a.rounds, 'field_notes': M.field_notes(d),
             'derived_features': M.DERIVED_DOC, 'custom_features': lab.lib_view(d),
             'labelled_pool_states': int(len(D.y)), 'critical_states': int(len(D.Cy)),
             'references_on_dev': {'CPS-NN_dev_hard': lab.ref[d]['dev_hard']['success'], 'of': 150,
                                   'CPS-NN_dev_medium': lab.ref[d]['dev_medium']['success'],
                                   'CPS-NN_hard_first50': sum(lab.ref[d]['dev_hard']['cases'][:50])},
             'incumbent': inc['tag'] if inc else None, 'history': lab.history_view(d, last)}
    out = []

    def worker(k):
        text = ('Task state (JSON):\n' + enc(state) + f'\n\nYOUR FOCUS (you are worker {k} of {len(FOCUS)}, others take '
                f'other focuses): {FOCUS[k]}\nInvestigate with the tools, then call submit_candidates once with 1-3 candidates.')
        fin = lambda n, a: ([{'id': str(x['id']), 'policy': attach(x['policy'], d), 'rationale': str(x['rationale'])}
                             for x in a['candidates'][:3]] if n == 'submit_candidates' else None)
        tr = lab.run / d / f'r{rnd}_w{k}_transcript.jsonl'
        sub, usage, turns = chat(lab.sysmsg(d), text, ANALYSIS_TOOLS + [SUBMIT_CANDS], fin, D, tr, log)
        log(enc({'event': 'submitted', 'domain': d, 'round': rnd, 'worker': k, 'turns': turns, 'usage': usage,
                 'ids': [s['id'] for s in sub]}))
        return [dict(s, worker=k) for s in sub]
    with concurrent.futures.ThreadPoolExecutor(len(FOCUS)) as ex:
        for f in [ex.submit(worker, k) for k in range(len(FOCUS))]:
            try:
                out += f.result()
            except Exception as e:  # noqa: BLE001
                log(enc({'event': 'worker_failed', 'domain': d, 'round': rnd, 'error': str(e)[:300]}))
    return out


# ------------------------------------------------------------------ mode: physics (3D; LLM writes physics programs)
def mode_physics(lab, rnd, d, log):
    D = lab.data(d); inc = lab.inc(d)
    last = [h['tag'] for h in lab.st[d]['history'] if h['round'] == rnd - 1]
    state = {'domain': d, 'round': rnd, 'rounds_total': lab.a.rounds, 'field_notes': M.field_notes(d),
             'derived_features': M.DERIVED_DOC, 'custom_features_and_programs': lab.lib_view(d),
             'diagnosis': 'In this domain no single raw feature explains CPS-NN: the best single threshold reaches only '
                          '65% on confident states (majority class 58%); program-fitted trees need ~128 leaves to reach '
                          '~90% of CPS-NN Hard success. A physically correct combined quantity is needed.',
             'labelled_pool_states': int(len(D.y)), 'critical_states': int(len(D.Cy)),
             'references_on_dev': {'CPS-NN_dev_hard': lab.ref[d]['dev_hard']['success'], 'of': 150,
                                   'best_LLM_rule_so_far_elsewhere_dev_hard': 77, 'CART128_dev_hard': 83},
             'incumbent': inc['tag'] if inc else None, 'history': lab.history_view(d, last)}
    out = []
    sysmsg = lab.sysmsg(d, PHYSICS_3D if d == '3d' else '')

    def worker(k):
        text = ('Task state (JSON):\n' + enc(state) + f'\n\nYOUR FOCUS (worker {k} of {len(PHYS_FOCUS)}): {PHYS_FOCUS[k]}\n'
                'Use define_program for multi-step physics; check results with the statistics it returns and with '
                'evaluate_offline, then call submit_candidates once with 1-3 candidates.')
        fin = lambda n, a: ([{'id': str(x['id']), 'policy': attach(x['policy'], d), 'rationale': str(x['rationale'])}
                             for x in a['candidates'][:3]] if n == 'submit_candidates' else None)
        tr = lab.run / d / f'r{rnd}_w{k}_transcript.jsonl'
        sub, usage, turns = chat(sysmsg, text, PHYSICS_TOOLS + [SUBMIT_CANDS], fin, D, tr, log, max_turns=35)
        log(enc({'event': 'submitted', 'domain': d, 'round': rnd, 'worker': k, 'turns': turns, 'usage': usage,
                 'ids': [s['id'] for s in sub]}))
        return [dict(s, worker=k) for s in sub]
    with concurrent.futures.ThreadPoolExecutor(len(PHYS_FOCUS)) as ex:
        for f in [ex.submit(worker, k) for k in range(len(PHYS_FOCUS))]:
            try:
                out += f.result()
            except Exception as e:  # noqa: BLE001
                log(enc({'event': 'worker_failed', 'domain': d, 'round': rnd, 'error': str(e)[:300]}))
    return out


# ------------------------------------------------------------------ mode: hybrid (LLM features/config, program fits CART)
FIT_TOOL = {'name': 'fit_tree',
            'description': 'PROGRAM fits a CART decision tree (thresholds optimised by the program) on the labelled pool using '
                           'ONLY the features you list (raw, built-in derived, or your custom features/programs). '
                           'Sample weight = CPS-NN confidence weight, critical states added with weight critical_weight. '
                           'Returns fit_id, size and offline metrics. Submit fitted trees by fit_id.',
            'input_schema': {'type': 'object', 'properties': {
                'features': {'type': 'array', 'items': {'type': 'string'}},
                'max_leaf_nodes': {'type': 'integer', 'description': '2..128'},
                'min_samples_leaf': {'type': 'integer', 'description': '5..2000'},
                'critical_weight': {'type': 'number', 'description': '0..50 (weight of each critical state)'}},
                'required': ['features', 'max_leaf_nodes'], 'additionalProperties': False}}
SUBMIT_FITS = {'name': 'submit_candidates',
               'description': 'Finish: submit 1..3 fitted trees, each {"id","fit_id","rationale"}.',
               'input_schema': {'type': 'object', 'properties': {'candidates': {'type': 'array', 'items': {'type': 'object'}}},
                                'required': ['candidates'], 'additionalProperties': False}}
FITS = {}; FITS_LOCK = threading.Lock()


def tool_fit(D, a):
    from sklearn.tree import DecisionTreeClassifier
    feats = list(dict.fromkeys(a['features']))[:40]
    if not feats:
        raise ValueError('need features')
    L = int(min(128, max(2, a.get('max_leaf_nodes', 32)))); msl = int(min(2000, max(5, a.get('min_samples_leaf', 50))))
    cw = float(min(50, max(0, a.get('critical_weight', 5))))
    cols = lambda X: np.column_stack([column(D.d, X, f) for f in feats]).astype(np.float32)
    Xp = cols(D.X); yp = D.y; wp = D.w.astype(np.float64)
    if len(D.Cy) and cw > 0:
        Xp = np.vstack([Xp, cols(D.CX)]); yp = np.concatenate([yp, D.Cy]); wp = np.concatenate([wp, np.full(len(D.Cy), cw)])
    clf = DecisionTreeClassifier(max_leaf_nodes=L, min_samples_leaf=msl, random_state=0).fit(Xp, yp, sample_weight=wp)
    t = clf.tree_

    def node(i):
        if t.children_left[i] < 0:
            return {'leaf': int(clf.classes_[int(np.argmax(t.value[i][0]))])}
        return {'feature': feats[int(t.feature[i])], 'op': '<=', 'threshold': float(t.threshold[i]),
                'then': node(int(t.children_left[i])), 'else': node(int(t.children_right[i]))}
    pol = {'kind': 'tree', 'root': node(0)}
    with FITS_LOCK:
        fid = f'fit{len(FITS)}'; FITS[fid] = pol
    m, _, _, _ = V3.metrics(D, pol)
    return {'fit_id': fid, 'complexity': M.complexity(pol), **m}


def mode_hybrid(lab, rnd, d, log):
    D = lab.data(d); inc = lab.inc(d)
    last = [h['tag'] for h in lab.st[d]['history'] if h['round'] == rnd - 1]
    state = {'domain': d, 'round': rnd, 'rounds_total': lab.a.rounds, 'field_notes': M.field_notes(d),
             'derived_features': M.DERIVED_DOC, 'custom_features_and_programs': lab.lib_view(d),
             'labelled_pool_states': int(len(D.y)), 'critical_states': int(len(D.Cy)),
             'references_on_dev': {'CPS-NN_dev_hard': lab.ref[d]['dev_hard']['success'], 'of': 150,
                                   'CART128_raw_features_dev_hard': 83},
             'incumbent': inc['tag'] if inc else None, 'history': lab.history_view(d, last)}
    focus = ['Physics programs first: design 2-4 define_program features (exact physics above) and fit trees on them plus a few raw features.',
             'Feature selection: find a small informative raw/derived feature subset and the best size/critical weight.',
             'Critical-state emphasis: design features that separate critical states and fit with high critical_weight.',
             'Scale: use up to 128 leaves with your best features; compare sizes 16/32/64/128.']
    sysmsg = lab.sysmsg(d, (PHYSICS_3D if d == '3d' else '') + '\nIn this variant YOU choose features, programs and tree '
                           'configuration; the program fits thresholds with fit_tree. Trees may have up to 128 leaves.')
    out = []

    def worker(k):
        text = ('Task state (JSON):\n' + enc(state) + f'\n\nYOUR FOCUS: {focus[k]}\nUse fit_tree to obtain fitted trees, '
                'compare them offline, then call submit_candidates with 1-3 {id, fit_id, rationale}.')

        def fin(n, a):
            if n != 'submit_candidates':
                return None
            res = []
            for x in a['candidates'][:3]:
                with FITS_LOCK:
                    pol = FITS[x['fit_id']]
                res.append({'id': str(x['id']), 'policy': attach(pol, d), 'rationale': str(x.get('rationale', ''))})
            return res
        sub, usage, turns = chat(sysmsg, text, PHYSICS_TOOLS + [FIT_TOOL, SUBMIT_FITS], fin, D,
                                 lab.run / d / f'r{rnd}_w{k}_transcript.jsonl', log, max_turns=30)
        log(enc({'event': 'submitted', 'domain': d, 'round': rnd, 'worker': k, 'turns': turns, 'usage': usage}))
        return [dict(s, worker=k) for s in sub]
    orig = run_tool

    with concurrent.futures.ThreadPoolExecutor(len(focus)) as ex:
        for f in [ex.submit(worker, k) for k in range(len(focus))]:
            try:
                out += f.result()
            except Exception as e:  # noqa: BLE001
                log(enc({'event': 'worker_failed', 'domain': d, 'round': rnd, 'error': str(e)[:300]}))
    del orig
    return out


# ------------------------------------------------------------------ mode: evolve
def mode_evolve(lab, rnd, d, log, k_children=6):
    D = lab.data(d)
    evald = [h for h in lab.st[d]['history'] if 'dev_hard_success' in h]
    if not evald:
        return mode_propose(lab, rnd, d, log)       # generation 0 seeded like propose
    parents = sorted(evald, key=lambda h: (-(h['dev_hard_success'] + h.get('confirm', {}).get('hard', h['dev_hard_success'])), h['tag']))[:4]
    out = []

    def child(k):
        p = parents[k % len(parents)]
        st = {'domain': d, 'generation': rnd, 'field_notes': M.field_notes(d), 'custom_features': lab.lib_view(d),
              'references_on_dev': {'CPS-NN_dev_hard': lab.ref[d]['dev_hard']['success'], 'of': 150},
              'parent': {k2: p.get(k2) for k2 in ('tag', 'policy', 'dev_hard_success', 'dev_medium_success', 'confirm',
                                                   'offline', 'replays', 'rescued_replays', 'rationale')},
              'parent_failure_snippets': (p.get('failure_snippets') or [])[:6],
              'other_population_scores': [{'tag': h['tag'], 'dev_hard': h['dev_hard_success'], 'complexity': h['complexity']}
                                          for h in evald[-20:]]}
        text = ('Task state (JSON):\n' + enc(st) + '\n\nMUTATION TASK: produce ONE child of the parent rule by a focused, '
                'evidence-based change (edit a branch, add an exception for a cluster of critical states, replace a '
                'feature by a better physical feature, or remove a useless split). Check it offline, then call '
                'submit_candidates with exactly 1 candidate.')
        fin = lambda n, a: ([{'id': str(a['candidates'][0]['id']), 'policy': attach(a['candidates'][0]['policy'], d),
                              'rationale': str(a['candidates'][0]['rationale'])}] if n == 'submit_candidates' else None)
        tr = lab.run / d / f'g{rnd}_c{k}_transcript.jsonl'
        sub, usage, turns = chat(lab.sysmsg(d), text, ANALYSIS_TOOLS + [SUBMIT_CANDS], fin, D, tr, log, max_turns=14,
                                 effort='medium')
        log(enc({'event': 'mutated', 'domain': d, 'gen': rnd, 'k': k, 'parent': p['tag'], 'turns': turns, 'usage': usage}))
        return [dict(sub[0], worker=f'mut{k}<{p["tag"]}')]
    with concurrent.futures.ThreadPoolExecutor(k_children) as ex:
        for f in [ex.submit(child, k) for k in range(k_children)]:
            try:
                out += f.result()
            except Exception as e:  # noqa: BLE001
                log(enc({'event': 'worker_failed', 'domain': d, 'gen': rnd, 'error': str(e)[:300]}))
    return out


# ------------------------------------------------------------------ mode: regimes
class SubData:
    def __init__(self, D, mask_pool, mask_crit, mask_dev):
        self.d = D.d; self.X, self.y, self.w = D.X[mask_pool], D.y[mask_pool], D.w[mask_pool]
        self.CX, self.Cy = D.CX[mask_crit], D.Cy[mask_crit]; self.n_replays = D.n_replays
        self.dev = {k: v[mask_dev] for k, v in D.dev.items()}; self.pool_parts = {'regime_subset': {'y': self.y}}


def regime_masks(d, X, regimes, i):
    """States that reach regime i (not caught by earlier regimes)."""
    m = np.ones(len(X), bool)
    for j, rg in enumerate(regimes):
        f, op, t = rg['condition']
        hit = M._OPS[op](column(d, X, f), float(t))
        if j == i:
            return m & hit
        m &= ~hit
    return m       # i == len(regimes): default regime


def compose(regimes, subtrees):
    node = subtrees[len(regimes)]
    for i in range(len(regimes) - 1, -1, -1):
        f, op, t = regimes[i]['condition']
        node = {'feature': f, 'op': op, 'threshold': t, 'then': subtrees[i], 'else': node}
    return {'kind': 'tree', 'root': node}


PLAN_TOOL = {'name': 'submit_regimes',
             'description': 'Finish planning: ordered regimes, each {"name","condition":[feature,op,threshold],"meaning"} '
                            '(2..5 regimes; a state belongs to the first regime whose condition holds; the rest form the '
                            'default regime) and an initial subtree NODE per regime plus one for the default regime '
                            '(list of len(regimes)+1 nodes).',
             'input_schema': {'type': 'object', 'properties': {'regimes': {'type': 'array', 'items': {'type': 'object'}},
                                                               'subtrees': {'type': 'array', 'items': {'type': 'object'}},
                                                               'rationale': {'type': 'string'}},
                              'required': ['regimes', 'subtrees', 'rationale'], 'additionalProperties': False}}
SUBTREE_TOOL = {'name': 'submit_subtrees',
                'description': 'Finish: 1..2 alternative subtree NODEs for YOUR regime only, each {"id","node","rationale"}.',
                'input_schema': {'type': 'object', 'properties': {'subtrees': {'type': 'array', 'items': {'type': 'object'}}},
                                 'required': ['subtrees'], 'additionalProperties': False}}


def mode_regimes(lab, rnd, d, log):
    st = lab.st[d]
    if 'regimes' not in st:
        D = lab.data(d)
        text = ('Task state (JSON):\n' + enc({'domain': d, 'field_notes': M.field_notes(d), 'derived_features': M.DERIVED_DOC,
                                               'custom_features': lab.lib_view(d),
                                               'references_on_dev': {'CPS-NN_dev_hard': lab.ref[d]['dev_hard']['success'], 'of': 150}})
                + '\n\nPLANNING TASK: split the state space into 2-5 ordered engagement regimes (one condition each; define '
                  'custom features if a regime needs a compound condition) such that within each regime CPS-NN\'s choice '
                  'is governed by a simple, different logic. Give an initial small subtree for each regime and the default '
                  'regime. Then call submit_regimes.')

        def fin(n, a):
            if n != 'submit_regimes':
                return None
            rg = a['regimes']; sub = a['subtrees']
            if not 2 <= len(rg) <= 5 or len(sub) != len(rg) + 1:
                raise ValueError('need 2..5 regimes and len(regimes)+1 subtrees')
            pol = compose([{'condition': r['condition']} for r in rg], sub)
            attach(pol, d)
            return {'regimes': [{'name': str(r.get('name')), 'condition': r['condition'], 'meaning': str(r.get('meaning', ''))} for r in rg],
                    'subtrees': sub, 'rationale': a['rationale']}
        plan, usage, turns = chat(lab.sysmsg(d), text, ANALYSIS_TOOLS + [PLAN_TOOL], fin, D, lab.run / d / 'plan_transcript.jsonl', log)
        st['regimes'] = plan['regimes']; st['regime_subtrees'] = plan['subtrees']; lab.save(d)
        log(enc({'event': 'planned', 'domain': d, 'regimes': plan['regimes'], 'usage': usage}))
        pol = attach(compose(st['regimes'], st['regime_subtrees']), d)
        return [{'id': 'plan_initial', 'policy': pol, 'rationale': plan['rationale'], 'worker': 'planner',
                 'extra': {'subtrees': st['regime_subtrees']}}]
    D = lab.data(d); regimes = st['regimes']
    inc = lab.inc(d); base_sub = (inc.get('extra') or {}).get('subtrees') or st['regime_subtrees']
    out = []

    def writer(i):
        mp = regime_masks(d, D.X, regimes, i); mc = regime_masks(d, D.CX, regimes, i) if len(D.Cy) else np.zeros(0, bool)
        md = regime_masks(d, D.dev['x'], regimes, i)
        S = SubData(D, mp, mc, md)
        name = regimes[i]['name'] if i < len(regimes) else 'default (no earlier regime matched)'
        snippets = [s for s in (inc.get('failure_snippets') or [])][:6]
        text = ('Task state (JSON):\n' + enc({'domain': d, 'round': rnd, 'field_notes': M.field_notes(d),
                                               'custom_features': lab.lib_view(d), 'regimes': regimes,
                                               'your_regime_index': i, 'your_regime': name,
                                               'states_in_your_regime': int(mp.sum()), 'critical_in_your_regime': int(mc.sum()),
                                               'current_subtree_for_your_regime': base_sub[i],
                                               'full_incumbent': {k: inc.get(k) for k in ('tag', 'dev_hard_success', 'dev_medium_success', 'confirm')},
                                               'incumbent_failure_snippets_all_regimes': snippets,
                                               'history_scores': [{'tag': h['tag'], 'dev_hard': h.get('dev_hard_success'),
                                                                   'worker': h.get('worker')} for h in st['history']]})
                + f'\n\nCAPACITY NOTE: a program-fitted 16-leaf tree reaches only ~75% of CPS-NN\'s Hard success in this '
                  f'domain, a 128-leaf tree ~90%; the boundary is complex. Your regime subtree may use up to '
                  f'{max(8, LIMITS["max_splits"] // (len(regimes) + 1))} splits if the evidence supports it.'
                + '\n\nWRITER TASK: all data tools now only see states of YOUR regime. Improve the subtree for your regime '
                  '(evaluate_offline takes a full policy {"kind":"tree","root":NODE} = your subtree). Submit 1-2 '
                  'alternatives with submit_subtrees.')

        def fin(n, a):
            if n != 'submit_subtrees':
                return None
            res = []
            for s_ in a['subtrees'][:2]:
                sub = list(base_sub); sub[i] = s_['node']
                attach(compose(regimes, sub), d)
                res.append({'id': str(s_.get('id', f'reg{i}')), 'node': s_['node'], 'rationale': str(s_.get('rationale', ''))})
            return res
        subs, usage, turns = chat(lab.sysmsg(d), text, ANALYSIS_TOOLS + [SUBTREE_TOOL], fin, S,
                                  lab.run / d / f'r{rnd}_regime{i}_transcript.jsonl', log, max_turns=20)
        log(enc({'event': 'regime_written', 'domain': d, 'round': rnd, 'regime': i, 'turns': turns, 'usage': usage}))
        return i, subs
    written = {}
    with concurrent.futures.ThreadPoolExecutor(len(regimes) + 1) as ex:
        for f in [ex.submit(writer, i) for i in range(len(regimes) + 1)]:
            try:
                i, subs = f.result(); written[i] = subs
            except Exception as e:  # noqa: BLE001
                log(enc({'event': 'worker_failed', 'domain': d, 'round': rnd, 'error': str(e)[:300]}))
    for i, subs in written.items():          # one-regime-at-a-time replacements
        for s_ in subs:
            sub = list(base_sub); sub[i] = s_['node']
            out.append({'id': f'regime{i}_{s_["id"]}', 'policy': attach(compose(regimes, sub), d), 'rationale': s_['rationale'],
                        'worker': f'regime{i}', 'extra': {'subtrees': sub}})
    if len(written) > 1:                       # all first alternatives together
        sub = list(base_sub)
        for i, subs in written.items():
            sub[i] = subs[0]['node']
        try:
            out.append({'id': 'all_regimes', 'policy': attach(compose(regimes, sub), d), 'rationale': 'combine first alternative of every regime',
                        'worker': 'composer', 'extra': {'subtrees': sub}})
        except ValueError as e:
            log(enc({'event': 'compose_failed', 'error': str(e)}))
    return out


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--mode', choices=['propose', 'regimes', 'evolve', 'physics', 'hybrid'], required=True)
    ap.add_argument('--run-id', required=True); ap.add_argument('--rounds', type=int, default=6)
    ap.add_argument('--domains', default='3d,aero'); ap.add_argument('--workers', type=int, default=24)
    ap.add_argument('--top', type=int, default=4)
    ap.add_argument('--max-splits', type=int); ap.add_argument('--max-depth', type=int)
    a = ap.parse_args()
    if a.mode == 'regimes':
        LIMITS.update(max_splits=90, max_depth=14)
    if a.max_splits:
        LIMITS.update(max_splits=a.max_splits)
    if a.max_depth:
        LIMITS.update(max_depth=a.max_depth)
    M.LIMITS.update(LIMITS)
    lab = Lab(a)
    fn = {'propose': mode_propose, 'regimes': mode_regimes, 'evolve': mode_evolve, 'physics': mode_physics,
          'hybrid': mode_hybrid}[a.mode]
    for rnd in range(a.rounds):
        doms = [d for d in lab.st if lab.st[d]['next'] == rnd]
        if not doms:
            continue
        cands = []
        with concurrent.futures.ThreadPoolExecutor(len(doms)) as ex:
            futs = {d: (None if (lab.run / d / f'r{rnd}_candidates.json').exists() else ex.submit(fn, lab, rnd, d, lab.log))
                    for d in doms}
            for d, f in futs.items():
                sub_path = lab.run / d / f'r{rnd}_candidates.json'
                subs = jread(sub_path) if f is None else f.result()
                jwrite(sub_path, subs)
                for i, s in enumerate(subs):
                    cands.append({**s, 'domain': d, 'tag': f'{d}_r{rnd}_k{i}'})
                lab.save(d)
        lab.evaluate(rnd, cands, a.top)
        for d in doms:
            lab.st[d]['next'] = rnd + 1; lab.save(d)
    lab.freeze()


if __name__ == '__main__':
    main()
