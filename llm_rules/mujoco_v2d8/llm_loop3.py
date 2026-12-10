"""v3 LLM loop: Claude writes the rule (structure + thresholds); program only measures.

Changes vs v2: 300-case dev (150 Medium + 150 Hard) paired with CPS-NN, 300-case confirm set for any
replacement of the incumbent, Hard states in training/DAgger, single-decision counterfactual replays
("critical states"), failure snippets, confidence-weighted agreement, threshold_scan instrument,
larger structure budget, 8 rounds.

Run:  python llm_loop3.py --run-id llm_v3_r0
"""
from __future__ import annotations
import argparse
import copy
import json
import time
from pathlib import Path
import numpy as np
import llm_loop as M
from llm_loop import enc, jread, jwrite, route, complexity, column, r4, _OPS

HERE = M.HERE
M.LIMITS = {'max_splits': 63, 'max_depth': 10, 'max_rules': 24, 'max_conditions': 60}
LIM = M.LIMITS
validate = M.validate


class Data:
    def __init__(self, run, d):
        self.d = d; self.run = run
        self.pool_parts = {}; self.crit_parts = {}
        self._add_pool('teacher_train_medium', HERE / 'packs' / f'{d}_teacher_train.npz')
        self._add_pool('teacher_train_hard', run / 'packs' / f'{d}_teacher_train_hard.npz')
        for p in sorted((run / d / 'data').glob('dagger_*.npz')):
            self._add_pool(p.stem, p)
        for p in sorted((run / d / 'data').glob('critical_*.npz')):
            with np.load(p) as z:
                self.crit_parts[p.stem] = {k: z[k] for k in ('x', 'y', 'w', 'a', 'rescued', 'band')}
        self._stack()
        with np.load(run / 'packs' / f'{d}_dev_teacher.npz') as z:
            self.dev = {k: z[k] for k in ('x', 'y', 'w', 'band')}

    def _add_pool(self, name, path):
        with np.load(path) as z:
            self.pool_parts[name] = {k: z[k] for k in ('x', 'y', 'w')}

    def _stack(self):
        P = self.pool_parts.values()
        self.X = np.concatenate([v['x'] for v in P]); self.y = np.concatenate([v['y'] for v in P])
        self.w = np.concatenate([v['w'] for v in P])
        if self.crit_parts:
            C = self.crit_parts.values()
            res = np.concatenate([v['rescued'] for v in C]).astype(bool)
            self.CX = np.concatenate([v['x'] for v in C])[res]; self.Cy = np.concatenate([v['y'] for v in C])[res]
            self.n_replays = int(len(res))
        else:
            self.CX = np.zeros((0, self.X.shape[1]), np.float32); self.Cy = np.zeros(0, np.int64); self.n_replays = 0


def cmask(d, X, conds):
    m = np.ones(len(X), bool)
    for c in conds or []:
        if not isinstance(c, list) or len(c) != 3 or c[1] not in _OPS:
            raise ValueError('condition must be [feature, op, number]')
        m &= _OPS[c[1]](column(d, X, c[0]), float(c[2]))
    return m


def metrics(D, pol):
    p, reg, desc = route(pol, D.X, D.d)
    ok = p == D.y; conf = D.w - 0.05
    out = {'pool_agreement': r4(ok.mean()), 'pool_weighted_agreement': r4(np.average(ok, weights=D.w)),
           'pool_agreement_conf_gt_0.2': r4(ok[conf > 0.2].mean())}
    if len(D.Cy):
        pc, _, _ = route(pol, D.CX, D.d)
        out['critical_agreement'] = r4((pc == D.Cy).mean()); out['critical_states'] = int(len(D.Cy))
    pd, _, _ = route(pol, D.dev['x'], D.d)
    for b, nm in ((0, 'medium'), (1, 'hard')):
        m = D.dev['band'] == b
        out[f'dev_{nm}_teacher_state_agreement'] = r4((pd[m] == D.dev['y'][m]).mean())
    return out, p, reg, desc


# ------------------------------------------------------------------ tools
TOOLS = [
    {'name': 'describe_features',
     'description': 'Overview of every usable feature (raw + derived): meaning, quantiles over the labelled pool, CPS-NN '
                    'PN-Residual fraction per quintile (all states, and confident states with confidence>0.2), and the '
                    'PN-Residual fraction among critical states. Call once at the start.',
     'input_schema': {'type': 'object', 'properties': {}, 'additionalProperties': False}},
    {'name': 'subset_stats',
     'description': 'Statistics inside a conjunction of conditions: size, CPS-NN PN-Residual fraction (all / confident), '
                    'mean confidence, number of critical states and their PN-Residual fraction, and per requested feature '
                    'a quantile-bin table [lo, hi, n, residual_frac, confident_residual_frac, critical_n, critical_residual_frac].',
     'input_schema': {'type': 'object', 'properties': {
         'conditions': {'type': 'array', 'items': {'type': 'array'}},
         'features': {'type': 'array', 'items': {'type': 'string'}},
         'bins': {'type': 'integer'}}, 'required': ['conditions', 'features'], 'additionalProperties': False}},
    {'name': 'evaluate_offline',
     'description': 'Apply a complete policy offline. Returns agreement with CPS-NN (plain, confidence-weighted, confident '
                    'states only), agreement on CRITICAL states, agreement on CPS-NN-driven dev states (Medium/Hard), '
                    'complexity, and per-region (leaf / rule row) statistics sorted by weighted errors, with critical errors.',
     'input_schema': {'type': 'object', 'properties': {'policy': {'type': 'object'}}, 'required': ['policy'],
                      'additionalProperties': False}},
    {'name': 'threshold_scan',
     'description': 'Instrument for ONE threshold you are considering. Address a split node of a tree policy by "path" '
                    '(list of "then"/"else" steps from the root; [] = root) or a table condition by "row" and "cond". '
                    'Give explicit "thresholds" (<=40 values) or "quantiles" (k<=40: quantiles of that feature among pool '
                    'states reaching the node). Returns, for each value, the whole-policy metrics if only that threshold '
                    'changed. The tool does not pick a value; you do.',
     'input_schema': {'type': 'object', 'properties': {
         'policy': {'type': 'object'}, 'path': {'type': 'array', 'items': {'type': 'string'}},
         'row': {'type': 'integer'}, 'cond': {'type': 'integer'},
         'thresholds': {'type': 'array', 'items': {'type': 'number'}}, 'quantiles': {'type': 'integer'}},
         'required': ['policy'], 'additionalProperties': False}},
    {'name': 'submit_candidates',
     'description': 'End this round: submit 1..3 complete candidate policies (id, policy, rationale) for closed-loop '
                    'evaluation on the 300 development cases, DAgger rollouts and counterfactual replays.',
     'input_schema': {'type': 'object', 'properties': {'candidates': {'type': 'array', 'items': {'type': 'object', 'properties': {
         'id': {'type': 'string'}, 'policy': {'type': 'object'}, 'rationale': {'type': 'string'}},
         'required': ['id', 'policy', 'rationale']}}}, 'required': ['candidates'], 'additionalProperties': False}},
]


def bins_table(d, v, y, conf, cv, cy, k):
    edges = np.unique(np.quantile(v, np.linspace(0, 1, k + 1))); t = []
    for i in range(len(edges) - 1):
        last = i == len(edges) - 2
        m = (v >= edges[i]) & ((v <= edges[i + 1]) if last else (v < edges[i + 1]))
        mc = (cv >= edges[i]) & ((cv <= edges[i + 1]) if last else (cv < edges[i + 1])) if len(cv) else np.zeros(0, bool)
        if m.any():
            mm = m & (conf > 0.2)
            t.append([r4(edges[i]), r4(edges[i + 1]), int(m.sum()), r4(y[m].mean()),
                      r4(y[mm].mean()) if mm.any() else None, int(mc.sum()), r4(cy[mc].mean()) if mc.any() else None])
    return t


def tool_describe(D):
    conf = D.w - 0.05; rows = []
    for f in M.allowed(D.d):
        v = column(D.d, D.X, f); cv = column(D.d, D.CX, f) if len(D.Cy) else np.zeros(0)
        rows.append({'feature': f, 'meaning': M.DERIVED_DOC.get(f, 'raw input'),
                     'q0_5_25_50_75_95_100': [r4(x) for x in np.quantile(v, [0, .05, .25, .5, .75, .95, 1])],
                     'quintiles[lo,hi,n,res,conf_res,crit_n,crit_res]': bins_table(D.d, v, D.y, conf, cv, D.Cy, 5)})
    return {'pool_states': int(len(D.y)), 'pool_residual_fraction': r4(D.y.mean()),
            'confident_share': r4((conf > 0.2).mean()), 'critical_states': int(len(D.Cy)),
            'critical_residual_fraction': r4(D.Cy.mean()) if len(D.Cy) else None, 'features': rows}


def tool_subset(D, a):
    m = cmask(D.d, D.X, a.get('conditions')); mc = cmask(D.d, D.CX, a.get('conditions')) if len(D.Cy) else np.zeros(0, bool)
    n = int(m.sum()); conf = D.w - 0.05
    res = {'n': n, 'share_of_pool': r4(n / len(D.y)), 'critical_n': int(mc.sum())}
    if n == 0:
        return res
    mm = m & (conf > 0.2)
    res.update(residual_fraction=r4(D.y[m].mean()), confident_residual_fraction=r4(D.y[mm].mean()) if mm.any() else None,
               mean_confidence=r4(conf[m].mean()), critical_residual_fraction=r4(D.Cy[mc].mean()) if mc.any() else None)
    k = int(min(20, max(4, a.get('bins', 10)))); tabs = {}
    for f in (a.get('features') or [])[:8]:
        tabs[f] = bins_table(D.d, column(D.d, D.X[m], f), D.y[m], conf[m],
                             column(D.d, D.CX[mc], f) if mc.any() else np.zeros(0), D.Cy[mc], k)
    res['bins[lo,hi,n,res,conf_res,crit_n,crit_res]'] = tabs
    return res


def tool_eval(D, a):
    pol = validate(a['policy'], D.d)
    out, p, reg, desc = metrics(D, pol)
    pc, regc, _ = route(pol, D.CX, D.d) if len(D.Cy) else (np.zeros(0), np.zeros(0), None)
    regions = []
    for r in desc:
        m = reg == r['region']; n = int(m.sum())
        e = {**r, 'n': n}
        if n:
            wrong = p[m] != D.y[m]
            e.update(residual_fraction=r4(D.y[m].mean()), errors=int(wrong.sum()),
                     weighted_errors=r4((D.w[m] * wrong).sum()))
        if len(D.Cy):
            mc = regc == r['region']; e['critical_n'] = int(mc.sum()); e['critical_errors'] = int((pc[mc] != D.Cy[mc]).sum())
        regions.append(e)
    regions.sort(key=lambda r: -(r.get('weighted_errors') or 0))
    return {'complexity': complexity(pol), **out, 'regions_by_weighted_errors': regions[:30], 'regions_total': len(regions)}


def tool_scan(D, a):
    pol = validate(copy.deepcopy(a['policy']), D.d)
    if pol['kind'] == 'tree':
        node = pol['root']; conds = []
        for s in a.get('path', []):
            if 'leaf' in node or s not in ('then', 'else'):
                raise ValueError('bad path')
            inv = {'<': '>=', '<=': '>', '>': '<=', '>=': '<'}[node['op']]
            conds.append([node['feature'], node['op'] if s == 'then' else inv, node['threshold']]); node = node[s]
        if 'leaf' in node:
            raise ValueError('path ends at a leaf')
        feat = node['feature']; setter = lambda v: node.__setitem__('threshold', float(v))
    else:
        row, ci = int(a.get('row', -1)), int(a.get('cond', -1))
        c = pol['rules'][row]['conditions'][ci]; feat = c[0]; conds = []
        setter = lambda v: c.__setitem__(2, float(v))
    if a.get('thresholds'):
        vals = [float(v) for v in a['thresholds'][:40]]
    else:
        v = column(D.d, D.X[cmask(D.d, D.X, conds)], feat)
        k = int(min(40, max(3, a.get('quantiles', 15))))
        vals = sorted(set(round(float(x), 6) for x in np.quantile(v, np.linspace(0.02, 0.98, k))))
    rows = []
    for v in vals:
        setter(v); m, _, _, _ = metrics(D, pol); rows.append({'threshold': v, **m})
    return {'feature': feat, 'scan': rows}


# ------------------------------------------------------------------ prompt
SYSTEM = """You are extracting an interpretable expert-selection rule for a simulated 1-vs-2 pursuit-evasion game.

Setting
- An evader must reach a goal while two pursuers try to capture it. Two frozen low-level experts: 0 = Pure PPO,
  1 = PN-Residual (proportional navigation plus learned residual). A frozen neural selector, CPS-NN, picks one every
  5 physics steps (0.25 s). Your rule replaces CPS-NN. THE GOAL IS CLOSED-LOOP SUCCESS ON HARD SCENARIOS, as close
  to CPS-NN's Hard success as possible. CPS-NN's labels are your evidence of what a strong selector does, but
  matching its choices is only a means: agreement numbers are diagnostics, not the objective. What matters is choosing
  correctly in the states that decide Hard episodes (see CRITICAL states and failure snippets). Medium success is a
  secondary tie-break. Switching any number of times is allowed.

Evidence available through tools
- Labelled pool: CPS-NN-driven rollouts (Medium and Hard) plus DAgger rollouts driven by earlier candidates, every state
  labelled by CPS-NN with its confidence |p1-p0|. About a quarter of states have confidence < 0.2: CPS-NN itself is
  nearly indifferent there, so do not spend rule complexity imitating those.
- CRITICAL states: from development episodes where a candidate failed but CPS-NN succeeded from the same initial
  state, the program replayed the episode changing ONE decision to CPS-NN's choice; when that alone turned failure into
  success, the state is critical and its label is CPS-NN's choice. These are the states where getting the choice right
  actually matters. Agreement on critical states is reported separately.
- Failure snippets: the last 10 decisions of failed development episodes (rule choice vs CPS-NN, confidence, key features).

What you do
- Investigate with the read-only tools; you decide structure, features AND numeric thresholds. threshold_scan only
  reports metrics for values you give it (or for quantiles), it never chooses. No program fits anything.
- A useful pattern is a phase/regime structure (e.g. pursuer close & closing / near goal / cruising), each regime with
  its own small subtree. Use as much structure as the evidence supports; extra splits only cost as a final tie-break.
- Then call submit_candidates with 1-3 complete, meaningfully different candidates.

Policy formats
- Tree: {"kind":"tree","root":NODE}, NODE = {"leaf":0|1} or
  {"feature":F,"op":"<="|"<"|">"|">=","threshold":T,"then":NODE,"else":NODE}  ("then" when the comparison is true).
- Ordered table: {"kind":"table","default":0|1,"rules":[{"conditions":[[F,OP,T],...],"expert":0|1,"why":"..."}]},
  first matching row wins, 1-4 AND-conditions per row.
Limits: tree <= {max_splits} split nodes and depth <= {max_depth}; table <= {max_rules} rows and <= {max_conditions} conditions.

How candidates are judged (closed loop)
- Development set: 150 Hard + 150 Medium fixed cases, paired with CPS-NN on the same initial states
  (CPS-NN: {teacher_dev}). PRIMARY SCORE S = Hard successes out of 150.
- The best new candidate (highest S; ties: more Medium successes, then critical agreement, then smaller rule) replaces
  the incumbent only if its S is higher AND, adding a separate 150-case Hard confirmation set, its total Hard
  successes over both sets are still higher (this protects against luck).
- Most failure replays and DAgger rollouts are drawn from Hard scenarios.
Report only what tools returned; do not invent numbers."""


def summarize(h, full):
    keep = {k: h[k] for k in ('tag', 'round', 'llm_id', 'complexity', 'S', 'dev_medium_success', 'dev_hard_success',
                              'paired', 'switches', 'offline', 'replays', 'rescued_replays', 'confirm', 'accepted_as_incumbent')
            if k in h}
    keep['rationale'] = h['rationale'][:600]
    if full:
        keep['policy'] = h['policy']; keep['failure_snippets'] = h['failure_snippets'][:4]
    return keep


def exec_tool(D, name, args):
    """Returns (content_str, submitted_or_None, is_error)."""
    try:
        if name == 'describe_features':
            out = tool_describe(D)
        elif name == 'subset_stats':
            out = tool_subset(D, args)
        elif name == 'evaluate_offline':
            out = tool_eval(D, args)
        elif name == 'threshold_scan':
            out = tool_scan(D, args)
        elif name == 'submit_candidates':
            cs = args['candidates']
            if not 1 <= len(cs) <= 3:
                raise ValueError('submit 1..3 candidates')
            sub = [{'id': str(x['id']), 'policy': validate(x['policy'], D.d), 'rationale': str(x['rationale'])} for x in cs]
            return enc({'accepted': len(sub)}), sub, False
        else:
            raise ValueError('unknown tool')
        return enc(out), None, False
    except Exception as e:  # noqa: BLE001
        return 'ERROR: ' + str(e), None, True


OPENAI = {'url': __import__('os').environ.get('LLM_RULE_API_ENDPOINT', ''), 'model': 'gpt-6.1-sol',
          'keyfile': Path(__import__('os').environ.get('LLM_RULE_API_KEY_FILE', 'api_key.json'))}


def openai_round(run, D, rnd, sysmsg, user_text, log, max_turns=45):
    import requests
    key = OPENAI['keyfile'].read_text().strip()
    tools = [{'type': 'function', 'name': t['name'], 'description': t['description'], 'parameters': t['input_schema']}
             for t in TOOLS]
    items = [{'role': 'user', 'content': user_text}]
    tr = run / D.d / f'round{rnd}_transcript.jsonl'; usage = {'input': 0, 'output': 0, 'cache_read': 0, 'cache_write': 0}
    turns = 0
    while True:
        turns += 1
        if turns > max_turns:
            items.append({'role': 'user', 'content': 'Tool budget exhausted. Call submit_candidates now.'})
        body = {'model': OPENAI['model'], 'instructions': sysmsg, 'input': items, 'tools': tools, 'store': False,
                'include': ['reasoning.encrypted_content'], 'reasoning': {'effort': 'high'}, 'max_output_tokens': 64000}
        for attempt in range(6):
            try:
                r = requests.post(OPENAI['url'], json=body, headers={'Authorization': 'Bearer ' + key}, timeout=(30, 1200))
                if r.status_code == 200:
                    b = r.json()
                    if b.get('status') in (None, 'completed') or b.get('output'):
                        break
                log(enc({'event': 'api_retry', 'attempt': attempt, 'status': r.status_code, 'body': r.text[:300].replace(key, '[K]')}))
                if r.status_code in (400, 401, 403, 404):
                    raise RuntimeError('API error ' + str(r.status_code) + ': ' + r.text[:500].replace(key, '[K]'))
            except requests.RequestException as e:
                log(enc({'event': 'api_retry', 'attempt': attempt, 'error': type(e).__name__}))
            time.sleep(20 * (attempt + 1))
        else:
            raise RuntimeError('API failed after retries')
        u = b.get('usage') or {}
        usage['input'] += u.get('input_tokens', 0); usage['output'] += u.get('output_tokens', 0)
        usage['cache_read'] += (u.get('input_tokens_details') or {}).get('cached_tokens', 0) or 0
        out = b.get('output', [])
        with tr.open('a', encoding='utf-8') as f:
            f.write(enc({'turn': turns, 'model': b.get('model'), 'status': b.get('status'),
                         'output': [{k: v for k, v in o.items() if k != 'encrypted_content'} for o in out],
                         'usage': u}) + '\n')
        items += out
        calls = [o for o in out if o.get('type') == 'function_call']
        if not calls:
            items.append({'role': 'user', 'content': 'Continue with the tools and finish with submit_candidates.'})
            continue
        results = []; submitted = None
        for c in calls:
            try:
                args = json.loads(c.get('arguments') or '{}')
            except ValueError as e:
                content, sub, err = 'ERROR: arguments are not valid JSON: ' + str(e), None, True
            else:
                content, sub, err = exec_tool(D, c['name'], args)
            submitted = sub or submitted
            results.append({'type': 'function_call_output', 'call_id': c['call_id'], 'output': content})
        with tr.open('a', encoding='utf-8') as f:
            f.write(enc({'turn': turns, 'tool_results': results}) + '\n')
        if submitted:
            log(enc({'event': 'submitted', 'domain': D.d, 'round': rnd, 'turns': turns, 'usage': usage,
                     'candidates': [x['id'] for x in submitted], 'model': b.get('model')}))
            return submitted, usage
        items += results


PROVIDER = {'name': 'anthropic'}


def round_user_text(D, rnd, st):
    last_round = rnd - 1
    hist = [summarize(h, full=(h['tag'] == st['incumbent'] or h['round'] == last_round)) for h in st['history']]
    user = {'domain': D.d, 'round': rnd, 'rounds_total': st['rounds'], 'field_notes': M.field_notes(D.d),
            'derived_features': M.DERIVED_DOC,
            'labelled_pool': {'states': int(len(D.y)), 'parts': {k: int(len(v['y'])) for k, v in D.pool_parts.items()}},
            'critical_states_so_far': int(len(D.Cy)), 'replays_so_far': D.n_replays,
            'references_on_dev': st['references'], 'incumbent': st['incumbent'], 'history': hist,
            'instruction': 'Investigate, write and check your candidates with the tools, then call submit_candidates once.'
                           + (' This is the LAST round.' if rnd == st['rounds'] - 1 else '')}
    return 'Task state (JSON):\n' + enc(user)


def run_round(client, run, D, rnd, st, log, max_turns=45):
    d = D.d
    if PROVIDER['name'] == 'openai':
        sysmsg = SYSTEM.replace('{teacher_dev}', st['teacher_dev_text'])
        for k, v in LIM.items():
            sysmsg = sysmsg.replace('{' + k + '}', str(v))
        return openai_round(run, D, rnd, sysmsg, round_user_text(D, rnd, st), log, max_turns)
    sysmsg = SYSTEM.replace('{teacher_dev}', st['teacher_dev_text'])
    for k, v in LIM.items():
        sysmsg = sysmsg.replace('{' + k + '}', str(v))
    last_round = rnd - 1
    hist = [summarize(h, full=(h['tag'] == st['incumbent'] or h['round'] == last_round)) for h in st['history']]
    user = {'domain': d, 'round': rnd, 'rounds_total': st['rounds'], 'field_notes': M.field_notes(d),
            'derived_features': M.DERIVED_DOC,
            'labelled_pool': {'states': int(len(D.y)), 'parts': {k: int(len(v['y'])) for k, v in D.pool_parts.items()}},
            'critical_states_so_far': int(len(D.Cy)), 'replays_so_far': D.n_replays,
            'references_on_dev': st['references'], 'incumbent': st['incumbent'],
            'history': hist,
            'instruction': 'Investigate, write and check your candidates with the tools, then call submit_candidates once.'
                           + (' This is the LAST round.' if rnd == st['rounds'] - 1 else '')}
    messages = [{'role': 'user', 'content': 'Task state (JSON):\n' + enc(user)}]
    tr = run / d / f'round{rnd}_transcript.jsonl'; usage = {'input': 0, 'output': 0, 'cache_read': 0, 'cache_write': 0}
    turns = 0
    while True:
        turns += 1
        if turns > max_turns:
            messages.append({'role': 'user', 'content': 'Tool budget exhausted. Call submit_candidates now.'})
        import anthropic
        for attempt in range(6):
            try:
                with client.beta.messages.stream(model=M.MODEL, max_tokens=64000, system=sysmsg, tools=TOOLS,
                                                 messages=messages, output_config={'effort': 'high'},
                                                 cache_control={'type': 'ephemeral'},
                                                 betas=['server-side-fallback-2026-07-01'], fallbacks='default') as s:
                    resp = s.get_final_message()
                break
            except (anthropic.APIConnectionError, anthropic.RateLimitError, anthropic.InternalServerError) as e:
                log(enc({'event': 'api_retry', 'attempt': attempt, 'error': type(e).__name__}))
                time.sleep(20 * (attempt + 1))
            except Exception as e:  # noqa: BLE001  mid-stream transport drops (httpx2.RemoteProtocolError etc.)
                if 'anthropic' in type(e).__module__ and isinstance(e, anthropic.APIStatusError):
                    raise
                log(enc({'event': 'api_retry', 'attempt': attempt, 'error': type(e).__name__}))
                time.sleep(20 * (attempt + 1))
        else:
            raise RuntimeError('API failed after retries')
        u = resp.usage
        usage['input'] += u.input_tokens or 0; usage['output'] += u.output_tokens or 0
        usage['cache_read'] += u.cache_read_input_tokens or 0; usage['cache_write'] += u.cache_creation_input_tokens or 0
        with tr.open('a', encoding='utf-8') as f:
            f.write(enc({'turn': turns, 'model': resp.model, 'stop_reason': resp.stop_reason,
                         'content': [b.model_dump() for b in resp.content], 'usage': u.model_dump()}) + '\n')
        if resp.stop_reason == 'refusal':
            raise RuntimeError('model refused')
        messages.append({'role': 'assistant', 'content': resp.content})
        calls = [b for b in resp.content if b.type == 'tool_use']
        if not calls:
            messages.append({'role': 'user', 'content': 'Continue with the tools and finish with submit_candidates.'})
            continue
        results = []; submitted = None
        for c in calls:
            try:
                if c.name == 'describe_features':
                    out = tool_describe(D)
                elif c.name == 'subset_stats':
                    out = tool_subset(D, c.input)
                elif c.name == 'evaluate_offline':
                    out = tool_eval(D, c.input)
                elif c.name == 'threshold_scan':
                    out = tool_scan(D, c.input)
                elif c.name == 'submit_candidates':
                    cs = c.input['candidates']
                    if not 1 <= len(cs) <= 3:
                        raise ValueError('submit 1..3 candidates')
                    submitted = [{'id': str(x['id']), 'policy': validate(x['policy'], d), 'rationale': str(x['rationale'])}
                                 for x in cs]
                    out = {'accepted': len(submitted)}
                else:
                    raise ValueError('unknown tool')
                results.append({'type': 'tool_result', 'tool_use_id': c.id, 'content': enc(out)})
            except Exception as e:  # noqa: BLE001
                submitted = None if c.name == 'submit_candidates' else submitted
                results.append({'type': 'tool_result', 'tool_use_id': c.id, 'content': 'ERROR: ' + str(e), 'is_error': True})
        with tr.open('a', encoding='utf-8') as f:
            f.write(enc({'turn': turns, 'tool_results': results}) + '\n')
        if submitted:
            log(enc({'event': 'submitted', 'domain': d, 'round': rnd, 'turns': turns, 'usage': usage,
                     'candidates': [x['id'] for x in submitted]}))
            return submitted, usage
        messages.append({'role': 'user', 'content': results})


# ------------------------------------------------------------------ server plumbing
def server(cmd, run_id, run, name, jobs):
    lj = run / 'jobs' / f'{name}.json'; jwrite(lj, jobs)
    rdir = f'{M.REMOTE}/llm_runs/{run_id}'
    M.remote(f'mkdir -p {rdir}/jobs'); M.put(lj, f'{rdir}/jobs/{name}.json')
    M.remote(f'cd {M.REMOTE} && {M.RPY} server_eval3.py {cmd} --jobs {rdir}/jobs/{name}.json --out {rdir}/jobs/{name}_result.json > {rdir}/jobs/{name}.log 2>&1')
    M.get(f'{rdir}/jobs/{name}_result.json', run / 'jobs' / f'{name}_result.json')
    return jread(run / 'jobs' / f'{name}_result.json')


def rank(h):
    # Hard-first objective (user: Hard performance is what matters); agreement only as late tie-break.
    return (-h['dev_hard_success'], -h['dev_medium_success'], -(h['offline'].get('critical_agreement') or 0),
            sum(h['complexity'].values()), h['tag'])


def hard_total(h):
    return h['dev_hard_success'] + h['confirm']['hard']


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--run-id', required=True); ap.add_argument('--rounds', type=int, default=8)
    ap.add_argument('--domains', default='3d,aero'); ap.add_argument('--dagger-per-band', type=int, default=32)
    ap.add_argument('--provider', choices=['anthropic', 'openai'], default='anthropic')
    a = ap.parse_args()
    PROVIDER['name'] = a.provider
    if a.provider == 'anthropic':
        import anthropic
        client = anthropic.Anthropic(api_key=M.KEYFILE.read_text().strip(), max_retries=4, timeout=1800)
    else:
        client = None
    run = HERE / 'llm_runs' / a.run_id; (run / 'packs').mkdir(parents=True, exist_ok=True)
    rp = f'{M.REMOTE}/llm_runs/{a.run_id}/packs'
    for d in ('3d', 'aero'):
        for f in (f'{d}_teacher_train_hard.npz', f'{d}_dev_teacher.npz'):
            if not (run / 'packs' / f).exists():
                M.get(f'{rp}/{f}', run / 'packs' / f)
    if not (run / 'packs' / 'reference.json').exists():
        M.get(f'{rp}/reference.json', run / 'packs' / 'reference.json')
    ref = jread(run / 'packs' / 'reference.json')
    logf = run / 'loop.log'

    def log(s):
        print(s, flush=True)
        with logf.open('a', encoding='utf-8') as f:
            f.write(s + '\n')
    limits = dict(LIM)
    doms = a.domains.split(','); st = {}
    for d in doms:
        sp = run / d / 'state.json'
        if sp.exists():
            st[d] = jread(sp)
            if st[d].get('objective') != 'hard_first':
                # migrate: Hard-first objective decided by the user after round 0
                r = ref[d]
                for h in st[d]['history']:
                    h['S'] = h['dev_hard_success']
                conf = [h for h in st[d]['history'] if 'confirm' in h]
                if conf:
                    st[d]['incumbent'] = max(conf, key=lambda h: (hard_total(h), h['dev_medium_success']))['tag']
                st[d]['teacher_dev_text'] = f"Hard {r['dev_hard']['success']}/150 (Medium {r['dev_medium']['success']}/150)"
                st[d]['teacher_hard_dev'] = r['dev_hard']['success']; st[d]['teacher_hard_confirm'] = r['confirm_hard']['success']
                st[d]['references'] = {'CPS-NN_dev_hard': f"{r['dev_hard']['success']}/150",
                                       'CPS-NN_dev_medium': f"{r['dev_medium']['success']}/150"}
                st[d]['objective'] = 'hard_first'; jwrite(sp, st[d])
            continue
        (run / d / 'data').mkdir(parents=True, exist_ok=True)
        r = ref[d]
        st[d] = {'rounds': a.rounds, 'next_round': 0, 'history': [], 'incumbent': None, 'objective': 'hard_first',
                 'provider': a.provider,
                 'teacher_dev_text': f"Hard {r['dev_hard']['success']}/150 (Medium {r['dev_medium']['success']}/150)",
                 'teacher_hard_dev': r['dev_hard']['success'], 'teacher_hard_confirm': r['confirm_hard']['success'],
                 'references': {'CPS-NN_dev_hard': f"{r['dev_hard']['success']}/150",
                                'CPS-NN_dev_medium': f"{r['dev_medium']['success']}/150"}}
        jwrite(sp, st[d])
    for rnd in range(a.rounds):
        todo = [d for d in doms if st[d]['next_round'] == rnd]
        if not todo:
            continue
        cands = []
        for d in todo:
            D = Data(run, d); sp = run / d / f'round{rnd}_submitted.json'
            if sp.exists():
                sub = jread(sp)
            else:
                sub, usage = run_round(client, run, D, rnd, st[d], log)
                jwrite(sp, sub); jwrite(run / d / f'round{rnd}_usage.json', usage)
            for i, c in enumerate(sub):
                cands.append({'domain': d, 'tag': f'{d}_r{rnd}_c{i}', 'slot': i, 'round': rnd, **c})
        jobs = {'run_id': a.run_id, 'workers': 48, 'limits': limits, 'dagger_per_band': a.dagger_per_band,
                'dagger_hard': 48, 'dagger_medium': 16, 'replay_hard_eps': 20, 'replay_medium_eps': 5,
                'jobs': [{k: c[k] for k in ('domain', 'tag', 'slot', 'round', 'policy')} for c in cands]}
        res = server('eval', a.run_id, run, f'round{rnd}_eval', jobs)
        for c in cands:
            r = res[c['tag']]; d = c['domain']
            M.get(r['dagger_pack'], run / d / 'data' / f"dagger_{c['tag']}.npz")
            if r.get('critical_pack'):
                M.get(r['critical_pack'], run / d / 'data' / f"critical_{c['tag']}.npz")
        new = {d: [] for d in todo}
        for c in cands:
            d = c['domain']; r = res[c['tag']]; D = Data(run, d)
            off, _, _, _ = metrics(D, c['policy'])
            h = {'tag': c['tag'], 'round': rnd, 'llm_id': c['id'], 'rationale': c['rationale'], 'policy': c['policy'],
                 'complexity': complexity(c['policy']), 'S': r['dev_hard_success'],
                 'dev_medium_success': r['dev_medium_success'], 'dev_hard_success': r['dev_hard_success'],
                 'paired': {b: {'rule_only': r[f'dev_{b}_rule_only'], 'teacher_only': r[f'dev_{b}_teacher_only']} for b in ('medium', 'hard')},
                 'switches': {b: r4(r[f'dev_{b}_switches']) for b in ('medium', 'hard')},
                 'offline': off, 'replays': r['replays'], 'rescued_replays': r['rescued_replays'],
                 'failure_snippets': r['failure_snippets']}
            new[d].append(h); st[d]['history'].append(h)
            log(enc({'event': 'evaluated', 'tag': c['tag'], 'S': h['S'], 'M': h['dev_medium_success'], 'H': h['dev_hard_success'],
                     'crit_agree': off.get('critical_agreement'), 'w_agree': off['pool_weighted_agreement'],
                     'complexity': h['complexity'], 'rescued': f"{r['rescued_replays']}/{r['replays']}"}))
        # incumbent update with confirmation
        conf_jobs = []
        for d in todo:
            best = min(new[d], key=rank)
            inc = next((h for h in st[d]['history'] if h['tag'] == st[d]['incumbent']), None)
            if inc is None or best['dev_hard_success'] > inc['dev_hard_success']:
                conf_jobs.append(best)
                if inc is not None and 'confirm' not in inc:
                    conf_jobs.append(inc)
        if conf_jobs:
            cres = server('confirm', a.run_id, run, f'round{rnd}_confirm',
                          {'run_id': a.run_id, 'workers': 48, 'limits': limits,
                           'jobs': [{'domain': h['tag'].split('_')[0], 'tag': h['tag'], 'policy': h['policy']} for h in conf_jobs]})
            for h in conf_jobs:
                h['confirm'] = cres[h['tag']]
        for d in todo:
            best = min(new[d], key=rank)
            inc = next((h for h in st[d]['history'] if h['tag'] == st[d]['incumbent']), None)
            if inc is None or (best['dev_hard_success'] > inc['dev_hard_success'] and hard_total(best) > hard_total(inc)):
                st[d]['incumbent'] = best['tag']; best['accepted_as_incumbent'] = True
            else:
                best['accepted_as_incumbent'] = False
            st[d]['next_round'] = rnd + 1; jwrite(run / d / 'state.json', st[d])
            cur = next(h for h in st[d]['history'] if h['tag'] == st[d]['incumbent'])
            log(enc({'event': 'incumbent', 'domain': d, 'round': rnd, 'tag': cur['tag'], 'dev_hard': cur['dev_hard_success'],
                     'dev_medium': cur['dev_medium_success'], 'confirm': cur.get('confirm'),
                     'teacher_hard_dev': st[d].get('teacher_hard_dev'), 'teacher_hard_confirm': st[d].get('teacher_hard_confirm')}))
    final = {}
    for d in doms:
        inc = next(h for h in st[d]['history'] if h['tag'] == st[d]['incumbent'])
        final[d] = {k: inc[k] for k in ('tag', 'policy', 'S', 'confirm', 'complexity', 'offline')}
        final[d]['dev_success'] = inc['S']; final[d]['dev_agreement'] = inc['offline']['pool_weighted_agreement']
    jwrite(run / 'frozen.json', {'frozen_unix': time.time(), 'final': final})
    log(enc({'event': 'frozen', 'final': {d: {k: v for k, v in f.items() if k != 'policy'} for d, f in final.items()}}))


if __name__ == '__main__':
    main()
