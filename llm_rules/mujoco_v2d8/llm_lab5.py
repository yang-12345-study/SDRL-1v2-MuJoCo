"""Strict-MEDIUM LLM rule extraction (physics-program pipeline), multi-model + ablations.

Development, selection, confirmation, DAgger and failure replays use ONLY Medium scenarios (server_eval5).
Critical states come from a separate Medium diagnostic set (never the selection set).
Final evaluation: paper Common Hard bank (1000 cases / domain), done after freezing.

python llm_lab5.py --run-id M_gpt61 --model gpt-6.1 [--domains 3d,aero] [--rounds 4] [--ablate NAME] [--port 17880]
"""
from __future__ import annotations
import argparse
import concurrent.futures
import copy
import json
import os
import subprocess
import threading
import time
from pathlib import Path
import numpy as np
import requests
import llm_loop as M
import llm_loop3 as V3
import llm_lab as LB
import featexpr as FX
from llm_loop import enc, jread, jwrite, r4

HERE = M.HERE
P = Path(os.environ.get('LLM_RULE_KEY_DIR', '.'))
MODELS = {
    'gpt-6.1': dict(api='responses', model='gpt-6.1-sol', key='api_key.json', reasoning=True),
    'gpt-6': dict(api='responses', model='gpt-6-sol', key='api_key.json', reasoning=True),
    'gpt-5.6': dict(api='responses', model='gpt-5.6-sol', key='api_key.json', reasoning=True),
    'grok-4.5': dict(api='responses', model='grok-4.5', key='api_key.json', reasoning=True),
    'deepseek': dict(api='responses', model='deepseek-v4.1-flash', key='api_key.json', reasoning=False),
    'glm': dict(api='responses', model='glm-5.3-flash', key='api_key.json', reasoning=False),
    'kimi-k3': dict(api='responses', model='kimi-k3', key='api_key.json', reasoning=False),
    'claude': dict(api='anthropic', model='claude-opus-5-5', key='api_key.json', reasoning=True),
    'fable-5': dict(api='anthropic', model='claude-fable-5', key='api_key.json', reasoning=True),
    'fable-5.2': dict(api='anthropic', model='claude-fable-5-2', key='api_key.json', reasoning=True),
}
ABLATIONS = {
    'no_physics_brief': 'physics briefing removed from the system prompt',
    'no_program_tool': 'define_program tool removed (single-formula features still allowed)',
    'no_feature_tools': 'define_feature and define_program removed (raw + built-in features only)',
    'no_critical': 'no counterfactual replays / critical states',
    'no_snippets': 'no failure snippets in the feedback',
    'no_threshold_scan': 'threshold_scan tool removed',
    'no_subset_stats': 'subset_stats tool removed',
    'no_offline_eval': 'evaluate_offline tool removed (no offline check before submission)',
    'no_history': 'no candidate history / closed-loop feedback shown to the LLM (incumbent kept only by the program)',
    'no_dagger': 'no DAgger rollouts added to the labelled pool',
    'single_worker': 'one proposer per round instead of four',
    'no_focus': 'four proposers with identical generic instructions (no role diversity)',
    'no_confirm': 'incumbent replaced on dev score alone (no confirmation set)',
    'no_field_notes': 'field notes and feature meanings removed from prompt and tools',
    'no_teacher_stats': 'tools hide CPS-NN label statistics (agreement/residual fractions); LLM uses physics + closed-loop only',
}
SEM = threading.Semaphore(6)

# ------------------------------------------------------------------ physics briefings
AERO_PHYS = """
EXACT AERO SIMULATOR PHYSICS (from the source code; SI units)
- World frame x,y,z with z UP. Goal at (9000,0,2500), goal radius 300 m, capture radius 80 m, out of bounds beyond
  12000 m, CRASH (failure) if altitude z < 0. Cruise altitude 2500 m; altitude_error_scaled = (z-2500)/10000,
  lateral_position_scaled = y/10000.
- Evader speed varies 140..260 m/s: speed = 200*speed_scaled (drag, induced drag ~ load^2, gravity along the path).
  Air density rho = 1.225*density_scaled (rho = 1.225*exp(-h/8500)). Velocity direction from attitude
  theta = theta_over_pi*pi, psi = psi_over_pi*pi: dir = [cos(theta)cos(psi), cos(theta)sin(psi), sin(theta)].
- Commands u0,u1 in [-1,1]: commanded a_y = 100*u0 (pitch plane), a_z = 100*u1 (lateral), each clipped to the
  AVAILABLE acceleration 100*available_accel0/1_scaled (dynamic-pressure limited), realised with 0.2 s lag.
  Pitch rate = (a_y - 9.81*cos(theta))/speed, yaw rate = -a_z/(speed*cos(theta)). Commanded acceleration vector:
  a = a_y*[-sin(theta)cos(psi), -sin(theta)sin(psi), cos(theta)] + a_z*[sin(psi), -cos(psi), 0]  (gravity acts too).
- Pursuers: PN with N=3, speed ~150*difficulty with aero effects (p1/p2_speed_scaled relative to that), structural
  accel 80 m/s^2 scaled by p1/p2_accel_scaled (available fraction).
- Objects k in {goal,p1,p2}: k_distance_scaled = d/10000; k_radial_velocity_scaled = (dd/dt)/400 (negative = closing);
  k_los_* = unit vector FROM evader TO object; k_los_rate_*_scaled = 10*w, w = perpendicular relative velocity / d.
  Relative position r = d*los, relative velocity v_rel = (400*radial)*los + (0.1*los_rate_scaled)*d.
  A constant evader acceleration a for time t shifts every relative position by -0.5*a*t^2.
- Decision period 0.25 s."""

PHYS_3D = LB.PHYSICS_3D.replace('(Hard: difficulty 1.00-1.08)', '')

SYSTEM_M = """You are extracting an interpretable expert-selection rule for a simulated 1-vs-2 pursuit-evasion game.

Setting
- An evader must reach a goal while two pursuers try to capture it. Two frozen low-level experts: 0 = Pure PPO,
  1 = PN-Residual (proportional navigation plus learned residual). A frozen neural selector, CPS-NN, picks one every
  5 physics steps (0.25 s). Your rule replaces CPS-NN. The goal is closed-loop success close to (or above) CPS-NN.
- PROTOCOL: all development data, selection and confirmation use MEDIUM-difficulty scenarios only. The frozen rule is
  finally evaluated on harder, unseen scenarios, so prefer physically grounded, robust logic over brittle fits.
- CPS-NN labels (with confidence |p1-p0|) are evidence of what a strong selector does; agreement is a diagnostic,
  not the objective. About a quarter of states have confidence < 0.2 (CPS-NN nearly indifferent).
- CRITICAL states (when available): from a separate diagnostic set, episodes the rule failed but CPS-NN succeeded were
  replayed changing ONE decision to CPS-NN's choice; if that alone rescued the episode the state is critical.

What you do
- Investigate with the tools; you write structure, features, physics programs AND thresholds. No program fits anything.
- Then call submit_candidates with 1-3 complete, meaningfully different candidates.

Policy formats
- Tree: {"kind":"tree","root":NODE}, NODE = {"leaf":0|1} or
  {"feature":F,"op":"<="|"<"|">"|">=","threshold":T,"then":NODE,"else":NODE}  ("then" when the comparison is true).
- Ordered table: {"kind":"table","default":0|1,"rules":[{"conditions":[[F,OP,T],...],"expert":0|1,"why":"..."}]},
  first matching row wins, 1-4 AND-conditions per row.
Limits: tree <= 31 split nodes and depth <= 10; table <= 24 rows and <= 60 conditions.

How candidates are judged
- Dev set: 150 fixed Medium cases paired with CPS-NN (CPS-NN: {teacher_dev}/150). Score S = Medium successes.
- The best new candidate replaces the incumbent only if S is higher AND the total over dev + a separate 150-case
  Medium confirmation set is also higher.
Report only what tools returned; do not invent numbers."""

FOCUS = [
    'PHYSICS ARBITER (miss distance): with define_program, predict for EACH expert command the closest-approach miss to '
    'each pursuer and goal progress using the exact physics; turn it into a score; build a small tree around it.',
    'PHYSICS ARBITER (time/energy margins): with define_program, compare the experts through time-to-capture vs '
    'time-to-goal, acceleration demand vs pursuer capability (and, in Aero, energy/altitude safety).',
    'PHYSICS + DATA: find with the statistics tools which geometric combinations make CPS-NN prefer each expert, then encode '
    'that combination as a physically meaningful define_program and build a compact tree.',
    'REPAIR: start from the incumbent (or best rule so far), use critical states / failure snippets to detect what it gets '
    'wrong, and add overriding branches (physics programs allowed).',
]
GENERIC = 'Write the best rule you can with the available tools.'


def phys_text(d):
    return PHYS_3D if d == '3d' else AERO_PHYS


# ------------------------------------------------------------------ data (Medium only)
class DataM(V3.Data):
    def __init__(self, run, d):
        self.d = d; self.run = run; self.pool_parts = {}; self.crit_parts = {}
        self._add_pool('teacher_train_medium', HERE / 'packs' / f'{d}_teacher_train.npz')
        for p in sorted((run / d / 'data').glob('dagger_*.npz')):
            self._add_pool(p.stem, p)
        for p in sorted((run / d / 'data').glob('critical_*.npz')):
            with np.load(p) as z:
                self.crit_parts[p.stem] = {k: z[k] for k in ('x', 'y', 'w', 'a', 'rescued', 'band')}
        self._stack()
        with np.load(run / 'packs' / f'{d}_dev_teacher.npz') as z:
            self.dev = {k: z[k] for k in ('x', 'y', 'w', 'band')}


def metrics_m(D, pol):
    p, reg, desc = M.route(pol, D.X, D.d)
    ok = p == D.y; conf = D.w - 0.05
    out = {'pool_agreement': r4(ok.mean()), 'pool_weighted_agreement': r4(np.average(ok, weights=D.w)),
           'pool_agreement_conf_gt_0.2': r4(ok[conf > 0.2].mean())}
    if len(D.Cy):
        pc, _, _ = M.route(pol, D.CX, D.d); out['critical_agreement'] = r4((pc == D.Cy).mean()); out['critical_states'] = int(len(D.Cy))
    pd, _, _ = M.route(pol, D.dev['x'], D.d)
    out['dev_medium_teacher_state_agreement'] = r4((pd == D.dev['y']).mean())
    return out, p, reg, desc


V3.metrics = metrics_m

LABEL_KEYS = ('res', 'agreement', 'crit', 'confident', 'single_threshold', 'errors')


def hide_labels(o):
    if isinstance(o, dict):
        return {k: hide_labels(v) for k, v in o.items() if not any(s in k for s in LABEL_KEYS)}
    if isinstance(o, list):
        if o and all(isinstance(x, list) and len(x) == 7 for x in o):     # bins rows [lo,hi,n,res,conf_res,crit_n,crit_res]
            return [x[:3] for x in o]
        return [hide_labels(x) for x in o]
    return o


# ------------------------------------------------------------------ chat (responses / anthropic)
def tool_spec(tools, api):
    if api == 'responses':
        return [{'type': 'function', 'name': t['name'], 'description': t['description'], 'parameters': t['input_schema']} for t in tools]
    return [{'name': t['name'], 'description': t['description'], 'input_schema': t['input_schema']} for t in tools]


def call_tool(lab, D, name, args, fin):
    f = fin(name, args)
    if f is not None:
        return f, enc({'accepted': True})
    out = LB.run_tool(D, name, args)
    if lab.ab == 'no_teacher_stats':
        out = hide_labels(out)
    if lab.ab == 'no_field_notes' and name == 'describe_features':
        for r in out.get('features', []):
            r.pop('meaning', None)
    return None, enc(out)


def chat(lab, sysmsg, user_text, tools, fin, D, tr, max_turns=35):
    cfg = MODELS[lab.a.model]; key = (P / cfg['key']).read_text().strip()
    usage = {'input': 0, 'output': 0}; turns = 0
    if cfg['api'] == 'anthropic':
        import anthropic
        client = anthropic.Anthropic(api_key=key, max_retries=4, timeout=1800)
        msgs = [{'role': 'user', 'content': user_text}]
        while True:
            turns += 1
            if turns > max_turns:
                msgs.append({'role': 'user', 'content': 'Tool budget exhausted. Call the submit tool now.'})
            if turns > max_turns + 3:
                raise RuntimeError('no submission')
            for att in range(7):
                try:
                    with SEM, client.beta.messages.stream(model=cfg['model'], max_tokens=64000, system=sysmsg,
                                                          tools=tool_spec(tools, 'anthropic'), messages=msgs,
                                                          output_config={'effort': 'high'},
                                                          betas=['server-side-fallback-2026-07-01'], fallbacks='default') as s:
                        resp = s.get_final_message()
                    break
                except Exception as e:  # noqa: BLE001
                    if isinstance(e, anthropic.BadRequestError):
                        raise
                    lab.log(enc({'event': 'api_retry', 'error': type(e).__name__, 'attempt': att})); time.sleep(15 * (att + 1))
            else:
                raise RuntimeError('API failed')
            usage['input'] += resp.usage.input_tokens or 0; usage['output'] += resp.usage.output_tokens or 0
            with open(tr, 'a', encoding='utf-8') as f:
                f.write(enc({'turn': turns, 'model': resp.model, 'stop': resp.stop_reason,
                             'content': [b.model_dump() for b in resp.content]}) + '\n')
            if resp.stop_reason == 'refusal':
                raise RuntimeError('refusal')
            msgs.append({'role': 'assistant', 'content': resp.content})
            calls = [b for b in resp.content if b.type == 'tool_use']
            if not calls:
                msgs.append({'role': 'user', 'content': 'Continue with the tools and finish with the submit tool.'}); continue
            res = []; final = None
            for c in calls:
                try:
                    f_, content = call_tool(lab, D, c.name, c.input, fin); final = f_ if f_ is not None else final
                except Exception as e:  # noqa: BLE001
                    content = 'ERROR: ' + str(e)[:800]
                res.append({'type': 'tool_result', 'tool_use_id': c.id, 'content': content})
            with open(tr, 'a', encoding='utf-8') as f:
                f.write(enc({'turn': turns, 'tool_results': [r['content'][:4000] for r in res]}) + '\n')
            if final is not None:
                return final, usage, turns
            msgs.append({'role': 'user', 'content': res})
    # responses API
    items = [{'role': 'user', 'content': user_text}]; spec = tool_spec(tools, 'responses')
    while True:
        turns += 1
        if turns > max_turns:
            items.append({'role': 'user', 'content': 'Tool budget exhausted. Call the submit tool now.'})
        if turns > max_turns + 3:
            raise RuntimeError('no submission')
        body = {'model': cfg['model'], 'instructions': sysmsg, 'input': items, 'tools': spec, 'max_output_tokens': 64000}
        if cfg['reasoning']:
            body.update(store=False, include=['reasoning.encrypted_content'], reasoning={'effort': 'high'})
        b = None
        for att in range(7):
            try:
                with SEM:
                    r = requests.post(os.environ['LLM_RULE_API_ENDPOINT'], json=body,
                                      headers={'Authorization': 'Bearer ' + key}, timeout=(30, 1500))
                if r.status_code == 200 and r.json().get('output') is not None:
                    b = r.json(); break
                if r.status_code in (400, 401, 403, 404):
                    raise RuntimeError(f'API {r.status_code}: ' + r.text[:300].replace(key, '[K]'))
                lab.log(enc({'event': 'api_retry', 'status': r.status_code, 'attempt': att}))
            except requests.RequestException as e:
                lab.log(enc({'event': 'api_retry', 'error': type(e).__name__, 'attempt': att}))
            time.sleep(15 * (att + 1))
        if b is None:
            raise RuntimeError('API failed')
        u = b.get('usage') or {}; usage['input'] += u.get('input_tokens', 0) or 0; usage['output'] += u.get('output_tokens', 0) or 0
        out = b.get('output', [])
        with open(tr, 'a', encoding='utf-8') as f:
            f.write(enc({'turn': turns, 'model': b.get('model'), 'output': [{k: v for k, v in o.items() if k != 'encrypted_content'} for o in out]}) + '\n')
        if not cfg['reasoning']:
            out = [o for o in out if o.get('type') != 'reasoning']
        items += out
        calls = [o for o in out if o.get('type') == 'function_call']
        if not calls:
            items.append({'role': 'user', 'content': 'Continue with the tools and finish with the submit tool.'}); continue
        res = []; final = None
        for c in calls:
            try:
                f_, content = call_tool(lab, D, c['name'], json.loads(c.get('arguments') or '{}'), fin)
                final = f_ if f_ is not None else final
            except Exception as e:  # noqa: BLE001
                content = 'ERROR: ' + str(e)[:800]
            res.append({'type': 'function_call_output', 'call_id': c['call_id'], 'output': content})
        with open(tr, 'a', encoding='utf-8') as f:
            f.write(enc({'turn': turns, 'tool_results': [x['output'][:4000] for x in res]}) + '\n')
        if final is not None:
            return final, usage, turns
        items += res


# ------------------------------------------------------------------ lab
LIMITS = {'max_splits': 31, 'max_depth': 10, 'max_rules': 24, 'max_conditions': 60}


class Lab:
    def __init__(self, a):
        self.a = a; self.ab = a.ablate; self.run = HERE / 'llm_runs' / a.run_id; self.run.mkdir(parents=True, exist_ok=True)
        self.ssh = ['ssh', '-i', os.environ.get('LLM_RULE_SSH_KEY', ''), '-p', str(a.port), '-o', 'BatchMode=yes', os.environ.get('LLM_RULE_SSH_HOST', '')]
        self.scp = ['scp', '-q', '-i', os.environ.get('LLM_RULE_SSH_KEY', ''), '-P', str(a.port)]
        if not (self.run / 'packs' / 'reference.json').exists():
            (self.run / 'packs').mkdir(exist_ok=True)
            src = f'{M.REMOTE}/llm_runs/medium_protocol/packs'
            self.remote(f'mkdir -p {M.REMOTE}/llm_runs/{a.run_id} && cp -rn {src} {M.REMOTE}/llm_runs/{a.run_id}/')
            for f in ('reference.json', '3d_dev_teacher.npz', 'aero_dev_teacher.npz'):
                self.get(f'{src}/{f}', self.run / 'packs' / f)
        self.ref = jread(self.run / 'packs' / 'reference.json')
        self.lock = threading.Lock(); self.st = {}
        for d in a.domains.split(','):
            p = self.run / d / 'state.json'
            self.st[d] = jread(p) if p.exists() else {'next': 0, 'history': [], 'incumbent': None}
            (self.run / d / 'data').mkdir(parents=True, exist_ok=True)
            fp = self.run / d / 'features.json'
            if fp.exists():
                LB.LIB[d].update(jread(fp))
        jwrite(self.run / 'config.json', {'model': a.model, 'model_id': MODELS[a.model]['model'], 'ablate': a.ablate,
                                          'ablation_meaning': ABLATIONS.get(a.ablate), 'rounds': a.rounds, 'protocol': 'strict_medium'})

    def log(self, s):
        print(s, flush=True)
        with self.lock, (self.run / 'loop.log').open('a', encoding='utf-8') as f:
            f.write(s + '\n')

    def remote(self, cmd, tries=12):
        err = ''
        for k in range(tries):
            try:
                r = subprocess.run(self.ssh + [cmd], capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=600)
                if r.returncode == 0:
                    return r.stdout or ''
                err = (r.stderr or '')[-2000:]
            except subprocess.TimeoutExpired:
                err = 'timeout'
            time.sleep(min(10 * (k + 1), 60))
        raise RuntimeError('remote: ' + err)

    def _retry(self, args):
        for k in range(12):
            if subprocess.run(args, capture_output=True).returncode == 0:
                return
            time.sleep(min(10 * (k + 1), 60))
        raise RuntimeError('scp failed: ' + ' '.join(args[-2:]))

    def get(self, rp, lp):
        Path(lp).parent.mkdir(parents=True, exist_ok=True); self._retry(self.scp + [os.environ.get('LLM_RULE_SSH_HOST', '') + ':' + rp, str(lp)])

    def put(self, lp, rp):
        self._retry(self.scp + [str(lp), os.environ.get('LLM_RULE_SSH_HOST', '') + ':' + rp])

    def server(self, cmd, name, jobs):
        lj = self.run / 'jobs' / f'{name}.json'; out = self.run / 'jobs' / f'{name}_result.json'
        if out.exists():
            return jread(out)
        jwrite(lj, jobs); rdir = f'{M.REMOTE}/llm_runs/{self.a.run_id}'; j = f'{rdir}/jobs/{name}'
        self.remote(f'mkdir -p {rdir}/jobs'); self.put(lj, f'{j}.json')
        # detached job (survives ssh drops); relaunch only if no result and no live pid
        alive = f'pgrep -f "server_eval5.py [{cmd[0]}]{cmd[1:]} --jobs {j}.json" >/dev/null'
        launch = (f'cd {M.REMOTE}; if [ -f {j}_result.json ]; then echo done; elif {alive}; then echo running; '
                  f'else C={cmd}; nohup env {M.RPY} server_eval5.py $C --jobs {j}.json --out {j}_result.json > {j}.log 2>&1 < /dev/null & '
                  f'echo launched; fi')
        self.remote(launch); time.sleep(20)
        t0 = time.time()
        while True:
            s = self.remote(f'if [ -f {j}_result.json ]; then echo done; elif {alive}; then echo running; '
                            f'else echo dead; tail -5 {j}.log 2>/dev/null; fi; true').strip()
            if s.startswith('done'):
                break
            if s.startswith('dead') and 'done' in self.remote(f'sleep 3; [ -f {j}_result.json ] && echo done || echo no'):
                break
            if s.startswith('dead'):
                relaunch = getattr(self, '_relaunch', {}); self._relaunch = relaunch
                relaunch[name] = relaunch.get(name, 0) + 1
                if relaunch[name] > 3:
                    raise RuntimeError(f'server job {name} died: {s[-1500:]}')
                self.log(enc({'event': 'server_relaunch', 'job': name, 'n': relaunch[name], 'tail': s[-300:]}))
                self.remote(launch); time.sleep(20); continue
            if time.time() - t0 > 4 * 3600:
                raise RuntimeError(f'server job {name} timeout')
            time.sleep(30)
        self.get(f'{j}_result.json', out)
        return jread(out)

    def save(self, d):
        jwrite(self.run / d / 'state.json', self.st[d]); jwrite(self.run / d / 'features.json', LB.LIB[d])

    def inc(self, d):
        return next((h for h in self.st[d]['history'] if h['tag'] == self.st[d]['incumbent']), None)

    def tools(self):
        t = [x for x in LB.PHYSICS_TOOLS]
        drop = {'no_program_tool': {'define_program'}, 'no_feature_tools': {'define_program', 'define_feature'},
                'no_threshold_scan': {'threshold_scan'}, 'no_subset_stats': {'subset_stats'},
                'no_offline_eval': {'evaluate_offline'}}.get(self.ab, set())
        return [x for x in t if x['name'] not in drop] + [LB.SUBMIT_CANDS]

    def sysmsg(self, d):
        s = SYSTEM_M.replace('{teacher_dev}', str(self.ref[d]['dev']['success']))
        if self.ab != 'no_physics_brief':
            s += phys_text(d)
        if self.ab not in ('no_feature_tools',):
            s += LB.FEATURE_NOTE
        return s

    def history_view(self, d, rnd):
        if self.ab == 'no_history':
            return []
        out = []
        for h in self.st[d]['history']:
            e = {k: h.get(k) for k in ('tag', 'round', 'llm_id', 'worker', 'complexity', 'screen_medium50', 'dev_medium_success',
                                       'confirm', 'offline', 'replays', 'rescued_replays', 'accepted_as_incumbent') if h.get(k) is not None}
            e['rationale'] = (h.get('rationale') or '')[:400]
            if self.ab == 'no_teacher_stats':
                e.pop('offline', None)
            if h['tag'] == self.st[d]['incumbent'] or h['round'] == rnd - 1:
                if 'policy' in h:
                    e['policy'] = h['policy']
                if self.ab != 'no_snippets':
                    e['failure_snippets'] = (h.get('failure_snippets') or [])[:4]
            out.append(e)
        return out

    def propose(self, rnd, d):
        D = DataM(self.run, d); inc = self.inc(d)
        state = {'domain': d, 'round': rnd, 'rounds_total': self.a.rounds,
                 'custom_features_and_programs': {k: dict(v) for k, v in LB.LIB[d].items()},
                 'labelled_pool_states': int(len(D.y)), 'critical_states': int(len(D.Cy)),
                 'references_on_dev': {'CPS-NN_dev_medium': self.ref[d]['dev']['success'], 'of': 150,
                                       'CPS-NN_first50': sum(self.ref[d]['dev']['cases'][:50])},
                 'incumbent': (inc['tag'] if inc else None) if self.ab != 'no_history' else None,
                 'incumbent_policy': (inc['policy'] if inc else None) if self.ab == 'no_history' else None,
                 'history': self.history_view(d, rnd)}
        if self.ab != 'no_field_notes':
            state['field_notes'] = M.field_notes(d); state['derived_features'] = M.DERIVED_DOC
        focus = [GENERIC] if self.ab == 'single_worker' else ([GENERIC] * 4 if self.ab == 'no_focus' else FOCUS)
        out = []

        def worker(k):
            text = 'Task state (JSON):\n' + enc(state) + f'\n\nYOUR FOCUS: {focus[k]}\nThen call submit_candidates once with 1-3 candidates.'
            fin = lambda n, a: ([{'id': str(x['id']), 'policy': LB.attach(x['policy'], d), 'rationale': str(x['rationale'])}
                                 for x in a['candidates'][:3]] if n == 'submit_candidates' else None)
            sub, usage, turns = chat(self, self.sysmsg(d), text, self.tools(), fin, D, self.run / d / f'r{rnd}_w{k}_transcript.jsonl')
            self.log(enc({'event': 'submitted', 'domain': d, 'round': rnd, 'worker': k, 'turns': turns, 'usage': usage}))
            return [dict(s, worker=k) for s in sub]
        with concurrent.futures.ThreadPoolExecutor(len(focus)) as ex:
            for f in [ex.submit(worker, k) for k in range(len(focus))]:
                try:
                    out += f.result()
                except Exception as e:  # noqa: BLE001
                    self.log(enc({'event': 'worker_failed', 'domain': d, 'round': rnd, 'error': str(e)[:300]}))
        return out

    def rank(self, h):
        return (-h['dev_medium_success'], -(h['offline'].get('critical_agreement') or 0), sum(h['complexity'].values()), h['tag'])

    def evaluate(self, rnd, cands):
        jobs_all = [{'domain': c['domain'], 'tag': c['tag'], 'policy': c['policy']} for c in cands]
        scr = self.server('screen', f'r{rnd}_screen', {'run_id': self.a.run_id, 'workers': self.a.workers, 'limits': LIMITS, 'jobs': jobs_all})
        full = []
        for d in {c['domain'] for c in cands}:
            cs = sorted([c for c in cands if c['domain'] == d], key=lambda c: (-scr[c['tag']]['medium_success'], c['tag']))
            for i, c in enumerate(cs):
                c['screen_medium50'] = scr[c['tag']]['medium_success']
                if i < self.a.top:
                    c['slot'] = i; full.append(c)
                else:
                    self.st[d]['history'].append({'tag': c['tag'], 'round': rnd, 'llm_id': c['id'], 'worker': c['worker'],
                                                  'rationale': c['rationale'], 'policy': c['policy'], 'screen_medium50': c['screen_medium50'],
                                                  'complexity': M.complexity(LB.strip(c['policy']))})
        res = self.server('eval', f'r{rnd}_eval', {'run_id': self.a.run_id, 'workers': self.a.workers, 'limits': LIMITS,
                                                   'dagger': 0 if self.ab == 'no_dagger' else 64,
                                                   'replay_eps': 0 if self.ab == 'no_critical' else 15, 'replays_per_ep': 8,
                                                   'jobs': [{'domain': c['domain'], 'tag': c['tag'], 'policy': c['policy'],
                                                             'round': rnd, 'slot': c['slot']} for c in full]})
        new = {}
        for c in full:
            d = c['domain']; r = res[c['tag']]
            if r.get('dagger_pack'):
                self.get(r['dagger_pack'], self.run / d / 'data' / f"dagger_{c['tag']}.npz")
            if r.get('critical_pack'):
                self.get(r['critical_pack'], self.run / d / 'data' / f"critical_{c['tag']}.npz")
        for c in full:
            d = c['domain']; r = res[c['tag']]; D = DataM(self.run, d)
            off, _, _, _ = metrics_m(D, LB.strip(c['policy']))
            h = {'tag': c['tag'], 'round': rnd, 'llm_id': c['id'], 'worker': c['worker'], 'rationale': c['rationale'],
                 'policy': c['policy'], 'complexity': M.complexity(LB.strip(c['policy'])), 'screen_medium50': c['screen_medium50'],
                 'dev_medium_success': r['dev_medium_success'], 'diag_medium_success': r['diag_medium_success'],
                 'offline': off, 'replays': r['replays'], 'rescued_replays': r['rescued_replays'],
                 'failure_snippets': r['failure_snippets']}
            self.st[d]['history'].append(h); new.setdefault(d, []).append(h)
            self.log(enc({'event': 'evaluated', 'tag': h['tag'], 'devM': h['dev_medium_success'], 'complexity': h['complexity'],
                          'worker': h['worker'], 'features': sorted(c['policy'].get('features') or {})}))
        conf = []
        for d, hs in new.items():
            best = min(hs, key=self.rank); inc = self.inc(d)
            if self.ab != 'no_confirm' and (inc is None or best['dev_medium_success'] > inc['dev_medium_success']):
                conf.append(best)
                if inc is not None and 'confirm' not in inc:
                    conf.append(inc)
        if conf:
            cr = self.server('confirm', f'r{rnd}_confirm', {'run_id': self.a.run_id, 'workers': self.a.workers, 'limits': LIMITS,
                                                            'jobs': [{'domain': h['tag'].split('_')[0], 'tag': h['tag'], 'policy': h['policy']} for h in conf]})
            for h in conf:
                h['confirm'] = cr[h['tag']]
        for d, hs in new.items():
            best = min(hs, key=self.rank); inc = self.inc(d)
            if self.ab == 'no_confirm':
                ok = inc is None or best['dev_medium_success'] > inc['dev_medium_success']
            else:
                tot = lambda h: h['dev_medium_success'] + h['confirm']['medium']
                ok = inc is None or (best['dev_medium_success'] > inc['dev_medium_success'] and tot(best) > tot(inc))
            best['accepted_as_incumbent'] = bool(ok)
            if ok:
                self.st[d]['incumbent'] = best['tag']
            cur = self.inc(d)
            self.log(enc({'event': 'incumbent', 'domain': d, 'round': rnd, 'tag': cur['tag'], 'devM': cur['dev_medium_success'],
                          'confirmM': (cur.get('confirm') or {}).get('medium'), 'teacher_devM': self.ref[d]['dev']['success'],
                          'teacher_confirmM': self.ref[d]['confirm']['success']}))
            jwrite(self.run / d / f'incumbent_after_round{rnd}.json', {'tag': cur['tag'], 'policy': cur['policy']})

    def main(self):
        for rnd in range(self.a.rounds):
            doms = [d for d in self.st if self.st[d]['next'] == rnd]
            if not doms:
                continue
            cands = []
            for d in doms:
                sp = self.run / d / f'r{rnd}_candidates.json'
                subs = jread(sp) if sp.exists() else self.propose(rnd, d)
                jwrite(sp, subs); self.save(d)
                cands += [{**s, 'domain': d, 'tag': f'{d}_r{rnd}_k{i}'} for i, s in enumerate(subs)]
            if cands:
                self.evaluate(rnd, cands)
            for d in doms:
                self.st[d]['next'] = rnd + 1; self.save(d)
        final = {d: {k: self.inc(d).get(k) for k in ('tag', 'policy', 'dev_medium_success', 'confirm', 'complexity')} for d in self.st}
        jwrite(self.run / 'frozen.json', {'final': final, 'model': self.a.model, 'ablate': self.ab, 'frozen_unix': time.time()})
        self.log(enc({'event': 'frozen', 'final': {d: {k: v for k, v in f.items() if k != 'policy'} for d, f in final.items()}}))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--run-id', required=True); ap.add_argument('--model', default='gpt-6.1', choices=list(MODELS))
    ap.add_argument('--domains', default='3d,aero'); ap.add_argument('--rounds', type=int, default=4)
    ap.add_argument('--ablate', default=None, choices=[None] + list(ABLATIONS)); ap.add_argument('--port', type=int, default=17880)
    ap.add_argument('--workers', type=int, default=20); ap.add_argument('--top', type=int, default=3)
    a = ap.parse_args()
    M.LIMITS.update(LIMITS)
    Lab(a).main()


if __name__ == '__main__':
    main()
