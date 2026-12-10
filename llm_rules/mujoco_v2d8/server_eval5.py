"""Strict-MEDIUM protocol executor (no Hard scenario is ever simulated here).

Streams (per domain, all Medium, disjoint):
  train  : existing CPS-NN training pack (probe teacher_train, 512 Medium cases)
  dev    : 150 Medium (selection)              confirm : 150 Medium (acceptance check)
  diag   : 150 Medium (failure replays / snippets only -> critical states; never used for selection)
  dagger : per candidate 64 Medium rollouts labelled by CPS-NN
Final evaluation is done elsewhere on the paper's Common Hard bank.

  prep    --run-id R                 CPS-NN rollouts on dev/confirm/diag, packs + reference
  screen  --jobs J --out O           first 50 dev cases
  eval    --jobs J --out O           dev 150, DAgger 64, diag 150, single-decision replays on diag failures
  confirm --jobs J --out O           confirm 150
"""
from __future__ import annotations
import argparse
import concurrent.futures
import multiprocessing
import os
from pathlib import Path
import numpy as np
import v4lib as L
from v2lib import read, write, encode

OUT = L.HERE / 'llm_runs'
BASE = {'3d': 2300000000, 'aero': 2400000000, 'v2d8': 760000000}  # v2d8: MuJoCo 1v2 D8 (mid split)
SNIP = {'3d': ['goal_distance_scaled', 'min_pursuer_distance', 'max_pursuer_closing', 'p1_time_to_go', 'p2_time_to_go',
               'delta_norm', 'delta_u0', 'delta_u1'],
        'aero': ['goal_distance_scaled', 'min_pursuer_distance', 'max_pursuer_closing', 'altitude_error_scaled',
                 'speed_scaled', 'delta_u0', 'delta_u1'],
        'v2d8': ['goal_dist_div10', 'dmin_div5', 'clearance_div1p5', 'blocker_present', 'active_expert',
                 'm1_req_lure', 'm2_req_dodge', 'cmd_diff_vx', 'cmd_diff_vy']}
DOMAINS = os.environ.get('LLM_RULE_DOMAINS', '3d,aero').split(',')


def stream(d, kind):
    return BASE[d] + {'dev': 0, 'confirm': 100000, 'diag': 200000, 'train': 300000}[kind]


def dagger_base(d, rnd, slot):
    return BASE[d] + 1000000 + 400000 * int(rnd) + 30000 * int(slot)


def pool_of(n):
    return concurrent.futures.ProcessPoolExecutor(n, mp_context=multiprocessing.get_context('spawn'),
                                                  initializer=L.init_worker)


def prep(a):
    run = OUT / a.run_id; (run / 'packs').mkdir(parents=True, exist_ok=True)
    specs = [{'name': f'{d}|{k}', 'tasks': L.make_tasks(run, d, f'teacher_{k}_medium', stream(d, k), 150, None, 'medium')}
             for d in DOMAINS for k in ('dev', 'confirm', 'diag')]
    specs += [{'name': f'{d}|train', 'tasks': L.make_tasks(run, d, 'teacher_train_medium', stream(d, 'train'), 512, None, 'medium')}
              for d in DOMAINS if d not in ('3d', 'aero')]
    with pool_of(a.workers) as pool:
        res = L.run_batches(pool, specs, print)
    ref = {}
    for d in DOMAINS:
        if f'{d}|train' in res:
            x, y, w, _ = L.load_arrays([res[f'{d}|train']])
            np.savez_compressed(run / 'packs' / f'{d}_teacher_train.npz', x=x, y=y, w=w)
        x, y, w, _ = L.load_arrays([res[f'{d}|dev']])
        np.savez_compressed(run / 'packs' / f'{d}_dev_teacher.npz', x=x, y=y, w=w, band=np.zeros(len(y), np.int64))
        ref[d] = {k: {'success': res[f'{d}|{k}']['success'], 'cases': [c['success'] for c in res[f'{d}|{k}']['cases']],
                      'initial': [c['initial_sha256'] for c in res[f'{d}|{k}']['cases']]} for k in ('dev', 'confirm', 'diag')}
    write(run / 'packs' / 'reference.json', ref)
    print(encode({d: {k: v['success'] for k, v in r.items()} for d, r in ref.items()}))
    print(encode({d: res[f'{d}|train']['success'] for d in DOMAINS if f'{d}|train' in res}))


def batch(pool, run, jobs, kind, n, limits):
    specs = []
    for j in jobs:
        d = j['domain']; pol = L.validate(j['policy'], d, **limits)
        specs.append({'name': j['tag'], 'tasks': L.make_tasks(run, d, f"{j['tag']}_{kind}", stream(d, kind), n, pol, 'medium')})
    return L.run_batches(pool, specs, print)


def screen(a):
    J = read(a.jobs); run = OUT / J['run_id']; ref = read(run / 'packs' / 'reference.json')
    with pool_of(J.get('workers', 24)) as pool:
        res = batch(pool, run, J['jobs'], 'dev', 50, J['limits'])
    out = {j['tag']: {'medium_success': res[j['tag']]['success'], 'n': 50,
                      'teacher_success': sum(ref[j['domain']]['dev']['cases'][:50])} for j in J['jobs']}
    write(a.out, out); print(encode(out))


def confirm(a):
    J = read(a.jobs); run = OUT / J['run_id']
    with pool_of(J.get('workers', 24)) as pool:
        res = batch(pool, run, J['jobs'], 'confirm', 150, J['limits'])
    out = {j['tag']: {'medium': res[j['tag']]['success']} for j in J['jobs']}
    write(a.out, out); print(encode(out))


def evaluate(a):
    J = read(a.jobs); run = OUT / J['run_id']; ref = read(run / 'packs' / 'reference.json'); lim = J['limits']
    n_dag = int(J.get('dagger', 64)); max_eps = int(J.get('replay_eps', 15)); per_ep = int(J.get('replays_per_ep', 8))
    with pool_of(J.get('workers', 24)) as pool:
        dev = batch(pool, run, J['jobs'], 'dev', 150, lim)
        diag = batch(pool, run, J['jobs'], 'diag', 150, lim)
        dres = {}
        if n_dag:
            specs = []
            for j in J['jobs']:
                d = j['domain']; pol = L.validate(j['policy'], d, **lim)
                specs.append({'name': j['tag'], 'tasks': L.make_tasks(run, d, f"{j['tag']}_dagger", dagger_base(d, j['round'], j['slot']),
                                                                      n_dag, pol, 'medium')})
            dres = L.run_batches(pool, specs, print)
        rspecs, meta = [], {}
        for j in J['jobs']:
            if not max_eps:
                break
            d = j['domain']; pol = L.validate(j['policy'], d, **lim); s = diag[j['tag']]
            assert [c['initial_sha256'] for c in s['cases']] == ref[d]['diag']['initial']
            fails = [c['case'] for c, t in zip(s['cases'], ref[d]['diag']['cases']) if t and not c['success']][:max_eps]
            for case in fails:
                with np.load(Path(s['folder']) / f'{case:05d}.npz') as z:
                    y, aa = z['y'], z['a']
                cand = [t for t in range(max(0, len(y) - 40), len(y)) if y[t] != aa[t]]
                if len(cand) > per_ep:
                    cand = [cand[i] for i in np.linspace(0, len(cand) - 1, per_ep).astype(int)]
                if not cand:
                    continue
                name = f"{j['tag']}|{case}"
                rspecs.append({'name': name, 'tasks': [{'domain': d, 'band': 'medium', 'case': case * 1000 + t, 'policy': pol,
                               'seeds': L.seeds(stream(d, 'diag'), case), 'force': {'t': int(t), 'choice': int(y[t])},
                               'destination': str(run / d / 'episodes' / f"{j['tag']}_replay" / f'{case:03d}')} for t in cand]})
                meta[name] = (j['tag'], case, Path(s['folder']), cand)
        rres = L.run_batches(pool, rspecs, print) if rspecs else {}
    out = {}
    for j in J['jobs']:
        d = j['domain']; tag = j['tag']; s = dev[tag]; r = ref[d]['dev']['cases']
        item = {'tag': tag, 'domain': d, 'dev_medium_success': s['success'], 'dev_switches': s['mean_switches'],
                'dev_rule_only': sum(c['success'] and not t for c, t in zip(s['cases'], r)),
                'dev_teacher_only': sum(t and not c['success'] for c, t in zip(s['cases'], r)),
                'diag_medium_success': diag[tag]['success']}
        if n_dag:
            x, y, w, aa = L.load_arrays([dres[tag]])
            dp = run / d / 'packs' / f'dagger_{tag}.npz'; dp.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(dp, x=x, y=y, w=w, a=aa); item['dagger_pack'] = str(dp)
        cx, cy, cw, ca, cres, snips = [], [], [], [], [], []
        for name, (t_tag, case, folder, cand) in meta.items():
            if t_tag != tag:
                continue
            rows = {t: read(Path(rres[name]['folder']) / f'{case * 1000 + t:05d}.json') for t in cand}
            with np.load(folder / f'{case:05d}.npz') as z:
                x, y, w, aa = z['x'], z['y'], z['w'], z['a']
            for t in cand:
                cx.append(x[t]); cy.append(y[t]); cw.append(w[t]); ca.append(aa[t]); cres.append(int(rows[t]['success']))
            if len(snips) < 8:
                idx = list(range(max(0, len(y) - 10), len(y))); cols = {f: L.column(d, x[idx], f) for f in SNIP[d]}
                snips.append({'set': 'diag', 'case': case, 'decisions': int(len(y)),
                              'rescued_by_single_teacher_choice_at': [int(t) for t in cand if rows[t]['success']],
                              'last10': [{'t': int(i), 'rule': int(aa[i]), 'cps_nn': int(y[i]), 'nn_conf': round(float(w[i]) - .05, 3),
                                          **{f: round(float(cols[f][k]), 4) for f in SNIP[d]}} for k, i in enumerate(idx)]})
        if cx:
            cp = run / d / 'packs' / f'critical_{tag}.npz'; cp.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cp, x=np.asarray(cx, np.float32), y=np.asarray(cy), w=np.asarray(cw), a=np.asarray(ca),
                                rescued=np.asarray(cres), band=np.zeros(len(cy), np.int64))
            item['critical_pack'] = str(cp)
        item.update(replays=len(cx), rescued_replays=int(sum(cres)), failure_snippets=snips)
        out[tag] = item
    write(a.out, out); print(encode({'done': list(out)}))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['prep', 'screen', 'eval', 'confirm'])
    ap.add_argument('--run-id'); ap.add_argument('--jobs'); ap.add_argument('--out'); ap.add_argument('--workers', type=int, default=48)
    a = ap.parse_args()
    {'prep': prep, 'screen': screen, 'eval': evaluate, 'confirm': confirm}[a.cmd](a)


if __name__ == '__main__':
    main()
