"""V14 port helpers.

python v14_tools.py check N           teacher-driven wrapper rollouts on V14 confirm MEDIUM cases 0..N-1, compared case by case
                                      with reports/3d_msel_gym_confirm/medium_nn (same NN, same scenes) -> must be identical
python v14_tools.py trainpack         512 Medium teacher rollouts -> llm_runs/medium_protocol/packs/3d_teacher_train.npz
python v14_tools.py hard RULE.json OUT [N]   frozen rule on V14 confirm HARD cases 0..N-1 (default 2000), paired with the table
"""
import json, sys
import os
from pathlib import Path
import numpy as np
import v4lib as L
from v2lib import read, write
import study

PV = Path(os.environ.get('V14_PIPELINE_ROOT', 'training_v14_pipeline'))
HERE = Path(__file__).resolve().parent
TRAIN_BASE = 2300000000 + 5000000


def v14_seed(band, split, case):
    import runtime as RT
    return RT.scenario_seed('3d', band, split, case)


def tasks_for(band, split, n, policy, dest):
    return [{'domain': '3d', 'band': band, 'case': i, 'policy': policy,
             'seeds': {'case_id': i, 'scenario_seed': v14_seed(band, split, i)}, 'destination': str(dest)} for i in range(n)]


def pool(n):
    return L.concurrent.futures.ProcessPoolExecutor(n, mp_context=__import__('multiprocessing').get_context('spawn'), initializer=L.init_worker)


def check(n):
    study.init_worker()
    dest = HERE / 'llm_runs' / '_wrapper_check' / f'medium_confirm_{n}'
    with pool(48) as p:
        res = L.run_batches(p, [{'name': 'chk', 'tasks': tasks_for('medium', 'confirm', n, None, dest)}])['chk']
    ref = json.loads((PV / 'reports/3d_msel_gym_confirm/medium_nn/summary.json').read_text())['rows'][:n]
    same_init = sum(c['initial_sha256'] == r['initial_sha256'] for c, r in zip(res['cases'], ref))
    same_succ = sum(int(c['success']) == int(bool(r['success'])) for c, r in zip(res['cases'], ref))
    same_dec = sum(c['decisions'] == r['gate_episode']['decisions'] for c, r in zip(res['cases'], ref))
    out = {'n': n, 'wrapper_success': res['success'], 'table_nn_success': sum(bool(r['success']) for r in ref),
           'same_initial': same_init, 'same_success': same_succ, 'same_decisions': same_dec,
           'own_state_teacher_agreement': res['own_state_teacher_agreement']}
    print(json.dumps(out))


def trainpack():
    dest = HERE / 'llm_runs' / 'medium_protocol' / '3d' / 'episodes' / 'teacher_train_medium'
    tasks = L.make_tasks(HERE / 'llm_runs' / 'medium_protocol', '3d', 'teacher_train_medium', TRAIN_BASE, 512, None, 'medium')
    with pool(96) as p:
        res = L.run_batches(p, [{'name': 'train', 'tasks': tasks}])['train']
    xs, ys, ws, as_, ep = [], [], [], [], []
    for c in res['cases']:
        with np.load(dest / f"{c['case']:05d}.npz") as z:
            xs.append(z['x']); ys.append(z['y']); ws.append(z['w']); as_.append(z['a']); ep.append(np.full(len(z['y']), c['case']))
    out = HERE / 'llm_runs' / 'medium_protocol' / 'packs' / '3d_teacher_train.npz'; out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, x=np.concatenate(xs), y=np.concatenate(ys), w=np.concatenate(ws), a=np.concatenate(as_), episode=np.concatenate(ep))
    print(json.dumps({'train_cases': 512, 'teacher_success': res['success'], 'decisions': int(sum(len(y) for y in ys))}))


def hard(rule_path, out, n=2000):
    pol = L.validate(read(rule_path)['policy'], '3d', max_splits=31, max_depth=10, max_rules=24, max_conditions=60)
    dest = Path(out) / 'episodes'
    with pool(96) as p:
        res = L.run_batches(p, [{'name': 'rule', 'tasks': tasks_for('hard', 'confirm', n, pol, dest)}])['rule']
    rep = PV / 'reports'
    refs = {'sdrl_nn': rep / '3d_msel_gym_confirm/hard_nn', 'sdrl_rule_rf16': rep / '3d_msel_gym_confirm/hard_rule',
            'medium_pure_48M': rep / '3d_medium_ckpt_confirm/hard_pure_48005120', 'medium_residual_48M': rep / '3d_medium_ckpt_confirm/hard_residual_48005120'}
    a = [int(c['success']) for c in res['cases']]; paired = {}
    for k, p_ in refs.items():
        rows = json.loads((p_ / 'summary.json').read_text())['rows'][:n]
        assert [c['initial_sha256'] for c in res['cases']] == [r['initial_sha256'] for r in rows], k
        b = [int(bool(r['success'])) for r in rows]
        w = sum(x and not y for x, y in zip(a, b)); l_ = sum(y and not x for x, y in zip(a, b))
        paired[k] = {'other_percent': round(100 * sum(b) / n, 1), 'rule_only': w, 'other_only': l_, 'diff_pp': round(100 * (w - l_) / n, 1)}
    s = {'n': n, 'success': res['success'], 'percent': round(100 * res['success'] / n, 1), 'mean_switches': res['mean_switches'],
         'initial_states_identical_to_table': True, 'paired': paired,
         'cases': [{'case': c['case'], 'success': c['success'], 'initial_sha256': c['initial_sha256']} for c in res['cases']]}
    write(Path(out) / 'summary.json', s); print(json.dumps({k: v for k, v in s.items() if k != 'cases'}))


if __name__ == '__main__':
    study.init_worker()
    cmd = sys.argv[1]
    if cmd == 'check': check(int(sys.argv[2]))
    elif cmd == 'trainpack': trainpack()
    else: hard(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 2000)
