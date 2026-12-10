"""Add the Opus 5.5 LLM rules (3D V14 + Aero) to final_hard_table_20261202 and switch the RULE column to them."""
import json, shutil, subprocess, sys, tarfile
import os
from pathlib import Path

A = Path(os.environ.get('FINAL_TABLE_ROOT', 'final_hard_table'))
S = Path(os.environ.get('LLM_RULE_V14_ROOT', 'llm_rule_v14'))
PV = Path(os.environ.get('V14_PIPELINE_ROOT', 'training_v14_pipeline')) / 'reports'
from math import comb


def mcnemar_p(b, c):  # exact two-sided binomial McNemar, same as claude_comp/v14_paired.py
    n = b + c; k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def rd(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def wr(p, o): Path(p).parent.mkdir(parents=True, exist_ok=True); Path(p).write_text(json.dumps(o, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')


def paired(a, b):
    n = len(a); w = sum(x and not y for x, y in zip(a, b)); l = sum(y and not x for x, y in zip(a, b))
    d = (w - l) / n; se = ((w + l) / n - d * d) ** .5 / n ** .5
    return {'sdrl_percent': round(100 * sum(a) / n, 1), 'base_percent': round(100 * sum(b) / n, 1), 'diff_pp': round(100 * d, 1),
            'ci95': [round(100 * (d - 1.96 * se), 1), round(100 * (d + 1.96 * se), 1)], 'sdrl_only': w, 'base_only': l, 'mcnemar_p': mcnemar_p(w, l)}


# ---------- 3D ----------
w3 = A / '3d/weights/sdrl_rule_llm_opus55'; w3.mkdir(parents=True, exist_ok=True)
shutil.copy2(S / 'rule_3d_opus55.json', w3 / 'rule_3d_opus55.json')
cli = A / '3d/code/llm_rule_v14_client'; cli.mkdir(parents=True, exist_ok=True)
with tarfile.open('/tmp/llm_v14_client.tgz') as t: t.extractall(cli)
shutil.copy2(cli / 'llm_runs/M5_claude_v14/frozen.json', w3 / 'frozen.json')
srv = A / '3d/code/llm_rule_v14_server'
subprocess.run(['rsync', '-a', '--exclude', '__pycache__', '--exclude', 'episodes', '--exclude', 'hard_confirm_opus55', '--exclude', 'hard_smoke*',
                f'{S}/', f'{srv}/'], check=True)
r3 = A / '3d/results/sdrl_rule_llm_opus55_confirm'; r3.mkdir(parents=True, exist_ok=True)
shutil.copy2(S / 'hard_confirm_opus55/summary.json', r3 / 'summary.json')
cases = rd(r3 / 'summary.json')['cases']; a = [int(c['success']) for c in cases]
refs = {'medium_pure': PV / '3d_medium_ckpt_confirm/hard_pure_48005120', 'medium_residual': PV / '3d_medium_ckpt_confirm/hard_residual_48005120',
        'sdrl_nn': PV / '3d_msel_gym_confirm/hard_nn', 'sdrl_rule_rf16': PV / '3d_msel_gym_confirm/hard_rule'}
p3 = {}
for k, p in refs.items():
    rows = rd(p / 'summary.json')['rows'][:len(a)]
    assert [c['initial_sha256'] for c in cases] == [r['initial_sha256'] for r in rows], k
    p3[k] = paired(a, [int(bool(r['success'])) for r in rows])
wr(r3 / 'paired.json', p3)

# ---------- Aero ----------
ae = A / 'aero/code'
with tarfile.open('/tmp/aero_llm_eval.tgz') as t: t.extractall(ae)
sm = rd(ae / 'common_hard_eval_20261130/sm_1796083510.json')
rule = [r for r in sm if r['tag'] == 'M5_claude__aero'][0]
wa = A / 'aero/weights/sdrl_rule_llm_opus55'
wr(wa / 'rule_aero_opus55.json', rule)
ra = A / 'aero/results/sdrl_paper_evaluator'; ra.mkdir(parents=True, exist_ok=True)
pp = rd('/tmp/aero_paired_paper.json'); wr(ra / 'paired_vs_medium_24M.json', pp)
log = rd(ae / 'common_hard_eval_20261130/sm_1796083510.log') if (ae / 'common_hard_eval_20261130/sm_1796083510.log').read_text().lstrip().startswith('[') else None
la = [r for r in log if r['tag'] == 'M5_claude__aero'][0] if log else None
wr(ra / 'llm_rule_summary.json', la)

# ---------- table ----------
ft = rd(A / 'final_table.json')
old = {'3d': {'sdrl_rule_rf16': ft['3d']['sdrl_rule'], 'paired_rf16': {k: ft['3d'][k]['rule'] for k in ('paired_vs_medium_pure', 'paired_vs_medium_residual')}},
       'aero': {'sdrl_nn_delivered_runtime': ft['aero']['sdrl_nn'], 'sdrl_rule_rf16_delivered_runtime': ft['aero']['sdrl_rule'],
                'paired_delivered_runtime': {k: ft['aero'][k] for k in ('paired_vs_medium_pure', 'paired_vs_medium_residual')}}}
ft['3d']['sdrl_rule'] = p3['medium_pure']['sdrl_percent']
ft['3d']['sdrl_rule_method'] = 'Opus 5.5 LLM rule extraction (claude-opus-5-5), imitating the V14 SDRL-NN on Medium only; tag 3d_r1_k3, 5 rules / 11 conditions'
ft['3d']['paired_vs_medium_pure']['rule'] = p3['medium_pure']
ft['3d']['paired_vs_medium_residual']['rule'] = p3['medium_residual']
ft['3d']['paired_rule_vs_sdrl_nn'] = p3['sdrl_nn']
ft['3d']['paired_rule_vs_rf16'] = p3['sdrl_rule_rf16']


def ap(key):
    x = dict(pp[key]); x['mcnemar_p'] = x.pop('p'); return x


ft['aero']['evaluator'] = 'paper Common Hard evaluator for SDRL-NN and SDRL-RULE; evaluate_fair for Medium; same bank sha ead4c291'
ft['aero']['sdrl_nn'] = 89.7
ft['aero']['sdrl_rule'] = 91.2
ft['aero']['sdrl_rule_method'] = 'Opus 5.5 LLM rule extraction (claude-opus-5-5), run M5_claude, imitating SDRL-NN on Medium only'
ft['aero']['paired_vs_medium_residual'] = {'nn': ap('sdrl_nn_vs_medium_residual_24M'), 'rule': ap('llm_rule_opus55_vs_medium_residual_24M')}
ft['aero']['paired_vs_medium_pure'] = {'nn': ap('sdrl_nn_vs_medium_pure_24M'), 'rule': ap('llm_rule_opus55_vs_medium_pure_24M')}
if la: ft['aero']['paired_rule_vs_sdrl_nn'] = {k: la[k] for k in la if k in ('rule_only', 'nn_only', 'sdrl_nn_success_same_cases', 'same_initial_states_as_sdrl_nn')}
ft['superseded'] = old
wr(A / 'final_table.json', ft)
print(json.dumps({'3d': p3, 'aero_llm_log': la}, indent=1))
