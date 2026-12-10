"""Final test of the frozen LLM rule on the ORIGINAL 1v2 D8 held-out test seeds (server side).

Same 400 test cases as the original table (TEST_SEED 73114000 + 100*chunk + episode, scenario 'test', 4 x 100),
evaluated for CPS-NN (teacher, deterministic) and the frozen rule, paired. Also checks CPS-NN against the original
hb record of those seeds.

STUDY_SCENARIO=test LLM_RULE_OLD_ROOT=<server>/old python final_test_v2d8.py --frozen frozen.json --out test_result.json
"""
import argparse, concurrent.futures, json, multiprocessing, os, sys
from pathlib import Path
import numpy as np

TEST_SEED = 73114000
sys.path.insert(0, os.environ['LLM_RULE_OLD_ROOT']); sys.path.insert(0, str(Path(__file__).resolve().parent))
HB = Path(os.environ.get('D8_TEST_RECORDS', Path(__file__).resolve().parent / 'bank'))


def init():
    import study as S
    S.init_worker(); S.init_domain('v2d8')


def run(job):
    """One job = one chunk of seeds. mode 'chunk': the 100 episodes of a chunk run in order in ONE env, exactly like the
    original evalcore test (env state carries over between episodes); mode 'fresh': a new env per episode."""
    import study as S
    import v4lib as L
    assert S.task()['scenario'] == 'test'
    pol = job['policy']; out = []; env = None
    for i, seed in job['cases']:
        if env is None or job['mode'] == 'fresh':
            env = S.GateEnv({})
        x, _ = env.reset(options={'case_id': i, 'scenario_seed': seed}); n = agree = 0
        while True:
            lab, _ = S.teacher_choice(x)
            a = lab if pol is None else int(L.predict(pol, x, 'v2d8')[0])
            agree += int(a == lab); n += 1
            x, _, te, tr, info = env.step(a)
            if te or tr:
                break
        r = info['episode_record']
        out.append(dict(name=job['name'], seed=seed, outcome=r['outcome'], success=r['success'], switches=r['switches'],
                        m2_share=r['m2_share'], decisions=n, agree=agree, initial_sha256=r['initial_sha256']))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--frozen', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=40); ap.add_argument('--mode', choices=['chunk', 'fresh'], default='chunk')
    a = ap.parse_args()
    assert os.environ.get('STUDY_SCENARIO') == 'test'
    fz = json.loads(Path(a.frozen).read_text()); pol = fz['final']['v2d8']['policy']
    seeds = [TEST_SEED + 100 * c + e for c in range(4) for e in range(100)]
    if a.mode == 'chunk':   # 4 sequential chunks of 100, as in the original test
        parts = [[(100 * c + e, TEST_SEED + 100 * c + e) for e in range(100)] for c in range(4)]
    else:
        parts = [[(i, s)] for i, s in enumerate(seeds)]
    jobs = [dict(name=n, policy=p, cases=c, mode=a.mode) for n, p in (('nn', None), ('rule', pol)) for c in parts]
    with concurrent.futures.ProcessPoolExecutor(min(a.workers, len(jobs)), mp_context=multiprocessing.get_context('spawn'),
                                                initializer=init) as ex:
        rows = [r for part in ex.map(run, jobs) for r in part]
    out = {'frozen_tag': fz['final']['v2d8']['tag'], 'mode': a.mode, 'policy': pol}
    by = {n: {r['seed']: r for r in rows if r['name'] == n} for n in ('nn', 'rule')}
    for n in ('nn', 'rule'):
        rs = list(by[n].values())
        out[n] = dict(n=len(rs), success=sum(r['success'] for r in rs), success_percent=round(100 * np.mean([r['success'] for r in rs]), 2),
                      outcomes={o: sum(r['outcome'] == o for r in rs) for o in ('goal', 'caught', 'oob', 'timeout')},
                      mean_switches=float(np.mean([r['switches'] for r in rs])), mean_m2_share=float(np.mean([r['m2_share'] for r in rs])),
                      choice_agreement_with_nn=float(sum(r['agree'] for r in rs) / sum(r['decisions'] for r in rs)))
    assert all(by['nn'][s]['initial_sha256'] == by['rule'][s]['initial_sha256'] for s in seeds)
    b = sum(by['nn'][s]['success'] and not by['rule'][s]['success'] for s in seeds)
    c = sum(by['rule'][s]['success'] and not by['nn'][s]['success'] for s in seeds)
    from math import comb
    k = b + c; p = min(1.0, 2 * sum(comb(k, i) for i in range(min(b, c) + 1)) / 2 ** k) if k else 1.0
    out['paired'] = dict(nn_only=b, rule_only=c, both=sum(by['nn'][s]['success'] and by['rule'][s]['success'] for s in seeds),
                         mcnemar_exact_p=p)
    hb = {}
    for ch in range(4):
        for r in json.loads((HB / f'cps_D8_chunk{ch}.json').read_text())['episodes_detail']:
            hb[r['seed']] = r['outcome']
    out['nn_vs_original_hb_record'] = dict(same_outcome=sum(hb[s] == by['nn'][s]['outcome'] for s in seeds), n=len(seeds),
                                          hb_success=sum(v == 'goal' for v in hb.values()))
    Path(a.out).write_text(json.dumps(dict(out, rows=rows), indent=1)); print(json.dumps({k: v for k, v in out.items() if k != 'policy'}))


if __name__ == '__main__':
    main()
