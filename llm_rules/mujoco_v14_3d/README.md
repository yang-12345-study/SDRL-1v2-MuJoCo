# MuJoCo V14 3D rule

The rule selector deployed on the MuJoCo V14 3D task, extracted by Claude Opus 5.5 from the recorded
choices of the V14 SDRL-NN gate and selected by closed-loop goal-reaching rate on a separate
confirmation set.

| | |
|---|---|
| Rule | `rule_3d_opus55.json`, tag `3d_r1_k3` |
| Form | decision table, 5 rules, 11 conditions |
| Features | `goal_distance_scaled`, `theta_over_pi` (raw gate columns) and `min_tgo_s`, `threat_zem`, `pn_evasion_gain`, `pure_goal_align` (feature programs carried inside the rule) |
| Input | the 34-column V14 rule feature vector named in `oldroot/inputs/3d.features.json` |
| Teacher | V14 SDRL-NN gate `task_7007816` over the two frozen Medium-selected Easy experts |
| Development and confirmation records | `llm_runs/M5_claude_v14/jobs/r1_eval_result.json` and `r1_confirm_result.json` |

Note that this is a different artifact from the Gym 3D rule in `../gym_3d_aero`: a different environment,
a different teacher, and a table rather than a tree. The two are not interchangeable.

## Self-check (numpy only, no MuJoCo, no checkpoint)

```
PYTHONPATH=.:oldroot LLM_RULE_OLD_ROOT=oldroot python verify_v14_rule.py
```

It replays the 26,089 archived Medium development states through the rule runtime and compares the rule
hash, the fixture hash, the decision hash, the complexity and the teacher agreement against
`golden_check.json`. Published values:

| | |
|---|---|
| Decisions replayed | 26,089 |
| Agreement with the V14 SDRL-NN teacher | 62.43% |
| Decision SHA-256 | `8e0ad832…64d46d3a` |

## Extraction run

| Path | What it is |
|---|---|
| `llm_runs/M5_claude_v14/jobs/r{0..3}_screen.json` + `_result.json` | the candidates submitted in each round and their screening scores |
| `llm_runs/M5_claude_v14/jobs/r{0..3}_eval.json` + `_result.json` | the full development evaluation of the shortlisted candidates, including `dev_medium_success`, `dev_switches`, the rule-only / teacher-only win counts and the diagnostic set result |
| `llm_runs/M5_claude_v14/jobs/r{0,1}_confirm.json` + `_result.json` | the confirmation runs that decided whether a candidate replaced the incumbent |
| `llm_runs/M5_claude_v14/packs/3d_dev_teacher.npz` | the archived development states and teacher labels used by the self-check and by the LLM's statistics tools |
| `llm_runs/M5_claude_v14/packs/reference.json` | the feature dictionary and physical description handed to the LLM |

`r1` is the round whose candidate was accepted and frozen as the deployed rule.

## Runtime and tooling

| File | Role |
|---|---|
| `v4lib.py` | rule evaluation: trees, tables, votes, and the feature programs carried inside a rule |
| `v2lib.py` | raw and built-in derived feature columns, the episode driver, batch running |
| `featexpr.py` | the restricted expression and program language the LLM writes features in |
| `server_eval5.py`, `v14_tools.py` | the evaluation service and the tool surface exposed to the LLM |
| `archive_llm.py` | packaging of a finished run |
| `oldroot/study.py` | binding to the V14 environment and teacher; `names()` works offline, `init_domain()` needs the teacher checkpoint and MuJoCo |
| `oldroot/inputs/3d.features.json` | the 34 rule feature column names |
| `oldroot/inputs/runtime/gate_runtime_v14.py` | the gate environment wrapper used for closed-loop runs |

Offline prediction and the self-check need only numpy. Closed-loop evaluation additionally needs MuJoCo,
the V14 training package and the teacher checkpoint `task_7007816`, which are not redistributed here.
