# LLM-extracted rule selectors (SDRL-Rule)

The deployed SDRL-Rule selectors are decision programs proposed and refined offline by an LLM from the
recorded choices of the frozen SDRL-NN selector, then selected by closed-loop goal-reaching rate on a
separate confirmation set. A rule is a small set of closed-form physical features plus a binary tree or
decision table over them; it has no learned parameters and never calls a network at inference.

This directory holds the frozen rule artifacts, their standalone runtime, the extraction logs and the
timing measurements. Random-forest distillation is **not** part of this method and is no longer in this
repository.

The extraction settings (model, prompts, data, budgets, acceptance rule) are in
[`extraction_protocol.md`](extraction_protocol.md), the exact prompts in [`prompts/`](prompts/), and the
three rules reported in the paper — Gym 3D, Gym Aero and MuJoCo 2D — with every branch, feature program
and figure in [`frozen_rules/`](frozen_rules/README.md).

```
llm_rules/
  extraction_protocol.md  extraction settings
  prompts/        system templates, physics briefs, focus roles and assembled system messages
  frozen_rules/   the three reported rules, readable trees, figures, Gym 3D / Aero candidate histories
  gym_3d_aero/    Gym 3D kinematic and Aero dynamic rules, standalone runtime, native C++ runtime, timing
  mujoco_v14_3d/  the MuJoCo V14 3D rule, its extraction run and its 2000-case Hard confirmation
  mujoco_v2d8/    the MuJoCo planar 1v2 D8 rule and its full extraction run
```

Each of the three subtrees carries an offline self-check that needs numpy only. They are three distinct
artifacts for three environments, with different teachers and different feature sets; a rule from one
does not run in another.

| Subtree | Self-check | What it replays |
|---|---|---|
| `gym_3d_aero` | `PYTHONPATH=tools:runtime python tools/verify_release.py` | 12 rules × 1,024 archived states, Python against the C++ runtime |
| `mujoco_v14_3d` | `PYTHONPATH=.:oldroot LLM_RULE_OLD_ROOT=oldroot python verify_v14_rule.py` | 26,089 archived Medium states, agreement with the V14 teacher 62.43% |
| `mujoco_v2d8` | `PYTHONPATH=.:old LLM_RULE_OLD_ROOT=old python verify_v2d8_rule.py` | 5,410 archived Medium states, agreement with the CPS-NN teacher 94.42% |

## gym_3d_aero — the 3D and Aero rules

Twelve frozen rules: one per (LLM, domain) for the six LLMs. The two marked `current_sdrl_rule` in
`rules.json` are the deployed ones reported as SDRL-Rule.

| Deployed rule | File | Form |
|---|---|---|
| 3D kinematic | `rules/M5_claude__3d.json` | tree, 5 leaves, depth 4, 3 derived features |
| Aero dynamic | `rules/M5_claude__aero.json` | tree, 8 leaves, depth 5, 7 features |

Input to a rule is the gate observation `[obs, a_pure, a_residual, a_residual - a_pure]`: 34 values in 3D
and 44 in Aero, the same layout the rules were developed on. `runtime/rule_features.json` names every
column; `docs/input_schema.md` defines them.

### Self-check (no training, no GPU, about one minute)

```
cd gym_3d_aero
python -m pip install -r requirements.txt
PYTHONPATH=tools:runtime python tools/verify_release.py
```

This verifies all published checksums, re-derives every rule's policy hash, confirms each rule matches the
`frozen/<run>/frozen.json` it came from, and replays the archived Medium fixtures through the Python
runtime, comparing against predictions recorded from the C++ runtime. Expected result:

```
{"status": "PASS", "published_files_checked": 50, "frozen_rules": 12, "native_python_decisions": 12288, "scope": "Archived Medium-state fixtures only; no closed-loop evaluation or timing rerun"}
```

It checks fixtures only; it does not re-run closed-loop evaluation or the timing benchmark.

### Contents

| Path | What it is |
|---|---|
| `rules/`, `rules.json`, `CURRENT_SDRL_RULE.json` | the 12 frozen rules; `rules.json` adds policy hashes and which two are deployed |
| `frozen/<run>/frozen.json` | the extraction run each rule was frozen from, including its Dev and confirmation counts |
| `runtime/` | `rule_runtime.py` (tree / table / vote evaluation), `featexpr.py` (feature expressions and programs), `rule_features.json` (column names) |
| `native/` | `rules_native.cpp` and a prebuilt Linux `rules_native.so`, plus `native_export.py` that generates the C++ from a rule JSON |
| `examples/` | archived Medium input fixtures and the decisions the C++ runtime produced on them |
| `tools/` | `predict_rule.py` (single-rule prediction), `verify_release.py` |
| `docs/` | input schema and one readable description per rule |
| `provenance/` | source file inventory and hashes of the archive the artifacts came from |

## mujoco_v2d8 — the MuJoCo planar 1v2 D8 rule

The deployed D8 rule is `llm_runs/V2D8_claude/frozen.json`, tag `v2d8_r0_k0`: a tree with 3 splits and
4 leaves over three features; its development and confirmation records are inside that `frozen.json`.

```
if active_expert >= 0.5:        keep M2
elif episode_time <= 0.3:       M1            # first 45 s
elif ca_m2_10s   <= 0.2:        M1            # M2 would come within 0.2 m over the next 10 s
else:                           hand over to M2
```

`ca_m2_10s` is a feature program, listed in full inside `frozen.json`: it propagates both pursuers
straight at 0.0506 m/s and the evader under M2's current command, and returns the smaller of the two
closest approaches within 10 s. `features.json`, `derived.json` and `limits.json` define the feature
dictionary and the size limits given to the LLM; `featexpr.py` evaluates the expressions.

### Extraction run

| Path | What it is |
|---|---|
| `llm_lab5.py` | the extraction harness: four rounds, four proposers per round, the tool set, the acceptance rule and the size limits |
| `run_v2d8.py` | entry point for a D8 extraction run |
| `final_test_v2d8.py` | the paired final-test driver: the frozen rule against the NN teacher on the 400 held-out test seeds (`73114000 + 100*chunk + episode`) |
| `llm_runs/V2D8_claude/v2d8/r{0..3}_candidates.json` | every candidate the LLM submitted in each round, with its offline and closed-loop scores |
| `llm_runs/V2D8_claude/v2d8/incumbent_after_round{0..3}.json` | the accepted rule after each round |
| `llm_runs/V2D8_claude/jobs/` | the screening and evaluation jobs and their results per round |
| `llm_runs/V2D8_claude/v2d8/data/*.npz` | the DAgger and critical-state batches collected during extraction |
| `llm_runs/V2D8_claude/v2d8/r{0..3}_w{0..3}_transcript.jsonl` | the complete LLM conversation of every proposer in every round |
| `const_m1_frozen.json` | the single-expert control policy the final test was run against |
| `old/` | the study and evaluation bindings the harness imports (`study.py`, `transport.py`, `protocol.json`) |

### What runs here, and what does not

Offline prediction and `verify_v2d8_rule.py` run from this checkout: `v4lib.py`, `v2lib.py`,
`featexpr.py` and the `old/` study root (`study.py`, `transport.py`, `protocol.json`) are included, and
`names('v2d8')` resolves the 67 feature names without touching MuJoCo.

`final_test_v2d8.py` is the driver of the paired final test, with the host-specific paths of the machine
it ran on replaced by environment variables (`D8_TEST_RECORDS` for the held-out outcome records,
`MUJOCO_1V2_PROJECT` in `old/study.py` for the environment root). Its logic is unchanged. It needs the D8
environment itself: `study.init_domain` prepends the MuJoCo 1v2 tiers project to `sys.path` and loads the
frozen gate checkpoint, neither of which is redistributed here, so the paired test can be re-run only
once that environment is available.

## Scope of this directory

Published here: the frozen rules, their feature definitions, the runtimes that execute them, the
extraction harness, and the complete record of each extraction run — candidates, incumbents, job
records, conversations, and the development states with their teacher labels.

Not published here: closed-loop evaluation results, latency measurements, the Hard-set confirmation runs
and the per-episode final-test records. Performance figures are the ones reported in the paper. Each
offline self-check compares against hashes recorded in this directory, not against any reported rate.
