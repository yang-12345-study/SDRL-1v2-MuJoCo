# SDRL LLM-Extracted Rules

Frozen high-level expert-selection rules for the 1v2 reach–avoid tasks in 3D kinematics and Aero
dynamics: **12 frozen policies from six archived LLM runs**, with every custom feature formula, the exact
thresholds and the original frozen files. This directory publishes the rules and the code that runs them.
Evaluation and timing results are not published here; the numbers reported in the paper are the ones to
cite.

## Current paper rules

The designated SDRL-Rule is **Claude Opus 5.5**, with independently frozen 3D and Aero policies:

- [3D full rule and formulas](docs/rules/M5_claude__3d.md): `3d_r3_k0`, 4 splits, 5 leaves.
- [Aero full rule and formulas](docs/rules/M5_claude__aero.md): `aero_r1_k1`, 7 splits, 8 leaves.

`current_sdrl_rule: true` marks these two entries in [rules.json](rules.json). Original policy and
frozen-file SHA-256 identities are preserved. The files were copied from the designated paper archive; no
thresholds were refitted and no training or LLM API calls were made for this release.

## Rule gallery

| Archived model label | Domain | Current paper rule | Structure | Readable rule |
|---|---|---|---|---|
| Claude Opus 5.5 | 3d | **Yes** | tree | [Full rule](docs/rules/M5_claude__3d.md) |
| Claude Opus 5.5 | aero | **Yes** | tree | [Full rule](docs/rules/M5_claude__aero.md) |
| Claude Fable 5 | 3d | No | tree | [Full rule](docs/rules/M5_fable_5__3d.md) |
| Claude Fable 5 | aero | No | tree | [Full rule](docs/rules/M5_fable_5__aero.md) |
| GPT-6.1 | 3d | No | tree | [Full rule](docs/rules/M5_gpt_6_1__3d.md) |
| GPT-6.1 | aero | No | table | [Full rule](docs/rules/M5_gpt_6_1__aero.md) |
| GPT-6 | 3d | No | table | [Full rule](docs/rules/M5_gpt_6__3d.md) |
| GPT-6 | aero | No | tree | [Full rule](docs/rules/M5_gpt_6__aero.md) |
| GPT-5.6 | 3d | No | table | [Full rule](docs/rules/M5_gpt_5_6__3d.md) |
| GPT-5.6 | aero | No | tree | [Full rule](docs/rules/M5_gpt_5_6__aero.md) |
| DeepSeek-v4.1-flash | 3d | No | tree | [Full rule](docs/rules/M5_deepseek__3d.md) |
| DeepSeek-v4.1-flash | aero | No | table | [Full rule](docs/rules/M5_deepseek__aero.md) |

Each rule's own development and confirmation counts, its selected tag and its complexity are recorded in
the `frozen/<run>/frozen.json` it was frozen from.

## Execution

- [Input schema](docs/input_schema.md): input order, action IDs and numeric behavior.
- [Python runtime](runtime/rule_runtime.py) and [feature expression evaluator](runtime/featexpr.py).
- [Linux native source](native/rules_native.cpp) and [archived binary](native/rules_native.so).

Action **0 = Pure**, **1 = Residual**. The selector itself requires no neural network, no fitting, no
online LLM, and no API key. Its input still includes two expert candidate actions, so the complete
controller still requires the experts or equivalent action providers. This directory does not include a
simulator or the full extraction workbench.

## Try a frozen rule

```bash
python -m pip install -r requirements.txt
python tools/predict_rule.py --rule M5_claude__3d --input examples/3d_inputs.npy --limit 10
python tools/verify_release.py
```

Input examples are archived real Medium-state feature vectors, not newly generated simulations. The
reference tree router expects one state at a time; the CLI loops over rows. The shipped `.so` is a Linux
artifact and is not a Windows DLL. Recompile the supplied C++ source for other systems if needed.

```bash
g++ -O3 -std=c++17 -shared -fPIC native/rules_native.cpp -o native/rules_native.so
```

`tools/verify_release.py` checks every published checksum, re-derives each rule's policy hash against the
frozen file it came from, and replays 1,024 archived Medium states per rule through the Python runtime,
comparing against the decisions recorded from the C++ runtime. That is sampled implementation parity
across all 12 rules, not proof for all possible inputs.

## Scope

Model names are the experiment archive's display labels, not a substitute for provider API-version
records. Expert weights, closed-loop evaluation results, latency measurements, private conversations, API
configuration, scheduler logs and intermediate rollout shards are outside this release.

## Repository contents

```text
rules.json                 All 12 exact frozen policy entries
rules/                     One JSON entry per rule
frozen/                    Six original frozen.json files
docs/rules/                Complete trees/tables and formula programs
docs/input_schema.md       Input order, action IDs and numeric behavior
runtime/                   NumPy reference interpreter
native/                    C++ implementation and Linux binary
examples/                  Archived 3D and Aero input vectors
tools/                     Prediction and integrity-check helpers
provenance/                Source identities and imported-file hashes
SHA256SUMS                 Published-file checksums
```

## Related repositories

- [Gym comparison videos](https://github.com/yang-12345-study/SDRL-Gym-Comparison-Videos)
- [MuJoCo and real-robot videos](https://github.com/yang-12345-study/SDRL-MuJoCo-RealRobot-Videos)
- [SDRL Gymnasium](https://github.com/yang-12345-study/SDRL-1v2-Gymnasium)
- [SDRL MuJoCo](https://github.com/yang-12345-study/SDRL-1v2-MuJoCo)
