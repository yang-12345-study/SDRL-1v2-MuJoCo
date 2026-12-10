# SDRL 1-vs-2: MuJoCo

**[Project website: videos, trajectories, model parameters and LLM rules](https://yang-12345-study.github.io/SDRL-MuJoCo-RealRobot-Videos/)**

MuJoCo environments, training code, published model parameters and the LLM-extracted rule selectors of
SDRL for 1-vs-2 reach-avoid tasks. An evader must reach a goal while two pursuers try to capture it. SDRL
combines two frozen low-level experts with a high-level selector:

- **Pure RL** (`expert0`): a PPO policy that outputs the complete control command.
- **Residual RL** (`expert1`): a PPO policy whose output is combined once with a proportional-navigation
  (PN) or base-guidance command.
- **SDRL-NN** (`nn`): a PPO selector that picks one of the two experts at fixed decision times.
- **SDRL-Rule**: a small decision tree over closed-form physical features, extracted offline by an LLM from
  SDRL-NN's choices. It replaces SDRL-NN at run time, has no learned parameters and makes no LLM call.

Settings covered: **MuJoCo 3D** (force-based kinematic aircraft), **MuJoCo Aero** (runs the Gym-trained
Aero models inside MuJoCo) and **MuJoCo 2D** (planar 1v2 cars, tier D8). This repository also holds the
rule-extraction records and frozen rules for the Gym 3D and Gym Aero tasks.

This repository publishes parameters, settings and extraction records only; it contains no evaluation
results.

The [manuscript protocol and release alignment record](docs/release_alignment.md) distinguishes
train/test roles, the requested 1,000-case rule sets and extended selector inputs from the
actual archived runs and checkpoints. It also records the baseline-selection limitation.

## What is in this repository

| Path | Content |
|---|---|
| [`weights/`](weights/README.md) | Parameters of the reported models: experts and SDRL-NN for MuJoCo 3D and MuJoCo 2D, and the two 48M-step MuJoCo 3D PPO baselines. Each model as plain numpy arrays (`weights.npz` + `model.json`) and as the original training checkpoint. |
| [`docs/paper_parameters.md`](docs/paper_parameters.md) | All settings of the reported models: scene ranges (airborne and planar), observation sizes, PPO settings, interaction steps, baseline configurations. |
| [`docs/paper_checkpoints.json`](docs/paper_checkpoints.json) | The PPO settings and interaction counts of every published checkpoint, read from the checkpoint files. |
| [`llm_rules/`](llm_rules/README.md) | Everything about SDRL-Rule: extraction settings, prompts, the three reported rules, runtimes, offline self-checks and the complete extraction records. |
| [`llm_rules/extraction_protocol.md`](llm_rules/extraction_protocol.md) | LLM, prompt structure, data, candidate budgets, size limits, ranking and acceptance rule. |
| [`llm_rules/prompts/`](llm_rules/prompts/) | The exact prompts: task templates, physics briefs, focus roles, assembled system messages. |
| [`llm_rules/frozen_rules/`](llm_rules/frozen_rules/README.md) | The Gym 3D, Gym Aero and MuJoCo 2D rules: tree, every feature formula, figure, candidate history. |
| `training_v14_env/` | MuJoCo 3D / Aero environment (`balanced_env.py`), environment checks. |
| `training_v14_pipeline/` | Training (`train.py`), evaluation interface (`evaluate.py`), runtime, configurations. |
| `reference_3d_aero/` | Archived Gym reference sources; supplies the scenario sampler used by the MuJoCo environment. |
| `scripts/`, `tests/` | Expert registration, short training check, reward tests. |
| `docs/` | Reward change of the code release, original source hashes, validation record. The last two describe the original V14 snapshot and still list `distill.py`, a random-forest distillation stage that is not part of the method and has been removed from this repository. |

## Reported models at a glance

| Model | Directory | Input | Output | Hidden layers | Training data | Environment steps |
|---|---|---:|---|---|---|---:|
| MuJoCo 3D Pure RL | `weights/mujoco_3d/expert0` | 31 | 2 continuous | 256, 256 | Train set: expert split | 18,022,400 |
| MuJoCo 3D Residual RL | `weights/mujoco_3d/expert1` | 31 | 2 continuous (residual) | 256, 256 | Train set: expert split | 8,028,160 |
| MuJoCo 3D SDRL-NN | `weights/mujoco_3d/nn` | 37 | 1 of 2 experts | 256, 256 | Train set: selector/development split | 7,007,816 |
| MuJoCo 2D Pure RL | `weights/mujoco_planar_d8/expert0` | 41 | multi-discrete [2, 2, 3, 3] | LSTM 256 + 128, 128 | Train set: expert split | 3,005,092 |
| MuJoCo 2D Residual RL | `weights/mujoco_planar_d8/expert1` | 41 | multi-discrete [2, 2, 3, 3] | LSTM 256 + 128, 128 | Train set: expert split | 4,005,901 |
| MuJoCo 2D SDRL-NN | `weights/mujoco_planar_d8/nn` | 201 (3 × 67) | 1 of 2 experts | 256, 256 (SiLU) | Train set: selector split | 3,000,043 |
| MuJoCo 3D Pure PPO baseline | `weights/baselines/mujoco_3d_pure_48M` | 31 | 2 continuous | 256, 256 | Train set: selector/development split | 48,005,120 |
| MuJoCo 3D Residual PPO baseline | `weights/baselines/mujoco_3d_residual_48M` | 31 | 2 continuous (residual) | 256, 256 | Train set: selector/development split | 48,005,120 |

MuJoCo Aero uses the Gym Aero experts and selector; their parameters are published once, in the
[Gymnasium repository](https://github.com/yang-12345-study/SDRL-1v2-Gymnasium) under `weights/gym_aero/`.

### Interaction budget and comparison target

| Environment | Pure RL | Residual RL | SDRL-NN selector | SDRL total / comparison budget target |
|---|---:|---:|---:|---:|
| Gym 3D | 5,013,504 | 34,000,000 | 16,015,586 | 55,029,090 |
| Gym Aero | 8,000,000 | 23,000,000 | 6,050,703 | 37,050,703 |
| MuJoCo 3D | 18,022,400 | 8,028,160 | 7,007,816 | 33,058,376 |
| MuJoCo Aero | 8,000,000 | 23,000,000 | 6,050,703 | 37,050,703 |

The first three columns are recorded environment interactions for the released SDRL components.
The last column is their sum and the requested equal-budget target for comparison methods.
It does not relabel the released 48M / 24M baseline checkpoints as runs trained to that target;
their actual counts and backend remain in the checkpoint manifests and the
[release alignment record](docs/release_alignment.md).

Planar D8 records remain 3,005,092 / 4,005,901 / 3,000,043 steps for the two experts
and selector (10,011,036 total).

Counts are underlying environment transitions summed over workers; the SDRL total is the sum of the three
columns. Selector decisions are not counted as environment steps. The MuJoCo 2D Pure RL model is an
intermediate checkpoint; all others are final checkpoints. SDRL-Rule reuses the frozen experts and adds
no reinforcement-learning steps.

### Main settings

| Item | MuJoCo 3D | MuJoCo 2D (D8) |
|---|---|---|
| Scene | separate train-set supports and a test set as in Gym; goal radius 20 m, capture 80 m, boundary 12 km, 100 s limit, 2 PN interceptors ($N = 3$) | 4.2 × 4.2 m arena, start (−1.8, −1.8), goal (1.8, 1.8), goal / capture radius 0.3 m, 150 s limit, 2 sensor-based PN interceptors at 0.05062 m/s |
| Control step | 0.05 s | 0.05 s (physics 0.01 s) |
| Expert PPO | γ 0.999, GAE 0.95, 16 workers × 2,048, batch 512, 10 epochs, clip 0.2, lr 3×10⁻⁴, entropy 0.01 (Pure) / 0.004 (Residual) | RecurrentPPO, γ 0.997, GAE 0.95, rollout 240, batch 120, 10 epochs, clip 0.2, lr 3×10⁻⁴, entropy 0.01 |
| Selector PPO | γ 0.999, GAE 0.99, 16 workers × 256 decisions, batch 512, 10 epochs, clip 0.2, lr 3×10⁻⁴, entropy 0.01 | γ 0.995, GAE 0.95, rollout 1,024, batch 256, 5 epochs, clip 0.15, lr 1×10⁻⁴, entropy 0.01 |
| Selector timing | every 5 physical steps (0.25 s) | holds each choice for 2 expert decisions (50 steps, 2.5 s), at most 2 switches, switching cost 0.01 |

Full tables, including the 2D train / test ranges and all baseline configurations (PN-only, APF, HJI,
PPO, Shared-Q, MC / SV / BM, Hard MoE, HRL), are in [`docs/paper_parameters.md`](docs/paper_parameters.md).

### Published checkpoints and the shipped training configurations

The training code and the configurations in `training_v14_pipeline/configs/` are the **shared-reward code
release**: both experts use the V14 Pure reward ([docs/reward_change.md](docs/reward_change.md)) and the
budgets are the original V14 budgets. The published checkpoints keep the training identity they were
produced with — the Residual experts among them were trained under the earlier reward — so retraining with
these configurations produces new checkpoints, not the published ones. The settings of the published
checkpoints are in [`docs/paper_parameters.md`](docs/paper_parameters.md) and
[`docs/paper_checkpoints.json`](docs/paper_checkpoints.json).

## SDRL-Rule: the extracted rule selectors

The rules were proposed and refined by `claude-opus-5-5` over four rounds with four proposers per round,
from the recorded choices of the frozen SDRL-NN, using train-set development scenarios only, and selected by
closed-loop goal reaching on separate development and confirmation sets.

| Rule | Frozen tag | Size | Features | File |
|---|---|---|---|---|
| Gym 3D | `3d_r3_k0` | 4 splits, 5 leaves, depth 4 | `tgo_min`, `dmiss_lag_sat`, `arb_score` | [`3d_policy_with_features.json`](llm_rules/frozen_rules/3d_policy_with_features.json) |
| Gym Aero | `aero_r1_k1` | 7 splits, 8 leaves, depth 5 | predicted altitude, threat time, escape score, lateral position, heading error, Pure pitch command, goal distance | [`aero_policy_with_features.json`](llm_rules/frozen_rules/aero_policy_with_features.json) |
| MuJoCo 2D | `v2d8_r0_k0` | 3 splits, 4 leaves, depth 3 | active expert, episode time, predicted closest approach `ca_m2_10s` | [`2d_d8_policy_with_features.json`](llm_rules/frozen_rules/2d_d8_policy_with_features.json) |

Figures, readable trees and every feature formula: [`llm_rules/frozen_rules/`](llm_rules/frozen_rules/README.md).
Extraction settings and prompts: [`llm_rules/extraction_protocol.md`](llm_rules/extraction_protocol.md),
[`llm_rules/prompts/`](llm_rules/prompts/). `llm_rules/` additionally holds a separate MuJoCo V14 3D rule
(a 5-row decision table with 11 conditions), the Gym 3D / Aero rules produced by the same procedure with
six LLMs, the standalone Python and C++ runtimes, and the complete extraction runs (candidates per round,
incumbents, job records, LLM conversations, DAgger and critical-state batches).

Offline self-checks (numpy only, no training or GPU):

```
cd llm_rules/gym_3d_aero   && PYTHONPATH=tools:runtime python tools/verify_release.py
cd llm_rules/mujoco_v14_3d && PYTHONPATH=.:oldroot LLM_RULE_OLD_ROOT=oldroot python verify_v14_rule.py
cd llm_rules/mujoco_v2d8   && PYTHONPATH=.:old     LLM_RULE_OLD_ROOT=old     python verify_v2d8_rule.py
```

They replay archived train-set development states against recorded hashes and decisions; they do not run closed-loop
evaluation.

## Using the published parameters

Each directory under `weights/` contains `weights.npz` + `model.json` (layer weights, biases,
normalization statistics, layer sizes, activations; enough to run the policy with numpy alone) and the
untouched Stable-Baselines3 checkpoint (`original_model.zip`, plus `original_vecnormalize.pkl` where the
model normalizes its input). Selector output 0 selects `expert0` (Pure RL), output 1 selects `expert1`
(Residual RL). The rule selectors need the two experts, whose candidate commands are part of their input,
but no selector network. `weights/SHA256SUMS` covers every file.

## Install and verify

Use Python 3.11 on Linux (the verified training platform). Run commands from the repository root.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python training_v14_env/checks.py
python scripts/smoke_train.py --output outputs/release_smoke
```

MuJoCo builds the scene from inline MJCF; no external XML file or display server is required. The
bundled `reference_3d_aero` sources supply the scenario sampler. Paths resolve relative to the repository.

## Training pipeline (shared-reward release)

### Train Pure and Residual

```bash
python training_v14_pipeline/train.py --config training_v14_pipeline/configs/3d_pure_easy.json --output outputs/3d_pure_easy
python training_v14_pipeline/train.py --config training_v14_pipeline/configs/3d_residual_easy.json --output outputs/3d_residual_easy
```

Replace `3d` with `aero` for Aero; expert-support and development-support configurations are provided for both roles. Output
directories must be new. Checkpoints include PPO optimizer state, VecNormalize, RNG snapshots, source
hashes and reward identity. Each run selects its checkpoint by independent development success, then
mean raw return, then the earlier checkpoint, and records it in `selected_checkpoint.json`; Hard is not
used for this selection.

### Freeze experts and train the selector

```bash
python scripts/register_expert.py --checkpoint outputs/3d_pure_easy/checkpoints/SELECTED_TASK --domain 3d --method pure --output assets/3d/experts/pure
python scripts/register_expert.py --checkpoint outputs/3d_residual_easy/checkpoints/SELECTED_TASK --domain 3d --method residual --output assets/3d/experts/residual
python training_v14_pipeline/train.py --config training_v14_pipeline/configs/gym_3d_nn_h5_s0.json --output outputs/3d_sdrl_s0
```

`SELECTED_TASK` is a placeholder for the directory named in `selected_checkpoint.json`. Both experts must
come from this shared-reward revision; the selector trainer rejects other reward identities. Expert
inference uses frozen normalizers; the selector learns its own. Candidate Residual commands already
contain PN, so PN is applied once. The selector trains on the train-set development support over experts frozen on the expert support with a decision
period of 5 steps; the original neutral selector reward is kept, with `success` and `hybrid` as options.

### Evaluation interface

`training_v14_pipeline/evaluate.py` provides `evaluate(...)` and `compare(...)` for paired cases over
Pure, Residual and the NN selector. Point them at your own run or at the parameters under `weights/`.

## Related repositories

- [SDRL-1v2-Gymnasium](https://github.com/yang-12345-study/SDRL-1v2-Gymnasium): Gym 3D and Gym Aero
  environments, training code and model parameters, including the Aero models used by MuJoCo Aero.
- [SDRL-MuJoCo-RealRobot-Videos](https://github.com/yang-12345-study/SDRL-MuJoCo-RealRobot-Videos):
  MuJoCo 2D and physical-robot videos, and the robot implementation of the MuJoCo 2D controllers.
