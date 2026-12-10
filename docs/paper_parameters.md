# Parameters of the reported MuJoCo models

This page lists the environment, training and baseline parameters of the MuJoCo 3D, MuJoCo Aero and
MuJoCo 2D (planar 1v2 car, tier D8) models reported in the paper. Each entry
names where it is implemented or stored. The PPO settings of every published checkpoint are also stored
in machine-readable form in [`paper_checkpoints.json`](paper_checkpoints.json), read directly from the
checkpoint files under [`weights/`](../weights/README.md).

The rule-extraction settings and the frozen rules are in
[`llm_rules/extraction_protocol.md`](../llm_rules/extraction_protocol.md) and
[`llm_rules/frozen_rules/`](../llm_rules/frozen_rules/README.md).

See the [release alignment record](release_alignment.md) for manuscript requirements and
the differences from these released artifacts.

## Environment settings

### MuJoCo 3D and MuJoCo Aero

The airborne MuJoCo tasks use the same scene parameters as the Gym tasks. The scenario sampler is
`reference_3d_aero/01_Pure/sns_base_env.py`; `training_v14_env/balanced_env.py` imports it.

| Parameter | Train set: expert support | Test set |
|---|---|---|
| Difficulty factor $d$ (3D) | 0.86–0.94 | 1.00–1.08 |
| Difficulty factor $d$ (Aero) | 1.05–1.15 | 1.22–1.32 |
| Initial heading offset $\lvert\psi_0\rvert$ | 10°–45° | 45°–75° |
| Interceptor forward position $p_x$ (m) | 3,000–3,800 | 3,800–4,500 |
| Goal forward position $g_x$ (m) | 7,500–8,500 | 8,500–9,500 |

| Fixed parameter | Value |
|---|---|
| Evader lateral / vertical offset (m) | [−1500, 1500] |
| Interceptor formation center offset (m) | [−400, 400] |
| Interceptor formation half-span (m) | [800, 1700] |
| Initial evader speed (m/s) | 200 |
| Initial interceptor speed (m/s) | 150 $d$ |
| Number of interceptors | 2 |
| Goal / capture radius (m) | 20 / 80 |
| Boundary radius (m) | 12,000 |
| Episode time limit (s) | 100 |
| Interceptor guidance | PN, $N = 3$ |

The selector uses a separate train-set development support; archived identifiers are documented
in [release_alignment.md](release_alignment.md).
The MuJoCo force-based 3D model exposes a 31-dimensional observation and a 37-dimensional selector
input (31 + Pure command 2 + complete Residual command 2 + difference 2). In the force-based Aero model
the episode ends at altitude ≤ 0. The MuJoCo Aero setting executes the Gym-trained Aero experts and
selector; their 38 / 44-dimensional inputs are defined in the
[Gymnasium repository](https://github.com/yang-12345-study/SDRL-1v2-Gymnasium/blob/main/docs/paper_parameters.md).

### MuJoCo 2D (planar 1v2, tier D8)

| Parameter | Train set: expert support | Test set |
|---|---|---|
| Initial heading offset limit (°) | 52.5 | 57.5 |
| Interceptor bearing (°) | 1.25–39.375 | 0–44.375 |
| Initial interceptor range (m) | 1.1–3.0 | 0.9–3.2 |

| Fixed parameter | Value |
|---|---|
| Arena size (m) | 4.2 × 4.2 |
| Nominal evader start (m) | (−1.8, −1.8) |
| Goal position (m) | (1.8, 1.8) |
| Initial-position perturbation (m) | ±0.15 |
| Evader forward / lateral speed limit (m/s) | 0.075 / 0.048 |
| Interceptor speed (m/s) | 0.05062 |
| Number of interceptors | 2 |
| Minimum interceptor separation (m) | 0.6 |
| Goal / capture radius (m) | 0.3 / 0.3 |
| Episode time limit (s) | 150 |
| Interceptor guidance | Sensor-based PN, $N = 3$ |
| Physics step / control step (s) | 0.01 / 0.05 |

The D8 task has separate expert and selector supports within the train-set role and a test set;
source identifiers remain in the alignment record. Experts observe 41
values per step and keep LSTM states; the selector stacks three 67-value high-level frames (201 inputs).
The speed limits and the 4.8 m range scale appear in the frozen rule feature `ca_m2_10s`
(`llm_rules/frozen_rules/2d_d8_policy_with_features.json`). The D8 environment itself is not
redistributed in this repository; see [`llm_rules/README.md`](../llm_rules/README.md).

## Training hyperparameters

### MuJoCo 3D

Read from the checkpoints in `weights/mujoco_3d/` (see `paper_checkpoints.json`).

| Setting | Pure RL | Residual RL | SDRL-NN |
|---|---|---|---|
| Algorithm | PPO | PPO | PPO |
| Actor / critic hidden layers | 256, 256 / 256, 256 | 256, 256 / 256, 256 | 256, 256 / 256, 256 |
| Activation | Tanh | Tanh | Tanh |
| Learning rate | 3×10⁻⁴ | 3×10⁻⁴ | 3×10⁻⁴ |
| Discount | 0.999 | 0.999 | 0.999 |
| GAE parameter | 0.95 | 0.95 | 0.99 |
| Minibatch size / epochs | 512 / 10 | 512 / 10 | 512 / 10 |
| PPO clip range | 0.2 | 0.2 | 0.2 |
| Entropy coefficient | 0.01 | 0.004 | 0.01 |
| Value-loss coefficient / max gradient norm | 0.5 / 0.5 | 0.5 / 0.5 | 0.5 / 0.5 |
| Parallel environments | 16 | 16 | 16 |
| Rollout length per worker | 2,048 | 2,048 | 256 selector decisions |
| Decision window (steps) | 1 | 1 | 5 |
| Training distribution | Train set: expert split | Train set: expert support | Train set: selector/development split |

The MuJoCo 3D selector uses the same MLP and PPO coefficients as the Gym 3D selector, with 256 decisions
per worker per rollout (the Gym selector uses 2,048). The configurations in
`training_v14_pipeline/configs/` with `workers` 16, `rollout_steps` 2048 (experts) and 256 (selector),
`batch_size` 512 and `learning_rate` 3×10⁻⁴ carry the same optimizer settings; their budgets and reward
revision are those of the shared-reward release described in [reward_change.md](reward_change.md), not
those of the published checkpoints.

### MuJoCo Aero

Same models as Gym Aero; see the
[Gymnasium parameter page](https://github.com/yang-12345-study/SDRL-1v2-Gymnasium/blob/main/docs/paper_parameters.md).

### MuJoCo 2D (planar 1v2, tier D8)

| Setting | Both experts | SDRL-NN |
|---|---|---|
| Algorithm | RecurrentPPO | PPO |
| Network | LSTM + MLP | MLP |
| MLP hidden layers | 128, 128 | 256, 256 |
| Activation | Tanh | SiLU |
| Learning rate | 3×10⁻⁴ | 1×10⁻⁴ |
| Discount $\gamma$ / $\gamma_S$ | 0.997 | 0.995 |
| GAE parameter | 0.95 | 0.95 |
| Rollout length | 240 | 1,024 |
| Minibatch size | 120 | 256 |
| Epochs per update | 10 | 5 |
| PPO clip range | 0.2 | 0.15 |
| Entropy coefficient | 0.01 | 0.01 |
| Decision window (steps) | 25 | 50 |
| Planned interaction budget | 4 M each | 3 M |
| Training split | Train set: expert split | Train set: selector split |

The experts update their behavior request every 25 control steps (1.25 s). The selector holds its choice
for two expert decisions (50 steps, 2.5 s) and permits at most two switches per episode; switching cost
$\lambda = 0.01$. Terminal rewards: +10 for arrival, −10 for capture or leaving the arena, −2 for timeout.
Expert actions are multi-discrete with `nvec` [2, 2, 3, 3]; the LSTM has 256 hidden units
(`weights/mujoco_planar_d8/expert*/model.json`).

### Environment interaction steps of the published checkpoints

Counts are underlying environment transitions summed across workers. The SDRL total is Pure + Residual +
selector; selector decisions are not counted as individual environment steps.

| Environment | Pure RL | Residual RL | SDRL-NN selector | SDRL total / comparison budget target |
|---|---:|---:|---:|---:|
| Gym 3D | 5,013,504 | 34,000,000 | 16,015,586 | 55,029,090 |
| Gym Aero | 8,000,000 | 23,000,000 | 6,050,703 | 37,050,703 |
| MuJoCo 3D | 18,022,400 | 8,028,160 | 7,007,816 | 33,058,376 |
| MuJoCo Aero | 8,000,000 | 23,000,000 | 6,050,703 | 37,050,703 |

The total column is the equal-budget comparison target; the released baseline files do not
establish completion of that target. See [release_alignment.md](release_alignment.md).

- MuJoCo 2D: Pure RL is an intermediate checkpoint; Residual RL and SDRL-NN are final checkpoints. The
  step counter stored inside these checkpoint files counts expert or selector decisions, not environment
  steps.
- MuJoCo 3D: the selector made 1,404,928 decisions (the counter stored in `weights/mujoco_3d/nn`).
- MuJoCo Aero reuses the Gym Aero experts and selector, so its counts equal the Gym Aero row.

## Baseline configurations

Physical simulation step 0.05 s. The last budget-table column is the requested equal-budget
comparison target. The released baseline weights retain their actual 48M / 24M counts;
train-only selection for those historical checkpoints has not been established.

| Method | Key settings |
|---|---|
| PN-only | Navigation constant $N = 3$; learned residual set to zero; control period 0.05 s. |
| APF | Repulsion radius 1500 m, gain 3, direction-tracking time constant 1 s; ground repulsion below 500 m in Aero. Separate tight formation: pursuer formation offsets sampled from 300–800 m instead of 800–1700 m. |
| HJI | Approximate decomposition by pursuer and horizontal/vertical plane; 121×121×48 grid, 8 s horizon, 0.1 s prediction step. |
| Pure / Residual PPO | Trained on the train-set development support. 3D: 48M-step checkpoints, hidden layers [256, 256], MuJoCo V14 with 31-dimensional observations. Aero: 24M-step checkpoints, hidden layers [459, 459], Gym with 38-dimensional observations. Batch size 512, 10 epochs, $\gamma = 0.999$, GAE $\lambda = 0.95$, clipping range 0.2; entropy coefficients 0.01 / 0.004 for Pure / Residual. Checkpoints at 48M / 24M steps have the historical selection caveat documented in [release_alignment.md](release_alignment.md). |
| Shared-Q (DQN) | Hidden layers [256, 256], learning rate 10⁻⁴, $\gamma = 0.999$, batch size 256, replay capacity 10⁵; learning starts 1000, train frequency 4, gradient steps 1, target update interval 1000. Exploration $\epsilon$ decreases from 1 to 0.05 over the first 20% of the physical-step budget. |
| MC / SV / BM | 450 train-set development episodes per environment and seed; 80% / 20% fitting / validation split by episode. Five ExtraTrees scorers, each with 32 trees, maximum depth 14, minimum leaf size 8. MC uses member 0, SV uses majority voting, BM averages scores; MC-return discount $\gamma = 0.999$. |
| Hard MoE | State-only input and discrete expert selection using PPO; actor / critic hidden layers [256, 256]. |
| HRL | Full augmented input; PPO jointly selects the expert and a duration from {1, 5, 10, 20} physical steps; actor / critic hidden layers [256, 256]. |

Common settings of the expert-selection baselines: Shared-Q, MoE and HRL are trained on the train-set development support with a
nominal budget of 5M physical steps per seed, three seeds, fixed-budget final checkpoints, over the
original frozen Gym experts and their frozen normalizers. The fixed selection window is $H = 5$
(0.25 s), except for HRL's variable duration. MoE / HRL use PPO with learning rate 3×10⁻⁴,
$\gamma = 0.999$, GAE $\lambda = 0.95$, clipping range 0.2, entropy coefficient 0.01, four parallel
environments, rollout length 512 per environment, batch size 512 and 10 epochs.

Published baseline parameters in this repository: `weights/baselines/mujoco_3d_pure_48M` and
`weights/baselines/mujoco_3d_residual_48M` (48,005,120 steps each, 16 workers × 2,048, train-set development support). The Aero
PPO baselines are in the Gymnasium repository under `weights/baselines/`.
