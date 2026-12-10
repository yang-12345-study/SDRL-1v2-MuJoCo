# Manuscript protocol and released artifacts

This page distinguishes the manuscript specification supplied for alignment from the executable
artifacts currently available. Documentation terminology cannot change a checkpoint's input shape,
training history, or the number of recorded confirmation cases.

## Train set and test set

The public overview groups optimization, development and rule confirmation under **train set**,
and final evaluation under **test set**. This groups their purposes; it does not assert identical
sampling distributions for the experts, selector and rule extraction.

The archived identifiers are retained so the published files remain usable: `easy` identifies the
historical expert training support, `medium` the selector/development support, and `hard` the final
evaluation support. Planar D8 uses `train`, `mid`, and `test` for those roles. Case-bank filenames and
configuration values retain these source names. The overview tables show expert train-set and
test-set ranges; they do not describe the selector's different training support as identical.

## Rule data sizes

The requested manuscript protocol specifies **1,000 initial states per environment for the rule
training set and a separate 1,000 for confirmation**, both drawn from the train-set distribution.
Those are protocol requirements, not counts established by the bundled extraction runs.

The archived extraction protocol uses 512 teacher episodes for its initial state dataset,
50 screening cases, 150 development cases and 150 confirmation cases. Development and confirmation
are separately seeded and reused across rounds. Initial state rows and episode counts are different
quantities. No 1,000-case confirmation rerun or corresponding selection record has been supplied.
Do not describe the existing frozen rules as selected using 1,000 confirmation cases.

## Selector input

The manuscript specification supplied for alignment augments the physical observation with the
two experts' complete commands and their difference, value estimates and their difference,
the previous selection encoding, dwell duration and switching rate. Schematically:

```math
x_t^{\mathrm{manuscript}} =
[o_t, a_P, a_R, a_R-a_P, V_P, V_R, V_R-V_P,
 e_{t-1}, \tau_t, \rho_t].
```

The released airborne selectors instead implement

```math
x_t^{\mathrm{release}} = [o_t, a_P, a_R, a_R-a_P].
```

They expect 34 inputs for Gym 3D, 44 for Gym Aero, and 37 for MuJoCo 3D. Their first network layers,
normalization arrays and runtimes do not contain value or switching-history channels. The 201-input
planar D8 selector is a separate three-frame interface. Adding channels to documentation or padding
the inputs would not reproduce the manuscript design; implementing it requires an explicit runtime
change, retraining and validation of the corresponding selectors and extracted rules.

## Interaction budgets

| Environment | Pure RL | Residual RL | SDRL-NN selector | SDRL total / comparison budget target |
|---|---:|---:|---:|---:|
| Gym 3D | 5,013,504 | 34,000,000 | 16,015,586 | 55,029,090 |
| Gym Aero | 8,000,000 | 23,000,000 | 6,050,703 | 37,050,703 |
| MuJoCo 3D | 18,022,400 | 8,028,160 | 7,007,816 | 33,058,376 |
| MuJoCo Aero | 8,000,000 | 23,000,000 | 6,050,703 | 37,050,703 |

The total column supplies the equal-budget comparison target. The archived Aero single-policy
baselines contain 24,002,560 (Pure) and 24,018,944 (Residual) environment transitions. The archived
3D single-policy baselines contain 48,005,120 transitions each and use MuJoCo V14 with 31 inputs.
They are not evidence of equal-budget Gym 3D or Aero retraining to the totals above. The original
checkpoint files and machine-readable manifests retain their actual counts and training support.

## Checkpoint selection and evaluation independence

The manuscript protocol requires selecting checkpoints within the train set and keeping the test
set out of all model and rule selection. The current shared-reward training runners have their
own development/final-checkpoint rules; those do not establish the provenance of historical models.

Earlier release documentation reports inspecting Hard performance curves when selecting the
archived 48M / 24M baseline checkpoints. This historical statement has not been superseded by
training-only selection logs. Those baselines therefore must not be described as independently
selected without test feedback. A compliant comparison requires a train-only selection record,
the specified budgets and a fresh held-out evaluation after freezing the models and rules.

Learning rates and discount factors remain the values read from the released checkpoints.

## Evidence locations

- Input shape and parameters: `weights/mujoco_3d/nn/model.json`, `weights/mujoco_3d/nn/weights.npz`, `training_v14_pipeline/runtime.py`.
- Recorded PPO settings and counters: [paper_checkpoints.json](paper_checkpoints.json).
- Original 3D baseline training counters: `weights/baselines/mujoco_3d_pure_48M/manifest.json` and `weights/baselines/mujoco_3d_residual_48M/manifest.json`.
- Archived rule selection protocol: [extraction_protocol.md](../llm_rules/extraction_protocol.md); original jobs and frozen records under `llm_rules/`.
