# Paper protocol and published checkpoints

## Train set and test set

The paper uses a **train set** and a held-out **test set**. The train set is used for expert and selector training and rule development; the test set is used for final evaluation.

## Rule confirmation

Under the paper protocol, each environment uses a separate confirmation set of **1,000 initial states**, sampled independently from the train-set distribution.

The bundled historical extraction records use 50 screening, 150 development and 150 confirmation cases.
Those archived counts are separate from the paper protocol; no new 1,000-case confirmation run is included in this documentation update.

## Selector input

The selector input concatenates the current observation, the two experts' complete candidate commands, and their difference:

```math
x_t = [o_t, a_P, a_R, a_R-a_P].
```

Its dimension is 34 for Gym 3D and 44 for Gym Aero.

MuJoCo 3D uses the same observation/action construction with 37 inputs. Planar D8 uses a separate 201-input, three-frame interface.

## Interaction budgets

| Environment | Pure RL | Residual RL | SDRL-NN selector | Independent baseline training budget required by the paper |
|---|---:|---:|---:|---:|
| Gym 3D | 5,013,504 | 34,000,000 | 16,015,586 | 55,029,090 |
| Gym Aero | 8,000,000 | 23,000,000 | 6,050,703 | 37,050,703 |
| MuJoCo 3D | 18,022,400 | 8,028,160 | 7,007,816 | 33,058,376 |
| MuJoCo Aero | 8,000,000 | 23,000,000 | 6,050,703 | 37,050,703 |

| Published checkpoint | Actual published checkpoint steps |
|---|---:|
| Aero Pure PPO (`aero_pure_24M`) | 24,002,560 |
| Aero Residual PPO (`aero_residual_24M`) | 24,018,944 |
| `mujoco_3d_pure_48M` | 48,005,120 |
| `mujoco_3d_residual_48M` | 48,005,120 |

The paper's independent-baseline budget equals the two experts' steps plus the selector's steps.
The actual-checkpoint column records the released files' counters; it does not claim that those files meet the required budget.

## Checkpoint selection

Under the paper protocol, checkpoints and candidate rules are selected using only the train set. The test set is reserved for final evaluation after models and rules are frozen.

This section states the paper protocol; it does not establish the selection history of archived checkpoints.
Original run metadata and checkpoint files are retained unchanged.

## Published model settings

- [Checkpoint settings and actual counters](paper_checkpoints.json).
- [Environment and model parameters](paper_parameters.md).

## Archived training supports

The machine-readable checkpoint metadata retains the original sampling supports: experts use `easy`, airborne selectors use `medium`, and final evaluation uses `hard`. Planar D8 uses `train`, `mid` and `test`. These archived supports are not identical distributions; grouping them by train/test role does not change the original runs.
