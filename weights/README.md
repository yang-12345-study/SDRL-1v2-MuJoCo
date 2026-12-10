# Frozen policy parameters

The policy parameters of the controllers evaluated in MuJoCo. Each setting has the two frozen experts
and the neural selector that chooses between them.

The Aero dynamic setting runs the Gym-trained Aero experts and selector in MuJoCo, so its parameters are
not duplicated here: they are in the
[Gymnasium repository](https://github.com/yang-12345-study/SDRL-1v2-Gymnasium) under `weights/gym_aero/`.

| Directory | Role | Observation | Action | Hidden layers |
|---|---|---:|---|---|
| `mujoco_3d/expert0` | Pure RL expert, 3D kinematic | 31 | continuous, 2 | 256, 256 |
| `mujoco_3d/expert1` | Residual RL expert, 3D kinematic | 31 | continuous, 2 | 256, 256 |
| `mujoco_3d/nn` | SDRL-NN selector, 3D kinematic | 37 | 1 of 2 experts | 256, 256 |
| `mujoco_planar_d8/expert0` | M1 expert, planar 1v2 car, tier D8 | 41 per frame | multi-discrete | 128, 128 |
| `mujoco_planar_d8/expert1` | M2 expert, planar 1v2 car, tier D8 | 41 per frame | multi-discrete | 128, 128 |
| `mujoco_planar_d8/nn` | SDRL-NN selector, planar D8 | 201 (3 frames) | 1 of 2 experts | 256, 256 |
| `baselines/mujoco_3d_pure_48M` | single-policy Pure RL control, 48,005,120 steps | 31 | continuous, 2 | 256, 256 |
| `baselines/mujoco_3d_residual_48M` | single-policy Residual RL control, 48,005,120 steps | 31 | continuous, 2 | 256, 256 |

## Files in each directory

| File | What it is |
|---|---|
| `weights.npz` | the layer weights and biases as plain arrays, plus the observation normalization statistics |
| `model.json` | layer sizes, activations, action type, whether observations are normalized, the SHA-256 of the training artifact the export came from, and the SHA-256 of `weights.npz` |
| `original_model.zip` | the training checkpoint as saved by the training run |
| `original_vecnormalize.pkl` | the observation normalizer as saved by the training run |
| `manifest.json` | for the baselines: the training band, reward profile and interaction count of the checkpoint |

`weights.npz` plus `model.json` are enough to run a policy from numpy alone: apply the normalization,
then the dense layers with the listed activations. The `.zip` and `.pkl` files are the untouched training
artifacts for anyone who prefers to load them with the original training library.

The selectors are discrete: output 0 selects `expert0`, output 1 selects `expert1`. The 3D selector makes
a selection once every five physical steps; the planar D8 selector holds each selection for two expert
decisions (50 control steps, 2.5 s), with at most two switches per episode. The PPO settings and
interaction counts of every checkpoint are in [`docs/paper_checkpoints.json`](../docs/paper_checkpoints.json)
and [`docs/paper_parameters.md`](../docs/paper_parameters.md).

`SHA256SUMS` covers every file here. The paper's rule-based selector needs none of these selectors; it
still needs the two experts, whose candidate actions are part of its input.
