# SDRL 1v2 MuJoCo planar task

MuJoCo implementation of the planar 1v2 reach–avoid task used for the MuJoCo experiments and the
physical-robot deployment in the paper.

- **Evader:** one four-wheel Mecanum car that must reach a fixed goal.
- **Interceptors:** two sensor-based PN interceptors that try to capture it.
- **Arena:** a bounded 4.2 × 4.2 m field.

This repository contains the environment, the training code for the two experts and the SDRL selector,
and the evaluation code. It does not contain trained models.

## Repository layout

| Path | Content |
|---|---|
| `mujoco_env/` | MuJoCo backend, environment, behaviour primitives, observation contract |
| `vendor/` | Mecanum dynamics, simulated camera / lidar / IMU, field fusion, guidance and the expert / selector wrappers |
| `tools/` | Expert trainer (`train_1v2.py`), selector trainer (`train_cps_1v2.py`), evaluation core |
| `configs/` | Task protocol (`protocol_1v2_tiers_20261119.json`) and the scene used in the paper (`D8_scene.json`) |
| `docs/environment.md` | Scene parameters, sensing, observations, actions, decision schedule and reward |
| `train.py`, `evaluate.py`, `check_env.py` | Entry points; all paths are relative to the repository root |

## Installation

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python check_env.py
```

`check_env.py` builds the Pure RL and Residual RL environments and checks transitions with random actions.

## Training

The two experts and SDRL-NN share the D8 train set. Both experts remain frozen
during selector training. The runner defaults to 4,000,000 steps per expert and
3,000,000 for the selector. Use `--dry-run` to preview the commands.
For a custom split, pass `--limits PURE RESIDUAL SELECTOR` with a total of
11,000,000 environment steps. Use a fresh output directory for each run.

```bash
python run_paper.py --seed 0 --episodes 400 --out outputs/run01
```

The runner checks the paired initial conditions before writing summary.json.
To run the stages separately, use the following commands in a fresh directory.

```bash
python train.py --method pure --out outputs/pure
python train.py --method residual --out outputs/residual
python train.py --method sdrl --out outputs/sdrl --pure outputs/pure/final.zip --residual outputs/residual/final.zip
```

Each single-stage command uses the same default as the full run. Use
`--limit N` for a custom component target. To train either independent
baseline for 11,000,000 steps, add `--standalone` to the expert command
and choose a separate output directory.

```bash
python train.py --method pure --standalone --out outputs/standalone_pure
python train.py --method residual --standalone --out outputs/standalone_residual
```

The expert trainer finishes its rollout and the selector finishes its current
decision window. The actual simulator step count in `complete.json` can
therefore exceed the target.

## Window verification

After both expert checkpoints are available, this check verifies the 201-entry
input, candidate difference, decision schedule, reward sum, initial dwell and
handover limit. See [the reward definition](docs/environment.md#reward).

```bash
python check_window.py --pure outputs/pure/final.zip --residual outputs/residual/final.zip
```

## Evaluation

```bash
python evaluate.py --method pure --weights outputs/pure/final.zip --episodes 400 --out outputs/eval_pure
python evaluate.py --method residual --weights outputs/residual/final.zip --episodes 400 --out outputs/eval_residual
python evaluate.py --method sdrl --weights outputs/sdrl/final.zip \
    --pure outputs/pure/final.zip --residual outputs/residual/final.zip \
    --episodes 400 --out outputs/eval_sdrl
```

`--method pure` / `--method residual` evaluate a single expert and need only `--weights`. Evaluation uses
the test set, whose initial states are generated from `--seed` onward.

## Training interaction budgets

Budgets count underlying environment interactions summed over workers, per environment
and training seed. The SDRL total is the sum of Pure RL, Residual RL and SDRL-NN
selector training. Each independently trained Pure RL or Residual RL baseline
receives that full total.

| Environment | Pure RL expert | Residual RL expert | SDRL-NN selector | SDRL total | Each standalone baseline |
|---|---:|---:|---:|---:|---:|
| Gym 3D | 34,000,000 | 34,000,000 | 16,000,000 | 84,000,000 | 84,000,000 |
| Gym Aero | 23,000,000 | 23,000,000 | 6,000,000 | 52,000,000 | 52,000,000 |
| MuJoCo 2D | 4,000,000 | 4,000,000 | 3,000,000 | 11,000,000 | 11,000,000 |
| MuJoCo 3D | 18,000,000 | 18,000,000 | 7,000,000 | 43,000,000 | 43,000,000 |
| MuJoCo Aero | 32,000,000 | 32,000,000 | 8,000,000 | 72,000,000 | 72,000,000 |

The defaults in [configs/training_budgets.json](configs/training_budgets.json)
follow Appendix Table VII. Each row applies to one training seed. Explicit
overrides are custom allocations. For a three-stage run they must sum to
the SDRL total. The counters in run logs record actual environment steps.
These targets do not describe historical checkpoints.

This repository provides training for MuJoCo 2D only. The MuJoCo 3D and
Aero rows document the budgets for those environments.

## Related repositories

- [SDRL-1v2-Gymnasium](https://github.com/yang-12345-study/SDRL-1v2-Gymnasium): 3D kinematic and aerodynamic environments
- [SDRL-MuJoCo-RealRobot-Videos](https://github.com/yang-12345-study/SDRL-MuJoCo-RealRobot-Videos): simulation and physical-robot videos and the robot implementation
