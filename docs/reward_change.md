# V14 residual reward change

Both 3D and Aero share `training_v14_env/balanced_env.py`. The default reward profile for Pure and Residual is now `pure`. Explicit `reward_profile='residual'` resolves to `pure` as a compatibility alias, including the reward profile reported in step metadata.

| Coefficient | Original residual | Current Pure and residual |
|---|---:|---:|
| progress | 0.8 | 2.4 |
| align | 2.0 | 2.75 |
| step | 0.03 | 0.08 |
| goal_time | 125 | 375 |
| danger | 2.2 | 0.4 |
| danger_dist | 1.1 | 0.5 |
| safety | 0.55 | 0.10 |

Control/jerk costs, Aero speed penalty, and terminal success/failure calculations already use shared code and remain unchanged. Equal reward means identical state transitions under identical complete applied controls produce identical reward; different policies can visit different trajectories and earn different returns.

PN gains, clipping, residual authority (3D 0.35, Aero 0.60), MuJoCo RK4 integration, vehicle dynamics, scenario sampling, observations, and termination rules are unchanged. The Pure reward is the V14 MuJoCo formula; its coefficients should not be silently replaced with similarly named Gym coefficients.

The separate neutral/success/hybrid SDRL reward protocol is retained. All new low-level checkpoint manifests record `reward_profile='pure'` and `reward_revision='v14_shared_pure_reward_v1'`. Old checkpoints/results remain historical assets outside this release. Training a new shared-reward residual expert is necessary before claiming shared-reward performance.

The `reference_3d_aero` folder is an archived Gym reference used for scene sampling. Its old reward variants are historical source content; the current MuJoCo reward is implemented only in `training_v14_env/balanced_env.py`. `training_v14_env/train_balanced.py` is an archived helper module supplying `atomic` and `sha` to the current pipeline; its old curriculum command is not the V14 training entry point. Use `training_v14_pipeline/train.py`.
