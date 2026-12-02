# SDRL 1-vs-2 MuJoCo — V14 shared Pure reward

MuJoCo environment, Pure/PN-residual PPO training, frozen-expert SDRL gate training, evaluation, and RF256/RF16 distillation for the 3D and Aero tasks.

**Both low-level methods now use the original V14 Pure reward in both domains.** PN plus residual composition, dynamics, pursuer behavior, observations, and termination rules retain V14 behavior. Both domains expose 31 observations and two control coordinates. A two-expert SDRL gate has 37 input features and selects an expert every five physical steps by default.

This is a new shared-reward code release. Historical V14 residual checkpoints were trained with a different reward and must retain that identity. They are not included or relabeled as shared-reward weights. The active historical experiment directory is separate from this release.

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

MuJoCo builds the scene from inline MJCF; an external XML file or rendering/display server is not required. The bundled `reference_3d_aero` sources supply the original scenario sampler. The release resolves paths relative to itself and does not require the original server directory.

## Train Pure and Residual

```bash
python training_v14_pipeline/train.py --config training_v14_pipeline/configs/3d_pure_easy.json --output outputs/3d_pure_easy
python training_v14_pipeline/train.py --config training_v14_pipeline/configs/3d_residual_easy.json --output outputs/3d_residual_easy
```

Replace `3d` with `aero` for Aero. Easy and Medium configurations are provided for both roles. Configured budgets and optimizer settings retain their V14 values; changing the reward does not imply retraining has already occurred. Output directories must be new. Checkpoints include PPO optimizer state, VecNormalize, RNG snapshots, source hashes, and reward identity. Saved RNG snapshots do not imply exact continuation of environment trajectories.

Each run selects its checkpoint by independent development success, then mean raw return, then the earlier checkpoint. The selected checkpoint path is recorded in `selected_checkpoint.json`; Hard is not used for this selection. Low-level Pure and Residual keep the original role-specific PPO settings, so equal rewards do not mean every training hyperparameter is equal.

## Freeze experts and train SDRL

Read each run's `selected_checkpoint.json`, then register the selected checkpoint directory:

```bash
python scripts/register_expert.py --checkpoint outputs/3d_pure_easy/checkpoints/SELECTED_TASK --domain 3d --method pure --output assets/3d/experts/pure
python scripts/register_expert.py --checkpoint outputs/3d_residual_easy/checkpoints/SELECTED_TASK --domain 3d --method residual --output assets/3d/experts/residual
python training_v14_pipeline/train.py --config training_v14_pipeline/configs/gym_3d_nn_h5_s0.json --output outputs/3d_sdrl_s0
```

`SELECTED_TASK` is a placeholder; use the actual selected directory. Both experts must be trained with this shared-reward revision before registering them. The SDRL trainer rejects old reward identities. Expert inference uses frozen normalizers; the gate learns its own normalization. Candidate residual actions already contain PN, so PN is applied once.

The original V14 gate uses a separate **neutral** reward; its explicit `success` and `hybrid` options are retained. This release changes the residual low-level reward to Pure and records the gate reward mode separately. It does not change the gate reward protocol. The supplied gate protocol trains on Medium over frozen Easy experts.

## Evaluation and rule distillation

`training_v14_pipeline/evaluate.py` exposes `evaluate(...)` and `compare(...)` for independent paired cases. `distill.py --config CONFIG --teacher CHECKPOINT --output NEW_DIR` collects Medium teacher trajectories and two DAgger rounds, fits RF256, and exports the fixed first-16-tree RF16 prefix. Adjust a rule configuration's `experts` paths to the registered pair. These stages require trained expert/teacher checkpoints; they do not download historical weights automatically.

The `gym_*_msel_*` configurations preserve historical tuning options for reference but now point to the explicitly registered shared-reward pair. They do not ship or imply the original Medium-selected checkpoint identities. See [reward changes](docs/reward_change.md), [original source hashes](docs/original_source_hashes.json), and [verification](docs/validation.json).
