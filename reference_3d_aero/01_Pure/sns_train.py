"""Train one base expert on the EASY band only, with full logging:
  - reward curve (every rollout) -> rewards.csv
  - checkpoint weights at fixed step intervals -> ckpt_<steps>.zip (+ vecnorm)
  - tri-band (easy/med/hard) success rate at every checkpoint -> success.csv
All saved under out_dir for later plotting.

HARD CONSTRAINTS honored: same PPO, same net [256,256], same env; variant only
changes reward weights (sns_base_env.make_params). Med/Hard NEVER used for training
(only evaluated).

Usage: sns_train.py <domain> <variant> <seed> <total_steps> <ckpt_every>
"""
from __future__ import annotations
import os, sys, csv, json, time
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pathlib import Path
import numpy as np
import sns_base_env as E
import sns_eval as EV

DOMAIN = sys.argv[1]
VARIANT = sys.argv[2]
SEED = int(sys.argv[3])
TOTAL = int(sys.argv[4]) if len(sys.argv) > 4 else 3_000_000
CKPT_EVERY = int(sys.argv[5]) if len(sys.argv) > 5 else 500_000
N_ENVS = int(sys.argv[6]) if len(sys.argv) > 6 else 16
ROOT = Path(os.environ.get("SDRL_PURE_OUTPUT", str(Path(__file__).resolve().parent / "runs")))
OUT = ROOT / f"{DOMAIN}_{VARIANT}_s{SEED}"


def main():
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize
    from stable_baselines3.common.callbacks import BaseCallback
    from functools import partial
    OUT.mkdir(parents=True, exist_ok=True)

    fns = [partial(E.env_factory, DOMAIN, VARIANT, "easy", SEED + 1000 * i) for i in range(N_ENVS)]
    base_venv = SubprocVecEnv(fns, start_method="fork") if N_ENVS > 1 else DummyVecEnv(fns)
    venv = VecNormalize(base_venv, norm_obs=True, norm_reward=True, clip_obs=10.)

    meta = dict(domain=DOMAIN, variant=VARIANT, seed=SEED, total=TOTAL, ckpt_every=CKPT_EVERY,
                reward_weights={k: getattr(E.make_params(DOMAIN, VARIANT), k, None) for k in
                                ("progress_w","goal_time_w","align_w","danger_w","safety_w",
                                 "danger_dist_penalty_w","step_cost","R_GOAL","R_CAUGHT",
                                 "R_OOB","R_TIMEOUT")},
                train_band="easy", test_bands=["medium","hard"])
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))

    rew_f = (OUT / "rewards.csv").open("w", newline="")
    rew_w = csv.writer(rew_f); rew_w.writerow(["steps","ep_rew_mean","ep_len_mean","wall_s"])
    suc_f = (OUT / "success.csv").open("w", newline="")
    suc_w = csv.writer(suc_f); suc_w.writerow(["steps","easy","medium","hard"])
    t0 = time.time()

    class LogCB(BaseCallback):
        def __init__(self):
            super().__init__(); self.next_ckpt = CKPT_EVERY
        def _on_rollout_end(self):
            ep = self.model.ep_info_buffer
            if ep:
                r = float(np.mean([e["r"] for e in ep]))
                l = float(np.mean([e["l"] for e in ep]))
                rew_w.writerow([self.num_timesteps, f"{r:.3f}", f"{l:.1f}", f"{time.time()-t0:.0f}"])
                rew_f.flush()
        def _on_step(self):
            if self.num_timesteps >= self.next_ckpt:
                tag = self.num_timesteps
                path = OUT / f"ckpt_{tag}.zip"
                self.model.save(str(path))
                venv.save(str(OUT / f"ckpt_{tag}_vecnorm.pkl"))
                # tri-band eval using current vecnorm stats
                vn = venv
                rates = EV.eval_model(self.model, DOMAIN, VARIANT, n_per_band=100,
                                      eval_seed=777, vecnorm=vn)
                suc_w.writerow([tag, f"{rates['easy']:.3f}", f"{rates['medium']:.3f}",
                                f"{rates['hard']:.3f}"]); suc_f.flush()
                print(f"[{DOMAIN}/{VARIANT}] step={tag} easy={rates['easy']:.2f} "
                      f"med={rates['medium']:.2f} hard={rates['hard']:.2f}", flush=True)
                self.next_ckpt += CKPT_EVERY
            return True

    # linear LR decay stabilizes late-stage PPO (fixes the 5M collapse seen in aero_pure)
    lr_sched = (lambda prog: 3e-4 * prog) if os.environ.get("LR_DECAY") == "1" else 3e-4
    model = PPO("MlpPolicy", venv, seed=SEED, device="cpu", verbose=0,
                gamma=0.999, learning_rate=lr_sched, n_steps=2048, batch_size=512,
                n_epochs=10, ent_coef=(0.01 if VARIANT == "pure" else 0.004),
                clip_range=0.2, policy_kwargs=dict(net_arch=dict(pi=[256,256], vf=[256,256])))
    (OUT / "meta.json").write_text(json.dumps({**meta,
        "gate_params": sum(p.numel() for p in model.policy.parameters()),
        "ent_coef": model.ent_coef}, indent=2))
    model.learn(total_timesteps=TOTAL, callback=LogCB())
    # final save
    model.save(str(OUT / "final.zip")); venv.save(str(OUT / "final_vecnorm.pkl"))
    rates = EV.eval_model(model, DOMAIN, VARIANT, n_per_band=200, eval_seed=777, vecnorm=venv)
    suc_w.writerow(["final", f"{rates['easy']:.3f}", f"{rates['medium']:.3f}", f"{rates['hard']:.3f}"])
    rew_f.close(); suc_f.close(); venv.close()
    print(f"DONE {DOMAIN}/{VARIANT} final easy={rates['easy']:.2f} med={rates['medium']:.2f} "
          f"hard={rates['hard']:.2f}", flush=True)


if __name__ == "__main__":
    main()
