"""Tri-band success-rate evaluation for a checkpoint. Runs N episodes each on
easy/medium/hard with a held-out eval seed stream (fixed per cell for repeatability).
Returns goal rate per band. Used by the training callback at every checkpoint."""
from __future__ import annotations
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sns_base_env as E


def eval_model(model, domain, variant, n_per_band=100, eval_seed=777, vecnorm=None):
    out = {}
    for band in ("easy", "medium", "hard"):
        env = E.make_env(domain, variant, band, seed=eval_seed)
        goal = 0
        for i in range(n_per_band):
            obs, _ = env.reset(seed=eval_seed + i)
            done = False
            while not done:
                o = obs
                if vecnorm is not None:
                    o = vecnorm.normalize_obs(np.asarray(obs, np.float32)[None])
                    a = model.predict(o, deterministic=True)[0][0]
                else:
                    a = model.predict(np.asarray(obs, np.float32), deterministic=True)[0]
                obs, r, term, trunc, info = env.step(a)
                done = term or trunc
            goal += int(info.get("done_goal", False))
        out[band] = goal / n_per_band
    return out
