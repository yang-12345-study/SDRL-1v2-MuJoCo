"""Retrain base experts (2026-11-04). Four models: {3d,aero} x {pure,residual}.
HARD CONSTRAINTS: same PPO, same network, same ENV physics/action/obs/difficulty.
ONLY reward weights (+ aux loss, elsewhere) differ. Complementarity comes from
the aggressive(pure) vs cautious(residual) reward trade-off.

This module: reward-weight variants + Easy/Med/Hard scenario sampler + an env
wrapper that injects the sampled scenario geometry after the base reset.
Training uses ONLY the Easy band; Med/Hard are test-only (enforced by caller).
"""
from __future__ import annotations
import math, sys
from pathlib import Path
import numpy as np

SRC = str(Path(__file__).resolve().parent / "source_snapshot")


def _load_env_cls(domain):
    if domain == "3d":
        d = f"{SRC}/3d"; sys.path.insert(0, d)
        from model1_pursuit_evasion_gym_3d_pure_rl_v2_updated import (
            PursuitEvasionEnv as Env, PursuitEvasion3DNoPNParams as Params)
        H0 = 0.0
    else:
        d = f"{SRC}/3d_aero"; sys.path.insert(0, d)
        from model1_pursuit_evasion_gym_3d_pure_rl_aero_h2500_aligned import (
            PursuitEvasionEnv as Env)
        # aero param class name differs; fetch from module
        import importlib
        m = importlib.import_module("model1_pursuit_evasion_gym_3d_pure_rl_aero_h2500_aligned")
        Params = None
        for nm in dir(m):
            if "Params" in nm:
                Params = getattr(m, nm); break
        H0 = 2500.0
    return Env, Params, H0


def make_params(domain, variant):
    """variant: 'pure'(aggressive) | 'residual'(cautious) | 'base'(shared stage-1).
    Terminal R_GOAL/R_CAUGHT kept IDENTICAL & dominant (anti-collapse). Only the
    bounded shaping weights differ."""
    Env, Params, H0 = _load_env_cls(domain)
    p = Params()
    # --- shared, dominant terminal signal (DO NOT diverge) ---
    # R_GOAL / R_CAUGHT / R_OOB / R_TIMEOUT left at class defaults for all variants.
    if variant == "base":
        return p  # stage-1: untouched defaults, both models learn to reach goal
    if variant == "pure":        # AGGRESSIVE: reward fast arrival, de-emphasize danger
        p.progress_w   = 2.4     # (default 1.5) push toward goal harder
        p.goal_time_w  = 1500.0  # (default 1000) bigger speed bonus
        p.align_w      = 1.1     # (default 0.8) stay pointed at goal
        p.danger_w     = 0.4     # (default 1.0) care less about threat
        p.safety_w     = 0.10    # (default 0.25) care less about distance to pursuer
        p.step_cost    = 0.08    # (default 0.05) punish dithering more
    elif variant == "residual":  # CAUTIOUS: reward survival/separation, arrival secondary
        p.progress_w   = 0.8     # (default 1.5) less goal-rush
        p.goal_time_w  = 500.0   # (default 1000) weaker speed pressure
        p.danger_w     = 2.2     # (default 1.0) strong evade incentive
        p.safety_w     = 0.55    # (default 0.25) reward keeping distance
        p.danger_dist_penalty_w = 1.1  # (default 0.5) stronger in-danger penalty
        p.step_cost    = 0.03    # (default 0.05) tolerate longer evasive routes
    else:
        raise ValueError(variant)
    return p


# ---------- Easy/Med/Hard scenario bands (from 2026-11-04 cliff scan) ----------
# Easy sits on the cliff SHOULDER (mixed win/loss ~85%), the ONLY training band.
BANDS = {
    "3d": {
        "easy":   dict(diff=(0.86, 0.94), yaw=(10, 45), px=(3000, 3800), gx=(7500, 8500)),
        "medium": dict(diff=(0.94, 1.00), yaw=(30, 60), px=(3600, 4200), gx=(8000, 9000)),
        "hard":   dict(diff=(1.00, 1.08), yaw=(45, 75), px=(3800, 4500), gx=(8500, 9500)),
    },
    "aero": {
        "easy":   dict(diff=(1.05, 1.15), yaw=(10, 45), px=(3000, 3800), gx=(7500, 8500)),
        "medium": dict(diff=(1.15, 1.22), yaw=(30, 60), px=(3600, 4200), gx=(8000, 9000)),
        "hard":   dict(diff=(1.22, 1.32), yaw=(45, 75), px=(3800, 4500), gx=(8500, 9500)),
    },
}


def sample_scenario(domain, band, rng):
    b = BANDS[domain][band]
    diff = rng.uniform(*b["diff"])
    yaw = rng.uniform(*b["yaw"]) * (1 if rng.random() < 0.5 else -1)
    px = rng.uniform(*b["px"])
    gx = rng.uniform(*b["gx"])
    return dict(difficulty=float(diff), yaw=float(yaw), px=float(px), gx=float(gx))


def env_factory(domain, variant, band, seed):
    """Module-level, picklable factory for SubprocVecEnv (each subprocess calls it)."""
    from stable_baselines3.common.monitor import Monitor
    return Monitor(make_env(domain, variant, band, seed=seed))


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _los(domain, v):
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    if domain == "3d":
        return math.atan2(y, max(1e-9, math.hypot(x, z))), math.atan2(-z, x)
    return math.atan2(z, max(1e-9, math.hypot(x, y))), math.atan2(y, x)


def make_env(domain, variant, band, seed=0, fixed_scenario=None):
    """Build one training/eval env: identical physics, variant-specific reward
    weights, scenario geometry injected from `band` (or a fixed dict for eval)."""
    import gymnasium as gym
    Env, Params, H0 = _load_env_cls(domain)
    params = make_params(domain, variant)

    class ScenarioEnv(gym.Wrapper):
        def __init__(self):
            base = Env(max_episode_steps=2000, difficulty=1.0, eval_mode=False, params=params)
            super().__init__(base)
            self.domain = domain
            self.band = band
            self.rng = np.random.default_rng(seed)
            self.H0 = H0

        def _inject(self, sc):
            base = self.env.unwrapped
            base.set_difficulty(sc["difficulty"])
            base.set_goal_r(20.0)
            core = base.core
            p = core.p
            # goal distance via Goal_X; keep goal Y=0, Z=H0
            p.goal_pos = (float(sc["gx"]), 0.0, float(self.H0))
            goal = np.array(p.goal_pos, np.float32)
            # evader at origin plane
            core.e_pos = np.array([0.0, float(core.e_pos[1]), float(core.e_pos[2])], np.float32)
            # pursuer distance via Pursuer_X
            xp = float(sc["px"])
            yc = float(self.rng.uniform(-400, 400))
            zc = (self.H0 if self.domain == "aero" else 0.0) + float(self.rng.uniform(-400, 400))
            ys = float(self.rng.uniform(800, 1700))
            zs = float(self.rng.uniform(800, 1700))
            core.p_pos[0] = np.array([xp, yc + ys, zc + zs], np.float32)
            core.p_pos[1] = np.array([xp, yc - ys, zc - zs], np.float32)
            # evader heading: toward goal + yaw offset
            _, psg = _los(self.domain, goal - core.e_pos)
            core.theta_e = 0.0
            core.psi_e = _wrap(psg + math.radians(sc["yaw"]))
            for k in range(2):
                thp, psp = _los(self.domain, core.e_pos - core.p_pos[k])
                core.theta_p[k] = float(np.clip(thp, -p.theta_p_limit, p.theta_p_limit))
                core.psi_p[k] = _wrap(psp)
            if self.domain == "aero":
                core.v_p[:] = p.v_p0 * sc["difficulty"]
            d_goal = float(np.linalg.norm(core.e_pos - goal))
            d1 = float(np.linalg.norm(core.e_pos - core.p_pos[0]))
            d2 = float(np.linalg.norm(core.e_pos - core.p_pos[1]))
            core.a_ey = core.a_ez = 0.0
            if hasattr(core, "prev_a_cmd"):
                core.prev_a_cmd[:] = 0.0
            for f, v in [("prev_d_goal", d_goal), ("prev_d1", d1), ("prev_d2", d2),
                         ("prev_dmin", min(d1, d2)),
                         ("prev_abs_y", abs(float(core.e_pos[1]))),
                         ("prev_abs_z", abs(float(core.e_pos[2]) - self.H0))]:
                if hasattr(core, f):
                    setattr(core, f, v)
            core._update_obs(d_goal, d1, d2, sc["difficulty"])
            return core.obs.copy()

        def reset(self, *, seed=None, options=None):
            self.env.reset(seed=seed)
            sc = fixed_scenario or sample_scenario(self.domain, self.band, self.rng)
            obs = self._inject(sc)
            return obs, {}

        def step(self, action):
            return self.env.step(action)

    return ScenarioEnv()
