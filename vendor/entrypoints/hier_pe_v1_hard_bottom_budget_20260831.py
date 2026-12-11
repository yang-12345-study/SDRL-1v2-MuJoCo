"""Hierarchical pursuit-evasion training over three sensor-only primitives.

Modes:
  gate_truth   : FSM with truth-state primitives, formal contract gate (reference)
  gate_sensor  : FSM with sensor-only primitives, formal contract gate
  train        : PPO/RecurrentPPO over HierEnv (--arch m1 pure | m2 fsm+veto)
  eval         : deterministic evaluation of a checkpoint

Reward (self-contained, ignores env reward):
  terminal goal +10 / caught -10 / oob -10 / timeout -2
  potential shaping per high step: (gamma*Phi' - Phi), Phi = -0.2*d_goal + 0.3*clearance
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "common"), str(ROOT / "wrappers"), str(ROOT / "entrypoints")]

RANGE_SCALE = 4.8
RR_SCALE = 0.30
VX_MAX = 0.12
VY_MAX = 0.08
DODGE_R = 1.05
CLEAR_LAT = 1.1
LURE_TIMER = 450  # FSM default lure budget (low-level steps)
DECIDE_EVERY = 25
MIN_HOLD = 50
EP_STEPS = 3000

ENV_DIFFICULTY = 0.40
ENV_CAPTURE_R = None

SPEEDS = [0.55, 0.8, 1.0]
BIASES = [-0.45, 0.0, 0.45]


def _apply_env_knobs(difficulty, capture_r):
    global ENV_DIFFICULTY, ENV_CAPTURE_R
    ENV_DIFFICULTY = float(difficulty)
    ENV_CAPTURE_R = None if capture_r is None else float(capture_r)


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _slot(obs, k):
    b = k * 7
    conf = float(obs[b + 5]); age = float(obs[b + 6])
    if conf <= 0.10 or age >= 0.99:
        return None
    return {
        "dist": max(0.0, float(obs[b]) * RANGE_SCALE),
        "bearing": math.atan2(float(obs[b + 2]), float(obs[b + 3])),
        "rr": float(obs[b + 1]) * RR_SCALE,
    }


def sense(obs):
    """Sensor geometry summary in body frame."""
    obs = np.asarray(obs, dtype=np.float32).reshape(-1)[:29]
    goal = _slot(obs, 0)
    gb = goal["bearing"] if goal else 0.0
    dg = goal["dist"] if goal else 6.0
    threats = [t for t in (_slot(obs, 1), _slot(obs, 2)) if t is not None]
    blockers = []
    lats = []
    for t in threats:
        along = t["dist"] * math.cos(t["bearing"] - gb)
        lat = t["dist"] * math.sin(t["bearing"] - gb)
        if 0.4 < along < dg + 0.6 and abs(lat) < CLEAR_LAT and t["dist"] < 4.5:
            blockers.append((along, lat, t["dist"]))
        lats.append(lat)
    dmin = min([t["dist"] for t in threats], default=999.0)
    clearance = min([abs(l) for (a, l, d) in blockers], default=CLEAR_LAT) if blockers else CLEAR_LAT
    return {"gb": gb, "dg": dg, "threats": threats, "blockers": blockers,
            "dmin": dmin, "clearance": min(clearance, 1.5)}


def _feasible(bearing, speed_frac):
    c, s = math.cos(bearing), math.sin(bearing)
    t = VX_MAX * speed_frac
    if abs(c) > 1e-6:
        t = min(t, VX_MAX / abs(c))
    if abs(s) > 1e-6:
        t = min(t, VY_MAX / abs(s))
    t *= speed_frac if t == VX_MAX * speed_frac else 1.0
    vx, vy = t * c * speed_frac if False else t * c, t * s
    return np.array([np.clip(vx / VX_MAX, -1, 1), np.clip(vy / VY_MAX, -1, 1), 0.0], dtype=np.float32)


def prim_sprint(sn, bias=0.0, speed=1.0):
    b = sn["gb"]
    if sn["blockers"]:
        mean_lat = sum(x[1] for x in sn["blockers"]) / len(sn["blockers"])
        auto = -0.45 if mean_lat > 0 else 0.45
        bias = bias if abs(bias) > 1e-6 else auto
        b = math.atan2(math.sin(sn["gb"]) + bias * math.cos(sn["gb"]),
                       math.cos(sn["gb"]) - bias * -math.sin(sn["gb"]))
        b = sn["gb"] + math.atan2(bias, 1.0)
    return _feasible(b, speed)


def prim_lure(sn, side, back=0.2, speed=1.0):
    b = sn["gb"] + side * math.pi / 2.0
    # blend a backward-from-goal component
    bx = math.cos(b) - back * math.cos(sn["gb"])
    by = math.sin(b) - back * math.sin(sn["gb"])
    return _feasible(math.atan2(by, bx), speed)


def prim_dodge(sn):
    ts = sn["threats"]
    if not ts:
        return prim_sprint(sn)
    t = min(ts, key=lambda x: x["dist"])
    away = t["bearing"] + math.pi
    tang = away + math.pi / 2.0
    if math.cos(tang - sn["gb"]) < 0:
        tang = away - math.pi / 2.0
    bx = math.cos(away) + 0.8 * math.cos(tang)
    by = math.sin(away) + 0.8 * math.sin(tang)
    return _feasible(math.atan2(by, bx), 1.0)


def _pose_truth(env_raw):
    e_pos, psi_e, _, _ = env_raw._get_states()
    return np.asarray(e_pos, dtype=np.float32), float(psi_e), 0.45


def _pose_sensor(env_raw):
    # The V2 observation mixin owns the active fusion estimate.  The legacy
    # _field_fusion object remains present for compatibility but is not stepped
    # when V2 replaces _refresh_mecanum_obs.
    v2_out = getattr(env_raw, "_v2_output", None)
    if v2_out is not None and hasattr(v2_out, "ego_pose"):
        try:
            ep = v2_out.ego_pose
            return np.asarray([float(ep.x), float(ep.y)], dtype=np.float32), float(ep.yaw), 0.90
        except Exception:
            pass
    ff = getattr(env_raw, "_field_fusion", None)
    if ff is None:
        return None
    try:
        # Field-Fusion can hold its last absolute correction while odometry
        # continues moving. Keep a deployable local prediction for the safety
        # layer, and re-anchor it when a correction jump arrives.
        now = float(getattr(ff, "time_s", 0.0))
        base = np.asarray(ff.ego_est, dtype=np.float32).reshape(2).copy()
        yaw = float(ff.yaw_est)
        cache = getattr(env_raw, "_hier_pose_prediction", None)
        if cache is None or now < float(cache["time"]) - 1e-6:
            pred = base
        elif now > float(cache["time"]) + 1e-6:
            base_jump = float(np.linalg.norm(base - np.asarray(cache["base"], dtype=np.float32)))
            if base_jump > 0.08:
                pred = base
            else:
                dt = now - float(cache["time"])
                last_action = cache.get("last_action")
                if last_action is not None:
                    twist = np.asarray([
                        float(last_action[0]) * VX_MAX,
                        float(last_action[1]) * VY_MAX,
                        0.0,
                    ], dtype=np.float32)
                else:
                    twist = np.asarray(getattr(ff, "_measured_twist", (0.0, 0.0, 0.0)), dtype=np.float32)
                c, s = math.cos(float(cache["yaw"])), math.sin(float(cache["yaw"]))
                world_v = np.array([
                    c * float(twist[0]) + s * float(twist[1]),
                    -s * float(twist[0]) + c * float(twist[1]),
                ], dtype=np.float32)
                pred = np.asarray(cache["pred"], dtype=np.float32) + world_v * dt
        else:
            pred = np.asarray(cache["pred"], dtype=np.float32)
        env_raw._hier_pose_prediction = {
            "time": now,
            "pred": np.asarray(pred, dtype=np.float32).copy(),
            "base": base,
            "yaw": yaw,
        }
        return np.asarray(pred, dtype=np.float32), yaw, 0.90
    except Exception:
        return None


_W2B = None


def _w2b_matrix(yaw):
    """Probe the env's canonical world->body conversion; convention-proof."""
    global _W2B
    if _W2B is None:
        from isaac_car_1v2_mecanum_heading_env_v4 import MecanumDriveModel
        _W2B = MecanumDriveModel.world_to_body
    c1 = np.asarray(_W2B(np.array([1.0, 0.0], dtype=np.float32), yaw), dtype=np.float32)[:2]
    c2 = np.asarray(_W2B(np.array([0.0, 1.0], dtype=np.float32), yaw), dtype=np.float32)[:2]
    return np.stack([c1, c2], axis=1)  # M @ world = body


def boundary_clamp(action, env_raw, truth=False):
    """Returns (action, fired)."""
    pose = _pose_truth(env_raw) if truth else _pose_sensor(env_raw)
    if pose is None:
        return action, False
    e, yaw, margin = pose
    p = env_raw.params
    bound = float(getattr(p, "bound_r", 6.0)) - margin
    M = _w2b_matrix(yaw)
    body_v = np.array([action[0] * VX_MAX, action[1] * VY_MAX], dtype=np.float32)
    world_v = np.linalg.solve(M, body_v)
    changed = False
    if e[0] > bound and world_v[0] > 0: world_v[0] = -0.04; changed = True
    if e[0] < -bound and world_v[0] < 0: world_v[0] = 0.04; changed = True
    if e[1] > bound and world_v[1] > 0: world_v[1] = -0.04; changed = True
    if e[1] < -bound and world_v[1] < 0: world_v[1] = 0.04; changed = True
    if not changed:
        cache = getattr(env_raw, "_hier_pose_prediction", None)
        if cache is not None:
            cache["last_action"] = np.asarray(action, dtype=np.float32).copy()
        return action, False
    body_v = M @ world_v
    result = np.array([np.clip(body_v[0] / VX_MAX, -1, 1), np.clip(body_v[1] / VY_MAX, -1, 1), 0.0], dtype=np.float32)
    cache = getattr(env_raw, "_hier_pose_prediction", None)
    if cache is not None:
        cache["last_action"] = result.copy()
    return result, True


def _boundary_room(sn, pose, side, env_raw):
    """Estimated room (m) toward the lure direction for a given side."""
    if pose is None:
        return 99.0
    e, yaw, _ = pose
    bound = float(getattr(env_raw.params, "bound_r", 3.6))
    b = sn["gb"] + side * math.pi / 2.0
    M = _w2b_matrix(yaw)
    w = np.linalg.solve(M, np.array([math.cos(b), math.sin(b)], dtype=np.float32))
    room = 99.0
    for axis in (0, 1):
        if abs(w[axis]) > 1e-3:
            edge = bound if w[axis] > 0 else -bound
            room = min(room, (edge - e[axis]) / w[axis])
    return float(room)


class FSM:
    """The scripted switching logic (sensor inputs)."""
    def __init__(self):
        self.side = 0.0
        self.t = 0
        self.exhausted = False

    def reset(self):
        self.side = 0.0
        self.t = 0
        self.exhausted = False

    def exhaust(self):
        self.exhausted = True

    def suggest(self, sn, pose=None, env_raw=None):
        self.t += 1
        if sn["blockers"] and self.t < LURE_TIMER and not self.exhausted:
            if self.side == 0.0:
                mean_lat = sum(x[1] for x in sn["blockers"]) / len(sn["blockers"])
                pref = -1.0 if mean_lat > 0 else 1.0
                if pose is not None and env_raw is not None:
                    room_pref = _boundary_room(sn, pose, pref, env_raw)
                    room_alt = _boundary_room(sn, pose, -pref, env_raw)
                    if room_pref < 1.6 and room_alt > room_pref + 0.8:
                        pref = -pref
                self.side = pref
            return ("lure", self.side)
        return ("sprint", self.side if self.side != 0.0 else 1.0)


def make_env(pursuers, goal_r, truth=False):
    from night_diagnostics import _params
    from isaac_car_1v2_mecanum_heading_env_v4 import IsaacCar1v2MecanumEnv
    from v2_isaac_obs import IsaacFieldFusionV2Mixin
    import dataclasses

    class Env(IsaacFieldFusionV2Mixin, IsaacCar1v2MecanumEnv):
        def _model2_base_action(self):
            return np.zeros(3, dtype=np.float32)

    p = _params()
    fields = {"goal_r": goal_r, "m1_num_pursuers": pursuers}
    if ENV_CAPTURE_R is not None:
        fields["capture_r"] = ENV_CAPTURE_R
    try:
        p = dataclasses.replace(p, **fields)
    except Exception:
        for name, value in fields.items():
            setattr(p, name, value)
    return Env(mode="model1", difficulty=ENV_DIFFICULTY,
               max_episode_steps=EP_STEPS, params=p, render=False)


def truth_sense(env_raw):
    """Same summary computed from truth states (for gate_truth)."""
    e_pos, psi_e, p_pos, psi_p = env_raw._get_states()
    e = np.asarray(e_pos, dtype=np.float32)
    goal = np.asarray(env_raw.params.goal_pos, dtype=np.float32)
    gv = goal - e
    dg = max(1e-6, float(np.linalg.norm(gv)))
    gb_world = math.atan2(gv[1], gv[0])
    gb = _wrap(gb_world - float(psi_e))
    threats = []
    n = 1 if env_raw._single_pursuer_enabled() else 2
    for k in range(n):
        rel = np.asarray(p_pos[k], dtype=np.float32) - e
        d = float(np.linalg.norm(rel))
        tb = _wrap(math.atan2(rel[1], rel[0]) - float(psi_e))
        threats.append({"dist": d, "bearing": tb, "rr": 0.0})
    blockers = []
    for t in threats:
        along = t["dist"] * math.cos(t["bearing"] - gb)
        lat = t["dist"] * math.sin(t["bearing"] - gb)
        if 0.4 < along < dg + 0.6 and abs(lat) < CLEAR_LAT and t["dist"] < 4.5:
            blockers.append((along, lat, t["dist"]))
    dmin = min([t["dist"] for t in threats], default=999.0)
    clearance = min([abs(l) for (a, l, d) in blockers], default=CLEAR_LAT) if blockers else CLEAR_LAT
    return {"gb": gb, "dg": dg, "threats": threats, "blockers": blockers,
            "dmin": dmin, "clearance": min(clearance, 1.5)}


def phi(sn):
    return -0.2 * sn["dg"] + 0.3 * sn["clearance"]


def run_fsm_gate(args):
    env = make_env(args.pursuers, args.goal_r)
    sense_fn = (lambda o: truth_sense(env.unwrapped if hasattr(env, "unwrapped") else env)) if args.truth else (lambda o: sense(o))
    raw = env
    rows = []
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        fsm = FSM()
        info = {}
        steps = 0
        for s in range(EP_STEPS):
            sn = sense_fn(obs)
            pose = _pose_truth(raw) if args.truth else _pose_sensor(raw)
            if sn["dmin"] < DODGE_R:
                act = prim_dodge(sn)
            else:
                prim, side = fsm.suggest(sn, pose=pose, env_raw=raw)
                act = prim_lure(sn, side) if prim == "lure" else prim_sprint(sn)
            act, fired = boundary_clamp(act, raw, truth=args.truth)
            if fired:
                fsm.exhaust()
            obs, _, term, trunc, info = env.step(act)
            steps = s + 1
            if term or trunc:
                break
        oc = "goal" if info.get("done_goal") else ("caught" if info.get("done_caught") else ("oob" if info.get("done_oob") else "timeout"))
        rows.append({"episode": ep, "outcome": oc, "steps": steps})
        print(f"ep{ep}: {oc} {steps}", flush=True)
    env.close()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    summ = {k: sum(1 for r in rows if r["outcome"] == k) for k in ("goal", "caught", "oob", "timeout")}
    summ["episodes"] = len(rows)
    (out / "summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    with (out / "episodes.csv").open("w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=["episode", "outcome", "steps"]); w.writeheader(); w.writerows(rows)
    print(json.dumps(summ), flush=True)


import gymnasium as _gym


class HierEnv(_gym.Env):
    """Gymnasium high-level env over primitives."""
    metadata = {"render_modes": []}

    def __init__(self, pursuers, goal_r, arch, seed0=0):
        super().__init__()
        gym = _gym
        self.env = make_env(pursuers, goal_r)
        self.arch = arch
        self.fsm = FSM()
        if arch == "m1":
            self.action_space = gym.spaces.MultiDiscrete([2, 2, 3, 3])  # prim, side, bias, speed
        else:
            self.action_space = gym.spaces.MultiDiscrete([3, 3])  # veto{follow,lure,sprint}, speed
        self.observation_space = gym.spaces.Box(-10, 10, shape=(41,), dtype=np.float32)
        self._ep_seed = seed0
        self.render_mode = None
        self.total_bottom_steps = 0

    def _hl_obs(self, obs, sn):
        pose = _pose_sensor(self.env)
        if pose is not None:
            e, yaw, _ = pose
            bound = float(getattr(self.env.params, "bound_r", 3.6))
            px, py = float(e[0]) / bound, float(e[1]) / bound
            sy, cy = math.sin(yaw), math.cos(yaw)
        else:
            px = py = sy = 0.0; cy = 1.0
        extra = np.array([
            sn["dg"] / 10.0, sn["clearance"] / 1.5, 1.0 if sn["blockers"] else 0.0,
            min(sn["dmin"], 5.0) / 5.0,
            1.0 if self._cur_prim == 0 else 0.0, 1.0 if self._cur_prim == 1 else 0.0,
            min(self._prim_elapsed, 600) / 600.0, self._t / float(EP_STEPS),
            px, py, sy, cy,
        ], dtype=np.float32)
        return np.concatenate([np.asarray(obs, dtype=np.float32).reshape(-1)[:29], extra])

    def reset(self, *, seed=None, options=None):
        if seed is None:
            seed = self._ep_seed
            self._ep_seed += 1
        obs, _ = self.env.reset(seed=int(seed) % 2000000000)
        self.fsm.reset()
        self._cur_prim = 1
        self._prim_elapsed = 0
        self._t = 0
        self._hold = 0
        self._side = 1.0
        self._obs = obs
        sn = sense(obs)
        self._phi = phi(sn)
        return self._hl_obs(obs, sn), {}

    def step(self, action):
        action = np.asarray(action).reshape(-1)
        sn = sense(self._obs)
        veto_cost = 0.0
        if self.arch == "m1":
            want, side_i, bias_i, speed_i = int(action[0]), int(action[1]), int(action[2]), int(action[3])
            side = -1.0 if side_i == 0 else 1.0
            bias = BIASES[bias_i]; speed = SPEEDS[speed_i]
        else:
            veto, speed_i = int(action[0]), int(action[1])
            speed = SPEEDS[speed_i]; bias = 0.0
            prim_s, side = self.fsm.suggest(sn, pose=_pose_sensor(self.env), env_raw=self.env)
            want = (0 if prim_s == "lure" else 1)
            if veto == 1 and want != 0: want = 0; veto_cost = -0.05
            elif veto == 2 and want != 1: want = 1; veto_cost = -0.05
        if want != self._cur_prim and self._hold < MIN_HOLD:
            want = self._cur_prim
        if want != self._cur_prim:
            self._cur_prim = want
            self._prim_elapsed = 0
            self._hold = 0
        term = trunc = False
        info = {}
        for _ in range(DECIDE_EVERY):
            sn = sense(self._obs)
            if sn["dmin"] < DODGE_R:
                act = prim_dodge(sn)
            elif self._cur_prim == 0:
                if self.arch == "m1":
                    act = prim_lure(sn, side, back=0.2, speed=speed)
                else:
                    act = prim_lure(sn, side if side != 0.0 else 1.0, speed=speed)
            else:
                act = prim_sprint(sn, bias=bias, speed=speed)
            act, fired = boundary_clamp(act, self.env)
            if fired:
                self.fsm.exhaust()
            self._obs, _, term, trunc, info = self.env.step(act)
            self._t += 1
            self.total_bottom_steps += 1
            self._prim_elapsed += 1
            self._hold += 1
            if term or trunc:
                break
        sn2 = sense(self._obs)
        new_phi = phi(sn2)
        r = 0.997 * new_phi - self._phi + veto_cost
        self._phi = new_phi
        done = bool(term or trunc)
        if done:
            if info.get("done_goal"): r += 10.0
            elif info.get("done_caught"): r += -10.0
            elif info.get("done_oob"): r += -10.0
            else: r += -2.0
            info["outcome"] = "goal" if info.get("done_goal") else ("caught" if info.get("done_caught") else ("oob" if info.get("done_oob") else "timeout"))
        return self._hl_obs(self._obs, sn2), float(r), bool(term), bool(trunc), info

    def close(self):
        self.env.close()


def run_train(args):
    import torch
    torch_threads = int(os.environ.get("DIFFICULTY18_TORCH_THREADS", "4"))
    if torch_threads <= 0:
        raise ValueError("DIFFICULTY18_TORCH_THREADS must be positive")
    torch.set_num_threads(torch_threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    from stable_baselines3.common.monitor import Monitor
    try:
        from sb3_contrib import RecurrentPPO as Algo
        policy = "MlpLstmPolicy"
        algo_name = "RecurrentPPO"
    except Exception:
        from stable_baselines3 import PPO as Algo
        policy = "MlpPolicy"
        algo_name = "PPO"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    raw_env = HierEnv(args.pursuers, args.goal_r, args.arch,
                      seed0=(args.seed % 1000) * 1000000)
    env = Monitor(raw_env, filename=str(out / "monitor.csv"),
                  info_keywords=("outcome",), override_existing=not bool(args.resume))
    if args.resume:
        model = Algo.load(args.resume, env=env, device="cpu")
        state = json.loads(Path(args.resume_state).read_text(encoding="utf-8"))
        raw_env.total_bottom_steps = int(state["actual_bottom_steps"])
        raw_env._ep_seed += sum(1 for line in (out / "monitor.csv").read_text(encoding="utf-8").splitlines() if line and not line.startswith("#")) - 1
    else:
        model = Algo(policy, env, verbose=1, seed=args.seed,
                     n_steps=240, batch_size=120, n_epochs=10,
                     gamma=0.997, gae_lambda=0.95, clip_range=0.2,
                     ent_coef=0.01, learning_rate=3e-4,
                     policy_kwargs={"net_arch": [128, 128]})
    use_bottom_budget = args.bottom_steps is not None
    if use_bottom_budget and int(args.bottom_steps) <= 0:
        raise ValueError("--bottom_steps must be positive")
    if int(args.ckpt_bottom) <= 0:
        raise ValueError("--ckpt_bottom must be positive")
    config_path = out / ("config.json" if not args.resume else f"resume_config_{raw_env.total_bottom_steps:09d}.json")
    config_path.write_text(json.dumps({
        "algo": algo_name, "arch": args.arch, "pursuers": args.pursuers,
        "goal_r": args.goal_r, "decide_every": DECIDE_EVERY, "min_hold": MIN_HOLD,
        "difficulty": ENV_DIFFICULTY, "capture_r": ENV_CAPTURE_R,
        "total_high_steps": None if use_bottom_budget else args.steps,
        "target_bottom_steps": args.bottom_steps,
        "checkpoint_bottom_steps": args.ckpt_bottom,
        "torch_threads": torch_threads,
        "torch_interop_threads": int(torch.get_num_interop_threads()),
        "seed": args.seed}, indent=2), encoding="utf-8")
    if use_bottom_budget:
        target = int(args.bottom_steps)
        next_ckpt = (int(raw_env.total_bottom_steps) // int(args.ckpt_bottom) + 1) * int(args.ckpt_bottom)
        while raw_env.total_bottom_steps < target:
            model.learn(total_timesteps=240, reset_num_timesteps=False,
                        progress_bar=False)
            actual = int(raw_env.total_bottom_steps)
            while actual >= next_ckpt and next_ckpt <= target:
                stem = out / f"ckpt_bottom_{next_ckpt:09d}"
                model.save(str(stem))
                Path(str(stem) + ".state.json").write_text(json.dumps({
                    "checkpoint_bottom_boundary": next_ckpt,
                    "actual_bottom_steps": actual,
                    "ppo_num_timesteps": int(model.num_timesteps),
                    "difficulty": ENV_DIFFICULTY,
                    "capture_r": ENV_CAPTURE_R,
                }, indent=2), encoding="utf-8")
                print(f"[ckpt] boundary={next_ckpt} actual_bottom={actual} "
                      f"high={model.num_timesteps}", flush=True)
                next_ckpt += int(args.ckpt_bottom)
    else:
        ckpt_every = 4000
        done_steps = 0
        while done_steps < args.steps:
            chunk = min(ckpt_every, args.steps - done_steps)
            model.learn(total_timesteps=chunk, reset_num_timesteps=False,
                        progress_bar=False)
            done_steps += chunk
            model.save(str(out / f"ckpt_{done_steps:06d}"))
            print(f"[ckpt] {done_steps} high steps", flush=True)
    model.save(str(out / "final"))
    (out / "final_state.json").write_text(json.dumps({
        "actual_bottom_steps": int(raw_env.total_bottom_steps),
        "ppo_num_timesteps": int(model.num_timesteps),
        "difficulty": ENV_DIFFICULTY,
        "capture_r": ENV_CAPTURE_R,
    }, indent=2), encoding="utf-8")
    env.close()


def run_eval(args):
    try:
        from sb3_contrib import RecurrentPPO as Algo
    except Exception:
        from stable_baselines3 import PPO as Algo
    env = HierEnv(args.pursuers, args.goal_r, args.arch, seed0=0)
    model = Algo.load(args.ckpt, device="cpu")
    rows = []
    prim_usage = {"lure": 0, "sprint": 0}
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        state = None
        done = False
        info = {}
        steps = 0
        while not done:
            try:
                act, state = model.predict(obs, state=state, deterministic=True)
            except TypeError:
                act, state = model.predict(obs, deterministic=True), None
            obs, r, term, trunc, info = env.step(act)
            prim_usage["lure" if env._cur_prim == 0 else "sprint"] = prim_usage.get("lure" if env._cur_prim == 0 else "sprint", 0) + 1
            done = term or trunc
            steps += 1
        rows.append({"episode": ep, "outcome": info.get("outcome", "timeout"), "high_steps": steps})
        print(f"ep{ep}: {info.get('outcome')}", flush=True)
    env.close()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    summ = {k: sum(1 for r in rows if r["outcome"] == k) for k in ("goal", "caught", "oob", "timeout")}
    summ.update({
        "episodes": len(rows),
        "prim_usage": prim_usage,
        "arch": args.arch,
        "pursuers": args.pursuers,
        "difficulty": ENV_DIFFICULTY,
        "capture_r": ENV_CAPTURE_R,
        "goal_r": args.goal_r,
        "seed_start": args.seed,
    })
    (out / "summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    with (out / "episodes.csv").open("w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=["episode", "outcome", "high_steps"]); w.writeheader(); w.writerows(rows)
    print(json.dumps(summ), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["gate_truth", "gate_sensor", "train", "eval"])
    ap.add_argument("--arch", default="m1", choices=["m1", "m2"])
    ap.add_argument("--pursuers", type=int, default=2)
    ap.add_argument("--goal_r", type=float, default=0.30)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=2026082200)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--bottom_steps", type=int, default=None,
                    help="actual low-level simulator-step budget for training")
    ap.add_argument("--ckpt_bottom", type=int, default=250000,
                    help="checkpoint interval in actual low-level steps")
    ap.add_argument("--difficulty", type=float, default=0.40)
    ap.add_argument("--capture_r", type=float, default=None)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--resume_state", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if getattr(args, 'mode', 'train') == 'train' and not (
            getattr(args, 'steps', None) or getattr(args, 'bottom_steps', None)):
        ap.error('Provide the training duration at launch')
    _apply_env_knobs(args.difficulty, args.capture_r)
    args.truth = args.mode == "gate_truth"
    if args.mode in ("gate_truth", "gate_sensor"):
        run_fsm_gate(args)
    elif args.mode == "train":
        run_train(args)
    else:
        run_eval(args)


if __name__ == "__main__":
    main()
