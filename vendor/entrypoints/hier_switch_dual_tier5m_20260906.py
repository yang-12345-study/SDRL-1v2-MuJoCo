"""Trained Switch over the M1 (hier_pe_v1) and new M2 (hier_m2_selector) experts.

Why not reuse hier_factory: that helper builds ONE HierEnv(arch="m1") and feeds
its observation to both experts. That is only valid while both experts share
observation semantics. They no longer do -- dims 4..7 disagree:

  dim   M1 (hier_pe_v1)          new M2 (hier_m2_selector)
  4     _cur_prim == lure        base.phase == LURE
  5     _cur_prim == sprint      base.phase == DODGE
  6     _prim_elapsed / 600      base.t / 600   (lure budget burnt)
  7     _t / EP_STEPS            base.exhausted

Feeding M1-semantics obs to the new M2 makes it read episode progress as
"Base exhausted", so it mis-reads its own controller for the whole episode.
This module owns a single Isaac env, keeps BOTH expert state sets live, and
hands each expert an observation in its own format.  The upper PPO receives
three 67D meta frames (201D), including both experts' decoded candidates, and
holds each choice for two expert decisions (normally 50 physical steps).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from collections import deque
from pathlib import Path

import numpy as np
import gymnasium as gym

import hier_pe_v1 as h
from hier_m2_selector import (LureBase, make_env_cfg, _apply_env_knobs,
                              _apply_dodge_tangent, _apply_prim_knobs,
                              _apply_phi_weights)

DECIDE_EVERY = h.DECIDE_EVERY
MIN_HOLD = h.MIN_HOLD
EP_STEPS = h.EP_STEPS
DODGE_R = h.DODGE_R
SPEEDS = h.SPEEDS
BIASES = h.BIASES
# M1 was trained with the native 0.8 tangent. M2 was trained with the tuned
# 1.10 tangent, so the two experts must not share a patched dodge function.
M1_PRIM_DODGE = h.prim_dodge

M1, M2 = 0, 1
EXPERT_NAMES = ["m1", "m2"]
# M2's action[0]: 0=keep_base, 1=sprint, 2=lure, 3=dodge
M2_ACT = {0: "keep_base", 1: "sprint", 2: "lure", 3: "dodge"}
# M1's action[0]: 0=lure, 1=sprint
M1_ACT = {0: "lure", 1: "sprint"}


class DualExpertSwitchEnv(gym.Env):
    """One Isaac env; both experts kept live; switch picks who drives.

    Action space: Discrete(2) -- 0 = let M1 drive, 1 = let M2 drive.

    One meta action is held for ``hold_high_steps`` expert decisions.  Each
    expert decision owns ``DECIDE_EVERY`` physical steps, so the default
    contract is 2 * 25 = about 50 bottom steps per Switch action.
    """
    metadata = {"render_modes": []}

    def __init__(self, m1_path, m2_path, pursuers, goal_r=0.30,
                 expert_device="cpu", switch_cost=0.01, hold_high_steps=2,
                 run_both=True, seed0=0, start_expert=M2, max_switches=0,
                 lure_max=450, frame_stack=3, m2_dodge_fn=None):
        super().__init__()
        self.env = make_env_cfg(pursuers, goal_r)
        self.pursuers = int(pursuers)
        self.switch_cost = float(switch_cost)
        # The scheduler resolves the stronger starting expert independently
        # for every scenario/tier from the paired 20-case validation results.
        self.start_expert = int(start_expert)
        self.max_switches = int(max_switches)   # 0 = unlimited
        self.hold_high_steps = max(1, int(hold_high_steps))
        self.frame_stack = max(1, int(frame_stack))
        # Stepping the idle expert too keeps its LSTM state coherent, so a
        # switch does not hand control to a policy with a stale hidden state.
        self.run_both = bool(run_both)

        self.lure_max = int(lure_max)
        self._m2_dodge_fn = m2_dodge_fn or h.prim_dodge
        self.base = LureBase(lure_max=self.lure_max)
        self.m1 = self._load(m1_path, expert_device, (2, 2, 3, 3), "M1")
        self.m2 = self._load(m2_path, expert_device, (4, 2, 3, 3), "M2")

        self.action_space = gym.spaces.Discrete(2)
        # One frame is 67D:
        #   46 shared/state values + 21 expert-candidate values.
        # The default three-frame history therefore produces 201D.
        self.meta_frame_dim = 67
        self.observation_space = gym.spaces.Box(
            -10, 10, (self.meta_frame_dim * self.frame_stack,),
            dtype=np.float32)
        self._meta_frames = deque(maxlen=self.frame_stack)

        self._ep_seed = int(seed0)
        self.total_bottom_steps = 0
        self._switch_times = []
        self.render_mode = None

    @staticmethod
    def _load(path, device, expected_nvec, label):
        try:
            from sb3_contrib import RecurrentPPO as Algo
        except Exception:
            from stable_baselines3 import PPO as Algo
        model = Algo.load(path, device=device)
        obs_shape = tuple(getattr(model.observation_space, "shape", ()))
        nvec = tuple(int(x) for x in
                     np.asarray(getattr(model.action_space, "nvec", ())).reshape(-1))
        if obs_shape != (41,):
            raise RuntimeError(f"{label} expert observation mismatch: {obs_shape} != (41,)")
        if nvec != tuple(expected_nvec):
            raise RuntimeError(
                f"{label} expert action mismatch: {nvec} != {tuple(expected_nvec)}")
        return model

    def _pose(self):
        raw = self.env.unwrapped if hasattr(self.env, "unwrapped") else self.env
        p = h._pose_sensor(raw)
        if p is None:
            return 0.0, 0.0, 0.0, 1.0
        e, yaw, _ = p
        bound = float(getattr(raw.params, "bound_r", 3.6))
        return (float(e[0]) / bound, float(e[1]) / bound,
                math.sin(yaw), math.cos(yaw))

    def _obs_m1(self, obs, sn):
        """41-dim in hier_pe_v1.HierEnv._hl_obs format."""
        px, py, sy, cy = self._pose()
        extra = np.array([
            sn["dg"] / 10.0, sn["clearance"] / 1.5,
            1.0 if sn["blockers"] else 0.0,
            min(sn["dmin"], 5.0) / 5.0,
            1.0 if self._m1_prim == 0 else 0.0,
            1.0 if self._m1_prim == 1 else 0.0,
            min(self._m1_elapsed, 600) / 600.0,
            self._t / float(EP_STEPS),
            px, py, sy, cy,
        ], dtype=np.float32)
        return np.concatenate([np.asarray(obs, dtype=np.float32).reshape(-1)[:29], extra])

    def _obs_m2(self, obs, sn):
        """41-dim in hier_m2_selector.M2SelectorEnv._hl_obs format."""
        px, py, sy, cy = self._pose()
        extra = np.array([
            sn["dg"] / 10.0, sn["clearance"] / 1.5,
            1.0 if sn["blockers"] else 0.0,
            min(sn["dmin"], 5.0) / 5.0,
            1.0 if self.base.phase == LureBase.PHASE_LURE else 0.0,
            1.0 if self.base.phase == LureBase.PHASE_DODGE else 0.0,
            min(self.base.t, 600) / 600.0,
            1.0 if self.base.exhausted else 0.0,
            px, py, sy, cy,
        ], dtype=np.float32)
        return np.concatenate([np.asarray(obs, dtype=np.float32).reshape(-1)[:29], extra])

    def _switch_base46(self, obs, sn):
        """46 shared geometry/state values used at every meta frame."""
        px, py, sy, cy = self._pose()
        extra = np.array([
            sn["dg"] / 10.0, sn["clearance"] / 1.5,
            1.0 if sn["blockers"] else 0.0,
            min(sn["dmin"], 5.0) / 5.0,
            px, py, sy, cy,
            # M1 side
            1.0 if self._m1_prim == 0 else 0.0,
            min(self._m1_elapsed, 600) / 600.0,
            # M2 side
            1.0 if self.base.phase == LureBase.PHASE_LURE else 0.0,
            1.0 if self.base.phase == LureBase.PHASE_DODGE else 0.0,
            min(self.base.t, 600) / 600.0,
            1.0 if self.base.exhausted else 0.0,
            # switch state
            float(self._active),
            min(self._active_hold, 40) / 40.0,
            self._t / float(EP_STEPS),
        ], dtype=np.float32)
        out = np.concatenate([
            np.asarray(obs, dtype=np.float32).reshape(-1)[:29], extra])
        if out.shape != (46,) or not np.all(np.isfinite(out)):
            raise RuntimeError(f"invalid Switch base frame: {out.shape}")
        return out

    @staticmethod
    def _one_hot(value, size):
        out = np.zeros(int(size), dtype=np.float32)
        out[int(np.clip(int(value), 0, int(size) - 1))] = 1.0
        return out

    @staticmethod
    def _copy_state(state):
        if state is None:
            return None
        if isinstance(state, tuple):
            return tuple(np.asarray(x).copy() for x in state)
        return np.asarray(state).copy()

    def _predict_preview(self, model, obs, state):
        """Predict without committing the externally-owned recurrent state."""
        try:
            act, next_state = model.predict(
                obs, state=self._copy_state(state),
                episode_start=np.array([self._ep_start], dtype=bool),
                deterministic=True)
        except TypeError:
            act, next_state = model.predict(obs, deterministic=True)
        return np.asarray(act).reshape(-1), next_state

    def _m1_request(self, act):
        want, side_i, bias_i, speed_i = (
            int(act[0]), int(act[1]), int(act[2]), int(act[3]))
        if want != self._m1_prim and self._m1_hold < MIN_HOLD:
            want = self._m1_prim
        side = -1.0 if side_i == 0 else 1.0
        return {"prim": M1_ACT[want], "prim_i": want, "side": side,
                "bias": BIASES[bias_i], "speed": SPEEDS[speed_i]}

    def _m2_request(self, act):
        a0, side_i, bias_i, speed_i = (
            int(act[0]), int(act[1]), int(act[2]), int(act[3]))
        side = -1.0 if side_i == 0 else 1.0
        return {"prim": M2_ACT[a0], "prim_i": a0, "side": side,
                "bias": BIASES[bias_i], "speed": SPEEDS[speed_i]}

    def _prepare_candidates(self):
        """Preview both policies once; committing happens in ``step`` only."""
        sn = h.sense(self._obs)
        a1, s1 = self._predict_preview(
            self.m1, self._obs_m1(self._obs, sn), self._m1_state)
        a2, s2 = self._predict_preview(
            self.m2, self._obs_m2(self._obs, sn), self._m2_state)
        self._pending = {
            "m1_action": a1, "m2_action": a2,
            "m1_state": s1, "m2_state": s2,
            "m1_req": self._m1_request(a1),
            "m2_req": self._m2_request(a2),
        }
        return self._pending

    def _commit_candidates(self):
        pending = self._pending if self._pending is not None else self._prepare_candidates()
        self._m1_state = pending["m1_state"]
        self._m2_state = pending["m2_state"]
        want = int(pending["m1_req"]["prim_i"])
        if want != self._m1_prim:
            self._m1_prim = want
            self._m1_elapsed = 0
            self._m1_hold = 0
        self._m2_action_counts[pending["m2_req"]["prim"]] += 1
        self._ep_start = False
        self._pending = None
        return pending["m1_req"], pending["m2_req"]

    def _preview_m1_command(self, req, sn):
        # This is exactly the unconditional reflex used by native HierEnv M1.
        if sn["dmin"] < h.DODGE_R:
            return h.prim_dodge(sn)
        if req["prim"] == "lure":
            return h.prim_lure(sn, req["side"], back=0.2,
                               speed=req["speed"])
        return h.prim_sprint(sn, bias=req["bias"], speed=req["speed"])

    def _preview_m2_command(self, req, sn):
        # keep_base is stateful.  Snapshot it so observation construction never
        # consumes the lure budget or changes the phase.
        if req["prim"] == "keep_base":
            state = (self.base.side, self.base.t,
                     self.base.exhausted, self.base.phase)
            try:
                act, _ = self.base.tick(sn)
            finally:
                (self.base.side, self.base.t,
                 self.base.exhausted, self.base.phase) = state
            return act
        if req["prim"] == "lure":
            return h.prim_lure(sn, req["side"], speed=req["speed"])
        if req["prim"] == "dodge":
            return self._m2_dodge_fn(sn)
        return h.prim_sprint(sn, bias=req["bias"], speed=req["speed"])

    def _candidate21(self, sn, pending=None):
        pending = pending or self._pending or self._prepare_candidates()
        r1, r2 = pending["m1_req"], pending["m2_req"]
        max_bias = max(1e-6, max(abs(float(x)) for x in BIASES))
        max_speed = max(1e-6, max(abs(float(x)) for x in SPEEDS))
        m1f = np.concatenate([
            self._one_hot(r1["prim_i"], 2),
            np.array([r1["side"], r1["bias"] / max_bias,
                      r1["speed"] / max_speed], dtype=np.float32),
        ])
        m2f = np.concatenate([
            self._one_hot(r2["prim_i"], 4),
            np.array([r2["side"], r2["bias"] / max_bias,
                      r2["speed"] / max_speed], dtype=np.float32),
        ])
        c1 = np.asarray(self._preview_m1_command(r1, sn), dtype=np.float32).reshape(3)
        c2 = np.asarray(self._preview_m2_command(r2, sn), dtype=np.float32).reshape(3)
        out = np.concatenate([m1f, m2f, c1, c2, c2 - c1])
        if out.shape != (21,) or not np.all(np.isfinite(out)):
            raise RuntimeError(f"invalid expert candidate frame: {out.shape}")
        return out

    def _meta_frame(self, pending=None):
        sn = h.sense(self._obs)
        out = np.concatenate([
            self._switch_base46(self._obs, sn),
            self._candidate21(sn, pending=pending),
        ]).astype(np.float32, copy=False)
        if out.shape != (self.meta_frame_dim,) or not np.all(np.isfinite(out)):
            raise RuntimeError(f"invalid Switch meta frame: {out.shape}")
        return out

    def _stacked_obs(self):
        out = np.concatenate(tuple(self._meta_frames)).astype(
            np.float32, copy=False)
        expected = self.meta_frame_dim * self.frame_stack
        if out.shape != (expected,) or not np.all(np.isfinite(out)):
            raise RuntimeError(f"invalid stacked Switch observation: {out.shape}")
        return out

    def _reset_expert_state(self):
        # HierEnv starts at prim=sprint(1); mirror that so M1 sees what it saw
        # during its own training.
        self._m1_prim = 1
        self._m1_elapsed = 0
        self._m1_hold = 0
        self._m1_state = None      # LSTM hidden state
        self._m2_state = None
        self._pending = None
        self.base.reset()

    def reset(self, *, seed=None, options=None):
        if seed is None:
            seed = self._ep_seed
            self._ep_seed += 1
        obs, _ = self.env.reset(seed=int(seed) % 2000000000)

        self._t = 0
        self._active = self.start_expert
        self._active_hold = 0
        self._switches = 0
        self._switch_times = []
        self._meta_steps = 0
        self._expert_steps = [0, 0]
        self._m2_action_counts = {v: 0 for v in M2_ACT.values()}
        self._ep_start = True
        self._reset_expert_state()

        self._obs = obs
        sn = h.sense(obs)
        self._phi = h.phi(sn)
        self._prepare_candidates()
        frame = self._meta_frame()
        self._meta_frames.clear()
        for _ in range(self.frame_stack):
            self._meta_frames.append(frame.copy())
        info = {
            "switch_meta_frame_dim": self.meta_frame_dim,
            "switch_frame_stack": self.frame_stack,
            "switch_obs_dim": self.meta_frame_dim * self.frame_stack,
            "switch_hold_high_steps": self.hold_high_steps,
            "resolved_lure_max": self.lure_max,
        }
        return self._stacked_obs().copy(), info

    def get_total_bottom_steps(self):
        return int(self.total_bottom_steps)

    def set_total_bottom_steps(self, value):
        self.total_bottom_steps = int(value)

    def _execute_m1_low(self, req, sn):
        return self._preview_m1_command(req, sn)

    def _execute_m2_low(self, req, sn):
        # Strict M2SelectorEnv parity: explicit sprint/lure actions are not
        # replaced by M1's unconditional dodge reflex.  The Base advances once
        # on every physical step, including while an explicit action drives.
        if req["prim"] == "keep_base":
            act, _ = self.base.tick(sn)
            return act
        act = self._preview_m2_command(req, sn)
        self.base.tick(sn)
        return act

    def step(self, action):
        choice = int(np.asarray(action).reshape(-1)[0])

        # Anti-chatter: honour a minimum dwell time on the current expert.
        if choice != self._active and self._active_hold < self.hold_high_steps:
            choice = self._active
        # Hard cap on handovers. Both experts need an uninterrupted stretch to
        # be any good -- M2's Base commits to a lure that only pays off if it
        # runs to completion, and M1 is a pure sprint. Chattering produces a
        # trajectory worse than either expert alone.
        if (choice != self._active and self.max_switches
                and self._switches >= self.max_switches):
            choice = self._active

        switched = choice != self._active
        if switched:
            self._active = choice
            self._active_hold = 0
            self._switches += 1
            self._switch_times.append(int(self._t))

        term = trunc = False
        info = {}
        low_steps = 0
        rewards = []
        actual_high = 0
        for _ in range(self.hold_high_steps):
            req_m1, req_m2 = self._commit_candidates()
            req = req_m1 if self._active == M1 else req_m2
            sn = h.sense(self._obs)

            for _ in range(DECIDE_EVERY):
                if self._active == M1:
                    act = self._execute_m1_low(req, sn)
                    # The idle M2 Base still follows physical episode time.
                    self.base.tick(sn)
                else:
                    act = self._execute_m2_low(req, sn)

                raw = (self.env.unwrapped if hasattr(self.env, "unwrapped")
                       else self.env)
                act, fired = h.boundary_clamp(act, raw)
                if fired:
                    self.base.exhaust()

                self._obs, _, term, trunc, info = self.env.step(act)
                self._t += 1
                self.total_bottom_steps += 1
                low_steps += 1
                self._m1_elapsed += 1
                self._m1_hold += 1
                self._expert_steps[self._active] += 1
                if term or trunc:
                    break
                sn = h.sense(self._obs)

            # Each expert decision contributes once, including a partial last block.
            new_phi = h.phi(h.sense(self._obs))
            rewards.append(0.997 * new_phi - self._phi)
            self._phi = new_phi
            actual_high += 1
            if term or trunc:
                break
            self._prepare_candidates()

        self._active_hold += actual_high
        self._meta_steps += 1

        sn2 = h.sense(self._obs)
        done = bool(term or trunc)
        if done:
            outcome = ("goal" if info.get("done_goal") else "caught" if info.get("done_caught")
                       else "oob" if info.get("done_oob") else "timeout")
            info["outcome"] = outcome
            rewards[-1] += {"goal": 10., "caught": -10., "oob": -10., "timeout": -2.}[outcome]
            tot = max(1, sum(self._expert_steps))
            info["m1_steps"] = self._expert_steps[M1]
            info["m2_steps"] = self._expert_steps[M2]
            info["m2_share"] = self._expert_steps[M2] / tot
            info["switches"] = self._switches
            info["switch_times"] = list(self._switch_times)
            info["first_switch_bottom_step"] = (
                self._switch_times[0] if self._switch_times else None)
            info["m2_actions"] = dict(self._m2_action_counts)

        info["expert_rewards"] = tuple(rewards)
        info["switch_penalty"] = self.switch_cost if switched else 0.0
        r = sum(rewards) - info["switch_penalty"]
        info["active"] = self._active
        info["requested_active"] = int(np.asarray(action).reshape(-1)[0])
        info["high_steps_this_meta"] = actual_high
        info["bottom_steps_this_meta"] = low_steps
        info["bottom_steps_this_high"] = low_steps
        info["total_bottom_steps"] = self.total_bottom_steps
        if self._pending is None:
            # A terminal transition still needs a valid Gym observation.  The
            # preview is not committed, and reset discards it immediately.
            self._prepare_candidates()
        self._meta_frames.append(self._meta_frame())
        return (self._stacked_obs().copy(), float(r), bool(term), bool(trunc),
                info)

    def close(self):
        self.env.close()


def build(args):
    _apply_env_knobs(args.difficulty, args.capture_r)
    # Patch prim_dodge BEFORE the module-level aliases are used. The 1v1 sweep
    # found 1.10 lifts the old M2 from 68 to 79 goal and, more importantly,
    # its rescue rate on M1's failures from 10/16 to 14/16 (oracle 94% -> 98%).
    _apply_dodge_tangent(args.dodge_tangent)
    m2_dodge_fn = __import__("hier_m2_selector").prim_dodge
    h.prim_dodge = M1_PRIM_DODGE
    _apply_prim_knobs(args.dodge_r, args.clear_lat)
    _apply_phi_weights(args.phi_goal, args.phi_clear)
    lure_max = (450 if int(args.pursuers) == 1 else 0)
    if args.lure_max is not None:
        lure_max = int(args.lure_max)
    return DualExpertSwitchEnv(
        args.m1, args.m2, args.pursuers, goal_r=args.goal_r,
        switch_cost=args.switch_cost, hold_high_steps=args.hold,
        # A coherent hand-over requires both recurrent shadow policies to run.
        run_both=True,
        seed0=(args.seed % 1000) * 1000000,
        start_expert=(M1 if args.start_expert == "m1" else M2),
        max_switches=args.max_switches, lure_max=lure_max,
        expert_device=args.expert_device, frame_stack=args.frame_stack,
        m2_dodge_fn=m2_dodge_fn)


class BottomBudgetCallback:
    """Factory for a true-bottom-step SB3 callback."""

    @staticmethod
    def make(raw_env, target, frequency, run_dir, state_fields):
        from stable_baselines3.common.callbacks import BaseCallback

        class _Callback(BaseCallback):
            def __init__(self):
                super().__init__(verbose=1)
                self.target = int(target)
                self.frequency = max(1, int(frequency))
                self.run_dir = Path(run_dir)
                current = int(raw_env.get_total_bottom_steps())
                self.next_boundary = (
                    current // self.frequency + 1) * self.frequency
                self.last_bottom = current

            @staticmethod
            def _write_atomic(path, payload):
                path = Path(path)
                tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
                tmp.write_text(json.dumps(payload, indent=2) + "\n",
                               encoding="utf-8")
                os.replace(tmp, path)

            def _save(self, boundary, actual):
                stem = self.run_dir / f"ckpt_bottom_{int(boundary):09d}"
                payload = dict(state_fields())
                payload.update({
                    "checkpoint_bottom_boundary": int(boundary),
                    "actual_bottom_steps": int(actual),
                    "ppo_num_timesteps": int(self.model.num_timesteps),
                })
                # Publish the sidecar first, then atomically expose the ZIP.
                # A preemption can therefore never leave a visible partial ZIP
                # that the restart scheduler mistakes for a valid checkpoint.
                self._write_atomic(Path(str(stem) + ".state.json"), payload)
                tmp_stem = stem.with_name(
                    f".{stem.name}.{os.getpid()}.tmp")
                tmp_zip = Path(str(tmp_stem) + ".zip")
                self.model.save(str(tmp_zip))
                os.replace(tmp_zip, Path(str(stem) + ".zip"))
                self._write_atomic(self.run_dir / "training_progress.json",
                                   payload)
                print(f"[ckpt] boundary={boundary} actual_bottom={actual} "
                      f"meta={self.model.num_timesteps}", flush=True)

            def _on_step(self):
                actual = int(raw_env.get_total_bottom_steps())
                self.last_bottom = actual
                while (actual >= self.next_boundary
                       and self.next_boundary <= self.target):
                    self._save(self.next_boundary, actual)
                    self.next_boundary += self.frequency
                return actual < self.target

        return _Callback()


def run_train(args):
    import torch
    torch_threads = int(os.environ.get("DIFFICULTY18_TORCH_THREADS", "4"))
    torch.set_num_threads(torch_threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    from stable_baselines3 import PPO
    from stable_baselines3.common.monitor import Monitor
    policy = "MlpPolicy"
    algo = "PPO"

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    raw_env = build(args)
    if args.eps_start > 0:
        print("[contract] --eps_* accepted for scheduler compatibility but "
              "disabled: hidden env-side action replacement is invalid PPO",
              flush=True)
    if args.no_run_both:
        print("[contract] --no_run_both ignored: coherent recurrent shadow "
              "states require both experts", flush=True)
    env = Monitor(raw_env, filename=str(out / "monitor.csv"),
                  info_keywords=("outcome", "m2_share", "switches"),
                  override_existing=not bool(args.resume))

    if args.resume:
        state_path = args.resume_state
        if not state_path:
            resume_text = str(args.resume)
            state_path = ((resume_text[:-4] if resume_text.endswith(".zip")
                           else resume_text) + ".state.json")
        state = json.loads(Path(state_path).read_text(encoding="utf-8"))
        model = PPO.load(args.resume, env=env, device=args.device)
        raw_env.set_total_bottom_steps(int(state["actual_bottom_steps"]))
        monitor_path = out / "monitor.csv"
        if monitor_path.is_file():
            completed_episodes = sum(
                1 for line in monitor_path.read_text(encoding="utf-8").splitlines()
                if line and not line.startswith("#")) - 1
            raw_env._ep_seed += max(0, completed_episodes)
        recorded_meta = int(state.get("ppo_num_timesteps", model.num_timesteps))
        if int(model.num_timesteps) != recorded_meta:
            raise RuntimeError(
                f"resume mismatch: model meta={model.num_timesteps}, "
                f"sidecar meta={recorded_meta}")
        print(f"[resume] {args.resume} actual_bottom={raw_env.total_bottom_steps} "
              f"meta={model.num_timesteps}; continuing from a new episode",
              flush=True)
    else:
        model = PPO(
            policy, env, verbose=1, seed=args.seed,
            n_steps=args.n_steps, batch_size=args.batch_size,
            n_epochs=args.n_epochs, gamma=args.gamma,
            gae_lambda=args.gae_lambda, clip_range=args.clip_range,
            ent_coef=args.ent_coef, learning_rate=args.learning_rate,
            policy_kwargs={
                "net_arch": {"pi": [256, 256], "vf": [256, 256]},
                "activation_fn": torch.nn.SiLU,
            },
            device=args.device,
        )

    (out / "config.json").write_text(json.dumps({
        "algo": algo, "arch": "switch_dual_expert",
        "m1": args.m1, "m2": args.m2,
        "pursuers": args.pursuers, "goal_r": args.goal_r,
        "difficulty": args.difficulty, "capture_r": args.capture_r,
        "dodge_tangent": args.dodge_tangent, "dodge_r": args.dodge_r,
        "clear_lat": args.clear_lat, "phi_goal": args.phi_goal,
        "phi_clear": args.phi_clear, "lure_max": raw_env.lure_max,
        "switch_cost": args.switch_cost, "hold": args.hold,
        "meta_frame_dim": raw_env.meta_frame_dim,
        "frame_stack": raw_env.frame_stack,
        "switch_observation_dim": raw_env.observation_space.shape[0],
        "bottom_steps_per_full_meta": DECIDE_EVERY * args.hold,
        "start_expert": args.start_expert, "max_switches": args.max_switches,
        "forced_exploration_requested": {
            "eps_start": args.eps_start, "eps_end": args.eps_end,
            "eps_decay": args.eps_decay,
        },
        "forced_exploration_effective": False,
        "ent_coef": args.ent_coef,
        "run_both": True, "expert_device": args.expert_device,
        "controller_device": args.device,
        "target_bottom_steps": args.bottom_steps,
        "checkpoint_bottom_steps": args.ckpt_bottom,
        "ppo": {"n_steps": args.n_steps, "batch_size": args.batch_size,
                "n_epochs": args.n_epochs, "gamma": args.gamma,
                "gae_lambda": args.gae_lambda, "clip_range": args.clip_range,
                "learning_rate": args.learning_rate},
        "seed": args.seed,
    }, indent=2), encoding="utf-8")

    target = int(args.bottom_steps)

    def state_fields():
        return {
            "difficulty": args.difficulty,
            "capture_r": args.capture_r,
            "pursuers": args.pursuers,
            "lure_max": raw_env.lure_max,
            "frame_stack": raw_env.frame_stack,
            "hold_high_steps": raw_env.hold_high_steps,
            "resume_starts_new_episode": True,
        }

    callback = BottomBudgetCallback.make(
        raw_env, target, args.ckpt_bottom, out, state_fields)
    while raw_env.get_total_bottom_steps() < target:
        remaining = target - raw_env.get_total_bottom_steps()
        nominal_per_meta = DECIDE_EVERY * raw_env.hold_high_steps
        meta_budget = max(
            args.n_steps,
            int(math.ceil(1.10 * remaining / nominal_per_meta)) + args.n_steps,
        )
        model.learn(
            total_timesteps=meta_budget, callback=callback,
            reset_num_timesteps=False, progress_bar=False)
    model.save(str(out / "final"))
    (out / "final_state.json").write_text(json.dumps({
        "actual_bottom_steps": int(raw_env.total_bottom_steps),
        "ppo_num_timesteps": int(model.num_timesteps),
        "difficulty": args.difficulty,
        "capture_r": args.capture_r,
        "pursuers": args.pursuers,
        "lure_max": raw_env.lure_max,
        "frame_stack": raw_env.frame_stack,
        "hold_high_steps": raw_env.hold_high_steps,
    }, indent=2), encoding="utf-8")
    env.close()


def run_eval(args):
    from stable_baselines3 import PPO

    env = build(args)
    model = PPO.load(args.ckpt, device="cpu")

    rows = []
    agg = {"m1_steps": 0, "m2_steps": 0, "switches": 0}
    m2_actions = {v: 0 for v in M2_ACT.values()}

    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        done = False
        info = {}
        while not done:
            act, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(act)
            done = term or trunc

        rows.append({
            "episode": ep,
            "seed": args.seed + ep,
            "outcome": info.get("outcome", "timeout"),
            "m1_share": round(1.0 - float(info.get("m2_share", 0.0)), 4),
            "m2_share": round(float(info.get("m2_share", 0.0)), 4),
            "switches": int(info.get("switches", 0)),
            "m1_steps": int(info.get("m1_steps", 0)),
            "m2_steps": int(info.get("m2_steps", 0)),
            "first_switch_bottom_step": info.get("first_switch_bottom_step"),
            "switch_times": info.get("switch_times", []),
            "bottom_steps": int(info.get("m1_steps", 0))
                            + int(info.get("m2_steps", 0)),
        })
        for k in agg:
            agg[k] += int(info.get(k, 0))
        for k, v in (info.get("m2_actions") or {}).items():
            m2_actions[k] = m2_actions.get(k, 0) + v
        print(f"ep{ep}: {rows[-1]['outcome']} "
              f"m2_share={rows[-1]['m2_share']:.2f} "
              f"switches={rows[-1]['switches']}", flush=True)

    env.close()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summ = {k: sum(1 for r in rows if r["outcome"] == k)
            for k in ("goal", "caught", "oob", "timeout")}
    tot = max(1, agg["m1_steps"] + agg["m2_steps"])
    summ.update({
        "episodes": len(rows),
        "m1_steps": agg["m1_steps"], "m2_steps": agg["m2_steps"],
        "m2_share": round(agg["m2_steps"] / tot, 4),
        "total_switches": agg["switches"],
        "episodes_using_m2": sum(1 for r in rows if r["m2_share"] > 0.01),
        "m2_actions": m2_actions,
        "pursuers": args.pursuers,
        "lure_max": env.lure_max,
        "meta_frame_dim": env.meta_frame_dim,
        "frame_stack": env.frame_stack,
        "observation_dim": env.observation_space.shape[0],
        "dodge_tangent": args.dodge_tangent,
        "difficulty": args.difficulty, "capture_r": args.capture_r,
        "start_expert": args.start_expert, "max_switches": args.max_switches,
        "switch_cost": args.switch_cost, "hold": args.hold,
        "seed_start": args.seed, "ckpt": args.ckpt,
    })
    (out / "summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    with (out / "episodes.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(summ), flush=True)


def run_smoke(args):
    env = build(args)
    rows = []
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        expected = 67 * int(args.frame_stack)
        if not np.isfinite(obs).all() or obs.shape != (expected,):
            raise RuntimeError(f"invalid switch observation: shape={obs.shape}")
        done = False
        steps = 0
        info = {}
        while not done:
            obs, _, term, trunc, info = env.step(steps % 2)
            if not np.isfinite(obs).all():
                raise RuntimeError("non-finite switch observation")
            done = bool(term or trunc)
            steps += 1
        rows.append({"episode": ep, "outcome": info.get("outcome"),
                     "switches": info.get("switches"),
                     "m2_share": info.get("m2_share")})
    bottom_steps = env.total_bottom_steps
    lure_max = env.lure_max
    env.close()
    print(json.dumps({"smoke": "ok", "episodes": rows,
                      "bottom_steps": bottom_steps,
                      "observation_dim": 67 * int(args.frame_stack),
                      "lure_max": lure_max}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["train", "eval", "smoke"])
    ap.add_argument("--m1", required=True)
    ap.add_argument("--m2", required=True)
    ap.add_argument("--pursuers", type=int, default=1)
    ap.add_argument("--goal_r", type=float, default=0.30)
    ap.add_argument("--difficulty", type=float, default=0.40)
    ap.add_argument("--capture_r", type=float, default=None)
    ap.add_argument("--dodge_tangent", type=float, default=1.10,
                    help="prim_dodge tangent gain. 1.10 (not the upstream 0.8) "
                         "is the default here: the 1v1 sweep showed it raises "
                         "M2's rescue rate on M1 failures from 10/16 to 14/16")
    ap.add_argument("--bottom_steps", type=int, default=None)
    ap.add_argument("--ckpt_bottom", type=int, default=250_000)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--seed", type=int, default=2026082600)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--resume_state", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--expert_device", default="cpu")
    ap.add_argument("--switch_cost", type=float, default=0.01,
                    help="reward penalty per expert switch; keep small")
    ap.add_argument("--hold", type=int, default=2,
                    help="expert high-level steps executed per Switch action")
    ap.add_argument("--start_expert", choices=["m1", "m2"], default="m2",
                    help="tier-specific expert that owns the first meta block")
    ap.add_argument("--max_switches", type=int, default=2,
                    help="hard cap on handovers per episode; 0 = unlimited")
    ap.add_argument("--eps_start", type=float, default=0.0,
                    help="deprecated compatibility flag; exploration is disabled")
    ap.add_argument("--eps_end", type=float, default=0.02)
    ap.add_argument("--eps_decay", type=int, default=100000)
    ap.add_argument("--ent_coef", type=float, default=0.01,
                    help="higher than usual to resist collapsing onto M1")
    ap.add_argument("--no_run_both", action="store_true",
                    help="skip the idle expert's forward pass (faster, staler LSTM)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lure_max", type=int, default=None,
                    help="auto: 450 for 1v1, 0 for 1v2")
    ap.add_argument("--frame_stack", type=int, default=3)
    ap.add_argument("--dodge_r", type=float, default=1.05)
    ap.add_argument("--clear_lat", type=float, default=1.10)
    ap.add_argument("--phi_goal", type=float, default=0.20)
    ap.add_argument("--phi_clear", type=float, default=0.30)
    ap.add_argument("--n_steps", type=int, default=1024)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--n_epochs", type=int, default=5)
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--gae_lambda", type=float, default=0.95)
    ap.add_argument("--clip_range", type=float, default=0.15)
    ap.add_argument("--learning_rate", type=float, default=1e-4)
    args = ap.parse_args()
    if getattr(args, 'mode', 'train') == 'train' and not (
            getattr(args, 'steps', None) or getattr(args, 'bottom_steps', None)):
        ap.error('Provide the training duration at launch')

    if args.mode == "train":
        run_train(args)
    elif args.mode == "eval":
        run_eval(args)
    else:
        run_smoke(args)


if __name__ == "__main__":
    main()
