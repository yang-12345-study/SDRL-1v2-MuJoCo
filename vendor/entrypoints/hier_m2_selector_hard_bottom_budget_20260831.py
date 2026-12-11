"""M2 Selector: Base + 三底层动作选择器

架构：
  Base 持续运行（三阶段 FSM），策略每 DECIDE_EVERY 步决策一次：
    - 0: keep_base   保持 Base 控制
    - 1: sprint      接管，执行冲刺
    - 2: lure        接管，执行调虎
    - 3: dodge       接管，执行闪避
  + 动作参数 [side, bias, speed]

关键改进 vs hier_pe_v1.py 的 M2:
  - 动作空间: [4,2,3,3] vs [3,3]，可直接选 primitive
  - 无 veto_cost 惩罚
  - Base 状态完全可观测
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

ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path(".")
sys.path[:0] = [str(ROOT / "common"), str(ROOT / "wrappers"), str(ROOT / "entrypoints")]

# 从 hier_pe_v1 导入可复用组件
try:
    from hier_pe_v1 import (
        SPEEDS, BIASES, DECIDE_EVERY, MIN_HOLD, EP_STEPS, DODGE_R, CLEAR_LAT,
        sense, prim_sprint, prim_lure, prim_dodge, boundary_clamp, phi,
        make_env, truth_sense, _pose_truth, _pose_sensor
    )
except ImportError as exc:
    raise SystemExit(
        f"cannot import hier_pe_v1 ({exc}); launch via run_m2sel.sh so that "
        "PYTHONPATH includes the entrypoints dir"
    )

import gymnasium as _gym


LURE_MAX = int(os.environ.get("LURE_MAX", "450"))

# Env knobs. hier_pe_v1.make_env hardcodes difficulty=0.40 and leaves capture_r
# at the scene default (0.60), which is what the hier_round gate used. The
# pure_action_selector runs use 0.75 / 0.25 instead, so both are configurable
# here to keep results comparable across runs.
ENV_DIFFICULTY = 0.40
ENV_CAPTURE_R = None


def _apply_env_knobs(difficulty, capture_r):
    global ENV_DIFFICULTY, ENV_CAPTURE_R
    ENV_DIFFICULTY = float(difficulty)
    ENV_CAPTURE_R = None if capture_r is None else float(capture_r)


def _apply_phi_weights(w_goal, w_clear):
    """Override the shaping potential phi = -w_goal*d_goal + w_clear*clearance.

    Upstream is (0.2, 0.3). Per high-level step the goal term moves by about
    0.2*0.3m = 0.06, while clearance swings by up to 0.3*1.1 = 0.33 when a
    blocker appears or clears -- 5.5x more. With one pursuer blockers are rare
    so clearance sits pinned at CLEAR_LAT and contributes little gradient; with
    two it toggles constantly, so shaping rewards lateral separation (dodging)
    far more than goal progress.
    """
    import hier_pe_v1 as _h

    w_goal = float(w_goal)
    w_clear = float(w_clear)
    if abs(w_goal - 0.2) < 1e-9 and abs(w_clear - 0.3) < 1e-9:
        return  # upstream default

    def phi_tuned(sn):
        return -w_goal * sn["dg"] + w_clear * sn["clearance"]

    _h.phi = phi_tuned
    globals()["phi"] = phi_tuned


def _apply_prim_knobs(dodge_r, clear_lat):
    """Override the two shared primitive constants.

    Both live as module globals in hier_pe_v1 AND as imported names here, so
    both namespaces need patching:
      DODGE_R   -> read by LureBase.tick (this module) for the dodge reflex
      CLEAR_LAT -> read inside sense() (hier_pe_v1) to decide what counts as
                   a blocker, and as the clearance fallback

    sense() also caps clearance at a hardcoded 1.5, which would swallow any
    CLEAR_LAT above that, so the cap scales with the gate. Mirrors the logic in
    eval_runtime_sweep.make_sense, which produced the 1v1 tangent finding.
    """
    import hier_pe_v1 as _h

    dodge_r = float(dodge_r)
    clear_lat = float(clear_lat)
    cap = max(1.5, clear_lat)

    _h.DODGE_R = dodge_r
    _h.CLEAR_LAT = clear_lat
    globals()["DODGE_R"] = dodge_r
    globals()["CLEAR_LAT"] = clear_lat

    if abs(clear_lat - 1.1) < 1e-9:
        return  # gate unchanged, keep the upstream sense()

    def sense_tuned(obs):
        obs = np.asarray(obs, dtype=np.float32).reshape(-1)[:29]
        goal = _h._slot(obs, 0)
        gb = goal["bearing"] if goal else 0.0
        dg = goal["dist"] if goal else 6.0
        threats = [t for t in (_h._slot(obs, 1), _h._slot(obs, 2)) if t is not None]
        blockers = []
        for t in threats:
            along = t["dist"] * math.cos(t["bearing"] - gb)
            lat = t["dist"] * math.sin(t["bearing"] - gb)
            if 0.4 < along < dg + 0.6 and abs(lat) < clear_lat and t["dist"] < 4.5:
                blockers.append((along, lat, t["dist"]))
        dmin = min([t["dist"] for t in threats], default=999.0)
        clearance = (min([abs(b[1]) for b in blockers], default=clear_lat)
                     if blockers else clear_lat)
        return {"gb": gb, "dg": dg, "threats": threats, "blockers": blockers,
                "dmin": dmin, "clearance": min(clearance, cap)}

    _h.sense = sense_tuned
    globals()["sense"] = sense_tuned


def _apply_dodge_tangent(gain):
    """Override prim_dodge's tangent gain (upstream hardcodes 0.8).

    The 1v1 runtime sweep found 1.10 worth +11 goal on the old M2 -- more
    goal-ward slip while evading instead of pure retreat. Both this module and
    hier_pe_v1 must see the patched version, since the Base calls it too.
    """
    import hier_pe_v1 as _h

    gain = float(gain)
    if abs(gain - 0.8) < 1e-9:
        return  # upstream default, nothing to patch

    def prim_dodge_tuned(sn):
        ts = sn["threats"]
        if not ts:
            return _h.prim_sprint(sn)
        t = min(ts, key=lambda x: x["dist"])
        away = t["bearing"] + math.pi
        tang = away + math.pi / 2.0
        if math.cos(tang - sn["gb"]) < 0:
            tang = away - math.pi / 2.0
        bx = math.cos(away) + gain * math.cos(tang)
        by = math.sin(away) + gain * math.sin(tang)
        return _h._feasible(math.atan2(by, bx), 1.0)

    _h.prim_dodge = prim_dodge_tuned
    globals()["prim_dodge"] = prim_dodge_tuned


def make_env_cfg(pursuers, goal_r):
    """Same as hier_pe_v1.make_env but honours ENV_DIFFICULTY / ENV_CAPTURE_R."""
    import dataclasses

    from night_diagnostics import _params
    from isaac_car_1v2_mecanum_heading_env_v4 import IsaacCar1v2MecanumEnv
    from v2_isaac_obs import IsaacFieldFusionV2Mixin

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
        for k, v in fields.items():
            setattr(p, k, v)
    return Env(mode="model1", difficulty=ENV_DIFFICULTY,
               max_episode_steps=EP_STEPS, params=p, render=False)


class LureBase:
    """三阶段 FSM Base：lure -> sprint -> dodge

    与 train_m2_lure_residual.py 的 _model2_base_action 同构，
    但状态对外暴露，供策略观测。
    """

    PHASE_LURE = 1
    PHASE_SPRINT = 2
    PHASE_DODGE = 3

    def __init__(self, lure_max=LURE_MAX):
        self.lure_max = lure_max
        self.reset()

    def reset(self):
        self.side = 0.0
        self.t = 0
        self.exhausted = False
        self.phase = self.PHASE_SPRINT

    def exhaust(self):
        """边界层触发时调用，放弃 lure 预算。"""
        self.exhausted = True

    def tick(self, sn):
        """推进一个低层步，返回 (action, phase)。Base 始终在跑。"""
        self.t += 1

        if sn["dmin"] < DODGE_R:
            self.phase = self.PHASE_DODGE
            return prim_dodge(sn), self.phase

        if sn["blockers"] and self.t < self.lure_max and not self.exhausted:
            self.phase = self.PHASE_LURE
            if self.side == 0.0:
                mean_lat = sum(b[1] for b in sn["blockers"]) / len(sn["blockers"])
                self.side = -1.0 if mean_lat > 0 else 1.0
            return prim_lure(sn, self.side), self.phase

        self.phase = self.PHASE_SPRINT
        bias = 0.0
        if sn["blockers"]:
            mean_lat = sum(b[1] for b in sn["blockers"]) / len(sn["blockers"])
            bias = -0.45 if mean_lat > 0 else 0.45
        return prim_sprint(sn, bias=bias), self.phase


class M2SelectorEnv(_gym.Env):
    """M2 Selector 高层环境：Base + 三底层动作选择。

    动作空间：MultiDiscrete([4, 2, 3, 3])
      [0] action_type: 0=keep_base, 1=sprint, 2=lure, 3=dodge
      [1] side: 0=left(-1), 1=right(1)
      [2] bias: 0=-0.45, 1=0.0, 2=0.45
      [3] speed: 0=0.55, 1=0.8, 2=1.0

    观测空间：field_fusion(29) + 威胁几何(6) + Base状态(6) = 41 维
    """
    metadata = {"render_modes": []}

    def __init__(self, pursuers, goal_r, seed0=0, use_truth=False,
                 lure_max=None):
        super().__init__()
        self.env = make_env_cfg(pursuers, goal_r)
        self.base = LureBase(LURE_MAX if lure_max is None else int(lure_max))
        self.use_truth = use_truth

        self.action_space = _gym.spaces.MultiDiscrete([4, 2, 3, 3])
        self.observation_space = _gym.spaces.Box(-10, 10, (41,), dtype=np.float32)

        self._ep_seed = seed0
        self.render_mode = None
        self.total_bottom_steps = 0

    def _sense_fn(self, obs):
        if self.use_truth:
            raw = self.env.unwrapped if hasattr(self.env, "unwrapped") else self.env
            return truth_sense(raw)
        return sense(obs)

    def _hl_obs(self, obs, sn):
        """构造高层观测：field_fusion(29) + 威胁几何/Base状态/位姿(12) = 41 维。"""
        raw = self.env.unwrapped if hasattr(self.env, "unwrapped") else self.env
        pose = _pose_truth(raw) if self.use_truth else _pose_sensor(raw)
        if pose is not None:
            e, yaw, _ = pose
            bound = float(getattr(raw.params, "bound_r", 3.6))
            px, py = float(e[0]) / bound, float(e[1]) / bound
            sy, cy = math.sin(yaw), math.cos(yaw)
        else:
            px = py = sy = 0.0
            cy = 1.0

        extra = np.array([
            sn["dg"] / 10.0,
            sn["clearance"] / 1.5,
            1.0 if sn["blockers"] else 0.0,
            min(sn["dmin"], 5.0) / 5.0,
            # Base 状态：相位 one-hot + lure 预算 + 是否已耗尽
            1.0 if self.base.phase == LureBase.PHASE_LURE else 0.0,
            1.0 if self.base.phase == LureBase.PHASE_DODGE else 0.0,
            min(self.base.t, 600) / 600.0,
            1.0 if self.base.exhausted else 0.0,
            # 位姿（边界判断用）
            px, py, sy, cy,
        ], dtype=np.float32)

        return np.concatenate([
            np.asarray(obs, dtype=np.float32).reshape(-1)[:29],
            extra
        ])

    def reset(self, *, seed=None, options=None):
        if seed is None:
            seed = self._ep_seed
            self._ep_seed += 1

        obs, _ = self.env.reset(seed=int(seed) % 2000000000)
        self.base.reset()
        self._t = 0
        self._obs = obs

        sn = self._sense_fn(obs)
        self._phi = phi(sn)
        self._prev_action_type = 0

        return self._hl_obs(obs, sn), {}

    def step(self, action):
        action_type, side_i, bias_i, speed_i = map(int, action)
        sn = self._sense_fn(self._obs)

        term = trunc = False
        info = {}

        # 执行 DECIDE_EVERY 步
        # Tally which Base phase ran on each low-level step, so keep_base can be
        # told apart from "behaves like M1's pure sprint".
        phase_steps = {LureBase.PHASE_LURE: 0,
                       LureBase.PHASE_SPRINT: 0,
                       LureBase.PHASE_DODGE: 0}

        for _ in range(DECIDE_EVERY):
            if action_type == 0:  # keep_base
                act, ph = self.base.tick(sn)
                phase_steps[ph] = phase_steps.get(ph, 0) + 1
            else:  # 策略接管
                side = -1.0 if side_i == 0 else 1.0
                bias = BIASES[bias_i]
                speed = SPEEDS[speed_i]

                if action_type == 1:
                    act = prim_sprint(sn, bias=bias, speed=speed)
                elif action_type == 2:
                    act = prim_lure(sn, side, speed=speed)
                else:
                    act = prim_dodge(sn)

                # Base 计时仍然推进（概念上 Base 始终在跑）
                self.base.tick(sn)

            act, fired = boundary_clamp(act, self.env.unwrapped if hasattr(self.env, "unwrapped") else self.env)
            if fired:
                self.base.exhaust()

            self._obs, _, term, trunc, info = self.env.step(act)
            self._t += 1
            self.total_bottom_steps += 1

            if term or trunc:
                break

            sn = self._sense_fn(self._obs)

        # 奖励：terminal + potential shaping（与 hier M1 相同）
        sn2 = self._sense_fn(self._obs)
        new_phi = phi(sn2)
        r = 0.997 * new_phi - self._phi
        self._phi = new_phi

        done = bool(term or trunc)
        if done:
            if info.get("done_goal"):
                r += 10.0
                info["outcome"] = "goal"
            elif info.get("done_caught"):
                r += -10.0
                info["outcome"] = "caught"
            elif info.get("done_oob"):
                r += -10.0
                info["outcome"] = "oob"
            else:
                r += -2.0
                info["outcome"] = "timeout"

        self._prev_action_type = action_type
        info["action_type"] = action_type
        info["base_phase"] = self.base.phase
        info["base_phase_steps"] = phase_steps

        return self._hl_obs(self._obs, sn2), float(r), bool(term), bool(trunc), info

    def close(self):
        self.env.close()


class CurriculumWrapper(_gym.Wrapper):
    """按比例把 reset 种子偏向 hard-seed 邻域。

    hard_ratio=0.0 等价于全分布训练（阶段 1）。
    """

    def __init__(self, env, hard_seeds, hard_ratio=0.7, neighborhood=50, seed=0):
        super().__init__(env)
        self.hard_seeds = list(hard_seeds)
        self.hard_ratio = float(hard_ratio)
        self.neighborhood = int(neighborhood)
        self._rng = np.random.default_rng(seed)

    def reset(self, *, seed=None, options=None):
        if seed is None and self.hard_seeds and self._rng.random() < self.hard_ratio:
            base_seed = int(self._rng.choice(self.hard_seeds))
            offset = int(self._rng.integers(-self.neighborhood, self.neighborhood + 1))
            seed = base_seed + offset
        return self.env.reset(seed=seed, options=options)


def _load_hard_seeds(path):
    """从文件读 hard seed 列表，每行一个整数（允许 '# ' 注释）。"""
    if not path:
        return []
    p = Path(path)
    if not p.exists():
        print(f"[WARN] hard_seeds file not found: {path}", file=sys.stderr)
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            try:
                out.append(int(line.split()[0]))
            except ValueError:
                continue
    return out


ACTION_NAMES = ["keep_base", "sprint", "lure", "dodge"]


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

    env = M2SelectorEnv(args.pursuers, args.goal_r,
                        seed0=(args.seed % 1000) * 1000000,
                        lure_max=args.lure_max)
    env_lure_max = env.base.lure_max

    hard_seeds = _load_hard_seeds(args.hard_seeds)
    if hard_seeds and args.hard_ratio > 0.0:
        env = CurriculumWrapper(env, hard_seeds, hard_ratio=args.hard_ratio, seed=args.seed)
        print(f"[curriculum] {len(hard_seeds)} hard seeds, ratio={args.hard_ratio}", flush=True)

    raw_env = env.unwrapped if hasattr(env, "unwrapped") else env
    env = Monitor(env, filename=str(out / "monitor.csv"), info_keywords=("outcome", "action_type"), override_existing=not bool(args.resume))

    if args.resume:
        model = Algo.load(args.resume, env=env, device="cpu")
        state = json.loads(Path(args.resume_state).read_text(encoding="utf-8"))
        raw_env.total_bottom_steps = int(state["actual_bottom_steps"])
        raw_env._ep_seed += sum(1 for line in (out / "monitor.csv").read_text(encoding="utf-8").splitlines() if line and not line.startswith("#")) - 1
        print(f"[resume] {args.resume}", flush=True)
    else:
        model = Algo(
            policy, env, verbose=1, seed=args.seed,
            n_steps=240, batch_size=120, n_epochs=10,
            gamma=0.997, gae_lambda=0.95, clip_range=0.2,
            ent_coef=args.ent_coef, learning_rate=args.learning_rate,
            policy_kwargs={"net_arch": [128, 128]},
        )
        if args.keep_base_init_bias != 0.0:
            try:
                import torch
                with torch.no_grad():
                    # MultiDiscrete logits are concatenated; action_type is the
                    # first four logits and index 0 means keep_base.
                    model.policy.action_net.bias[:4].zero_()
                    model.policy.action_net.bias[0] = float(args.keep_base_init_bias)
                print(f"[init] keep_base logit bias={args.keep_base_init_bias}", flush=True)
            except Exception as exc:
                raise RuntimeError("failed to initialize keep_base action bias") from exc

    config_path = out / ("config.json" if not args.resume else f"resume_config_{raw_env.total_bottom_steps:09d}.json")
    config_path.write_text(json.dumps({
        "algo": algo_name, "arch": "m2_selector",
        "pursuers": args.pursuers, "goal_r": args.goal_r,
        "decide_every": DECIDE_EVERY,
        "total_high_steps": None if args.bottom_steps is not None else args.steps,
        "target_bottom_steps": args.bottom_steps,
        "checkpoint_bottom_steps": args.ckpt_bottom,
        "torch_threads": torch_threads,
        "torch_interop_threads": int(torch.get_num_interop_threads()),
        "seed": args.seed, "hard_ratio": args.hard_ratio,
        "difficulty": ENV_DIFFICULTY, "capture_r": ENV_CAPTURE_R,
        "dodge_tangent": args.dodge_tangent,
        "lure_max": env_lure_max,
        "dodge_r": args.dodge_r, "clear_lat": args.clear_lat,
        "phi_goal": args.phi_goal, "phi_clear": args.phi_clear,
        "keep_base_init_bias": args.keep_base_init_bias,
        "ent_coef": args.ent_coef,
        "learning_rate": args.learning_rate,
        "resume": args.resume,
    }, indent=2), encoding="utf-8")

    if args.bottom_steps is not None:
        target = int(args.bottom_steps)
        if target <= 0:
            raise ValueError("--bottom_steps must be positive")
        if int(args.ckpt_bottom) <= 0:
            raise ValueError("--ckpt_bottom must be positive")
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
        # Keep this well below --steps so a preempted run leaves usable weights
        # and there are enough points to pick a best checkpoint from.
        ckpt_every = max(1000, min(args.ckpt_every, args.steps // 4))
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

    env = M2SelectorEnv(args.pursuers, args.goal_r, seed0=0,
                        lure_max=args.lure_max)
    model = Algo.load(args.ckpt, device="cpu")

    rows = []
    eff_lure_max = env.base.lure_max   # capture before close()
    action_usage = {k: 0 for k in ACTION_NAMES}
    # What the Base actually did while the policy said keep_base. This is the
    # number that decides whether keep_base behaves like M1 (pure sprint) or
    # like something complementary (lure/dodge).
    base_phase_usage = {"lure": 0, "sprint": 0, "dodge": 0}
    PHASE_NAME = {LureBase.PHASE_LURE: "lure",
                  LureBase.PHASE_SPRINT: "sprint",
                  LureBase.PHASE_DODGE: "dodge"}

    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        state = None
        done = False
        info = {}

        while not done:
            try:
                act, state = model.predict(obs, state=state, deterministic=True)
            except TypeError:
                act, state = model.predict(obs, deterministic=True), None

            action_type = int(act[0])
            action_usage[ACTION_NAMES[action_type]] += 1
            obs, r, term, trunc, info = env.step(act)
            if action_type == 0:
                for ph, n in (info.get("base_phase_steps") or {}).items():
                    name = PHASE_NAME.get(ph)
                    if name:
                        base_phase_usage[name] += n
            done = term or trunc

        rows.append({"episode": ep, "seed": args.seed + ep,
                     "outcome": info.get("outcome", "timeout")})
        print(f"ep{ep}: {info.get('outcome')}", flush=True)

    env.close()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    summ = {k: sum(1 for r in rows if r["outcome"] == k) for k in ("goal", "caught", "oob", "timeout")}
    summ["episodes"] = len(rows)
    summ["action_usage"] = action_usage
    summ["base_phase_usage"] = base_phase_usage
    summ["dodge_tangent"] = args.dodge_tangent
    summ["lure_max"] = eff_lure_max
    summ["dodge_r"] = args.dodge_r
    summ["clear_lat"] = args.clear_lat
    summ["pursuers"] = args.pursuers
    summ["goal_r"] = args.goal_r
    summ["phi_goal"] = args.phi_goal
    summ["phi_clear"] = args.phi_clear
    summ["difficulty"] = ENV_DIFFICULTY
    summ["capture_r"] = ENV_CAPTURE_R
    summ["seed_start"] = args.seed
    summ["ckpt"] = args.ckpt

    (out / "summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    with (out / "episodes.csv").open("w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=["episode", "seed", "outcome"])
        w.writeheader()
        w.writerows(rows)

    print(json.dumps(summ), flush=True)


def run_base_only(args):
    """Run the Base FSM with no policy at all -- the floor for this design.

    keep_base is ~94% of the trained selector's behaviour, so Base's standalone
    score is most of the selector's score. Measuring it needs no weights, which
    makes it the cheapest way to tell whether a Base is viable for a scenario.
    """
    env = M2SelectorEnv(args.pursuers, args.goal_r, lure_max=args.lure_max)
    eff_lure_max = env.base.lure_max
    rows = []
    phase_steps = {"lure": 0, "sprint": 0, "dodge": 0}
    PH = {LureBase.PHASE_LURE: "lure", LureBase.PHASE_SPRINT: "sprint",
          LureBase.PHASE_DODGE: "dodge"}
    keep = np.array([0, 0, 0, 0])  # keep_base every step

    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        done = False
        info = {}
        while not done:
            obs, r, term, trunc, info = env.step(keep)
            for ph, n in (info.get("base_phase_steps") or {}).items():
                name = PH.get(ph)
                if name:
                    phase_steps[name] += n
            done = term or trunc
        rows.append({"episode": ep, "outcome": info.get("outcome", "timeout")})
        print(f"ep{ep}: {rows[-1]['outcome']}", flush=True)

    env.close()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summ = {k: sum(1 for r in rows if r["outcome"] == k)
            for k in ("goal", "caught", "oob", "timeout")}
    tot = max(1, sum(phase_steps.values()))
    summ.update({
        "episodes": len(rows),
        "base_phase_usage": phase_steps,
        "base_phase_frac": {k: round(v / tot, 3) for k, v in phase_steps.items()},
        "lure_max": eff_lure_max,
        "dodge_tangent": args.dodge_tangent,
        "dodge_r": args.dodge_r, "clear_lat": args.clear_lat,
        "pursuers": args.pursuers,
        "goal_r": args.goal_r,
        "difficulty": ENV_DIFFICULTY, "capture_r": ENV_CAPTURE_R,
        "seed_start": args.seed,
    })
    (out / "summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    with (out / "episodes.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["episode", "outcome"])
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(summ), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["train", "eval", "base_only"])
    ap.add_argument("--pursuers", type=int, default=1)
    ap.add_argument("--goal_r", type=float, default=0.30)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--seed", type=int, default=2026082400)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--bottom_steps", type=int, default=None,
                    help="actual low-level simulator-step budget for training")
    ap.add_argument("--ckpt_bottom", type=int, default=250000,
                    help="checkpoint interval in actual low-level steps")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--resume_state", default=None)
    ap.add_argument("--ckpt_every", type=int, default=10000,
                    help="checkpoint interval in high-level steps; clamped to steps//4")
    ap.add_argument("--hard_seeds", default=None)
    ap.add_argument("--hard_ratio", type=float, default=0.0)
    ap.add_argument("--difficulty", type=float, default=0.40,
                    help="env difficulty; 0.40 matches the hier_round gate, 0.75 matches pure_action_selector")
    ap.add_argument("--capture_r", type=float, default=None,
                    help="capture radius override; None keeps the scene default (0.60)")
    ap.add_argument("--dodge_tangent", type=float, default=0.8,
                    help="prim_dodge tangent gain; 1.10 gave +11 goal on old M2 in 1v1")
    ap.add_argument("--phi_goal", type=float, default=0.2,
                    help="weight on -d_goal in the shaping potential")
    ap.add_argument("--phi_clear", type=float, default=0.3,
                    help="weight on clearance in the shaping potential. In 1v2 "
                         "this term dominates (5.5x the goal term's per-step "
                         "swing), which rewards dodging over goal progress")
    ap.add_argument("--dodge_r", type=float, default=1.05,
                    help="distance at which the dodge reflex fires. In 1v2 the "
                         "Base already spends ~45%% of steps dodging, so lowering "
                         "this hands more steps back to sprint")
    ap.add_argument("--clear_lat", type=float, default=1.1,
                    help="lateral half-width for counting a blocker; also the "
                         "clearance fallback in the shaping potential")
    ap.add_argument("--lure_max", type=int, default=None,
                    help="Base lure budget in low-level steps (env LURE_MAX is "
                         "the fallback). 0 disables lure entirely, which took "
                         "the 1v2 Base from 9/20 to 16/20 goal")
    ap.add_argument("--keep_base_init_bias", type=float, default=0.0,
                    help="initial action-type logit bias for keep_base")
    ap.add_argument("--ent_coef", type=float, default=0.01)
    ap.add_argument("--learning_rate", type=float, default=3e-4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if getattr(args, 'mode', 'train') == 'train' and not (
            getattr(args, 'steps', None) or getattr(args, 'bottom_steps', None)):
        ap.error('Provide the training duration at launch')

    _apply_env_knobs(args.difficulty, args.capture_r)
    _apply_prim_knobs(args.dodge_r, args.clear_lat)
    _apply_dodge_tangent(args.dodge_tangent)
    _apply_phi_weights(args.phi_goal, args.phi_clear)

    if args.mode == "train":
        run_train(args)
    elif args.mode == "base_only":
        run_base_only(args)
    else:
        run_eval(args)


if __name__ == "__main__":
    main()
