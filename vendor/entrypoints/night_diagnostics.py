from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path

import numpy as np

from escape_guidance import escape_base_action

MISSING = np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0], dtype=np.float32)


def _params():
    from isaac_car_1v2_mecanum_heading_env_v4 import IsaacMecanumParams
    return IsaacMecanumParams(
        drive_model='mecanum', obs_contract='mecanum_v1', action_contract='twist_v1',
        sensor_mode='field_fusion', realistic_env=True,
        m1_brick_scene=True, m1_scene_distribution='formation_v6_train',
        m1_field_tiles=12, m1_start_margin_tiles=2.5, m1_num_pursuers=2,
        m1_pos_noise=0.15, m1_pursuer_distance=2.40, m1_pursuer_distance_noise=0.12,
        m1_intercept_angle_deg=45.0, m1_intercept_angle_noise_deg=12.0,
        initial_yaw_span_deg=32.0, capture_r=0.60, goal_r=0.10,
        pursuer_guidance_mode='sensor_pn', pursuer_sensor_guidance=True,
        heading_enabled=True, heading_position='post_projection', heading_alpha=0.15,
        heading_kp=0.30, heading_kd=0.05, heading_deadband_deg=4.0,
        heading_conf_min=0.20, heading_age_max_s=0.60, heading_sign=-1.0,
        safe_speed_budget=1.0, moderate_risk_speed_budget=1.0, high_risk_speed_budget=1.0,
        field_network_timeout_s=0.40, field_network_hz=20.0,
        field_network_dropout=0.03, field_lidar_dropout=0.03, field_camera_dropout=0.08,
        field_initial_position_std_m=0.06, field_initial_yaw_std_deg=4.0,
        field_odom_v_scale_std=0.08, field_odom_w_scale_std=0.10,
        field_burst_start_prob_per_s=0.015,
        base_beta=1.0, policy_scale=0.0, res_scale=0.0,
    )


def _make_env(kind: str):
    from isaac_car_1v2_mecanum_heading_env_v4 import IsaacCar1v2MecanumEnv
    from v2_isaac_obs import IsaacFieldFusionV2Mixin

    if kind == 'current':
        from model2_residual_v2 import Model2ResidualV2Mixin

        class Env(Model2ResidualV2Mixin, IsaacFieldFusionV2Mixin, IsaacCar1v2MecanumEnv):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self._configure_m2_v2()
        return Env(mode='model2', difficulty=0.40, max_episode_steps=3000, params=_params(), render=False)

    if kind == 'escape':
        class Env(IsaacFieldFusionV2Mixin, IsaacCar1v2MecanumEnv):
            def _model2_base_action(self):
                self._escape_state = getattr(self, '_escape_state', {})
                action, metrics = escape_base_action(
                    self.obs,
                    range_scale=float(self.params.obs_range_scale),
                    radial_rate_scale=float(self.params.obs_radial_rate_scale),
                    vx_max=float(self.params.mecanum_vx_max),
                    vy_max=float(self.params.mecanum_vy_max),
                    goal_safe_weight=float(os.environ.get('ORACLE_GOAL_SAFE', '0.8')),
                    escape_safe_weight=float(os.environ.get('ORACLE_ESCAPE_SAFE', '0.2')),
                    goal_danger_weight=float(os.environ.get('ORACLE_GOAL_DANGER', '0.3')),
                    escape_danger_weight=float(os.environ.get('ORACLE_ESCAPE_DANGER', '0.7')),
                    danger_ttc=float(os.environ.get('ORACLE_DANGER_TTC', '5.0')),
                    state=self._escape_state,
                    active_slots=getattr(self, '_escape_active_slots', None),
                    candidate_count=int(os.environ.get('DUAL_CANDIDATE_COUNT', '16')),
                    candidate_horizon=float(os.environ.get('DUAL_CANDIDATE_HORIZON', '1.0')),
                )
                self._last_multibase_weights = metrics
                self._last_multibase_actions = {'combined': action.copy(), 'escape': action.copy()}
                return action

            def _compose_evader_action(self, policy_action):
                base = self._model2_base_action()
                out = base.copy()
                v2 = getattr(self, '_v2_output', None)
                if v2 is not None:
                    vv, shield = self._v2_core.apply_boundary_shield(
                        np.array([out[0] * self.params.mecanum_vx_max, out[1] * self.params.mecanum_vy_max]), v2
                    )
                    out[0] = np.clip(vv[0] / max(self.params.mecanum_vx_max, 1e-6), -1.0, 1.0)
                    out[1] = np.clip(vv[1] / max(self.params.mecanum_vy_max, 1e-6), -1.0, 1.0)
                return out.astype(np.float32), out.astype(np.float32)
        return Env(mode='model2', difficulty=0.40, max_episode_steps=3000, params=_params(), render=False)
    class Env(IsaacFieldFusionV2Mixin, IsaacCar1v2MecanumEnv):
        pass
    return Env(mode='model1', difficulty=0.40, max_episode_steps=3000, params=_params(), render=False)


def _park(raw, active: str):
    keep = {'p1': {0}, 'p2': {1}, 'full': {0, 1}}[active]
    for index in {0, 1} - keep:
        actor = raw.p1 if index == 0 else raw.p2
        raw._set_car_pose(actor, np.array([100.0 if index == 0 else -100.0, 100.0], dtype=np.float32), 0.0)
        raw._mecanum_p_twist[index, :] = 0.0


def _body_action(world_dir, yaw, params):
    direction = np.asarray(world_dir, dtype=np.float32)
    n = float(np.linalg.norm(direction))
    direction = direction / max(n, 1e-6)
    forward = np.array([math.cos(yaw), -math.sin(yaw)], dtype=np.float32)
    lateral = np.array([math.sin(yaw), math.cos(yaw)], dtype=np.float32)
    return np.array([
        np.clip(float(np.dot(direction, forward)), -1.0, 1.0),
        np.clip(float(np.dot(direction, lateral)), -1.0, 1.0),
        0.0,
    ], dtype=np.float32)


def _oracle_action(raw, state):
    ego, yaw, pursuers, _ = raw._get_states()
    ego = np.asarray(ego, dtype=np.float32)
    goal_vec = np.asarray(raw.params.goal_pos, dtype=np.float32) - ego
    distances = [float(np.linalg.norm(ego - np.asarray(p))) for p in pursuers]
    nearest = int(np.argmin(distances))
    dmin = distances[nearest]
    # Hysteresis: retain escape until the pursuer is clearly outside recovery range.
    if state['mode'] == 'escape' and dmin > 8.0:
        state['mode'] = 'goal'
    elif dmin < 3.0:
        state['mode'] = 'escape'
    if state['mode'] == 'escape':
        away = ego - np.asarray(pursuers[nearest], dtype=np.float32)
        desired = 0.7 * away / max(float(np.linalg.norm(away)), 1e-6) + 0.3 * goal_vec / max(float(np.linalg.norm(goal_vec)), 1e-6)
    else:
        desired = goal_vec
    return _body_action(desired, float(yaw), raw.params), dmin


def _rollout(env, active: str, seed: int, policy: str):
    raw = env.unwrapped
    obs, _ = env.reset(seed=seed)
    _park(raw, active)
    initial_goal = float(np.linalg.norm(np.asarray(raw._get_states()[0]) - np.asarray(raw.params.goal_pos)))
    min_d = float('inf'); max_escape = 0; state = {'mode': 'goal'}; info = {}
    modes = {'goal': 0, 'escape': 0}
    for step in range(3000):
        _park(raw, active)
        if policy == 'oracle':
            action, dmin_before = _oracle_action(raw, state)
            modes[state['mode']] += 1
        else:
            action = np.zeros(3, dtype=np.float32)
            dmin_before = float('nan')
        obs, _, terminated, truncated, info = env.step(action)
        _park(raw, active)
        min_d = min(min_d, float(info.get('dmin', dmin_before)))
        if state['mode'] == 'escape':
            max_escape += 1
        if terminated or truncated:
            break
    outcome = 'goal' if bool(info.get('done_goal', False)) else ('caught' if bool(info.get('done_caught', False)) else ('oob' if bool(info.get('done_oob', False)) else 'timeout'))
    return {
        'seed': seed, 'active': active, 'outcome': outcome, 'goal': int(outcome == 'goal'),
        'caught': int(outcome == 'caught'), 'oob': int(outcome == 'oob'), 'timeout': int(outcome == 'timeout'),
        'steps': step + 1, 'caught_step': step + 1 if outcome == 'caught' else -1,
        'progress': initial_goal - float(info.get('d_goal', initial_goal)), 'min_pursuer_distance': min_d,
        'oracle_goal_steps': modes['goal'], 'oracle_escape_steps': modes['escape'],
    }


def _write(out: Path, rows):
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'episodes.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted(rows[0])); writer.writeheader(); writer.writerows(rows)
    by = {}
    for row in rows:
        b = by.setdefault(row['active'], []); b.append(row)
    summary = {}
    for key, vals in by.items():
        summary[key] = {
            'episodes': len(vals), 'goal': sum(x['goal'] for x in vals), 'caught': sum(x['caught'] for x in vals),
            'oob': sum(x['oob'] for x in vals), 'timeout': sum(x['timeout'] for x in vals),
            'mean_survival_steps': float(np.mean([x['steps'] for x in vals])),
            'max_survival_steps': int(max(x['steps'] for x in vals)),
            'mean_min_pursuer_distance': float(np.mean([x['min_pursuer_distance'] for x in vals])),
            'mean_progress_m': float(np.mean([x['progress'] for x in vals])),
        }
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', choices=['oracle', 'base'], required=True)
    ap.add_argument('--variant', choices=['current', 'escape'], default='escape')
    ap.add_argument('--out', required=True)
    ap.add_argument('--episodes', type=int, default=20)
    ap.add_argument('--seed', type=int, default=2026082000)
    ap.add_argument('--active', choices=['p1', 'p2', 'full', 'all'], default='all')
    args = ap.parse_args()
    env = _make_env('oracle' if args.task == 'oracle' else args.variant)
    active_set = ['p1', 'p2', 'full'] if args.active == 'all' else [args.active]
    rows = []
    for active in active_set:
        for ep in range(args.episodes):
            rows.append(_rollout(env, active, args.seed + ep, 'oracle' if args.task == 'oracle' else 'base'))
    env.close()
    _write(Path(args.out), rows)


if __name__ == '__main__':
    main()
