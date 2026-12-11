from __future__ import annotations

import numpy as np

from isaac_car_1v2_mecanum_heading_env_v4 import IsaacCar1v2MecanumEnv, IsaacMecanumParams


def run_case(num_pursuers: int):
    p = IsaacMecanumParams(
        sensor_mode="field_fusion", realistic_env=True, reward_mode="m1_v4_formal",
        m1_brick_scene=True, m1_field_tiles=12, m1_start_margin_tiles=2.5,
        m1_scene_distribution="formation_v6_train", m1_num_pursuers=num_pursuers,
        goal_r=0.30, capture_r=0.60 if num_pursuers == 1 else 0.80, R_GOAL=3000, R_CAUGHT=3000, R_OOB=3400, R_TIMEOUT=3400,
        v4_formal_progress_w=1.20, v4_formal_intercept_clear_bonus=150.0, v4_formal_step_cost=0.20,
        heading_position="post_projection", heading_enabled=True,
        base_beta=0.0, policy_scale=1.0,
    )
    env = IsaacCar1v2MecanumEnv(mode="model1", difficulty=0.40, max_episode_steps=1800, params=p, render=False)
    rng = np.random.default_rng(2026081401)
    try:
        obs, info = env.reset(seed=2026081401)
        assert obs.shape == (29,) and np.all(np.isfinite(obs))
        mismatch = 0
        nonzero_motion = 0
        sources = set()
        for i in range(160):
            action = np.array([0.45, 0.25 * np.sin(i / 13), 0.15 * np.cos(i / 17)], dtype=np.float32)
            obs, reward, terminated, truncated, info = env.step(action)
            assert obs.shape == (29,) and np.all(np.isfinite(obs)) and np.isfinite(reward)
            mismatch += int(abs(info["final_action_x"] - info["projected_action_x"]) > 1e-8)
            mismatch += int(abs(info["final_action_y"] - info["projected_action_y"]) > 1e-8)
            nonzero_motion += int(abs(info["real_vx"]) + abs(info["real_vy"]) > 1e-4)
            sources.add(info["field_pursuer1_source"])
            if terminated or truncated:
                obs, info = env.reset(seed=2026081402 + i)
        assert mismatch == 0
        assert nonzero_motion > 0
        assert int(info["field_radar_corrections"]) > 0
        print(f"PASS field_fusion Isaac smoke pursuers={num_pursuers}")
        print({
            "obs_shape": tuple(obs.shape), "xy_mismatch": mismatch, "moving_steps": nonzero_motion,
            "sources": sorted(sources), "radar_corrections": info["field_radar_corrections"],
            "vision_corrections": info["field_vision_corrections"],
            "ego_error_m": info["field_ego_position_error_m"],
            "yaw_error_rad": info["field_ego_yaw_error_rad"],
        })
    finally:
        env.close()


def main():
    run_case(1)
    run_case(2)


if __name__ == "__main__":
    main()
