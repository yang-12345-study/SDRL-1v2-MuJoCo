from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> None:
    path = Path(sys.argv[1])
    route = sys.argv[2]
    data = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "m1_scene_distribution": "formation_v6_train",
        "m1_field_tiles": 12,
        "m1_start_margin_tiles": 2.5,
        "difficulty": 0.4,
        "goal_r": 0.3,
        "initial_yaw_span_deg": 20.0,
        "heading_position": "post_projection",
        "heading_alpha": 0.15,
        "steps": 20000000,
        "resume_path": None,
    }
    if route.startswith("1v1"):
        expected.update(m1_num_pursuers=1, capture_r=0.6, max_episode_steps=1800)
    else:
        expected.update(m1_num_pursuers=2, capture_r=0.8, max_episode_steps=1500)
    if route.endswith("m1"):
        expected.update(mode="model1", base_beta=0.0, policy_scale=1.0)
    else:
        expected.update(mode="model2", guidance_base="multibase", base_beta=0.65, policy_scale=0.35, res_scale=0.35)
    bad = {key: (data.get(key), value) for key, value in expected.items() if data.get(key) != value}
    if bad:
        raise SystemExit(f"resolved_args contract failed for {route}: {bad}")
    print(f"[PASS] resolved_args {route}: {path}")


if __name__ == "__main__":
    main()
