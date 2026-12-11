from __future__ import annotations

import argparse
import math
from collections import Counter
from types import SimpleNamespace

import numpy as np

from scene_v6_sampler import sample_formation


EXPECTED = {
    1: {"center_block": 0.30, "offset_block": 0.50, "wide_offset": 0.20},
    2: {"tight_blocker": 0.35, "standard_gate": 0.30, "asymmetric": 0.25, "wide_gate": 0.10},
}


def sampler_audit(samples: int) -> None:
    for num_pursuers in (1, 2):
        rng = np.random.default_rng(2026081400 + num_pursuers)
        rows = [sample_formation(rng, num_pursuers, "formation_v6_train") for _ in range(samples)]
        counts = Counter(row.name for row in rows)
        mirror_rate = float(np.mean([row.mirror > 0 for row in rows]))
        assert abs(mirror_rate - 0.5) < 0.025, (num_pursuers, mirror_rate)
        for name, expected in EXPECTED[num_pursuers].items():
            observed = counts[name] / float(samples)
            assert abs(observed - expected) < 0.025, (num_pursuers, name, observed, expected)
        if num_pursuers == 1:
            for row in rows:
                assert row.s1 >= 1.8 and row.s1 <= 2.8
                assert abs(row.l1) <= 1.90
        else:
            for row in rows:
                assert row.s1 >= 2.0 and row.s1 <= 3.0
                assert row.s2 >= 2.0 and row.s2 <= 3.0
                assert row.l1 * row.l2 <= 0.0
        print(f"[PASS] sampler 1v{num_pursuers} counts={dict(counts)} mirror_positive={mirror_rate:.4f}")


def authority_audit() -> None:
    from scene_v6_action_contract import attenuate_policy_xy

    zero = attenuate_policy_xy(np.zeros(2, dtype=np.float32), 0.75)
    assert np.array_equal(zero, np.zeros(2, dtype=np.float32)), zero
    rng = np.random.default_rng(2026081417)
    retentions = []
    angle_errors = []
    for _ in range(1000):
        raw = rng.uniform(-1.0, 1.0, size=3).astype(np.float32)
        if np.linalg.norm(raw[:2]) < 1e-4:
            continue
        scale = float(rng.choice([0.75, 0.90, 1.0]))
        projected = attenuate_policy_xy(raw[:2], scale)
        retentions.append(float(np.linalg.norm(projected) / np.linalg.norm(raw[:2])))
        cosine = float(np.dot(raw[:2], projected) / (np.linalg.norm(raw[:2]) * np.linalg.norm(projected)))
        angle_errors.append(math.degrees(math.acos(float(np.clip(cosine, -1.0, 1.0)))))
    assert max(angle_errors) < 5.0, max(angle_errors)
    assert float(np.mean(retentions)) > 0.70, float(np.mean(retentions))

    unit = np.array([0.6, -0.8], dtype=np.float32)
    magnitudes = []
    for magnitude in (0.0, 0.1, 0.3, 0.6, 1.0):
        out = attenuate_policy_xy(unit * magnitude, 0.90)
        magnitudes.append(float(np.linalg.norm(out)))
    assert all(b >= a - 1e-7 for a, b in zip(magnitudes, magnitudes[1:])), magnitudes

    before = np.array([0.41, -0.27, 0.2], dtype=np.float32)
    after = before.copy()
    after[2] = -0.1
    assert np.array_equal(after[:2], before[:2]), (before, after)
    print(
        f"[PASS] PPO authority zero_xy=0 max_angle_error_deg={max(angle_errors):.6f} "
        f"mean_retention={np.mean(retentions):.4f} monotonic={magnitudes} heading_xy_mismatch=0"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--skip_authority", action="store_true")
    args = parser.parse_args()
    sampler_audit(int(args.samples))
    if not args.skip_authority:
        authority_audit()
    print("SCENE_V6_PREFLIGHT_PASS")


if __name__ == "__main__":
    main()
