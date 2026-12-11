from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


@dataclass(frozen=True)
class FormationSample:
    name: str
    s1: float
    l1: float
    s2: float = 0.0
    l2: float = 0.0
    mirror: int = 1


def mirror_formation(sample: FormationSample) -> FormationSample:
    """Reflect lateral geometry while preserving pursuer identity slots."""
    return FormationSample(
        sample.name,
        sample.s1,
        -sample.l1,
        sample.s2,
        -sample.l2,
        -int(sample.mirror),
    )


_TRAIN_1V1 = (
    ("center_block", 0.30, (2.2, 2.8), (0.0, 0.45)),
    ("offset_block", 0.50, (2.0, 2.8), (0.45, 1.25)),
    ("wide_offset", 0.20, (1.8, 2.6), (1.25, 1.90)),
)

# Stage-1 distributions used only to restore a non-zero success bootstrap.
# They retain a real interceptor but expose a larger traversable gap before
# the policy is promoted back to the full formation_v6 distribution.
_V8_EASY_1V1 = (
    ("easy_wide_offset", 0.70, (2.8, 3.6), (2.00, 2.80)),
    ("easy_offset", 0.30, (2.6, 3.4), (1.55, 2.20)),
)

_V8_BOOTSTRAP_1V1 = (
    ("easy_wide_offset", 0.25, (2.8, 3.6), (2.00, 2.80)),
    ("wide_offset", 0.25, (2.2, 3.0), (1.25, 2.00)),
    ("offset_block", 0.30, (2.0, 2.8), (0.45, 1.25)),
    ("center_block", 0.20, (2.2, 2.8), (0.0, 0.45)),
)


def _pick(rng: np.random.Generator, specs):
    probabilities = np.asarray([row[1] for row in specs], dtype=np.float64)
    return specs[int(rng.choice(len(specs), p=probabilities))]


def _uniform(rng: np.random.Generator, bounds: Tuple[float, float]) -> float:
    return float(rng.uniform(float(bounds[0]), float(bounds[1])))


def _sample_1v1(rng: np.random.Generator, distribution: str) -> FormationSample:
    if distribution == "formation_v8_easy":
        specs = _V8_EASY_1V1
    elif distribution == "formation_v8_bootstrap":
        specs = _V8_BOOTSTRAP_1V1
    else:
        specs = _TRAIN_1V1 if distribution != "formation_v6_test" else (
        ("ood_center_close", 0.45, (1.55, 2.15), (0.0, 0.28)),
        ("ood_narrow_offset", 0.55, (1.55, 2.30), (0.28, 0.85)),
        )
    name, _, s_bounds, l_bounds = _pick(rng, specs)
    mirror = 1 if float(rng.random()) < 0.5 else -1
    return FormationSample(name, _uniform(rng, s_bounds), mirror * _uniform(rng, l_bounds), mirror=mirror)


def _paired_s(rng: np.random.Generator, s_bounds, delta_bounds):
    # Both samples must remain inside s_bounds.  A requested delta wider than
    # that interval is mathematically infeasible, so cap it at the interval.
    feasible_high = min(float(delta_bounds[1]), float(s_bounds[1]) - float(s_bounds[0]))
    delta = _uniform(rng, (float(delta_bounds[0]), feasible_high))
    mid = _uniform(rng, (s_bounds[0] + 0.5 * delta, s_bounds[1] - 0.5 * delta))
    pair = (mid - 0.5 * delta, mid + 0.5 * delta)
    return pair if float(rng.random()) < 0.5 else pair[::-1]


def _sample_1v2(rng: np.random.Generator, distribution: str) -> FormationSample:
    mirror = 1 if float(rng.random()) < 0.5 else -1
    if distribution == "formation_v6_test":
        name = "ood_tight_gate" if float(rng.random()) < 0.65 else "ood_asymmetric_close"
        if name == "ood_tight_gate":
            s1, s2 = _paired_s(rng, (1.55, 2.20), (0.10, 0.40))
            a1, a2 = _uniform(rng, (0.22, 0.55)), _uniform(rng, (0.22, 0.55))
        else:
            s1, a1 = _uniform(rng, (1.50, 2.00)), _uniform(rng, (0.0, 0.25))
            s2, a2 = _uniform(rng, (1.90, 2.55)), _uniform(rng, (0.65, 1.25))
        return FormationSample(name, s1, mirror * a1, s2, -mirror * a2, mirror)

    r = float(rng.random())
    if r < 0.35:
        name = "tight_blocker"
        s1, s2 = _paired_s(rng, (2.1, 2.7), (0.3, 0.7))
        a1, a2 = _uniform(rng, (0.45, 0.80)), _uniform(rng, (0.45, 0.80))
    elif r < 0.65:
        name = "standard_gate"
        s1, s2 = _paired_s(rng, (2.0, 2.8), (0.2, 0.8))
        a1, a2 = _uniform(rng, (0.80, 1.30)), _uniform(rng, (0.80, 1.30))
    elif r < 0.90:
        name = "asymmetric"
        s1, a1 = _uniform(rng, (2.0, 2.5)), _uniform(rng, (0.0, 0.45))
        s2, a2 = _uniform(rng, (2.3, 3.0)), _uniform(rng, (1.0, 1.8))
        if float(rng.random()) < 0.5:
            s1, s2, a1, a2 = s2, s1, a2, a1
    else:
        name = "wide_gate"
        s1, s2 = _paired_s(rng, (2.0, 2.8), (0.0, 0.8))
        a1, a2 = _uniform(rng, (1.30, 2.00)), _uniform(rng, (1.30, 2.00))
    return FormationSample(name, s1, mirror * a1, s2, -mirror * a2, mirror)


def sample_formation(rng: np.random.Generator, num_pursuers: int, distribution: str) -> FormationSample:
    if distribution not in {"formation_v6_train", "formation_v6_eval", "formation_v6_test", "formation_v8_easy", "formation_v8_bootstrap"}:
        raise ValueError(f"unsupported Scene V6 distribution: {distribution}")
    if int(num_pursuers) == 1:
        return _sample_1v1(rng, distribution)
    if int(num_pursuers) == 2:
        return _sample_1v2(rng, distribution)
    raise ValueError(f"num_pursuers must be 1 or 2, got {num_pursuers}")


def as_dict(sample: FormationSample) -> Dict[str, float | str | int]:
    return {
        "scene_formation": sample.name,
        "scene_s1_m": float(sample.s1),
        "scene_l1_m": float(sample.l1),
        "scene_s2_m": float(sample.s2),
        "scene_l2_m": float(sample.l2),
        "scene_mirror": int(sample.mirror),
    }
