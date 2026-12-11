from __future__ import annotations

import numpy as np


def attenuate_policy_xy(raw_xy, scale: float) -> np.ndarray:
    """Scene V6 projection contract: preserve direction and only reduce magnitude."""
    xy = np.clip(np.asarray(raw_xy, dtype=np.float32).reshape(2), -1.0, 1.0)
    return (float(np.clip(scale, 0.0, 1.0)) * xy).astype(np.float32)
