from __future__ import annotations
import math
import numpy as np
from .config import EgoFilterConfig
from .math_utils import wrap_pi, psd_clip, safe_inv


class EgoPoseEKF:
    """6-state EKF: [x, y, yaw, b_vx, b_vy, b_wz].

    Clockwise-positive yaw, matching the current project convention.
    Odom body vx/vy and IMU wz are controls; known Goal measurements provide
    absolute anchor corrections through range+bearing updates.
    """

    def __init__(self, cfg: EgoFilterConfig):
        self.cfg = cfg
        self.x = np.zeros(6, dtype=np.float64)
        self.P = np.eye(6, dtype=np.float64)
        self.initialized = False
        self.last_absolute_fix_s = -1e9
        self.last_fix_source = "none"
        self.rejected_updates = 0
        self.accepted_updates = 0

    def reset(self, x: float, y: float, yaw: float) -> None:
        c = self.cfg
        self.x[:] = [x, y, wrap_pi(yaw), 0.0, 0.0, 0.0]
        self.P[:] = 0.0
        self.P[0,0] = self.P[1,1] = c.initial_position_std_m**2
        self.P[2,2] = c.initial_yaw_std_rad**2
        self.P[3,3] = self.P[4,4] = c.initial_bias_v_std_mps**2
        self.P[5,5] = c.initial_bias_w_std_rps**2
        self.initialized = True
        self.last_absolute_fix_s = -1e9
        self.last_fix_source = "initial"
        self.rejected_updates = 0
        self.accepted_updates = 0

    def predict(self, vx_body_mps: float, vy_body_mps: float, wz_rps: float, dt: float) -> None:
        if not self.initialized:
            raise RuntimeError("EgoPoseEKF.reset() must be called first")
        dt = max(1e-5, float(dt))
        px, py, yaw, bvx, bvy, bw = self.x
        vx = float(vx_body_mps) - bvx
        vy = float(vy_body_mps) - bvy
        w = float(wz_rps) - bw
        c, s = math.cos(yaw), math.sin(yaw)
        wx = c * vx + s * vy
        wy = -s * vx + c * vy
        self.x[0] = px + wx * dt
        self.x[1] = py + wy * dt
        self.x[2] = wrap_pi(yaw + w * dt)

        F = np.eye(6, dtype=np.float64)
        F[0,2] = (-s * vx + c * vy) * dt
        F[1,2] = (-c * vx - s * vy) * dt
        F[0,3] = -c * dt
        F[0,4] = -s * dt
        F[1,3] = s * dt
        F[1,4] = -c * dt
        F[2,5] = -dt
        q = self.cfg
        Q = np.diag([
            q.process_position_std_m**2 * dt,
            q.process_position_std_m**2 * dt,
            q.process_yaw_std_rad**2 * dt,
            q.bias_v_walk_std**2 * dt,
            q.bias_v_walk_std**2 * dt,
            q.bias_w_walk_std**2 * dt,
        ])
        self.P = psd_clip(F @ self.P @ F.T + Q)

    def update_known_anchor(self, anchor_xy, range_m: float, bearing_rad: float,
                            range_std_m: float, bearing_std_rad: float,
                            timestamp_s: float, source: str) -> bool:
        """EKF correction using known global anchor range+bearing.

        h(x) = [range(anchor-ego), atan2(dy,dx) + yaw].
        This updates x/y and yaw jointly and is the key V2 absolute correction.
        """
        ax, ay = float(anchor_xy[0]), float(anchor_xy[1])
        px, py, yaw = self.x[:3]
        dx, dy = ax - px, ay - py
        r2 = max(1e-8, dx*dx + dy*dy)
        r = math.sqrt(r2)
        pred_b = wrap_pi(math.atan2(dy, dx) + yaw)
        z = np.array([float(range_m), wrap_pi(float(bearing_rad))], dtype=np.float64)
        h = np.array([r, pred_b], dtype=np.float64)
        innov = z - h
        innov[1] = wrap_pi(innov[1])
        H = np.zeros((2,6), dtype=np.float64)
        H[0,0] = -dx / r
        H[0,1] = -dy / r
        H[1,0] = dy / r2
        H[1,1] = -dx / r2
        H[1,2] = 1.0
        R = np.diag([max(1e-6, float(range_std_m))**2,
                     max(1e-6, float(bearing_std_rad))**2])
        S = H @ self.P @ H.T + R
        d2 = float(innov.T @ safe_inv(S) @ innov)
        if d2 > float(self.cfg.mahalanobis_gate):
            self.rejected_updates += 1
            return False
        K = self.P @ H.T @ safe_inv(S)
        self.x = self.x + K @ innov
        self.x[2] = wrap_pi(self.x[2])
        I = np.eye(6)
        self.P = psd_clip((I - K @ H) @ self.P @ (I - K @ H).T + K @ R @ K.T)
        self.last_absolute_fix_s = float(timestamp_s)
        self.last_fix_source = str(source)
        self.accepted_updates += 1
        return True

    @property
    def pose(self) -> tuple[float,float,float]:
        return float(self.x[0]), float(self.x[1]), float(self.x[2])

    @property
    def position_cov(self) -> np.ndarray:
        return self.P[:2,:2].copy()
