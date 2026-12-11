from __future__ import annotations
import math
import itertools
import numpy as np
from .config import TrackConfig
from .math_utils import psd_clip, safe_inv


class TargetTrack:
    def __init__(self, label: str, cfg: TrackConfig):
        self.label = str(label)
        self.cfg = cfg
        self.x = np.zeros(4, dtype=np.float64)  # x,y,vx,vy
        self.P = np.eye(4, dtype=np.float64)
        self.initialized = False
        self.last_update_s = -1e9
        self.last_source = "missing"
        self.update_count = 0

    def initialize(self, xy, timestamp_s: float, source: str, velocity=(0.0,0.0)) -> None:
        self.x[:] = [float(xy[0]), float(xy[1]), float(velocity[0]), float(velocity[1])]
        c = self.cfg
        self.P = np.diag([c.initial_position_std_m**2, c.initial_position_std_m**2,
                          c.initial_velocity_std_mps**2, c.initial_velocity_std_mps**2])
        self.initialized = True
        self.last_update_s = float(timestamp_s)
        self.last_source = str(source)
        self.update_count = 1

    def predict(self, dt: float) -> None:
        if not self.initialized:
            return
        dt = max(1e-5, float(dt))
        F = np.array([[1,0,dt,0],[0,1,0,dt],[0,0,1,0],[0,0,0,1]], dtype=np.float64)
        q = float(self.cfg.process_accel_std_mps2)**2
        dt2, dt3, dt4 = dt*dt, dt**3, dt**4
        Q = q * np.array([
            [dt4/4,0,dt3/2,0], [0,dt4/4,0,dt3/2],
            [dt3/2,0,dt2,0], [0,dt3/2,0,dt2],
        ], dtype=np.float64)
        self.x = F @ self.x
        self.P = psd_clip(F @ self.P @ F.T + Q)

    def update_xy(self, xy, cov_xy: np.ndarray, timestamp_s: float, source: str) -> float:
        z = np.asarray(xy, dtype=np.float64).reshape(2)
        if not self.initialized:
            self.initialize(z, timestamp_s, source)
            return 0.0
        H = np.array([[1,0,0,0],[0,1,0,0]], dtype=np.float64)
        R = np.asarray(cov_xy, dtype=np.float64).reshape(2,2)
        innov = z - H @ self.x
        S = H @ self.P @ H.T + R
        d2 = float(innov.T @ safe_inv(S) @ innov)
        if d2 > float(self.cfg.association_mahalanobis_gate):
            return d2
        K = self.P @ H.T @ safe_inv(S)
        self.x = self.x + K @ innov
        I = np.eye(4)
        self.P = psd_clip((I-K@H) @ self.P @ (I-K@H).T + K @ R @ K.T)
        self.last_update_s = float(timestamp_s)
        self.last_source = str(source)
        self.update_count += 1
        return d2

    def confidence(self, now_s: float) -> float:
        if not self.initialized:
            return 0.0
        age = max(0.0, float(now_s) - self.last_update_s)
        sigma = math.sqrt(max(1e-12, float(np.trace(self.P[:2,:2]))))
        c = math.exp(-sigma / max(1e-6, self.cfg.confidence_sigma_ref_m))
        c *= math.exp(-age / max(1e-6, self.cfg.confidence_tau_s))
        return float(np.clip(c, 0.0, 1.0))

    def state_name(self, now_s: float) -> str:
        if not self.initialized:
            return "LOST"
        age = max(0.0, float(now_s) - self.last_update_s)
        if age <= self.cfg.tracked_age_s: return "TRACKED"
        if age <= self.cfg.stale_age_s: return "COASTING"
        if age <= self.cfg.lost_age_s: return "STALE"
        return "LOST"

    def as_dict(self, now_s: float) -> dict:
        age = 999.0 if not self.initialized else max(0.0, float(now_s)-self.last_update_s)
        return {
            "label": self.label, "initialized": self.initialized,
            "x": float(self.x[0]), "y": float(self.x[1]),
            "vx": float(self.x[2]), "vy": float(self.x[3]),
            "cov_xy": self.P[:2,:2].copy(), "age_s": float(age),
            "confidence": self.confidence(now_s), "track_state": self.state_name(now_s),
            "source": self.last_source, "updates": int(self.update_count),
        }


def assign_unlabeled_measurements(tracks: list[TargetTrack], measurements: list[tuple[np.ndarray,np.ndarray,str,float]], gate: float):
    """Tiny assignment solver for up to a few tracks; no scipy dependency.
    measurement=(xy,cov,source,timestamp). Returns [(track_idx, meas_idx, d2)].
    """
    valid_tracks = [i for i,t in enumerate(tracks) if t.initialized]
    if not valid_tracks or not measurements:
        return []
    H = np.array([[1,0,0,0],[0,1,0,0]], dtype=np.float64)
    cost = {}
    for ti in valid_tracks:
        t = tracks[ti]
        for mi,(xy,cov,_,_) in enumerate(measurements):
            innov = np.asarray(xy)-H@t.x
            S = H@t.P@H.T + np.asarray(cov)
            d2 = float(innov.T @ safe_inv(S) @ innov)
            if d2 <= gate:
                cost[(ti,mi)] = d2
    best = None
    max_pairs = min(len(valid_tracks), len(measurements))
    for k in range(max_pairs, 0, -1):
        candidates=[]
        for tis in itertools.combinations(valid_tracks,k):
            for mis in itertools.permutations(range(len(measurements)),k):
                pairs=list(zip(tis,mis))
                if all(p in cost for p in pairs):
                    candidates.append((sum(cost[p] for p in pairs),pairs))
        if candidates:
            _,pairs=min(candidates,key=lambda x:x[0])
            best=[(ti,mi,cost[(ti,mi)]) for ti,mi in pairs]
            break
    return best or []
