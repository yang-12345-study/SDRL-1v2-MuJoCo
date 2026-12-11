from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import numpy as np


def _wrap_pi(value: float) -> float:
    return (float(value) + math.pi) % (2.0 * math.pi) - math.pi


@dataclass
class FieldFusionParams:
    policy_dt: float = 0.05
    range_scale: float = 4.8
    radial_rate_scale: float = 0.3
    bearing_rate_scale: float = 2.0
    speed_scale: float = 0.35
    yaw_rate_scale: float = 0.35
    network_timeout_s: float = 0.40
    network_hz: float = 20.0
    network_delay_s: Tuple[float, float] = (0.02, 0.10)
    network_dropout: float = 0.03
    lidar_hz: float = 10.0
    lidar_delay_s: Tuple[float, float] = (0.04, 0.10)
    lidar_dropout: float = 0.03
    lidar_range_noise_m: float = 0.04
    lidar_bearing_noise_rad: float = math.radians(2.0)
    lidar_correction_alpha: float = 0.35
    camera_hz: float = 12.5
    camera_delay_s: Tuple[float, float] = (0.07, 0.16)
    camera_dropout: float = 0.08
    camera_range_m: float = 4.0
    camera_fov_rad: float = math.radians(120.0)
    camera_range_noise_m: float = 0.06
    camera_bearing_noise_rad: float = math.radians(3.0)
    camera_goal_correction_alpha: float = 0.18
    camera_pursuer_correction_alpha: float = 0.12
    initial_position_std_m: float = 0.06
    initial_yaw_std_rad: float = math.radians(4.0)
    odom_v_scale_std: float = 0.08
    odom_v_bias_mps: float = 0.01
    odom_w_scale_std: float = 0.10
    odom_w_bias_rps: float = 0.012
    odom_v_noise_mps: float = 0.006
    imu_w_noise_rps: float = 0.008
    bias_walk_v: float = 0.003
    bias_walk_w: float = 0.006
    burst_start_prob_per_s: float = 0.015
    burst_duration_s: Tuple[float, float] = (0.20, 0.80)
    association_distance_m: float = 0.80
    association_bearing_rad: float = math.radians(25.0)


class FieldFusionObservation:
    """Simulates the deployable field-coordinate fusion chain and emits 29D only.

    Simulator truth is used solely to generate delayed sensor/network events and
    audit errors. It is never encoded directly into the actor observation.
    """

    OBS_DIM = 29

    def __init__(self, params: FieldFusionParams, rng: np.random.Generator):
        self.p = params
        self.rng = rng
        self.time_s = 0.0
        self.ego_est = np.zeros(2, dtype=np.float32)
        self.yaw_est = 0.0
        self.pursuer_est = np.zeros((2, 2), dtype=np.float32)
        self.pursuer_velocity = np.zeros((2, 2), dtype=np.float32)
        self.network_age = np.full(2, 999.0, dtype=np.float32)
        self.source_age = np.full(3, 999.0, dtype=np.float32)
        self.source_confidence = np.zeros(3, dtype=np.float32)
        self.sources = ["missing", "missing", "missing"]
        self._last_range = np.zeros(3, dtype=np.float32)
        self._last_bearing = np.zeros(3, dtype=np.float32)
        self._have_slot = np.zeros(3, dtype=bool)
        self._next = {"network": 0.0, "lidar": 0.0, "camera": 0.0}
        self._queues: Dict[str, List[dict]] = {"network": [], "lidar": [], "camera": []}
        self._burst_until = {"network": 0.0, "lidar": 0.0, "camera": 0.0}
        self._stream_age = {"network": 999.0, "lidar": 999.0, "camera": 999.0}
        self._v_scale = np.ones(2, dtype=np.float32)
        self._w_scale = 1.0
        self._v_bias = np.zeros(2, dtype=np.float32)
        self._w_bias = 0.0
        self._measured_twist = np.zeros(3, dtype=np.float32)
        self.audit: Dict[str, object] = {}

    def reset(self, ego_pos: Iterable[float], ego_yaw: float, pursuer_pos: np.ndarray) -> None:
        self.time_s = 0.0
        self.ego_est = np.asarray(ego_pos, dtype=np.float32).reshape(2).copy()
        self.ego_est += self.rng.normal(0.0, self.p.initial_position_std_m, size=2).astype(np.float32)
        self.yaw_est = _wrap_pi(float(ego_yaw) + float(self.rng.normal(0.0, self.p.initial_yaw_std_rad)))
        self.pursuer_est = np.asarray(pursuer_pos, dtype=np.float32).reshape(2, 2).copy()
        self.pursuer_est += self.rng.normal(0.0, self.p.initial_position_std_m, size=(2, 2)).astype(np.float32)
        self.pursuer_velocity[:] = 0.0
        self.network_age[:] = 0.0
        self.source_age[:] = 0.0
        self.source_confidence[:] = (0.42, 0.62, 0.62)
        self.sources = ["field_prediction", "field_prediction", "field_prediction"]
        self._last_range[:] = 0.0
        self._last_bearing[:] = 0.0
        self._have_slot[:] = False
        self._next = {"network": 0.0, "lidar": 0.0, "camera": 0.0}
        self._queues = {"network": [], "lidar": [], "camera": []}
        self._burst_until = {"network": 0.0, "lidar": 0.0, "camera": 0.0}
        self._stream_age = {"network": 0.0, "lidar": 0.0, "camera": 0.0}
        self._v_scale = (1.0 + self.rng.normal(0.0, self.p.odom_v_scale_std, size=2)).astype(np.float32)
        self._w_scale = 1.0 + float(self.rng.normal(0.0, self.p.odom_w_scale_std))
        self._v_bias = self.rng.uniform(-self.p.odom_v_bias_mps, self.p.odom_v_bias_mps, size=2).astype(np.float32)
        self._w_bias = float(self.rng.uniform(-self.p.odom_w_bias_rps, self.p.odom_w_bias_rps))
        self._measured_twist[:] = 0.0
        self.audit = {
            "radar_corrections": 0, "vision_corrections": 0,
            "association_matches": 0, "association_rejects": 0,
        }

    def _stream_dropped(self, name: str, probability: float) -> bool:
        if self.time_s < self._burst_until[name]:
            return True
        if self.rng.random() < self.p.burst_start_prob_per_s * self.p.policy_dt:
            lo, hi = self.p.burst_duration_s
            self._burst_until[name] = self.time_s + float(self.rng.uniform(lo, hi))
            return True
        return bool(self.rng.random() < probability)

    def _enqueue(self, name: str, payload: dict, delay: Tuple[float, float]) -> None:
        item = dict(payload)
        item["deliver_at"] = self.time_s + float(self.rng.uniform(delay[0], delay[1]))
        self._queues[name].append(item)

    def _sample_events(self, goal_true: np.ndarray, ego_true: np.ndarray, yaw_true: float, pursuer_true: np.ndarray, pursuer_world_v: np.ndarray) -> None:
        p = self.p
        if self.time_s + 1e-9 >= self._next["network"]:
            self._next["network"] = self.time_s + 1.0 / max(1e-6, p.network_hz)
            if not self._stream_dropped("network", p.network_dropout):
                self._enqueue("network", {"velocity": pursuer_world_v.copy()}, p.network_delay_s)
        if self.time_s + 1e-9 >= self._next["lidar"]:
            self._next["lidar"] = self.time_s + 1.0 / max(1e-6, p.lidar_hz)
            if not self._stream_dropped("lidar", p.lidar_dropout):
                rel = pursuer_true - ego_true[None, :]
                ranges = np.linalg.norm(rel, axis=1) + self.rng.normal(0.0, p.lidar_range_noise_m, size=2)
                bearings = np.arctan2(rel[:, 1], rel[:, 0]) + yaw_true
                bearings += self.rng.normal(0.0, p.lidar_bearing_noise_rad, size=2)
                detections = [
                    {"range": float(ranges[k]), "bearing": float(bearings[k])}
                    for k in range(len(ranges))
                ]
                self.rng.shuffle(detections)
                self._enqueue("lidar", {"detections": detections}, p.lidar_delay_s)
        if self.time_s + 1e-9 >= self._next["camera"]:
            self._next["camera"] = self.time_s + 1.0 / max(1e-6, p.camera_hz)
            if not self._stream_dropped("camera", p.camera_dropout):
                objects = np.vstack([goal_true.reshape(1, 2), pursuer_true])
                rel = objects - ego_true[None, :]
                ranges = np.linalg.norm(rel, axis=1)
                bearings = np.array([_wrap_pi(math.atan2(v[1], v[0]) + yaw_true) for v in rel])
                visible = (ranges <= p.camera_range_m) & (np.abs(bearings) <= 0.5 * p.camera_fov_rad)
                ranges = ranges + self.rng.normal(0.0, p.camera_range_noise_m, size=3)
                bearings = bearings + self.rng.normal(0.0, p.camera_bearing_noise_rad, size=3)
                pursuer_detections = [
                    {"range": float(ranges[k + 1]), "bearing": float(bearings[k + 1])}
                    for k in range(2) if bool(visible[k + 1])
                ]
                self.rng.shuffle(pursuer_detections)
                self._enqueue("camera", {
                    "goal_range": float(ranges[0]), "goal_bearing": float(bearings[0]),
                    "goal_visible": bool(visible[0]), "pursuer_detections": pursuer_detections,
                    "goal_world": goal_true.copy(),
                }, p.camera_delay_s)

    def _body_vector_to_world(self, rng: float, bearing: float) -> np.ndarray:
        # This project uses clockwise-positive body yaw.
        angle = float(bearing) - self.yaw_est
        return np.array([math.cos(angle) * rng, math.sin(angle) * rng], dtype=np.float32)

    def _associate_detections(self, detections: List[dict], count: int) -> List[Tuple[int, np.ndarray]]:
        """Greedy one-to-one association against identified network tracks."""
        candidates: List[Tuple[float, int, int, np.ndarray]] = []
        for detection_index, detection in enumerate(detections):
            measured = self.ego_est + self._body_vector_to_world(detection["range"], detection["bearing"])
            for track_index in range(count):
                delta = measured - self.pursuer_est[track_index]
                distance_error = float(np.linalg.norm(delta))
                rel_prediction = self.pursuer_est[track_index] - self.ego_est
                predicted_bearing = _wrap_pi(math.atan2(float(rel_prediction[1]), float(rel_prediction[0])) + self.yaw_est)
                bearing_error = abs(_wrap_pi(float(detection["bearing"]) - predicted_bearing))
                if distance_error > self.p.association_distance_m or bearing_error > self.p.association_bearing_rad:
                    continue
                cost = distance_error / self.p.association_distance_m + bearing_error / self.p.association_bearing_rad
                candidates.append((cost, detection_index, track_index, measured))
        matches: List[Tuple[int, np.ndarray]] = []
        used_detections = set()
        used_tracks = set()
        for _, detection_index, track_index, measured in sorted(candidates, key=lambda item: item[0]):
            if detection_index in used_detections or track_index in used_tracks:
                continue
            used_detections.add(detection_index)
            used_tracks.add(track_index)
            matches.append((track_index, measured))
        self.audit["association_matches"] = int(self.audit["association_matches"]) + len(matches)
        self.audit["association_rejects"] = int(self.audit["association_rejects"]) + max(0, len(detections) - len(matches))
        return matches

    def _deliver_events(self, single_pursuer: bool) -> Tuple[bool, bool]:
        lidar_updated = False
        camera_updated = False
        for name in ("network", "lidar", "camera"):
            due = [item for item in self._queues[name] if float(item["deliver_at"]) <= self.time_s + 1e-9]
            self._queues[name] = [item for item in self._queues[name] if float(item["deliver_at"]) > self.time_s + 1e-9]
            for item in due:
                if name == "network":
                    self._stream_age["network"] = 0.0
                    self.pursuer_velocity[:] = np.asarray(item["velocity"], dtype=np.float32)
                    self.network_age[:] = 0.0
                elif name == "lidar":
                    self._stream_age["lidar"] = 0.0
                    lidar_updated = True
                    count = 1 if single_pursuer else 2
                    for k, measured in self._associate_detections(item["detections"], count):
                        a = self.p.lidar_correction_alpha
                        self.pursuer_est[k] = (1.0 - a) * self.pursuer_est[k] + a * measured
                        self.source_age[k + 1] = 0.0
                        self.source_confidence[k + 1] = 0.78
                        self.sources[k + 1] = "lidar+field"
                        self.audit["radar_corrections"] = int(self.audit["radar_corrections"]) + 1
                else:
                    self._stream_age["camera"] = 0.0
                    camera_updated = True
                    if bool(item["goal_visible"]):
                        goal_from_ego = self._body_vector_to_world(item["goal_range"], item["goal_bearing"])
                        ego_measured = np.asarray(item.get("goal_world", np.zeros(2)), dtype=np.float32) - goal_from_ego
                        a = self.p.camera_goal_correction_alpha
                        self.ego_est = (1.0 - a) * self.ego_est + a * ego_measured
                        self.source_age[0] = 0.0
                        self.source_confidence[0] = 0.70
                        self.sources[0] = "vision_goal+field"
                        self.audit["vision_corrections"] = int(self.audit["vision_corrections"]) + 1
                    count = 1 if single_pursuer else 2
                    for k, measured in self._associate_detections(item["pursuer_detections"], count):
                        if self.sources[k + 1] == "lidar+field" and self.source_age[k + 1] <= 1e-6:
                            continue
                        a = self.p.camera_pursuer_correction_alpha
                        self.pursuer_est[k] = (1.0 - a) * self.pursuer_est[k] + a * measured
                        self.source_age[k + 1] = 0.0
                        self.source_confidence[k + 1] = max(self.source_confidence[k + 1], 0.58)
                        self.sources[k + 1] = "vision_aux+field"
                        self.audit["vision_corrections"] = int(self.audit["vision_corrections"]) + 1
        return lidar_updated, camera_updated

    def _encode_slots(self, goal: np.ndarray, single_pursuer: bool) -> List[float]:
        objects = [goal, self.pursuer_est[0], self.pursuer_est[1]]
        result: List[float] = []
        for i, obj in enumerate(objects):
            if i == 2 and single_pursuer:
                result.extend([1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0])
                continue
            rel = np.asarray(obj, dtype=np.float32) - self.ego_est
            rng = max(1e-6, float(np.linalg.norm(rel)))
            bearing = _wrap_pi(math.atan2(float(rel[1]), float(rel[0])) + self.yaw_est)
            if self._have_slot[i]:
                rr = (rng - float(self._last_range[i])) / self.p.policy_dt
                br = _wrap_pi(bearing - float(self._last_bearing[i])) / self.p.policy_dt
            else:
                rr = 0.0
                br = 0.0
            self._last_range[i] = rng
            self._last_bearing[i] = bearing
            self._have_slot[i] = True
            confidence = float(self.source_confidence[i])
            age = float(self.source_age[i])
            result.extend([
                float(np.clip(rng / self.p.range_scale, 0.0, 2.0)),
                float(np.clip(rr / self.p.radial_rate_scale, -2.0, 2.0)),
                math.sin(bearing), math.cos(bearing),
                float(np.clip(br / self.p.bearing_rate_scale, -2.0, 2.0)),
                float(np.clip(confidence, 0.0, 1.0)),
                float(np.clip(age, 0.0, 1.0)),
            ])
        return result

    def step(self, goal_true: Iterable[float], ego_true: Iterable[float], yaw_true: float, pursuer_true: np.ndarray,
             ego_twist_body: Iterable[float], pursuer_world_v: np.ndarray, prev_cmd: Iterable[float],
             single_pursuer: bool) -> np.ndarray:
        dt = self.p.policy_dt
        self.time_s += dt
        true_twist = np.asarray(ego_twist_body, dtype=np.float32).reshape(3)
        self._v_bias += self.rng.normal(0.0, self.p.bias_walk_v * math.sqrt(dt), size=2).astype(np.float32)
        self._w_bias += float(self.rng.normal(0.0, self.p.bias_walk_w * math.sqrt(dt)))
        measured_v = true_twist[:2] * self._v_scale + self._v_bias
        measured_v += self.rng.normal(0.0, self.p.odom_v_noise_mps, size=2).astype(np.float32)
        measured_w = true_twist[2] * self._w_scale + self._w_bias + float(self.rng.normal(0.0, self.p.imu_w_noise_rps))
        self._measured_twist[:] = (measured_v[0], measured_v[1], measured_w)
        c, s = math.cos(self.yaw_est), math.sin(self.yaw_est)
        world_v = np.array([c * measured_v[0] + s * measured_v[1], -s * measured_v[0] + c * measured_v[1]], dtype=np.float32)
        self.ego_est += world_v * dt
        self.yaw_est = _wrap_pi(self.yaw_est + measured_w * dt)
        self.pursuer_est += self.pursuer_velocity * dt
        self.network_age += dt
        self.source_age += dt
        for name in self._stream_age:
            self._stream_age[name] += dt
        goal_array = np.asarray(goal_true, dtype=np.float32).reshape(2)
        self._sample_events(goal_array, np.asarray(ego_true, dtype=np.float32), float(yaw_true), np.asarray(pursuer_true, dtype=np.float32), np.asarray(pursuer_world_v, dtype=np.float32))
        lidar_updated, camera_updated = self._deliver_events(single_pursuer)
        if not camera_updated:
            self.source_confidence[0] = max(0.20, 0.42 * math.exp(-0.12 * self.time_s))
            self.sources[0] = "field_prediction"
            self.source_age[0] = 0.35
        count = 1 if single_pursuer else 2
        for k in range(count):
            if self.network_age[k] <= self.p.network_timeout_s:
                if not lidar_updated and not camera_updated:
                    self.sources[k + 1] = "field_prediction"
                    self.source_age[k + 1] = self.network_age[k]
                self.source_confidence[k + 1] = max(self.source_confidence[k + 1] * 0.98, 0.42)
            else:
                decay = math.exp(-(float(self.network_age[k]) - self.p.network_timeout_s) / 0.35)
                self.source_confidence[k + 1] = min(self.source_confidence[k + 1], 0.42 * decay)
                self.sources[k + 1] = "field_prediction_stale"
                self.source_age[k + 1] = self.network_age[k]
        slots = self._encode_slots(goal_array, single_pursuer)
        cmd = np.asarray(prev_cmd, dtype=np.float32).reshape(3)
        slots.extend([
            float(np.clip(self._measured_twist[0] / self.p.speed_scale, -2.0, 2.0)),
            float(np.clip(self._measured_twist[1] / self.p.speed_scale, -2.0, 2.0)),
            float(np.clip(self._measured_twist[2] / self.p.yaw_rate_scale, -2.0, 2.0)),
            float(np.clip(cmd[0] / self.p.speed_scale, -2.0, 2.0)),
            float(np.clip(cmd[1] / self.p.speed_scale, -2.0, 2.0)),
            float(np.clip(cmd[2] / self.p.yaw_rate_scale, -2.0, 2.0)),
            float(np.clip(1.0 - self._stream_age["camera"] / 0.50, 0.0, 1.0)),
            float(np.clip(1.0 - self._stream_age["lidar"] / 0.35, 0.0, 1.0)),
        ])
        obs = np.asarray(slots, dtype=np.float32)
        if obs.shape != (self.OBS_DIM,) or not np.all(np.isfinite(obs)):
            raise RuntimeError(f"invalid field-fusion observation: shape={obs.shape}, finite={np.all(np.isfinite(obs))}")
        true_ego = np.asarray(ego_true, dtype=np.float32)
        true_p = np.asarray(pursuer_true, dtype=np.float32)
        self.audit.update({
            "goal_source": self.sources[0], "pursuer_sources": tuple(self.sources[1:]),
            "network_age": self.network_age.copy(), "source_age": self.source_age.copy(),
            "source_confidence": self.source_confidence.copy(),
            "ego_position_error_m": float(np.linalg.norm(self.ego_est - true_ego)),
            "ego_yaw_error_rad": abs(_wrap_pi(self.yaw_est - float(yaw_true))),
            "pursuer_position_error_m": np.linalg.norm(self.pursuer_est - true_p, axis=1),
            "camera_updated": camera_updated, "lidar_updated": lidar_updated,
        })
        return obs
