# -*- coding: utf-8 -*-
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np


def _wrap_pi(x: float) -> float:
    return (float(x) + math.pi) % (2.0 * math.pi) - math.pi


@dataclass
class SyntheticCameraObject2D:
    name: str
    pos_world: np.ndarray
    marker_size: float = 0.18
    visible_marker: bool = True


@dataclass
class SyntheticCameraParams:
    range_max: float = 5.0
    fov_deg: float = 120.0
    bearing_noise_deg: float = 0.8
    box_noise: float = 0.02
    occlusion_prob: float = 0.04
    dropout: float = 0.02
    min_marker_fraction: float = 0.20


class SyntheticCamera2D:
    """Training-grade colored-marker camera gate for the fast HSV path."""

    def __init__(
        self,
        params: Optional[SyntheticCameraParams] = None,
        rng: Optional[np.random.Generator] = None,
    ):
        self.params = params if params is not None else SyntheticCameraParams()
        self.rng = rng if rng is not None else np.random.default_rng()

    def reset(self, rng: Optional[np.random.Generator] = None) -> None:
        if rng is not None:
            self.rng = rng

    @staticmethod
    def _world_to_body(rel_world: np.ndarray, psi: float) -> np.ndarray:
        c = math.cos(float(psi))
        s = math.sin(float(psi))
        return np.array(
            [c * rel_world[0] - s * rel_world[1], s * rel_world[0] + c * rel_world[1]],
            dtype=np.float32,
        )

    @staticmethod
    def _is_occluded(
        obj_body: np.ndarray,
        blocker_body: np.ndarray,
        obj_radius: float,
        blocker_radius: float,
    ) -> bool:
        obj_range = float(np.linalg.norm(obj_body))
        blocker_range = float(np.linalg.norm(blocker_body))
        if blocker_range <= 1e-6 or blocker_range >= obj_range:
            return False
        obj_bearing = math.atan2(float(obj_body[1]), float(obj_body[0]))
        blocker_bearing = math.atan2(float(blocker_body[1]), float(blocker_body[0]))
        bearing_sep = abs(_wrap_pi(obj_bearing - blocker_bearing))
        angular_half = math.asin(min(0.95, max(0.0, float(obj_radius + blocker_radius)) / blocker_range))
        return bool(bearing_sep <= angular_half)

    def detections(
        self,
        ego_pos: Iterable[float],
        ego_psi: float,
        objects: Iterable[SyntheticCameraObject2D],
    ) -> dict[str, dict[str, float | bool]]:
        p = self.params
        ego = np.asarray(ego_pos, dtype=np.float32).reshape(2)
        objects_list = [obj for obj in objects if bool(obj.visible_marker)]
        body = {
            obj.name: self._world_to_body(np.asarray(obj.pos_world, dtype=np.float32).reshape(2) - ego, ego_psi)
            for obj in objects_list
        }
        out: dict[str, dict[str, float | bool]] = {}
        half_fov = math.radians(float(p.fov_deg)) * 0.5
        for obj in objects_list:
            rel_body = body[obj.name]
            rng = max(1e-6, float(np.linalg.norm(rel_body)))
            bearing = math.atan2(float(rel_body[1]), float(rel_body[0]))
            visible = bool(rng <= float(p.range_max) and abs(bearing) <= half_fov and rel_body[0] > 0.0)

            marker_fraction = min(1.0, max(0.0, float(obj.marker_size) / max(1e-6, rng)))
            if marker_fraction < float(p.min_marker_fraction) * 0.10:
                visible = False

            for blocker in objects_list:
                if blocker.name == obj.name:
                    continue
                if self._is_occluded(rel_body, body[blocker.name], float(obj.marker_size) * 0.5, float(blocker.marker_size) * 0.5):
                    visible = False
                    break

            if visible and float(p.occlusion_prob) > 0.0 and self.rng.random() < float(p.occlusion_prob):
                visible = bool(self.rng.random() > 0.5)
            if visible and float(p.dropout) > 0.0 and self.rng.random() < float(p.dropout):
                visible = False

            if visible and float(p.bearing_noise_deg) > 0.0:
                bearing = _wrap_pi(bearing + math.radians(float(self.rng.normal(0.0, float(p.bearing_noise_deg)))))
            measured_range = float(rng)
            if visible and float(p.box_noise) > 0.0:
                measured_range = max(0.0, measured_range + float(self.rng.normal(0.0, float(p.box_noise))) * max(1.0, measured_range))
            confidence = 0.0
            if visible:
                range_factor = max(0.0, 1.0 - rng / max(1e-6, float(p.range_max)))
                size_factor = min(1.0, marker_fraction / max(1e-6, float(p.min_marker_fraction)))
                confidence = float(np.clip(0.35 + 0.35 * range_factor + 0.30 * size_factor, 0.0, 1.0))
                if float(p.box_noise) > 0.0:
                    confidence = float(np.clip(confidence - abs(self.rng.normal(0.0, float(p.box_noise))), 0.0, 1.0))

            out[obj.name] = {
                "visible": bool(visible),
                "range": float(measured_range),
                "bearing": float(bearing),
                "confidence": float(confidence),
            }
        return out
