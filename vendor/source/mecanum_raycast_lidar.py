# -*- coding: utf-8 -*-
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np


def _wrap_pi(x: float) -> float:
    return (float(x) + math.pi) % (2.0 * math.pi) - math.pi


def _body_to_world_vec(vec_body: np.ndarray, psi: float) -> np.ndarray:
    c = math.cos(float(psi))
    s = math.sin(float(psi))
    vx, vy = float(vec_body[0]), float(vec_body[1])
    return np.array([c * vx + s * vy, -s * vx + c * vy], dtype=np.float32)


@dataclass
class RaycastObject2D:
    name: str
    pos_world: np.ndarray
    radius: float
    reflectable: bool = True


@dataclass
class RaycastLidarParams:
    num_beams: int = 720
    angle_min_deg: float = -110.0
    angle_max_deg: float = 110.0
    range_min: float = 0.05
    range_max: float = 6.0
    range_resolution: float = 0.005
    object_radius: float = 0.18
    goal_radius: float = 0.18
    wall_half_extent: float = 2.40
    include_walls: bool = True


class RaycastLidar2D:
    """Training-grade 2D LaserScan model with circles and square boundaries."""

    def __init__(self, params: Optional[RaycastLidarParams] = None):
        self.params = params if params is not None else RaycastLidarParams()
        n = max(2, int(self.params.num_beams))
        self.angles = np.linspace(
            math.radians(float(self.params.angle_min_deg)),
            math.radians(float(self.params.angle_max_deg)),
            n,
            dtype=np.float32,
        )

    def _ray_circle_hit(self, ego_pos: np.ndarray, psi: float, angle: float, obj: RaycastObject2D) -> Optional[float]:
        rel_w = np.asarray(obj.pos_world, dtype=np.float32).reshape(2) - np.asarray(ego_pos, dtype=np.float32).reshape(2)
        c = math.cos(float(psi))
        s = math.sin(float(psi))
        center = np.array([c * rel_w[0] - s * rel_w[1], s * rel_w[0] + c * rel_w[1]], dtype=np.float32)
        direction = np.array([math.cos(float(angle)), math.sin(float(angle))], dtype=np.float32)
        t_center = float(np.dot(center, direction))
        if t_center <= 0.0:
            return None
        radius = max(1e-6, float(obj.radius))
        perp_sq = float(np.dot(center, center) - t_center * t_center)
        if perp_sq > radius * radius:
            return None
        hit = t_center - math.sqrt(max(0.0, radius * radius - perp_sq))
        if hit < float(self.params.range_min) or hit > float(self.params.range_max):
            return None
        return float(hit)

    def _ray_box_hit(self, ego_pos: np.ndarray, psi: float, angle: float) -> Optional[float]:
        if not bool(self.params.include_walls):
            return None
        half = float(self.params.wall_half_extent)
        origin = np.asarray(ego_pos, dtype=np.float32).reshape(2)
        direction = _body_to_world_vec(np.array([math.cos(float(angle)), math.sin(float(angle))], dtype=np.float32), psi)
        t_min = 0.0
        t_max = float(self.params.range_max)
        for axis in range(2):
            if abs(float(direction[axis])) < 1e-9:
                if float(origin[axis]) < -half or float(origin[axis]) > half:
                    return None
                continue
            inv = 1.0 / float(direction[axis])
            t1 = (-half - float(origin[axis])) * inv
            t2 = (half - float(origin[axis])) * inv
            lo = min(t1, t2)
            hi = max(t1, t2)
            t_min = max(t_min, lo)
            t_max = min(t_max, hi)
            if t_min > t_max:
                return None
        hit = t_min if t_min >= float(self.params.range_min) else t_max
        if hit < float(self.params.range_min) or hit > float(self.params.range_max):
            return None
        return float(hit)

    def scan(self, ego_pos: Iterable[float], ego_psi: float, objects: Iterable[RaycastObject2D]) -> dict:
        p = self.params
        ego = np.asarray(ego_pos, dtype=np.float32).reshape(2)
        objects_list = [obj for obj in objects if bool(obj.reflectable)]
        ranges = np.full(self.angles.shape, float(p.range_max), dtype=np.float32)
        hit_names = np.full(self.angles.shape, "", dtype=object)
        hit_points = np.full((self.angles.size, 2), np.nan, dtype=np.float32)

        for i, angle in enumerate(self.angles):
            best_range = self._ray_box_hit(ego, float(ego_psi), float(angle))
            best_name = "wall" if best_range is not None else ""
            if best_range is None:
                best_range = float(p.range_max)

            for obj in objects_list:
                hit = self._ray_circle_hit(ego, float(ego_psi), float(angle), obj)
                if hit is not None and hit < best_range:
                    best_range = float(hit)
                    best_name = str(obj.name)

            if float(p.range_resolution) > 0.0 and best_range < float(p.range_max):
                best_range = round(best_range / float(p.range_resolution)) * float(p.range_resolution)
            best_range = float(np.clip(best_range, float(p.range_min), float(p.range_max)))
            ranges[i] = best_range
            hit_names[i] = best_name
            if best_name:
                beam_body = np.array([math.cos(float(angle)), math.sin(float(angle))], dtype=np.float32) * best_range
                hit_points[i] = ego + _body_to_world_vec(beam_body, float(ego_psi))

        return {
            "ranges": ranges,
            "angles": self.angles.copy(),
            "hit_names": hit_names,
            "hit_points_world": hit_points,
            "range_min": float(p.range_min),
            "range_max": float(p.range_max),
        }

    @staticmethod
    def measurement_for(scan: dict, name: str) -> Optional[dict]:
        hit_names = np.asarray(scan["hit_names"], dtype=object)
        mask = hit_names == str(name)
        if not bool(np.any(mask)):
            return None
        ranges = np.asarray(scan["ranges"], dtype=np.float32)[mask]
        angles = np.asarray(scan["angles"], dtype=np.float32)[mask]
        points = np.asarray(scan["hit_points_world"], dtype=np.float32)[mask]
        finite_points = points[np.isfinite(points).all(axis=1)]
        weights = 1.0 / np.maximum(1e-6, ranges)
        bearing = math.atan2(float(np.sum(np.sin(angles) * weights)), float(np.sum(np.cos(angles) * weights)))
        return {
            "range": float(np.min(ranges)),
            "bearing": float(_wrap_pi(bearing)),
            "beam_count": int(np.count_nonzero(mask)),
            "point_world": np.mean(finite_points, axis=0).astype(np.float32) if finite_points.size else None,
        }
