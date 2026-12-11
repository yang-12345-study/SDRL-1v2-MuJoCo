# -*- coding: utf-8 -*-
from __future__ import annotations


LIDAR_SENSOR_MODES = frozenset({"raycast", "realistic"})


def sensor_mode_uses_lidar(sensor_mode: str | None) -> bool:
    return str(sensor_mode or "").strip().lower() in LIDAR_SENSOR_MODES


def depth_measurement_valid(
    distance: float,
    *,
    rgb_visible: bool,
    range_min: float,
    range_max: float,
) -> bool:
    if not rgb_visible:
        return False
    return float(range_min) <= float(distance) <= float(range_max)
