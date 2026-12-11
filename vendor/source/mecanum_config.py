# -*- coding: utf-8 -*-
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

try:
    import yaml
except ModuleNotFoundError:
    yaml = None


def _parse_scalar(text: str) -> Any:
    raw = text.strip()
    if raw == "":
        return ""
    low = raw.lower()
    if low in ("true", "false"):
        return low == "true"
    if low in ("null", "none"):
        return None
    if raw.startswith("[") and raw.endswith("]"):
        inner = raw[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(part.strip()) for part in inner.split(",")]
    try:
        if any(ch in raw for ch in (".", "e", "E")):
            return float(raw)
        return int(raw)
    except ValueError:
        return raw.strip("'\"")


def _load_simple_yaml(text: str) -> Dict[str, Any]:
    """Tiny YAML subset loader for the project calibration file.

    It supports nested mappings, inline lists/mappings, booleans, and block
    lists. PyYAML is preferred when installed; this fallback keeps remote Isaac
    Python environments usable when only the standard library is available.
    """

    root: Dict[str, Any] = {}
    stack: list[tuple[int, Any]] = [(-1, root)]
    pending_list_key: tuple[int, Dict[str, Any], str] | None = None
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()
        while stack and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if stripped.startswith("- "):
            value = _parse_scalar(stripped[2:])
            if not isinstance(parent, list):
                if pending_list_key is None:
                    raise ValueError(f"unsupported YAML list without parent: {raw_line}")
                _, mapping, key = pending_list_key
                mapping[key] = []
                stack.append((pending_list_key[0], mapping[key]))
                parent = mapping[key]
            parent.append(value)
            continue
        if ":" not in stripped or not isinstance(parent, dict):
            raise ValueError(f"unsupported YAML line: {raw_line}")
        key, value_text = stripped.split(":", 1)
        key = key.strip()
        value_text = value_text.strip()
        if value_text == "":
            parent[key] = {}
            pending_list_key = (indent, parent, key)
            stack.append((indent, parent[key]))
        else:
            parent[key] = _parse_scalar(value_text)
            pending_list_key = None
    return root


def _flatten(prefix: str, value: Any, out: Dict[str, Any]) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            next_prefix = f"{prefix}_{key}" if prefix else str(key)
            _flatten(next_prefix, child, out)
    else:
        out[prefix] = value


def load_mecanum_param_overrides(*paths: str | None) -> Dict[str, Any]:
    """Load mecanum YAML files into IsaacMecanumParams field names.

    The loader accepts the project YAML shape:
      drive.vx.max_value -> mecanum_vx_max
      drive.slip_matrix -> mecanum_slip_m00 ... mecanum_slip_m22
      observation.camera_hz -> obs_camera_hz

    Unknown keys are left out intentionally; dataclass filtering happens in
    train/eval before constructing the params object.
    """

    merged: Dict[str, Any] = {}
    for raw in paths:
        if not raw:
            continue
        path = Path(raw)
        if not path.exists():
            raise FileNotFoundError(f"mecanum config not found: {path}")
        text = path.read_text(encoding="utf-8")
        data = (yaml.safe_load(text) if yaml is not None else _load_simple_yaml(text)) or {}
        if not isinstance(data, dict):
            raise ValueError(f"mecanum config must be a mapping: {path}")
        merged.update(_one_file_overrides(data))
    return merged


def _one_file_overrides(data: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}

    drive = data.get("drive", {}) or {}
    if isinstance(drive, dict):
        if "pursuer_speed_ratio" in drive:
            out["pursuer_speed_ratio"] = drive["pursuer_speed_ratio"]
        for axis in ("vx", "vy", "wz"):
            section = drive.get(axis, {}) or {}
            if not isinstance(section, dict):
                continue
            for key, value in section.items():
                mapped = "max" if key in ("max_value", "max_speed", "max_rate") else key
                if mapped == "max":
                    out[f"mecanum_{axis}_max"] = value
                else:
                    out[f"mecanum_{axis}_{mapped}"] = value
        if "slip_randomization" in drive:
            out["mecanum_slip_randomization"] = drive["slip_randomization"]
        if "additive_noise_std" in drive:
            values = list(drive["additive_noise_std"])
            if len(values) != 3:
                raise ValueError("drive.additive_noise_std must have 3 values")
            out["mecanum_additive_noise_vx"] = values[0]
            out["mecanum_additive_noise_vy"] = values[1]
            out["mecanum_additive_noise_wz"] = values[2]
        if "slip_matrix" in drive:
            matrix = drive["slip_matrix"]
            if len(matrix) != 3 or any(len(row) != 3 for row in matrix):
                raise ValueError("drive.slip_matrix must be 3x3")
            for i, row in enumerate(matrix):
                for j, value in enumerate(row):
                    out[f"mecanum_slip_m{i}{j}"] = value
            out["mecanum_vy_efficiency"] = matrix[1][1]
            out["mecanum_cross_coupling"] = max(abs(float(matrix[0][1])), abs(float(matrix[1][0])))

    observation = data.get("observation", {}) or {}
    if isinstance(observation, dict):
        for key, value in observation.items():
            if key == "contract":
                continue
            if key == "bearing_noise_std_deg":
                out["obs_bearing_noise_deg"] = value
            else:
                out[f"obs_{key}"] = value

    sensor = data.get("sensor", {}) or {}
    if isinstance(sensor, dict):
        if "mode" in sensor:
            out["sensor_mode"] = str(sensor["mode"])

    camera = data.get("camera", {}) or {}
    if isinstance(camera, dict):
        for key, value in camera.items():
            mapped = "camera_dropout" if key == "dropout" else f"camera_{key}"
            out[mapped] = value

    hsv = data.get("hsv", {}) or {}
    if isinstance(hsv, dict):
        for key, value in hsv.items():
            out[f"hsv_{key}"] = value

    lidar = data.get("lidar", {}) or {}
    if isinstance(lidar, dict):
        for key, value in lidar.items():
            out[f"lidar_{key}"] = value

    task = data.get("task", {}) or {}
    if isinstance(task, dict):
        _flatten("", task, out)

    return out
