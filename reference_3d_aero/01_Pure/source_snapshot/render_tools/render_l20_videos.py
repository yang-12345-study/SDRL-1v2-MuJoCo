#!/usr/bin/env python3
"""
Render 1v2 3D/aero trajectory CSV files into MP4 videos.

This script intentionally uses only numpy + OpenCV so it can run inside the
current L20 Isaac environment without installing extra Python packages.
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


@dataclass(frozen=True)
class ActorSpec:
    name: str
    x: str
    y: str
    z: str
    color: tuple[int, int, int]


@dataclass
class Trajectory:
    mode: str
    csv_path: Path
    case_id: int | None
    episode: int | None
    steps: list[int]
    positions: np.ndarray
    actors: list[ActorSpec]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render 1v2 trajectory CSV to MP4.")
    parser.add_argument("--csv", type=Path, required=True, help="Input trajectory CSV.")
    parser.add_argument("--out", type=Path, required=True, help="Output MP4 path.")
    parser.add_argument("--mode", choices=["auto", "3d", "aero"], default="auto")
    parser.add_argument("--case", type=int, default=None, help="Case id to render. Defaults to first case.")
    parser.add_argument("--episode", type=int, default=None, help="Episode to render. Defaults to first episode in case.")
    parser.add_argument("--max-frames", type=int, default=600, help="0 means render all selected rows.")
    parser.add_argument("--stride", type=int, default=1, help="Keep one row every N rows.")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--trail", type=int, default=180, help="Trail length in rendered frames.")
    parser.add_argument("--azim", type=float, default=-42.0, help="Camera azimuth in degrees.")
    parser.add_argument("--elev", type=float, default=27.0, help="Camera elevation in degrees.")
    parser.add_argument("--zoom", type=float, default=1.0)
    parser.add_argument("--preview", type=Path, default=None, help="Optional PNG preview of the final frame.")
    parser.add_argument("--overlay", action="store_true", help="Draw a small debug label.")
    return parser.parse_args()


def detect_schema(fieldnames: Iterable[str], requested_mode: str) -> tuple[str, list[ActorSpec], str, str, str]:
    fields = set(fieldnames)
    if requested_mode in ("auto", "3d") and "Evader_X" in fields:
        return (
            "3d",
            [
                ActorSpec("Evader", "Evader_X", "Evader_Y", "Evader_Z", (210, 185, 0)),
                ActorSpec("Pursuer 1", "Pursuer1_X", "Pursuer1_Y", "Pursuer1_Z", (20, 20, 20)),
                ActorSpec("Pursuer 2", "Pursuer2_X", "Pursuer2_Y", "Pursuer2_Z", (45, 90, 160)),
            ],
            "CaseID",
            "Episode",
            "Step",
        )
    if requested_mode in ("auto", "aero") and "e_x" in fields:
        return (
            "aero",
            [
                ActorSpec("Evader", "e_x", "e_y", "e_z", (210, 185, 0)),
                ActorSpec("Pursuer 1", "p1_x", "p1_y", "p1_z", (20, 20, 20)),
                ActorSpec("Pursuer 2", "p2_x", "p2_y", "p2_z", (45, 90, 160)),
            ],
            "case_id",
            "episode",
            "step",
        )
    raise ValueError(f"Cannot detect trajectory schema from fields: {sorted(fields)[:12]}")


def fnum(value: str | None, default: float = 0.0) -> float:
    if value is None or value == "":
        return default
    return float(value)


def inum(value: str | None, default: int = 0) -> int:
    return int(round(fnum(value, float(default))))


def load_trajectory(
    csv_path: Path,
    requested_mode: str,
    case_id: int | None,
    episode: int | None,
    max_frames: int,
    stride: int,
) -> Trajectory:
    stride = max(1, stride)
    rows_seen = 0
    steps: list[int] = []
    positions: list[list[list[float]]] = []
    selected_case = case_id
    selected_episode = episode

    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"Empty CSV: {csv_path}")
        mode, actors, case_col, episode_col, step_col = detect_schema(reader.fieldnames, requested_mode)

        for row in reader:
            row_case = inum(row.get(case_col), 0)
            row_episode = inum(row.get(episode_col), 1)

            if selected_case is None:
                selected_case = row_case
            if row_case != selected_case:
                if positions:
                    break
                continue

            if selected_episode is None:
                selected_episode = row_episode
            if row_episode != selected_episode:
                if positions:
                    break
                continue

            if rows_seen % stride == 0:
                frame_positions: list[list[float]] = []
                valid = True
                for actor in actors:
                    try:
                        frame_positions.append(
                            [
                                fnum(row.get(actor.x)),
                                fnum(row.get(actor.y)),
                                fnum(row.get(actor.z)),
                            ]
                        )
                    except ValueError:
                        valid = False
                        break
                if valid:
                    positions.append(frame_positions)
                    steps.append(inum(row.get(step_col), len(steps)))
                    if max_frames > 0 and len(positions) >= max_frames:
                        break
            rows_seen += 1

    if not positions:
        raise ValueError(f"No rows selected from {csv_path}")

    return Trajectory(
        mode=mode,
        csv_path=csv_path,
        case_id=selected_case,
        episode=selected_episode,
        steps=steps,
        positions=np.asarray(positions, dtype=np.float32),
        actors=actors,
    )


def unit(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm < 1e-6:
        return vec * 0.0
    return vec / norm


class OrthoCamera:
    def __init__(
        self,
        points: np.ndarray,
        width: int,
        height: int,
        azim_deg: float,
        elev_deg: float,
        zoom: float,
        margin: int = 74,
    ) -> None:
        self.width = width
        self.height = height
        flat = points.reshape(-1, 3)
        self.center = np.mean(flat, axis=0)

        azim = math.radians(azim_deg)
        elev = math.radians(elev_deg)
        forward = np.array(
            [math.cos(elev) * math.cos(azim), math.cos(elev) * math.sin(azim), math.sin(elev)],
            dtype=np.float32,
        )
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        right = unit(np.cross(world_up, forward))
        up = unit(np.cross(forward, right))
        self.right = right
        self.up = up
        self.forward = forward

        uv = self.project_raw(points.reshape(-1, 3))
        min_uv = np.min(uv, axis=0)
        max_uv = np.max(uv, axis=0)
        span = np.maximum(max_uv - min_uv, 1.0)
        fit_w = max(1.0, width - 2.0 * margin) / span[0]
        fit_h = max(1.0, height - 2.0 * margin) / span[1]
        self.scale = min(fit_w, fit_h) * max(0.05, zoom)
        self.offset = np.array(
            [
                width * 0.5 - (min_uv[0] + max_uv[0]) * 0.5 * self.scale,
                height * 0.5 + (min_uv[1] + max_uv[1]) * 0.5 * self.scale,
            ],
            dtype=np.float32,
        )

    def project_raw(self, points: np.ndarray) -> np.ndarray:
        rel = points - self.center
        u = rel @ self.right
        v = rel @ self.up
        return np.stack([u, v], axis=-1)

    def project(self, points: np.ndarray) -> np.ndarray:
        uv = self.project_raw(points)
        out = np.empty_like(uv)
        out[:, 0] = uv[:, 0] * self.scale + self.offset[0]
        out[:, 1] = -uv[:, 1] * self.scale + self.offset[1]
        return out

    def project_one(self, point: np.ndarray) -> np.ndarray:
        return self.project(point.reshape(1, 3))[0]

    def depth(self, point: np.ndarray) -> float:
        return float((point - self.center) @ self.forward)


def nice_step(span: float, target_lines: int = 8) -> float:
    raw = max(span / max(1, target_lines), 1.0)
    base = 10 ** math.floor(math.log10(raw))
    for multiple in (1, 2, 5, 10):
        step = base * multiple
        if step >= raw:
            return step
    return base * 10


def blend(color_a: tuple[int, int, int], color_b: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    return tuple(int(round(a * (1.0 - t) + b * t)) for a, b in zip(color_a, color_b))


def draw_ground(frame: np.ndarray, camera: OrthoCamera, positions: np.ndarray) -> None:
    flat = positions.reshape(-1, 3)
    mins = np.min(flat, axis=0)
    maxs = np.max(flat, axis=0)
    xy_span = max(float(maxs[0] - mins[0]), float(maxs[1] - mins[1]), 1.0)
    z_span = max(float(maxs[2] - mins[2]), 1.0)
    pad_xy = xy_span * 0.16
    ground_z = float(mins[2] - z_span * 0.10)

    x0 = math.floor((float(mins[0]) - pad_xy) / 100.0) * 100.0
    x1 = math.ceil((float(maxs[0]) + pad_xy) / 100.0) * 100.0
    y0 = math.floor((float(mins[1]) - pad_xy) / 100.0) * 100.0
    y1 = math.ceil((float(maxs[1]) + pad_xy) / 100.0) * 100.0

    corners = np.array(
        [[x0, y0, ground_z], [x1, y0, ground_z], [x1, y1, ground_z], [x0, y1, ground_z]],
        dtype=np.float32,
    )
    projected = camera.project(corners).astype(np.int32)
    cv2.fillConvexPoly(frame, projected, (213, 215, 215), lineType=cv2.LINE_AA)

    step = nice_step(max(x1 - x0, y1 - y0), target_lines=10)
    grid_color = (154, 158, 158)
    axis_x_color = (120, 110, 90)
    axis_y_color = (110, 125, 150)

    x = math.ceil(x0 / step) * step
    while x <= x1 + 1e-6:
        pts = camera.project(np.array([[x, y0, ground_z], [x, y1, ground_z]], dtype=np.float32)).astype(np.int32)
        color = axis_x_color if abs(x) < step * 0.25 else grid_color
        cv2.line(frame, tuple(pts[0]), tuple(pts[1]), color, 1, cv2.LINE_AA)
        x += step

    y = math.ceil(y0 / step) * step
    while y <= y1 + 1e-6:
        pts = camera.project(np.array([[x0, y, ground_z], [x1, y, ground_z]], dtype=np.float32)).astype(np.int32)
        color = axis_y_color if abs(y) < step * 0.25 else grid_color
        cv2.line(frame, tuple(pts[0]), tuple(pts[1]), color, 1, cv2.LINE_AA)
        y += step

    cv2.polylines(frame, [projected], True, (190, 192, 192), 1, cv2.LINE_AA)


def draw_trail(
    frame: np.ndarray,
    camera: OrthoCamera,
    positions: np.ndarray,
    actor_index: int,
    current: int,
    trail_len: int,
    color: tuple[int, int, int],
) -> None:
    start = max(0, current - trail_len)
    segment = positions[start : current + 1, actor_index, :]
    if len(segment) < 2:
        return
    pts = camera.project(segment).astype(np.int32)
    pale = blend((240, 240, 238), color, 0.30)
    n = len(pts)
    for idx in range(n - 1):
        t = (idx + 1) / max(1, n - 1)
        line_color = blend(pale, color, 0.30 + 0.55 * t)
        thickness = 1 if t < 0.68 else 2
        cv2.line(frame, tuple(pts[idx]), tuple(pts[idx + 1]), line_color, thickness, cv2.LINE_AA)


def draw_aircraft(
    frame: np.ndarray,
    camera: OrthoCamera,
    positions: np.ndarray,
    actor_index: int,
    current: int,
    color: tuple[int, int, int],
) -> None:
    now3 = positions[current, actor_index]
    now = camera.project_one(now3)
    prev_index = max(0, current - 4)
    prev = camera.project_one(positions[prev_index, actor_index])
    direction = now - prev
    if float(np.linalg.norm(direction)) < 1.5 and current + 1 < len(positions):
        direction = camera.project_one(positions[current + 1, actor_index]) - now
    if float(np.linalg.norm(direction)) < 1.5:
        direction = np.array([1.0, 0.0], dtype=np.float32)
    direction = unit(direction.astype(np.float32))
    normal = np.array([-direction[1], direction[0]], dtype=np.float32)

    length = 21.0
    wing = 10.0
    nose = now + direction * length
    tail = now - direction * length * 0.58
    left = now - direction * length * 0.06 + normal * wing
    right = now - direction * length * 0.06 - normal * wing
    tail_left = now - direction * length * 0.43 + normal * wing * 0.35
    tail_right = now - direction * length * 0.43 - normal * wing * 0.35

    outline = np.array([nose, left, tail_left, tail, tail_right, right], dtype=np.int32)
    shadow = outline + np.array([1, 2], dtype=np.int32)
    cv2.fillConvexPoly(frame, shadow, (88, 88, 88), lineType=cv2.LINE_AA)
    cv2.fillConvexPoly(frame, outline, color, lineType=cv2.LINE_AA)
    cv2.polylines(frame, [outline], True, blend((0, 0, 0), color, 0.28), 1, cv2.LINE_AA)
    cv2.line(frame, tuple(tail.astype(np.int32)), tuple(nose.astype(np.int32)), blend((255, 255, 255), color, 0.55), 1, cv2.LINE_AA)


def draw_goal_hint(frame: np.ndarray, camera: OrthoCamera, positions: np.ndarray) -> None:
    evader = positions[:, 0, :]
    goal = evader[-1].copy()
    goal[0] += max(350.0, float(np.ptp(evader[:, 0])) * 0.10)
    point = camera.project_one(goal).astype(np.int32)
    cv2.circle(frame, tuple(point), 5, (200, 170, 0), -1, cv2.LINE_AA)


def render_video(traj: Trajectory, args: argparse.Namespace) -> None:
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.preview:
        args.preview.parent.mkdir(parents=True, exist_ok=True)

    camera_points = traj.positions.copy()
    flat = camera_points.reshape(-1, 3)
    mins = np.min(flat, axis=0)
    maxs = np.max(flat, axis=0)
    pad = np.maximum(maxs - mins, 1.0) * np.array([0.18, 0.18, 0.22], dtype=np.float32)
    extra = np.array(
        [
            mins - pad,
            maxs + pad,
            [mins[0] - pad[0], maxs[1] + pad[1], mins[2] - pad[2]],
            [maxs[0] + pad[0], mins[1] - pad[1], mins[2] - pad[2]],
        ],
        dtype=np.float32,
    )
    camera_points = np.concatenate([camera_points.reshape(-1, 3), extra], axis=0)
    camera = OrthoCamera(camera_points, args.width, args.height, args.azim, args.elev, args.zoom)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(args.out), fourcc, args.fps, (args.width, args.height))
    if not writer.isOpened():
        raise RuntimeError(f"OpenCV could not open video writer: {args.out}")

    bg = np.full((args.height, args.width, 3), (246, 245, 242), dtype=np.uint8)
    last_frame = None
    total = len(traj.positions)
    for frame_idx in range(total):
        frame = bg.copy()
        draw_ground(frame, camera, traj.positions)
        draw_goal_hint(frame, camera, traj.positions)

        for actor_idx, actor in enumerate(traj.actors):
            draw_trail(frame, camera, traj.positions, actor_idx, frame_idx, args.trail, actor.color)

        order = sorted(range(len(traj.actors)), key=lambda idx: camera.depth(traj.positions[frame_idx, idx]))
        for actor_idx in order:
            draw_aircraft(frame, camera, traj.positions, actor_idx, frame_idx, traj.actors[actor_idx].color)

        if args.overlay:
            label = (
                f"{traj.mode.upper()}  case={traj.case_id}  ep={traj.episode}  "
                f"step={traj.steps[frame_idx]}  frame={frame_idx + 1}/{total}"
            )
            cv2.putText(frame, label, (26, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (35, 35, 35), 2, cv2.LINE_AA)
            cv2.putText(frame, label, (26, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (245, 245, 245), 1, cv2.LINE_AA)

        writer.write(frame)
        last_frame = frame

        if total >= 10 and (frame_idx + 1) % max(1, total // 10) == 0:
            print(f"rendered {frame_idx + 1}/{total} frames", flush=True)

    writer.release()
    if args.preview and last_frame is not None:
        cv2.imwrite(str(args.preview), last_frame)

    print(
        f"done: {args.out} | mode={traj.mode} case={traj.case_id} episode={traj.episode} frames={total}",
        flush=True,
    )


def main() -> None:
    args = parse_args()
    traj = load_trajectory(
        csv_path=args.csv,
        requested_mode=args.mode,
        case_id=args.case,
        episode=args.episode,
        max_frames=args.max_frames,
        stride=args.stride,
    )
    render_video(traj, args)


if __name__ == "__main__":
    main()
