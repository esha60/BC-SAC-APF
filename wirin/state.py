"""Observation helpers shared by collection, training, evaluation and inference.

* panorama: three 400x224 frames side by side -> 336x112 (Section III-B)
* route geometry: nearest route point, map-based lateral offset e_lat, heading error psi
* 40-D state vector in the exact order of Table 2
* action <-> CARLA control mapping, Eqs. (4) and (5)

Pure NumPy/OpenCV; CARLA objects are converted to plain records by `wirin.carla_env`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .apf import Box
from .config import Config

STATE_DIM = 40

# Table 2 order. Token slices used by the state Transformer (12 tokens).
STATE_LAYOUT = (
    ["speed", "yaw_rate", "sin_yaw", "cos_yaw"]
    + [f"wp{i}_{k}" for i in range(5) for k in ("dist", "angle")]
    + ["delta_lane", "psi", "left_detected", "right_detected"]
    + [f"obs{j}_{k}" for j in range(4) for k in ("x", "y", "vx", "vy", "range")]
    + ["prev_steer", "prev_accel"]
)
assert len(STATE_LAYOUT) == STATE_DIM

TOKEN_SLICES = ([slice(0, 4)] + [slice(4 + 2 * i, 6 + 2 * i) for i in range(5)] + [slice(14, 18)]
                + [slice(18 + 5 * j, 23 + 5 * j) for j in range(4)] + [slice(38, 40)])
assert len(TOKEN_SLICES) == 12


def wrap_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


# --------------------------------------------------------------------------- panorama
def stitch_panorama(left: np.ndarray, centre: np.ndarray, right: np.ndarray,
                    width: int = 336, height: int = 112) -> np.ndarray:
    """Three HxWx3 RGB uint8 frames side by side, resized to (3, height, width) uint8.

    With 400x224 frames and a 336x112 panorama each camera becomes exactly one 112x112
    strip, which is how the encoder cuts the panorama back into cameras."""
    pano = np.concatenate([left, centre, right], axis=1)
    pano = cv2.resize(pano, (width, height), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(np.transpose(pano, (2, 0, 1)))


def carla_image_to_rgb(raw: bytes, height: int, width: int) -> np.ndarray:
    """CARLA BGRA raw buffer -> HxWx3 RGB uint8."""
    a = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 4)
    return a[:, :, 2::-1].copy()


# --------------------------------------------------------------------------- actions
def action_to_control(action: Sequence[float]) -> Tuple[float, float, float]:
    """Eq. (4): (steer, throttle, brake); throttle and brake are never both non-zero."""
    steer = float(np.clip(action[0], -1.0, 1.0))
    accel = float(np.clip(action[1], -1.0, 1.0))
    return steer, max(accel, 0.0), max(-accel, 0.0)


def control_to_action(steer: float, throttle: float, brake: float) -> np.ndarray:
    """Eq. (5): a_demo = [steer, throttle - brake]."""
    return np.array([float(np.clip(steer, -1, 1)),
                     float(np.clip(float(throttle) - float(brake), -1, 1))], dtype=np.float32)


# --------------------------------------------------------------------------- route geometry
@dataclass
class RoutePoint:
    x: float
    y: float
    yaw: float          # rad
    lane_width: float


def nearest_route_index(route: Sequence[RoutePoint], x: float, y: float) -> int:
    d = [(p.x - x) ** 2 + (p.y - y) ** 2 for p in route]
    return int(np.argmin(d))


def route_lane_geometry(route: Sequence[RoutePoint], ego: Box) -> Tuple[float, float, float, int]:
    """(e_lat, psi, lane_width, nearest index) with respect to the route lane.

    e_lat: signed lateral offset of the vehicle centre from the lane centre (map-based);
    psi: ego yaw minus lane yaw at the nearest route point, wrapped to [-pi, pi]."""
    i = nearest_route_index(route, ego.x, ego.y)
    p = route[i]
    # project on the local segment direction
    n = np.array([-math.sin(p.yaw), math.cos(p.yaw)])
    e_lat = float(np.dot(np.array([ego.x - p.x, ego.y - p.y]), n))
    psi = wrap_angle(ego.yaw - p.yaw)
    return e_lat, psi, p.lane_width, i


def next_route_waypoints(route: Sequence[RoutePoint], ego: Box, idx: int,
                         n: int = 5) -> List[Tuple[float, float]]:
    """(distance, relative angle) of the n route waypoints after the nearest one.

    INTERPRETATION: near the goal, missing waypoints repeat the final waypoint."""
    out = []
    for k in range(1, n + 1):
        p = route[min(idx + k, len(route) - 1)]
        dx, dy = p.x - ego.x, p.y - ego.y
        out.append((math.hypot(dx, dy), wrap_angle(math.atan2(dy, dx) - ego.yaw)))
    return out


def to_ego_frame(ego: Box, x: float, y: float) -> Tuple[float, float]:
    c, s = math.cos(ego.yaw), math.sin(ego.yaw)
    dx, dy = x - ego.x, y - ego.y
    return dx * c + dy * s, -dx * s + dy * c


def rotate_to_ego(ego: Box, vx: float, vy: float) -> Tuple[float, float]:
    c, s = math.cos(ego.yaw), math.sin(ego.yaw)
    return vx * c + vy * s, -vx * s + vy * c


# --------------------------------------------------------------------------- state vector
def build_state(ego: Box, yaw_rate: float, waypoints: Sequence[Tuple[float, float]],
                delta_lane: float, psi: float, left_det: bool, right_det: bool,
                obstacles: Sequence[Box], prev_action: Sequence[float],
                cfg: Optional[Config] = None) -> np.ndarray:
    """40-D state of Table 2. yaw_rate in rad/s. Obstacles: vehicles and pedestrians; the
    four nearest within the obstacle radius, in the ego frame; unused slots are zero."""
    radius = cfg.task.obstacle_radius if cfg else 40.0
    n_obs = cfg.task.n_state_obstacles if cfg else 4
    v = [ego.speed, float(yaw_rate), math.sin(ego.yaw), math.cos(ego.yaw)]
    wps = list(waypoints)[:5]
    assert len(wps) == 5, "need exactly five route waypoints"
    for d, a in wps:
        v += [float(d), float(a)]
    v += [float(delta_lane), float(psi), float(bool(left_det)), float(bool(right_det))]
    near = []
    for o in obstacles:
        ex, ey = to_ego_frame(ego, o.x, o.y)
        r = math.hypot(ex, ey)
        if r <= radius:
            evx, evy = rotate_to_ego(ego, o.vx, o.vy)
            near.append((r, [ex, ey, evx, evy, r]))
    near.sort(key=lambda t: t[0])
    for j in range(n_obs):
        v += near[j][1] if j < len(near) else [0.0] * 5
    v += [float(prev_action[0]), float(prev_action[1])]
    arr = np.nan_to_num(np.asarray(v, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    assert arr.shape == (STATE_DIM,)
    return arr
