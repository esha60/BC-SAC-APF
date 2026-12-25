"""APF module of Section IV-E: training reward (Eqs. 18-25) and deployment filter (Eqs. 26-29).

Pure NumPy, no CARLA import, so every equation is unit-tested offline. The CARLA environment
turns simulator actors into `Box` records and calls these functions.

The two uses are deliberately separate:
  * reward:  speed-dependent elliptical field, parameters d_s, t_h, b, d_lat, w, U_ref
  * filter:  classical repulsive potential, parameters k_rep, d0, rho floor, d_min
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .config import FilterConfig, RewardConfig


@dataclass
class Box:
    """A road user as a 2-D oriented bounding box with a planar velocity (world frame)."""
    x: float
    y: float
    yaw: float            # rad
    half_len: float
    half_wid: float
    vx: float = 0.0
    vy: float = 0.0
    kind: str = "vehicle"  # "vehicle" or "pedestrian"
    actor_id: int = -1

    @property
    def speed(self) -> float:
        return math.hypot(self.vx, self.vy)

    def heading(self) -> np.ndarray:
        return np.array([math.cos(self.yaw), math.sin(self.yaw)])

    def corners(self) -> np.ndarray:
        return box_corners(self.x, self.y, self.yaw, self.half_len, self.half_wid)


# --------------------------------------------------------------------------- geometry
def box_corners(cx: float, cy: float, yaw: float, half_len: float, half_wid: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    pts = [(half_len, half_wid), (-half_len, half_wid), (-half_len, -half_wid), (half_len, -half_wid)]
    return np.array([(cx + x * c - y * s, cy + x * s + y * c) for x, y in pts])


def _seg_point(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> Tuple[float, np.ndarray]:
    ab = b - a
    denom = float(np.dot(ab, ab))
    t = 0.0 if denom == 0.0 else float(np.clip(np.dot(p - a, ab) / denom, 0.0, 1.0))
    q = a + t * ab
    return float(np.linalg.norm(p - q)), q


def _overlap(P: np.ndarray, Q: np.ndarray) -> bool:
    """Separating-axis test for two convex polygons."""
    for poly in (P, Q):
        for i in range(len(poly)):
            e = poly[(i + 1) % len(poly)] - poly[i]
            n = np.array([-e[1], e[0]])
            a, b = P @ n, Q @ n
            if a.max() < b.min() or b.max() < a.min():
                return False
    return True


def box_gap(P: np.ndarray, Q: np.ndarray) -> Tuple[float, np.ndarray]:
    """Gap rho between convex polygons P (ego) and Q (obstacle) and the unit vector
    rho_hat from the nearest point of the obstacle to the nearest point of the ego."""
    if _overlap(P, Q):
        d = P.mean(0) - Q.mean(0)
        n = float(np.linalg.norm(d))
        return 0.0, (d / n if n > 0 else np.array([1.0, 0.0]))
    best = (math.inf, None, None)
    for src, dst, ego_side in ((P, Q, True), (Q, P, False)):
        for p in src:
            for i in range(len(dst)):
                d, q = _seg_point(p, dst[i], dst[(i + 1) % len(dst)])
                if d < best[0]:
                    best = (d, p, q) if ego_side else (d, q, p)   # (gap, ego point, obstacle point)
    gap, pe, po = best
    v = pe - po
    return float(gap), v / float(np.linalg.norm(v))


def projected_gaps(ego: Box, obs: Box) -> Tuple[float, float]:
    """(g_lon, g_lat): gaps between the two boxes along and across the ego heading h_hat.

    Each box is projected onto h_hat and onto its normal; a gap is the separation of the two
    projected intervals (0 when they overlap)."""
    h = ego.heading()
    n = np.array([-h[1], h[0]])
    P, Q = ego.corners(), obs.corners()

    def interval_gap(axis: np.ndarray) -> float:
        a, b = P @ axis, Q @ axis
        return float(max(0.0, b.min() - a.max(), a.min() - b.max()))

    return interval_gap(h), interval_gap(n)


def obstacles_in_radius(ego: Box, obstacles: Iterable[Box], radius: float) -> List[Box]:
    return [o for o in obstacles if math.hypot(o.x - ego.x, o.y - ego.y) <= radius]


# --------------------------------------------------------------------------- reward field
def obstacle_forward_speed(ego: Box, obs: Box, cfg: RewardConfig) -> float:
    """v_i >= 0: obstacle velocity component along h_hat, zero for oncoming and crossing users.

    INTERPRETATION: a road user is "oncoming or crossing" when its direction of motion is more
    than `same_direction_max_angle_deg` away from the ego heading."""
    if obs.speed < 1e-3:
        return 0.0
    h = ego.heading()
    v = np.array([obs.vx, obs.vy])
    cos_angle = float(np.dot(v, h)) / obs.speed
    if cos_angle < math.cos(math.radians(cfg.same_direction_max_angle_deg)):
        return 0.0
    return max(0.0, float(np.dot(v, h)))


def longitudinal_reach(v: float, v_i: float, cfg: RewardConfig) -> float:
    """Eq. (18): d_lon,i = d_s + v t_h + max(0, v^2 - v_i^2) / (2 b)."""
    return cfg.d_s + v * cfg.t_h + max(0.0, v * v - v_i * v_i) / (2.0 * cfg.b)


def normalized_gap(g_lon: float, g_lat: float, d_lon: float, cfg: RewardConfig) -> float:
    """Eq. (19)."""
    return max(cfg.eta_floor, math.sqrt((g_lon / d_lon) ** 2 + (g_lat / cfg.d_lat) ** 2))


def potential(eta: float) -> float:
    """Eq. (20): U_i = 0.5 (1/eta - 1)^2 inside the field, 0 outside."""
    return 0.5 * (1.0 / eta - 1.0) ** 2 if eta < 1.0 else 0.0


def apf_penalty_from_potentials(potentials: Sequence[float], cfg: RewardConfig) -> float:
    """Eq. (24): R_APF = -w tanh(sum_i U_i / U_ref)."""
    return -cfg.w * math.tanh(float(sum(potentials)) / cfg.u_ref)


def apf_reward(ego: Box, obstacles: Sequence[Box], cfg: RewardConfig, radius: float = 40.0) -> dict:
    """R_APF of the current step, summed over all vehicles and pedestrians within `radius`."""
    v = ego.speed
    details = []
    for o in obstacles_in_radius(ego, obstacles, radius):
        g_lon, g_lat = projected_gaps(ego, o)
        v_i = obstacle_forward_speed(ego, o, cfg)
        d_lon = longitudinal_reach(v, v_i, cfg)
        eta = normalized_gap(g_lon, g_lat, d_lon, cfg)
        details.append({"id": o.actor_id, "g_lon": g_lon, "g_lat": g_lat, "v_i": v_i,
                        "d_lon": d_lon, "eta": eta, "U": potential(eta)})
    u_sum = float(sum(d["U"] for d in details))
    return {"R_APF": apf_penalty_from_potentials([d["U"] for d in details], cfg),
            "U_sum": u_sum, "per_obstacle": details}


# --------------------------------------------------------------------------- driving reward
def speed_reward(v: float, psi: float, cfg: RewardConfig) -> float:
    """Eq. (22)."""
    return cfg.speed_weight * float(np.clip(v * math.cos(psi) / cfg.v_ref, 0.0, 1.0))


def offroad_reward(e_lat: float, lane_width: float, cfg: RewardConfig) -> float:
    """Eq. (23) with d_edge = |e_lat| - w_lane / 2 (negative inside the lane)."""
    d_edge = abs(e_lat) - lane_width / 2.0
    return float(np.clip(-cfg.d_off - d_edge, cfg.off_floor, 0.0))


def step_reward(ego: Box, psi: float, e_lat: float, lane_width: float,
                obstacles: Sequence[Box], terminal: bool, cfg: RewardConfig,
                radius: float = 40.0) -> dict:
    """Eq. (21): r = r_v + r_off + R_APF - C d.

    R_APF is dropped when cfg.use_apf_reward is False (no-APF and SAC-from-scratch ablations);
    the terminal penalty -C d is part of the driving reward and is always kept."""
    r_v = speed_reward(ego.speed, psi, cfg)
    r_off = offroad_reward(e_lat, lane_width, cfg)
    if cfg.use_apf_reward:
        apf = apf_reward(ego, obstacles, cfg, radius)
    else:
        apf = {"R_APF": 0.0, "U_sum": 0.0, "per_obstacle": []}
    r_term = -cfg.terminal_penalty if terminal else 0.0
    return {"reward": r_v + r_off + apf["R_APF"] + r_term, "r_v": r_v, "r_off": r_off,
            "R_APF": apf["R_APF"], "U_sum": apf["U_sum"], "r_terminal": r_term}


# --------------------------------------------------------------------------- deployment filter
def filter_potential(rho: float, cfg: FilterConfig) -> float:
    """Eq. (26)."""
    if rho >= cfg.d0:
        return 0.0
    r = max(rho, cfg.rho_floor)
    return 0.5 * cfg.k_rep * (1.0 / r - 1.0 / cfg.d0) ** 2


def filter_force(rho: float, rho_hat: np.ndarray, cfg: FilterConfig) -> np.ndarray:
    """Eq. (27): F_i = k_rep (1/rho - 1/d0) rho^-2 rho_hat for rho < d0."""
    if rho >= cfg.d0:
        return np.zeros(2)
    r = max(rho, cfg.rho_floor)
    return cfg.k_rep * (1.0 / r - 1.0 / cfg.d0) / (r * r) * np.asarray(rho_hat, dtype=float)


def opposing_force(ego: Box, obstacles: Sequence[Box], cfg: FilterConfig,
                   radius: float = 40.0) -> Tuple[float, float]:
    """Eq. (28): F_lon = sum_i max(0, -F_i . h_hat). Returns (F_lon, min_rho)."""
    h = ego.heading()
    P = ego.corners()
    f_lon, min_rho = 0.0, math.inf
    for o in obstacles_in_radius(ego, obstacles, radius):
        rho, rho_hat = box_gap(P, o.corners())
        min_rho = min(min_rho, rho)
        f_lon += max(0.0, -float(np.dot(filter_force(rho, rho_hat, cfg), h)))
    return f_lon, min_rho


def deployment_filter(action: np.ndarray, ego: Box, obstacles: Sequence[Box],
                      cfg: FilterConfig, radius: float = 40.0) -> Tuple[np.ndarray, bool, float]:
    """a_accel <- min(0, a_accel) when F_lon > F_thr; steering untouched. Never brakes by itself.

    Returns (filtered action, fired, F_lon)."""
    f_lon, _ = opposing_force(ego, obstacles, cfg, radius)
    out = np.array(action, dtype=np.float32).copy()
    fired = f_lon > cfg.f_thr
    if fired:
        out[1] = min(0.0, float(out[1]))
    return out, bool(fired), float(f_lon)


def min_gap(ego: Box, obstacles: Sequence[Box], radius: float = 40.0) -> float:
    """Smallest bounding-box gap rho (used by the near-miss and min-gap metrics)."""
    P = ego.corners()
    gaps = [box_gap(P, o.corners())[0] for o in obstacles_in_radius(ego, obstacles, radius)]
    return float(min(gaps)) if gaps else math.inf
