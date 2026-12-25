"""Central configuration: every value of Sections III-V and Table 4 of the paper.

Nothing here is tuned. Values the paper does not give are marked INTERPRETATION and
explained in IMPLEMENTATION_NOTES.md.
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


# --------------------------------------------------------------------------- simulator
@dataclass
class SimConfig:
    # Section III-A uses 0.9.14. Override with WIRIN_CARLA_VERSION (e.g. 0.9.15).
    carla_version: str = field(default_factory=lambda: os.environ.get("WIRIN_CARLA_VERSION", "0.9.14"))
    host: str = "127.0.0.1"
    port: int = 2000
    tm_port: int = 8000
    town: str = "Town01"
    weather: str = "ClearNoon"
    dt: float = 0.1                         # synchronous step, 10 Hz
    ego_blueprint: str = "vehicle.lincoln.mkz_2017"
    n_vehicles: int = 20
    n_pedestrians: int = 10
    tm_target_speed: float = 11.1           # m/s (40 km/h), NPCs and expert
    tm_min_distance: float = 2.5            # m, TM distance to leading vehicle
    client_timeout: float = 20.0


@dataclass
class SensorConfig:
    cam_width: int = 400
    cam_height: int = 224
    cam_fov: float = 90.0
    cam_yaws: Tuple[float, float, float] = (-85.0, 0.0, 85.0)   # left, centre, right
    cam_x: float = 2.0
    cam_z: float = 1.5
    pano_width: int = 336
    pano_height: int = 112
    # LiDAR: Section V-B says no LiDAR is attached during training or evaluation.
    # It can be switched on for the Fig. 3 visualisation only; its data never reaches
    # the policy, the reward or the filter.
    lidar_for_visualization: bool = False
    lidar_range: float = 50.0
    lidar_rotation_frequency: float = 20.0
    lidar_channels: int = 64
    lidar_points_per_second: int = 600_000
    lidar_upper_fov: float = 10.0
    lidar_lower_fov: float = -30.0
    lidar_x: float = 1.5
    lidar_z: float = 2.4


@dataclass
class LaneDetectionConfig:
    gaussian_kernel: int = 5
    canny_low: int = 50
    canny_high: int = 150
    # INTERPRETATION: Hough and ROI parameters are not given in the paper.
    hough_rho: float = 1.0
    hough_theta_deg: float = 1.0
    hough_threshold: int = 20
    hough_min_line_length: int = 20
    hough_max_line_gap: int = 50
    roi_top_frac: float = 0.55             # top edge of the trapezoid (fraction of height)
    roi_top_width_frac: float = 0.30       # width of the top edge (fraction of width)
    roi_bottom_width_frac: float = 1.00    # width of the bottom edge
    min_abs_slope: float = 0.3
    max_abs_slope: float = 5.0
    nominal_lane_width_px: float = 300.0   # used only when one boundary is missing
    min_lane_width_px: float = 40.0        # narrower detections are treated as invalid


# --------------------------------------------------------------------------- task / episodes
@dataclass
class TaskConfig:
    route_waypoints: int = 30              # M
    waypoint_spacing: float = 2.0          # m
    goal_radius: float = 5.0               # m
    max_episode_steps: int = 500
    lane_departure_steps: int = 20         # 2 s outside the route lane -> terminal
    train_spawn_points: Tuple[int, int] = (0, 49)
    eval_spawn_points: Tuple[int, int] = (50, 69)
    obstacle_radius: float = 40.0          # m, state, reward and filter
    n_state_obstacles: int = 4
    n_state_waypoints: int = 5


# --------------------------------------------------------------------------- reward + APF
@dataclass
class RewardConfig:
    v_ref: float = 11.1                    # m/s
    speed_weight: float = 0.5
    d_off: float = 1.0                     # m
    off_floor: float = -2.0
    terminal_penalty: float = 40.0         # C. NOTE: Eq. (25) needs C >= 55 at alpha0 = 0.7;
                                           # the paper reports C = 40 and so do we.
    # APF reward, Eqs. (18)-(20), (24)
    use_apf_reward: bool = True
    d_s: float = 2.0                       # m, standstill margin
    t_h: float = 0.5                       # s, time headway
    b: float = 6.0                         # m/s^2, deceleration
    d_lat: float = 1.5                     # m, lateral reach
    eta_floor: float = 0.05
    w: float = 1.0
    u_ref: float = 0.5
    # INTERPRETATION: "oncoming and crossing" = obstacle heading more than this angle
    # away from the ego heading; their v_i is set to 0.
    same_direction_max_angle_deg: float = 45.0


@dataclass
class FilterConfig:
    """Deployment filter, Eqs. (26)-(29). Separate from the reward on purpose."""
    k_rep: float = 4.0
    d0: float = 4.0                        # m
    rho_floor: float = 0.05                # m
    d_min: float = 1.5                     # m

    @property
    def f_thr(self) -> float:              # Eq. (29), ~0.741
        return self.k_rep * (1.0 / self.d_min - 1.0 / self.d0) / self.d_min ** 2


# --------------------------------------------------------------------------- model
@dataclass
class ModelConfig:
    state_dim: int = 40
    action_dim: int = 2
    visual_dim: int = 512
    state_emb_dim: int = 128
    embed_dim: int = 256
    n_tokens: int = 12
    transformer_layers: int = 2
    transformer_heads: int = 4
    transformer_ff: int = 512
    transformer_dropout: float = 0.1
    actor_hidden: int = 256
    critic_hidden: int = 256
    log_std_min: float = -5.0
    log_std_max: float = 2.0
    tanh_eps: float = 1e-6
    pretrained_backbone: bool = True       # ImageNet weights (set False in offline tests)
    # INTERPRETATION: the paper does not state the pixel normalisation; ImageNet mean/std
    # is applied inside the encoder, so every stage uses the same preprocessing.
    imagenet_normalize: bool = True


# --------------------------------------------------------------------------- SAC / objective
@dataclass
class SACConfig:
    gamma: float = 0.92
    tau: float = 0.005
    actor_lr: float = 1e-4
    critic_lr: float = 1e-4
    alpha_lr: float = 3e-5
    alpha0: float = 0.7
    alpha_min: float = 0.05
    alpha_max: float = 1.0
    target_entropy: float = -2.0
    batch_size: int = 64                   # per buffer
    rollout_capacity: int = 50_000
    warmup_steps: int = 1_000
    grad_clip: float = 1.0
    total_env_steps: int = 100_000
    updates_per_step: int = 1


@dataclass
class ObjectiveConfig:
    zeta_start: float = 0.70
    zeta_end: float = 0.05
    t_anneal: int = 20_000                 # actor updates
    lambda_q_floor: float = 1.0
    use_q_filter: bool = True
    t_q: int = 5_000                       # actor updates before the filter switches on
    # "blended" (paper), "alternating" (Lu et al. ablation), "bc_only", "sac_only"
    mode: str = "blended"
    # Alternating BC-SAC ablation (Section V-F)
    alt_bc_every: int = 8
    alt_bc_lr: float = 5e-5
    alt_label_clip: float = 1.0 - 1e-6     # INTERPRETATION: keeps atanh finite in the log-likelihood BC


# --------------------------------------------------------------------------- data / eval / logs
@dataclass
class DataConfig:
    demo_frames: int = 50_000
    split_fractions: Tuple[float, float, float] = (0.70, 0.15, 0.15)
    split_seed: int = 0
    val_subset: int = 2_000
    val_subset_seed: int = 0


@dataclass
class EvalConfig:
    n_routes: int = 20
    traffic_seeds_per_route: int = 5
    periodic_every: int = 5_000            # env steps
    periodic_traffic_seeds: int = 1
    deterministic: bool = True
    use_filter: bool = True
    near_miss_gap: float = 1.5             # = d_min


@dataclass
class Condition:
    name: str
    town: str = "Town01"
    weather: str = "ClearNoon"
    n_vehicles: int = 20
    n_pedestrians: int = 10
    spawn_points: Tuple[int, int] = (50, 69)


CONDITIONS: Dict[str, Condition] = {
    "C1": Condition("C1_heldout_routes"),
    "C2": Condition("C2_new_weather", weather="WetCloudySunset"),
    "C3": Condition("C3_dense_traffic", n_vehicles=40, n_pedestrians=30),
    "C4": Condition("C4_new_town", town="Town02", spawn_points=(0, 19)),
}

SEEDS: List[int] = [42, 123, 7]


@dataclass
class Config:
    sim: SimConfig = field(default_factory=SimConfig)
    sensors: SensorConfig = field(default_factory=SensorConfig)
    lane: LaneDetectionConfig = field(default_factory=LaneDetectionConfig)
    task: TaskConfig = field(default_factory=TaskConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    filter: FilterConfig = field(default_factory=FilterConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    sac: SACConfig = field(default_factory=SACConfig)
    objective: ObjectiveConfig = field(default_factory=ObjectiveConfig)
    data: DataConfig = field(default_factory=DataConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    seed: int = 42
    config_name: str = "full"

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)


# --------------------------------------------------------------------------- ablations (V-F)
ABLATIONS = {
    # name: (description, overrides applied to a fresh Config, eval filter default)
    "full": "BC-SAC-APF (default)",
    "full_no_filter": "BC-SAC-APF, deployment filter off (same training as full; eval-only switch)",
    "no_qfilter": "Blended BC-SAC without Q-filter (m_j = 1)",
    "no_apf": "Blended BC-SAC without APF reward and without deployment filter",
    "sac_scratch": "SAC from scratch (zeta = 0, no APF reward)",
    "bc_only": "BC-only (zeta = 1, m_j = 1)",
    "alternating": "Alternating BC-SAC: log-likelihood BC step every 8 SAC updates",
}


def make_config(name: str = "full", seed: int = 42) -> Config:
    """Return the configuration of one row of Section V-F. Only the relevant component changes."""
    if name not in ABLATIONS:
        raise ValueError(f"unknown configuration {name!r}; choose from {sorted(ABLATIONS)}")
    cfg = Config(seed=seed, config_name=name)
    if name == "full_no_filter":
        cfg.eval.use_filter = False
    elif name == "no_qfilter":
        cfg.objective.use_q_filter = False
    elif name == "no_apf":
        cfg.reward.use_apf_reward = False          # terminal penalty is kept
        cfg.eval.use_filter = False
    elif name == "sac_scratch":
        cfg.objective.mode = "sac_only"
        cfg.objective.zeta_start = cfg.objective.zeta_end = 0.0
        cfg.objective.use_q_filter = False
        cfg.reward.use_apf_reward = False          # terminal penalty is kept
    elif name == "bc_only":
        cfg.objective.mode = "bc_only"
        cfg.objective.zeta_start = cfg.objective.zeta_end = 1.0
        cfg.objective.use_q_filter = False
    elif name == "alternating":
        cfg.objective.mode = "alternating"
        cfg.objective.use_q_filter = False
    return cfg


def zeta_schedule(n: int, ocfg: ObjectiveConfig) -> float:
    """Eq. (16): linear decay over actor updates n."""
    frac = min(1.0, n / float(ocfg.t_anneal)) if ocfg.t_anneal > 0 else 1.0
    return ocfg.zeta_start - (ocfg.zeta_start - ocfg.zeta_end) * frac


def eq25_bound(alpha: float, rcfg: RewardConfig, gamma: float, h_target: float) -> float:
    """Right-hand side of Eq. (25): the smallest C that makes a terminal event never pay off."""
    r_min = rcfg.off_floor - (rcfg.w if rcfg.use_apf_reward else 0.0)
    return (abs(r_min) + alpha * abs(h_target)) / (1.0 - gamma)


assert math.isclose(FilterConfig().f_thr, 4 * (1 / 1.5 - 1 / 4) / 1.5 ** 2)
