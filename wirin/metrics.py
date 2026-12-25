"""Evaluation metrics of Table 5 and the training-efficiency measure of Section V-G."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

OUTCOMES = ("success", "collision", "lane_departure", "timeout")


@dataclass
class EpisodeRecorder:
    dt: float = 0.1
    d_min: float = 1.5
    speeds: List[float] = field(default_factory=list)
    v_lon: List[float] = field(default_factory=list)
    e_lat: List[float] = field(default_factory=list)
    min_gaps: List[float] = field(default_factory=list)
    collided_step: List[bool] = field(default_factory=list)
    filter_fired: List[bool] = field(default_factory=list)
    distance_m: float = 0.0
    route_fraction: float = 0.0
    ret: float = 0.0
    r_apf: float = 0.0
    outcome: Optional[str] = None
    steps: int = 0

    def add(self, info: dict, reward: float) -> None:
        self.steps += 1
        self.speeds.append(info["speed"])
        self.v_lon.append(info.get("v_lon", info["speed"]))
        self.e_lat.append(info["e_lat"])
        self.min_gaps.append(info.get("min_gap", math.inf))
        self.collided_step.append(bool(info.get("collision", False)))
        self.filter_fired.append(bool(info.get("filter_fired", False)))
        self.distance_m += info["speed"] * self.dt
        self.route_fraction = max(self.route_fraction, info.get("route_fraction", 0.0))
        self.ret += reward
        self.r_apf += info.get("R_APF", 0.0)

    def finish(self, outcome: str) -> dict:
        assert outcome in OUTCOMES, outcome
        self.outcome = outcome
        v = np.asarray(self.v_lon, float)
        acc = np.diff(v) / self.dt
        jerk = np.abs(np.diff(acc)) / self.dt
        fired = np.asarray(self.filter_fired, bool)
        activations = int(np.sum(fired[1:] & ~fired[:-1]) + (fired[0] if len(fired) else 0))
        gaps = np.asarray(self.min_gaps, float)
        near = (gaps < self.d_min) & ~np.asarray(self.collided_step, bool)
        return {"outcome": outcome, "steps": self.steps, "return": self.ret, "R_APF_sum": self.r_apf,
                "route_completion": 1.0 if outcome == "success" else self.route_fraction,
                "speed_sum": float(np.sum(self.speeds)), "e_lat_sq_sum": float(np.sum(np.square(self.e_lat))),
                "jerk_sum": float(jerk.sum()), "jerk_n": int(jerk.size),
                "near_miss_steps": int(near.sum()),
                "min_gap": float(gaps.min()) if gaps.size and np.isfinite(gaps.min()) else float("nan"),
                "filter_activations": activations, "distance_km": self.distance_m / 1000.0}


def aggregate(episodes: Sequence[dict]) -> Dict[str, float]:
    """Pool episode summaries into the Table 5 metrics (rates in %)."""
    n = len(episodes)
    if n == 0:
        return {}
    steps = sum(e["steps"] for e in episodes)
    count = {k: sum(e["outcome"] == k for e in episodes) for k in OUTCOMES}
    km = sum(e["distance_km"] for e in episodes)
    jerk_n = sum(e["jerk_n"] for e in episodes)
    gaps = [e["min_gap"] for e in episodes if not math.isnan(e["min_gap"])]
    return {
        "episodes": n,
        "SR": 100.0 * count["success"] / n, "CR": 100.0 * count["collision"] / n,
        "LDR": 100.0 * count["lane_departure"] / n, "TOR": 100.0 * count["timeout"] / n,
        "RC": 100.0 * float(np.mean([e["route_completion"] for e in episodes])),
        "speed": sum(e["speed_sum"] for e in episodes) / steps,
        "lane_dev_rms": math.sqrt(sum(e["e_lat_sq_sum"] for e in episodes) / steps),
        "jerk": sum(e["jerk_sum"] for e in episodes) / jerk_n if jerk_n else float("nan"),
        "near_miss_pct": 100.0 * sum(e["near_miss_steps"] for e in episodes) / steps,
        "min_gap": float(np.mean(gaps)) if gaps else float("nan"),
        "overrides_per_km": sum(e["filter_activations"] for e in episodes) / km if km > 0 else float("nan"),
        "mean_return": float(np.mean([e["return"] for e in episodes])),
    }


def per_seed_sr(episodes_by_seed: Dict[int, Sequence[dict]]) -> Dict[str, float]:
    """Pooled SR plus mean +- SD of the per-seed SR (Section V-E)."""
    srs = [100.0 * np.mean([e["outcome"] == "success" for e in eps]) for eps in episodes_by_seed.values()]
    pooled = [e for eps in episodes_by_seed.values() for e in eps]
    return {"SR_pooled": aggregate(pooled)["SR"], "SR_seed_mean": float(np.mean(srs)),
            "SR_seed_sd": float(np.std(srs, ddof=1)) if len(srs) > 1 else 0.0}


def steps_to_fraction(steps: Sequence[float], returns: Sequence[float], frac: float = 0.9) -> float:
    """First training step at which the periodic return reaches `frac` of the final periodic
    return, linearly interpolated between evaluation points (per seed; average across seeds)."""
    s = np.asarray(steps, float)
    r = np.asarray(returns, float)
    if len(r) == 0:
        return float("nan")
    final = r[-1]
    if final <= 0:
        # Table 5's definition (return >= 0.9 x final) is only meaningful for a positive final
        # return; we do not invent another rule. Use normalised returns if this happens.
        return float("nan")
    target = frac * final
    for i in range(len(r)):
        if r[i] >= target:
            if i == 0:
                return float(s[0])
            r0, r1 = r[i - 1], r[i]
            t = 1.0 if r1 == r0 else (target - r0) / (r1 - r0)
            return float(s[i - 1] + t * (s[i] - s[i - 1]))
    return float(s[-1])
