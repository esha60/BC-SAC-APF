"""Evaluation protocol of Section V-E.

* 20 fixed routes from spawn points 50-69 (C1-C3) or 0-19 in Town02 (C4)
* each route driven with five route-dependent traffic seeds -> 100 episodes per training seed
* deterministic action tanh(mu); deployment filter on (except the no-APF variant), and the
  same checkpoints again with the filter off
* periodic evaluation during training: same routes, one traffic seed per route

The policy can be the agent or the Traffic Manager autopilot (reference for the normalised
return). Episodes are logged one row each so every table can be recomputed.
"""
from __future__ import annotations

import csv
import json
import os
from typing import Callable, Dict, List, Optional

import numpy as np

from .config import Condition, Config
from .metrics import EpisodeRecorder, aggregate


def traffic_seed(route_idx: int, k: int) -> int:
    """Route-dependent traffic seed k (0-4) of route `route_idx`: identical for every method."""
    return 10_000 + 100 * route_idx + k


def route_spawn_points(cond: Condition) -> List[int]:
    lo, hi = cond.spawn_points
    return list(range(lo, hi + 1))


def run_episode(env, policy: Optional[Callable], spawn_index: int, seed: Optional[int],
                use_filter: bool, cfg: Config) -> dict:
    """policy(image, state) -> action, or None for the autopilot reference."""
    image, state = env.reset(spawn_index, traffic_seed=seed, autopilot=policy is None)
    rec = EpisodeRecorder(dt=cfg.sim.dt, d_min=cfg.eval.near_miss_gap)
    while True:
        if policy is None:
            (image, state), r, term, trunc, info = env.step()
        else:
            a = policy(image, state)
            (image, state), r, term, trunc, info = env.step(a, apply_filter=use_filter)
        rec.add(info, r)
        if term or trunc:
            return rec.finish(info["outcome"])


def evaluate(env, policy: Optional[Callable], cfg: Config, cond: Condition, use_filter: bool,
             seeds_per_route: int, episode_log: Optional[str] = None, tag: Optional[dict] = None) -> dict:
    episodes = []
    for ri, sp in enumerate(route_spawn_points(cond)[: cfg.eval.n_routes]):
        for k in range(seeds_per_route):
            e = run_episode(env, policy, sp, traffic_seed(ri, k), use_filter, cfg)
            e.update({"route": ri, "spawn_point": sp, "traffic_seed_k": k, "condition": cond.name,
                      "filter": use_filter, **(tag or {})})
            episodes.append(e)
    if episode_log:
        write_episode_log(episode_log, episodes)
    return {"metrics": aggregate(episodes), "episodes": episodes}


def write_episode_log(path: str, episodes: List[dict]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    keys = sorted({k for e in episodes for k in e})
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        if new:
            w.writeheader()
        for e in episodes:
            w.writerow(e)


def agent_policy(agent, deterministic: bool = True) -> Callable:
    return lambda image, state: agent.act(image, state, deterministic=deterministic)
