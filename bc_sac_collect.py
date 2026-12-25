#!/usr/bin/env python3
"""Collect expert demonstrations (Sections IV-A and V-C).

The CARLA Traffic Manager autopilot (11.1 m/s, following the planned route) starts at the 50
training spawn points 0-49 in turn and records (I_t, s_t, a_t) at every 10 Hz tick until
50,000 frames are gathered. Episodes end under the training rules (collision, unrecovered
lane departure, goal, 500 steps). Each frame's action is the control the autopilot applied
in the tick that follows the observation, mapped by Eq. (5).

    python bc_sac_collect.py --out data/demos --frames 50000 --seed 0
    python bc_sac_dataset.py split --data data/demos        # then the 70/15/15 split
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import time

import numpy as np

from wirin.config import Config
from wirin.dataset import EpisodeWriter
from wirin.seeding import seed_everything


def collect(args) -> None:
    cfg = Config()
    cfg.sim.host, cfg.sim.port, cfg.sim.tm_port = args.host, args.port, args.tm_port
    seed_everything(args.seed)
    from wirin.carla_env import CarlaDrivingEnv     # needs the carla package
    env = CarlaDrivingEnv(cfg, seed=args.seed)
    writer = EpisodeWriter(args.out, meta={"expert": "TrafficManager", "tm_speed": cfg.sim.tm_target_speed,
                                           "town": cfg.sim.town, "carla": cfg.sim.carla_version,
                                           "seed": args.seed})
    lo, hi = cfg.task.train_spawn_points
    n_sp = hi - lo + 1
    ep = len(writer.index["episodes"])            # resume: continue the spawn-point rotation
    t0 = time.time()
    try:
        while writer.n_frames < args.frames:
            sp = lo + ep % n_sp
            image, state = env.reset(sp, autopilot=True)
            imgs, sts, acts = [], [], []
            info = {}
            while True:
                (n_img, n_state), _, terminal, truncated, info = env.step()
                imgs.append(image)
                sts.append(state)
                acts.append(info["executed_action"])
                image, state = n_img, n_state
                if terminal or truncated or writer.n_frames + len(imgs) >= args.frames:
                    break
            outcome = info.get("outcome") or "cut_at_frame_budget"
            writer.write_episode(np.stack(imgs), np.stack(sts), np.stack(acts),
                                 spawn_point=sp, outcome=outcome, town=cfg.sim.town)
            ep += 1
            print(f"[collect] ep {ep:4d} spawn {sp:2d} {len(imgs):4d} frames {outcome:<16} "
                  f"total {writer.n_frames}/{args.frames}  ({time.time() - t0:.0f}s)", flush=True)
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="data/demos")
    p.add_argument("--frames", type=int, default=Config().data.demo_frames)
    p.add_argument("--seed", type=int, default=0, help="traffic / TM / pedestrian seed for collection")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=2000)
    p.add_argument("--tm-port", type=int, default=8000)
    collect(p.parse_args())


if __name__ == "__main__":
    main()
